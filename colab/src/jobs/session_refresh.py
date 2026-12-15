from __future__ import annotations

import asyncio
import datetime
import json
import time
import uuid
from typing import Any
from urllib.parse import urlparse

from ..providers.base import owner_store
from .progress import JobCancelled, JobState


def normalize_cookie_domain(raw: str | None) -> str:
    """Normalize a URL or hostname into a lowercase bare domain (without www. or port)."""
    text = str(raw or "").strip()
    if not text:
        return ""
    if "://" in text:
        host = urlparse(text).netloc or ""
    else:
        host = text.split("/", 1)[0]
    host = host.split("@")[-1].split(":", 1)[0].strip().lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def domains_match(candidate: str, target: str) -> bool:
    """Return True if candidate host equals or is a subdomain of target domain."""
    cand = normalize_cookie_domain(candidate)
    tgt = normalize_cookie_domain(target)
    if not cand or not tgt:
        return False
    return cand == tgt or cand.endswith(f".{tgt}") or tgt.endswith(f".{cand}")


def parse_cookie_string(raw: str | dict[str, Any] | None) -> dict[str, str]:
    """Parse a raw HTTP Cookie header string or dict into an ordered deduplicated dict."""
    if isinstance(raw, dict):
        return {str(k).strip(): str(v).strip() for k, v in raw.items() if str(k).strip()}
    text = str(raw or "").strip()
    if not text:
        return {}
    if text.lower().startswith("cookie:"):
        text = text[7:].strip()
    cookies: dict[str, str] = {}
    for item in text.split(";"):
        part = item.strip()
        if "=" not in part:
            continue
        ck, cv = part.split("=", 1)
        ck = ck.strip()
        if ck:
            cookies[ck] = cv.strip()
    return cookies


def format_cookie_string(cookies: dict[str, str]) -> str:
    """Serialize a cookie dict back into an HTTP Cookie header string."""
    return "; ".join(f"{k}={v}" for k, v in cookies.items() if str(k).strip())


def merge_cookie_strings(base: str | dict[str, Any] | None, fresh: str | dict[str, Any] | None) -> str:
    """Merge fresh cookies over base cookies, deduplicating keys and keeping newest values."""
    merged = parse_cookie_string(base)
    merged.update(parse_cookie_string(fresh))
    return format_cookie_string(merged)


def extract_bunny_shield_expiry(cookies: str | dict[str, Any] | None) -> int | None:
    """Extract Unix expiration timestamp embedded in the bunny_shield cookie value if present."""
    ck_map = parse_cookie_string(cookies)
    raw_val = ck_map.get("bunny_shield") or ""
    if not raw_val or "#" not in raw_val:
        return None
    parts = raw_val.split("#")
    if len(parts) >= 3 and parts[2].isdigit():
        ts = int(parts[2])
        if ts >= 1_600_000_000:
            return ts
    return None


def is_bunny_shield_challenge(html_or_text: str | None, status_code: int = 200) -> bool:
    """Detect Bunny Shield interstitial/anti-bot challenge pages (HTTP 403 + shield-challenge.js)."""
    low = str(html_or_text or "").lower()
    if "/.bunny-shield/" in low or "shield-challenge.js" in low or "challenge-styles.css" in low:
        return True
    if status_code == 403 and (
        "establishing a secure connection" in low
        or "bunny_shield" in low
        or "bunny-shield" in low
    ):
        return True
    return False


def _parse_netscape_cookies_lines(text: str) -> dict[str, str]:
    cookies: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        cols = raw_line.split("\t")
        if len(cols) >= 7 and cols[5].strip():
            cookies[cols[5].strip()] = cols[6].strip()
    return cookies


def _extract_from_json_object(obj: dict[str, Any]) -> tuple[dict[str, str], str, str]:
    meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
    headers = obj.get("headers") if isinstance(obj.get("headers"), dict) else {}
    meta_headers = meta.get("headers") if isinstance(meta.get("headers"), dict) else {}

    raw_cookies = (
        obj.get("cookies")
        or obj.get("cookie")
        or meta.get("cookies")
        or meta.get("cookie")
        or headers.get("Cookie")
        or headers.get("cookie")
        or meta_headers.get("Cookie")
        or meta_headers.get("cookie")
        or ""
    )
    cookies = parse_cookie_string(raw_cookies)
    user_agent = str(
        headers.get("User-Agent")
        or headers.get("user-agent")
        or meta_headers.get("User-Agent")
        or meta_headers.get("user-agent")
        or obj.get("user_agent")
        or obj.get("userAgent")
        or ""
    ).strip()
    page_cand = str(
        obj.get("page_url")
        or meta.get("page_url")
        or headers.get("Referer")
        or headers.get("referer")
        or headers.get("Origin")
        or headers.get("origin")
        or ""
    ).strip()
    return cookies, user_agent, normalize_cookie_domain(page_cand)


def extract_session_cookies_from_payload(
    payload: dict[str, Any],
    target_domain: str = "",
) -> dict[str, Any]:
    """Extract fresh cookies, User-Agent, and domain from a pasted JSON, file payload, or cookie string."""
    norm_target = normalize_cookie_domain(target_domain)
    raw_input = str(
        payload.get("raw_json")
        or payload.get("rawJson")
        or payload.get("raw_input")
        or payload.get("rawInput")
        or ""
    ).strip()

    cookies: dict[str, str] = {}
    user_agent = str(payload.get("user_agent") or payload.get("userAgent") or "").strip()
    detected_domain = normalize_cookie_domain(payload.get("domain") or "")

    if raw_input:
        stripped = raw_input.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
            except Exception as exc:
                raise ValueError(f"JSON không hợp lệ: {exc}") from exc
            candidates: list[dict[str, Any]] = []
            if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
                candidates = [x for x in parsed["items"] if isinstance(x, dict)]
            elif isinstance(parsed, list):
                candidates = [x for x in parsed if isinstance(x, dict)]
            elif isinstance(parsed, dict):
                candidates = [parsed]

            chosen: tuple[dict[str, str], str, str] | None = None
            for cand in candidates:
                c_ck, c_ua, c_dom = _extract_from_json_object(cand)
                if not c_ck:
                    continue
                if norm_target and c_dom and domains_match(c_dom, norm_target) and "bunny_shield" in c_ck:
                    chosen = (c_ck, c_ua, c_dom)
                    break
                if "bunny_shield" in c_ck and chosen is None:
                    chosen = (c_ck, c_ua, c_dom)
                elif chosen is None:
                    chosen = (c_ck, c_ua, c_dom)
            if chosen:
                cookies, ua_found, dom_found = chosen
                if ua_found and not user_agent:
                    user_agent = ua_found
                if dom_found and not detected_domain:
                    detected_domain = dom_found
        elif "\t" in stripped and any(len(line.split("\t")) >= 7 for line in stripped.splitlines() if line.strip() and not line.strip().startswith("#")):
            cookies = _parse_netscape_cookies_lines(stripped)
        else:
            cookies = parse_cookie_string(stripped)

    if not cookies and payload.get("cookies"):
        cookies = parse_cookie_string(payload.get("cookies"))

    if not cookies:
        raise ValueError("Không tìm thấy cookie hợp lệ trong nội dung JSON/cookie bạn vừa gửi.")

    if norm_target and detected_domain and not domains_match(detected_domain, norm_target) and "bunny_shield" not in cookies:
        raise ValueError(f"File JSON này thuộc domain '{detected_domain}', không khớp với '{norm_target}'.")

    effective_domain = norm_target or detected_domain or "striptube.cc"
    bunny_exp = extract_bunny_shield_expiry(cookies)
    if bunny_exp is not None and bunny_exp <= int(time.time()):
        exp_str = datetime.datetime.fromtimestamp(bunny_exp).strftime("%H:%M:%S %d/%m/%Y")
        raise ValueError(
            f"Cookie bunny_shield trong file này đã hết hạn lúc {exp_str}. "
            "Vui lòng mở lại trang video trên trình duyệt và tạo file JSON mới."
        )

    return {
        "domain": effective_domain,
        "cookies": cookies,
        "cookie_str": format_cookie_string(cookies),
        "user_agent": user_agent,
        "bunny_expires": bunny_exp,
    }


def _item_belongs_to_domain(item: dict[str, Any], target_domain: str) -> bool:
    meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
    headers = item.get("headers") if isinstance(item.get("headers"), dict) else {}
    for cand in (
        item.get("page_url"),
        meta.get("page_url"),
        item.get("url"),
        item.get("id"),
        item.get("path"),
        headers.get("Referer"),
        headers.get("referer"),
        headers.get("Origin"),
        headers.get("origin"),
    ):
        if cand and domains_match(str(cand), target_domain):
            return True
    return False


def apply_shared_domain_session_to_item(item: dict[str, Any], shared: dict[str, Any]) -> None:
    """Update an item dict in-place with fresher shared domain cookies and User-Agent."""
    if not isinstance(item, dict) or not isinstance(shared, dict):
        return
    fresh_cookies = shared.get("cookies") or shared.get("cookie_str")
    if fresh_cookies:
        merged_ck = merge_cookie_strings(item.get("cookies"), fresh_cookies)
        item["cookies"] = merged_ck
        if isinstance(item.get("meta"), dict):
            item["meta"]["cookies"] = merged_ck
    ua = str(shared.get("user_agent") or "").strip()
    if ua:
        hdrs = item.setdefault("headers", {})
        if isinstance(hdrs, dict):
            hdrs["User-Agent"] = ua
        if isinstance(item.get("meta"), dict):
            meta_hdrs = item["meta"].setdefault("headers", {})
            if isinstance(meta_hdrs, dict):
                meta_hdrs["User-Agent"] = ua
            item["meta"]["captured_at"] = int(float(shared.get("updated_at") or time.time()) * 1000)


def get_shared_domain_session(
    job: JobState | None,
    domain: str | None,
    *,
    item_captured_at: float | int | None = None,
) -> dict[str, Any] | None:
    """Return shared session cookies for domain if present and at least as fresh as item_captured_at."""
    if job is None:
        return None
    norm = normalize_cookie_domain(domain)
    if not norm:
        return None
    store = getattr(job, "shared_domain_cookies", None)
    if not isinstance(store, dict):
        return None
    entry = store.get(norm)
    if entry is None:
        for k, v in store.items():
            if domains_match(k, norm):
                entry = v
                break
    if not isinstance(entry, dict) or not entry.get("cookie_str"):
        return None
    if item_captured_at is not None:
        try:
            cap_ts = float(item_captured_at)
            if cap_ts > 1e12:
                cap_ts /= 1000.0
            if cap_ts > float(entry.get("updated_at") or 0.0) + 5.0:
                return None
        except (TypeError, ValueError):
            pass
    return entry


def apply_session_cookie_refresh(job: JobState, payload: dict[str, Any]) -> dict[str, Any]:
    """Extract fresh cookies from payload, store in job shared cache, propagate to matching items, and wake waiters."""
    req = getattr(job, "session_refresh_request", None)
    default_domain = str((req or {}).get("domain") or payload.get("domain") or "").strip()
    extracted = extract_session_cookies_from_payload(payload, target_domain=default_domain)
    norm_domain = extracted["domain"]

    if not isinstance(getattr(job, "shared_domain_cookies", None), dict):
        job.shared_domain_cookies = {}
    prev = job.shared_domain_cookies.get(norm_domain) or {}
    prev_gen = int(prev.get("generation") or 0)
    merged_cookies = dict(parse_cookie_string(prev.get("cookies")))
    merged_cookies.update(extracted["cookies"])
    now = time.time()

    shared_entry = {
        "domain": norm_domain,
        "cookies": merged_cookies,
        "cookie_str": format_cookie_string(merged_cookies),
        "user_agent": extracted["user_agent"] or str(prev.get("user_agent") or ""),
        "bunny_expires": extracted["bunny_expires"],
        "updated_at": now,
        "generation": prev_gen + 1,
    }
    job.shared_domain_cookies[norm_domain] = shared_entry

    updated_items = 0
    src = job.payload.get("source") if isinstance(getattr(job, "payload", None), dict) else None
    if isinstance(src, dict) and isinstance(src.get("items"), list):
        for item in src["items"]:
            if isinstance(item, dict) and _item_belongs_to_domain(item, norm_domain):
                apply_shared_domain_session_to_item(item, shared_entry)
                updated_items += 1

    job.session_refresh_request = None
    if str(getattr(job, "step", "") or "") == "waiting_session_cookie":
        job.step = "downloading"
    job.updated_at = now

    exp_hint = ""
    if extracted["bunny_expires"]:
        exp_hint = f" (hết hạn lúc {datetime.datetime.fromtimestamp(extracted['bunny_expires']).strftime('%H:%M:%S')})"
    failed_match_cnt = sum(
        1 for fi in (getattr(job, "failed_items", None) or [])
        if isinstance(fi, dict) and _item_belongs_to_domain(fi, norm_domain)
    )
    retry_hint = f" — sẽ tải lại {failed_match_cnt} file bị lỗi" if failed_match_cnt else ""
    job.log(
        f"[Bunny-Shield] Đã nhận cookie mới cho {norm_domain}{exp_hint} — "
        f"áp dụng cho {max(1, updated_items)} file trong job{retry_hint}. Đang tiếp tục tải..."
    )
    job.save_state()
    ev = getattr(job, "session_refresh_event", None)
    if ev is not None:
        ev.set()
    return {
        "domain": norm_domain,
        "generation": shared_entry["generation"],
        "updatedItems": updated_items,
        "failedMatched": failed_match_cnt,
        "bunnyExpires": extracted["bunny_expires"],
    }


def pop_failed_items_for_refreshed_domains(
    job: JobState,
    source: dict[str, Any],
) -> list[dict[str, Any]]:
    """Return source items that failed before a newer shared domain cookie arrived, removing them from failed_items."""
    store = getattr(job, "shared_domain_cookies", None)
    if not isinstance(store, dict) or not store:
        return []
    failed_list = list(getattr(job, "failed_items", None) or [])
    if not failed_list:
        return []

    retried_gens: dict[str, int] = getattr(job, "_retried_session_generations", None)
    if not isinstance(retried_gens, dict):
        retried_gens = {}
        setattr(job, "_retried_session_generations", retried_gens)

    active_domains: list[tuple[str, dict[str, Any]]] = []
    for dom, entry in store.items():
        if not isinstance(entry, dict):
            continue
        gen = int(entry.get("generation") or 0)
        if gen > int(retried_gens.get(dom, 0)):
            active_domains.append((dom, entry))
    if not active_domains:
        return []

    source_items = [it for it in (source.get("items") or []) if isinstance(it, dict)]
    matched_failed_indices: set[int] = set()
    items_to_retry: list[dict[str, Any]] = []
    seen_retry_ids: set[int] = set()

    for idx, f_entry in enumerate(failed_list):
        if not isinstance(f_entry, dict):
            continue
        f_id = str(f_entry.get("id") or "")
        f_path = str(f_entry.get("path") or "")
        f_name = str(f_entry.get("name") or "")

        matched_src_item: dict[str, Any] | None = None
        for s_item in source_items:
            s_id = str(s_item.get("id") or s_item.get("path") or s_item.get("url") or "")
            s_path = str(s_item.get("path") or s_item.get("id") or s_item.get("url") or "")
            s_name = str(s_item.get("name") or "")
            if (f_id and s_id == f_id) or (f_path and s_path == f_path) or (not f_id and f_name and s_name == f_name):
                matched_src_item = s_item
                break

        for dom, entry in active_domains:
            belongs = _item_belongs_to_domain(f_entry, dom) or (
                matched_src_item is not None and _item_belongs_to_domain(matched_src_item, dom)
            )
            if belongs:
                matched_failed_indices.add(idx)
                target_item = matched_src_item if matched_src_item is not None else f_entry
                apply_shared_domain_session_to_item(target_item, entry)
                if id(target_item) not in seen_retry_ids:
                    seen_retry_ids.add(id(target_item))
                    items_to_retry.append(target_item)
                break

    for dom, entry in active_domains:
        retried_gens[dom] = int(entry.get("generation") or 0)

    if not matched_failed_indices:
        return []

    removed_entries = [failed_list[i] for i in sorted(matched_failed_indices)]
    job.failed_items = [fi for i, fi in enumerate(failed_list) if i not in matched_failed_indices]
    job.files_failed = max(0, int(getattr(job, "files_failed", 0) or 0) - len(removed_entries))
    if isinstance(getattr(job, "failed_files", None), list) and job.failed_files:
        rem_names = {str(r.get("name") or "") for r in removed_entries if r.get("name")}
        job.failed_files = [ff for ff in job.failed_files if not (isinstance(ff, dict) and str(ff.get("name") or "") in rem_names)]

    timings = getattr(job, "item_timings", None)
    if isinstance(timings, dict):
        rem_keys: set[str] = set()
        for r in removed_entries:
            for k in (r.get("id"), r.get("path"), r.get("name")):
                if k:
                    rem_keys.add(str(k))
        for tk in list(timings.keys()):
            tv = timings.get(tk)
            if not isinstance(tv, dict):
                continue
            if tv.get("status") in ("failed", "skipped") and (
                tk in rem_keys
                or str(tv.get("name") or "") in rem_keys
                or any(tk.endswith(f":{rk}") for rk in rem_keys)
            ):
                timings.pop(tk, None)

    return items_to_retry


def seed_shared_domain_sessions_from_items(job: JobState, items: list[dict[str, Any]]) -> int:
    """Pre-seed job.shared_domain_cookies from any item carrying valid cookies and propagate to cookie-less items on the same domain."""
    if not isinstance(items, list) or not items:
        return 0
    if not isinstance(getattr(job, "shared_domain_cookies", None), dict):
        job.shared_domain_cookies = {}

    now = time.time()
    best_by_domain: dict[str, tuple[float, dict[str, Any]]] = {}

    for it in items:
        if not isinstance(it, dict):
            continue
        meta = it.get("meta") if isinstance(it.get("meta"), dict) else {}
        hdrs = it.get("headers") if isinstance(it.get("headers"), dict) else {}
        meta_hdrs = meta.get("headers") if isinstance(meta.get("headers"), dict) else {}
        raw_ck = it.get("cookies") or meta.get("cookies") or hdrs.get("Cookie") or hdrs.get("cookie") or ""
        ck_map = parse_cookie_string(raw_ck)
        if not ck_map:
            continue
        dom = ""
        for cand in (it.get("page_url"), meta.get("page_url"), hdrs.get("Referer"), hdrs.get("Origin"), it.get("url"), it.get("id")):
            norm = normalize_cookie_domain(str(cand or ""))
            if norm and "mediastrmx" not in norm:
                dom = norm
                break
        if not dom:
            continue
        bunny_exp = extract_bunny_shield_expiry(ck_map)
        if bunny_exp is not None and bunny_exp <= int(now):
            continue
        cap_raw = it.get("captured_at") or meta.get("captured_at") or 0
        try:
            cap_ts = float(cap_raw)
            if cap_ts > 1e12:
                cap_ts /= 1000.0
        except (TypeError, ValueError):
            cap_ts = 0.0
        score = float(bunny_exp or 0) + cap_ts + (1_000_000_000.0 if "bunny_shield" in ck_map else 0.0)
        ua = str(
            hdrs.get("User-Agent") or hdrs.get("user-agent")
            or meta_hdrs.get("User-Agent") or meta_hdrs.get("user-agent") or ""
        ).strip()
        prev = best_by_domain.get(dom)
        if prev is None or score > prev[0]:
            best_by_domain[dom] = (
                score,
                {
                    "domain": dom,
                    "cookies": ck_map,
                    "cookie_str": format_cookie_string(ck_map),
                    "user_agent": ua,
                    "bunny_expires": bunny_exp,
                    "updated_at": cap_ts or now,
                    "generation": 0,
                },
            )

    propagated = 0
    for dom, (_, entry) in best_by_domain.items():
        existing = job.shared_domain_cookies.get(dom)
        if not isinstance(existing, dict) or not existing.get("cookie_str"):
            job.shared_domain_cookies[dom] = entry
        active_entry = job.shared_domain_cookies[dom]
        for it in items:
            if not isinstance(it, dict) or not _item_belongs_to_domain(it, dom):
                continue
            cur_ck = parse_cookie_string(it.get("cookies") or (it.get("meta") or {}).get("cookies"))
            if "bunny_shield" in (active_entry.get("cookies") or {}) and "bunny_shield" not in cur_ck:
                apply_shared_domain_session_to_item(it, active_entry)
                propagated += 1
            elif not cur_ck:
                apply_shared_domain_session_to_item(it, active_entry)
                propagated += 1

    if propagated:
        doms = ", ".join(sorted(best_by_domain.keys()))
        job.log(f"[Bunny-Shield] Tự động chia sẻ cookie từ JSON mẫu cho {propagated} link ({doms}).")
    return propagated


def record_session_refresh_error(job: JobState, message: str) -> None:
    """Attach a validation error onto the active session_refresh_request so the UI displays it."""
    req = getattr(job, "session_refresh_request", None)
    if isinstance(req, dict):
        req["lastError"] = str(message)
        req["errorAt"] = time.time()
    job.updated_at = time.time()
    job.log(f"[Bunny-Shield] Cookie mới chưa hợp lệ: {message}")
    job.save_state()


async def wait_for_fresh_domain_session(
    job: JobState | None,
    page_url: str,
    domain: str,
    file_ref: dict[str, Any] | None = None,
    *,
    error_note: str = "",
) -> dict[str, Any] | None:
    """Pause download worker until the user submits a fresh JSON/cookie for the challenged domain."""
    if job is None:
        return None
    norm_domain = normalize_cookie_domain(domain or page_url)
    if not norm_domain:
        return None

    locks: dict[str, asyncio.Lock] = owner_store("session_refresh_locks", job)
    lock = locks.get(norm_domain)
    if lock is None:
        lock = locks[norm_domain] = asyncio.Lock()

    pre_shared = get_shared_domain_session(job, norm_domain)
    gen_before = int((pre_shared or {}).get("generation") or 0)

    async with lock:
        cur_shared = get_shared_domain_session(job, norm_domain)
        if cur_shared and int(cur_shared.get("generation") or 0) > gen_before:
            return cur_shared

        ev = getattr(job, "session_refresh_event", None)
        if ev is not None:
            ev.clear()

        file_name = str((file_ref or {}).get("name") or (file_ref or {}).get("original_name") or "").strip()
        prev_step = str(getattr(job, "step", "") or "downloading")
        job.session_refresh_request = {
            "nonce": uuid.uuid4().hex[:12],
            "domain": norm_domain,
            "pageUrl": str(page_url or "").strip(),
            "fileName": file_name,
            "reason": "bunny_shield_expired",
            "message": error_note or (
                f"Cookie Bunny Shield của {norm_domain} đã hết hạn hoặc bị từ chối (403 Challenge). "
                "Vui lòng mở 1 video bất kỳ trên trang này ở trình duyệt, lấy 1 file JSON mới rồi dán hoặc upload vào đây để tự cập nhật cookie cho tất cả các file đang tải."
            ),
            "requestedAt": time.time(),
            "lastError": None,
        }
        job.step = "waiting_session_cookie"
        job.updated_at = time.time()
        job.log(
            f"[Bunny-Shield] {norm_domain} hết hạn session (403 Challenge)"
            f"{f' tại {file_name}' if file_name else ''}. "
            "Đang tạm dừng chờ bạn dán/upload 1 file JSON mới..."
        )
        job.save_state()

        last_keepalive = time.monotonic()
        try:
            while ev is not None and not ev.is_set():
                job.check_cancelled()
                if getattr(job, "confirm_action", None) == "cancel":
                    raise JobCancelled()
                now_m = time.monotonic()
                if now_m - last_keepalive >= 25.0:
                    job.updated_at = time.time()
                    last_keepalive = now_m
                await asyncio.sleep(0.25)
        finally:
            job.session_refresh_request = None
            if str(getattr(job, "step", "") or "") == "waiting_session_cookie":
                job.step = prev_step if prev_step and prev_step != "waiting_session_cookie" else "downloading"
            job.updated_at = time.time()
            job.save_state()

        job.check_cancelled()
        if getattr(job, "confirm_action", None) == "cancel":
            raise JobCancelled()
        return get_shared_domain_session(job, norm_domain)
