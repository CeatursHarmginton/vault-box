from __future__ import annotations

import asyncio
import contextvars
import errno
import hashlib
import json
import re
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx

from ..config import CHUNK_SIZE, FOLDER_DOWNLOAD_CONCURRENCY, FOLDER_UPLOAD_CONCURRENCY
from ..jobs.progress import JobState
from ..utils.image_optimizer import IMAGE_EXTENSIONS

_DOWNLOAD_LOG_CONTEXT = contextvars.ContextVar("download_log_context", default=None)

def _loop_store(name: str) -> dict[Any, Any]:
    """Scratch space attached to the running loop, so it dies with the job that owns the loop."""
    loop = asyncio.get_running_loop()
    store = getattr(loop, "_vaultbox_store", None)
    if store is None:
        store = {}
        setattr(loop, "_vaultbox_store", store)
    return store.setdefault(name, {})

def owner_store(name: str, owner: Any) -> dict[str, Any]:
    """Per-owner slot inside the loop store; keeps a strong ref so id(owner) cannot be recycled."""
    store = _loop_store(name)
    entry = store.get(id(owner))
    if entry is None or entry[0] is not owner:
        entry = (owner, {})
        store[id(owner)] = entry
    return entry[1]

def dict_lock(locks: dict[Any, asyncio.Lock], key: Any) -> asyncio.Lock:
    """One lock per key: unrelated keys never queue behind each other."""
    lock = locks.get(key)
    if lock is None:
        lock = locks[key] = asyncio.Lock()
    return lock

def shared_client(key: str, **kwargs: Any) -> httpx.AsyncClient:
    """One keep-alive client per (loop, key): every request after the first skips the TCP+TLS handshake."""
    clients = _loop_store("http_clients")
    client = clients.get(key)
    if client is None or getattr(client, "is_closed", False):
        client = httpx.AsyncClient(**kwargs)
        clients[key] = client
    return client

def track_client(client: Any) -> Any:
    """Register a client owned elsewhere so close_shared_clients() still releases its sockets."""
    _loop_store("http_clients")[id(client)] = client
    return client

async def close_shared_clients() -> None:
    clients = _loop_store("http_clients")
    for key in list(clients):
        client = clients.pop(key, None)
        aclose = getattr(client, "aclose", None)
        if aclose is None:
            continue
        try:
            await aclose()
        except Exception:
            pass

class ProviderFailure(RuntimeError):
    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        combined = dict(details) if isinstance(details, dict) else ({"details": details} if details is not None else {})
        if kwargs:
            combined.update(kwargs)
        self.details = combined

# TeraBox answers a dlink with {"errno": 400141, "errmsg": "need verify"} when it wants the
# web session re-verified; the other codes are the token-expiry family the web client fixes
# by re-scraping jsToken. All of them are recoverable, so they get a verify round + retries
# before the item is skipped.
VERIFY_ERRNOS = {-19, 9013, 9019, 400141, 4000020, 4000023, 450016}
VERIFY_HINTS = ("need verify", "verify", "captcha", "risk control", "token expired")
VERIFY_ROUNDS = 3
DOWNLOAD_RETRIES = 3
DOWNLOAD_RETRY_DELAY = 10.0
DOWNLOAD_READ_TIMEOUT = 60.0
# Failures where the bytes are probably still fetchable later: retry, then skip the item.
RETRYABLE_DOWNLOAD_CODES = {"DOWNLOAD_FAILED", "PROVIDER_NEEDS_VERIFY", "PROVIDER_RATE_LIMITED"}
SKIPPABLE_DOWNLOAD_CODES = RETRYABLE_DOWNLOAD_CODES | {"SOURCE_FILE_NOT_FOUND", "LINK_EXPIRED"}
ARCHIVE_DOWNLOAD_EXTENSIONS = (".zip", ".7z", ".rar", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".iso")

def is_verify_error(err: dict[str, Any] | None) -> bool:
    if not err:
        return False
    try:
        if int(str(err.get("errno"))) in VERIFY_ERRNOS:
            return True
    except (TypeError, ValueError):
        pass
    message = str(err.get("message") or "").lower()
    return any(hint in message for hint in VERIFY_HINTS)

def is_retryable_download_failure(exc: BaseException) -> bool:
    return isinstance(exc, ProviderFailure) and exc.code in RETRYABLE_DOWNLOAD_CODES

def is_skippable_download_failure(exc: BaseException) -> bool:
    return isinstance(exc, ProviderFailure) and exc.code in SKIPPABLE_DOWNLOAD_CODES

def retry_delay_for(exc: ProviderFailure, delay: float = DOWNLOAD_RETRY_DELAY, attempt: int = 0) -> float:
    if exc.code == "PROVIDER_RATE_LIMITED":
        return max(delay, 12.0 * (attempt + 1))
    return delay if exc.code in {"PROVIDER_NEEDS_VERIFY", "PROVIDER_RATE_LIMITED"} else 0.0

async def sleep_cancellable(seconds: float, progress: JobState) -> None:
    """Wait in 0.5s slices so a cancel during the retry backoff lands promptly."""
    remaining = max(0.0, float(seconds))
    while remaining > 0:
        progress.check_cancelled()
        step = min(0.5, remaining)
        await asyncio.sleep(step)
        remaining -= step

async def download_with_retry(
    factory: Any,
    *,
    progress: JobState,
    label: str,
    retries: int = DOWNLOAD_RETRIES,
    delay: float = DOWNLOAD_RETRY_DELAY,
) -> Any:
    """Await `factory()`, retrying provider refusals `retries` times, `delay` apart.

    Provider-side verification (refresh tokens, re-issue the dlink) already happened inside
    the download itself; this is the outer fallback for when verifying did not clear it.
    The last failure propagates so the caller can skip the item.
    """
    last: ProviderFailure | None = None
    max_retries = retries
    attempt = 0
    progress_rounds = 0
    max_progress_rounds = 64
    while attempt <= max_retries:
        progress.check_cancelled()
        try:
            return await factory()
        except ProviderFailure as exc:
            if not is_retryable_download_failure(exc):
                raise
            last = exc
            if exc.code == "PROVIDER_RATE_LIMITED" and max_retries < 5:
                max_retries = 5
            prog_bytes = 0
            try:
                prog_bytes = int((exc.details or {}).get("progress_bytes") or 0)
            except (TypeError, ValueError):
                prog_bytes = 0
            if prog_bytes > 0 and progress_rounds < max_progress_rounds:
                progress_rounds += 1
                attempt = 0
                wait = retry_delay_for(exc, delay, 0)
                done_b = int((exc.details or {}).get("done_bytes") or prog_bytes)
                tot_b = int((exc.details or {}).get("total_bytes") or 0)
                suffix = f"in {int(wait)}s" if wait else "now"
                if tot_b > 0:
                    progress.log(
                        f"[RETRY] Đã lưu {done_b / (1024 * 1024):.1f}/{tot_b / (1024 * 1024):.1f} MB "
                        f"(+{prog_bytes / (1024 * 1024):.1f} MB lượt này) cho {label}; đổi mạch & tải tiếp {suffix}"
                    )
                else:
                    progress.log(
                        f"[RETRY] Đã lưu {done_b / (1024 * 1024):.1f} MB "
                        f"(+{prog_bytes / (1024 * 1024):.1f} MB lượt này) cho {label}; đổi mạch & tải tiếp {suffix}"
                    )
                await sleep_cancellable(wait, progress)
                continue
            if attempt >= max_retries:
                break
            wait = retry_delay_for(exc, delay, attempt)
            suffix = f"in {int(wait)}s" if wait else "now"
            progress.log(f"[RETRY {attempt + 1}/{max_retries}] Download failed ({exc.message}); retrying {label} {suffix}")
            await sleep_cancellable(wait, progress)
            attempt += 1
    raise last or ProviderFailure("DOWNLOAD_FAILED", f"Download failed: {label}")

class BaseProvider(ABC):
    name = "base"

    @abstractmethod
    async def validate_credentials(self, credentials: dict[str, Any]) -> dict[str, Any]: ...

    async def list_files(self, credentials: dict[str, Any], path_or_id: str) -> dict[str, Any]:
        raise ProviderFailure("NOT_SUPPORTED", f"{self.name} list not supported")

    @abstractmethod
    async def download_file(self, credentials: dict[str, Any], file_ref: dict[str, Any], local_path: Path, progress: JobState) -> Path: ...

    async def download_folder(self, credentials: dict[str, Any], folder_ref: dict[str, Any], local_dir: Path, progress: JobState, _sem: asyncio.Semaphore | None = None) -> list[Path]:
        listing = folder_ref.pop("_prefetched_listing", None) if isinstance(folder_ref.get("_prefetched_listing"), dict) else None
        if listing is None:
            listing = await self.list_files(credentials, str(folder_ref.get("id") or folder_ref.get("path") or "/"))
        items = listing.get("items") or listing.get("files") or []
        options = (progress.payload or {}).get("options", {}) if hasattr(progress, "payload") else {}
        if not bool(options.get("_include_vaultdata")):
            items = [
                it for it in items
                if str(it.get("name") or it.get("server_filename") or "").strip().upper() not in {"VAULTDATA", "_VAULTBOX_DATA"}
            ]
        progress.log(f"{self.name} list folder {folder_ref.get('name') or folder_ref.get('path') or folder_ref.get('id')}: {len(items)} item(s)")
        eligible = [
            item for item in items
            if not (item.get("type") == "folder" or item.get("is_folder") or item.get("isdir"))
            and not _skip_filtered_item(item, progress)
            and not _skip_optimize_item(item, progress)
        ]
        progress.files_to_download += len(eligible)
        conc = int(options.get("download_concurrency") or FOLDER_DOWNLOAD_CONCURRENCY)
        if _sem is not None:
            sem = _sem
        else:
            from ..jobs.transfer_job import _DynamicSemaphore, _live_dl_concurrency
            sem = _DynamicSemaphore(lambda: _live_dl_concurrency(progress, FOLDER_DOWNLOAD_CONCURRENCY, options), job=progress)
        log_token = _DOWNLOAD_LOG_CONTEXT.set({"done": 0, "total": len(eligible), "lock": asyncio.Lock()})

        async def save(item: dict[str, Any]) -> list[Path]:
            progress.check_cancelled()
            live_options = (progress.payload or {}).get("options", options) if hasattr(progress, "payload") else options
            if item.get("type") == "folder" or item.get("is_folder") or item.get("isdir"):
                sub = local_dir / _safe_name(item.get("name") or item.get("server_filename") or "folder")
                sub.mkdir(parents=True, exist_ok=True)
                return await self.download_folder(credentials, item, sub, progress, sem)
            if _skip_filtered_item(item, progress):
                progress.files_skipped += 1
                progress.log(f"[File-Filter] Skipped file excluded by filter: {item.get('name') or item.get('server_filename') or item.get('id') or 'file'}")
                return []
            if _skip_optimize_item(item, progress):
                progress.files_skipped += 1
                progress.log(f"[SKIP] File ignored by image optimizer: {item.get('name') or item.get('server_filename') or item.get('id') or 'file'}")
                return []
            rel_sub = str(item.get("_relative_path") or "").replace("\\", "/").strip("/")
            rel_parts = [p for p in rel_sub.split("/") if p and p not in (".", "..")]
            rel_parent_parts = [_safe_name(p) for p in rel_parts[:-1]]
            target_dir = local_dir.joinpath(*rel_parent_parts) if rel_parent_parts else local_dir
            target_dir.mkdir(parents=True, exist_ok=True)
            checker = getattr(progress, "_target_checker", None)
            if checker is not None and (live_options.get("auto_skip") or live_options.get("autoSkip")):
                f_name = _safe_name(folder_ref.get("name") or folder_ref.get("path") or folder_ref.get("id") or "folder")
                item_name_cand = _safe_name(item.get("name") or item.get("server_filename") or item.get("id") or "file")
                rel_for_check = f"{f_name}/{'/'.join(rel_parts)}" if rel_parts else f"{f_name}/{item_name_cand}"
                check_item = {**item, "_relative_path": rel_for_check}
                if await checker.item_exists(check_item, live_options, folder_name=f_name):
                    progress.files_skipped += 1
                    progress.log(f"[Auto-Skip] File đã tồn tại ở đích, bỏ qua tải: {rel_for_check}")
                    return []
            if self.name == "pikpak" or str(item.get("provider") or "").lower() == "pikpak":
                from .pikpak import register_pikpak_relay_candidates
                register_pikpak_relay_candidates(progress, [item])
            async with sem:
                from . import PROVIDERS
                item_prov = str(item.get("provider") or (item.get("meta") or {}).get("provider") or self.name).lower()
                item_src = PROVIDERS.get(item_prov, self)
                item_creds = item.get("credentials") if (isinstance(item.get("credentials"), dict) and (item.get("credentials") or item_prov == "links")) else credentials
                ref_item = dict(item)
                if "parent_id" not in ref_item and "parentId" not in ref_item and "real_parent_id" not in ref_item:
                    pf_id = str(folder_ref.get("id") or folder_ref.get("path") or "").strip()
                    if pf_id:
                        ref_item["parent_id"] = pf_id
                        ref_item["parentId"] = pf_id
                dest = target_dir / _safe_name(item.get("name") or item.get("server_filename") or item.get("id") or "file")
                file_sz = int(item.get("size") or 0)
                progress.start_file(dest.name, phase="download", size=file_sz)
                try:
                    path = await download_with_retry(
                        lambda: item_src.download_file(item_creds, item, dest, progress),
                        progress=progress, label=dest.name,
                    )
                    actual_sz = path.stat().st_size if (path and path.exists()) else file_sz
                    progress.finish_file(dest.name, phase="download", size=actual_sz)
                    progress.files_downloaded += 1
                    ctx = _DOWNLOAD_LOG_CONTEXT.get()
                    if ctx:
                        async with ctx["lock"]:
                            ctx["done"] += 1
                            progress.log(f"[{ctx['done']}/{ctx['total']}] Downloaded: {dest.name}")
                    else:
                        progress.log(f"[{progress.files_downloaded}/{progress.files_to_download}] Downloaded: {dest.name}")
                    _remember_source_ref(progress, path, ref_item)
                    return [path]
                except ProviderFailure as exc:
                    progress.finish_file(dest.name, phase="download")
                    # One unfetchable file must not sink the whole folder: record it and let the
                    # rest through. The folder then stays in the queue (see JobState.failed_items).
                    if not is_skippable_download_failure(exc):
                        raise
                    progress.fail_file(dest.name, exc.code, exc.message)
                    return []
                except Exception:
                    progress.finish_file(dest.name, phase="download")
                    raise

        try:
            return [path for batch in await asyncio.gather(*(save(item) for item in items)) for path in batch]
        finally:
            _DOWNLOAD_LOG_CONTEXT.reset(log_token)

    @abstractmethod
    async def upload_file(self, credentials: dict[str, Any], local_path: Path, target_ref: dict[str, Any], progress: JobState) -> dict[str, Any]: ...

    async def upload_folder(self, credentials: dict[str, Any], local_dir: Path, target_ref: dict[str, Any], progress: JobState) -> dict[str, Any]:
        paths = [path for path in sorted(local_dir.rglob("*")) if path.is_file()]
        options = progress.payload.get("options") or {}
        upload_concurrency = int(options.get("upload_concurrency") or options.get("uploadConcurrency") or options.get("upload_parallel") or FOLDER_UPLOAD_CONCURRENCY)
        from ..jobs.transfer_job import _DynamicSemaphore, _live_ul_concurrency
        sem = _DynamicSemaphore(lambda: _live_ul_concurrency(progress, FOLDER_UPLOAD_CONCURRENCY, options), job=progress)
        root_target = target_ref

        progress.files_to_upload = len(paths)
        progress.files_uploaded = 0
        if len(paths) > 1:
            progress.log(f"[UPLOAD] Xử lý song song: {min(len(paths), max(1, upload_concurrency))} worker(s)")

        async def upload(path: Path) -> dict[str, Any] | None:
            progress.check_cancelled()
            async with sem:
                live_options = (progress.payload or {}).get("options", options) if hasattr(progress, "payload") else options
                rel = "/".join(part for part in (str(root_target.get("relative_path") or "").strip("/"), path.relative_to(local_dir).as_posix()) if part)
                checker = getattr(progress, "_target_checker", None)
                file_sz = path.stat().st_size if path.exists() else 0
                if checker is not None and not live_options.get("replace") and (live_options.get("auto_skip") or live_options.get("autoSkip")):
                    if await checker.relative_path_exists(rel, live_options, expected_size=file_sz if path.exists() else None, already_prefixed=True):
                        progress.files_skipped += 1
                        progress.finish_item(path.name, status="skipped", name=path.name)
                        progress.log(f"[Auto-Skip] File đã tồn tại ở đích, bỏ qua upload: {rel}")
                        return None
                progress.start_file(path.name, phase="upload", size=file_sz)
                try:
                    res = await self.upload_file(credentials, path, {**root_target, "relative_path": rel}, progress)
                    src_ref_item = (getattr(progress, "_source_refs", None) or {}).get(str(path.resolve()))
                    if isinstance(src_ref_item, dict):
                        from ..jobs.transfer_job import _record_vaultdata_companion_copy
                        await _record_vaultdata_companion_copy(
                            progress,
                            (getattr(progress, "payload", None) or {}).get("source") or {},
                            (getattr(progress, "payload", None) or {}).get("target") or {},
                            {**root_target, "relative_path": rel},
                            res,
                            path,
                            src_ref_item,
                            live_options,
                        )
                    if checker is not None:
                        checker.record_uploaded(rel, live_options, size=file_sz if path.exists() else None, already_prefixed=True)
                    progress.files_uploaded += 1
                    progress.finish_file(path.name, phase="upload", size=file_sz)
                    progress.finish_item(path.name, status="done", name=path.name)
                    progress.log(f"[{progress.files_uploaded + progress.files_skipped}/{progress.files_to_upload}] Uploaded: {path.name}")
                    return res
                except ProviderFailure as exc:
                    progress.finish_file(path.name, phase="upload")
                    if "duplicated" in exc.message.lower() or "repeated" in exc.message.lower():
                        progress.files_skipped += 1
                        progress.finish_item(path.name, status="skipped", name=path.name)
                        progress.log(f"[{progress.files_uploaded + progress.files_skipped}/{progress.files_to_upload}] Skipped: {path.name}")
                        return None
                    raise
                except Exception:
                    progress.finish_file(path.name, phase="upload")
                    raise

        results = await asyncio.gather(*(upload(path) for path in paths))
        uploaded = [item for item in results if item is not None]
        skipped = len(results) - len(uploaded)
        return {"ok": True, "uploaded": len(uploaded), "skipped": skipped, "items": uploaded}

async def stream_download(
    url: str,
    dest: Path,
    progress: JobState,
    *,
    headers: dict[str, str] | None = None,
    cookies: httpx.Cookies | dict[str, str] | None = None,
    phase: str = "download",
    on_verify: Any = None,
    auth_fail_code: str = "INVALID_PROVIDER_CREDENTIALS",
    auth_fail_message: str = "Provider rejected download credentials",
    proxy: str | None = None,
) -> Path:
    """Stream `url` into `dest`, resuming across connection drops.

    When the provider answers with a JSON error instead of bytes and `on_verify` is given,
    the hook gets a chance to re-verify the session and hand back a fresh url/headers; that
    is what recovers TeraBox's `need verify`. Without a hook (or once the rounds run out)
    the failure surfaces as PROVIDER_NEEDS_VERIFY so the caller can retry, then skip.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    strict = dest.suffix.lower() in IMAGE_EXTENSIONS
    rounds = VERIFY_ROUNDS if on_verify else 1
    for verify_round in range(rounds):
        expected = 0
        content_type = ""
        last_exc: Exception | None = None
        for attempt in range(5):
            done = part.stat().st_size if part.exists() else 0
            attempt_start = done
            req_headers = dict(headers or {})
            req_headers.setdefault("User-Agent", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36")
            if done:
                req_headers["Range"] = f"bytes={done}-"
            try:
                _err_tokens = (
                    b"error_wrong_ip", b"file not found", b"404 not found", b"403 forbidden",
                    b"access denied", b"ip not allowed", b"invalid token", b"link expired",
                    b"url expired", b'"errmsg"', b"<html", b"<!doctype html"
                )
                if proxy or cookies:
                    if proxy and "socks" in str(proxy).lower():
                        from ..utils.http import ensure_socks_support
                        ensure_socks_support()
                    async with httpx.AsyncClient(cookies=cookies, proxy=proxy, timeout=httpx.Timeout(None, connect=30.0, read=DOWNLOAD_READ_TIMEOUT, write=60.0, pool=30.0), follow_redirects=True) as client:
                        async with client.stream("GET", url, headers=req_headers) as resp:
                            if resp.status_code in (401, 403):
                                raise ProviderFailure(auth_fail_code, f"{auth_fail_message} (HTTP {resp.status_code})", {"status": resp.status_code})
                            resp.raise_for_status()
                            if done and resp.status_code != 206:
                                part.unlink(missing_ok=True)
                                done = 0
                            total = done + int(resp.headers.get("content-length") or 0)
                            expected = total or expected
                            content_type = resp.headers.get("content-type", content_type)
                            with part.open("ab" if done else "wb") as fh:
                                async for chunk in resp.aiter_bytes(CHUNK_SIZE):
                                    progress.check_cancelled()
                                    fh.write(chunk)
                                    done += len(chunk)
                                    if not (done <= 4096 and any(t in chunk.lower() for t in _err_tokens)):
                                        progress.add_bytes(len(chunk), total, phase, str(dest))
                else:
                    client = shared_client("download", timeout=httpx.Timeout(None, connect=30.0, read=DOWNLOAD_READ_TIMEOUT, write=60.0, pool=30.0), follow_redirects=True)
                    async with client.stream("GET", url, headers=req_headers) as resp:
                        if resp.status_code in (401, 403):
                            raise ProviderFailure(auth_fail_code, f"{auth_fail_message} (HTTP {resp.status_code})", {"status": resp.status_code})
                        resp.raise_for_status()
                        if done and resp.status_code != 206:
                            part.unlink(missing_ok=True)
                            done = 0
                        total = done + int(resp.headers.get("content-length") or 0)
                        expected = total or expected
                        content_type = resp.headers.get("content-type", content_type)
                        with part.open("ab" if done else "wb") as fh:
                            async for chunk in resp.aiter_bytes(CHUNK_SIZE):
                                progress.check_cancelled()
                                fh.write(chunk)
                                done += len(chunk)
                                if not (done <= 4096 and any(t in chunk.lower() for t in _err_tokens)):
                                    progress.add_bytes(len(chunk), total, phase, str(dest))
                if not expected or part.stat().st_size >= expected:
                    break
                raise RuntimeError(f"Download incomplete: got {part.stat().st_size} bytes, expected {expected}")
            except ProviderFailure:
                raise
            except httpx.TimeoutException as exc:
                last_exc = exc
                if attempt == 4:
                    raise ProviderFailure("DOWNLOAD_FAILED", f"Download stalled for {int(DOWNLOAD_READ_TIMEOUT)}s: {dest.name}") from exc
                progress.log(f"[RETRY] Download stalled, resuming: {dest.name}")
                await asyncio.sleep(min(2 ** attempt, 8))
            except Exception as exc:
                if isinstance(exc, OSError) and getattr(exc, "errno", None) == errno.ENAMETOOLONG:
                    raise
                last_exc = exc
                if attempt == 4:
                    raise
                progress.log(f"[RETRY] Download interrupted, resuming: {dest.name}")
                if not part.exists() or part.stat().st_size <= attempt_start:
                    await asyncio.sleep(min(2 ** attempt, 8))
        if expected and part.stat().st_size < expected and last_exc:
            raise last_exc
        err = _download_error_payload(part, content_type, strict)
        if not err:
            break
        part.unlink(missing_ok=True)
        needs_verify = is_verify_error(err)
        if not (needs_verify and on_verify and verify_round < rounds - 1):
            code = "PROVIDER_NEEDS_VERIFY" if needs_verify else "DOWNLOAD_FAILED"
            raise ProviderFailure(code, f"Provider returned error instead of file: {err.get('message')}", err)
        progress.log(f"[VERIFY {verify_round + 1}/{rounds - 1}] Provider wants verification ({err.get('message')}); refreshing session for {dest.name}")
        fresh = await on_verify(verify_round)
        if not (fresh and fresh.get("url")):
            raise ProviderFailure("PROVIDER_NEEDS_VERIFY", f"Provider returned error instead of file: {err.get('message')}", err)
        url = str(fresh["url"])
        if fresh.get("headers"):
            headers = dict(fresh["headers"])
    if dest.is_dir():
        dest = dest / part.stem
    part.replace(dest)
    return dest

def _download_error_payload(path: Path, content_type: str, strict: bool) -> dict[str, Any] | None:
    if path.stat().st_size > 4096:
        return None
    raw = path.read_bytes().lstrip()
    video_exts = (".mp4", ".mkv", ".ts", ".webm", ".avi", ".mov", ".flv", ".mp3", ".m4a")
    clean_ext = path.name.lower().replace(".part", "")
    is_video = any(clean_ext.endswith(ext) for ext in video_exts)
    if is_video:
        raw_lower = raw.lower()
        text_errors = (
            b"error_wrong_ip", b"wrong_ip",
            b"file not found", b"404 not found", b"403 forbidden", b"forbidden",
            b"access denied", b"link expired", b"url expired", b"invalid token", b"video deleted",
            b"ip not allowed", b"bad request", b"not authorized", b"unauthorized",
            b"<html", b"<!doctype html"
        )
        if any(err in raw_lower for err in text_errors):
            msg = raw.decode("utf-8", errors="replace").strip() or f"{path.stat().st_size} bytes error payload"
            return {"code": "DOWNLOAD_FAILED", "errno": 404 if b"not found" in raw_lower else 403, "message": msg[:200], "body": msg}
    if not raw.startswith((b"{", b"[")):
        return None
    try:
        data = json.loads(raw.decode("utf-8", errors="replace"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    errno = data.get("errno", data.get("errcode", data.get("error_code")))
    message = data.get("errmsg") or data.get("error_description") or data.get("error") or data.get("message")
    if not message and errno in (None, 0, "0"):
        return None
    code = "PROVIDER_NEEDS_VERIFY" if is_verify_error(data) else "DOWNLOAD_FAILED"
    payload = {"code": code, "errno": errno, "message": str(message or "download error"), "body": data}
    # A complete errno+errmsg envelope is a provider refusal whatever the content-type claims;
    # trusting the content-type here would leave a 70-byte "video" on disk.
    if message and errno not in (None, 0, "0"):
        return payload
    if "json" not in content_type.lower() and not strict:
        return None
    return payload

EMOJI_PATTERN = re.compile(
    r'['
    r'\U0001F600-\U0001F64F'  # Emoticons
    r'\U0001F300-\U0001F5FF'  # Misc Symbols and Pictographs
    r'\U0001F680-\U0001F6FF'  # Transport and Map
    r'\U0001F700-\U0001F77F'  # Alchemical Symbols
    r'\U0001F780-\U0001F7FF'  # Geometric Shapes Extended
    r'\U0001F800-\U0001F8FF'  # Supplemental Arrows-C
    r'\U0001F900-\U0001F9FF'  # Supplemental Symbols and Pictographs
    r'\U0001FA00-\U0001FA6F'  # Chess Symbols
    r'\U0001FA70-\U0001FAFF'  # Symbols and Pictographs Extended-A
    r'\U0001FB00-\U0001FBFF'  # Symbols for Legacy Computing
    r'\U0001F000-\U0001F02F'  # Mahjong Tiles
    r'\U0001F0A0-\U0001F0FF'  # Playing Cards
    r'\U0001F100-\U0001F2FF'  # Enclosed Alphanumeric / Ideographic Supplement / Flags
    r'\u2600-\u27BF'          # Misc Symbols & Dingbats
    r'\u2300-\u23FF'          # Misc Technical
    r'\u2B00-\u2BFF'          # Misc Symbols and Arrows
    r'\u2190-\u21FF'          # Arrows
    r'\u203C\u2049'          # ‼, ⁉
    r'\u25AA-\u25AB\u25B6\u25C0\u25FB-\u25FE'  # Geometric shapes
    r'\u2934-\u2935'          # ⤴, ⤵
    r'\u3030\u303D\u3297\u3299'  # CJK symbols used as emoji
    r'\uFE0E\uFE0F'          # Variation Selectors
    r'\u200D'                # Zero Width Joiner
    r'\u20E3'                # Combining Enclosing Keycap
    r'\U000E0020-\U000E007F'  # Tag characters
    r']+',
    flags=re.UNICODE,
)

def strip_emoji(name: str) -> str:
    cleaned = re.sub(r'[0-9#*]\uFE0F?\u20E3', '', str(name or ''))
    return EMOJI_PATTERN.sub('', cleaned)

MAX_FILENAME_BYTES = 200

def _truncate_utf8_bytes(text: str, max_bytes: int) -> str:
    if max_bytes <= 0:
        return ""
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")

def safe_name(name: str, is_dir: bool = False, max_bytes: int = MAX_FILENAME_BYTES) -> str:
    clean = strip_emoji(str(name or ('folder' if is_dir else 'file')))
    clean = ''.join(c for c in clean if c not in '<>:"/\\|?*')
    if is_dir:
        clean = re.sub(r'\s+', ' ', clean).strip().strip('.')
        clean = clean or 'folder'
        if max_bytes > 0 and len(clean.encode('utf-8')) > max_bytes:
            digest = hashlib.sha1(clean.encode('utf-8')).hexdigest()[:8]
            budget = max(1, max_bytes - len(f'_{digest}'.encode('utf-8')))
            truncated = _truncate_utf8_bytes(clean, budget).strip().rstrip('.')
            return f'{truncated}_{digest}' if truncated else digest[:max_bytes]
        return clean

    idx = clean.rfind('.')
    if idx > 0:
        stem, ext = clean[:idx], clean[idx:]
    elif idx == 0:
        stem, ext = '', clean
    else:
        stem, ext = clean, ''

    stem = re.sub(r'\s+', ' ', stem).strip().strip('.')
    ext = ext.strip()

    if not stem and not ext:
        return 'file'
    if not stem:
        res = f'file{ext}' if ext.startswith('.') else ext
    else:
        res = f'{stem}{ext}'

    if max_bytes > 0 and len(res.encode('utf-8')) > max_bytes:
        digest = hashlib.sha1(res.encode('utf-8')).hexdigest()[:8]
        if len(ext.encode('utf-8')) > 32:
            stem_for_trunc = res
            eff_ext = ''
        else:
            stem_for_trunc = stem or 'file'
            eff_ext = ext if ext.startswith('.') or not stem else ''
            if not stem and not ext.startswith('.'):
                stem_for_trunc = ext
                eff_ext = ''
        suffix = f'_{digest}{eff_ext}'
        budget = max(1, max_bytes - len(suffix.encode('utf-8')))
        truncated = _truncate_utf8_bytes(stem_for_trunc, budget).strip().rstrip('.')
        if truncated:
            return f'{truncated}{suffix}'
        fallback = f'{digest}{eff_ext}'
        return fallback if len(fallback.encode('utf-8')) <= max_bytes else _truncate_utf8_bytes(fallback, max_bytes)
    return res

_safe_name = safe_name

def _skip_filtered_item(item: dict[str, Any], progress: JobState) -> bool:
    from ..utils.media_converter import should_download_file_item
    options = (progress.payload or {}).get("options") or {} if hasattr(progress, "payload") and isinstance(progress.payload, dict) else {}
    return not should_download_file_item(item, options)


def _skip_optimize_item(item: dict[str, Any], progress: JobState) -> bool:
    options = (progress.payload or {}).get("options") or {} if hasattr(progress, "payload") and isinstance(progress.payload, dict) else {}
    if not options.get("optimize_image"):
        return False

    from ..utils.ai_upscaler import is_upscaled_filename
    from ..utils.image_optimizer import VIDEO_EXTENSIONS
    from ..utils.media_converter import is_auto_convert_enabled, resolve_conversion_decision

    name = str(item.get("name") or item.get("server_filename") or item.get("path") or item.get("id") or "")
    lower_name = name.lower()
    suffix = Path(name).suffix.lower()
    is_archive = lower_name.endswith(ARCHIVE_DOWNLOAD_EXTENSIONS) or (len(suffix) == 4 and suffix[1:].isdigit())
    is_upscale_mode = bool(options.get("upscale"))
    force_reopt = bool(options.get("force_reoptimize"))

    # 1. Always enforce -upscaled skip rules
    if is_upscale_mode:
        if not force_reopt and is_upscaled_filename(name):
            return True
    else:
        if suffix in VIDEO_EXTENSIONS and is_upscaled_filename(name):
            return True
        if suffix in IMAGE_EXTENSIONS and not force_reopt and is_upscaled_filename(name):
            return True

    # 2. When explicit Download File Filter state is present from UI:
    #    - If enabled=True, `_skip_filtered_item` already filtered by user's ticked categories/formats.
    #    - If enabled=False, user turned the filter OFF to allow ALL files through!
    raw_ff = options.get("file_filter") if isinstance(options.get("file_filter"), dict) else options.get("fileFilter")
    if isinstance(raw_ff, dict):
        if not is_upscale_mode and suffix in (".jpg", ".jpeg"):
            if is_auto_convert_enabled(options) and resolve_conversion_decision(item, options)[1]:
                return False
            size = int(item.get("size") or item.get("file_size") or item.get("bytes") or 0)
            if size > 0:
                max_target = int(float(options.get("max_target_mb", 3.0)) * 1024 * 1024)
                return size <= max_target
        return False

    # 3. Legacy fallback when `file_filter` dict is not provided in payload
    if is_upscale_mode:
        if suffix in VIDEO_EXTENSIONS or suffix in IMAGE_EXTENSIONS:
            if options.get("_use_legacy_ncnn") and suffix in (".jpg", ".jpeg"):
                size = int(item.get("size") or item.get("file_size") or item.get("bytes") or 0)
                if size > 0:
                    min_target = int(float(options.get("min_target_mb", 1.0)) * 1024 * 1024)
                    return size >= min_target
            return False
        if options.get("extract") and is_archive:
            return False
        if is_auto_convert_enabled(options) and resolve_conversion_decision(item, options)[1]:
            return False
        return True

    if suffix in VIDEO_EXTENSIONS:
        if is_auto_convert_enabled(options) and resolve_conversion_decision(item, options)[1]:
            return False
        return True

    if suffix not in IMAGE_EXTENSIONS:
        if options.get("extract") and is_archive:
            return False
        if is_auto_convert_enabled(options) and resolve_conversion_decision(item, options)[1]:
            return False
        return True

    if is_auto_convert_enabled(options) and resolve_conversion_decision(item, options)[1]:
        return False
    if suffix not in (".jpg", ".jpeg"):
        return False
    size = int(item.get("size") or item.get("file_size") or item.get("bytes") or 0)
    if not size:
        return False
    max_target = int(float(options.get("max_target_mb", 3.0)) * 1024 * 1024)
    return size <= max_target


def _remember_source_ref(progress: JobState, path: Path, item: dict[str, Any]) -> None:
    refs = getattr(progress, "_source_refs", None)
    if refs is None:
        refs = {}
        setattr(progress, "_source_refs", refs)
    refs[str(path.resolve())] = dict(item)


def copy_tree_files(src: Path, dst: Path) -> list[Path]:
    dst.mkdir(parents=True, exist_ok=True)
    out = []
    for path in src.rglob("*"):
        if path.is_file():
            target = dst / path.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            out.append(target)
    return out
