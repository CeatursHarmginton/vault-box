from __future__ import annotations

import asyncio
import hashlib
import json
import mimetypes
import re
import time
import uuid
import zlib
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx

from .base import BaseProvider, ProviderFailure, _loop_store, dict_lock, is_verify_error, owner_store, safe_name, stream_download, track_client
from ..config import TERABOX_UPLOAD_CONCURRENCY
from ..jobs.progress import JobCancelled, JobState

DEFAULT_HOST = "https://www.terabox.com"
VALIDATION_HOSTS = ("https://www.terabox.com", "https://www.1024terabox.com", "https://www.terabox.app", "https://dm.terabox.com", "https://dm.terabox.app")
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
CONST = {"app_id": "250528", "web": "1", "channel": "dubox", "clienttype": "0"}
PART = 4 * 1024 * 1024
LOCATE_TTL = 600.0
UPLOAD_CONCURRENCY = TERABOX_UPLOAD_CONCURRENCY
JS_PAT = (r"fn%28%22([0-9A-Fa-f]+)%22%29", r'"jsToken"\s*:\s*"([0-9A-Fa-f]+)"', r"jsToken['\"]?\s*[:=]\s*['\"]([0-9A-Fa-f]+)['\"]")
BD_PAT = (r'"bdstoken"\s*:\s*"([0-9a-f]{32})"', r"bdstoken['\"]?\s*[:=]\s*['\"]([0-9a-f]{32})['\"]")
TOKEN_EXPIRED = {"4000020", "4000023", "450016", "460030"}
DLINK_SUFFIXES = ("terabox.com", "nephobox.com")
DLINK_PREFIXES = ("dm", "kul")

_LIVE_TERABOX_SESSIONS: dict[str, dict[str, Any]] = {}
_LIVE_TERABOX_SEQ: dict[str, int] = {}


def _terabox_account_key(credentials: dict[str, Any] | None) -> str:
    if not isinstance(credentials, dict):
        return ""
    return str(credentials.get("account_id") or credentials.get("accountId") or "").strip()


def _iter_active_terabox_jobs() -> list[Any]:
    try:
        from ..jobs.job_manager import job_manager
        return list((getattr(job_manager, "jobs", None) or {}).values())
    except Exception:
        return []


def sync_terabox_live_credentials(credentials: dict[str, Any]) -> bool:
    """Update live TeraBox cookies/tokens from backend Auth-Sync and propagate to active sessions."""
    if not isinstance(credentials, dict):
        return False
    acc_id = _terabox_account_key(credentials)
    cookies = _cookie_dict(credentials)
    jstoken = str(credentials.get("jstoken") or credentials.get("jsToken") or "").strip()
    bdstoken = str(credentials.get("bdstoken") or "").strip()
    region_host = str(credentials.get("region_host") or "").strip().rstrip("/")
    if not cookies and not jstoken and not bdstoken:
        return False
    if acc_id:
        entry = dict(_LIVE_TERABOX_SESSIONS.get(acc_id) or {})
        if cookies:
            merged_ck = dict(entry.get("cookies") or {})
            merged_ck.update(cookies)
            entry["cookies"] = merged_ck
        if jstoken:
            entry["jstoken"] = jstoken
        if bdstoken:
            entry["bdstoken"] = bdstoken
        if region_host:
            entry["region_host"] = region_host
        entry["ts"] = time.time()
        _LIVE_TERABOX_SESSIONS[acc_id] = entry
        _LIVE_TERABOX_SEQ[acc_id] = _LIVE_TERABOX_SEQ.get(acc_id, 0) + 1
    try:
        store = _loop_store("terabox:session")
        for pair in list(store.values()):
            if not (isinstance(pair, tuple) and len(pair) == 2):
                continue
            cred_obj, slot = pair
            if not isinstance(slot, dict):
                continue
            if acc_id and isinstance(cred_obj, dict) and _terabox_account_key(cred_obj) != acc_id:
                continue
            if isinstance(cred_obj, dict):
                if cookies:
                    merged = _cookie_dict(cred_obj)
                    merged.update(cookies)
                    cred_obj["cookies"] = merged
                if jstoken:
                    cred_obj["jstoken"] = jstoken
                if bdstoken:
                    cred_obj["bdstoken"] = bdstoken
                if region_host:
                    cred_obj["region_host"] = region_host
            sess = slot.get("session")
            if sess is not None and hasattr(sess, "apply_credentials"):
                sess.apply_credentials(credentials)
    except RuntimeError:
        pass
    return True

def _dlink_candidates(dlink: str, entry: dict[str, Any] | None = None) -> list[str]:
    """The same dlink pointed at sibling CDN edges.

    A single edge can keep answering `need verify` while its neighbours serve the bytes, so
    each verify round moves the download to the next host in this list.
    """
    parsed = urlparse(dlink)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return [dlink] if dlink else []
    out = [dlink]

    def add(host: str) -> None:
        host = host.strip().lower().rstrip(".")
        if not host or not any(host == s or host.endswith("." + s) for s in DLINK_SUFFIXES):
            return
        mirrored = urlunparse((parsed.scheme, host, parsed.path, parsed.params, parsed.query, parsed.fragment))
        if mirrored not in out:
            out.append(mirrored)

    prefix, _, suffix = parsed.netloc.lower().partition(".")
    if not any(suffix == s or suffix.endswith("." + s) for s in DLINK_SUFFIXES):
        suffix = "terabox.com"
    src = str((entry or {}).get("src_location") or "").strip().lower()
    if src and src.replace("-", "").isalnum():
        for host_suffix in dict.fromkeys([suffix, *DLINK_SUFFIXES]):
            add(f"{src}-d.{host_suffix}")
    for host_suffix in dict.fromkeys([suffix, *DLINK_SUFFIXES]):
        for host_prefix in dict.fromkeys([prefix.removesuffix("-d"), *DLINK_PREFIXES]):
            if host_prefix:
                add(f"{host_prefix}-d.{host_suffix}")
    return out

def _cookie_dict(c: dict[str, Any]) -> dict[str, str]:
    cookies = dict(c.get("cookies") or {})
    raw = str(c.get("cookie") or "")
    for part in raw.split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            cookies[k.strip()] = v.strip()
    if c.get("ndus"):
        cookies["ndus"] = str(c["ndus"])
    return {k: v for k, v in cookies.items() if k and v}

def _first(patterns: tuple[str, ...], text: str) -> str:
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            return m.group(1)
    return ""

def _read_part(path: Path, idx: int, part_size: int) -> bytes:
    with path.open("rb") as fh:
        fh.seek(idx * PART)
        return fh.read(part_size)

def _hashes(path: Path) -> dict[str, Any]:
    file_hash = hashlib.md5()
    slice_hash = hashlib.md5()
    crc = 0
    chunks = []
    left = 256 * 1024
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(PART), b""):
            file_hash.update(chunk)
            crc = zlib.crc32(chunk, crc)
            if left:
                take = min(left, len(chunk))
                slice_hash.update(chunk[:take])
                left -= take
            chunks.append(hashlib.md5(chunk).hexdigest())
    return {"file": file_hash.hexdigest(), "slice": slice_hash.hexdigest(), "crc32": crc & 0xFFFFFFFF, "chunks": chunks or [hashlib.md5(b"").hexdigest()]}

class TeraBoxSession:
    def __init__(self, credentials: dict[str, Any], *, track_clients: bool = False) -> None:
        self.cookies = _cookie_dict(credentials)
        self.base = str(credentials.get("region_host") or DEFAULT_HOST).rstrip("/")
        self.jstoken = str(credentials.get("jstoken") or credentials.get("jsToken") or "")
        self.bdstoken = str(credentials.get("bdstoken") or "")
        self._track_clients = track_clients

    def client(self) -> httpx.AsyncClient:
        """Shared keep-alive client for API calls: saves a TCP+TLS handshake per request."""
        client = getattr(self, "_api_client", None)
        if client is None or getattr(client, "is_closed", False):
            client = httpx.AsyncClient(
                cookies=self.cookies,
                timeout=httpx.Timeout(None, connect=20.0, read=60.0, write=60.0, pool=30.0),
                follow_redirects=True,
                headers={"User-Agent": UA},
            )
            self._api_client = track_client(client) if self._track_clients else client
        return client

    def upload_client(self) -> httpx.AsyncClient:
        """Separate pool for superfile2 parts: no redirect following, wider connection budget."""
        client = getattr(self, "_upload_client", None)
        if client is None or getattr(client, "is_closed", False):
            client = httpx.AsyncClient(
                cookies=self.cookies,
                timeout=httpx.Timeout(None, connect=20.0, read=60.0, write=60.0, pool=30.0),
                headers={"User-Agent": UA},
                limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
            )
            self._upload_client = track_client(client) if self._track_clients else client
        return client

    def apply_credentials(self, credentials: dict[str, Any]) -> None:
        if not isinstance(credentials, dict):
            return
        new_cookies = _cookie_dict(credentials)
        if new_cookies:
            self.cookies.update(new_cookies)
        host = str(credentials.get("region_host") or "").strip().rstrip("/")
        if host:
            self.base = host
        js = str(credentials.get("jstoken") or credentials.get("jsToken") or "").strip()
        if js:
            self.jstoken = js
        bds = str(credentials.get("bdstoken") or "").strip()
        if bds:
            self.bdstoken = bds
        for attr in ("_api_client", "_upload_client"):
            client = getattr(self, attr, None)
            if client is not None and not getattr(client, "is_closed", False):
                for ck, cv in self.cookies.items():
                    client.cookies.set(ck, cv)

    def sync_to_credentials(self, credentials: dict[str, Any]) -> None:
        if not isinstance(credentials, dict):
            return
        if self.cookies:
            merged = _cookie_dict(credentials)
            merged.update(self.cookies)
            credentials["cookies"] = merged
        if self.base:
            credentials["region_host"] = self.base
        if self.jstoken:
            credentials["jstoken"] = self.jstoken
        if self.bdstoken:
            credentials["bdstoken"] = self.bdstoken

    async def aclose(self) -> None:
        for name in ("_api_client", "_upload_client"):
            client = getattr(self, name, None)
            if client is not None and not getattr(client, "is_closed", False):
                await client.aclose()

    def headers(self, *, referer: str = "", json_accept: bool = True) -> dict[str, str]:
        h = {"User-Agent": UA, "Accept": "application/json, text/plain, */*" if json_accept else "text/html,*/*", "Accept-Language": "en-US,en;q=0.9", "Referer": referer or f"{self.base}/main?category=all", "X-Requested-With": "XMLHttpRequest"}
        if not json_accept:
            h.pop("X-Requested-With", None)
        return h

    def params(self, **extra: Any) -> dict[str, str]:
        out = dict(CONST)
        if self.jstoken:
            out["jsToken"] = self.jstoken
        out.update({k: str(v) for k, v in extra.items() if v is not None})
        return out

    async def request_json(self, method: str, url: str, *, context: str, _verified: bool = False, **kw: Any) -> dict[str, Any]:
        resp = None
        for net_attempt in range(3):
            try:
                resp = await self.client().request(method, url, **kw)
                break
            except (httpx.HTTPError, TimeoutError, OSError) as exc:
                if net_attempt < 2:
                    await asyncio.sleep(0.5 * (net_attempt + 1))
                    continue
                failure_code = "UPLOAD_FAILED" if any(token in context for token in ("upload", "precreate", "create folder", "rename", "filemanager")) else "DOWNLOAD_FAILED"
                raise ProviderFailure(failure_code, f"TeraBox network error during {context}: {exc}", {"network_error": True}) from exc
        assert resp is not None
        self.cookies.update({k: v for k, v in resp.cookies.items() if v})
        if resp.status_code in (401, 403):
            raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", f"TeraBox rejected credentials during {context}")
        try:
            data = resp.json()
        except Exception as exc:
            raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", f"TeraBox returned non-JSON during {context}") from exc
        errno = data.get("errno", data.get("errcode"))
        if errno not in (None, 0, "0"):
            code = int(errno) if str(errno).lstrip("-").isdigit() else -1
            errmsg = str(data.get("errmsg") or data.get("msg") or "").strip()
            is_dragdrop = code == 460030 or "dragdrop" in errmsg.lower()
            if (str(code) in TOKEN_EXPIRED or is_dragdrop) and not _verified:
                # What the web client does for "need verify"/token expiry: re-scrape jsToken
                # from the logged-in page and replay the call once with the fresh token.
                await self.bootstrap_tokens(force=True)
                params = kw.get("params")
                if isinstance(params, dict) and self.jstoken:
                    params["jsToken"] = self.jstoken
                return await self.request_json(method, url, context=context, _verified=True, **kw)
            if code in {111, -62, 6, -6, 4000023}:
                raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", f"TeraBox session invalid ({context})", {"errno": code})
            if code in {31034, -32}:
                raise ProviderFailure("PROVIDER_RATE_LIMITED", f"TeraBox rate limited ({context})", {"errno": code})
            if code == -9:
                raise ProviderFailure("SOURCE_FILE_NOT_FOUND", f"TeraBox path not found ({context})")
            if is_dragdrop or is_verify_error({"errno": code, "message": errmsg}):
                # Verification still demanded after a token refresh: recoverable, so the caller
                # retries on a delay instead of failing the whole job.
                raise ProviderFailure("PROVIDER_NEEDS_VERIFY", f"TeraBox wants verification ({context}: errno={code}" + (f", {errmsg}" if errmsg else "") + ")", {"errno": code, "body": data})
            failure_code = "UPLOAD_FAILED" if any(token in context for token in ("upload", "precreate", "create folder", "rename", "filemanager")) else "DOWNLOAD_FAILED"
            detail = f"errno={code}" + (f", {errmsg}" if errmsg else "")
            raise ProviderFailure(failure_code, f"TeraBox API error ({context}: {detail})", {"errno": code, "body": data})
        return data

    async def bootstrap_tokens(self, *, force: bool = False) -> None:
        lock = getattr(self, "_token_lock", None)
        if lock is None:
            lock = asyncio.Lock()
            self._token_lock = lock
        async with lock:
            if self.jstoken and self.bdstoken and not force:
                return
            resp = await self.client().get(f"{self.base}/main?category=all", timeout=30, headers=self.headers(json_accept=False))
            self.cookies.update({k: v for k, v in resp.cookies.items() if v})
            html = resp.text
            self.jstoken = ("" if force else self.jstoken) or _first(JS_PAT, html)
            self.bdstoken = ("" if force else self.bdstoken) or _first(BD_PAT, html)

    async def ready(self) -> None:
        if not self.cookies.get("ndus"):
            raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "TeraBox ndus cookie missing")
        hosts = [self.base, *[h for h in VALIDATION_HOSTS if h != self.base]]
        for host in hosts:
            try:
                data = await self.request_json("GET", f"{host}/passport/get_info", context="get_info", params=self.params(), headers=self.headers(referer=f"{host}/main?category=all"))
                if "data" in data:
                    self.base = host
                    break
            except ProviderFailure:
                continue
        await self.bootstrap_tokens()

class TeraBoxProvider(BaseProvider):
    name = "terabox"

    def _folder_locks(self, owner: Any) -> dict[Any, asyncio.Lock]:
        return owner_store(f"{self.name}:folders", owner).setdefault("locks", {})

    def _folder_cache(self, owner: Any) -> dict[Any, str]:
        return owner_store(f"{self.name}:folders", owner).setdefault("cache", {})

    async def _session(self, credentials: dict[str, Any]) -> TeraBoxSession:
        """One ready() session per (job loop, credentials): skips get_info + token scrape per file."""
        store = owner_store(f"{self.name}:session", credentials)
        async with dict_lock(store.setdefault("locks", {}), "session"):
            s = store.get("session")
            if s is None:
                s = TeraBoxSession(credentials, track_clients=True)
                await s.ready()
                store["session"] = s
            return s

    async def _refresh_web_session(self, credentials: dict[str, Any]) -> bool:
        """Refresh TeraBox web cookies/jsToken/bdstoken (local HTTP first, then backend Auth-Sync)."""
        if not isinstance(credentials, dict):
            return False
        refresh_state = owner_store(f"{self.name}:web_refresh", credentials)
        inflight = refresh_state.get("task")
        if isinstance(inflight, asyncio.Task) and not inflight.done():
            try:
                return await asyncio.shield(inflight)
            except Exception:
                return False

        async def _do_refresh() -> bool:
            acc_id = _terabox_account_key(credentials)
            old_ndus = str(_cookie_dict(credentials).get("ndus") or "")
            old_js = str(credentials.get("jstoken") or credentials.get("jsToken") or "")

            if acc_id:
                live = _LIVE_TERABOX_SESSIONS.get(acc_id)
                if isinstance(live, dict):
                    live_ck = live.get("cookies") or {}
                    live_js = str(live.get("jstoken") or "")
                    if (live_ck.get("ndus") and live_ck.get("ndus") != old_ndus) or (live_js and live_js != old_js):
                        store = owner_store(f"{self.name}:session", credentials)
                        s = store.get("session")
                        if s is not None:
                            s.apply_credentials(live)
                            s.sync_to_credentials(credentials)
                        else:
                            if live_ck:
                                credentials["cookies"] = dict(live_ck)
                            if live_js:
                                credentials["jstoken"] = live_js
                            if live.get("bdstoken"):
                                credentials["bdstoken"] = live["bdstoken"]
                            if live.get("region_host"):
                                credentials["region_host"] = live["region_host"]
                        return True

            store = owner_store(f"{self.name}:session", credentials)
            s = store.get("session")
            if s is None:
                s = TeraBoxSession(credentials, track_clients=True)
                store["session"] = s
            else:
                s.apply_credentials(credentials)

            local_ok = False
            try:
                await s.bootstrap_tokens(force=True)
                await s.ready()
                if s.cookies.get("ndus") and s.jstoken:
                    s.sync_to_credentials(credentials)
                    sync_terabox_live_credentials(credentials)
                    local_ok = True
            except Exception:
                local_ok = False

            if local_ok:
                return True

            if not acc_id:
                return False

            matching_jobs = [
                j for j in _iter_active_terabox_jobs()
                if str(getattr(j, "status", "")).lower() not in {"completed", "failed", "cancelled"}
            ]
            if not matching_jobs:
                return False

            start_seq = _LIVE_TERABOX_SEQ.get(acc_id, 0)
            nonce = uuid.uuid4().hex[:12]
            req_obj = {"provider": "terabox", "accountId": acc_id, "nonce": nonce, "ts": time.time()}
            for j in matching_jobs:
                j.auth_refresh_request = req_obj
                j.updated_at = time.time()
            try:
                for _ in range(75):
                    await asyncio.sleep(0.2)
                    if _LIVE_TERABOX_SEQ.get(acc_id, 0) > start_seq:
                        live = _LIVE_TERABOX_SESSIONS.get(acc_id)
                        if isinstance(live, dict):
                            s.apply_credentials(live)
                            s.sync_to_credentials(credentials)
                            return True
            finally:
                for j in matching_jobs:
                    if isinstance(getattr(j, "auth_refresh_request", None), dict) and j.auth_refresh_request.get("nonce") == nonce:
                        j.auth_refresh_request = None
                        j.updated_at = time.time()
            return False

        task = asyncio.create_task(_do_refresh())
        refresh_state["task"] = task
        try:
            return await asyncio.shield(task)
        finally:
            if refresh_state.get("task") is task:
                refresh_state.pop("task", None)

    async def validate_credentials(self, credentials: dict[str, Any]) -> dict[str, Any]:
        s = TeraBoxSession(credentials)
        try:
            await s.ready()
            return {"ok": True, "region_host": s.base}
        finally:
            await s.aclose()

    async def list_files(self, credentials: dict[str, Any], path_or_id: str) -> dict[str, Any]:
        s = TeraBoxSession(credentials)
        try:
            await s.ready()
            items: list[dict[str, Any]] = []
            page = 1
            page_size = 1000
            while True:
                data = await s.request_json("GET", f"{s.base}/api/list", context=f"list {path_or_id} page={page}", params=s.params(order="time", desc=1, dir=path_or_id or "/", num=page_size, page=page, showempty=0), headers=s.headers())
                page_items = data.get("list") or []
                for i in page_items:
                    items.append({
                        "id": i.get("path"),
                        "path": i.get("path"),
                        "name": i.get("server_filename"),
                        "type": "folder" if i.get("isdir") else "file",
                        "size": i.get("size", 0),
                    })
                if len(page_items) < page_size:
                    break
                page += 1
            return {"items": items}
        finally:
            await s.aclose()

    async def _dlink(self, s: TeraBoxSession, path: str) -> dict[str, Any]:
        data = await s.request_json("GET", f"{s.base}/api/filemetas", context=f"filemetas {path}", params=s.params(target=json.dumps([path], ensure_ascii=False), dlink=1), headers=s.headers())
        info = (data.get("info") or [{}])[0]
        if not info.get("dlink"):
            raise ProviderFailure("SOURCE_FILE_NOT_FOUND", f"TeraBox file not found: {path}")
        return info

    async def _resolve_file_paths(self, credentials: dict[str, Any], ref: dict[str, Any]) -> list[str]:
        path = str(ref.get("path") or ref.get("id") or "")
        if not path:
            raise ProviderFailure("SOURCE_FILE_NOT_FOUND", "TeraBox path missing")
        return [path]

    async def _create_folder(self, s: TeraBoxSession, path: str) -> None:
        p = PurePosixPath(path)
        parent = str(p.parent) or "/"
        name = p.name
        # Serialize folder creation per session so parallel upload workers do not burst /api/create together.
        create_lock = dict_lock(owner_store(f"{self.name}:create_lock", s), "create")
        async with create_lock:
            for attempt in range(4):
                try:
                    await s.request_json(
                        "POST",
                        f"{s.base}/api/create",
                        context=f"create folder {path}",
                        params=s.params(a="commit"),
                        data={"path": path, "isdir": "1", "block_list": "[]"},
                        headers={**s.headers(), "Content-Type": "application/x-www-form-urlencoded"},
                    )
                    return
                except ProviderFailure as exc:
                    if exc.code == "INVALID_PROVIDER_CREDENTIALS":
                        raise
                    text = f"{exc.message} {exc.details}".lower()
                    errno = (exc.details or {}).get("errno")
                    if errno == -8 or any(token in text for token in ("repeat", "exist", "already", "-8")):
                        return
                    try:
                        if name and await self._find_child_folder(s, parent, name):
                            return
                    except Exception:
                        pass
                    if attempt >= 3:
                        raise
                    if (
                        exc.code in {"PROVIDER_NEEDS_VERIFY", "PROVIDER_RATE_LIMITED"}
                        or is_verify_error({"errno": errno, "message": exc.message})
                    ) and hasattr(s, "bootstrap_tokens"):
                        try:
                            await s.bootstrap_tokens(force=True)
                        except Exception:
                            pass
                    delay = (1.2 if exc.code == "PROVIDER_RATE_LIMITED" else 0.5) * (attempt + 1)
                    await asyncio.sleep(delay)
                except (httpx.HTTPError, TimeoutError, OSError) as exc:
                    try:
                        if name and await self._find_child_folder(s, parent, name):
                            return
                    except Exception:
                        pass
                    if attempt >= 3:
                        raise ProviderFailure("UPLOAD_FAILED", f"TeraBox create folder network error ({path}): {exc}") from exc
                    await asyncio.sleep(0.5 * (attempt + 1))

    async def _find_child_folder(self, s: TeraBoxSession, parent: str, name: str) -> str:
        page_size = 1000
        for page in range(1, 11):
            ctx = f"list {parent}" if page == 1 else f"list {parent} page={page}"
            data: dict[str, Any] | None = None
            for attempt in range(3):
                try:
                    data = await s.request_json(
                        "GET",
                        f"{s.base}/api/list",
                        context=ctx,
                        params=s.params(order="time", desc=1, dir=parent or "/", num=page_size, page=page, showempty=0),
                        headers=s.headers(),
                    )
                    break
                except ProviderFailure as exc:
                    if exc.code in {"INVALID_PROVIDER_CREDENTIALS", "SOURCE_FILE_NOT_FOUND"} or attempt >= 2:
                        raise
                    if exc.code == "PROVIDER_NEEDS_VERIFY" and hasattr(s, "bootstrap_tokens"):
                        try:
                            await s.bootstrap_tokens(force=True)
                        except Exception:
                            pass
                    await asyncio.sleep(0.5 * (attempt + 1))
                except (httpx.HTTPError, TimeoutError, OSError):
                    if attempt >= 2:
                        raise
                    await asyncio.sleep(0.5 * (attempt + 1))
            page_items = (data or {}).get("list") or []
            for item in page_items:
                if item.get("isdir") and item.get("server_filename") == name and item.get("path"):
                    return str(item["path"])
            if len(page_items) < page_size:
                break
        return ""

    async def _ensure_relative_parent(self, s: TeraBoxSession, parent: str, relative_path: str) -> str:
        cache = self._folder_cache(s)
        locks = self._folder_locks(s)
        current = parent.rstrip("/") or "/"
        clean_rel = str(relative_path or "").replace("\\", "/")
        parent_rel = PurePosixPath(clean_rel).parent.as_posix()
        for part in [p for p in parent_rel.split("/") if p and p != "."]:
            key = (current, part)
            known = cache.get(key)
            if known:
                current = known
                continue
            # Single-flight per (parent, name): concurrent uploads must not create the same folder twice.
            async with dict_lock(locks, key):
                known = cache.get(key)
                if not known:
                    known = await self._find_child_folder(s, current, part)
                    if not known:
                        known = f"{current}/{part}" if current != "/" else f"/{part}"
                        await self._create_folder(s, known)
                    cache[key] = known
            current = known
        return current

    async def download_file(self, credentials: dict[str, Any], file_ref: dict[str, Any], local_path: Path, progress: JobState) -> Path:
        s = await self._session(credentials)
        path = (await self._resolve_file_paths(credentials, file_ref))[0]
        file_ref["path"] = path
        meta = await self._dlink(s, path)
        name = file_ref.get("name") or meta.get("server_filename") or PurePosixPath(path).name
        dest = (local_path / safe_name(name)) if (local_path.is_dir() or not local_path.suffix) else local_path
        progress.set(step="downloading", current_file=dest.name)

        def dl_headers() -> dict[str, str]:
            # Referer matters: without it the CDN is markedly more likely to answer the dlink
            # with `need verify` instead of bytes.
            return {
                "User-Agent": UA,
                "Referer": f"{s.base}/",
                "Accept": "*/*",
                "Cookie": "; ".join(f"{k}={v}" for k, v in s.cookies.items()),
            }

        async def verify(round_index: int) -> dict[str, Any]:
            """Re-verify the session the way the web client does, then hand back a fresh link.

            Round 0 retries the freshly issued dlink (new jsToken + cookies); later rounds move
            to a sibling CDN edge, since one edge can keep refusing what its neighbours serve.
            """
            await s.bootstrap_tokens(force=True)
            fresh = await self._dlink(s, path)
            urls = _dlink_candidates(str(fresh.get("dlink") or meta.get("dlink") or ""), fresh)
            return {"url": urls[min(round_index, len(urls) - 1)], "headers": dl_headers()}

        return await stream_download(str(meta["dlink"]), dest, progress, headers=dl_headers(), on_verify=verify)

    async def _upload_hosts(self, s: TeraBoxSession) -> list[str]:
        """locateupload is session-wide, not per-file: resolve it once per job (TTL 10 min)."""
        store = owner_store(f"{self.name}:locate", s)
        async with dict_lock(store.setdefault("locks", {}), "locate"):
            cached = store.get("hosts")
            if cached and time.monotonic() - float(store.get("at") or 0) < LOCATE_TTL:
                return list(cached)
            hosts = await self._locate_upload_hosts(s)
            store["hosts"] = list(hosts)
            store["at"] = time.monotonic()
            return list(hosts)

    async def _locate_upload_hosts(self, s: TeraBoxSession) -> list[str]:
        hosts = []
        try:
            prefix = (urlparse(s.base).hostname or "").split(".", 1)[0]
            # "www-d.terabox.com" does not resolve; only region prefixes (dm, jp, ...) have a -d host.
            if prefix and prefix != "www":
                hosts.append(f"https://{prefix}-d.terabox.com")
        except Exception:
            pass
        hosts.extend(["https://d.terabox.com", "https://dm-d.terabox.com"])
        seen: set[str] = set()
        client = s.client()
        for host in hosts:
            if host in seen:
                continue
            seen.add(host)
            try:
                resp = await client.get(
                    f"{host}/rest/2.0/pcs/file",
                    params={"method": "locateupload"},
                    timeout=5,
                    headers={**s.headers(referer=f"{s.base}/vietnamese/main?category=all"), "Content-Type": "application/json;charset=UTF-8"},
                )
                s.cookies.update({k: v for k, v in resp.cookies.items() if v})
                payload = resp.json()
            except Exception:
                continue
            host_value = payload.get("host")
            if host_value:
                return [f"https://{str(host_value).removeprefix('https://').removeprefix('http://').strip('/')}"]
            servers = [str(item) for item in (payload.get("server") or []) if item]
            if servers:
                return [f"https://{server.removeprefix('https://').removeprefix('http://').strip('/')}" for server in servers]
        return ["https://dm1-cdata.terabox.com", "https://dm2-cdata.terabox.com", "https://kul-cdata.terabox.com"]

    async def _precreate_upload(self, s: TeraBoxSession, remote_path: str, parent: str, size: int, hashes: dict[str, Any], rtype: str = "2") -> dict[str, Any]:
        form = {
            "path": remote_path,
            "autoinit": "1",
            "target_path": parent,
            "block_list": json.dumps(hashes["chunks"]),
            "size": str(size),
            "rtype": rtype,
            "file_limit_switch_v34": "true",
            "g_identity": "",
            "local_mtime": "0",
            "content-md5": hashes["file"],
            "slice-md5": hashes["slice"],
            "content-crc32": str(hashes["crc32"]),
        }
        last: dict[str, Any] = {}
        for attempt in range(4):
            try:
                resp = await s.client().post(
                    f"{s.base}/api/precreate",
                    params=s.params(jsToken=s.jstoken),
                    data=form,
                    headers={**s.headers(), "Content-Type": "application/x-www-form-urlencoded"},
                )
            except (httpx.HTTPError, TimeoutError, OSError) as exc:
                if attempt < 3:
                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                raise ProviderFailure("UPLOAD_FAILED", f"TeraBox precreate network error ({remote_path}): {exc}") from exc
            s.cookies.update({k: v for k, v in resp.cookies.items() if v})
            try:
                payload = resp.json()
            except Exception as exc:
                if attempt < 3:
                    if hasattr(s, "bootstrap_tokens"):
                        try:
                            await s.bootstrap_tokens(force=True)
                        except Exception:
                            pass
                    await asyncio.sleep(0.4 * (attempt + 1))
                    continue
                raise ProviderFailure("UPLOAD_FAILED", f"TeraBox returned non-JSON during precreate {remote_path}") from exc
            last = payload
            errno = str(payload.get("errno", payload.get("errcode", "")))
            errmsg = str(payload.get("errmsg") or payload.get("msg") or "").strip()
            code = int(errno) if errno.lstrip("-").isdigit() else -1
            if resp.status_code in (401, 403):
                raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", f"TeraBox rejected credentials during precreate {remote_path}")
            if resp.status_code >= 400:
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                    await asyncio.sleep(0.8 * (attempt + 1))
                    continue
                raise ProviderFailure("UPLOAD_FAILED", f"TeraBox precreate HTTP {resp.status_code}", {"body": resp.text[:300]})
            if payload.get("errno", payload.get("errcode")) not in (None, 0, "0"):
                if code in {111, -62, 6, -6, 4000023}:
                    if attempt == 0 and hasattr(s, "bootstrap_tokens"):
                        try:
                            await s.bootstrap_tokens(force=True)
                            await asyncio.sleep(0.4)
                            continue
                        except Exception:
                            pass
                    raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "TeraBox session invalid (precreate)", {"errno": code, "body": payload})
                if code in {31034, -32}:
                    raise ProviderFailure("PROVIDER_RATE_LIMITED", "TeraBox rate limited (precreate)", {"errno": code, "body": payload})
                verify_err = errno in TOKEN_EXPIRED or is_verify_error({"errno": code, "message": errmsg})
                if attempt < 3:
                    if verify_err and hasattr(s, "bootstrap_tokens"):
                        try:
                            await s.bootstrap_tokens(force=True)
                        except Exception:
                            pass
                    await asyncio.sleep((0.8 if verify_err else 0.5) * (attempt + 1))
                    continue
                detail = f"errno={code}" + (f", {errmsg}" if errmsg else "")
                if is_verify_error({"errno": code, "message": errmsg}):
                    raise ProviderFailure("PROVIDER_NEEDS_VERIFY", f"TeraBox precreate wants verification ({detail})", {"errno": code, "body": payload})
                raise ProviderFailure("UPLOAD_FAILED", f"TeraBox precreate failed ({detail})", {"errno": code, "body": payload})
            return payload
        raise ProviderFailure("UPLOAD_FAILED", "TeraBox precreate failed", {"body": last})

    async def _upload_part(self, client: httpx.AsyncClient, s: TeraBoxSession, host: str, local_path: Path, remote_path: str, upload_id: str, idx: int, part_size: int, mime: str) -> None:
        data = await asyncio.to_thread(_read_part, local_path, idx, part_size)
        base_host = urlparse(s.base)
        origin = f"{base_host.scheme}://{base_host.netloc}" if base_host.netloc else s.base
        try:
            resp = await client.post(
                f"{host}/rest/2.0/pcs/superfile2",
                params={**CONST, "method": "upload", "path": remote_path, "uploadid": upload_id, "partseq": str(idx)},
                files={"file": ("blob", data, mime)},
                headers={"Origin": origin, "Referer": f"{origin}/", "Accept": "*/*"},
            )
        except (httpx.HTTPError, TimeoutError, OSError) as exc:
            raise ProviderFailure("UPLOAD_FAILED", f"TeraBox upload part {idx} network error on {host}: {exc}", {"network_error": True}) from exc
        s.cookies.update({k: v for k, v in resp.cookies.items() if v})
        if resp.status_code >= 400:
            raise ProviderFailure("UPLOAD_FAILED", f"TeraBox upload part {idx} failed HTTP {resp.status_code}", {"status": resp.status_code, "body": resp.text[:200]})
        try:
            payload = resp.json()
        except Exception as exc:
            raise ProviderFailure("UPLOAD_FAILED", f"TeraBox upload part {idx} returned non-JSON") from exc
        errno = payload.get("errno") if payload.get("errno") is not None else payload.get("error_code")
        if errno not in (None, 0, "0"):
            if str(errno) in TOKEN_EXPIRED:
                await s.bootstrap_tokens(force=True)
            raise ProviderFailure("UPLOAD_FAILED", f"TeraBox upload part {idx} failed", {"errno": errno, "body": payload})

    async def _upload_parts(self, s: TeraBoxSession, host: str, local_path: Path, remote_path: str, upload_id: str, size: int, mime: str, progress: JobState, concurrency: int) -> None:
        part_sizes = [0] if size == 0 else [min(PART, size - off) for off in range(0, size, PART)]
        sem = asyncio.Semaphore(max(1, int(concurrency or 1)))
        lock = asyncio.Lock()
        client = s.upload_client()

        async def run(idx: int, part_size: int) -> None:
            async with sem:
                last: ProviderFailure | None = None
                for attempt in range(4):
                    progress.check_cancelled()
                    try:
                        await self._upload_part(client, s, host, local_path, remote_path, upload_id, idx, part_size, mime)
                        async with lock:
                            progress.add_bytes(part_size, size, "upload", remote_path)
                        return
                    except ProviderFailure as exc:
                        last = exc
                        if attempt < 3:
                            if exc.details.get("status") in (401, 403) and hasattr(s, "bootstrap_tokens"):
                                try:
                                    await s.bootstrap_tokens(force=True)
                                except Exception:
                                    pass
                            await asyncio.sleep((1.0 if exc.details.get("status") == 403 else 0.5) * (attempt + 1))
                raise last or ProviderFailure("UPLOAD_FAILED", f"TeraBox upload part {idx} failed")

        await asyncio.gather(*(run(i, part_size) for i, part_size in enumerate(part_sizes)))

    async def upload_file(self, credentials: dict[str, Any], local_path: Path, target_ref: dict[str, Any], progress: JobState) -> dict[str, Any]:
        s = await self._session(credentials)
        rel = str(target_ref.get("relative_path") or local_path.name)
        parent = await self._ensure_relative_parent(s, str(target_ref.get("id") or target_ref.get("path") or "/"), rel)
        name = Path(rel).name
        remote_path = f"{parent}/{name}" if parent != "/" else f"/{name}"
        size = local_path.stat().st_size
        hashes = await asyncio.to_thread(_hashes, local_path)
        progress.set(step="uploading", current_file=name)
        
        options = progress.payload.get("options") or {}
        replace = bool(options.get("replace"))
        rtype = "3" if replace else "2"
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        part_count = 1 if size == 0 else (size + PART - 1) // PART
        thread_count = int(options.get("upload_threads") or options.get("uploadThreads") or options.get("download_threads") or options.get("threads_per_item") or options.get("downloadThreads") or UPLOAD_CONCURRENCY)
        ladder = tuple(dict.fromkeys((thread_count, UPLOAD_CONCURRENCY, 16, 8, 4, 2, 1))) if part_count > 1 else (thread_count,)

        hosts_base = await self._upload_hosts(s)
        fallback_hosts = [
            "https://c-jp.terabox.com",
            "https://c-us.terabox.com",
            "https://dm1-cdata.terabox.com",
            "https://dm2-cdata.terabox.com",
        ]
        for fb_h in fallback_hosts:
            if fb_h not in hosts_base:
                hosts_base.append(fb_h)
        async def _precreate_with_refresh() -> tuple[TeraBoxSession, dict[str, Any]]:
            nonlocal s
            for pre_attempt in range(2):
                try:
                    return s, await self._precreate_upload(s, remote_path, parent, size, hashes, rtype=rtype)
                except ProviderFailure as exc:
                    err_no = (exc.details or {}).get("errno")
                    msg_low = exc.message.lower()
                    recoverable_auth = (
                        exc.code in {"INVALID_PROVIDER_CREDENTIALS", "PROVIDER_NEEDS_VERIFY", "PROVIDER_TOKEN_EXPIRED"}
                        or err_no == 460030
                        or "dragdrop" in msg_low
                    )
                    if pre_attempt == 0 and recoverable_auth:
                        refreshed = await self._refresh_web_session(credentials)
                        s = await self._session(credentials)
                        if refreshed:
                            s.apply_credentials(credentials)
                            continue
                    raise
            raise ProviderFailure("UPLOAD_FAILED", f"TeraBox precreate failed: {remote_path}")

        for upload_round in range(2):
            s, pre = await _precreate_with_refresh()
            upload_id = pre.get("uploadid") or pre.get("upload_id")
            if not upload_id:
                raise ProviderFailure("UPLOAD_FAILED", "TeraBox precreate did not return uploadid")
            last = ""
            uploaded = False
            round_hosts = hosts_base if upload_round == 0 or len(hosts_base) <= 1 else (hosts_base[1:] + hosts_base[:1])
            for index, host in enumerate(round_hosts):
                progress.set(step="uploading", current_file=name)
                if index:
                    # A different host will not accept the previous host's uploadid.
                    s, pre = await _precreate_with_refresh()
                    upload_id = pre.get("uploadid") or pre.get("upload_id") or upload_id
                for concurrency in ladder:
                    try:
                        await self._upload_parts(s, host, local_path, remote_path, str(upload_id), size, mime, progress, concurrency)
                        uploaded = True
                        break
                    except (JobCancelled, asyncio.CancelledError):
                        raise
                    except ProviderFailure as exc:
                        last = exc.message
                        if exc.code in ("INVALID_PROVIDER_CREDENTIALS", "PROVIDER_RATE_LIMITED"):
                            raise
                        if exc.details.get("status") in (401, 403) or exc.details.get("network_error"):
                            # Host rejected or timed out/dropped this upload; switch host immediately instead of retrying all concurrency levels
                            break
                    except Exception as exc:
                        last = str(exc)
                if uploaded:
                    break
            if not uploaded:
                raise ProviderFailure("UPLOAD_FAILED", f"TeraBox upload parts failed: {last}")
            created: dict[str, Any] | None = None
            reupload_superfile = False
            superfile_retried = False
            for create_attempt in range(3):
                try:
                    created = await s.request_json("POST", f"{s.base}/api/create", context=f"upload create {remote_path}", params=s.params(a="commit"), data={
                        "path": remote_path, "size": str(size), "isdir": "0", "uploadid": str(upload_id), "target_path": parent, "block_list": json.dumps(hashes["chunks"]), "content-md5": hashes["file"], "slice-md5": hashes["slice"], "content-crc32": str(hashes["crc32"]), "rtype": rtype, "local_mtime": "0",
                    }, headers={**s.headers(), "Content-Type": "application/x-www-form-urlencoded"})
                    break
                except ProviderFailure as exc:
                    err_no = (exc.details or {}).get("errno")
                    msg_low = exc.message.lower()
                    is_superfile_err = err_no == 10 or "create super file failed" in msg_low
                    if is_superfile_err:
                        if not superfile_retried:
                            superfile_retried = True
                            await asyncio.sleep(1.0)
                            continue
                        if upload_round == 0:
                            progress.log(f"[TeraBox] create super file failed (errno=10) on {name}; retrying with fresh uploadid...")
                            reupload_superfile = True
                            break
                    recoverable_auth = (
                        exc.code in {"PROVIDER_NEEDS_VERIFY", "INVALID_PROVIDER_CREDENTIALS", "PROVIDER_TOKEN_EXPIRED"}
                        or err_no == 460030
                        or "dragdrop" in msg_low
                    )
                    if create_attempt < 2 and recoverable_auth:
                        refreshed = await self._refresh_web_session(credentials)
                        s = await self._session(credentials)
                        if refreshed:
                            s.apply_credentials(credentials)
                        await asyncio.sleep(0.8 * (create_attempt + 1))
                        continue
                    raise
            if reupload_superfile:
                await asyncio.sleep(1.0)
                continue
            if isinstance(created, dict):
                created.setdefault("path", remote_path)
                created.setdefault("name", name)
            return created or {}
        raise ProviderFailure("UPLOAD_FAILED", f"TeraBox upload create failed: {remote_path}")

    async def replace_file(self, credentials: dict[str, Any], local_path: Path, source_ref: dict[str, Any], progress: JobState) -> dict[str, Any]:
        relay = source_ref.get("relay") if isinstance(source_ref.get("relay"), dict) else {}
        source_path = str(source_ref.get("path") or source_ref.get("id") or relay.get("sourcePath") or relay.get("sourceId") or "")
        if not source_path:
            raise ProviderFailure("SOURCE_FILE_NOT_FOUND", "TeraBox source path missing")
        parent = str(PurePosixPath(source_path).parent)
        parent = "/" if parent == "." else parent
        old_name = PurePosixPath(source_path).name
        raw_new_name = str(source_ref.get("name") or local_path.name or old_name).strip()
        from ..utils.ai_upscaler import is_upscaled_filename
        keep_upscaled_name = is_upscaled_filename(raw_new_name)
        new_name = safe_name(raw_new_name) if (keep_upscaled_name and raw_new_name) else old_name
        options = progress.payload.setdefault("options", {})
        old_replace = options.get("replace")
        options["replace"] = True
        try:
            await self.upload_file(credentials, local_path, {"id": parent, "relative_path": new_name}, progress)
        finally:
            if old_replace is None:
                options.pop("replace", None)
            else:
                options["replace"] = old_replace
        renamed = new_name != old_name
        if renamed:
            try:
                await self.delete_file(credentials, {"path": source_path})
            except Exception as exc:
                progress.log(f"[TeraBox] Uploaded {new_name}, warning deleting old {old_name}: {exc}")
        return {"ok": True, "old_path": source_path, "new_name": new_name, "renamed": renamed}

    async def delete_file(self, credentials: dict[str, Any], file_ref: dict[str, Any]) -> dict[str, Any]:
        s = await self._session(credentials)
        path = str(file_ref.get("path") or file_ref.get("id") or "")
        if not path:
            return {"ok": False, "error": "Path missing"}
        try:
            return await s.request_json(
                "POST",
                f"{s.base}/api/filemanager",
                context=f"delete {path}",
                params=s.params(opera="delete"),
                data={"filelist": json.dumps([path], ensure_ascii=False)},
                headers={**s.headers(), "Content-Type": "application/x-www-form-urlencoded"}
            )
        finally:
            await s.aclose()

    async def resolve_item_parent_id(self, credentials: dict[str, Any], item: dict[str, Any]) -> str | None:
        if not isinstance(item, dict):
            return None
        relay = item.get("relay") if isinstance(item.get("relay"), dict) else {}
        meta_obj = item.get("meta") if isinstance(item.get("meta"), dict) else {}
        known = str(
            relay.get("parent_id")
            or item.get("real_parent_id")
            or item.get("parent_id")
            or item.get("parentId")
            or meta_obj.get("real_parent_id")
            or meta_obj.get("parent_id")
            or meta_obj.get("parentId")
            or ""
        ).strip()
        if known and known != "*":
            return known
        raw_path = str(relay.get("sourcePath") or item.get("path") or item.get("id") or "").replace("\\", "/").strip()
        if raw_path.startswith("/") and raw_path != "/":
            parent = str(PurePosixPath(raw_path.rstrip("/")).parent)
            return parent if parent and parent != "." else "/"
        if item.get("parent_is_root") or meta_obj.get("parent_is_root") or relay.get("parent_is_root"):
            return "/"
        return None


