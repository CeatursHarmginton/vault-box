from __future__ import annotations

import json
import base64
import hashlib
import mimetypes
import os
import shutil
import time
import unicodedata
import asyncio
import uuid
import weakref
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlencode

import httpx

from .base import BaseProvider, ProviderFailure, _loop_store, dict_lock, owner_store, safe_name, shared_client, stream_download
from ..jobs.progress import JobState

DRIVE_API = "https://www.googleapis.com/drive/v3"
DRIVE_UPLOAD_API = "https://www.googleapis.com/upload/drive/v3"
DRIVE_WEB_FILES_API = "https://clients6.google.com/drive/v2internal"
DRIVE_WEB_UPLOAD_API = "https://clients6.google.com/upload/drive/v2internal"
DRIVE_USERCONTENT = "https://drive.usercontent.google.com"
DRIVE_WEB_ORIGIN = "https://drive.google.com"
DRIVE_WEB_API_KEY = "AIzaSyD_InbmSFufIEps5UAt2NmB_3LvBH3Sz_8"
DRIVE_CLIENT_VERSION = "drive.web-frontend_20260824.12_p0"
DRIVE_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/149.0.0.0 Safari/537.36"
)
DRIVE_KEY_HOST_ORDER = (
    "drivefrontend-pa.clients6.google.com",
    "workspacevideo-pa.clients6.google.com",
    "blobcomments-pa.clients6.google.com",
    "clients6.google.com",
)
FOLDER_MIME = "application/vnd.google-apps.folder"
EXPORT_MIME_BY_GOOGLE_TYPE = {
    "application/vnd.google-apps.document": ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", ".docx"),
    "application/vnd.google-apps.spreadsheet": ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", ".xlsx"),
    "application/vnd.google-apps.presentation": ("application/vnd.openxmlformats-officedocument.presentationml.presentation", ".pptx"),
    "application/vnd.google-apps.drawing": ("application/pdf", ".pdf"),
}
FIELDS = "id,name,mimeType,size,parents,webContentLink,webViewLink"
CHUNK = 8 * 1024 * 1024
WEB_MULTIPART_MAX = 5 * 1024 * 1024
API_MULTIPART_MAX = 5 * 1024 * 1024
DRIVE_MOUNT = Path(os.environ.get("COLAB_DRIVE_MOUNT", "/content/drive/MyDrive"))

def _read_at(fh: Any, offset: int, length: int) -> bytes:
    fh.seek(offset)
    return fh.read(length)

def _q_escape(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace("'", "\\'")

def _multipart_body(boundary: str, metadata: str, mime: str, raw: bytes, *, as_base64: bool = False) -> bytes:
    encoding = "content-transfer-encoding: base64\r\n" if as_base64 else ""
    payload = base64.b64encode(raw) if as_base64 else raw
    return b"".join([
        f"--{boundary}\r\ncontent-type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8"),
        metadata.encode("utf-8"),
        f"\r\n--{boundary}\r\n{encoding}content-type: {mime}\r\n\r\n".encode("utf-8"),
        payload,
        f"\r\n--{boundary}--\r\n".encode("utf-8"),
    ])

def _clean_id(raw: Any) -> str:
    s = str(raw or "").strip()
    if s.startswith("id:"):
        s = s[3:].strip()
    return s

def _relative_folder_parts(relative_path: str) -> list[str]:
    rel = str(relative_path or "").replace("\\", "/").strip("/")
    parent = PurePosixPath(rel).parent
    return [safe_name(part) for part in parent.parts if part and part not in (".", "..")]

_API_KEY_ERROR_MARKERS = (
    "api_key_http_referrer_blocked",
    "api_key_invalid",
    "api_key_service_blocked",
    "requests from referer",
    "api key not valid",
    "drive frontend private api",
    "has not been used in project",
    "is disabled. enable it by visiting",
    "drivefrontend-pa.googleapis.com",
    "api keys are not supported",
)

_RATE_LIMIT_MARKERS = (
    "ratelimitexceeded",
    "userratelimitexceeded",
    "sharingratelimitexceeded",
    "quotaexceeded",
    "automated queries",
    "too many requests",
    "backenderror",
    "internalerror",
)

def _is_api_key_error(body: str) -> bool:
    lowered = (body or "").lower()
    return any(marker in lowered for marker in _API_KEY_ERROR_MARKERS)

def _is_rate_limit_or_transient_403(body: str) -> bool:
    lowered = (body or "").lower()
    return any(marker in lowered for marker in _RATE_LIMIT_MARKERS)

def _norm_folder_name(name: str) -> str:
    return unicodedata.normalize("NFC", str(name or "").strip()).casefold()


def _parse_resp_json(resp: Any) -> Any:
    raw_text = getattr(resp, "text", None)
    if isinstance(raw_text, str):
        stripped = raw_text.lstrip()
        if stripped.startswith(")]}'"):
            return json.loads(stripped[4:].lstrip())
    return resp.json()


_LIVE_DRIVE_TOKENS: dict[str, dict[str, str]] = {}
_LIVE_DRIVE_TOKEN_SEQ: dict[str, int] = {}
_ACTIVE_DRIVE_JOBS: dict[int, weakref.ReferenceType[JobState]] = {}


def _track_drive_job(job: Any) -> None:
    if job is None or not hasattr(job, "auth_refresh_request"):
        return
    jid = id(job)
    if jid not in _ACTIVE_DRIVE_JOBS:
        try:
            _ACTIVE_DRIVE_JOBS[jid] = weakref.ref(job, lambda _r, k=jid: _ACTIVE_DRIVE_JOBS.pop(k, None))
        except TypeError:
            pass


def _iter_active_drive_jobs() -> list[JobState]:
    out: list[JobState] = []
    for k, ref_obj in list(_ACTIVE_DRIVE_JOBS.items()):
        j = ref_obj()
        if j is None:
            _ACTIVE_DRIVE_JOBS.pop(k, None)
        else:
            out.append(j)
    return out


def _drive_account_key(c: dict[str, Any] | None) -> str:
    if not isinstance(c, dict):
        return ""
    return str(c.get("account_id") or c.get("accountId") or c.get("email") or "").strip()


def sync_drive_live_credentials(creds: dict[str, Any] | None) -> bool:
    if not isinstance(creds, dict):
        return False
    acc_id = _drive_account_key(creds)
    at = str(creds.get("access_token") or creds.get("token") or "").strip()
    if not acc_id or not at or at.lower().startswith("sapisidhash"):
        return False
    prev = _LIVE_DRIVE_TOKENS.get(acc_id) or {}
    entry = {
        "access_token": at,
        "refresh_token": str(creds.get("refresh_token") or prev.get("refresh_token") or ""),
    }
    changed = entry.get("access_token") != prev.get("access_token")
    _LIVE_DRIVE_TOKENS[acc_id] = entry
    if changed:
        _LIVE_DRIVE_TOKEN_SEQ[acc_id] = _LIVE_DRIVE_TOKEN_SEQ.get(acc_id, 0) + 1
    return changed


class DriveProvider(BaseProvider):
    name = "drive"

    def _client(self) -> httpx.AsyncClient:
        """One keep-alive client per job loop; Drive auth travels in headers, not in the client."""
        return shared_client(
            "drive",
            timeout=httpx.Timeout(connect=20.0, read=180.0, write=180.0, pool=60.0),
            limits=httpx.Limits(max_connections=128, max_keepalive_connections=64),
            follow_redirects=True,
        )

    def _cred_bucket(self, owner: Any) -> dict[str, Any]:
        key = "default"
        if isinstance(owner, dict):
            acc = str(owner.get("account_id") or owner.get("accountId") or owner.get("email") or "").strip()
            if acc:
                key = f"acc:{acc}"
            else:
                tok = str(owner.get("access_token") or owner.get("token") or owner.get("web_access_token") or "").strip()
                cks = owner.get("cookies")
                ck_sig = ""
                if isinstance(cks, dict):
                    ck_sig = str(cks.get("SAPISID") or cks.get("__Secure-3PAPISID") or cks.get("SID") or "")
                elif isinstance(cks, str) and cks:
                    ck_sig = cks[:64]
                sig = tok or ck_sig
                if sig:
                    key = "sig:" + hashlib.sha1(sig.encode("utf-8", errors="ignore")).hexdigest()[:16]
        return _loop_store(f"{self.name}:folders").setdefault(key, {})

    def _folder_locks(self, owner: Any) -> dict[Any, asyncio.Lock]:
        return self._cred_bucket(owner).setdefault("locks", {})

    def _folder_cache(self, owner: Any) -> dict[Any, str]:
        return self._cred_bucket(owner).setdefault("cache", {})

    def _mounted(self) -> bool:
        return DRIVE_MOUNT.exists() and DRIVE_MOUNT.is_dir()

    def _mount_path(self, ref: dict[str, Any], default: str = "/") -> Path:
        raw = str(ref.get("path") or ref.get("id") or default).replace("\\", "/")
        if raw in {"", "root"}:
            raw = "/"
        clean = raw.lstrip("/")
        path = (DRIVE_MOUNT / clean).resolve()
        root = DRIVE_MOUNT.resolve()
        if path != root and root not in path.parents:
            raise ProviderFailure("TARGET_FOLDER_NOT_FOUND", "Drive mount path escapes MyDrive")
        return path

    def _use_mount(self, credentials: dict[str, Any]) -> bool:
        return bool(credentials.get("mount"))

    def _mount_ref(self, ref: dict[str, Any]) -> bool:
        if "path" in ref:
            raw = str(ref.get("path") or "")
            return bool(raw and not raw.startswith("id:"))
        raw = str(ref.get("id") or "")
        return raw.startswith("/") or "/" in raw

    def _require_mount(self) -> None:
        if not self._mounted():
            raise ProviderFailure("DRIVE_NOT_MOUNTED", "Mount Google Drive in Colab first")

    def _token(self, c: dict[str, Any]) -> str:
        if isinstance(c, dict) and not self._web_session(c):
            acc_key = _drive_account_key(c)
            if acc_key:
                live = _LIVE_DRIVE_TOKENS.get(acc_key)
                if live and live.get("access_token"):
                    if c.get("access_token") != live["access_token"]:
                        c["access_token"] = live["access_token"]
                    return str(live["access_token"])
        token = c.get("access_token") or c.get("token") or c.get("web_access_token")
        if not token:
            cookies = c.get("cookies") or {}
            if any(cookies.get(k) for k in ("SAPISID", "__Secure-3PAPISID", "__Secure-1PAPISID")):
                return "SAPISIDHASH"
            raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "Drive access token missing")
        return str(token)

    def _web_session(self, c: dict[str, Any]) -> bool:
        raw_mode = str(c.get("auth_mode") or "").strip().lower()
        if raw_mode == "web_session":
            return True
        if raw_mode == "oauth":
            return False
        cookies = c.get("cookies") or {}
        if any(cookies.get(k) for k in ("SAPISID", "__Secure-3PAPISID", "__Secure-1PAPISID", "SID", "HSID", "SSID")):
            return True
        token = str(c.get("access_token") or c.get("token") or c.get("web_access_token") or "").lower()
        return token.startswith("sapisidhash ")

    def _cookie_header(self, c: dict[str, Any]) -> str:
        cookies = c.get("cookies") or {}
        if isinstance(cookies, str):
            return cookies
        if isinstance(cookies, dict):
            return "; ".join(f"{k}={v}" for k, v in cookies.items() if k and v)
        return ""

    def _cookie_jar(self, c: dict[str, Any]) -> httpx.Cookies:
        jar = httpx.Cookies()
        cookies = c.get("cookies") or {}
        if isinstance(cookies, str):
            from http.cookies import SimpleCookie
            sc = SimpleCookie()
            sc.load(cookies)
            cookies = {k: v.value for k, v in sc.items()}
        if isinstance(cookies, dict):
            for name, value in cookies.items():
                if name and value:
                    jar.set(str(name), str(value), domain=".google.com", path="/")
                    jar.set(str(name), str(value), domain=".googleusercontent.com", path="/")
                    jar.set(str(name), str(value), domain="drive.google.com", path="/")
                    jar.set(str(name), str(value), domain="drive.usercontent.google.com", path="/")
        return jar

    def _web_auth(self, c: dict[str, Any]) -> str:
        cookies = c.get("cookies") or {}
        if isinstance(cookies, str):
            from http.cookies import SimpleCookie
            sc = SimpleCookie()
            sc.load(cookies)
            cookies = {k: v.value for k, v in sc.items()}
        sapisid = cookies.get("SAPISID")
        sec1 = cookies.get("__Secure-1PAPISID")
        sec3 = cookies.get("__Secure-3PAPISID")
        if sapisid or sec1 or sec3:
            origin = (c.get("auth_headers") or {}).get("X-Origin") or (c.get("auth_headers") or {}).get("x-origin") or DRIVE_WEB_ORIGIN
            ts = str(int(time.time()))
            parts: list[str] = []
            if sapisid:
                digest = hashlib.sha1(f"{ts} {sapisid} {origin}".encode("utf-8")).hexdigest()
                parts.append(f"SAPISIDHASH {ts}_{digest}")
            if sec1:
                digest1 = hashlib.sha1(f"{ts} {sec1} {origin}".encode("utf-8")).hexdigest()
                parts.append(f"SAPISID1PHASH {ts}_{digest1}")
            if sec3:
                digest3 = hashlib.sha1(f"{ts} {sec3} {origin}".encode("utf-8")).hexdigest()
                parts.append(f"SAPISID3PHASH {ts}_{digest3}")
            return " ".join(parts)
        token = self._token(c)
        if token and not token.lower().startswith("sapisidhash "):
            return f"Bearer {token}"
        return token

    def _web_headers(self, c: dict[str, Any], extra: dict[str, str] | None = None, *, auth: bool = True) -> dict[str, str]:
        headers = {
            "origin": DRIVE_WEB_ORIGIN,
            "referer": DRIVE_WEB_ORIGIN + "/",
            "user-agent": DRIVE_USER_AGENT,
            "x-goog-authuser": str(c.get("authuser") or "0"),
            "x-goog-drive-client-version": DRIVE_CLIENT_VERSION,
        }
        cookie = self._cookie_header(c)
        if cookie:
            headers["cookie"] = cookie
        headers.update({k: v for k, v in (c.get("auth_headers") or {}).items() if str(k).lower() not in {"authorization", "x-goog-api-key", "cookie"}})
        if auth:
            headers["Authorization"] = self._web_auth(c)
        if extra:
            headers.update(extra)
        return headers

    def _web_key(self, c: dict[str, Any]) -> str:
        keys = c.get("api_keys") or {}
        for host in (
            "drivefrontend-pa.clients6.google.com",
            "workspacevideo-pa.clients6.google.com",
            "blobcomments-pa.clients6.google.com",
        ):
            key = keys.get(host)
            if key and key != "AIzaSyBc1bLOZpOtg3-qgMjSQ6pmn6HbE2zjzJg":
                return str(key)
        return DRIVE_WEB_API_KEY

    def _api_parent(self, ref: Any) -> str:
        raw = ref if isinstance(ref, str) else (ref.get("id") or ref.get("path") or "root")
        cleaned = _clean_id(raw)
        return "root" if cleaned in {"", "/"} else cleaned

    def _headers(self, c: dict[str, Any], extra: dict[str, str] | None = None) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token(c)}", **(extra or {})}

    async def _send_request(self, client: Any, method: str, url: str, **kwargs: Any) -> httpx.Response:
        if hasattr(client, "cookies") and hasattr(client.cookies, "clear"):
            client.cookies.clear()
        fn = getattr(client, method.lower(), None)
        if callable(fn):
            return await fn(url, **kwargs)
        if hasattr(client, "request"):
            return await client.request(method, url, **kwargs)
        raise AttributeError(f"{client} has no {method.lower()} or request method")

    async def _direct_google_oauth_refresh(self, credentials: dict[str, Any]) -> bool:
        """Autonomously exchange refresh_token -> new access_token directly with Google OAuth2.

        Allows multi-hour Colab transfers/renders to survive 1-hour access_token expiry even when
        the user's PC / VaultBox Desktop app is closed or offline.
        """
        refresh_token = str(credentials.get("refresh_token") or "").strip()
        client_id = str(credentials.get("client_id") or "").strip()
        client_secret = str(credentials.get("client_secret") or "").strip()
        if not refresh_token or not client_id:
            return False
        data: dict[str, str] = {
            "client_id": client_id,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        }
        if client_secret:
            data["client_secret"] = client_secret
        try:
            resp = await self._send_request(
                self._client(),
                "POST",
                "https://oauth2.googleapis.com/token",
                data=data,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            if resp.status_code >= 400:
                return False
            token_data = resp.json() if getattr(resp, "text", None) is not False else {}
            new_access = str((token_data or {}).get("access_token") or "").strip()
            if not new_access:
                return False
            credentials["access_token"] = new_access
            if (token_data or {}).get("refresh_token"):
                credentials["refresh_token"] = str(token_data["refresh_token"]).strip()
            sync_drive_live_credentials(credentials)
            return True
        except Exception:
            return False

    async def _refresh_oauth_token(self, credentials: dict[str, Any]) -> bool:
        """Refresh OAuth access token directly with Google first, falling back to VaultBox backend live sync."""
        if not isinstance(credentials, dict) or self._web_session(credentials):
            return False
        acc_id = _drive_account_key(credentials)
        lock_key = acc_id or str(credentials.get("refresh_token") or "default")
        failed_tok = str(credentials.get("access_token") or credentials.get("token") or "").strip()
        locks = _loop_store(f"{self.name}:oauth_refresh_locks")
        async with dict_lock(locks, lock_key):
            if acc_id:
                live = _LIVE_DRIVE_TOKENS.get(acc_id)
                if live and live.get("access_token") and live["access_token"] != failed_tok:
                    credentials["access_token"] = live["access_token"]
                    if live.get("refresh_token"):
                        credentials["refresh_token"] = live["refresh_token"]
                    return True
            cur_tok = str(credentials.get("access_token") or credentials.get("token") or "").strip()
            if cur_tok and cur_tok != failed_tok and not cur_tok.lower().startswith("sapisidhash"):
                return True
            if await self._direct_google_oauth_refresh(credentials):
                return True
            if not acc_id:
                return False
            matching_jobs = [
                j for j in _iter_active_drive_jobs()
                if str(getattr(j, "status", "")).lower() not in {"completed", "failed", "cancelled"}
            ]
            if not matching_jobs:
                return False
            start_seq = _LIVE_DRIVE_TOKEN_SEQ.get(acc_id, 0)
            nonce = uuid.uuid4().hex[:12]
            req_obj = {"provider": "drive", "accountId": acc_id, "nonce": nonce, "ts": time.time()}
            for j in matching_jobs:
                j.auth_refresh_request = req_obj
                j.updated_at = time.time()
            try:
                for _ in range(75):
                    await asyncio.sleep(0.2)
                    live = _LIVE_DRIVE_TOKENS.get(acc_id)
                    if live and live.get("access_token") and live["access_token"] != failed_tok:
                        credentials["access_token"] = live["access_token"]
                        if live.get("refresh_token"):
                            credentials["refresh_token"] = live["refresh_token"]
                        return True
                    if _LIVE_DRIVE_TOKEN_SEQ.get(acc_id, 0) > start_seq:
                        new_tok = str(credentials.get("access_token") or credentials.get("token") or "").strip()
                        if new_tok and new_tok != failed_tok:
                            return True
            finally:
                for j in matching_jobs:
                    if isinstance(getattr(j, "auth_refresh_request", None), dict) and j.auth_refresh_request.get("nonce") == nonce:
                        j.auth_refresh_request = None
                        j.updated_at = time.time()
        return False

    async def _request(self, c: dict[str, Any], method: str, url: str, **kw: Any) -> httpx.Response:
        base_headers = kw.pop("headers", None)
        last_exc: Exception | None = None
        refreshed_auth = False
        for attempt in range(4):
            headers = self._headers(c, base_headers)
            try:
                resp = await self._send_request(self._client(), method, url, headers=headers, **kw)
            except (httpx.HTTPError, OSError) as exc:
                last_exc = exc
                if attempt < 3:
                    await asyncio.sleep(min(2 ** attempt, 6) + (0.2 * attempt))
                    continue
                raise ProviderFailure("UPLOAD_FAILED" if method != "GET" else "DOWNLOAD_FAILED", f"Drive network error: {exc}") from exc
            if resp.status_code == 401:
                if not refreshed_auth:
                    refreshed_auth = True
                    if await self._refresh_oauth_token(c):
                        continue
                raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "Drive token expired or revoked")
            if resp.status_code in (429, 500, 502, 503, 504) or (resp.status_code == 403 and _is_rate_limit_or_transient_403(resp.text[:500])):
                if attempt < 3:
                    await asyncio.sleep(min(2 ** attempt, 6) + (0.25 * attempt))
                    continue
            if resp.status_code >= 400:
                raise ProviderFailure("UPLOAD_FAILED" if method != "GET" else "DOWNLOAD_FAILED", resp.text[:500], {"status": resp.status_code})
            return resp
        raise ProviderFailure("UPLOAD_FAILED" if method != "GET" else "DOWNLOAD_FAILED", f"Drive request failed: {last_exc or 'rate limited'}")

    def _update_cookies_from_response(self, credentials: dict[str, Any], resp: httpx.Response) -> None:
        if not resp:
            return
        headers = getattr(resp, "headers", {}) or {}
        resp_url = str(getattr(resp, "url", "") or "")
        loc_hdr = str(headers.get("location") or headers.get("Location") or "")
        login_markers = ("accounts.google.com", "ServiceLogin", "/signin/", "CookieMismatch")
        if any(m in resp_url for m in login_markers):
            return
        if getattr(resp, "status_code", 200) in (301, 302, 303, 307, 308) and any(m in loc_hdr for m in login_markers):
            return
        set_cookies = headers.get_list("set-cookie") if hasattr(headers, "get_list") else []
        if not set_cookies and "set-cookie" in headers:
            set_cookies = [headers["set-cookie"]]
        if not set_cookies:
            return
        cookies = credentials.setdefault("cookies", {})
        if isinstance(cookies, str):
            from http.cookies import SimpleCookie
            sc = SimpleCookie()
            sc.load(cookies)
            cookies = {k: v.value for k, v in sc.items()}
            credentials["cookies"] = cookies
        if isinstance(cookies, dict):
            skip_attrs = {"domain", "path", "expires", "max-age", "samesite", "httponly", "secure", "priority", "partitioned"}
            for sc_hdr in set_cookies:
                first_pair = sc_hdr.split(";", 1)[0].strip()
                if "=" not in first_pair:
                    continue
                rest_lower = sc_hdr[len(first_pair):].lower()
                if "max-age=0" in rest_lower or "max-age=-" in rest_lower or "1970" in rest_lower:
                    continue
                k, v = first_pair.split("=", 1)
                k = k.strip()
                v = v.strip()
                if (
                    k
                    and v
                    and v.lower() != "deleted"
                    and k.lower() not in skip_attrs
                    and not k.lower().startswith(("domain", "path", "expires", "max-age"))
                ):
                    cookies[k] = v

    async def _refresh_web_session(self, credentials: dict[str, Any]) -> bool:
        """Refresh browser-session cookies inside the Colab job only (single-flight per credentials)."""
        if not isinstance(credentials, dict) or not self._web_session(credentials):
            return False
        refresh_state = owner_store(f"{self.name}:web_refresh", credentials)
        inflight = refresh_state.get("task")
        if isinstance(inflight, asyncio.Task) and not inflight.done():
            try:
                return await asyncio.shield(inflight)
            except Exception:
                return False

        async def _do_refresh() -> bool:
            try:
                # Use isolated client without auto-following redirects to accounts.google.com
                async with httpx.AsyncClient(timeout=15.0, follow_redirects=False) as client:
                    for url in (
                        f"{DRIVE_WEB_ORIGIN}/drive/my-drive",
                        f"{DRIVE_USERCONTENT}/auth_warmup",
                    ):
                        try:
                            resp = await self._send_request(
                                client,
                                "GET",
                                url,
                                headers=self._web_headers(credentials, auth=False),
                                follow_redirects=False,
                                timeout=15.0,
                            )
                            self._update_cookies_from_response(credentials, resp)
                        except Exception:
                            pass

                    key = self._web_key(credentials)
                    about_params: dict[str, str] = {"fields": "name,user(displayName,emailAddress),quotaBytesTotal,quotaBytesUsed"}
                    if key:
                        about_params["key"] = key
                        about_params["$unique"] = "gc"
                    resp = await self._send_request(
                        client,
                        "GET",
                        f"{DRIVE_WEB_FILES_API}/about",
                        headers=self._web_headers(credentials),
                        params=about_params,
                        follow_redirects=False,
                        timeout=15.0,
                    )
                    self._update_cookies_from_response(credentials, resp)
                    resp_url = str(getattr(resp, "url", "") or "")
                    resp_headers = getattr(resp, "headers", {}) or {}
                    loc_hdr = str(resp_headers.get("location") or resp_headers.get("Location") or "")
                    if any(m in resp_url or m in loc_hdr for m in ("accounts.google.com", "ServiceLogin", "/signin/")):
                        return False
                    if resp.status_code in (301, 302, 303, 307, 308) or resp.status_code >= 400:
                        return False
                    try:
                        data = resp.json()
                    except Exception:
                        data = None
                    if isinstance(data, dict):
                        if "error" in data:
                            return False
                        if "user" in data:
                            return bool(data.get("user"))
                        if not data or "importFormats" in data or "kind" in data:
                            return False
                    return True
            except Exception:
                return False

        task = asyncio.create_task(_do_refresh())
        refresh_state["task"] = task
        try:
            return await asyncio.shield(task)
        finally:
            if refresh_state.get("task") is task:
                refresh_state.pop("task", None)

    async def _web_request(self, credentials: dict[str, Any], method: str, url: str, **kwargs: Any) -> httpx.Response:
        client = self._client()
        extra_headers = kwargs.pop("headers", None)
        headers = self._web_headers(credentials, extra_headers)
        headers.pop("X-Goog-Api-Key", None)
        headers.pop("x-goog-api-key", None)

        is_upload = "/upload/" in url
        params = dict(kwargs.pop("params", None) or {})

        key = self._web_key(credentials)
        host = str(httpx.URL(url).host or "")
        needs_key = (
            not host
            or host == "clients6.google.com"
            or host.endswith(".clients6.google.com")
            or host.endswith(".googleapis.com")
        )
        if key and needs_key and "key" not in params:
            params["key"] = key
            if not is_upload:
                params.setdefault("$unique", "gc")

        resp = await self._send_request(client, method, url, headers=headers, params=params, **kwargs)
        self._update_cookies_from_response(credentials, resp)

        if resp.status_code in (401, 403):
            body_lower = resp.text[:300].lower()
            is_key_error = any(m in body_lower for m in _API_KEY_ERROR_MARKERS)

            # 1. If it looks like the API key is the problem, fallback to default key or retry without it
            if is_key_error and "key" in params:
                if "api keys are not supported" in body_lower:
                    params.pop("key", None)
                    params.pop("$unique", None)
                elif key != DRIVE_WEB_API_KEY:
                    key = DRIVE_WEB_API_KEY
                    params["key"] = key
                else:
                    params.pop("key", None)
                    params.pop("$unique", None)
                resp = await self._send_request(client, method, url, headers=headers, params=params, **kwargs)
                self._update_cookies_from_response(credentials, resp)
                if resp.status_code < 400:
                    return resp

            # Restore API key if needed
            if key and needs_key and "key" not in params and "api keys are not supported" not in body_lower:
                params["key"] = key
                if not is_upload:
                    params.setdefault("$unique", "gc")

            # 2. Try Bearer token if available
            bearer_token = str(credentials.get("web_access_token") or credentials.get("access_token") or credentials.get("token") or "")
            if bearer_token and not bearer_token.lower().startswith("sapisidhash"):
                bearer_headers = self._web_headers(credentials, extra_headers)
                bearer_headers["Authorization"] = f"Bearer {bearer_token}"
                resp = await self._send_request(client, method, url, headers=bearer_headers, params=params, **kwargs)
                self._update_cookies_from_response(credentials, resp)
                if resp.status_code < 400:
                    return resp

            # 3. Autonomous self-refresh of web session cookies (renews SIDCC and session state)
            session_ok = False
            for attempt in range(3):
                if attempt:
                    await asyncio.sleep(1.0 * attempt)
                session_ok = await self._refresh_web_session(credentials)
                fresh_headers = self._web_headers(credentials, extra_headers)
                fresh_headers.pop("X-Goog-Api-Key", None)
                fresh_headers.pop("x-goog-api-key", None)
                resp = await self._send_request(client, method, url, headers=fresh_headers, params=params, **kwargs)
                self._update_cookies_from_response(credentials, resp)
                if resp.status_code < 400:
                    return resp

            if resp.status_code == 403 and (session_ok or _is_rate_limit_or_transient_403(resp.text[:500])):
                raise ProviderFailure(
                    "UPLOAD_FAILED" if method != "GET" else "DOWNLOAD_FAILED",
                    f"Drive web request rejected ({resp.status_code}): {resp.text[:300]}",
                    {"status": resp.status_code},
                )
            if resp.status_code in (401, 403):
                raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "Drive web session expired or revoked")
        if resp.status_code >= 400:
            raise ProviderFailure("UPLOAD_FAILED" if method != "GET" else "DOWNLOAD_FAILED", resp.text[:500], {"status": resp.status_code})
        return resp

    async def validate_credentials(self, credentials: dict[str, Any]) -> dict[str, Any]:
        if self._use_mount(credentials):
            return {"ok": self._mounted(), "mounted": self._mounted(), "mountPath": str(DRIVE_MOUNT)}
        if self._web_session(credentials):
            if not self._cookie_header(credentials):
                raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "Drive web-session cookies missing")
            return {"ok": True, "authMode": "web_session"}
        resp = await self._request(credentials, "GET", f"{DRIVE_API}/about", params={"fields": "user"})
        return {"ok": True, "account": resp.json().get("user") or {}}

    async def list_files(self, credentials: dict[str, Any], path_or_id: str) -> dict[str, Any]:
        if self._use_mount(credentials):
            self._require_mount()
            folder = self._mount_path({"path": path_or_id})
            if not folder.is_dir():
                raise ProviderFailure("TARGET_FOLDER_NOT_FOUND", "Drive folder not found")
            return {"items": [{"id": p.relative_to(DRIVE_MOUNT).as_posix(), "path": p.relative_to(DRIVE_MOUNT).as_posix(), "name": p.name, "type": "folder" if p.is_dir() else "file", "size": p.stat().st_size if p.is_file() else 0} for p in sorted(folder.iterdir())]}
        parent = self._api_parent(path_or_id)
        if self._web_session(credentials):
            # 1. Primary: POST drivefrontend-pa.clients6.google.com/v1/items:list
            items: list[dict[str, Any]] = []
            page_token = ""
            try:
                while True:
                    page_size = 1000
                    body = [[None] * 44, [page_size, page_token, [2, 5]]]
                    body[0][4] = 0
                    body[0][21] = 0
                    body[0][24] = [4, 1, 1]
                    body[0][35] = [[1]]
                    body[0][43] = [[parent, 0]]
                    resp = await self._web_request(
                        credentials,
                        "POST",
                        "https://drivefrontend-pa.clients6.google.com/v1/items:list",
                        json=body,
                        headers={
                            "content-type": "application/json+protobuf",
                            "x-goog-fieldmask": "items(id,title,mime_type,file_size,modified_date_millis,create_date_millis,thumbnail_version,alternate_link,explicitly_trashed,trashed,parent),continuation_token",
                        },
                    )
                    data = _parse_resp_json(resp)
                    if isinstance(data, dict) and "error" in data:
                        raise RuntimeError(str(data.get("error")))
                    raw_items = data[0] if isinstance(data, list) and data and isinstance(data[0], list) else []
                    for it in raw_items:
                        if not isinstance(it, list) or not it:
                            continue
                        fid = str(it[0] if len(it) > 0 and it[0] else "")
                        if not fid:
                            continue
                        name = str(it[2] if len(it) > 2 and it[2] else "")
                        mime = str(it[3] if len(it) > 3 and it[3] else "")
                        created_ms = it[9] if len(it) > 9 else None
                        modified_ms = it[10] if len(it) > 10 else None
                        size = int(it[13] if len(it) > 13 and it[13] else 0)
                        trashed = bool((len(it) > 25 and it[25]) or (len(it) > 87 and it[87]))
                        if trashed:
                            continue
                        items.append({
                            "id": fid,
                            "name": name,
                            "type": "folder" if mime == FOLDER_MIME else "file",
                            "is_folder": mime == FOLDER_MIME,
                            "mimeType": mime,
                            "size": size,
                            "modifiedTime": modified_ms,
                            "createdTime": created_ms,
                        })
                    next_token = str(data[1] if isinstance(data, list) and len(data) > 1 and data[1] else "")
                    if not next_token or next_token == page_token:
                        break
                    page_token = next_token
                return {"items": items}
            except Exception:
                # 2. Fallback: GET clients6.google.com/drive/v2internal/files
                v2_all_items: list[dict[str, Any]] = []
                v2_page_token = ""
                while True:
                    params = {
                        "q": f"'{_q_escape(parent)}' in parents and trashed = false",
                        "maxResults": "1000",
                        "supportsTeamDrives": "true",
                        "includeTeamDriveItems": "true",
                    }
                    if v2_page_token:
                        params["pageToken"] = v2_page_token
                    resp = await self._web_request(credentials, "GET", f"{DRIVE_WEB_FILES_API}/files", params=params)
                    body_json = _parse_resp_json(resp)
                    for it in body_json.get("items") or []:
                        if (it.get("labels") or {}).get("trashed") or it.get("explicitlyTrashed"):
                            continue
                        v2_all_items.append({
                            "id": it.get("id"),
                            "name": it.get("title") or it.get("name"),
                            "type": "folder" if it.get("mimeType") == FOLDER_MIME else "file",
                            "is_folder": it.get("mimeType") == FOLDER_MIME,
                            "mimeType": it.get("mimeType"),
                            "size": int(it.get("fileSize") or 0) if it.get("fileSize") else 0,
                            "modifiedTime": it.get("modifiedDate") or it.get("modified_date_millis"),
                            "createdTime": it.get("createdDate") or it.get("create_date_millis"),
                        })
                    next_token = str(body_json.get("nextPageToken") or "")
                    if not next_token or next_token == v2_page_token:
                        break
                    v2_page_token = next_token
                return {"items": v2_all_items}
        # Official Drive API v3
        all_api_files: list[dict[str, Any]] = []
        api_page_token = ""
        while True:
            params = {
                "q": f"'{parent}' in parents and trashed=false",
                "fields": f"nextPageToken,files({FIELDS})",
                "supportsAllDrives": "true",
                "includeItemsFromAllDrives": "true",
                "pageSize": "1000",
            }
            if api_page_token:
                params["pageToken"] = api_page_token
            resp = await self._request(credentials, "GET", f"{DRIVE_API}/files", params=params)
            body_json = resp.json()
            for f in body_json.get("files") or []:
                all_api_files.append({
                    "id": f["id"],
                    "name": f["name"],
                    "type": "folder" if f.get("mimeType") == FOLDER_MIME else "file",
                    "is_folder": f.get("mimeType") == FOLDER_MIME,
                    "mimeType": f.get("mimeType"),
                    "size": f.get("size"),
                })
            next_token = str(body_json.get("nextPageToken") or "")
            if not next_token or next_token == api_page_token:
                break
            api_page_token = next_token
        return {"items": all_api_files}

    async def download_file(self, credentials: dict[str, Any], file_ref: dict[str, Any], local_path: Path, progress: JobState) -> Path:
        _track_drive_job(progress)
        if self._use_mount(credentials) and self._mount_ref(file_ref):
            self._require_mount()
            src = self._mount_path(file_ref)
            if not src.is_file():
                raise ProviderFailure("SOURCE_FILE_NOT_FOUND", "Drive mounted file path not found")
            dest = (local_path / safe_name(file_ref.get("name") or src.name)) if (local_path.is_dir() or not local_path.suffix) else local_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            progress.set(step="downloading", current_file=dest.name)
            await asyncio.to_thread(shutil.copy2, src, dest)
            progress.add_bytes(src.stat().st_size, src.stat().st_size, "download", str(dest))
            return dest
        if self._use_mount(credentials) and not (credentials.get("access_token") or credentials.get("token") or credentials.get("web_access_token")):
            raise ProviderFailure("SOURCE_FILE_NOT_FOUND", "Drive source must be a MyDrive path after mounting")
        fid = _clean_id(file_ref.get("id") or file_ref.get("path") or "")
        if not fid:
            raise ProviderFailure("SOURCE_FILE_NOT_FOUND", "Drive file id missing")
        if self._web_session(credentials):
            info = await self._web_download_info(credentials, fid)
            name = file_ref.get("name") or info.get("name") or fid
            dest = (local_path / safe_name(name)) if (local_path.is_dir() or not local_path.suffix) else local_path
            progress.set(step="downloading", current_file=dest.name)
            try:
                return await stream_download(
                    info["url"],
                    dest,
                    progress,
                    headers=self._web_headers(credentials, auth=False),
                    cookies=self._cookie_jar(credentials),
                )
            except ProviderFailure as exc:
                if exc.code != "INVALID_PROVIDER_CREDENTIALS" and int((exc.details or {}).get("status") or 0) not in (401, 403):
                    raise
                await self._refresh_web_session(credentials)
                info = await self._web_download_info(credentials, fid)
                return await stream_download(
                    info["url"],
                    dest,
                    progress,
                    headers=self._web_headers(credentials, auth=False),
                    cookies=self._cookie_jar(credentials),
                )
        meta = (await self._request(credentials, "GET", f"{DRIVE_API}/files/{fid}", params={"fields": FIELDS, "supportsAllDrives": "true"})).json()
        name = file_ref.get("name") or meta.get("name") or fid
        dest = (local_path / safe_name(name)) if (local_path.is_dir() or not local_path.suffix) else local_path
        if str(meta.get("mimeType") or "").startswith("application/vnd.google-apps."):
            export_mime, ext = EXPORT_MIME_BY_GOOGLE_TYPE.get(str(meta.get("mimeType") or ""), ("application/pdf", ".pdf"))
            url = f"{DRIVE_API}/files/{fid}/export?{urlencode({'mimeType': export_mime})}"
            if not dest.name.lower().endswith(ext):
                dest = dest.with_name(dest.name + ext)
        else:
            url = f"{DRIVE_API}/files/{fid}?alt=media&supportsAllDrives=true"
        progress.set(step="downloading", current_file=dest.name)
        try:
            return await stream_download(url, dest, progress, headers=self._headers(credentials))
        except ProviderFailure as exc:
            if exc.code != "INVALID_PROVIDER_CREDENTIALS" and int((exc.details or {}).get("status") or 0) != 401:
                raise
            if not await self._refresh_oauth_token(credentials):
                raise
            return await stream_download(url, dest, progress, headers=self._headers(credentials))

    async def _api_resumable_upload(
        self,
        credentials: dict[str, Any],
        local_path: Path,
        method: str,
        url: str,
        meta_dict: dict[str, Any],
        progress: JobState,
        *,
        expected_fid: str = "",
    ) -> dict[str, Any]:
        size = local_path.stat().st_size
        name = str(meta_dict.get("name") or local_path.name)
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"

        async def new_session() -> str:
            init = await self._request(
                credentials,
                method,
                url,
                params={"uploadType": "resumable", "fields": FIELDS, "supportsAllDrives": "true"},
                headers={
                    "Content-Type": "application/json; charset=UTF-8",
                    "X-Upload-Content-Type": mime,
                    "X-Upload-Content-Length": str(size),
                },
                content=json.dumps(meta_dict, ensure_ascii=False),
            )
            session_uri = init.headers.get("Location") or init.headers.get("location")
            if not session_uri:
                raise ProviderFailure("UPLOAD_FAILED", "Drive resumable session missing")
            return str(session_uri)

        async def query_api_offset(session_uri: str) -> int:
            try:
                resp = await self._send_request(
                    self._client(),
                    "PUT",
                    session_uri,
                    headers=self._headers(credentials, {"Content-Length": "0", "Content-Range": f"bytes */{size}"}),
                )
                if resp.status_code == 308:
                    rng = resp.headers.get("Range") or resp.headers.get("range") or ""
                    return int(rng.rsplit("-", 1)[1]) + 1 if "-" in rng else 0
                if resp.status_code in (200, 201):
                    return size
            except Exception:
                pass
            return 0

        session = await new_session()
        offset = 0
        client = self._client()
        with local_path.open("rb") as fh:
            while offset < size:
                progress.check_cancelled()
                data_offset = offset
                data = await asyncio.to_thread(_read_at, fh, offset, min(CHUNK, size - offset))
                if not data:
                    break
                end = offset + len(data) - 1
                for attempt in range(5):
                    if offset >= size:
                        return {"id": expected_fid, "name": name}
                    if offset != data_offset:
                        data_offset = offset
                        data = await asyncio.to_thread(_read_at, fh, offset, min(CHUNK, size - offset))
                        if not data:
                            break
                        end = offset + len(data) - 1
                    try:
                        resp = await self._send_request(
                            client,
                            "PUT",
                            session,
                            headers=self._headers(credentials, {"Content-Length": str(len(data)), "Content-Range": f"bytes {offset}-{end}/{size}"}),
                            content=data,
                        )
                        if resp.status_code in (200, 201):
                            progress.add_bytes(len(data), size, "upload", str(local_path))
                            out = resp.json()
                            if expected_fid and (out.get("id") != expected_fid or int(out.get("size") or 0) != size):
                                raise ProviderFailure("UPLOAD_FAILED", "Drive overwrite verification failed")
                            return out
                        if resp.status_code == 308:
                            rng = resp.headers.get("Range") or resp.headers.get("range") or ""
                            next_offset = int(rng.rsplit("-", 1)[1]) + 1 if "-" in rng else end + 1
                            progress.add_bytes(max(0, next_offset - offset), size, "upload", str(local_path))
                            offset = next_offset
                            break
                        if resp.status_code == 401:
                            if await self._refresh_oauth_token(credentials) and attempt < 4:
                                new_offset = await query_api_offset(session)
                                if new_offset > offset:
                                    progress.add_bytes(new_offset - offset, size, "upload", str(local_path))
                                offset = new_offset
                                continue
                            raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "Drive token expired or revoked")
                        if resp.status_code >= 500 or resp.status_code in (400, 404, 408, 410, 429) or (resp.status_code == 403 and _is_rate_limit_or_transient_403(resp.text[:500])):
                            if attempt < 4:
                                await asyncio.sleep(min(2 ** attempt, 8))
                                new_offset = await query_api_offset(session)
                                if new_offset >= size:
                                    progress.add_bytes(max(0, size - offset), size, "upload", str(local_path))
                                    return {"id": expected_fid, "name": name}
                                if new_offset > offset:
                                    progress.add_bytes(new_offset - offset, size, "upload", str(local_path))
                                offset = new_offset
                                if offset == 0 and resp.status_code in (400, 404, 410):
                                    session = await new_session()
                                continue
                        raise ProviderFailure("UPLOAD_FAILED", resp.text[:500], {"status": resp.status_code})
                    except (httpx.HTTPError, OSError) as net_err:
                        if attempt < 4:
                            await asyncio.sleep(min(2 ** attempt, 8))
                            new_offset = await query_api_offset(session)
                            if new_offset >= size:
                                progress.add_bytes(max(0, size - offset), size, "upload", str(local_path))
                                return {"id": expected_fid, "name": name}
                            if new_offset > offset:
                                progress.add_bytes(new_offset - offset, size, "upload", str(local_path))
                            offset = new_offset
                            continue
                        raise ProviderFailure("UPLOAD_FAILED", f"Network error during upload: {net_err}") from net_err
        raise ProviderFailure("UPLOAD_FAILED", "Drive upload ended early")

    async def upload_file(self, credentials: dict[str, Any], local_path: Path, target_ref: dict[str, Any], progress: JobState) -> dict[str, Any]:
        _track_drive_job(progress)
        if self._use_mount(credentials):
            self._require_mount()
            rel = str(target_ref.get("relative_path") or local_path.name).strip("/")
            dest = (self._mount_path(target_ref) / rel).resolve()
            root = DRIVE_MOUNT.resolve()
            if dest != root and root not in dest.parents:
                raise ProviderFailure("UPLOAD_FAILED", "Drive target path escapes MyDrive")
            dest.parent.mkdir(parents=True, exist_ok=True)
            progress.set(step="uploading", current_file=dest.name)
            await asyncio.to_thread(shutil.copy2, local_path, dest)
            size = local_path.stat().st_size
            progress.add_bytes(size, size, "upload", str(local_path))
            return {"id": dest.relative_to(DRIVE_MOUNT).as_posix(), "name": dest.name, "path": dest.relative_to(DRIVE_MOUNT).as_posix()}
        if self._web_session(credentials):
            return await self._web_upload_file(credentials, local_path, target_ref, progress)
        rel = str(target_ref.get("relative_path") or local_path.name)
        parent = await self._api_ensure_relative_parent(credentials, self._api_parent(target_ref), rel)
        name = PurePosixPath(rel.replace("\\", "/")).name
        size = local_path.stat().st_size
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        progress.set(step="uploading", current_file=name)
        meta_dict: dict[str, Any] = {"name": name, "parents": [parent]}
        try:
            from ..utils.video_thumbnail import get_cached_thumbnail
            thumb_bytes = get_cached_thumbnail(local_path)
            if thumb_bytes and len(thumb_bytes) <= 2 * 1024 * 1024:
                meta_dict["contentHints"] = {
                    "thumbnail": {
                        "image": base64.urlsafe_b64encode(thumb_bytes).decode("ascii"),
                        "mimeType": "image/jpeg",
                    }
                }
        except Exception:
            pass
        if size <= API_MULTIPART_MAX:
            boundary = f"vaultbox-drive-{int(time.time() * 1000)}"
            body = _multipart_body(boundary, json.dumps(meta_dict, ensure_ascii=False), mime, await asyncio.to_thread(local_path.read_bytes))
            resp = await self._request(credentials, "POST", f"{DRIVE_UPLOAD_API}/files", params={"uploadType": "multipart", "fields": FIELDS, "supportsAllDrives": "true"}, headers={"Content-Type": f"multipart/related; boundary={boundary}"}, content=body)
            progress.add_bytes(size, size, "upload", str(local_path))
            return resp.json()
        return await self._api_resumable_upload(credentials, local_path, "POST", f"{DRIVE_UPLOAD_API}/files", meta_dict, progress)

    async def replace_file(self, credentials: dict[str, Any], local_path: Path, source_ref: dict[str, Any], progress: JobState) -> dict[str, Any]:
        _track_drive_job(progress)
        raw_fid = str(source_ref.get("id") or source_ref.get("path") or "")
        fid = _clean_id(raw_fid)
        if self._use_mount(credentials) and self._mount_ref(source_ref):
            self._require_mount()
            dest = self._mount_path(source_ref)
            if not dest.is_file():
                raise ProviderFailure("SOURCE_FILE_NOT_FOUND", "Drive mounted file path not found")
            raw_new_name = str(source_ref.get("name") or local_path.name or dest.name).strip()
            new_name = safe_name(raw_new_name) if raw_new_name else dest.name
            new_dest = dest.with_name(new_name)
            progress.set(step="uploading", current_file=new_dest.name)
            tmp_dest = dest.parent / f".tmp_vb_{os.getpid()}_{int(time.time() * 1000)}_{new_dest.name}"
            try:
                await asyncio.to_thread(shutil.copy2, local_path, tmp_dest)
                await asyncio.to_thread(os.replace, tmp_dest, new_dest)
                if new_dest.resolve() != dest.resolve():
                    await asyncio.to_thread(dest.unlink, True)
            finally:
                if tmp_dest.exists():
                    tmp_dest.unlink(missing_ok=True)
            size = local_path.stat().st_size
            progress.add_bytes(size, size, "upload", str(local_path))
            rel_posix = new_dest.relative_to(DRIVE_MOUNT).as_posix()
            return {"id": rel_posix, "name": new_dest.name, "path": rel_posix}
        if self._web_session(credentials):
            if not fid:
                raise ProviderFailure("SOURCE_FILE_NOT_FOUND", "Drive file id missing")
            name = str(source_ref.get("name") or local_path.name)
            mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
            return await self._web_replace_file(credentials, local_path, fid, name, mime, progress, source_ref=source_ref)
        if not fid:
            raise ProviderFailure("SOURCE_FILE_NOT_FOUND", "Drive file id missing")
        meta = (await self._request(credentials, "GET", f"{DRIVE_API}/files/{fid}", params={"fields": FIELDS, "supportsAllDrives": "true"})).json()
        if str(meta.get("mimeType") or "").startswith("application/vnd.google-apps."):
            raise ProviderFailure("UPLOAD_FAILED", "Drive Workspace files cannot be overwritten with binary upload")
        name = str(source_ref.get("name") or meta.get("name") or local_path.name)
        size = local_path.stat().st_size
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        progress.set(step="uploading", current_file=name)
        meta_dict: dict[str, Any] = {"name": name}
        try:
            from ..utils.video_thumbnail import get_cached_thumbnail
            thumb_bytes = get_cached_thumbnail(local_path)
            if thumb_bytes and len(thumb_bytes) <= 2 * 1024 * 1024:
                meta_dict["contentHints"] = {
                    "thumbnail": {
                        "image": base64.urlsafe_b64encode(thumb_bytes).decode("ascii"),
                        "mimeType": "image/jpeg",
                    }
                }
        except Exception:
            pass
        if size <= API_MULTIPART_MAX:
            boundary = f"vaultbox-drive-{int(time.time() * 1000)}"
            body = _multipart_body(boundary, json.dumps(meta_dict, ensure_ascii=False), mime, await asyncio.to_thread(local_path.read_bytes))
            resp = await self._request(credentials, "PATCH", f"{DRIVE_UPLOAD_API}/files/{fid}", params={"uploadType": "multipart", "fields": FIELDS, "supportsAllDrives": "true"}, headers={"Content-Type": f"multipart/related; boundary={boundary}"}, content=body)
            progress.add_bytes(size, size, "upload", str(local_path))
            out = resp.json()
            if out.get("id") != fid or int(out.get("size") or 0) != size:
                raise ProviderFailure("UPLOAD_FAILED", "Drive overwrite verification failed")
            return out
        return await self._api_resumable_upload(
            credentials,
            local_path,
            "PATCH",
            f"{DRIVE_UPLOAD_API}/files/{fid}",
            meta_dict,
            progress,
            expected_fid=fid,
        )

    async def _api_ensure_relative_parent(self, credentials: dict[str, Any], parent: str, relative_path: str) -> str:
        cache = self._folder_cache(credentials)
        locks = self._folder_locks(credentials)
        current = parent or "root"
        for part in _relative_folder_parts(relative_path):
            norm_part = _norm_folder_name(part)
            key = ("api", current, norm_part)
            known = cache.get(key)
            if known:
                current = known
                continue
            # Single-flight per (parent, name): concurrent uploads must not create the same folder twice.
            async with dict_lock(locks, key):
                known = cache.get(key)
                if not known:
                    query = f"'{_q_escape(current)}' in parents and name='{_q_escape(part)}' and mimeType='{FOLDER_MIME}' and trashed=false"
                    resp = await self._request(credentials, "GET", f"{DRIVE_API}/files", params={"q": query, "fields": "files(id,name)", "supportsAllDrives": "true", "includeItemsFromAllDrives": "true", "pageSize": "5"})
                    match = next(iter(resp.json().get("files") or []), None)
                    if match:
                        known = str(match["id"])
                    else:
                        created = await self._request(credentials, "POST", f"{DRIVE_API}/files", params={"fields": FIELDS, "supportsAllDrives": "true"}, json={"name": part, "mimeType": FOLDER_MIME, "parents": [current]})
                        known = str(created.json().get("id") or "")
                    cache[key] = known
            current = known
        return current

    async def _web_download_info(self, credentials: dict[str, Any], file_id: str) -> dict[str, Any]:
        file_id = _clean_id(file_id)
        params = {"id": file_id, "authuser": str(credentials.get("authuser") or "0"), "export": "download"}
        resp = None
        for attempt in range(2):
            headers = self._web_headers(credentials, {
                "x-json-requested": "true",
                "x-drive-first-party": "DriveWebUi",
                "content-type": "application/x-www-form-urlencoded;charset=UTF-8",
            }, auth=False)
            async with httpx.AsyncClient(timeout=60, follow_redirects=True, cookies=self._cookie_jar(credentials)) as client:
                try:
                    warmup = await client.get(f"{DRIVE_USERCONTENT}/auth_warmup", headers=self._web_headers(credentials, auth=False))
                    self._update_cookies_from_response(credentials, warmup)
                except Exception:
                    pass
                resp = await client.post(f"{DRIVE_USERCONTENT}/uc", params=params, headers=headers, content=b"")
                self._update_cookies_from_response(credentials, resp)
            if resp.status_code not in (401, 403):
                break
            if attempt == 0:
                await self._refresh_web_session(credentials)
        if resp is None or resp.status_code in (401, 403):
            raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "Drive web session expired or revoked", {"status": getattr(resp, "status_code", 0)})
        if resp.status_code in (400, 404, 500, 502, 503):
            url = f"{DRIVE_USERCONTENT}/download?id={file_id}&export=download&authuser={credentials.get('authuser') or '0'}&confirm=t"
            return {"url": url, "name": file_id}
        text = resp.text.lstrip(")]}'\n")
        try:
            payload = json.loads(text)
        except Exception:
            payload = {}
        return {
            "url": payload.get("downloadUrl") or f"{DRIVE_USERCONTENT}/download?id={file_id}&export=download&authuser={credentials.get('authuser') or '0'}&confirm=t",
            "name": payload.get("fileName") or "",
        }

    async def _web_upload_file(self, credentials: dict[str, Any], local_path: Path, target_ref: dict[str, Any], progress: JobState) -> dict[str, Any]:
        size = local_path.stat().st_size
        rel = str(target_ref.get("relative_path") or local_path.name)
        parent = await self._web_ensure_relative_parent(credentials, self._api_parent(target_ref), rel)
        name = PurePosixPath(rel.replace("\\", "/")).name
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        if size > WEB_MULTIPART_MAX:
            return await self._web_upload_resumable(credentials, local_path, parent, name, mime, progress)
        metadata = json.dumps({"title": name, "mimeType": mime, "parents": [{"id": parent}]}, ensure_ascii=False)
        encoded = base64.b64encode(await asyncio.to_thread(local_path.read_bytes)).decode("ascii")
        progress.set(step="uploading", current_file=name)
        boundary = f"vaultbox-drive-web-{int(time.time() * 1000)}"
        body = (
            f"--{boundary}\r\ncontent-type: application/json; charset=UTF-8\r\n\r\n"
            + metadata
            + f"\r\n--{boundary}\r\ncontent-transfer-encoding: base64\r\ncontent-type: {mime}\r\n\r\n"
            + encoded
            + f"\r\n--{boundary}--\r\n"
        ).encode("utf-8")
        resp = await self._web_request(
            credentials,
            "POST",
            f"{DRIVE_WEB_UPLOAD_API}/files",
            params={"uploadType": "multipart", "supportsTeamDrives": "true"},
            headers={"content-type": f"multipart/related; boundary={boundary}"},
            content=body,
        )
        progress.add_bytes(size, size, "upload", str(local_path))
        data = resp.json()
        return {"id": data.get("id"), "name": data.get("title") or data.get("name") or name}

    async def _web_ensure_relative_parent(self, credentials: dict[str, Any], parent: str, relative_path: str) -> str:
        cache = self._folder_cache(credentials)
        locks = self._folder_locks(credentials)
        current = parent or "root"
        for part in _relative_folder_parts(relative_path):
            norm_part = _norm_folder_name(part)
            cache_key = ("web", current, norm_part)
            known = cache.get(cache_key)
            if known:
                current = known
                continue
            async with dict_lock(locks, cache_key):
                known = cache.get(cache_key)
                if not known:
                    query = f"'{_q_escape(current)}' in parents and title='{_q_escape(part)}' and mimeType='{FOLDER_MIME}' and trashed = false"
                    try:
                        resp = await self._web_request(
                            credentials,
                            "GET",
                            f"{DRIVE_WEB_FILES_API}/files",
                            params={"supportsTeamDrives": "true", "includeTeamDriveItems": "true", "q": query, "fields": "items(id,title,mimeType)"},
                        )
                        match = next(iter(_parse_resp_json(resp).get("items") or []), None)
                        if match:
                            known = str(match.get("id") or "")
                    except Exception:
                        pass
                    if not known:
                        try:
                            listing = await self.list_files(credentials, current)
                            dir_items = [it for it in (listing.get("items") or []) if it.get("type") == "folder" and it.get("id")]
                            exact_m = next((it for it in dir_items if it.get("name") == part), None)
                            norm_m = exact_m or next(
                                (
                                    it for it in dir_items
                                    if _norm_folder_name(str(it.get("name") or "")) in {norm_part, _norm_folder_name(safe_name(part, is_dir=True))}
                                ),
                                None,
                            )
                            if norm_m and norm_m.get("id"):
                                known = str(norm_m["id"])
                        except Exception:
                            pass
                    if not known:
                        resp = await self._web_request(
                            credentials,
                            "POST",
                            f"{DRIVE_WEB_FILES_API}/files",
                            params={"supportsTeamDrives": "true", "fields": "id,title,mimeType,parents"},
                            json={"title": part, "mimeType": FOLDER_MIME, "parents": [{"id": current}]},
                        )
                        known = str(_parse_resp_json(resp).get("id") or "")
                    cache[cache_key] = known
            current = known
        return current

    async def _query_resumable_offset(self, client: Any, credentials: dict[str, Any], session_uri: str, size: int) -> int:
        try:
            headers = self._web_headers(credentials, {
                "content-length": "0",
                "content-range": f"bytes */{size}",
            })
            resp = await self._send_request(client, "PUT", session_uri, headers=headers)
            self._update_cookies_from_response(credentials, resp)
            if resp.status_code == 308:
                rng = resp.headers.get("Range") or resp.headers.get("range") or ""
                return int(rng.rsplit("-", 1)[1]) + 1 if "-" in rng else 0
            if resp.status_code in (200, 201):
                return size
        except Exception:
            pass
        return 0

    async def _web_upload_resumable(self, credentials: dict[str, Any], local_path: Path, parent: str, name: str, mime: str, progress: JobState) -> dict[str, Any]:
        size = local_path.stat().st_size
        init_headers = {
            "content-type": "application/json",
            "x-upload-content-type": mime,
            "x-upload-content-length": str(size),
        }
        progress.set(step="uploading", current_file=name)
        init_payload = json.dumps({"title": name, "mimeType": mime, "parents": [{"id": parent}]})
        async def new_session() -> str:
            init = await self._web_request(
                credentials,
                "POST",
                f"{DRIVE_WEB_UPLOAD_API}/files",
                params={"uploadType": "resumable", "supportsTeamDrives": "true"},
                headers=init_headers,
                content=init_payload,
            )
            session_uri = init.headers.get("Location") or init.headers.get("location")
            if not session_uri:
                raise ProviderFailure("UPLOAD_FAILED", "Drive web resumable session missing")
            return str(session_uri)

        session = await new_session()
        offset = 0
        client = self._client()
        with local_path.open("rb") as fh:
            while offset < size:
                progress.check_cancelled()
                data_offset = offset
                data = await asyncio.to_thread(_read_at, fh, offset, min(CHUNK, size - offset))
                if not data:
                    break
                end = offset + len(data) - 1
                for attempt in range(5):
                    if offset >= size:
                        return {"id": "", "name": name}
                    if offset != data_offset:
                        data_offset = offset
                        data = await asyncio.to_thread(_read_at, fh, offset, min(CHUNK, size - offset))
                        if not data:
                            break
                        end = offset + len(data) - 1
                    try:
                        chunk_headers = self._web_headers(credentials, {
                            "content-length": str(len(data)),
                            "content-range": f"bytes {offset}-{end}/{size}",
                            "content-type": mime,
                        })
                        resp = await self._send_request(
                            client,
                            "PUT",
                            session,
                            headers=chunk_headers,
                            content=data,
                        )
                        self._update_cookies_from_response(credentials, resp)
                        if resp.status_code in (200, 201):
                            progress.add_bytes(len(data), size, "upload", str(local_path))
                            result = resp.json()
                            return {"id": result.get("id"), "name": result.get("title") or result.get("name") or name}
                        if resp.status_code == 308:
                            rng = resp.headers.get("Range") or resp.headers.get("range") or ""
                            next_offset = int(rng.rsplit("-", 1)[1]) + 1 if "-" in rng else end + 1
                            progress.add_bytes(max(0, next_offset - offset), size, "upload", str(local_path))
                            offset = next_offset
                            break
                        if resp.status_code in (401, 403):
                            session_ok = await self._refresh_web_session(credentials)
                            if attempt < 4:
                                await asyncio.sleep(min(2 ** attempt, 4))
                                new_offset = await self._query_resumable_offset(client, credentials, session, size)
                                if new_offset >= size:
                                    progress.add_bytes(max(0, size - offset), size, "upload", str(local_path))
                                    return {"id": "", "name": name}
                                if new_offset > offset:
                                    progress.add_bytes(new_offset - offset, size, "upload", str(local_path))
                                offset = new_offset
                                if offset == 0:
                                    session = await new_session()
                                continue
                            if resp.status_code == 403 and (session_ok or _is_rate_limit_or_transient_403(resp.text[:500])):
                                raise ProviderFailure("UPLOAD_FAILED", f"Drive web upload rejected ({resp.status_code}): {resp.text[:300]}", {"status": resp.status_code})
                            raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "Drive web session expired or revoked")
                        if resp.status_code >= 500 or resp.status_code in (400, 404, 408, 410, 429):
                            if attempt < 4:
                                await asyncio.sleep(min(2 ** attempt, 8))
                                new_offset = await self._query_resumable_offset(client, credentials, session, size)
                                if new_offset >= size:
                                    progress.add_bytes(max(0, size - offset), size, "upload", str(local_path))
                                    return {"id": "", "name": name}
                                if new_offset > offset:
                                    progress.add_bytes(new_offset - offset, size, "upload", str(local_path))
                                offset = new_offset
                                if offset == 0 and resp.status_code in (400, 404, 410):
                                    session = await new_session()
                                continue
                        raise ProviderFailure("UPLOAD_FAILED", resp.text[:500], {"status": resp.status_code})
                    except (httpx.HTTPError, OSError) as net_err:
                        if attempt < 4:
                            await asyncio.sleep(min(2 ** attempt, 8))
                            new_offset = await self._query_resumable_offset(client, credentials, session, size)
                            if new_offset >= size:
                                progress.add_bytes(max(0, size - offset), size, "upload", str(local_path))
                                return {"id": "", "name": name}
                            if new_offset > offset:
                                progress.add_bytes(new_offset - offset, size, "upload", str(local_path))
                            offset = new_offset
                            continue
                        raise ProviderFailure("UPLOAD_FAILED", f"Network error during upload: {net_err}")
        raise ProviderFailure("UPLOAD_FAILED", "Drive web resumable upload ended early")

    async def resolve_item_parent_id(self, credentials: dict[str, Any], item: dict[str, Any]) -> str | None:
        if not isinstance(item, dict):
            return None
        meta_obj = item.get("meta") if isinstance(item.get("meta"), dict) else {}
        raw_parents = item.get("parents")
        first_p = ""
        if isinstance(raw_parents, list) and raw_parents:
            p0 = raw_parents[0]
            first_p = str(p0.get("id") if isinstance(p0, dict) else p0 or "").strip()
        known = _clean_id(
            item.get("real_parent_id")
            or item.get("parent_id")
            or item.get("parentId")
            or first_p
            or meta_obj.get("real_parent_id")
            or meta_obj.get("parent_id")
            or meta_obj.get("parentId")
            or ""
        )
        if known == "/" and (item.get("parent_is_root") or meta_obj.get("parent_is_root")):
            return "root"
        if known and known not in {"/", "*"}:
            return known
        if item.get("parent_is_root") or meta_obj.get("parent_is_root"):
            return "root"

        if self._use_mount(credentials) and self._mount_ref(item):
            try:
                p = self._mount_path(item)
                rel_p = p.parent.relative_to(DRIVE_MOUNT.resolve()).as_posix()
                return "/" if rel_p in {"", "."} else f"/{rel_p}"
            except Exception:
                return None

        fid = _clean_id(item.get("real_file_id") or item.get("id") or item.get("path") or "")
        if not fid or "/" in fid or fid in {"root", "*"}:
            return None

        cache = self._folder_cache(credentials)
        cache_key = ("item_parent", fid)
        cached = cache.get(cache_key)
        if cached:
            return cached

        try:
            if self._web_session(credentials):
                resp = await self._web_request(
                    credentials,
                    "GET",
                    f"{DRIVE_WEB_FILES_API}/files/{fid}",
                    params={"fields": "parents(id,isRoot)", "supportsTeamDrives": "true"},
                )
                body = _parse_resp_json(resp)
                parents = (body.get("parents") if isinstance(body, dict) else None) or []
                if parents:
                    p0 = parents[0]
                    if isinstance(p0, dict):
                        pid = "root" if (p0.get("isRoot") and not p0.get("id")) else _clean_id(p0.get("id") or "")
                    else:
                        pid = _clean_id(p0)
                    if pid:
                        cache[cache_key] = pid
                        return pid
                if isinstance(body, dict) and "parents" in body:
                    cache[cache_key] = "root"
                    return "root"
                return None

            resp = await self._request(
                credentials,
                "GET",
                f"{DRIVE_API}/files/{fid}",
                params={"fields": "parents", "supportsAllDrives": "true"},
            )
            body = resp.json()
            parents = (body.get("parents") if isinstance(body, dict) else None) or []
            if parents:
                pid = _clean_id(parents[0])
                if pid:
                    cache[cache_key] = pid
                    return pid
            if isinstance(body, dict) and ("parents" in body or body.get("id")):
                cache[cache_key] = "root"
                return "root"
        except Exception:
            return None
        return None

    async def _web_replace_file(self, credentials: dict[str, Any], local_path: Path, fid: str, name: str, mime: str, progress: JobState, source_ref: dict[str, Any] | None = None) -> dict[str, Any]:
        parent = ""
        if source_ref:
            parent = await self.resolve_item_parent_id(credentials, source_ref) or ""
        if not parent:
            parent = await self.resolve_item_parent_id(credentials, {"id": fid}) or "root"

        upload_target = {"id": parent, "name": name, "relative_path": name}
        res = await self._web_upload_file(credentials, local_path, upload_target, progress)
        if fid and not res.get("id"):
            res["id"] = fid

        if fid and fid != res.get("id"):
            try:
                await self.delete_file(credentials, {"id": fid})
            except Exception:
                pass
        return res

    async def delete_file(self, credentials: dict[str, Any], file_ref: dict[str, Any]) -> dict[str, Any]:
        if self._use_mount(credentials) and self._mount_ref(file_ref):
            self._require_mount()
            dest = self._mount_path(file_ref)
            if dest.is_file():
                dest.unlink(missing_ok=True)
            elif dest.is_dir():
                shutil.rmtree(dest, ignore_errors=True)
            return {"ok": True}
        fid = _clean_id(file_ref.get("id") or file_ref.get("path") or "")
        if not fid:
            return {"ok": False, "error": "Drive file id missing"}
        if self._web_session(credentials):
            try:
                resp = await self._web_request(
                    credentials,
                    "POST",
                    "https://drivefrontend-pa.clients6.google.com/v1/items:delete",
                    headers={"content-type": "application/json+protobuf"},
                    json=[[fid]],
                )
                if resp.status_code in (200, 204):
                    return {"ok": True}
            except Exception:
                pass
            del_resp = await self._web_request(
                credentials,
                "DELETE",
                f"{DRIVE_WEB_FILES_API}/files/{fid}",
            )
            return {"ok": del_resp.status_code in (200, 204)}
        resp = await self._request(credentials, "DELETE", f"{DRIVE_API}/files/{fid}", params={"supportsAllDrives": "true"})
        return {"ok": resp.status_code in (200, 204)}

    async def delete_item(self, credentials: dict[str, Any], file_ref: dict[str, Any]) -> dict[str, Any]:
        return await self.delete_file(credentials, file_ref)

