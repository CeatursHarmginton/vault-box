from __future__ import annotations

import asyncio
import base64
import errno
import hashlib
import hmac
import json
import mimetypes
import re
import time
import uuid
import weakref
import xml.etree.ElementTree as ET
from email.utils import formatdate
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

import httpx

from .base import BaseProvider, ProviderFailure, _loop_store, dict_lock, safe_name, shared_client, stream_download
from ..config import PIKPAK_UPLOAD_CONCURRENCY
from ..jobs.progress import JobState

RELAY_MICRO_BATCH_MAX_FILES = 32
RELAY_MICRO_BATCH_MAX_BYTES = 3 * 1024 * 1024 * 1024
RELAY_DELETE_FLUSH_THRESHOLD = 8
RELAY_DELETE_FLUSH_BYTES = 512 * 1024 * 1024


def _is_transient_pikpak_error(exc: BaseException | None) -> bool:
    if exc is None:
        return False
    details = getattr(exc, "details", None) if isinstance(getattr(exc, "details", None), dict) else {}
    status = int(details.get("status") or details.get("status_code") or 0)
    if status in {429, 500, 502, 503, 504}:
        return True
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "internal service error",
            "try again later",
            "too many requests",
            "rate limit",
            "temporarily",
            "timeout",
            "timed out",
        )
    )


def _is_quota_or_space_error(exc: BaseException | None) -> bool:
    if exc is None:
        return False
    details = getattr(exc, "details", None) if isinstance(getattr(exc, "details", None), dict) else {}
    err_code = str(details.get("error_code") or "").lower()
    if any(k in err_code for k in ("space", "quota", "storage", "exceeded")):
        return True
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "enough free space",
            "enough space",
            "do not fit any pikpak",
            "space_not_enough",
            "not enough space",
            "storage_exceeded",
            "quota exceeded",
            "insufficient storage",
            "file_space_not_enough",
        )
    )


def _is_account_fatal_relay_error(exc: BaseException | None) -> bool:
    if exc is None:
        return False
    code = str(getattr(exc, "code", "") or "").upper()
    if code == "INVALID_PROVIDER_CREDENTIALS":
        return True
    msg = str(exc).lower()
    return any(k in msg for k in ("auth_expired", "invalid refresh token", "unauthenticated", "disabled", "captcha_required"))


def _fmt_exc(exc: BaseException) -> str:
    msg = str(exc).strip()
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__

API = "https://api-drive.mypikpak.com"
USER = "https://user.mypikpak.com"
CLIENT_ID = "YNxT9w7GMdWvEOKa"
CLIENT_SECRET = "dbw2OtmVEeuUvIptb1Coyg"
CLIENT_VERSION = "1.47.1"
PACKAGE = "com.pikcloud.pikpak"
WEB_CLIENT_ID = "YUMx5nI8ZU8Ap8pm"
WEB_CLIENT_VERSION = "2.0.0"
WEB_PACKAGE = "mypikpak.com"
MIN_PART = 5 * 1024 * 1024
PART = 8 * 1024 * 1024
SALTS = ["Gez0T9ijiI9WCeTsKSg3SMlx", "zQdbalsolyb1R/", "ftOjr52zt51JD68C3s", "yeOBMH0JkbQdEFNNwQ0RI9T3wU/v", "BRJrQZiTQ65WtMvwO", "je8fqxKPdQVJiy1DM6Bc9Nb1", "niV", "9hFCW2R1", "sHKHpe2i96", "p7c5E6AcXQ/IJUuAEC9W6", "", "aRv9hjc9P+Pbn+u3krN6", "BzStcgE8qVdqjEH16l4", "SqgeZvL5j9zoHP95xWHt", "zVof5yaJkPe3VFpadPof"]
WEB_SALTS = ["C9qPpZLN8ucRTaTiUMWYS9cQvWOE", "+r6CQVxjzJV6LCV", "F", "pFJRC", "9WXYIDGrwTCz2OiVlgZa90qpECPD6olt", "/750aCr4lm/Sly/c", "RB+DT/gZCrbV", "", "CyLsf7hdkIRxRm215hl", "7xHvLi2tOYP0Y92b", "ZGTXXxu8E/MIWaEDB+Sm/", "1UI3", "E7fP5Pfijd+7K+t6Tg/NhuLq0eEUVChpJSkrKxpO", "ihtqpG6FMt65+Xk+tWUH2", "NhXXU9rg4XXdzo7u5o"]

def _task_id(data: dict[str, Any]) -> str:
    return str(((data.get("file") or {}).get("params") or {}).get("task_id") or (data.get("task") or {}).get("id") or "")

def _file_id(data: dict[str, Any]) -> str:
    return str((data.get("file") or data).get("id") or "")


def _norm_pikpak_parent_id(raw: Any) -> str:
    val = str(raw or "").strip()
    if val.startswith("id:"):
        val = val[3:].strip()
    if val in {"", "/", "root", "*"}:
        return ""
    return val


def _norm_relay_name(name: Any) -> str:
    return str(name or "").strip().casefold()


def _extract_item_parent_hint(item: dict[str, Any]) -> str:
    meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
    parent_folder = item.get("_parent_folder") if isinstance(item.get("_parent_folder"), dict) else {}
    explicit = _norm_pikpak_parent_id(
        item.get("real_parent_id")
        or item.get("parent_id")
        or item.get("parentId")
        or meta.get("real_parent_id")
        or meta.get("parent_id")
        or meta.get("parentId")
        or ""
    )
    if explicit:
        return explicit
    rel = str(item.get("_relative_path") or "").replace("\\", "/").strip("/")
    if rel and "/" in rel:
        parent_dir = str(Path(rel).parent.as_posix()).strip("/")
        if parent_dir and parent_dir != ".":
            return f"rel:{parent_dir}"
    pf_id = _norm_pikpak_parent_id(parent_folder.get("id") or "")
    if pf_id:
        return pf_id
    pf_pfx = str(item.get("_parent_prefix") or item.get("relative_dir") or "").replace("\\", "/").strip("/")
    if pf_pfx:
        return f"rel:{pf_pfx}"
    return ""


def _partition_share_item_chunks(items: list[dict[str, Any]]) -> list[list[str]]:
    """Group items so each PikPak share/restore call has a uniform parent hint and unique filenames."""
    chunks: list[tuple[str, set[str], list[str]]] = []
    for it in items:
        fid = str(it.get("id") or "").strip()
        if not fid:
            continue
        p_hint = str(it.get("parent_id") or "")
        n_key = _norm_relay_name(it.get("name") or fid)
        placed = False
        for ch_parent, ch_names, ch_fids in chunks:
            if ch_parent == p_hint and (not n_key or n_key not in ch_names):
                ch_fids.append(fid)
                if n_key:
                    ch_names.add(n_key)
                placed = True
                break
        if not placed:
            chunks.append((p_hint, {n_key} if n_key else set(), [fid]))
    return [ch_fids for _, _, ch_fids in chunks if ch_fids]

def _token(c: dict[str, Any]) -> tuple[str, str]:
    if c.get("encoded_token"):
        try:
            data = json.loads(base64.b64decode(str(c["encoded_token"])).decode())
            at = str(data.get("access_token") or c.get("access_token") or c.get("token") or "")
            rt = str(data.get("refresh_token") or c.get("refresh_token") or "")
            if at or rt:
                return at, rt
        except Exception:
            pass
    return str(c.get("access_token") or c.get("token") or ""), str(c.get("refresh_token") or "")


def _jwt_claims(access_token: str) -> dict[str, Any]:
    parts = str(access_token or "").strip().split(".")
    if len(parts) != 3 or not parts[1]:
        return {}
    try:
        padded = parts[1] + "=" * ((4 - len(parts[1]) % 4) % 4)
        obj = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


_LIVE_PIKPAK_TOKENS: dict[str, dict[str, str]] = {}
_LIVE_TOKEN_SEQ: dict[str, int] = {}
_ACTIVE_PIKPAK_JOBS: dict[int, weakref.ReferenceType[JobState]] = {}


def _track_pikpak_job(job: JobState | None) -> None:
    if job is None:
        return
    jid = id(job)
    if jid not in _ACTIVE_PIKPAK_JOBS:
        try:
            _ACTIVE_PIKPAK_JOBS[jid] = weakref.ref(job, lambda _r, k=jid: _ACTIVE_PIKPAK_JOBS.pop(k, None))
        except TypeError:
            pass


def _iter_active_pikpak_jobs() -> list[JobState]:
    out: list[JobState] = []
    for k, ref_obj in list(_ACTIVE_PIKPAK_JOBS.items()):
        j = ref_obj()
        if j is None:
            _ACTIVE_PIKPAK_JOBS.pop(k, None)
        else:
            out.append(j)
    return out


def _stable_pikpak_identity(c: dict[str, Any] | None, access_token: str = "", user_id: str = "", device_id: str = "") -> str:
    d = c if isinstance(c, dict) else {}
    claims = _jwt_claims(access_token) if access_token else {}
    acc_id = str(d.get("account_id") or d.get("accountId") or "").strip()
    if acc_id:
        return f"acc:{acc_id}"
    uid = str(user_id or d.get("user_id") or d.get("sub") or claims.get("sub") or "").strip()
    if uid:
        return f"uid:{uid}"
    dev = str(device_id or d.get("device_id") or d.get("deviceid") or "").strip()
    if dev:
        return f"dev:{dev}"
    return ""


def sync_pikpak_live_credentials(creds: dict[str, Any] | None) -> bool:
    if not isinstance(creds, dict):
        return False
    at, rt = _token(creds)
    if not at:
        return False
    ident = _stable_pikpak_identity(creds, access_token=at)
    if not ident:
        return False
    claims = _jwt_claims(at)
    prev = _LIVE_PIKPAK_TOKENS.get(ident) or {}
    entry = {
        "access_token": at,
        "refresh_token": rt or str(prev.get("refresh_token") or ""),
        "user_id": str(creds.get("user_id") or creds.get("sub") or claims.get("sub") or prev.get("user_id") or ""),
        "aud": str(creds.get("aud") or claims.get("aud") or prev.get("aud") or ""),
        "device_id": str(creds.get("device_id") or creds.get("deviceid") or prev.get("device_id") or ""),
    }
    changed = entry.get("access_token") != prev.get("access_token") or entry.get("refresh_token") != prev.get("refresh_token")
    _LIVE_PIKPAK_TOKENS[ident] = entry
    if changed:
        _LIVE_TOKEN_SEQ[ident] = _LIVE_TOKEN_SEQ.get(ident, 0) + 1
    return changed


def apply_live_credentials_sync(job: JobState | None, payload: dict[str, Any] | None) -> bool:
    if job is None or not isinstance(payload, dict):
        return False
    provider = str(payload.get("provider") or "").strip().lower()
    account_id = str(payload.get("accountId") or payload.get("account_id") or "").strip()
    creds = payload.get("credentials") if isinstance(payload.get("credentials"), dict) else None
    if not creds:
        return False
    updated = False
    if isinstance(getattr(job, "payload", None), dict):
        for sec_name in ("source", "target"):
            sec = job.payload.get(sec_name)
            if not isinstance(sec, dict):
                continue
            sec_prov = str(sec.get("provider") or "").strip().lower()
            sec_acc = str(sec.get("accountId") or sec.get("account_id") or "").strip()
            if (not provider or sec_prov == provider or (sec_name == "source" and provider == "pikpak" and isinstance(sec.get("relayConfig"), dict))) and (not account_id or sec_acc == account_id):
                if isinstance(sec.get("credentials"), dict):
                    sec["credentials"].update(creds)
                else:
                    sec["credentials"] = dict(creds)
                updated = True
            relay_cfg = sec.get("relayConfig")
            if provider == "pikpak" and isinstance(relay_cfg, dict) and str(relay_cfg.get("source_account_id") or "").strip() == account_id:
                if isinstance(relay_cfg.get("source_credentials"), dict):
                    relay_cfg["source_credentials"].update(creds)
                else:
                    relay_cfg["source_credentials"] = dict(creds)
                updated = True
            for it in sec.get("items") or []:
                if not isinstance(it, dict):
                    continue
                it_prov = str(it.get("provider") or (it.get("meta") or {}).get("provider") or sec_prov).strip().lower()
                it_acc = str(it.get("accountId") or it.get("account_id") or "").strip()
                if (not provider or it_prov == provider) and account_id and it_acc == account_id:
                    if isinstance(it.get("credentials"), dict):
                        it["credentials"].update(creds)
                        updated = True
                t_creds = it.get("target_credentials")
                if isinstance(t_creds, dict) and account_id and str(t_creds.get("account_id") or t_creds.get("accountId") or "").strip() == account_id:
                    t_creds.update(creds)
                    updated = True
        opts = job.payload.get("options") if isinstance(job.payload.get("options"), dict) else {}
        vd_pool = opts.get("vaultdata_pool") if isinstance(opts.get("vaultdata_pool"), dict) else None
        if isinstance(vd_pool, dict) and account_id and str(vd_pool.get("pool_account_id") or "").strip() == account_id:
            if isinstance(vd_pool.get("credentials"), dict):
                vd_pool["credentials"].update(creds)
            else:
                vd_pool["credentials"] = dict(creds)
            updated = True
    if provider == "pikpak" or creds.get("encoded_token"):
        if sync_pikpak_live_credentials({**creds, **({"account_id": account_id} if account_id else {})}):
            updated = True
    elif provider == "drive":
        from .drive import sync_drive_live_credentials
        if sync_drive_live_credentials({**creds, **({"account_id": account_id} if account_id else {})}):
            updated = True
    elif provider == "terabox":
        from .terabox import sync_terabox_live_credentials
        if sync_terabox_live_credentials({**creds, **({"account_id": account_id} if account_id else {})}):
            updated = True
    req = getattr(job, "auth_refresh_request", None)
    if isinstance(req, dict) and (not account_id or str(req.get("accountId") or "") == account_id):
        job.auth_refresh_request = None
        job.updated_at = time.time()
    if updated:
        label = str(creds.get("label") or account_id or provider or "account")
        job.log(f"[Auth-Sync] Đã tự động cập nhật token mới từ App cho tài khoản {label}")
    return updated

def _captcha_sign(device_id: str, ts: str) -> str:
    sign = CLIENT_ID + CLIENT_VERSION + PACKAGE + device_id + ts
    for salt in SALTS:
        sign = hashlib.md5((sign + salt).encode()).hexdigest()
    return f"1.{sign}"

def _web_device_id(device_id: str) -> str:
    return str(device_id or "").split(".")[-1][:32]

def _web_captcha_sign(device_id: str, ts: str) -> str:
    sign = WEB_CLIENT_ID + WEB_CLIENT_VERSION + WEB_PACKAGE + _web_device_id(device_id) + ts
    for salt in WEB_SALTS:
        sign = hashlib.md5((sign + salt).encode()).hexdigest()
    return f"1.{sign}"

def _ua(device_id: str, user_id: str = "") -> str:
    sha = hashlib.sha1(f"{device_id}{PACKAGE}1appkey".encode()).hexdigest()
    devsign = f"div101.{device_id}{hashlib.md5(sha.encode()).hexdigest()}"
    return f"ANDROID-{PACKAGE}/{CLIENT_VERSION} protocolVersion/200 clientid/{CLIENT_ID} clientversion/{CLIENT_VERSION} networktype/WIFI deviceid/{device_id} devicesign/{devsign} sdkversion/2.0.4.204000 datetime/{int(time.time()*1000)} usrno/{user_id} appname/{PACKAGE} devicename/Xiaomi_M2004j7ac osversion/13 platformversion/10 devicemodel/M2004J7AC"

def _gcid(path: Path, size: int) -> str:
    piece = 0x40000
    while size and size / piece > 0x200:
        piece <<= 1
    outer = hashlib.sha1()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(piece), b""):
            outer.update(hashlib.sha1(chunk).digest())
    return outer.hexdigest()

def _oss_resource(bucket: str, key: str, query: dict[str, str] | None = None) -> str:
    out = f"/{bucket}/{key}"
    if not query:
        return out
    parts = [k if query[k] == "" else f"{k}={query[k]}" for k in ("uploads", "partNumber", "uploadId") if k in query]
    return out + ("?" + "&".join(parts) if parts else "")

def _oss_headers(params: dict[str, Any], method: str, content_type: str, query: dict[str, str] | None = None, content_md5: str = "") -> dict[str, str]:
    date = formatdate(usegmt=True)
    oss = {"x-oss-date": date, "x-oss-security-token": str(params.get("security_token") or ""), "x-oss-user-agent": "aliyun-sdk-js/6.23.0 Chrome 148.0.0.0 on Windows 10 64-bit"}
    canonical = "".join(f"{k}:{oss[k]}\n" for k in sorted(oss))
    raw = f"{method.upper()}\n{content_md5}\n{content_type}\n{date}\n{canonical}{_oss_resource(str(params.get('bucket') or ''), str(params.get('key') or ''), query)}"
    sig = base64.b64encode(hmac.new(str(params.get("access_key_secret") or "").encode(), raw.encode(), hashlib.sha1).digest()).decode()
    return {"Authorization": f"OSS {params.get('access_key_id')}:{sig}", **oss, "Content-Type": content_type, **({"Content-MD5": content_md5} if content_md5 else {})}

def _xml(raw: str, tag: str) -> str:
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return ""
    node = root.find(f".//{tag}")
    return node.text if node is not None and node.text else ""

DEFAULT_CHROME_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"


class PikPakSession:
    def __init__(self, c: dict[str, Any]) -> None:
        self.credentials = c
        self.access_token, self.refresh_token = _token(c)
        claims = _jwt_claims(self.access_token)
        self.user_id = str(c.get("user_id") or c.get("sub") or claims.get("sub") or "")
        self.raw_device_id = str(c.get("raw_device_id") or c.get("device_id") or c.get("deviceid") or "")
        self.device_id = str(c.get("device_id") or c.get("deviceid") or hashlib.md5(self.access_token.encode()).hexdigest())
        self.aud = str(c.get("aud") or claims.get("aud") or "")
        self._ident = _stable_pikpak_identity(c, access_token=self.access_token, user_id=self.user_id, device_id=self.device_id)
        if self._ident:
            live = _LIVE_PIKPAK_TOKENS.get(self._ident)
            if live and live.get("access_token") and live.get("access_token") != self.access_token:
                # Adopt newer token if the live token has a strictly later JWT exp (or current token has no exp)
                cur_exp = int(claims.get("exp") or 0)
                live_exp = int(_jwt_claims(live["access_token"]).get("exp") or 0)
                if live_exp >= cur_exp:
                    self.access_token = live["access_token"]
                    if live.get("refresh_token"):
                        self.refresh_token = live["refresh_token"]
                    if live.get("user_id"):
                        self.user_id = live["user_id"]
                    if live.get("aud"):
                        self.aud = live["aud"]
                    self._persist_tokens_to_credentials(push_live=False)
        self._last_synced_access_token = self.access_token
        self._last_synced_refresh_token = self.refresh_token
        self.captcha = ""

    def account_key(self) -> str:
        c = self.credentials if isinstance(self.credentials, dict) else {}
        raw = str(c.get("account_id") or c.get("accountId") or self.user_id or self.device_id or self.refresh_token or "")
        return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:16] if raw else str(id(self.credentials))

    def _is_web_session(self) -> bool:
        c = self.credentials if isinstance(self.credentials, dict) else {}
        src = str(c.get("source") or "").lower()
        return (
            str(self.raw_device_id).startswith("wdi")
            or str(self.device_id).startswith("wdi")
            or self.aud == WEB_CLIENT_ID
            or "web" in src
            or "browser" in src
            or "export" in src
        )

    def headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        if not self.access_token:
            raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "PikPak access token missing")
        c = self.credentials if isinstance(self.credentials, dict) else {}
        ua = str(c.get("user_agent") or "").strip()
        is_web = self._is_web_session()
        dev32 = _web_device_id(self.device_id)
        if not ua:
            ua = DEFAULT_CHROME_UA if is_web else _ua(dev32 or self.device_id, self.user_id)
        h = {
            "Authorization": f"Bearer {self.access_token}",
            "User-Agent": ua,
            "X-Device-Id": dev32 if is_web else (dev32 or self.device_id),
            "Origin": "https://mypikpak.com",
            "Referer": "https://mypikpak.com/",
            "Content-Type": "application/json; charset=utf-8",
        }
        if self.captcha:
            h["X-Captcha-Token"] = self.captcha
        h.update(extra or {})
        return h

    @staticmethod
    def _api_client() -> httpx.AsyncClient:
        return shared_client(
            "pikpak:api",
            timeout=httpx.Timeout(60.0, connect=20.0),
            follow_redirects=True,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )

    def _persist_tokens_to_credentials(self, *, push_live: bool = True) -> None:
        if isinstance(self.credentials, dict):
            self.credentials["access_token"] = self.access_token
            if self.refresh_token:
                self.credentials["refresh_token"] = self.refresh_token
            if self.user_id:
                self.credentials["user_id"] = self.user_id
            if self.aud:
                self.credentials["aud"] = self.aud
            if self.access_token and self.refresh_token:
                self.credentials["encoded_token"] = base64.b64encode(
                    json.dumps({"access_token": self.access_token, "refresh_token": self.refresh_token}).encode("utf-8")
                ).decode("ascii")
        if push_live and self._ident and self.access_token:
            sync_pikpak_live_credentials({
                **(self.credentials if isinstance(self.credentials, dict) else {}),
                "access_token": self.access_token,
                "refresh_token": self.refresh_token,
                "user_id": self.user_id,
                "aud": self.aud,
                "device_id": self.device_id,
            })

    async def _password_signin(self) -> bool:
        if not isinstance(self.credentials, dict):
            return False
        username = str(self.credentials.get("login_username") or self.credentials.get("username") or self.credentials.get("email") or "").strip()
        password = str(self.credentials.get("password") or "").strip()
        if not username or not password:
            return False
        try:
            dev32 = _web_device_id(self.device_id) or uuid.uuid4().hex
            ua = str(self.credentials.get("user_agent") or "").strip() or DEFAULT_CHROME_UA
            signin_url = f"{USER}/v1/auth/signin"
            metas: dict[str, str] = {}
            if re.match(r"\w+([-+.]\w+)*@\w+([-.]\w+)*\.\w+([-.]\w+)*", username):
                metas["email"] = username
            elif re.match(r"\d{11,18}$", username):
                metas["phone_number"] = username
            else:
                metas["username"] = username
            cap_resp = await self._api_client().post(
                f"{USER}/v1/shield/captcha/init",
                json={
                    "client_id": CLIENT_ID,
                    "action": f"POST:{signin_url}",
                    "device_id": dev32,
                    "meta": metas,
                },
                headers={
                    "User-Agent": ua,
                    "Content-Type": "application/json; charset=utf-8",
                    "Accept": "application/json",
                    "X-Device-Id": dev32,
                },
                timeout=20.0,
            )
            cap_data = cap_resp.json() if cap_resp.text else {}
            captcha_token = str(cap_data.get("captcha_token") or "")
            if cap_resp.status_code >= 400 or not captcha_token:
                return False
            resp = await self._api_client().post(
                signin_url,
                json={
                    "client_id": CLIENT_ID,
                    "client_secret": CLIENT_SECRET,
                    "username": username,
                    "password": password,
                    "captcha_token": captcha_token,
                },
                headers={
                    "User-Agent": ua,
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Accept": "application/json",
                    "X-Device-Id": dev32,
                },
                timeout=20.0,
            )
            if resp.status_code >= 400:
                return False
            data = resp.json() if resp.text else {}
            if not data.get("access_token"):
                return False
            self.access_token = str(data["access_token"])
            self.refresh_token = str(data.get("refresh_token") or self.refresh_token)
            if data.get("sub") or data.get("user_id"):
                self.user_id = str(data.get("sub") or data.get("user_id"))
            self.aud = str(_jwt_claims(self.access_token).get("aud") or CLIENT_ID)
            self._persist_tokens_to_credentials()
            return True
        except Exception:
            return False

    async def _await_desktop_token_sync(self, failed_tok: str) -> bool:
        c = self.credentials if isinstance(self.credentials, dict) else {}
        if str(c.get("source") or "") == "vaultbox_server_relay":
            return False
        acc_id = str(c.get("account_id") or c.get("accountId") or "").strip()
        if not acc_id or not self._ident:
            return False
        matching_jobs = [
            j for j in _iter_active_pikpak_jobs()
            if str(getattr(j, "status", "")).lower() not in {"completed", "failed", "cancelled"}
        ]
        if not matching_jobs:
            return False
        start_seq = _LIVE_TOKEN_SEQ.get(self._ident, 0)
        nonce = uuid.uuid4().hex[:12]
        req_obj = {"provider": "pikpak", "accountId": acc_id, "nonce": nonce, "ts": time.time()}
        for j in matching_jobs:
            j.auth_refresh_request = req_obj
            j.updated_at = time.time()
        try:
            for _ in range(75):
                await asyncio.sleep(0.2)
                live = _LIVE_PIKPAK_TOKENS.get(self._ident)
                if live and live.get("access_token") and live["access_token"] != failed_tok:
                    self.access_token = live["access_token"]
                    if live.get("refresh_token"):
                        self.refresh_token = live["refresh_token"]
                    if live.get("user_id"):
                        self.user_id = live["user_id"]
                    if live.get("aud"):
                        self.aud = live["aud"]
                    self._persist_tokens_to_credentials(push_live=False)
                    return True
                if _LIVE_TOKEN_SEQ.get(self._ident, 0) > start_seq and isinstance(self.credentials, dict):
                    cur_at, cur_rt = _token(self.credentials)
                    if cur_at and cur_at != failed_tok:
                        self.access_token = cur_at
                        if cur_rt:
                            self.refresh_token = cur_rt
                        return True
        finally:
            for j in matching_jobs:
                if isinstance(getattr(j, "auth_refresh_request", None), dict) and j.auth_refresh_request.get("nonce") == nonce:
                    j.auth_refresh_request = None
                    j.updated_at = time.time()
        return False

    async def refresh(self) -> bool:
        locks = _loop_store("pikpak:refresh_locks")
        lock_key = self._ident or self.refresh_token or self.account_key()
        failed_tok = self.access_token
        async with dict_lock(locks, lock_key):
            if self._ident:
                live = _LIVE_PIKPAK_TOKENS.get(self._ident)
                if live and live.get("access_token") and live["access_token"] != failed_tok:
                    self.access_token = live["access_token"]
                    if live.get("refresh_token"):
                        self.refresh_token = live["refresh_token"]
                    if live.get("user_id"):
                        self.user_id = live["user_id"]
                    self._persist_tokens_to_credentials(push_live=False)
                    return True
            if isinstance(self.credentials, dict):
                cur_access, cur_refresh = _token(self.credentials)
                if cur_access and cur_access != failed_tok:
                    self.access_token = cur_access
                    if cur_refresh:
                        self.refresh_token = cur_refresh
                    self._persist_tokens_to_credentials()
                    return True
            if self.refresh_token:
                c = self.credentials if isinstance(self.credentials, dict) else {}
                ua = str(c.get("user_agent") or "").strip() or DEFAULT_CHROME_UA
                dev32 = _web_device_id(self.device_id)
                prefer_web = self._is_web_session()
                variants = [
                    (WEB_CLIENT_ID, None, True),
                    (CLIENT_ID, None, False),
                ] if prefer_web else [
                    (CLIENT_ID, None, False),
                    (WEB_CLIENT_ID, None, True),
                ]
                for cid, csec, is_web_variant in variants:
                    body: dict[str, Any] = {
                        "client_id": cid,
                        "refresh_token": self.refresh_token,
                        "grant_type": "refresh_token",
                    }
                    if csec:
                        body["client_secret"] = csec
                    req_headers = {
                        "Content-Type": "application/json; charset=utf-8" if not is_web_variant else "application/json",
                        "Accept": "application/json, text/plain, */*" if is_web_variant else "application/json",
                        "User-Agent": ua,
                    }
                    if dev32:
                        req_headers["X-Device-Id"] = dev32
                    if is_web_variant:
                        req_headers.update({
                            "Origin": "https://mypikpak.com",
                            "Referer": "https://mypikpak.com/",
                        })
                    try:
                        resp = await self._api_client().post(
                            f"{USER}/v1/auth/token",
                            json=body,
                            headers=req_headers,
                            timeout=20.0,
                        )
                    except Exception:
                        continue
                    if resp.status_code >= 400:
                        continue
                    data = resp.json() if resp.text else {}
                    if not data.get("access_token"):
                        continue
                    self.access_token = str(data["access_token"])
                    self.refresh_token = str(data.get("refresh_token") or self.refresh_token)
                    if data.get("sub") or data.get("user_id"):
                        self.user_id = str(data.get("sub") or data.get("user_id"))
                    self.aud = str(_jwt_claims(self.access_token).get("aud") or cid)
                    self._persist_tokens_to_credentials()
                    await self._push_server_relay_session_update()
                    return True
            if await self._password_signin():
                await self._push_server_relay_session_update()
                return True
            if await self._heal_via_relay_server(failed_tok):
                return True
            if await self._await_desktop_token_sync(failed_tok):
                return True
            return False

    def has_unsynced_server_tokens(self) -> bool:
        if not self.access_token or not self.refresh_token:
            return False
        return (
            self.refresh_token != getattr(self, "_last_synced_refresh_token", "")
            or self.access_token != getattr(self, "_last_synced_access_token", "")
        )

    async def _push_server_relay_session_update(self) -> bool:
        c = self.credentials if isinstance(self.credentials, dict) else {}
        relay_acc_id = str(getattr(self, "relay_account_id", "") or c.get("relay_account_id") or "").strip().removeprefix("relay_import_").removeprefix("vaultbox_server_relay_")
        if not relay_acc_id and str(c.get("source") or "") == "vaultbox_server_relay":
            relay_acc_id = str(c.get("account_id") or "").strip().removeprefix("relay_import_").removeprefix("vaultbox_server_relay_")
        relay_cfg = getattr(self, "_relay_cfg", None)
        if not relay_acc_id or not isinstance(relay_cfg, dict) or str(relay_cfg.get("mode") or "").lower() != "vaultbox_server":
            return False
        if not self.access_token or not self.refresh_token:
            return False
        snap_at = self.access_token
        snap_rt = self.refresh_token
        encoded = base64.b64encode(json.dumps({"access_token": snap_at, "refresh_token": snap_rt}).encode("utf-8")).decode("ascii")
        upd_item = {
            "relay_account_id": relay_acc_id,
            "access_token": snap_at,
            "refresh_token": snap_rt,
            "encoded_token": encoded,
            "user_id": self.user_id,
            "aud": self.aud,
        }
        try:
            api_base, headers = PikPakProvider._relay_server_headers(relay_cfg)
        except Exception:
            return False
        client = shared_client("pikpak:relay_server", timeout=httpx.Timeout(12.0, connect=5.0), follow_redirects=True)
        for attempt in range(3):
            try:
                resp = await client.post(
                    f"{api_base}/api/pikpak-relay/session-sync",
                    headers=headers,
                    json={"session_updates": [upd_item]},
                )
                if resp.status_code == 404:
                    resp = await client.post(
                        f"{api_base}/api/pikpak-relay/quota/release",
                        headers=headers,
                        json={"task_ids": [], "reservation_ids": [], "session_updates": [upd_item]},
                    )
                if resp.status_code == 200:
                    data = resp.json() if getattr(resp, "content", None) or getattr(resp, "text", None) else {}
                    if not isinstance(data, dict) or data.get("ok") is not False:
                        self._last_synced_access_token = snap_at
                        self._last_synced_refresh_token = snap_rt
                        return True
            except Exception:
                pass
            if attempt < 2:
                await asyncio.sleep(0.4 * (attempt + 1))
        return False

    async def _heal_via_relay_server(self, failed_tok: str) -> bool:
        c = self.credentials if isinstance(self.credentials, dict) else {}
        if str(c.get("source") or "") != "vaultbox_server_relay":
            return False
        relay_acc_id = str(getattr(self, "relay_account_id", "") or c.get("account_id") or "").strip().removeprefix("relay_import_").removeprefix("vaultbox_server_relay_")
        relay_cfg = getattr(self, "_relay_cfg", None)
        if not relay_acc_id or not isinstance(relay_cfg, dict) or str(relay_cfg.get("mode") or "").lower() != "vaultbox_server":
            return False
        try:
            api_base, headers = PikPakProvider._relay_server_headers(relay_cfg)
            client = shared_client("pikpak:relay_server", timeout=httpx.Timeout(20.0, connect=5.0), follow_redirects=True)
            resp = await client.post(
                f"{api_base}/api/pikpak-relay/session-heal",
                headers=headers,
                json={"relay_account_id": relay_acc_id, "failed_access_token": failed_tok},
            )
            data = resp.json() if resp.content else {}
            if resp.status_code == 200 and data.get("ok") and data.get("healed"):
                s_dict = ((data.get("client_relay") or {}).get("session") or {}) if isinstance(data.get("client_relay"), dict) else {}
                new_at, new_rt = _token(s_dict)
                if new_at and new_at != failed_tok:
                    self.access_token = new_at
                    if new_rt:
                        self.refresh_token = new_rt
                    if s_dict.get("user_id") or s_dict.get("sub"):
                        self.user_id = str(s_dict.get("user_id") or s_dict.get("sub"))
                    self.aud = str(_jwt_claims(self.access_token).get("aud") or self.aud)
                    self._last_synced_access_token = self.access_token
                    self._last_synced_refresh_token = self.refresh_token
                    self._persist_tokens_to_credentials()
                    return True
            # Only fall back to quota/release auth_expired report if /session-heal endpoint is missing (404);
            # otherwise /session-heal already persisted the accurate status (e.g. captcha_required vs auth_expired).
            if resp.status_code == 404:
                await client.post(
                    f"{api_base}/api/pikpak-relay/quota/release",
                    headers=headers,
                    json={
                        "task_ids": [],
                        "reservation_ids": [],
                        "account_reports": [{
                            "relay_account_id": relay_acc_id,
                            "health_status": "auth_expired",
                            "error_message": "PikPak relay refresh_token expired or rotated",
                        }],
                    },
                )
        except Exception:
            pass
        return False

    async def req(self, method: str, url: str, **kw: Any) -> dict[str, Any]:
        extra_headers = kw.pop("headers", None)
        client = self._api_client()
        resp = await client.request(method, url, headers=self.headers(extra_headers), **kw)
        if resp.status_code == 401 and await self.refresh():
            resp = await client.request(method, url, headers=self.headers(extra_headers), **kw)
        if resp.status_code == 401:
            raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "PikPak token expired or revoked")
        try:
            data = resp.json() if resp.text else {}
        except Exception:
            data = {"body": resp.text}
        if resp.status_code >= 400 or data.get("error"):
            raise ProviderFailure("UPLOAD_FAILED" if method != "GET" else "DOWNLOAD_FAILED", data.get("error_description") or resp.text[:500], {"status": resp.status_code, "body": data})
        return data

    async def captcha_init(self, action: str) -> str:
        variants = [(CLIENT_ID, CLIENT_VERSION, PACKAGE, self.device_id, _captcha_sign)]
        if self._is_web_session():
            variants.insert(0, (WEB_CLIENT_ID, WEB_CLIENT_VERSION, WEB_PACKAGE, _web_device_id(self.device_id), _web_captcha_sign))
        last: Exception | None = None
        for client_id, version, package, device_id, signer in variants:
            ts = str(int(time.time() * 1000))
            try:
                data = await self.req("POST", f"{USER}/v1/shield/captcha/init", json={
                    "client_id": client_id,
                    "action": action,
                    "device_id": device_id,
                    "meta": {"captcha_sign": signer(self.device_id, ts), "client_version": version, "package_name": package, "user_id": self.user_id, "timestamp": ts},
                })
                break
            except Exception as exc:
                last = exc
        else:
            raise last or ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "PikPak captcha init failed")
        token = str(data.get("captcha_token") or "")
        if not token:
            raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "PikPak captcha verification required")
        return token

class PikPakProvider(BaseProvider):
    name = "pikpak"

    async def validate_credentials(self, credentials: dict[str, Any]) -> dict[str, Any]:
        s = PikPakSession(credentials)
        about = await s.req("GET", f"{API}/drive/v1/about")
        return {"ok": True, "account": about}

    async def list_files(self, credentials: dict[str, Any], path_or_id: str) -> dict[str, Any]:
        s = PikPakSession(credentials)
        norm_pid = _norm_pikpak_parent_id(path_or_id)
        items: list[dict[str, Any]] = []
        page_token: str | None = None
        while True:
            params: dict[str, Any] = {
                "parent_id": norm_pid or None,
                "thumbnail_size": "SIZE_SMALL",
                "limit": "1000",
                "filters": json.dumps({"trashed": {"eq": False}, "phase": {"eq": "PHASE_TYPE_COMPLETE"}}),
            }
            if page_token:
                params["page_token"] = page_token
            try:
                data = await s.req("GET", f"{API}/drive/v1/files", params=params)
            except ProviderFailure:
                s.captcha = await s.captcha_init("GET:/drive/v1/files")
                try:
                    data = await s.req("GET", f"{API}/drive/v1/files", params=params)
                finally:
                    s.captcha = ""
            for f in data.get("files") or []:
                f_pid = _norm_pikpak_parent_id(f.get("parent_id") or norm_pid)
                entry: dict[str, Any] = {
                    "id": f.get("id"),
                    "name": f.get("name"),
                    "type": "folder" if f.get("kind") == "drive#folder" else "file",
                    "size": f.get("size"),
                }
                if f_pid:
                    entry["parent_id"] = f_pid
                items.append(entry)
            next_token = str(data.get("next_page_token") or "")
            if not next_token or next_token == page_token:
                break
            page_token = next_token
        return {"items": items}

    @staticmethod
    def _extract_download_urls(info: dict[str, Any]) -> list[str]:
        """Prioritize unpaced raw download links (octet-stream / web_content_link) over bitrate-paced player medias."""
        ranked: list[tuple[int, int, str]] = []
        seen: set[str] = set()

        def _add(raw_u: Any, src_rank: int) -> None:
            u = str(raw_u or "").strip()
            if not u.startswith(("http://", "https://")) or u in seen:
                return
            if ".m3u8" in u.lower():
                return
            seen.add(u)
            lim_rank = 1 if ("x_limited=1" in u or "x_limited%3D1" in u) else 0
            ranked.append((lim_rank, src_rank, u))

        links_obj = info.get("links") if isinstance(info.get("links"), dict) else {}
        octet_obj = links_obj.get("application/octet-stream") if isinstance(links_obj.get("application/octet-stream"), dict) else {}
        _add(octet_obj.get("url"), 0)
        _add(info.get("web_content_link"), 1)
        medias = [m for m in (info.get("medias") or []) if isinstance(m, dict) and m.get("is_visible") is not False]
        has_origin_flag = any("is_origin" in m for m in medias)
        for media in medias:
            if has_origin_flag and not media.get("is_origin"):
                continue
            link_obj = media.get("link") if isinstance(media.get("link"), dict) else {}
            _add(link_obj.get("url"), 2)
            for fb in link_obj.get("fallbacks") or []:
                _add(fb, 3)
        ranked.sort(key=lambda t: (t[0], t[1]))
        has_unlimited = any(t[0] == 0 for t in ranked)
        return [t[2] for t in ranked if (t[0] == 0 or not has_unlimited)]

    @staticmethod
    def _all_urls_rate_limited(urls: list[str]) -> bool:
        return bool(urls) and all(("x_limited=1" in u or "x_limited%3D1" in u) for u in urls)

    async def _download_urls(self, urls: list[str], dest: Path, progress: JobState, file_ref: dict[str, Any]) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        is_relay = bool(file_ref.get("_pikpak_relay_active"))
        dl_file_ref = {**file_ref, "name": dest.name, "urls": urls}
        if not is_relay:
            dl_file_ref["_pikpak_direct_source"] = True
        try:
            from .links import LinksProvider
            from ..jobs.progress import JobCancelled

            links_prov = LinksProvider()
            await links_prov._ensure_deps()
            paths = await links_prov._dispatch_download(
                "direct",
                False,
                urls[0],
                urls,
                dest.parent,
                dest.name,
                progress,
                file_ref=dl_file_ref,
            )
            valid = [p for p in (paths or []) if p and p.is_file() and p.stat().st_size > 0]
            if valid:
                return valid[0]
        except Exception as exc:
            if exc.__class__.__name__ == "JobCancelled":
                raise
            if is_relay:
                has_aria2_ckpt = dest.is_file() and dest.stat().st_size > 0 and Path(f"{dest}.aria2").is_file()
                if has_aria2_ckpt or (isinstance(exc, ProviderFailure) and (exc.details or {}).get("pikpak_throttled")):
                    raise
        return await stream_download(str(urls[0]), dest, progress)

    async def _share_req(self, s: PikPakSession, method: str, path: str, **kw: Any) -> dict[str, Any]:
        url = f"{API}{path}"
        last: Exception | None = None
        for action in ("", f"{method.upper()}:{url}", f"{method.upper()}:{path}"):
            for transient_try in range(2):
                try:
                    if action:
                        s.captcha = await s.captcha_init(action)
                    return await s.req(method, url, **kw)
                except ProviderFailure as exc:
                    last = exc
                    if exc.code == "INVALID_PROVIDER_CREDENTIALS":
                        raise
                    if transient_try == 0 and _is_transient_pikpak_error(exc):
                        await asyncio.sleep(0.8)
                        continue
                    break
                finally:
                    s.captcha = ""
        raise last or ProviderFailure("DOWNLOAD_FAILED", f"PikPak {path} failed")

    async def _create_share(self, s: PikPakSession, file_id: str) -> tuple[str, str]:
        return await self._create_share_batch(s, [file_id])

    async def _create_share_batch(self, s: PikPakSession, file_ids: list[str]) -> tuple[str, str]:
        clean_ids = [str(fid).strip() for fid in file_ids if str(fid or "").strip()]
        if not clean_ids:
            raise ProviderFailure("DOWNLOAD_FAILED", "PikPak share requires at least one file_id")
        data = await self._share_req(
            s,
            "POST",
            "/drive/v1/share",
            json={
                "file_ids": clean_ids,
                "share_to": "publiclink",
                "pass_code_option": "NOT_REQUIRED",
                "expiration_days": 1,
            },
        )
        share_id = str(data.get("share_id") or data.get("id") or "")
        if not share_id:
            raise ProviderFailure("DOWNLOAD_FAILED", "PikPak share did not return share_id")
        return share_id, str(data.get("pass_code") or "")

    @staticmethod
    def _relay_server_headers(relay_cfg: dict[str, Any]) -> tuple[str, dict[str, str]]:
        api_base = str(relay_cfg.get("api_base_url") or "").strip().rstrip("/")
        creds = relay_cfg.get("credentials") if isinstance(relay_cfg.get("credentials"), dict) else {}
        token = str(creds.get("access_token") or relay_cfg.get("license_key") or "").strip()
        device_id = str(creds.get("device_id") or "").strip()
        if not api_base or not token:
            raise ProviderFailure("DOWNLOAD_FAILED", "Relay server credentials missing")
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "X-VaultBox-Client": "desktop",
            "X-VaultBox-Device-ID": device_id,
            "User-Agent": "VaultBox/desktop",
        }
        return api_base, headers

    async def _probe_relay_quota(self, relay_s: PikPakSession, relay_account_id: str) -> dict[str, Any] | None:
        clean_id = str(relay_account_id or "").strip().removeprefix("relay_import_").removeprefix("vaultbox_server_relay_")
        if not clean_id:
            return None
        try:
            about = await relay_s.req("GET", f"{API}/drive/v1/about")
            quota = about.get("quota") if isinstance(about.get("quota"), dict) else about
            used = max(0, int(quota.get("usage") or quota.get("used") or 0))
            limit = max(0, int(quota.get("limit") or quota.get("total") or 0))
            if limit <= 0:
                return None
            return {
                "relay_account_id": clean_id,
                "storage_used_bytes": used,
                "storage_limit_bytes": limit,
            }
        except Exception:
            return None

    async def _cleanup_relay_files(self, relay_s: PikPakSession, ids: list[str]) -> bool:
        clean_ids = [str(x).strip() for x in (ids or []) if str(x or "").strip()]
        if not clean_ids:
            return True
        for attempt in range(2):
            try:
                await self._batch(relay_s, "batchDelete", clean_ids)
                return True
            except Exception:
                if attempt == 0:
                    await asyncio.sleep(0.4)
        return False

    def _supports_extended_quota_sync(self) -> bool:
        try:
            import inspect

            sig = inspect.signature(self._release_server_quota)
            params = sig.parameters
            return "account_reports" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
        except Exception:
            return False

    async def _sync_server_quota(
        self,
        relay_cfg: dict[str, Any],
        *,
        task_ids: list[str] | None = None,
        reservation_ids: list[str] | None = None,
        partial_releases: list[dict[str, Any]] | None = None,
        account_reports: list[dict[str, Any]] | None = None,
    ) -> None:
        if self._supports_extended_quota_sync():
            await self._release_server_quota(
                relay_cfg,
                task_ids=task_ids,
                reservation_ids=reservation_ids,
                partial_releases=partial_releases,
                account_reports=account_reports,
            )
        elif task_ids or reservation_ids:
            await self._release_server_quota(
                relay_cfg,
                task_ids=task_ids,
                reservation_ids=reservation_ids,
            )

    async def _release_server_quota(
        self,
        relay_cfg: dict[str, Any],
        *,
        task_ids: list[str] | None = None,
        reservation_ids: list[str] | None = None,
        partial_releases: list[dict[str, Any]] | None = None,
        account_reports: list[dict[str, Any]] | None = None,
    ) -> None:
        if str(relay_cfg.get("mode") or "").lower() != "vaultbox_server":
            return
        t_ids = [str(x).strip() for x in (task_ids or []) if str(x or "").strip()]
        r_ids = [str(x).strip() for x in (reservation_ids or []) if str(x or "").strip()]
        p_rels = [dict(x) for x in (partial_releases or []) if isinstance(x, dict)]
        a_reps = [dict(x) for x in (account_reports or []) if isinstance(x, dict) and x.get("relay_account_id")]
        if not t_ids and not r_ids and not p_rels and not a_reps:
            return
        try:
            api_base, headers = self._relay_server_headers(relay_cfg)
            client = shared_client(
                "pikpak:relay_server",
                timeout=httpx.Timeout(15.0, connect=5.0),
                follow_redirects=True,
            )
            payload: dict[str, Any] = {"task_ids": t_ids, "reservation_ids": r_ids}
            if p_rels:
                payload["partial_releases"] = p_rels
            if a_reps:
                payload["account_reports"] = a_reps
            await client.post(
                f"{api_base}/api/pikpak-relay/quota/release",
                headers=headers,
                json=payload,
            )
        except Exception:
            pass

    async def _plan_relay_micro_batch(
        self,
        relay_cfg: dict[str, Any],
        items: list[dict[str, Any]],
        *,
        round_idx: int = 0,
    ) -> dict[str, Any]:
        mode = str(relay_cfg.get("mode") or "").lower()
        excluded = [str(x).strip() for x in (relay_cfg.get("_exclude_account_ids") or []) if str(x or "").strip()]
        if mode == "vaultbox_server":
            api_base, headers = self._relay_server_headers(relay_cfg)
            client = shared_client(
                "pikpak:relay_server",
                timeout=httpx.Timeout(45.0, connect=10.0),
                follow_redirects=True,
            )
            payload: dict[str, Any] = {
                "source_account_id": str(relay_cfg.get("source_account_id") or ""),
                "source_account_hash": str(relay_cfg.get("source_account_hash") or ""),
                "allow_partial": True,
                "source_items": [
                    {
                        "file_id": item["id"],
                        "source_item_key": item["id"],
                        "size": max(1, int(item.get("size") or 1)),
                        "source_meta": {"name": item.get("name") or item["id"], "size": max(1, int(item.get("size") or 1))},
                    }
                    for item in items
                ],
            }
            if excluded:
                payload["exclude_account_ids"] = excluded
            resp: httpx.Response | None = None
            last_net_exc: Exception | None = None
            for net_try in range(2):
                try:
                    resp = await client.post(f"{api_base}/api/pikpak-relay/download/batch-plan", headers=headers, json=payload)
                    break
                except (httpx.TransportError, asyncio.TimeoutError) as net_exc:
                    last_net_exc = net_exc
                    if net_try == 0:
                        await asyncio.sleep(1.0)
            if resp is None:
                raise ProviderFailure("DOWNLOAD_FAILED", f"Relay batch-plan request failed ({_fmt_exc(last_net_exc or RuntimeError('timeout'))})")
            data = resp.json() if resp.content else {}
            if resp.status_code == 404 and str(data.get("message") or data.get("error") or "").lower() in {"route not found", "not_found"}:
                total_sz = sum(max(1, int(it.get("size") or 1)) for it in items)
                resp = await client.post(
                    f"{api_base}/api/pikpak-relay/download",
                    headers=headers,
                    json={
                        "file_id": items[0]["id"],
                        "source_account_id": str(relay_cfg.get("source_account_id") or ""),
                        "source_account_hash": str(relay_cfg.get("source_account_hash") or ""),
                        "action": "download",
                        "file_size": total_sz,
                        "allow_mutation": True,
                    },
                )
                single = resp.json() if resp.content else {}
                if resp.status_code >= 400 or not single.get("ok"):
                    raise ProviderFailure(
                        "DOWNLOAD_FAILED",
                        str(single.get("message") or single.get("reason") or single.get("error") or f"HTTP {resp.status_code}"),
                        {"error_code": single.get("error") or single.get("code") or ""},
                    )
                return {
                    "batches": [{
                        "task_id": str(single.get("task_id") or ""),
                        "reservation_id": "",
                        "client_relay": single.get("client_relay"),
                        "relay": single.get("relay"),
                        "items": [{"file_id": it["id"], "size": max(1, int(it.get("size") or 1))} for it in items],
                    }],
                    "unassigned_items": [],
                }
            if resp.status_code >= 400 or not data.get("ok"):
                err_code = str(data.get("error") or data.get("code") or "")
                raise ProviderFailure(
                    "DOWNLOAD_FAILED",
                    str(data.get("message") or data.get("reason") or err_code or f"HTTP {resp.status_code}"),
                    {"error_code": err_code},
                )
            return data

        accounts = [a for a in (relay_cfg.get("accounts") or []) if isinstance(a, dict) and isinstance(a.get("credentials"), dict)]
        if not accounts:
            raise ProviderFailure("DOWNLOAD_FAILED", "No local PikPak relay accounts available")
        chosen = accounts[round_idx % len(accounts)]
        return {
            "batches": [{
                "task_id": "",
                "reservation_id": "",
                "local_credentials": chosen["credentials"],
                "local_label": str(chosen.get("label") or chosen.get("account_id") or "Local Relay"),
                "items": [{"file_id": it["id"], "size": max(1, int(it.get("size") or 1))} for it in items],
            }],
            "unassigned_items": [],
        }

    async def _acquire_relay_session(
        self,
        relay_cfg: dict[str, Any],
        file_id: str,
        file_size: int,
        share_id: str,
        pass_code: str,
        attempt_idx: int = 0,
    ) -> tuple[PikPakSession, str]:
        mode = str(relay_cfg.get("mode") or "").lower()
        excluded = [str(x).strip() for x in (relay_cfg.get("_exclude_account_ids") or []) if str(x or "").strip()]
        if mode == "vaultbox_server":
            api_base, headers = self._relay_server_headers(relay_cfg)
            client = shared_client(
                "pikpak:relay_server",
                timeout=httpx.Timeout(20.0, connect=5.0),
                follow_redirects=True,
            )
            req_body: dict[str, Any] = {
                "file_id": file_id,
                "source_account_id": str(relay_cfg.get("source_account_id") or ""),
                "source_account_hash": str(relay_cfg.get("source_account_hash") or ""),
                "action": "download",
                "file_size": int(file_size or 0),
                "allow_mutation": True,
                "source_share": {"share_id": share_id, "pass_code": pass_code},
            }
            if excluded:
                req_body["exclude_account_ids"] = excluded
            resp = await client.post(
                f"{api_base}/api/pikpak-relay/download",
                headers=headers,
                json=req_body,
            )
            data = resp.json() if resp.content else {}
            if resp.status_code >= 400 or not data.get("ok"):
                err_code = str(data.get("error") or data.get("code") or "")
                raise ProviderFailure(
                    "DOWNLOAD_FAILED",
                    str(data.get("message") or data.get("reason") or err_code or f"HTTP {resp.status_code}"),
                    {"error_code": err_code, "status_code": resp.status_code},
                )
            client_relay = data.get("client_relay") if isinstance(data.get("client_relay"), dict) else {}
            session_dict = client_relay.get("session") if isinstance(client_relay.get("session"), dict) else {}
            if not session_dict:
                raise ProviderFailure("DOWNLOAD_FAILED", "Relay server did not return client_relay session")
            sess = PikPakSession(session_dict)
            r_id = str(client_relay.get("relay_account_id") or "")
            setattr(sess, "relay_account_id", r_id)
            setattr(sess, "_relay_cfg", relay_cfg)
            return sess, str(client_relay.get("label") or "VaultBox Server Relay")

        accounts = [
            a for a in (relay_cfg.get("accounts") or [])
            if isinstance(a, dict)
            and isinstance(a.get("credentials"), dict)
            and str(a.get("account_id") or "") not in excluded
        ] or [a for a in (relay_cfg.get("accounts") or []) if isinstance(a, dict) and isinstance(a.get("credentials"), dict)]
        if not accounts:
            raise ProviderFailure("DOWNLOAD_FAILED", "No local PikPak relay accounts available")
        chosen = accounts[attempt_idx % len(accounts)]
        return PikPakSession(chosen["credentials"]), str(chosen.get("label") or chosen.get("account_id") or "Local Relay")

    async def _restore_batch_to_relay(
        self,
        relay_s: PikPakSession,
        share_id: str,
        pass_code: str,
        file_ids: list[str],
        progress: JobState,
        *,
        timeout: float = 120.0,
    ) -> dict[str, str]:
        clean_ids = [str(fid).strip() for fid in file_ids if str(fid or "").strip()]
        if not clean_ids:
            return {}
        params: dict[str, Any] = {"share_id": share_id, "limit": "100", "thumbnail_size": "SIZE_LARGE", "order": "3"}
        if pass_code:
            params["pass_code"] = pass_code
        share_info = await self._share_req(relay_s, "GET", "/drive/v1/share", params=params)
        pass_code_token = str(share_info.get("pass_code_token") or "")
        restore = await self._share_req(
            relay_s,
            "POST",
            "/drive/v1/share/restore",
            json={
                "share_id": share_id,
                "pass_code_token": pass_code_token,
                "file_ids": clean_ids,
                "params": {"trace_file_ids": ",".join(clean_ids)},
            },
        )
        task_id = str(restore.get("restore_task_id") or restore.get("task_id") or "")
        if not task_id:
            raise ProviderFailure("DOWNLOAD_FAILED", "PikPak restore did not return task_id")
        deadline = time.time() + timeout
        while time.time() < deadline:
            progress.check_cancelled()
            try:
                task = await relay_s.req("GET", f"{API}/drive/v1/tasks/{task_id}")
            except ProviderFailure:
                relay_s.captcha = await relay_s.captcha_init(f"GET:/drive/v1/tasks/{task_id}")
                try:
                    task = await relay_s.req("GET", f"{API}/drive/v1/tasks/{task_id}")
                finally:
                    relay_s.captcha = ""
            phase = str(task.get("phase") or "")
            if phase == "PHASE_TYPE_COMPLETE":
                try:
                    mapping = json.loads((task.get("params") or {}).get("trace_file_ids") or "{}")
                except Exception:
                    mapping = {}
                out: dict[str, str] = {}
                for fid in clean_ids:
                    rfid = str(mapping.get(fid) or "")
                    if rfid:
                        out[fid] = rfid
                if not out and len(clean_ids) == 1:
                    fallback_fid = str(next((v for v in mapping.values() if v), "") or "")
                    if fallback_fid:
                        out[clean_ids[0]] = fallback_fid
                if not out:
                    raise ProviderFailure("DOWNLOAD_FAILED", "PikPak restore returned no relay file id")
                return out
            if phase == "PHASE_TYPE_ERROR":
                raise ProviderFailure("DOWNLOAD_FAILED", "PikPak restore task failed", {"task": task})
            await asyncio.sleep(1.5)
        raise ProviderFailure("DOWNLOAD_FAILED", "PikPak restore task timed out")

    async def _restore_to_relay(
        self,
        relay_s: PikPakSession,
        share_id: str,
        pass_code: str,
        file_id: str,
        progress: JobState,
        *,
        timeout: float = 90.0,
    ) -> str:
        mapping = await self._restore_batch_to_relay(relay_s, share_id, pass_code, [file_id], progress, timeout=timeout)
        relay_fid = str(mapping.get(file_id) or next(iter(mapping.values()), "") or "")
        if not relay_fid:
            raise ProviderFailure("DOWNLOAD_FAILED", "PikPak restore returned no relay file id")
        return relay_fid

    async def _share_and_restore_chunk(
        self,
        src_session: PikPakSession,
        relay_session: PikPakSession,
        file_ids: list[str],
        progress: JobState,
    ) -> dict[str, str]:
        if not file_ids:
            return {}
        try:
            share_id, pass_code = await self._create_share_batch(src_session, file_ids)
            mapping = await self._restore_batch_to_relay(relay_session, share_id, pass_code, file_ids, progress)
            if len(mapping) < len(file_ids) and len(file_ids) > 1:
                missing_ids = [fid for fid in file_ids if fid not in mapping]
                for m_fid in missing_ids:
                    sub_map = await self._share_and_restore_chunk(src_session, relay_session, [m_fid], progress)
                    mapping.update(sub_map)
            return mapping
        except Exception as exc:
            if exc.__class__.__name__ == "JobCancelled":
                raise
            if isinstance(exc, ProviderFailure) and exc.code == "INVALID_PROVIDER_CREDENTIALS":
                raise
            if len(file_ids) <= 1:
                return {}
            mid = len(file_ids) // 2
            left = await self._share_and_restore_chunk(src_session, relay_session, file_ids[:mid], progress)
            right = await self._share_and_restore_chunk(src_session, relay_session, file_ids[mid:], progress)
            return {**left, **right}

    async def _share_and_restore_items(
        self,
        src_session: PikPakSession,
        relay_session: PikPakSession,
        items: list[dict[str, Any]],
        progress: JobState,
    ) -> dict[str, str]:
        out: dict[str, str] = {}
        for chunk_fids in _partition_share_item_chunks(items):
            part = await self._share_and_restore_chunk(src_session, relay_session, chunk_fids, progress)
            out.update(part)
        return out

    async def _ensure_batch_item_sizes(self, src_session: PikPakSession, items: list[dict[str, Any]]) -> None:
        missing = [it for it in items if int(it.get("size") or 0) <= 0]
        if not missing:
            return
        sem = asyncio.Semaphore(6)

        async def _probe(it: dict[str, Any]) -> None:
            async with sem:
                try:
                    info = await self._file_info(src_session, str(it["id"]))
                    sz = int(info.get("size") or 0)
                    if sz > 0:
                        it["size"] = sz
                    if not it.get("name") and info.get("name"):
                        it["name"] = str(info["name"])
                    pid = _norm_pikpak_parent_id(info.get("parent_id") or "")
                    if pid and not it.get("parent_id"):
                        it["parent_id"] = pid
                except Exception:
                    pass

        await asyncio.gather(*(_probe(it) for it in missing))

    def _has_custom_single_relay_hooks(self) -> bool:
        cls = type(self)
        return (
            cls._create_share is not PikPakProvider._create_share
            or cls._acquire_relay_session is not PikPakProvider._acquire_relay_session
            or cls._restore_to_relay is not PikPakProvider._restore_to_relay
        )

    @staticmethod
    def _record_excluded_relay(progress: JobState | None, relay_account_id: str) -> None:
        clean = str(relay_account_id or "").strip().removeprefix("relay_import_").removeprefix("vaultbox_server_relay_")
        if not clean or progress is None:
            return
        excluded = getattr(progress, "_excluded_pikpak_relay_ids", None)
        if not isinstance(excluded, set):
            excluded = set()
            setattr(progress, "_excluded_pikpak_relay_ids", excluded)
        excluded.add(clean)

    @staticmethod
    def _with_excluded_relays(
        progress: JobState | None,
        relay_cfg: dict[str, Any],
        extra: set[str] | list[str] | None = None,
    ) -> dict[str, Any]:
        excluded = set(getattr(progress, "_excluded_pikpak_relay_ids", None) or ()) if progress is not None else set()
        if extra:
            for raw in extra:
                clean = str(raw or "").strip().removeprefix("relay_import_").removeprefix("vaultbox_server_relay_")
                if clean:
                    excluded.add(clean)
        if not excluded:
            return relay_cfg
        return {**relay_cfg, "_exclude_account_ids": sorted(excluded)}

    @staticmethod
    def _record_throttle_strike(progress: JobState | None, relay_account_id: str) -> int:
        clean = str(relay_account_id or "").strip().removeprefix("relay_import_").removeprefix("vaultbox_server_relay_")
        if not clean or progress is None:
            return 0
        strikes = getattr(progress, "_pikpak_relay_throttle_strikes", None)
        if not isinstance(strikes, dict):
            strikes = {}
            setattr(progress, "_pikpak_relay_throttle_strikes", strikes)
        cnt = int(strikes.get(clean, 0)) + 1
        strikes[clean] = cnt
        if cnt >= 2:
            PikPakProvider._record_excluded_relay(progress, clean)
        return cnt

    @staticmethod
    def _relay_dl_sem(relay_account_id: str) -> asyncio.Semaphore:
        sem_map: dict[str, asyncio.Semaphore] = _loop_store("pikpak:relay_dl_sems")
        key = str(relay_account_id or "default")
        sem = sem_map.get(key)
        if sem is None:
            # Cap concurrent file downloads per Free relay account to 1 so two workers never collide on the same account's CDN stream quota
            sem = asyncio.Semaphore(1)
            sem_map[key] = sem
        return sem
    @staticmethod
    def _clean_partial_dest(dest: Path, *, preserve_aria2_checkpoint: bool = False) -> None:
        try:
            Path(f"{dest}.part").unlink(missing_ok=True)
            dest.with_suffix(dest.suffix + ".part").unlink(missing_ok=True)
            aria2_ctrl = Path(f"{dest}.aria2")
            if preserve_aria2_checkpoint and dest.is_file() and dest.stat().st_size > 0 and aria2_ctrl.is_file():
                return
            dest.unlink(missing_ok=True)
            aria2_ctrl.unlink(missing_ok=True)
        except Exception:
            pass

    @staticmethod
    def _mark_relay_bypassed(progress: JobState | None, fid: str) -> None:
        clean = str(fid or "").strip()
        if not clean or progress is None:
            return
        bypassed = getattr(progress, "_pikpak_relay_bypassed_fids", None)
        if not isinstance(bypassed, set):
            bypassed = set()
            setattr(progress, "_pikpak_relay_bypassed_fids", bypassed)
        bypassed.add(clean)

    @staticmethod
    def _is_relay_bypassed(progress: JobState | None, fid: str) -> bool:
        clean = str(fid or "").strip()
        if not clean or progress is None:
            return False
        bypassed = getattr(progress, "_pikpak_relay_bypassed_fids", None)
        return isinstance(bypassed, set) and clean in bypassed

    async def _download_via_relay(
        self,
        credentials: dict[str, Any],
        file_ref: dict[str, Any],
        local_path: Path,
        progress: JobState,
        relay_cfg: dict[str, Any],
    ) -> Path:
        fid = str(file_ref.get("id") or "")
        file_size = int(file_ref.get("size") or 0)
        file_name = str(file_ref.get("name") or fid)
        active_file_ref = {**file_ref, "_pikpak_relay_active": True}

        if not self._has_custom_single_relay_hooks():
            coordinator = _get_or_create_relay_coordinator(progress)
            coordinator.seed_from_job(progress)
            coordinator.enqueue_items([file_ref])
            await asyncio.sleep(0)
            if coordinator.should_use_micro_batch(fid):
                rotated_to_single = False
                entry: _StagedRelayEntry | None = None
                try:
                    eff_cfg = self._with_excluded_relays(progress, relay_cfg)
                    entry = await coordinator.acquire_entry(self, credentials, fid, file_size, file_name, progress, eff_cfg)
                except Exception as mb_exc:
                    if mb_exc.__class__.__name__ == "JobCancelled":
                        raise
                    progress.log(f"[PikPak-Relay] Micro-batch staging notice for {file_name} ({_fmt_exc(mb_exc)}), switching to single-file relay...")
                    rotated_to_single = True

                if entry is not None:
                    dest: Path | None = None
                    try:
                        try:
                            info = await self._file_info(entry.relay_session, entry.relay_fid)
                            urls = self._extract_download_urls(info)
                            if not urls:
                                raise ProviderFailure("DOWNLOAD_FAILED", "PikPak relay did not return download url")
                            dest = (local_path / safe_name(file_ref.get("name") or info.get("name") or fid)) if (local_path.is_dir() or not local_path.suffix) else local_path
                            if self._all_urls_rate_limited(urls) and entry.relay_account_id:
                                self._record_excluded_relay(progress, entry.relay_account_id)
                                progress.log(f"[PikPak-Relay] Tài khoản {entry.relay_label} bị giới hạn tốc độ (x_limited=1), đổi sang Relay mới cho {dest.name}...")
                                rotated_to_single = True
                            else:
                                progress.set(step="downloading", current_file=dest.name)
                                progress.log(f"[PikPak-Relay] Downloading via {entry.relay_label}: {dest.name}")
                                async with self._relay_dl_sem(entry.relay_account_id):
                                    return await self._download_urls(urls, dest, progress, active_file_ref)
                        except Exception as dl_exc:
                            if dl_exc.__class__.__name__ == "JobCancelled" or (isinstance(dl_exc, OSError) and getattr(dl_exc, "errno", None) == errno.ENAMETOOLONG):
                                raise
                            det = (dl_exc.details or {}) if isinstance(getattr(dl_exc, "details", None), dict) else {}
                            if det.get("pikpak_throttled") and entry.relay_account_id:
                                self._record_throttle_strike(progress, entry.relay_account_id)
                                progress.log(f"[PikPak-Relay] Tốc độ tổng qua {entry.relay_label} dưới 128 KB/s, đổi sang Relay khác cho {dest.name if dest else file_name}...")
                            else:
                                if entry.relay_account_id and _is_account_fatal_relay_error(dl_exc):
                                    self._record_excluded_relay(progress, entry.relay_account_id)
                                progress.log(f"[PikPak-Relay] Kết nối tải qua {entry.relay_label} bị ngắt ({_fmt_exc(dl_exc)}), đổi sang Relay khác cho {dest.name if dest else file_name}...")
                            if dest is not None:
                                self._clean_partial_dest(dest, preserve_aria2_checkpoint=True)
                            rotated_to_single = True
                    finally:
                        await coordinator.release_entry(self, fid, relay_cfg)
                if not rotated_to_single:
                    raise ProviderFailure("DOWNLOAD_FAILED", f"PikPak micro-batch download failed for {file_name}")

        src_session = PikPakSession(credentials)
        share_id, pass_code = await self._create_share(src_session, fid)
        last_exc: Exception | None = None
        local_excluded: set[str] = set()
        waited_for_space = False
        max_rotations = 6
        for rot_idx in range(max_rotations):
            eff_cfg = self._with_excluded_relays(progress, relay_cfg, extra=local_excluded)
            relay_session: PikPakSession | None = None
            relay_label = "Relay"
            relay_acc_id = ""
            relay_fid = ""
            dest: Path | None = None
            try:
                relay_session, relay_label = await self._acquire_relay_session(eff_cfg, fid, file_size, share_id, pass_code, attempt_idx=rot_idx)
                relay_acc_id = str(getattr(relay_session, "relay_account_id", "") or "")
                relay_fid = await self._restore_to_relay(relay_session, share_id, pass_code, fid, progress)
                info = await self._file_info(relay_session, relay_fid)
                urls = self._extract_download_urls(info)
                if not urls:
                    raise ProviderFailure("DOWNLOAD_FAILED", "PikPak relay did not return download url")
                dest = (local_path / safe_name(file_ref.get("name") or info.get("name") or fid)) if (local_path.is_dir() or not local_path.suffix) else local_path
                if self._all_urls_rate_limited(urls) and relay_acc_id and rot_idx < max_rotations - 1:
                    self._record_excluded_relay(progress, relay_acc_id)
                    local_excluded.add(relay_acc_id)
                    progress.log(f"[PikPak-Relay] Tài khoản {relay_label} bị giới hạn tốc độ (x_limited=1), đổi sang Relay tiếp theo ({rot_idx + 1}/{max_rotations - 1})...")
                    continue
                progress.set(step="downloading", current_file=dest.name)
                progress.log(f"[PikPak-Relay] Downloading via {relay_label}: {dest.name}")
                async with self._relay_dl_sem(relay_acc_id):
                    return await self._download_urls(urls, dest, progress, active_file_ref)
            except Exception as exc:
                if exc.__class__.__name__ == "JobCancelled" or (isinstance(exc, OSError) and getattr(exc, "errno", None) == errno.ENAMETOOLONG):
                    raise
                last_exc = exc
                err_code = str(((exc.details or {}) if isinstance(getattr(exc, "details", None), dict) else {}).get("error_code") or "").lower()
                is_pool_no_space = err_code in {"relay_no_account_with_enough_space", "relay_unavailable", "relay_quota_unavailable"} and not relay_acc_id
                if not relay_acc_id and "no local pikpak relay accounts" in str(exc).lower():
                    raise
                if is_pool_no_space:
                    if not waited_for_space and not self._has_custom_single_relay_hooks():
                        coord = _get_or_create_relay_coordinator(progress)
                        if coord._has_active_leases():
                            waited_for_space = True
                            await coord.wait_for_space_release(self, relay_cfg, timeout=15.0)
                            continue
                    raise
                if relay_acc_id:
                    local_excluded.add(relay_acc_id)
                    if _is_account_fatal_relay_error(exc):
                        self._record_excluded_relay(progress, relay_acc_id)
                    elif isinstance(exc, ProviderFailure) and (exc.details or {}).get("pikpak_throttled"):
                        self._record_throttle_strike(progress, relay_acc_id)
                    elif _is_quota_or_space_error(exc) and relay_session is not None:
                        report = await self._probe_relay_quota(relay_session, relay_acc_id)
                        if report:
                            await self._sync_server_quota(relay_cfg, account_reports=[report])
                if dest is not None:
                    self._clean_partial_dest(dest, preserve_aria2_checkpoint=True)
                if rot_idx < max_rotations - 1:
                    is_throttle = isinstance(exc, ProviderFailure) and bool((exc.details or {}).get("pikpak_throttled"))
                    reason_lbl = "tốc độ dưới 128 KB/s" if is_throttle else _fmt_exc(exc)
                    progress.log(f"[PikPak-Relay] {relay_label} gặp sự cố ({reason_lbl}), tự động đổi sang Relay tiếp theo ({rot_idx + 1}/{max_rotations - 1}) cho {file_name}...")
                    continue
                raise
            finally:
                if relay_session is not None and relay_fid and relay_cfg.get("cleanup_after_download", True):
                    await self._cleanup_relay_files(relay_session, [relay_fid])
                if relay_session is not None and relay_session.has_unsynced_server_tokens():
                    await relay_session._push_server_relay_session_update()
        raise last_exc or ProviderFailure("DOWNLOAD_FAILED", f"PikPak relay exhausted retries for {file_name}")

    async def _download_direct(self, credentials: dict[str, Any], fid: str, file_ref: dict[str, Any], local_path: Path, progress: JobState) -> Path:
        s = PikPakSession(credentials)
        info = await self._file_info(s, fid)
        urls = self._extract_download_urls(info)
        if not urls:
            raise ProviderFailure("DOWNLOAD_FAILED", "PikPak did not return download url")
        dest = (local_path / safe_name(file_ref.get("name") or info.get("name") or fid)) if (local_path.is_dir() or not local_path.suffix) else local_path
        progress.set(step="downloading", current_file=dest.name)
        return await self._download_urls(urls, dest, progress, file_ref)

    async def download_file(self, credentials: dict[str, Any], file_ref: dict[str, Any], local_path: Path, progress: JobState) -> Path:
        _track_pikpak_job(progress)
        fid = str(file_ref.get("id") or "")
        if not fid:
            raise ProviderFailure("SOURCE_FILE_NOT_FOUND", "PikPak file id missing")
        payload_source = (progress.payload.get("source") or {}) if isinstance(getattr(progress, "payload", None), dict) else {}
        relay_cfg = file_ref.get("relayConfig") or payload_source.get("relayConfig") or {}
        relay_info = file_ref.get("relay") if isinstance(file_ref.get("relay"), dict) else {}
        already_relayed = bool(relay_info.get("used"))

        if already_relayed:
            try:
                return await self._download_direct(credentials, fid, file_ref, local_path, progress)
            except Exception as rel_exc:
                if rel_exc.__class__.__name__ == "JobCancelled":
                    raise
                source_fid = str(relay_info.get("sourceId") or "")
                if str(relay_info.get("provider") or "").lower() == "pikpak" and source_fid:
                    failed_relay_acc = str(relay_info.get("accountId") or relay_info.get("account_id") or "")
                    payload_acc = str(payload_source.get("accountId") or payload_source.get("account_id") or "")
                    payload_creds = payload_source.get("credentials") if isinstance(payload_source.get("credentials"), dict) else {}
                    src_creds = (
                        (relay_cfg.get("source_credentials") if isinstance(relay_cfg, dict) else None)
                        or (relay_info.get("sourceCredentials") if isinstance(relay_info, dict) else None)
                        or (payload_creds if (payload_creds and (not failed_relay_acc or payload_acc != failed_relay_acc) and payload_creds != credentials) else None)
                        or {}
                    )
                    if isinstance(src_creds, dict) and src_creds and (source_fid != fid or src_creds != credentials):
                        self._record_excluded_relay(progress, failed_relay_acc)
                        if local_path.suffix:
                            self._clean_partial_dest(local_path, preserve_aria2_checkpoint=True)
                        elif file_ref.get("name"):
                            self._clean_partial_dest(local_path / safe_name(file_ref["name"]), preserve_aria2_checkpoint=True)
                        progress.log(
                            f"[PikPak-Relay] Pre-relayed item failed ({_fmt_exc(rel_exc)}), "
                            f"rotating relay / falling back to direct source for {file_ref.get('name') or source_fid}..."
                        )
                        fallback_ref: dict[str, Any] = {
                            "id": source_fid,
                            "name": file_ref.get("name") or source_fid,
                            "size": file_ref.get("size") or 0,
                        }
                        if isinstance(relay_cfg, dict) and relay_cfg.get("enabled"):
                            fallback_ref["relayConfig"] = relay_cfg
                        return await self.download_file(src_creds, fallback_ref, local_path, progress)
                raise

        if isinstance(relay_cfg, dict) and relay_cfg.get("enabled") and not self._is_relay_bypassed(progress, fid):
            try:
                return await self._download_via_relay(credentials, file_ref, local_path, progress, relay_cfg)
            except Exception as exc:
                if exc.__class__.__name__ == "JobCancelled" or (isinstance(exc, OSError) and getattr(exc, "errno", None) == errno.ENAMETOOLONG):
                    raise
                self._mark_relay_bypassed(progress, fid)
                if local_path.suffix:
                    self._clean_partial_dest(local_path, preserve_aria2_checkpoint=True)
                elif file_ref.get("name"):
                    self._clean_partial_dest(local_path / safe_name(file_ref["name"]), preserve_aria2_checkpoint=True)
                progress.log(f"[PikPak-Relay] Fallback to direct source for {file_ref.get('name') or fid}: {_fmt_exc(exc)}")

        return await self._download_direct(credentials, fid, file_ref, local_path, progress)

    def _folder_bucket(self, s: PikPakSession) -> dict[str, Any]:
        return _loop_store(f"{self.name}:folders").setdefault(s.account_key(), {})

    def _folder_locks(self, s: PikPakSession) -> dict[Any, asyncio.Lock]:
        return self._folder_bucket(s).setdefault("locks", {})

    def _folder_cache(self, s: PikPakSession) -> dict[Any, str]:
        return self._folder_bucket(s).setdefault("cache", {})

    async def _create_folder(self, s: PikPakSession, parent_id: str, name: str) -> str:
        norm_pid = _norm_pikpak_parent_id(parent_id)
        payload = {"kind": "drive#folder", "name": name, "parent_id": norm_pid}
        last: Exception | None = None
        data: dict[str, Any] = {}
        for action in ("", f"POST:{API}/drive/v1/files", "POST:/drive/v1/files"):
            try:
                if action:
                    s.captcha = await s.captcha_init(action)
                data = await s.req("POST", f"{API}/drive/v1/files", json=payload)
                break
            except Exception as exc:
                last = exc
            finally:
                s.captcha = ""
        if not data:
            raise last or ProviderFailure("UPLOAD_FAILED", "PikPak create folder failed")
        return str((data.get("file") or data).get("id") or "")

    async def _ensure_relative_parent(self, s: PikPakSession, parent_id: str, relative_path: str) -> str:
        cache = self._folder_cache(s)
        locks = self._folder_locks(s)
        current = _norm_pikpak_parent_id(parent_id)
        rel_posix = str(relative_path or "").replace("\\", "/")
        for part in [p for p in Path(rel_posix).parent.as_posix().split("/") if p and p != "."]:
            key = (current, part)
            known = cache.get(key)
            if known:
                current = known
                continue
            # Single-flight per (parent_id, folder_name): concurrent uploads must never create duplicate folders.
            async with dict_lock(locks, key):
                known = cache.get(key)
                if not known:
                    try:
                        listing = await self.list_files(s.credentials, current)
                    except ProviderFailure:
                        listing = {"items": []}
                    match = next(
                        (i for i in listing.get("items") or [] if i.get("type") == "folder" and i.get("name") == part and i.get("id")),
                        None,
                    )
                    known = str(match.get("id")) if match else await self._create_folder(s, current, part)
                    if known:
                        cache[key] = known
            current = known
        return current

    async def _wait_upload_task(self, s: PikPakSession, task_id: str, progress: JobState, timeout: float = 120.0, poll: float = 2.0) -> dict[str, Any]:
        if not task_id:
            return {}
        deadline = time.time() + timeout
        last: dict[str, Any] = {}
        last_phase = None
        while time.time() < deadline:
            progress.check_cancelled()
            try:
                task = await s.req("GET", f"{API}/drive/v1/tasks/{task_id}")
            except ProviderFailure:
                s.captcha = await s.captcha_init(f"GET:/drive/v1/tasks/{task_id}")
                try:
                    task = await s.req("GET", f"{API}/drive/v1/tasks/{task_id}")
                finally:
                    s.captcha = ""
            last = task
            phase = str(task.get("phase") or task.get("status") or "")
            if phase != last_phase:
                last_phase = phase
            if phase == "PHASE_TYPE_COMPLETE":
                progress.progress.upload = 100
                progress.updated_at = time.time()
                return task
            if phase == "PHASE_TYPE_ERROR":
                raise ProviderFailure("UPLOAD_FAILED", "PikPak upload task failed", {"task": task})
            await asyncio.sleep(poll)
        raise ProviderFailure("UPLOAD_FAILED", "PikPak upload task timed out", {"task": last, "task_id": task_id})

    async def _wait_file_complete(self, s: PikPakSession, file_id: str, progress: JobState, timeout: float = 120.0, poll: float = 2.0) -> dict[str, Any]:
        if not file_id:
            raise ProviderFailure("UPLOAD_FAILED", "PikPak upload response missing task id and file id")
        deadline = time.time() + timeout
        last: dict[str, Any] = {}
        last_phase = None
        while time.time() < deadline:
            progress.check_cancelled()
            try:
                info = await s.req("GET", f"{API}/drive/v1/files/{file_id}")
            except ProviderFailure:
                s.captcha = await s.captcha_init(f"GET:/drive/v1/files/{file_id}")
                try:
                    info = await s.req("GET", f"{API}/drive/v1/files/{file_id}")
                finally:
                    s.captcha = ""
            last = info
            phase = str(info.get("phase") or "")
            if phase != last_phase:
                last_phase = phase
            if phase == "PHASE_TYPE_COMPLETE":
                progress.progress.upload = 100
                progress.updated_at = time.time()
                return info
            if phase == "PHASE_TYPE_ERROR":
                raise ProviderFailure("UPLOAD_FAILED", "PikPak upload file failed", {"file": info})
            await asyncio.sleep(poll)
        raise ProviderFailure("UPLOAD_FAILED", "PikPak upload file did not become visible", {"file": last, "file_id": file_id})

    async def _file_info(self, s: PikPakSession, file_id: str) -> dict[str, Any]:
        try:
            return await s.req("GET", f"{API}/drive/v1/files/{file_id}")
        except ProviderFailure:
            s.captcha = await s.captcha_init(f"GET:/drive/v1/files/{file_id}")
            try:
                return await s.req("GET", f"{API}/drive/v1/files/{file_id}")
            finally:
                s.captcha = ""

    async def resolve_item_parent_id(self, credentials: dict[str, Any], item: dict[str, Any]) -> str | None:
        if not isinstance(item, dict):
            return None
        meta_obj = item.get("meta") if isinstance(item.get("meta"), dict) else {}
        known = str(
            item.get("real_parent_id")
            or item.get("parent_id")
            or item.get("parentId")
            or meta_obj.get("real_parent_id")
            or meta_obj.get("parent_id")
            or meta_obj.get("parentId")
            or ""
        ).strip()
        if known.startswith("id:"):
            known = known[3:].strip()
        if known == "/" and (item.get("parent_is_root") or meta_obj.get("parent_is_root")):
            return "/"
        if known and known not in {"/", "*"}:
            return known
        if item.get("parent_is_root") or meta_obj.get("parent_is_root"):
            return "/"
        fid = str(item.get("real_file_id") or item.get("id") or "").strip()
        if fid.startswith("id:"):
            fid = fid[3:].strip()
        if not fid or "/" in fid or fid.startswith(("http://", "https://")):
            return None
        try:
            s = PikPakSession(credentials)
            info = await self._file_info(s, fid)
            pid = str(info.get("parent_id") or "").strip()
            if pid and pid != "*":
                return pid
            if isinstance(info, dict) and ("parent_id" in info or info.get("id")):
                return "/"
            return None
        except Exception:
            return None

    async def _batch(self, s: PikPakSession, op: str, ids: list[str], body: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = {"ids": ids, **(body or {})}
        last: Exception | None = None
        for action in ("", f"POST:{API}/drive/v1/files:{op}", f"POST:/drive/v1/files:{op}"):
            try:
                if action:
                    s.captcha = await s.captcha_init(action)
                return await s.req("POST", f"{API}/drive/v1/files:{op}", json=payload)
            except Exception as exc:
                last = exc
            finally:
                s.captcha = ""
        raise last or ProviderFailure("UPLOAD_FAILED", f"PikPak {op} failed")

    async def _verify_missing(self, s: PikPakSession, file_id: str) -> None:
        try:
            await self._file_info(s, file_id)
        except Exception:
            return
        raise ProviderFailure("UPLOAD_FAILED", "PikPak delete verification failed")

    async def upload_file(self, credentials: dict[str, Any], local_path: Path, target_ref: dict[str, Any], progress: JobState) -> dict[str, Any]:
        _track_pikpak_job(progress)
        s = PikPakSession(credentials)
        name = Path(target_ref.get("relative_path") or local_path.name).name
        parent_id = await self._ensure_relative_parent(s, str(target_ref.get("id") or target_ref.get("path") or ""), str(target_ref.get("relative_path") or name))
        size = local_path.stat().st_size
        mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
        progress.set(step="uploading", current_file=name)
        payload = {"hash": _gcid(local_path, size), "name": name, "size": str(size), "kind": "drive#file", "id": "", "parent_id": parent_id, "upload_type": "UPLOAD_TYPE_RESUMABLE", "folder_type": "NORMAL", "resumable": {"provider": "PROVIDER_ALIYUN"}}
        last: Exception | None = None
        create: dict[str, Any] = {}
        for action in ("", f"POST:{API}/drive/v1/files", "POST:/drive/v1/files"):
            try:
                if action:
                    s.captcha = await s.captcha_init(action)
                create = await s.req("POST", f"{API}/drive/v1/files", json=payload)
                break
            except ProviderFailure as exc:
                if "duplicated" in exc.message.lower() or "repeated" in exc.message.lower():
                    return {"file": {"name": name, "parent_id": parent_id}, "task": {"status": "skipped_duplicate"}, "upload": {"size": size, "parts": 0}}
                last = exc
            except Exception as exc:
                last = exc
            finally:
                s.captcha = ""
        if not create:
            raise last or ProviderFailure("UPLOAD_FAILED", "PikPak create upload failed")
        params = ((create.get("resumable") or {}).get("params") or {})
        task_id = _task_id(create)
        if not params:
            ready = await self._wait_upload_task(s, task_id, progress) if task_id else await self._wait_file_complete(s, _file_id(create), progress)
            return {"file": create.get("file") or ready, "task": ready if task_id else create.get("task"), "upload": {"size": size, "parts": 0}}
        base = f"https://{params.get('endpoint')}/{quote(str(params.get('key') or ''), safe='/')}"
        async with httpx.AsyncClient(timeout=None, follow_redirects=True) as http:
            q = {"uploads": ""}
            init = await http.post(f"{base}?{urlencode(q)}", headers=_oss_headers(params, "POST", mime, q))
            if init.is_error:
                raise ProviderFailure("UPLOAD_FAILED", init.text[:500])
            upload_id = _xml(init.text, "UploadId")
            if not upload_id:
                raise ProviderFailure("UPLOAD_FAILED", "OSS uploadId missing")
            ranges = [(i + 1, off, min(PART, size - off)) for i, off in enumerate(range(0, max(size, 1), PART))]
            options = progress.payload.get("options") or {}
            thread_count = int(options.get("upload_threads") or options.get("uploadThreads") or options.get("download_threads") or options.get("threads_per_item") or options.get("downloadThreads") or PIKPAK_UPLOAD_CONCURRENCY)
            sem = asyncio.Semaphore(max(1, thread_count))
            async def put_part(part_no: int, off: int, n: int) -> tuple[int, str]:
                async with sem:
                    progress.check_cancelled()
                    with local_path.open("rb") as fh:
                        fh.seek(off)
                        data = fh.read(n)
                    q2 = {"partNumber": str(part_no), "uploadId": upload_id}
                    resp = await http.put(f"{base}?{urlencode(q2)}", content=data, headers=_oss_headers(params, "PUT", mime, q2))
                    if resp.is_error:
                        raise ProviderFailure("UPLOAD_FAILED", resp.text[:500])
                    progress.add_bytes(len(data), size, "upload", str(local_path))
                    return part_no, resp.headers.get("etag", "").strip('"')
            parts = sorted(await asyncio.gather(*(put_part(*r) for r in ranges)))
            body = ('<?xml version="1.0" encoding="UTF-8"?>\n<CompleteMultipartUpload>\n' + "".join(f"<Part><PartNumber>{n}</PartNumber><ETag>\"{e}\"</ETag></Part>\n" for n, e in parts) + "</CompleteMultipartUpload>").encode()
            md5 = base64.b64encode(hashlib.md5(body).digest()).decode()
            q3 = {"uploadId": upload_id}
            done = await http.post(f"{base}?{urlencode(q3)}", content=body, headers=_oss_headers(params, "POST", "application/xml", q3, md5))
            if done.is_error:
                raise ProviderFailure("UPLOAD_FAILED", done.text[:500])
        task = await self._wait_upload_task(s, task_id, progress)
        return {"file": create.get("file"), "task": task, "upload": {"size": size, "parts": len(parts)}}

    async def replace_file(self, credentials: dict[str, Any], local_path: Path, source_ref: dict[str, Any], progress: JobState) -> dict[str, Any]:
        s = PikPakSession(credentials)
        source_id = str(source_ref.get("id") or source_ref.get("path") or "")
        if not source_id:
            raise ProviderFailure("SOURCE_FILE_NOT_FOUND", "PikPak source file id missing")
        old = await self._file_info(s, source_id)
        if old.get("kind") == "drive#folder":
            raise ProviderFailure("UPLOAD_FAILED", "Cannot replace a folder")
        parent_id = str(old.get("parent_id") or "")
        name = str(source_ref.get("name") or old.get("name") or local_path.name)
        temp_id = await self._create_folder(s, parent_id, f".vaultbox-replace-{int(time.time() * 1000)}")
        uploaded_id = ""
        try:
            uploaded = await self.upload_file(credentials, local_path, {"id": temp_id, "relative_path": name}, progress)
            uploaded_id = _file_id(uploaded)
            info = await self._wait_file_complete(s, uploaded_id, progress)
            if info.get("name") != name or str(info.get("parent_id") or "") != temp_id or int(info.get("size") or 0) != local_path.stat().st_size:
                raise ProviderFailure("UPLOAD_FAILED", "PikPak temporary upload verification failed", {"file": info})
            await self._batch(s, "batchDelete", [source_id])
            await self._verify_missing(s, source_id)
            await self._batch(s, "batchMove", [uploaded_id], {"to": {"parent_id": parent_id}})
            moved = await self._file_info(s, uploaded_id)
            if str(moved.get("parent_id") or "") != parent_id:
                raise ProviderFailure("UPLOAD_FAILED", "PikPak move verification failed", {"file": moved})
            await self._batch(s, "batchDelete", [temp_id])
            await self._verify_missing(s, temp_id)
            return {"file": moved, "old_id": source_id, "final_id": uploaded_id}
        except Exception:
            if temp_id and not uploaded_id:
                try:
                    await self._batch(s, "batchDelete", [temp_id])
                except Exception:
                    pass
            raise


class _RelayBucketLease:
    def __init__(
        self,
        *,
        relay_session: PikPakSession,
        relay_label: str,
        relay_account_id: str = "",
        task_id: str,
        reservation_id: str,
        cleanup_after_download: bool,
        active_source_fids: set[str],
        source_names_by_fid: dict[str, str] | None = None,
    ) -> None:
        self.relay_session = relay_session
        self.relay_label = relay_label
        self.relay_account_id = relay_account_id
        self.task_id = task_id
        self.reservation_id = reservation_id
        self.cleanup_after_download = cleanup_after_download
        self.active_source_fids = set(active_source_fids)
        self.source_names_by_fid = dict(source_names_by_fid or {})
        self.pending_delete_fids: list[str] = []
        self.pending_delete_bytes: int = 0
        self.pending_delete_names: set[str] = set()
        self.quota_released = False


class _StagedRelayEntry:
    def __init__(
        self,
        *,
        source_fid: str,
        relay_fid: str,
        relay_session: PikPakSession,
        relay_label: str,
        lease: _RelayBucketLease,
        relay_account_id: str = "",
        file_size: int = 0,
    ) -> None:
        self.source_fid = source_fid
        self.relay_fid = relay_fid
        self.relay_session = relay_session
        self.relay_label = relay_label
        self.lease = lease
        self.relay_account_id = relay_account_id
        self.file_size = max(0, int(file_size or 0))


class _PikPakRollingRelayCoordinator:
    """Coalesces large PikPak download queues into rolling micro-batches on Colab."""

    def __init__(self) -> None:
        self._seeded = False
        self._pending_order: list[str] = []
        self._pending_meta: dict[str, dict[str, Any]] = {}
        self._staged: dict[str, _StagedRelayEntry] = {}
        self._consumed: set[str] = set()
        self._leases: list[_RelayBucketLease] = []
        self._batch_round = 0
        self._lock: asyncio.Lock | None = None
        self._lease_lock: asyncio.Lock | None = None
        self._freed_event: asyncio.Event | None = None

    def _ensure_sync_primitives(self) -> tuple[asyncio.Lock, asyncio.Lock, asyncio.Event]:
        if self._lock is None:
            self._lock = asyncio.Lock()
        if self._lease_lock is None:
            self._lease_lock = asyncio.Lock()
        if self._freed_event is None:
            self._freed_event = asyncio.Event()
        return self._lock, self._lease_lock, self._freed_event

    def seed_from_job(self, progress: JobState | None) -> None:
        if self._seeded or progress is None or not isinstance(getattr(progress, "payload", None), dict):
            return
        self._seeded = True
        source = progress.payload.get("source") or {}
        if str(source.get("provider") or "").lower() != "pikpak":
            return
        items = source.get("items") or []
        if isinstance(items, list) and items:
            self.enqueue_items(items)

    def enqueue_items(self, items: list[dict[str, Any]] | None) -> None:
        if not items:
            return
        for item in items:
            if not isinstance(item, dict):
                continue
            if item.get("type") == "folder" or item.get("is_folder") or item.get("isdir"):
                continue
            item_prov = str(item.get("provider") or (item.get("meta") or {}).get("provider") or "pikpak").lower()
            if item_prov != "pikpak":
                continue
            if bool((item.get("relay") or {}).get("used")):
                continue
            fid = str(item.get("id") or item.get("path") or "").strip()
            if not fid or fid.startswith(("http://", "https://")):
                continue
            if fid in self._consumed or fid in self._staged:
                continue
            try:
                size = max(0, int(item.get("size") or (item.get("meta") or {}).get("size") or 0))
            except (TypeError, ValueError):
                size = 0
            name = str(item.get("name") or item.get("server_filename") or fid)
            parent_hint = _extract_item_parent_hint(item)
            existing = self._pending_meta.get(fid)
            if existing is None:
                self._pending_meta[fid] = {"id": fid, "size": size, "name": name, "parent_id": parent_hint}
                self._pending_order.append(fid)
            else:
                if size > 0 and int(existing.get("size") or 0) <= 0:
                    existing["size"] = size
                if parent_hint and not existing.get("parent_id"):
                    existing["parent_id"] = parent_hint

    def should_use_micro_batch(self, fid: str) -> bool:
        if fid in self._staged:
            return True
        active_pending = [k for k in self._pending_order if k not in self._staged and k not in self._consumed]
        return len(active_pending) >= 2

    def _has_active_leases(self) -> bool:
        return any(
            (bool(lease.active_source_fids) or bool(lease.pending_delete_fids)) and not lease.quota_released
            for lease in self._leases
        )

    def _active_downloading_names(self) -> set[str]:
        names: set[str] = set()
        for lease in self._leases:
            for n in lease.source_names_by_fid.values():
                if n:
                    names.add(n)
        return names

    def _pending_delete_names(self) -> set[str]:
        names: set[str] = set()
        for lease in self._leases:
            names.update(lease.pending_delete_names)
        return names

    def _select_micro_batch_candidates(self, target_fid: str, file_size: int, file_name: str) -> list[dict[str, Any]]:
        target_meta = self._pending_meta.get(target_fid) or {
            "id": target_fid,
            "size": max(0, int(file_size or 0)),
            "name": file_name,
            "parent_id": "",
        }
        if int(file_size or 0) > 0 and int(target_meta.get("size") or 0) <= 0:
            target_meta["size"] = int(file_size)
        selected: list[dict[str, Any]] = [target_meta]
        total_bytes = max(0, int(target_meta.get("size") or 0))
        busy_names = self._active_downloading_names() | self._pending_delete_names()
        target_norm = _norm_relay_name(target_meta.get("name") or file_name)
        seen_names: set[str] = {target_norm} if target_norm else set()
        for cand_fid in self._pending_order:
            if len(selected) >= RELAY_MICRO_BATCH_MAX_FILES:
                break
            if cand_fid == target_fid or cand_fid in self._staged or cand_fid in self._consumed:
                continue
            cand_meta = self._pending_meta.get(cand_fid)
            if not cand_meta:
                continue
            cand_norm = _norm_relay_name(cand_meta.get("name") or cand_fid)
            # Never stage two files with the same filename concurrently in "Pack From Shared"
            if cand_norm and (cand_norm in seen_names or cand_norm in busy_names):
                continue
            cand_sz = max(0, int(cand_meta.get("size") or 0))
            if selected and total_bytes + cand_sz > RELAY_MICRO_BATCH_MAX_BYTES:
                continue
            if cand_norm:
                seen_names.add(cand_norm)
            selected.append(cand_meta)
            total_bytes += cand_sz
        return selected

    async def _flush_pending_deletes_only(self, provider: PikPakProvider, relay_cfg: dict[str, Any]) -> None:
        _, lease_lock, freed_event = self._ensure_sync_primitives()
        to_delete: list[tuple[_RelayBucketLease, list[str], bool]] = []
        async with lease_lock:
            for lease in self._leases:
                if not lease.pending_delete_fids:
                    continue
                ids = list(lease.pending_delete_fids)
                lease.pending_delete_fids.clear()
                lease.pending_delete_bytes = 0
                lease.pending_delete_names.clear()
                release_q = not lease.active_source_fids and not lease.quota_released
                if release_q:
                    lease.quota_released = True
                to_delete.append((lease, ids, release_q))
        for lease, ids, release_q in to_delete:
            if lease.cleanup_after_download and ids:
                await provider._cleanup_relay_files(lease.relay_session, ids)
            if release_q:
                report = (
                    await provider._probe_relay_quota(lease.relay_session, lease.relay_account_id)
                    if (lease.relay_account_id and provider._supports_extended_quota_sync())
                    else None
                )
                await provider._sync_server_quota(
                    relay_cfg,
                    task_ids=[lease.task_id] if lease.task_id else None,
                    reservation_ids=[lease.reservation_id] if lease.reservation_id else None,
                    account_reports=[report] if report else None,
                )
            freed_event.set()

    async def wait_for_space_release(self, provider: PikPakProvider, relay_cfg: dict[str, Any], *, timeout: float = 15.0) -> None:
        _, _, freed_event = self._ensure_sync_primitives()
        freed_event.clear()
        await self._flush_pending_deletes_only(provider, relay_cfg)
        try:
            await asyncio.wait_for(freed_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            pass

    async def acquire_entry(
        self,
        provider: PikPakProvider,
        credentials: dict[str, Any],
        fid: str,
        file_size: int,
        file_name: str,
        progress: JobState,
        relay_cfg: dict[str, Any],
    ) -> _StagedRelayEntry:
        lock, _, freed_event = self._ensure_sync_primitives()
        target_norm = _norm_relay_name(file_name or fid)
        local_excluded: set[str] = set()
        for attempt in range(3):
            wait_for_space = False
            async with lock:
                if fid in self._staged:
                    return self._staged[fid]
                if target_norm and target_norm in self._pending_delete_names():
                    await self._flush_pending_deletes_only(provider, relay_cfg)
                if attempt == 0 and target_norm and target_norm in self._active_downloading_names():
                    freed_event.clear()
                    wait_for_space = True
                if not wait_for_space:
                    batch_items = self._select_micro_batch_candidates(fid, file_size, file_name)
                    src_session = PikPakSession(credentials)
                    await provider._ensure_batch_item_sizes(src_session, batch_items)
                    live_cfg = provider._with_excluded_relays(progress, relay_cfg, extra=local_excluded)
                    try:
                        plan = await provider._plan_relay_micro_batch(live_cfg, batch_items, round_idx=self._batch_round)
                    except ProviderFailure as exc:
                        err_code = str((exc.details or {}).get("error_code") or "").lower()
                        if attempt < 2 and ("enough_space" in err_code or "enough free space" in exc.message.lower()) and self._has_active_leases():
                            freed_event.clear()
                            wait_for_space = True
                        else:
                            raise
                if not wait_for_space:
                    self._batch_round += 1
                    cleanup_on = bool(relay_cfg.get("cleanup_after_download", True))
                    staged_now = 0
                    staged_bytes = 0
                    buckets = plan.get("batches") or []
                    unassigned_ids = {
                        str(u.get("file_id") or u.get("source_item_key") or "").strip()
                        for u in (plan.get("unassigned_items") or [])
                        if isinstance(u, dict)
                    }
                    by_id = {str(it["id"]): it for it in batch_items}

                    async def _stage_one_bucket(bucket: dict[str, Any]) -> tuple[dict[str, str], PikPakSession | None, str, str, str, str]:
                        b_items = [
                            by_id[str(raw.get("file_id") or raw.get("source_item_key") or "")]
                            for raw in (bucket.get("items") or [])
                            if str(raw.get("file_id") or raw.get("source_item_key") or "") in by_id
                        ]
                        if not b_items:
                            return {}, None, "", "", "", ""
                        if bucket.get("local_credentials"):
                            r_session = PikPakSession(bucket["local_credentials"])
                            r_label = str(bucket.get("local_label") or "Local Relay")
                            r_acc_id = str((bucket["local_credentials"] or {}).get("account_id") or "")
                        else:
                            client_relay = bucket.get("client_relay") if isinstance(bucket.get("client_relay"), dict) else {}
                            session_dict = client_relay.get("session") if isinstance(client_relay.get("session"), dict) else {}
                            if not session_dict:
                                return {}, None, "", "", "", ""
                            r_session = PikPakSession(session_dict)
                            r_label = str(client_relay.get("label") or (bucket.get("relay") or {}).get("label") or "VaultBox Server Relay")
                            r_acc_id = str(client_relay.get("relay_account_id") or (bucket.get("relay") or {}).get("relay_account_id") or "")
                            setattr(r_session, "relay_account_id", r_acc_id)
                            setattr(r_session, "_relay_cfg", relay_cfg)
                        t_id = str(bucket.get("task_id") or "")
                        res_id = str(bucket.get("reservation_id") or "")
                        stage_exc: Exception | None = None
                        try:
                            mapping = await provider._share_and_restore_items(src_session, r_session, b_items, progress)
                        except Exception as b_exc:
                            if b_exc.__class__.__name__ == "JobCancelled":
                                raise
                            stage_exc = b_exc
                            mapping = {}
                        if not mapping:
                            report = None
                            if r_acc_id:
                                local_excluded.add(r_acc_id)
                                if _is_account_fatal_relay_error(stage_exc):
                                    provider._record_excluded_relay(progress, r_acc_id)
                                elif _is_quota_or_space_error(stage_exc):
                                    report = await provider._probe_relay_quota(r_session, r_acc_id)
                            await provider._sync_server_quota(
                                relay_cfg,
                                task_ids=[t_id] if t_id else None,
                                reservation_ids=[res_id] if res_id else None,
                                account_reports=[report] if report else None,
                            )
                            return {}, None, "", "", "", ""
                        return mapping, r_session, r_label, r_acc_id, t_id, res_id

                    bucket_results = await asyncio.gather(*(_stage_one_bucket(b) for b in buckets))
                    used_bucket_count = 0
                    for mapping, relay_session, relay_label, relay_account_id, task_id, reservation_id in bucket_results:
                        if not mapping or relay_session is None:
                            continue
                        used_bucket_count += 1
                        names_map = {
                            src_fid: _norm_relay_name((by_id.get(src_fid) or {}).get("name") or src_fid)
                            for src_fid in mapping.keys()
                        }
                        lease = _RelayBucketLease(
                            relay_session=relay_session,
                            relay_label=relay_label,
                            relay_account_id=relay_account_id,
                            task_id=task_id,
                            reservation_id=reservation_id,
                            cleanup_after_download=cleanup_on,
                            active_source_fids=set(mapping.keys()),
                            source_names_by_fid=names_map,
                        )
                        self._leases.append(lease)
                        for src_fid, relay_fid in mapping.items():
                            item_sz = max(0, int((by_id.get(src_fid) or {}).get("size") or 0))
                            self._staged[src_fid] = _StagedRelayEntry(
                                source_fid=src_fid,
                                relay_fid=relay_fid,
                                relay_session=relay_session,
                                relay_label=relay_label,
                                lease=lease,
                                relay_account_id=relay_account_id,
                                file_size=item_sz,
                            )
                            staged_now += 1
                            staged_bytes += item_sz
                    if staged_now:
                        self._pending_order = [k for k in self._pending_order if k not in self._staged and k not in self._consumed]
                        progress.log(
                            f"[PikPak-Relay] Pre-staged micro-batch: {staged_now} file(s) "
                            f"({staged_bytes / (1024 * 1024):.1f} MB) across {used_bucket_count} relay bucket(s)"
                        )
                    if fid in self._staged:
                        return self._staged[fid]
                    if fid in unassigned_ids and not self._has_active_leases():
                        raise ProviderFailure(
                            "DOWNLOAD_FAILED",
                            f"Some files do not fit any PikPak relay account ({file_name}).",
                            {"error_code": "relay_no_account_with_enough_space"},
                        )
                    if attempt < 2:
                        if self._has_active_leases() and not local_excluded:
                            freed_event.clear()
                            wait_for_space = True
                        else:
                            continue
                    else:
                        raise ProviderFailure("DOWNLOAD_FAILED", f"PikPak micro-batch relay could not stage {file_name}")
            if wait_for_space:
                await self._flush_pending_deletes_only(provider, relay_cfg)
                try:
                    await asyncio.wait_for(freed_event.wait(), timeout=20.0)
                except asyncio.TimeoutError:
                    pass
        raise ProviderFailure("DOWNLOAD_FAILED", f"PikPak micro-batch relay could not stage {file_name}")

    async def release_entry(self, provider: PikPakProvider, fid: str, relay_cfg: dict[str, Any]) -> None:
        _, lease_lock, freed_event = self._ensure_sync_primitives()
        ids_to_delete: list[str] = []
        should_release_quota = False
        released_bytes = 0
        lease: _RelayBucketLease | None = None
        released_norm = ""
        async with lease_lock:
            entry = self._staged.pop(fid, None)
            self._consumed.add(fid)
            self._pending_meta.pop(fid, None)
            if entry is None:
                return
            lease = entry.lease
            released_bytes = int(entry.file_size or 0)
            lease.active_source_fids.discard(fid)
            released_norm = lease.source_names_by_fid.pop(fid, "")
            if lease.cleanup_after_download and entry.relay_fid:
                lease.pending_delete_fids.append(entry.relay_fid)
                lease.pending_delete_bytes += released_bytes
                if released_norm:
                    lease.pending_delete_names.add(released_norm)
            if (
                len(lease.pending_delete_fids) >= RELAY_DELETE_FLUSH_THRESHOLD
                or lease.pending_delete_bytes >= RELAY_DELETE_FLUSH_BYTES
                or not lease.active_source_fids
            ):
                ids_to_delete = list(lease.pending_delete_fids)
                lease.pending_delete_fids.clear()
                lease.pending_delete_bytes = 0
                lease.pending_delete_names.clear()
            if not lease.active_source_fids and not lease.quota_released:
                lease.quota_released = True
                should_release_quota = True

        if lease is not None and ids_to_delete and lease.cleanup_after_download:
            await provider._cleanup_relay_files(lease.relay_session, ids_to_delete)
            freed_event.set()
        elif released_norm:
            freed_event.set()
        if lease is not None and lease.relay_session.has_unsynced_server_tokens():
            await lease.relay_session._push_server_relay_session_update()
        if lease is not None and should_release_quota:
            report = (
                await provider._probe_relay_quota(lease.relay_session, lease.relay_account_id)
                if (lease.relay_account_id and provider._supports_extended_quota_sync())
                else None
            )
            await provider._sync_server_quota(
                relay_cfg,
                task_ids=[lease.task_id] if lease.task_id else None,
                reservation_ids=[lease.reservation_id] if lease.reservation_id else None,
                account_reports=[report] if report else None,
            )
            freed_event.set()
        elif lease is not None and released_bytes > 0 and (lease.task_id or lease.reservation_id) and provider._supports_extended_quota_sync():
            await provider._sync_server_quota(
                relay_cfg,
                partial_releases=[{
                    "task_id": lease.task_id,
                    "reservation_id": lease.reservation_id,
                    "released_bytes": released_bytes,
                }],
            )
            freed_event.set()

    async def flush_all(self, provider: PikPakProvider, relay_cfg: dict[str, Any]) -> None:
        _, lease_lock, freed_event = self._ensure_sync_primitives()
        actions: list[tuple[_RelayBucketLease, list[str], bool]] = []
        async with lease_lock:
            for fid, entry in list(self._staged.items()):
                self._staged.pop(fid, None)
                self._consumed.add(fid)
                entry.lease.active_source_fids.discard(fid)
                entry.lease.source_names_by_fid.pop(fid, None)
                if entry.lease.cleanup_after_download and entry.relay_fid:
                    entry.lease.pending_delete_fids.append(entry.relay_fid)
            for lease in self._leases:
                ids = list(lease.pending_delete_fids)
                lease.pending_delete_fids.clear()
                lease.pending_delete_bytes = 0
                lease.pending_delete_names.clear()
                lease.source_names_by_fid.clear()
                release_q = not lease.quota_released
                if release_q:
                    lease.quota_released = True
                if ids or release_q:
                    actions.append((lease, ids, release_q))
        for lease, ids, release_q in actions:
            if lease.cleanup_after_download and ids:
                await provider._cleanup_relay_files(lease.relay_session, ids)
            if lease.relay_session.has_unsynced_server_tokens():
                await lease.relay_session._push_server_relay_session_update()
            if release_q:
                report = (
                    await provider._probe_relay_quota(lease.relay_session, lease.relay_account_id)
                    if (lease.relay_account_id and provider._supports_extended_quota_sync())
                    else None
                )
                await provider._sync_server_quota(
                    relay_cfg,
                    task_ids=[lease.task_id] if lease.task_id else None,
                    reservation_ids=[lease.reservation_id] if lease.reservation_id else None,
                    account_reports=[report] if report else None,
                )
        freed_event.set()


def _get_or_create_relay_coordinator(progress: JobState) -> _PikPakRollingRelayCoordinator:
    coord = getattr(progress, "_pikpak_relay_coordinator", None)
    if not isinstance(coord, _PikPakRollingRelayCoordinator):
        coord = _PikPakRollingRelayCoordinator()
        setattr(progress, "_pikpak_relay_coordinator", coord)
    return coord


def register_pikpak_relay_candidates(progress: JobState | None, items: list[dict[str, Any]] | None) -> None:
    _track_pikpak_job(progress)
    if progress is None or not items or not isinstance(getattr(progress, "payload", None), dict):
        return
    source = progress.payload.get("source") or {}
    relay_cfg = source.get("relayConfig")
    if not (isinstance(relay_cfg, dict) and relay_cfg.get("enabled")):
        if not any(isinstance(it, dict) and isinstance(it.get("relayConfig"), dict) and it["relayConfig"].get("enabled") for it in items):
            return
    coord = _get_or_create_relay_coordinator(progress)
    coord.enqueue_items(items)


async def flush_pikpak_relay_coordinator(progress: JobState | None, relay_cfg: dict[str, Any] | None = None) -> None:
    if progress is None:
        return
    coord = getattr(progress, "_pikpak_relay_coordinator", None)
    if not isinstance(coord, _PikPakRollingRelayCoordinator):
        return
    cfg = relay_cfg
    if not isinstance(cfg, dict) and isinstance(getattr(progress, "payload", None), dict):
        cfg = (progress.payload.get("source") or {}).get("relayConfig")
    await coord.flush_all(PikPakProvider(), cfg if isinstance(cfg, dict) else {})
    setattr(progress, "_pikpak_relay_coordinator", None)
