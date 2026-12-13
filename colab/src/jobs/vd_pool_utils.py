from __future__ import annotations

import asyncio
import hashlib
import posixpath
from pathlib import Path, PurePosixPath
from typing import Any

from ..providers import PROVIDERS
from ..providers.base import ProviderFailure


def file_id_hash_token(file_id: Any) -> str:
    raw = str(file_id or "").strip()
    clean = raw[3:] if raw.startswith("id:") else raw
    if not clean:
        return ""
    return hashlib.sha1(clean.encode("utf-8", errors="ignore")).hexdigest()[:10]


def make_scoped_companion_filename(source_filename: str, slot: str, *, scoped_file_id: str = "") -> str:
    clean_src = PurePosixPath(str(source_filename or "").replace("\\", "/")).name.strip()
    clean_slot = str(slot or "").strip().lstrip("_/")
    tok = file_id_hash_token(scoped_file_id)
    if tok:
        return f"{clean_src}__fid.{tok}__{clean_slot}"
    return f"{clean_src}__{clean_slot}"


def vd_pool_norm_parent(prov: str, parent_id: Any) -> str:
    raw = str(parent_id or "").strip()
    if prov == "terabox":
        if not raw or raw == "/":
            return "/"
        return posixpath.normpath("/" + raw.replace("\\", "/").lstrip("/"))
    if prov == "drive":
        clean = raw[3:] if raw.startswith("id:") else raw
        return clean or "root"
    return raw


def vd_pool_item_identity(
    item: dict[str, Any],
    source: dict[str, Any],
    eff_target: dict[str, Any],
    target_folder_obj: dict[str, Any],
    item_name: str,
    *,
    slot: str,
) -> dict[str, str]:
    prov = str(item.get("_source_provider") or eff_target.get("provider") or source.get("provider") or "").strip().lower()
    acct = str(
        item.get("_source_account_id")
        or eff_target.get("accountId")
        or eff_target.get("account_id")
        or source.get("accountId")
        or source.get("account_id")
        or ""
    ).strip()
    raw_parent = (
        item.get("real_parent_id")
        or item.get("parent_id")
        or target_folder_obj.get("path")
        or target_folder_obj.get("id")
        or ""
    )
    norm_parent = vd_pool_norm_parent(prov, raw_parent)
    clean_name = PurePosixPath(str(item_name or "").replace("\\", "/")).name.strip()
    raw_fid = str(item.get("real_file_id") or item.get("path") or item.get("id") or "").strip()
    raw_fs = str(item.get("fs_id") or "").strip()
    if raw_fs in {"0", "None", "null", "undefined"}:
        raw_fs = ""

    fallback_path = ""
    if prov == "terabox":
        if raw_fid.startswith("fs:") and len(raw_fid) > 3:
            raw_fs = raw_fs or raw_fid[3:]
        if raw_fid.startswith("/"):
            fallback_path = posixpath.normpath("/" + raw_fid.lstrip("/"))
        elif clean_name:
            base_dir = "/" if norm_parent in {"", "/"} else norm_parent.rstrip("/")
            fallback_path = f"{base_dir}/{clean_name}" if base_dir != "/" else f"/{clean_name}"
        if raw_fs:
            stable_id = f"fs:{raw_fs}"
        elif fallback_path:
            stable_id = f"path:{fallback_path}"
        else:
            stable_id = f"name:{norm_parent}|{clean_name}"
    else:
        clean_id = raw_fid[3:] if raw_fid.startswith("id:") else raw_fid
        if clean_id and not clean_id.startswith("vault:"):
            stable_id = clean_id
        else:
            stable_id = f"name:{norm_parent}|{clean_name}"

    raw_key = f"{prov}:{acct}:{stable_id}"
    key_hash = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:24]
    shard = key_hash[:2]
    return {
        "prov": prov,
        "acct": acct,
        "parent_id": norm_parent,
        "filename": clean_name,
        "stable_id": stable_id,
        "fallback_path": fallback_path,
        "slot": slot,
        "key_hash": key_hash,
        "shard": shard,
        "pool_filename": f"{key_hash}__{slot}",
    }


def should_route_item_to_pool(
    vd_pool_cfg: dict[str, Any],
    prov: str,
    acct: str,
    *,
    category: str = "",
    size_bytes: int = 0,
) -> bool:
    if not isinstance(vd_pool_cfg, dict) or not vd_pool_cfg.get("enabled"):
        return False
    pool_acct = str(vd_pool_cfg.get("pool_account_id") or "").strip()
    if not (pool_acct and vd_pool_cfg.get("shards_folder_id") and vd_pool_cfg.get("credentials")):
        return False
    if prov in {"", "local"} or (prov == "drive" and acct == pool_acct):
        return False
    ro_set = {str(x).strip() for x in (vd_pool_cfg.get("readonly_accounts") or []) if str(x or "").strip()}
    if acct and acct in ro_set:
        return True
    mode = str(vd_pool_cfg.get("mode") or "offload_heavy").strip().lower()
    if mode == "always":
        return True
    if mode == "offload_heavy" and prov == "terabox":
        heavy_cats = {
            str(x).strip().lower()
            for x in (vd_pool_cfg.get("heavy_categories") or ["spatial3d", "autotag"])
            if str(x or "").strip()
        }
        min_bytes = int(vd_pool_cfg.get("heavy_min_bytes") or 524288)
        if not category or category.lower() in heavy_cats or int(size_bytes or 0) >= min_bytes:
            return True
        return False
    return bool(vd_pool_cfg.get("use_pool"))


def is_pool_quota_exc(exc: BaseException) -> bool:
    msg = str(exc or "").lower()
    return any(tok in msg for tok in ("quota", "insufficient", "storage", "full", "507", "space", "exceeded", "readonly", "read-only"))


async def upload_companion_with_pool(
    *,
    job: Any,
    local_path: Path,
    content_bytes: bytes,
    pool_ident: dict[str, str],
    category: str,
    mime_type: str,
    vd_pool_cfg: dict[str, Any],
    use_drive_pool: bool,
    active_dst: Any,
    creds: dict[str, Any],
    upload_ref: dict[str, Any],
    vd_dir_key: str,
    vd_dir_locks: dict[str, asyncio.Lock],
    vd_dir_ready: set[str],
    log_prefix: str = "",
) -> tuple[bool, dict[str, Any] | None]:
    """Upload companion to Drive Pool or origin VAULTDATA with serialized first-mkdir lock and quota fallback."""
    uploaded_to_pool = False
    pool_up_res: dict[str, Any] = {}

    async def _upload_pool() -> dict[str, Any]:
        drive_prov = PROVIDERS.get("drive")
        if not drive_prov:
            raise ProviderFailure("UPLOAD_FAILED", "Drive provider unavailable for VAULTDATA Pool")
        p_acct = str(vd_pool_cfg.get("pool_account_id") or "")
        p_creds = vd_pool_cfg.get("credentials") or {}
        p_shards = str(vd_pool_cfg.get("shards_folder_id") or "")
        p_rel = f"{pool_ident['shard']}/{pool_ident['pool_filename']}"
        p_ref = {"id": p_shards, "relative_path": p_rel}
        p_dir_key = f"pool:{p_acct}:{pool_ident['shard']}"
        if p_dir_key not in vd_dir_ready:
            p_lock = vd_dir_locks.setdefault(p_dir_key, asyncio.Lock())
            async with p_lock:
                if p_dir_key not in vd_dir_ready:
                    res = await drive_prov.upload_file(p_creds, local_path, p_ref, job)
                    vd_dir_ready.add(p_dir_key)
                    return res if isinstance(res, dict) else {}
        res = await drive_prov.upload_file(p_creds, local_path, p_ref, job)
        return res if isinstance(res, dict) else {}

    if use_drive_pool:
        pool_up_res = await _upload_pool()
        uploaded_to_pool = True
    else:
        try:
            if vd_dir_key not in vd_dir_ready:
                dir_lock = vd_dir_locks.setdefault(vd_dir_key, asyncio.Lock())
                async with dir_lock:
                    if vd_dir_key not in vd_dir_ready:
                        await active_dst.upload_file(creds, local_path, upload_ref, job)
                        vd_dir_ready.add(vd_dir_key)
                    else:
                        await active_dst.upload_file(creds, local_path, upload_ref, job)
            else:
                await active_dst.upload_file(creds, local_path, upload_ref, job)
        except Exception as origin_exc:
            if vd_pool_cfg.get("enabled") and vd_pool_cfg.get("credentials") and is_pool_quota_exc(origin_exc):
                if log_prefix:
                    job.log(f"{log_prefix} | Tài khoản gốc đầy/chỉ đọc, chuyển sang Drive Pool")
                pool_up_res = await _upload_pool()
                uploaded_to_pool = True
            else:
                raise

    if not uploaded_to_pool:
        return False, None

    raw_pfid = str(pool_up_res.get("id") or "")
    clean_pfid = raw_pfid[3:] if raw_pfid.startswith("id:") else raw_pfid
    p_parents = pool_up_res.get("parents") or []
    p_folder = str(p_parents[0]) if isinstance(p_parents, list) and p_parents else str(vd_pool_cfg.get("shards_folder_id") or "")
    rec = {
        "src_provider": pool_ident["prov"],
        "src_account_id": pool_ident["acct"],
        "src_stable_id": pool_ident["stable_id"],
        "src_fallback_path": pool_ident["fallback_path"],
        "src_parent_id": pool_ident["parent_id"],
        "src_filename": pool_ident["filename"],
        "slot": pool_ident["slot"],
        "category": category,
        "mime_type": mime_type,
        "sha1": hashlib.sha1(content_bytes).hexdigest(),
        "key_hash": pool_ident["key_hash"],
        "pool_account_id": str(vd_pool_cfg.get("pool_account_id") or ""),
        "pool_folder_id": p_folder,
        "pool_file_id": clean_pfid,
        "pool_filename": pool_ident["pool_filename"],
        "size_bytes": len(content_bytes),
    }
    return True, rec
