"""Colab pipeline for the ``encrypted`` Optimize Pool and Colab Transfer ``encrypt_file`` stage."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from ..providers import PROVIDERS
from ..providers.base import ProviderFailure, download_with_retry, is_skippable_download_failure
from ..utils.vbx_format import (
    VBX_DEFAULT_CHUNK_SIZE,
    decrypt_vbx_to_file,
    encrypt_file_to_vbx,
    guess_media_kind,
    guess_mime_from_name,
    inspect_vbx_file_prefix,
    is_vbx_filename,
    make_hidden_vbx_name,
    read_vbx_header_from_file,
    verify_vbx_file_integrity,
)
from .progress import JobCancelled, JobState

_HIDDEN_VAULTDATA_PARTS = {"VAULTDATA", "_VAULTBOX_DATA"}


def is_vaultdata_rel_path(path_str: str | Path) -> bool:
    parts = [p.strip().upper() for p in str(path_str or "").replace("\\", "/").split("/") if p.strip()]
    return any(p in _HIDDEN_VAULTDATA_PARTS for p in parts)


def extract_vbx_rmk(options: dict[str, Any] | None) -> bytes | None:
    if not isinstance(options, dict):
        return None
    raw = str(options.get("vbx_rmk_b64") or options.get("encrypt_rmk_b64") or "").strip()
    if not raw:
        return None
    try:
        key = base64.b64decode(raw)
        return key if len(key) == 32 else None
    except Exception:
        return None


def _mp4_needs_faststart(path: Path) -> bool:
    if path.suffix.lower() not in {".mp4", ".mov", ".m4v"}:
        return False
    try:
        size = path.stat().st_size
        offset = 0
        saw_mdat = False
        with open(path, "rb") as fh:
            while offset + 8 <= size:
                fh.seek(offset)
                hdr = fh.read(8)
                if len(hdr) < 8:
                    break
                atom_size = int.from_bytes(hdr[:4], "big")
                atom_type = hdr[4:8]
                if atom_size == 1:
                    ext = fh.read(8)
                    if len(ext) < 8:
                        break
                    atom_size = int.from_bytes(ext, "big")
                elif atom_size == 0:
                    atom_size = size - offset
                if atom_size < 8:
                    break
                if atom_type == b"moov":
                    return saw_mdat
                if atom_type == b"mdat":
                    saw_mdat = True
                offset += atom_size
    except Exception:
        return False
    return False


def _prepare_faststart_sync(src_path: Path, tmp_dir: Path) -> tuple[Path, bool]:
    if not _mp4_needs_faststart(src_path):
        return src_path, False
    ff = shutil.which("ffmpeg")
    if not ff:
        return src_path, False
    out_path = tmp_dir / f"faststart_{os.getpid()}_{src_path.name}"
    try:
        proc = subprocess.run(
            [ff, "-y", "-i", str(src_path), "-c", "copy", "-movflags", "+faststart", str(out_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=180,
        )
        if proc.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
            return out_path, True
    except Exception:
        pass
    with contextlib.suppress(Exception):
        out_path.unlink(missing_ok=True)
    return src_path, False


def _is_eligible_for_action(
    name: str,
    mime: str,
    action: str,
    *,
    include_images: bool = True,
    include_videos: bool = True,
) -> bool:
    if action == "decrypt":
        return is_vbx_filename(name)
    if is_vbx_filename(name):
        return False
    kind = guess_media_kind(mime, name)
    if kind == "image":
        return include_images
    if kind == "video":
        return include_videos
    return False


def _encrypt_one_sync(
    src_path: Path,
    dst_path: Path,
    rmk: bytes,
    *,
    orig_name: str,
    orig_mime: str = "",
    hidden_name: bool = True,
    ensure_faststart: bool = True,
) -> dict[str, Any]:
    actual_src = src_path
    cleanup_tmp = False
    used_fs = False
    if ensure_faststart:
        prep, is_tmp = _prepare_faststart_sync(src_path, dst_path.parent)
        if is_tmp:
            actual_src = prep
            cleanup_tmp = True
            used_fs = True
    try:
        hdr = encrypt_file_to_vbx(
            actual_src,
            dst_path,
            rmk,
            orig_name=orig_name,
            orig_mime=orig_mime or guess_mime_from_name(orig_name),
            chunk_size=VBX_DEFAULT_CHUNK_SIZE,
            hidden_name=hidden_name,
            faststart=used_fs,
        )
        return hdr.public_meta()
    finally:
        if cleanup_tmp:
            with contextlib.suppress(Exception):
                actual_src.unlink(missing_ok=True)


def encrypt_transfer_outputs_sync(
    upload_root: Path,
    outputs: list[Path] | None,
    options: dict[str, Any],
    job: JobState,
) -> tuple[Path, list[Path]]:
    """Encrypt downloaded/converted outputs inside ``upload_root`` before uploading in Colab Transfer."""
    if not (options.get("encrypt_file") or options.get("encryptFile")):
        return upload_root, list(outputs or [])
    if str(options.get("optimize_mode") or "").strip().lower() == "encrypted":
        return upload_root, list(outputs or [])

    rmk = extract_vbx_rmk(options)
    if not rmk:
        raise ProviderFailure("ENCRYPT_KEY_MISSING", "Missing Drive Vault encryption key (vbx_rmk_b64) in job options.")

    hide_name = bool(options.get("encrypt_hide_name", True))
    ensure_faststart = bool(options.get("encrypt_faststart", True))
    include_images = bool(options.get("encrypt_include_images", True))
    include_videos = bool(options.get("encrypt_include_videos", True))

    candidates = [p for p in (outputs or list(upload_root.rglob("*"))) if p.is_file()]
    new_outputs: list[Path] = []
    encrypted_count = 0

    for src_p in candidates:
        job.check_cancelled()
        rel_str = str(src_p.relative_to(upload_root)) if src_p.is_relative_to(upload_root) else src_p.name
        if is_vaultdata_rel_path(rel_str):
            new_outputs.append(src_p)
            continue
        if inspect_vbx_file_prefix(src_p) is not None or is_vbx_filename(src_p.name):
            new_outputs.append(src_p)
            continue
        if not _is_eligible_for_action(src_p.name, "", "encrypt", include_images=include_images, include_videos=include_videos):
            new_outputs.append(src_p)
            continue

        out_name = make_hidden_vbx_name(src_p.name) if hide_name else f"{src_p.name}.vbx"
        dst_p = src_p.with_name(out_name)
        meta = _encrypt_one_sync(
            src_p,
            dst_p,
            rmk,
            orig_name=src_p.name,
            hidden_name=hide_name,
            ensure_faststart=ensure_faststart,
        )
        src_p.unlink(missing_ok=True)
        new_outputs.append(dst_p)
        encrypted_count += 1
        job.log(f"[Encrypt] {meta['orig_name']} -> {dst_p.name} ({dst_p.stat().st_size} bytes)")

    if encrypted_count > 0:
        job.log(f"[Encrypt] Đã mã hóa {encrypted_count} file trước khi upload.")
    return upload_root, new_outputs


def auto_decrypt_if_vbx_sync(src_path: Path, options: dict[str, Any], work_dir: Path, job: JobState | None = None) -> tuple[Path, bool, str]:
    """If ``src_path`` is a ``.vbx`` container and ``vbx_rmk_b64`` is present, decrypt it for AI/Optimize pools."""
    if inspect_vbx_file_prefix(src_path) is None:
        return src_path, False, src_path.name
    rmk = extract_vbx_rmk(options)
    if not rmk:
        return src_path, False, src_path.name
    hdr = read_vbx_header_from_file(src_path, rmk)
    dec_path = work_dir / Path(hdr.orig_name or src_path.stem).name
    decrypt_vbx_to_file(src_path, dec_path, rmk)
    if job:
        job.log(f"[VBX Auto-Decrypt] {src_path.name} -> {dec_path.name}")
    return dec_path, True, hdr.orig_name


async def run_encrypted_batch_job(
    job: JobState,
    dirs: dict[str, Path],
    source: dict[str, Any],
    target: dict[str, Any],
    options: dict[str, Any],
    src: Any,
    dst: Any,
) -> None:
    """Execute Optimize Pool ``encrypted`` batch on Colab (Encrypt or Decrypt images & videos)."""
    from .transfer_job import (
        _item_target_folder,
        _upload_target,
        _wait_for_confirmation,
    )

    rmk = extract_vbx_rmk(options)
    if not rmk:
        raise ProviderFailure("ENCRYPT_KEY_MISSING", "Missing Drive Vault encryption key (vbx_rmk_b64).")

    crypto_mode = str(options.get("encrypt_action") or options.get("crypto_mode") or "encrypt").strip().lower()
    if crypto_mode not in {"encrypt", "decrypt"}:
        crypto_mode = "encrypt"
    hide_name = bool(options.get("encrypt_hide_name", True))
    ensure_faststart = bool(options.get("encrypt_faststart", True))
    include_images = bool(options.get("encrypt_include_images", True))
    include_videos = bool(options.get("encrypt_include_videos", True))
    conf_mode = str(options.get("confirm_action") or options.get("confirmation_mode") or "ask_later").strip().lower()

    src_prov = str(source.get("provider") or "drive").lower()
    src_creds = source.get("credentials") or {}
    dst_creds = target.get("credentials") or src_creds
    raw_items = list(source.get("items") or [])

    # Expand folders while hard-excluding VAULTDATA / _VAULTBOX_DATA
    expanded_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    async def _collect_folder(provider_obj: Any, creds: dict[str, Any], folder_item: dict[str, Any], rel_prefix: str = "") -> None:
        folder_key = str(folder_item.get("id") or folder_item.get("path") or "").removeprefix("id:").strip()
        children: list[Any] = []
        if hasattr(provider_obj, "list_files") and folder_key:
            res = await provider_obj.list_files(creds, folder_key)
            if isinstance(res, dict):
                children = list(res.get("items") or res.get("files") or [])
            elif isinstance(res, list):
                children = list(res)
        elif hasattr(provider_obj, "list_folder"):
            children = list(await provider_obj.list_folder(creds, folder_item, job) or [])
        for ch in children:
            if not isinstance(ch, dict):
                continue
            cname = str(ch.get("name") or ch.get("id") or "")
            rel = f"{rel_prefix}/{cname}".strip("/")
            if is_vaultdata_rel_path(rel):
                continue
            if ch.get("is_folder") or ch.get("type") == "folder":
                await _collect_folder(provider_obj, creds, ch, rel)
            else:
                cid = str(ch.get("id") or ch.get("path") or rel)
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    expanded_items.append({
                        **ch,
                        "_rel_dir": rel_prefix,
                        "parent_id": str(ch.get("parent_id") or folder_key),
                    })

    for it in raw_items:
        if not isinstance(it, dict):
            continue
        iname = str(it.get("name") or it.get("path") or it.get("id") or "")
        if is_vaultdata_rel_path(iname):
            continue
        if it.get("is_folder") or it.get("type") == "folder":
            await _collect_folder(src, src_creds, it, iname)
        else:
            cid = str(it.get("id") or it.get("path") or iname)
            if cid not in seen_ids:
                seen_ids.add(cid)
                expanded_items.append(dict(it))

    job.files_to_download = len(expanded_items)
    job.optimized_files = []
    staged: list[dict[str, Any]] = []
    job.set(status="running", step="optimizing")
    job.log(f"[Encrypted Pool] Action={crypto_mode} | Items={len(expanded_items)} | Strategy={conf_mode}")

    for idx, item in enumerate(expanded_items):
        job.check_cancelled()
        item_name = str(item.get("encrypted_name") or item.get("name") or item.get("id") or f"item_{idx}")
        display_name = str(item.get("orig_name") or item.get("name") or item_name)
        mime = str(item.get("mime_type") or item.get("mimeType") or "")
        orig_size = int(item.get("size") or 0)

        if not _is_eligible_for_action(item_name, mime, crypto_mode, include_images=include_images, include_videos=include_videos):
            reason = "Already encrypted (.vbx)" if (crypto_mode == "encrypt" and is_vbx_filename(item_name)) else "Skipped by filter/mode"
            job.files_skipped += 1
            job.optimized_files.append({
                "name": display_name,
                "status": f"Skipped ({reason})",
                "original_size": orig_size,
                "optimized_size": orig_size,
            })
            continue

        item_in_dir = dirs["input"] / f"enc_{idx}"
        item_out_dir = dirs["output"] / f"enc_{idx}"
        item_in_dir.mkdir(parents=True, exist_ok=True)
        item_out_dir.mkdir(parents=True, exist_ok=True)

        try:
            dl_path = await download_with_retry(
                lambda _it=item, _dir=item_in_dir: src.download_file(src_creds, _it, _dir, job),
                progress=job,
                label=display_name,
            )
            job.files_downloaded += 1
            orig_size = dl_path.stat().st_size

            vbx_meta: dict[str, Any] | None = None
            if crypto_mode == "encrypt":
                if inspect_vbx_file_prefix(dl_path) is not None:
                    job.files_skipped += 1
                    job.optimized_files.append({"name": display_name, "status": "Skipped (Already encrypted)", "original_size": orig_size, "optimized_size": orig_size})
                    continue
                out_name = make_hidden_vbx_name(display_name) if hide_name else f"{display_name}.vbx"
                out_path = item_out_dir / out_name
                meta = await asyncio.to_thread(
                    _encrypt_one_sync,
                    dl_path,
                    out_path,
                    rmk,
                    orig_name=display_name,
                    orig_mime=mime,
                    hidden_name=hide_name,
                    ensure_faststart=ensure_faststart,
                )
                await asyncio.to_thread(verify_vbx_file_integrity, out_path, rmk)
                out_size = out_path.stat().st_size
                res_orig_name = meta["orig_name"]
                res_orig_mime = meta["orig_mime"]
                vbx_meta = meta
            else:
                if inspect_vbx_file_prefix(dl_path) is None:
                    job.files_skipped += 1
                    job.optimized_files.append({"name": display_name, "status": "Skipped (Not .vbx)", "original_size": orig_size, "optimized_size": orig_size})
                    continue
                hdr = await asyncio.to_thread(read_vbx_header_from_file, dl_path, rmk)
                out_name = Path(hdr.orig_name or display_name.removesuffix(".vbx")).name
                out_path = item_out_dir / out_name
                await asyncio.to_thread(decrypt_vbx_to_file, dl_path, out_path, rmk)
                out_size = out_path.stat().st_size
                res_orig_name = out_name
                res_orig_mime = hdr.orig_mime

            with contextlib.suppress(Exception):
                dl_path.unlink(missing_ok=True)

            staged.append({
                "item": item,
                "src_cloud_name": item_name,
                "orig_size": orig_size,
                "out_path": out_path,
                "out_name": out_name,
                "out_size": out_size,
                "orig_name": res_orig_name,
                "orig_mime": res_orig_mime,
                "vbx_meta": vbx_meta,
                "rel_dir": str(item.get("_rel_dir") or ""),
            })
            job.optimized_files.append({
                "name": res_orig_name,
                "encrypted_name": out_name if crypto_mode == "encrypt" else "",
                "orig_mime": res_orig_mime,
                "status": "Encrypted (Ready)" if crypto_mode == "encrypt" else "Decrypted (Ready)",
                "original_size": orig_size,
                "optimized_size": out_size,
                "mode": "encrypted",
            })
            job.log(f"[Encrypted Pool] Ready: {res_orig_name} -> {out_name} ({out_size} bytes)")
        except Exception as exc:
            if is_skippable_download_failure(exc):
                job.files_skipped += 1
                job.optimized_files.append({"name": display_name, "status": f"Skipped ({exc})", "original_size": orig_size, "optimized_size": orig_size})
            else:
                job.failed_items.append({"name": display_name, "error": str(exc)})
                job.log(f"[Encrypted Pool] Error {display_name}: {exc}")

    if not staged:
        return

    action = conf_mode
    if conf_mode not in {"replace", "upload_new", "auto"}:
        action = await asyncio.to_thread(_wait_for_confirmation, job, len(staged))
    if action == "cancel":
        raise JobCancelled("Cancelled at confirmation")

    job.set(status="running", step="uploading")
    job.files_to_upload = len(staged)

    src_acct = str(source.get("accountId") or source.get("account_id") or "")
    dst_prov = str(target.get("provider") or src_prov).lower()
    dst_acct = str(target.get("accountId") or target.get("account_id") or src_acct)

    for st_entry in staged:
        job.check_cancelled()
        src_item = st_entry["item"]
        out_path: Path = st_entry["out_path"]
        rel = f"{st_entry['rel_dir']}/{st_entry['out_name']}".strip("/") if st_entry["rel_dir"] else st_entry["out_name"]
        folder: dict[str, Any] = {}
        if action == "replace" and hasattr(dst, "replace_file"):
            source_ref = {**src_item, "name": st_entry["out_name"]}
            res_up = await dst.replace_file(dst_creds, out_path, source_ref, job)
        else:
            folder = _item_target_folder(target.get("folder") or {}, src_item) if options.get("destination_mode") != "custom" else (target.get("folder") or {})
            target_ref = _upload_target(folder, rel, options)
            res_up = await dst.upload_file(dst_creds, out_path, target_ref, job)
        job.files_uploaded += 1
        job.completed_items.append(src_item)
        saved_name = str((res_up or {}).get("name") if isinstance(res_up, dict) else "" or st_entry["out_name"]) or st_entry["out_name"]
        if isinstance(job.uploaded_files, set):
            job.uploaded_files.add(saved_name)
        else:
            job.uploaded_files.append(saved_name)

        src_fid = str(src_item.get("real_file_id") or src_item.get("id") or src_item.get("path") or "").removeprefix("id:").strip()
        dst_fid = str((res_up or {}).get("id") if isinstance(res_up, dict) else "").removeprefix("id:").strip()
        item_src_acct = str(src_item.get("accountId") or src_item.get("account_id") or src_acct)
        item_dst_acct = dst_acct or item_src_acct
        src_parent = str(src_item.get("parent_id") or (source.get("folder") or {}).get("id") or "").removeprefix("id:").strip()
        dst_parent = (
            src_parent
            if (action == "replace" and hasattr(dst, "replace_file"))
            else str((folder or {}).get("id") or (folder or {}).get("path") or src_parent).removeprefix("id:").strip()
        )
        eff_mode = "replace" if (action == "replace" and hasattr(dst, "replace_file")) else "upload_new"
        job.metadata_carryovers.append({
            "id": f"enc:{src_fid or st_entry['src_cloud_name']}->{dst_fid or saved_name}:{eff_mode}",
            "transform": "encrypted",
            "crypto_mode": crypto_mode,
            "mode": eff_mode,
            "vbx_meta": st_entry.get("vbx_meta"),
            "src": {
                "provider": src_prov,
                "account_id": item_src_acct,
                "parent_id": src_parent,
                "file_id": src_fid,
                "name": st_entry["src_cloud_name"],
                "size": int(st_entry.get("orig_size") or 0),
            },
            "dst": {
                "provider": dst_prov,
                "account_id": item_dst_acct,
                "parent_id": dst_parent,
                "file_id": dst_fid,
                "name": saved_name,
                "size": int(st_entry.get("out_size") or 0),
            },
        })
        job.log(f"[Encrypted Pool:{action}] Saved {saved_name}")
