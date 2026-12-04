from __future__ import annotations

import asyncio
from pathlib import Path, PurePosixPath
from typing import Any

from ..ai_spatial_sharp import (
    VBSPLAT_COMPANION_SLOT,
    ensure_sharp_installed,
    generate_vbsplat_from_image_path,
    is_sharp_installed,
)
from ..extract.extractor import extract_archives
from ..providers import PROVIDERS
from ..providers.base import ProviderFailure, download_with_retry, is_skippable_download_failure, safe_name
from ..utils.image_optimizer import IMAGE_EXTENSIONS
from ..utils.media_converter import is_file_filter_enabled, should_download_file_item
from .progress import JobCancelled, JobState


def _is_vaultdata_rel(path_str: str) -> bool:
    parts = [p.strip().upper() for p in str(path_str or "").replace("\\", "/").split("/") if p.strip()]
    return "VAULTDATA" in parts


def _is_supported_spatial_image(name: str) -> bool:
    ext = Path(str(name or "")).suffix.lower()
    return ext in IMAGE_EXTENSIONS or ext in {".heic", ".heif", ".avif", ".bmp", ".tif", ".tiff", ".jfif"}


def make_spatial_companion_name(source_filename: str) -> str:
    clean_name = PurePosixPath(str(source_filename or "").replace("\\", "/")).name.strip()
    return f"{clean_name}__{VBSPLAT_COMPANION_SLOT}"


async def run_spatial_3d_batch_job(
    job: JobState,
    dirs: dict[str, Path],
    source: dict[str, Any],
    target: dict[str, Any],
    options: dict[str, Any],
    src: Any,
    dst: Any,
) -> None:
    """
    Batch-generate Apple ML-SHARP 3D Gaussian Splat (.vbsplat) scenes for images/folders
    and store them automatically inside hidden `<parent_folder>/VAULTDATA/<name>__spatial3d.vbsplat`.
    Original photos are never modified or overwritten.
    """
    from .transfer_job import (
        _TargetFileChecker,
        _ensure_item_parent_resolved,
        _expand_folder_files,
        _finish_items,
        _is_archive_item,
        _is_item_already_completed,
        _item_name,
        _item_upload_target,
        _live_options,
        _mark_item_skipped,
        _queue_item_key,
        _queue_item_ref,
        _record_optimized_skip,
    )

    live_opts = _live_options(job, options)
    quality = str(live_opts.get("spatial_quality") or "balanced").strip().lower()
    focal_mode = str(live_opts.get("spatial_focal_mode") or "auto").strip().lower()
    skip_existing = bool(live_opts.get("spatial_skip_existing", True)) and not bool(live_opts.get("force_reoptimize", False))

    if not is_sharp_installed():
        job.set(status="running", step="optimizing")
        job.log("[Spatial-3D] Apple ML-SHARP chưa cài sẵn trên runtime này — đang tự động cài đặt nhanh...")
        await asyncio.to_thread(ensure_sharp_installed, True)
        job.log("[Spatial-3D] Đã nạp sẵn Apple ML-SHARP lên bộ nhớ!")

    candidates: list[dict[str, Any]] = []
    expanded_folders: list[dict[str, Any]] = []

    for item in source.get("items") or []:
        job.check_cancelled()
        item_name_str = _item_name(item)
        item_type = item.get("type") or ("folder" if item.get("is_folder") else "file")

        if _is_vaultdata_rel(item_name_str) or _is_vaultdata_rel(str(item.get("path") or "")):
            continue

        if _is_item_already_completed(job, source, item):
            job.log(f"[Resume] Đã xử lý ở phiên trước, bỏ qua: {item_name_str}")
            continue

        if item_type == "folder":
            f_prov = str(item.get("provider") or (item.get("meta") or {}).get("provider") or source.get("provider") or "").lower()
            f_src = PROVIDERS.get(f_prov, src)
            f_creds = item.get("credentials") or source.get("credentials") or {}
            if hasattr(f_src, "list_files"):
                raw_fname = str(item.get("name") or item.get("path") or item.get("id") or "folder").replace("\\", "/")
                f_clean_name = safe_name(PurePosixPath(raw_fname).name or raw_fname, is_dir=True)
                expanded_children = await _expand_folder_files(f_src, f_creds, item, f_clean_name, job)
                kept = 0
                for ch in expanded_children or []:
                    ch_rel = str(ch.get("_relative_path") or _item_name(ch))
                    ch_name = _item_name(ch)
                    if _is_vaultdata_rel(ch_rel) or ch_name.endswith(f"__{VBSPLAT_COMPANION_SLOT}"):
                        continue
                    if is_file_filter_enabled(live_opts) and not should_download_file_item(ch, live_opts):
                        job.files_skipped += 1
                        continue
                    if not _is_supported_spatial_image(ch_name) and not (live_opts.get("extract") and _is_archive_item(ch)):
                        job.files_skipped += 1
                        continue
                    ch_enriched = dict(ch)
                    ch_enriched.setdefault("provider", f_prov)
                    ch_enriched.setdefault("credentials", f_creds)
                    ch_enriched["_upscale_expanded_folder_name"] = f_clean_name
                    exp_root_id = str(item.get("id") or item.get("path") or "").strip()
                    if exp_root_id:
                        ch_enriched["_upscale_expanded_folder_root_id"] = exp_root_id
                    candidates.append(ch_enriched)
                    kept += 1
                expanded_folders.append(item)
                if kept == 0:
                    _finish_items(job, source, [item])
                continue

        if is_file_filter_enabled(live_opts) and not should_download_file_item(item, live_opts):
            job.files_skipped += 1
            _record_optimized_skip(job, item, "Skipped (Excluded by filter)")
            _finish_items(job, source, [item])
            continue

        if not _is_supported_spatial_image(item_name_str) and not (live_opts.get("extract") and _is_archive_item(item)):
            job.files_skipped += 1
            _record_optimized_skip(job, item, "Skipped (Not a supported image)")
            _finish_items(job, source, [item])
            continue

        candidates.append(item)

    total_candidates = len(candidates)
    job.files_to_download = total_candidates
    job.files_to_upload = total_candidates
    if total_candidates == 0:
        job.log("[Spatial-3D] Không có ảnh hợp lệ nào cần tạo không gian 3D.")
        if expanded_folders:
            _finish_items(job, source, expanded_folders)
        return

    job.log(f"[Spatial-3D] Bắt đầu tạo cảnh 3D Apple ML-SHARP cho {total_candidates} mục (chất lượng={quality}, lưu vào VAULTDATA ẩn)...")

    checkers_by_scope: dict[str, _TargetFileChecker] = {}
    work_root = dirs["work"] / "spatial3d"
    work_root.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(candidates, 1):
        job.check_cancelled()
        live_opts = _live_options(job, options)
        quality = str(live_opts.get("spatial_quality") or quality or "balanced").strip().lower()
        focal_mode = str(live_opts.get("spatial_focal_mode") or focal_mode or "auto").strip().lower()

        item_k = _queue_item_key(source, item)
        item_ref = _queue_item_ref(source, item)
        item_name_str = _item_name(item)
        job.start_item(item_k, name=item_name_str)

        await _ensure_item_parent_resolved(job, source, target, live_opts, src, item)
        eff_target, eff_dst = _item_upload_target(source, target, dst, item, live_opts)
        target_folder_obj = dict(eff_target.get("folder") or {})
        target_root_id = str(target_folder_obj.get("id") or target_folder_obj.get("path") or "/").strip()
        scope_key = f"{eff_target.get('provider')}:{eff_target.get('accountId') or eff_target.get('account_id')}:{target_root_id}"

        checker = checkers_by_scope.get(scope_key)
        if checker is None:
            checker = _TargetFileChecker(eff_dst, eff_target, live_opts, job=job)
            checkers_by_scope[scope_key] = checker

        # Determine relative directory inside target_folder_obj (for expanded nested folders)
        rel_sub_dir = ""
        exp_folder_name = str(item.get("_upscale_expanded_folder_name") or "").strip("/")
        raw_rel = str(item.get("_relative_path") or "").replace("\\", "/").strip("/")
        if exp_folder_name and raw_rel:
            rel_parts = [p for p in raw_rel.split("/") if p]
            if rel_parts and rel_parts[0] == exp_folder_name:
                rel_parts = rel_parts[1:]
            if len(rel_parts) > 1:
                rel_sub_dir = "/".join(rel_parts[:-1])

        companion_name = make_spatial_companion_name(item_name_str)
        vaultdata_rel = f"{rel_sub_dir}/VAULTDATA/{companion_name}".lstrip("/")

        if skip_existing and not _is_archive_item(item):
            try:
                already_there = await checker.relative_path_exists(vaultdata_rel, live_opts, already_prefixed=True)
            except Exception:
                already_there = False
            if already_there:
                job.files_skipped += 1
                _record_optimized_skip(job, item, "Skipped (Spatial 3D already in VAULTDATA)")
                job.log(f"[{idx}/{total_candidates}] [SKIP] Đã có sẵn 3D trong VAULTDATA: {item_name_str}")
                _finish_items(job, source, [item])
                continue

        item_tmp = work_root / f"item_{idx}"
        item_in_dir = item_tmp / "in"
        item_out_dir = item_tmp / "out"
        item_in_dir.mkdir(parents=True, exist_ok=True)
        item_out_dir.mkdir(parents=True, exist_ok=True)

        try:
            item_prov = str(item.get("provider") or source.get("provider") or "").lower()
            item_src = PROVIDERS.get(item_prov, src)
            item_creds = item.get("credentials") or source.get("credentials") or {}
            dl_dest = item_in_dir / safe_name(item_name_str)

            job.set(status="running", step="downloading", current_file=item_name_str)
            await download_with_retry(
                lambda: item_src.download_file(item_creds, item, dl_dest, job),
                progress=job,
                label=item_name_str,
            )
            job.files_downloaded += 1

            local_images: list[tuple[Path, str]] = []
            if live_opts.get("extract") and _is_archive_item(item):
                job.set(status="running", step="extracting", current_file=item_name_str)
                extract_archives(
                    item_in_dir,
                    password=live_opts.get("archivePassword"),
                    passwords=live_opts.get("archivePasswords"),
                    progress=job,
                )
                dl_dest.unlink(missing_ok=True)
                for p in sorted(item_in_dir.rglob("*")):
                    if p.is_file() and _is_supported_spatial_image(p.name):
                        sub_rel = p.relative_to(item_in_dir).parent.as_posix()
                        sub_rel = "" if sub_rel == "." else sub_rel
                        comb_sub = "/".join(x for x in (rel_sub_dir, sub_rel) if x)
                        local_images.append((p, comb_sub))
            else:
                local_images.append((dl_dest, rel_sub_dir))

            for img_path, img_sub_dir in local_images:
                job.check_cancelled()
                job.set(status="running", step="optimizing", current_file=img_path.name)
                blob, meta = await asyncio.to_thread(
                    generate_vbsplat_from_image_path,
                    img_path,
                    quality=quality,
                    focal_mode=focal_mode,
                )
                comp_name = make_spatial_companion_name(img_path.name)
                out_file = item_out_dir / comp_name
                out_file.write_bytes(blob)

                vd_rel_path = f"{img_sub_dir}/VAULTDATA/{comp_name}".lstrip("/")
                upload_ref = {**target_folder_obj, "relative_path": vd_rel_path}

                job.set(status="running", step="uploading", current_file=comp_name)
                active_dst = PROVIDERS.get(str(eff_target.get("provider") or "").lower(), eff_dst)
                await active_dst.upload_file(eff_target.get("credentials") or {}, out_file, upload_ref, job)
                checker.record_uploaded(vd_rel_path, live_opts, size=len(blob), already_prefixed=True)
                job.files_uploaded += 1

                mb_size = len(blob) / (1024.0 * 1024.0)
                orig_sz = img_path.stat().st_size
                job.optimized_files.append({
                    "name": img_path.name,
                    "output_name": f"VAULTDATA/{comp_name}",
                    "original_size": orig_sz,
                    "optimized_size": len(blob),
                    "mode": "spatial3d",
                    "splats": meta.get("numSplats", 0),
                    "infer_ms": meta.get("inferMs", 0),
                })
                job.log(
                    f"[{idx}/{total_candidates}] [Spatial-3D ✓] {img_path.name} -> VAULTDATA/{comp_name} "
                    f"({meta.get('numSplats', 0):,} splats, {mb_size:.2f} MB, {meta.get('inferMs', 0):.0f}ms)"
                )
                out_file.unlink(missing_ok=True)

            _finish_items(job, source, [item])
            prog_pct = round((idx / max(1, total_candidates)) * 100.0, 1)
            job.progress["optimize"] = prog_pct
            job.progress["upload"] = prog_pct
        except JobCancelled:
            raise
        except ProviderFailure as exc:
            if is_skippable_download_failure(exc):
                job.files_failed += 1
                job.files_skipped += 1
                _mark_item_skipped(job, source, item, f"{exc.code}: {exc.message}")
            else:
                raise
        except Exception as exc:
            job.files_failed += 1
            job.files_skipped += 1
            job.log(f"[{idx}/{total_candidates}] [Spatial-3D ✗] Lỗi xử lý '{item_name_str}': {exc}")
            _mark_item_skipped(job, source, item, str(exc))
        finally:
            import shutil
            shutil.rmtree(item_tmp, ignore_errors=True)

    if expanded_folders:
        _finish_items(job, source, expanded_folders)
