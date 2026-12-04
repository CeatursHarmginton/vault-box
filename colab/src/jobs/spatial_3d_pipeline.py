from __future__ import annotations

import asyncio
import time
from pathlib import Path, PurePosixPath
from typing import Any

from ..ai_spatial_sharp import (
    VBSPLAT_COMPANION_SLOT,
    ensure_sharp_installed,
    generate_vbsplat_from_image_path,
    get_spatial_3d_status,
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

    hw_st = get_spatial_3d_status()
    batch_files_state: list[dict[str, Any]] = []
    infer_times_ms: list[float] = []
    total_splats_sum = 0
    total_vbsplat_bytes = 0
    created_3d_count = 0

    def _emit_spatial_telemetry(
        phase: str,
        *,
        active: bool = True,
        current_idx: int = 0,
        total_items: int = 0,
        current_file: str = "",
        file_pct: float = 0.0,
        overall_pct: float = 0.0,
        sub_step: int = 0,
        last_splats: int = 0,
        last_infer_ms: float = 0.0,
    ) -> None:
        if not hasattr(job, "set_upscale_progress"):
            return
        avg_ms = round(sum(infer_times_ms) / len(infer_times_ms), 1) if infer_times_ms else 0.0
        rem_items = max(0, total_items - (created_3d_count + job.files_skipped))
        eta_sec = round((rem_items * (avg_ms / 1000.0 + 1.8)), 1) if (active and avg_ms > 0 and rem_items > 0) else 0
        job.set_upscale_progress(
            {
                "taskMode": "spatial3d",
                "active": active,
                "phase": phase,
                "subStep": sub_step,  # 1=download, 2=predict_3d, 3=upload_vaultdata
                "quality": quality,
                "focalMode": focal_mode,
                "hasGpu": bool(hw_st.get("hasGpu")),
                "gpuName": str(hw_st.get("gpuName") or ""),
                "vramTotalGb": float(hw_st.get("vramGb") or 0.0),
                "cpuCores": int(hw_st.get("cpuCores") or 2),
                "device": "cuda" if hw_st.get("hasGpu") else "cpu",
                "totalItems": total_items,
                "completedItems": created_3d_count,
                "skippedItems": int(job.files_skipped),
                "failedItems": int(job.files_failed),
                "currentIndex": current_idx,
                "currentFile": current_file,
                "filePercent": round(file_pct, 1),
                "overallPercent": round(overall_pct, 1),
                "lastSplats": int(last_splats),
                "totalSplats": int(total_splats_sum),
                "totalVbsplatBytes": int(total_vbsplat_bytes),
                "lastInferMs": round(last_infer_ms, 1),
                "avgInferMs": avg_ms,
                "etaSeconds": eta_sec,
                "files": batch_files_state[-120:],
            },
            merge=False,
        )

    _emit_spatial_telemetry("scanning_folders", active=True, overall_pct=2.0)

    if not is_sharp_installed():
        job.set(status="running", step="optimizing")
        _emit_spatial_telemetry("installing_sharp", active=True, overall_pct=5.0)
        job.log("[Spatial-3D] Apple ML-SHARP chưa cài sẵn trên runtime này — đang tự động cài đặt nhanh...")
        await asyncio.to_thread(ensure_sharp_installed, True)
        hw_st = get_spatial_3d_status()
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

    def _set_job_prog_attr(field_name: str, val: float) -> None:
        if isinstance(job.progress, dict):
            job.progress[field_name] = val
        else:
            setattr(job.progress, field_name, val)

    total_candidates = len(candidates)
    job.files_to_download = total_candidates
    job.files_to_upload = total_candidates
    if total_candidates == 0:
        _emit_spatial_telemetry("completed", active=False, total_items=0, overall_pct=100.0)
        job.log("[Spatial-3D] Không có ảnh hợp lệ nào cần tạo không gian 3D.")
        if expanded_folders:
            _finish_items(job, source, expanded_folders)
        return

    for idx_pre, cand in enumerate(candidates, 1):
        batch_files_state.append({
            "index": idx_pre,
            "name": _item_name(cand),
            "status": "pending",
            "percent": 0,
        })
    _emit_spatial_telemetry("preparing", active=True, total_items=total_candidates, overall_pct=3.0)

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
        bf_entry = batch_files_state[idx - 1] if idx - 1 < len(batch_files_state) else None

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
                if bf_entry is not None:
                    bf_entry.update({"status": "skipped", "skipReason": "Đã có sẵn trong VAULTDATA", "percent": 100})
                _record_optimized_skip(job, item, "Skipped (Spatial 3D already in VAULTDATA)")
                job.log(f"[{idx}/{total_candidates}] [SKIP] Đã có sẵn 3D trong VAULTDATA: {item_name_str}")
                _finish_items(job, source, [item])
                prog_pct = round((idx / max(1, total_candidates)) * 100.0, 1)
                _set_job_prog_attr("download", prog_pct)
                _set_job_prog_attr("optimize", prog_pct)
                _set_job_prog_attr("upload", prog_pct)
                _emit_spatial_telemetry(
                    "predicting_3d",
                    active=True,
                    current_idx=idx,
                    total_items=total_candidates,
                    current_file=item_name_str,
                    file_pct=100.0,
                    overall_pct=prog_pct,
                )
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

            base_pct = ((idx - 1) / max(1, total_candidates)) * 100.0
            span_pct = 100.0 / max(1, total_candidates)
            if bf_entry is not None:
                bf_entry.update({"status": "active", "stage": "Tải ảnh gốc", "percent": 18})
            job.set(status="running", step="optimizing", current_file=item_name_str)
            _emit_spatial_telemetry(
                "downloading_photo",
                active=True,
                current_idx=idx,
                total_items=total_candidates,
                current_file=item_name_str,
                file_pct=18.0,
                overall_pct=base_pct + span_pct * 0.18,
                sub_step=1,
            )
            await download_with_retry(
                lambda: item_src.download_file(item_creds, item, dl_dest, job),
                progress=job,
                label=item_name_str,
            )
            job.files_downloaded += 1

            local_images: list[tuple[Path, str]] = []
            if live_opts.get("extract") and _is_archive_item(item):
                job.set(status="running", step="optimizing", current_file=item_name_str)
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
                if bf_entry is not None:
                    bf_entry.update({"status": "active", "stage": "Dựng hạt 3D ML-SHARP", "percent": 55})
                job.set(status="running", step="optimizing", current_file=img_path.name)
                _emit_spatial_telemetry(
                    "predicting_3d",
                    active=True,
                    current_idx=idx,
                    total_items=total_candidates,
                    current_file=img_path.name,
                    file_pct=55.0,
                    overall_pct=base_pct + span_pct * 0.55,
                    sub_step=2,
                )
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

                num_splats = int(meta.get("numSplats") or 0)
                infer_ms = float(meta.get("inferMs") or 0.0)
                if bf_entry is not None:
                    bf_entry.update({"status": "active", "stage": "Lưu ẩn VAULTDATA", "percent": 86})
                job.set(status="running", step="optimizing", current_file=comp_name)
                _emit_spatial_telemetry(
                    "uploading_vaultdata",
                    active=True,
                    current_idx=idx,
                    total_items=total_candidates,
                    current_file=img_path.name,
                    file_pct=86.0,
                    overall_pct=base_pct + span_pct * 0.86,
                    sub_step=3,
                    last_splats=num_splats,
                    last_infer_ms=infer_ms,
                )
                active_dst = PROVIDERS.get(str(eff_target.get("provider") or "").lower(), eff_dst)
                await active_dst.upload_file(eff_target.get("credentials") or {}, out_file, upload_ref, job)
                checker.record_uploaded(vd_rel_path, live_opts, size=len(blob), already_prefixed=True)
                job.files_uploaded += 1

                created_3d_count += 1
                total_splats_sum += num_splats
                total_vbsplat_bytes += len(blob)
                if infer_ms > 0:
                    infer_times_ms.append(infer_ms)

                mb_size = len(blob) / (1024.0 * 1024.0)
                orig_sz = img_path.stat().st_size
                rel_display = f"{img_sub_dir}/{img_path.name}".lstrip("/") if img_sub_dir else img_path.name
                if exp_folder_name:
                    rel_display = f"{exp_folder_name}/{rel_display}".lstrip("/")
                job.optimized_files.append({
                    "name": rel_display,
                    "source_name": rel_display,
                    "output_name": f"VAULTDATA/{comp_name}",
                    "original_size": orig_sz,
                    "optimized_size": len(blob),
                    "mode": "spatial3d",
                    "splats": num_splats,
                    "infer_ms": infer_ms,
                    "quality": quality,
                    "status": "VAULTDATA ✓",
                })
                if bf_entry is not None:
                    bf_entry.update({
                        "status": "done",
                        "outputName": f"VAULTDATA/{comp_name}",
                        "outputSizeBytes": len(blob),
                        "splats": num_splats,
                        "inferMs": round(infer_ms),
                        "percent": 100,
                    })
                job.log(
                    f"[{idx}/{total_candidates}] [Spatial-3D ✓] {img_path.name} -> VAULTDATA/{comp_name} "
                    f"({num_splats:,} splats, {mb_size:.2f} MB, {infer_ms:.0f}ms)"
                )
                out_file.unlink(missing_ok=True)

            _finish_items(job, source, [item])
            prog_pct = round((idx / max(1, total_candidates)) * 100.0, 1)
            _set_job_prog_attr("download", prog_pct)
            _set_job_prog_attr("optimize", prog_pct)
            _set_job_prog_attr("upload", prog_pct)
            _emit_spatial_telemetry(
                "predicting_3d" if idx < total_candidates else "completed",
                active=(idx < total_candidates),
                current_idx=idx,
                total_items=total_candidates,
                current_file=item_name_str,
                file_pct=100.0,
                overall_pct=prog_pct,
                sub_step=3,
            )
        except JobCancelled:
            raise
        except ProviderFailure as exc:
            if is_skippable_download_failure(exc):
                job.files_failed += 1
                job.files_skipped += 1
                if bf_entry is not None:
                    bf_entry.update({"status": "skipped", "skipReason": f"{exc.code}: {exc.message}", "percent": 100})
                _mark_item_skipped(job, source, item, f"{exc.code}: {exc.message}")
            else:
                raise
        except Exception as exc:
            job.files_failed += 1
            job.files_skipped += 1
            if bf_entry is not None:
                bf_entry.update({"status": "skipped", "skipReason": str(exc), "percent": 100})
            job.log(f"[{idx}/{total_candidates}] [Spatial-3D ✗] Lỗi xử lý '{item_name_str}': {exc}")
            _mark_item_skipped(job, source, item, str(exc))
        finally:
            import shutil
            shutil.rmtree(item_tmp, ignore_errors=True)

    _emit_spatial_telemetry(
        "completed",
        active=False,
        current_idx=total_candidates,
        total_items=total_candidates,
        file_pct=100.0,
        overall_pct=100.0,
    )

    if expanded_folders:
        _finish_items(job, source, expanded_folders)
