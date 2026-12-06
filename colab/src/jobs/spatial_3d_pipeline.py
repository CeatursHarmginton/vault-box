from __future__ import annotations

import asyncio
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any

import httpx

from ..ai_spatial_sharp import (
    VBSPLAT_COMPANION_SLOT,
    VIDEO_DEPTH_COMPANION_SLOT,
    _get_or_load_lama_inpainter,
    decode_image_for_sharp,
    ensure_sharp_installed,
    generate_depth_lama_vbsplat_from_rgb,
    generate_generative_world_vbsplat_from_rgb,
    generate_vbsplat_from_image_path,
    generate_video_depth_mp4_from_path,
    get_spatial_3d_status,
    is_sharp_installed,
    offload_sharp_from_vram,
    offload_video_depth_from_vram,
    offload_world_diffusion_from_vram,
    pack_raw_splats_result,
    predict_raw_splats_from_rgb,
)
from ..extract.extractor import extract_archives
from ..providers import PROVIDERS
from ..providers.base import ProviderFailure, download_with_retry, is_skippable_download_failure, safe_name, sleep_cancellable
from ..utils.image_optimizer import IMAGE_EXTENSIONS
from ..utils.media_converter import is_file_filter_enabled, should_download_file_item
from .progress import JobCancelled, JobState

PREFETCH_DOWNLOAD_CONCURRENCY = 4
UPLOAD_VAULTDATA_CONCURRENCY = 4
DECODED_QUEUE_MAX = 5
UPLOAD_QUEUE_MAX = 8


def _is_vaultdata_rel(path_str: str) -> bool:
    parts = [p.strip().upper() for p in str(path_str or "").replace("\\", "/").split("/") if p.strip()]
    return "VAULTDATA" in parts


VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts", ".flv", ".wmv"}


def _is_supported_spatial_image(name: str) -> bool:
    ext = Path(str(name or "")).suffix.lower()
    return ext in IMAGE_EXTENSIONS or ext in {".heic", ".heif", ".avif", ".bmp", ".tif", ".tiff", ".jfif"}


def _is_supported_spatial_video(name: str) -> bool:
    ext = Path(str(name or "")).suffix.lower()
    return ext in VIDEO_EXTENSIONS


def _is_supported_spatial_media(name: str) -> bool:
    return _is_supported_spatial_image(name) or _is_supported_spatial_video(name)


def _format_duration_s(ms: float) -> str:
    """Format elapsed milliseconds concisely in seconds (e.g. '12.8s' or '0.35s')."""
    if ms <= 0:
        return ""
    sec = float(ms) / 1000.0
    return f"{sec:.1f}s" if sec >= 1.0 else f"{sec:.2f}s"


def _is_retryable_upload_exc(exc: BaseException) -> bool:
    if isinstance(exc, ProviderFailure):
        return exc.code in {"UPLOAD_FAILED", "PROVIDER_NEEDS_VERIFY", "PROVIDER_RATE_LIMITED"}
    return isinstance(exc, (httpx.HTTPError, TimeoutError, OSError))


def make_spatial_companion_name(source_filename: str) -> str:
    clean_name = PurePosixPath(str(source_filename or "").replace("\\", "/")).name.strip()
    if _is_supported_spatial_video(clean_name):
        return f"{clean_name}__{VIDEO_DEPTH_COMPANION_SLOT}"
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
    High-throughput 4-stage parallel pipeline for Apple ML-SHARP Spatial 3D:
      Stage 0: Parallel folder scan & VAULTDATA skip pre-check
      Stage 1: Concurrent prefetch downloads + CPU image/EXIF pre-decode (4 workers)
      Stage 2: Continuous GPU/CPU ML-SHARP prediction + offloaded CPU gzip packing
      Stage 3: Concurrent VAULTDATA cloud uploads (4 workers, folder-creation race-guarded)
    Automatically frees temp disk files after each photo and offloads GPU VRAM on finish.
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
        _record_optimized_skip,
    )

    def _set_job_prog_attr(field_name: str, val: float) -> None:
        if isinstance(job.progress, dict):
            job.progress[field_name] = val
        else:
            setattr(job.progress, field_name, val)

    live_opts = _live_options(job, options)
    quality = str(live_opts.get("spatial_quality") or "balanced").strip().lower()
    focal_mode = str(live_opts.get("spatial_focal_mode") or "auto").strip().lower()
    engine = str(live_opts.get("spatial_engine") or "sharp").strip().lower()
    skip_existing = bool(live_opts.get("spatial_skip_existing", True)) and not bool(live_opts.get("force_reoptimize", False))

    hw_st = get_spatial_3d_status()
    batch_files_state: list[dict[str, Any]] = []
    infer_times_ms: list[float] = []
    total_splats_sum = 0
    total_vbsplat_bytes = 0
    created_3d_count = 0
    done_items_count = 0

    active_dl_count = 0
    active_infer_count = 0
    active_ul_count = 0
    latest_splats = 0
    latest_infer_ms = 0.0
    latest_active_name = ""
    t_pipeline_start = time.monotonic()

    def _emit_spatial_telemetry(
        phase: str,
        *,
        active: bool = True,
        total_items: int = 0,
        current_file: str = "",
        file_pct: float = 0.0,
        overall_pct: float | None = None,
        sub_step: int = 0,
    ) -> None:
        if not hasattr(job, "set_upscale_progress"):
            return
        avg_ms = round(sum(infer_times_ms) / len(infer_times_ms), 1) if infer_times_ms else 0.0
        finished = created_3d_count + int(job.files_skipped)
        rem_items = max(0, total_items - finished)
        elapsed = max(0.1, time.monotonic() - t_pipeline_start)
        eff_sec_per_item = (elapsed / created_3d_count) if created_3d_count >= 2 else ((avg_ms / 1000.0) + 0.6 if avg_ms > 0 else 0.0)
        eta_sec = round(rem_items * eff_sec_per_item, 1) if (active and eff_sec_per_item > 0 and rem_items > 0) else 0
        calc_overall = overall_pct if overall_pct is not None else (
            (finished / max(1, total_items)) * 100.0 if total_items > 0 else 0.0
        )
        job.set_upscale_progress(
            {
                "taskMode": "spatial3d",
                "active": active,
                "phase": phase,
                "subStep": sub_step,
                "quality": quality,
                "engine": engine,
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
                "currentIndex": min(max(1, total_items), finished + 1) if active else total_items,
                "currentFile": current_file or latest_active_name,
                "filePercent": round(file_pct, 1),
                "overallPercent": round(min(100.0, max(0.0, calc_overall)), 1),
                "lastSplats": int(latest_splats),
                "totalSplats": int(total_splats_sum),
                "totalVbsplatBytes": int(total_vbsplat_bytes),
                "lastInferMs": round(latest_infer_ms, 1),
                "avgInferMs": avg_ms,
                "etaSeconds": eta_sec,
                "activeDownloads": active_dl_count,
                "activeInfer": active_infer_count,
                "activeUploads": active_ul_count,
                "files": batch_files_state[-120:],
            },
            merge=False,
        )

    work_root = dirs["work"] / "spatial3d"
    work_root.mkdir(parents=True, exist_ok=True)
    pack_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vbsplat-pack")

    try:
        _emit_spatial_telemetry("scanning_folders", active=True, overall_pct=2.0)

        # Warm up ML-SHARP (or LaMa AI inpainter) in parallel with folder scanning!
        sharp_warmup_task: asyncio.Task[Any] | None = None
        if engine in {"depth_lama", "depth_pro"}:
            job.log("[Spatial-3D] Đang khởi tạo Apple Depth Pro + Multi-Layer HD Inpainting...")
            sharp_warmup_task = asyncio.create_task(asyncio.to_thread(_get_or_load_lama_inpainter))
        elif engine in {"world_3d", "generative_world"}:
            job.log("[Spatial-3D] Đang khởi tạo Generative 3D World (Diffusion Outpaint + Depth Pro + 3DGS)...")
            if not is_sharp_installed():
                sharp_warmup_task = asyncio.create_task(asyncio.to_thread(ensure_sharp_installed, False))
            else:
                sharp_warmup_task = asyncio.create_task(asyncio.to_thread(_get_or_load_lama_inpainter))
        elif not is_sharp_installed():
            job.set(status="running", step="optimizing")
            _emit_spatial_telemetry("installing_sharp", active=True, overall_pct=4.0)
            job.log("[Spatial-3D] Đang cài đặt & khởi tạo Spatial 3D song song với bước quét thư mục...")
            sharp_warmup_task = asyncio.create_task(asyncio.to_thread(ensure_sharp_installed, True))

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
                        if _is_vaultdata_rel(ch_rel) or ch_name.endswith((f"__{VBSPLAT_COMPANION_SLOT}", f"__{VIDEO_DEPTH_COMPANION_SLOT}")):
                            continue
                        if is_file_filter_enabled(live_opts) and not should_download_file_item(ch, live_opts):
                            job.files_skipped += 1
                            continue
                        if not _is_supported_spatial_media(ch_name) and not (live_opts.get("extract") and _is_archive_item(ch)):
                            job.files_skipped += 1
                            continue
                        ch_enriched = dict(ch)
                        ch_enriched.setdefault("provider", f_prov)
                        ch_enriched.setdefault("credentials", f_creds)
                        f_acc = item.get("accountId") or item.get("account_id") or (item.get("meta") or {}).get("accountId") or (item.get("meta") or {}).get("account_id")
                        if f_acc:
                            ch_enriched.setdefault("accountId", f_acc)
                            ch_enriched.setdefault("account_id", f_acc)
                        if item.get("target_credentials"):
                            ch_enriched.setdefault("target_credentials", item["target_credentials"])
                        if isinstance(item.get("relay"), dict) and item["relay"].get("used"):
                            ch_enriched.setdefault("relay", dict(item["relay"]))
                        ch_enriched["_upscale_expanded_folder_name"] = f_clean_name
                        exp_root_id = str(
                            (item.get("relay") or {}).get("sourcePath")
                            or (item.get("relay") or {}).get("sourceId")
                            or item.get("id")
                            or item.get("path")
                            or ""
                        ).strip()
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

            if not _is_supported_spatial_media(item_name_str) and not (live_opts.get("extract") and _is_archive_item(item)):
                job.files_skipped += 1
                _record_optimized_skip(job, item, "Skipped (Not a supported image or video)")
                _finish_items(job, source, [item])
                continue

            candidates.append(item)

        if sharp_warmup_task is not None:
            _emit_spatial_telemetry("installing_sharp", active=True, overall_pct=4.0)
            await sharp_warmup_task
            hw_st = get_spatial_3d_status()
            job.log(f"[Spatial-3D] Đã nạp sẵn Spatial 3D! (Engine={engine}, Device={hw_st.get('device')}, GPU={hw_st.get('gpuName') or 'None'})")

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

        t_pipeline_start = time.monotonic()
        _emit_spatial_telemetry("preparing", active=True, total_items=total_candidates, overall_pct=3.0)
        job.log(
            f"[Spatial-3D] Khởi chạy Pipeline Song song (Tải trước x{PREFETCH_DOWNLOAD_CONCURRENCY} -> "
            f"Apple Spatial 3D -> Upload VAULTDATA x{UPLOAD_VAULTDATA_CONCURRENCY}) cho {total_candidates} mục..."
        )

        checkers_by_scope: dict[str, _TargetFileChecker] = {}
        checker_init_locks: dict[str, asyncio.Lock] = {}
        vd_dir_locks: dict[str, asyncio.Lock] = {}
        vd_dir_ready: set[str] = set()

        async def _resolve_target_and_checker(item: dict[str, Any]) -> tuple[dict[str, Any], Any, dict[str, Any], str, _TargetFileChecker]:
            await _ensure_item_parent_resolved(job, source, target, live_opts, src, item)
            eff_target, eff_dst = _item_upload_target(source, target, dst, item, live_opts)
            target_folder_obj = dict(eff_target.get("folder") or {})
            target_root_id = str(target_folder_obj.get("id") or target_folder_obj.get("path") or "/").strip()
            scope_key = f"{eff_target.get('provider')}:{eff_target.get('accountId') or eff_target.get('account_id')}:{target_root_id}"
            lock = checker_init_locks.setdefault(scope_key, asyncio.Lock())
            async with lock:
                checker = checkers_by_scope.get(scope_key)
                if checker is None:
                    checker = _TargetFileChecker(eff_dst, eff_target, live_opts, job=job)
                    checkers_by_scope[scope_key] = checker
            return eff_target, eff_dst, target_folder_obj, scope_key, checker

        def _compute_rel_sub_dir(item: dict[str, Any]) -> tuple[str, str]:
            exp_folder_name = str(item.get("_upscale_expanded_folder_name") or "").strip("/")
            raw_rel = str(item.get("_relative_path") or "").replace("\\", "/").strip("/")
            rel_sub_dir = ""
            if exp_folder_name and raw_rel:
                rel_parts = [p for p in raw_rel.split("/") if p]
                if rel_parts and rel_parts[0] == exp_folder_name:
                    rel_parts = rel_parts[1:]
                if len(rel_parts) > 1:
                    rel_sub_dir = "/".join(rel_parts[:-1])
            return rel_sub_dir, exp_folder_name

        def _update_overall_progress() -> float:
            nonlocal done_items_count
            prog = round((done_items_count / max(1, total_candidates)) * 100.0, 1)
            _set_job_prog_attr("download", min(100.0, round((job.files_downloaded + job.files_skipped) / max(1, total_candidates) * 100.0, 1)))
            _set_job_prog_attr("optimize", prog)
            _set_job_prog_attr("upload", prog)
            return prog

        # Queues connecting Stage 1 -> Stage 2 -> Stage 3
        download_todo: asyncio.Queue[tuple[int, dict[str, Any]] | None] = asyncio.Queue()
        decoded_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=DECODED_QUEUE_MAX)
        upload_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=UPLOAD_QUEUE_MAX)

        for idx, item in enumerate(candidates, 1):
            download_todo.put_nowait((idx, item))
        for _ in range(PREFETCH_DOWNLOAD_CONCURRENCY):
            download_todo.put_nowait(None)

        fatal_errors: list[BaseException] = []

        # ---------------------------------------------------------------------
        # STAGE 1: Prefetch Download + CPU Image/EXIF Pre-Decode Workers
        # ---------------------------------------------------------------------
        async def _download_worker(worker_id: int) -> None:
            nonlocal active_dl_count, done_items_count, latest_active_name
            while not fatal_errors:
                entry = await download_todo.get()
                if entry is None:
                    return
                idx, item = entry
                job.check_cancelled()

                item_k = _queue_item_key(source, item)
                item_name_str = _item_name(item)
                bf_entry = batch_files_state[idx - 1] if idx - 1 < len(batch_files_state) else None
                job.start_item(item_k, name=item_name_str)

                try:
                    cur_opts = _live_options(job, options)
                    cur_focal = str(cur_opts.get("spatial_focal_mode") or focal_mode or "auto").strip().lower()
                    eff_target, eff_dst, target_folder_obj, scope_key, checker = await _resolve_target_and_checker(item)
                    rel_sub_dir, exp_folder_name = _compute_rel_sub_dir(item)

                    companion_name = make_spatial_companion_name(item_name_str)
                    vaultdata_rel = f"{rel_sub_dir}/VAULTDATA/{companion_name}".lstrip("/")

                    if skip_existing and not _is_archive_item(item):
                        try:
                            already_there = await checker.relative_path_exists(vaultdata_rel, cur_opts, already_prefixed=True)
                        except Exception:
                            already_there = False
                        if already_there:
                            job.files_skipped += 1
                            done_items_count += 1
                            if bf_entry is not None:
                                bf_entry.update({"status": "skipped", "skipReason": "Đã có sẵn trong VAULTDATA", "percent": 100})
                            _record_optimized_skip(job, item, "Skipped (Spatial 3D already in VAULTDATA)")
                            job.log(f"[{idx}/{total_candidates}] SKIP  {item_name_str} | Đã có sẵn trong VAULTDATA")
                            _finish_items(job, source, [item])
                            prog = _update_overall_progress()
                            _emit_spatial_telemetry("predicting_3d", active=True, total_items=total_candidates, current_file=item_name_str, overall_pct=prog, sub_step=1)
                            continue

                    item_tmp = work_root / f"dl_{idx}_{worker_id}"
                    item_in_dir = item_tmp / "in"
                    item_in_dir.mkdir(parents=True, exist_ok=True)

                    active_dl_count += 1
                    latest_active_name = item_name_str
                    if bf_entry is not None:
                        bf_entry.update({"status": "active", "stage": "Đang tải & giải mã trước", "percent": 22})
                    job.set(status="running", step="optimizing", current_file=item_name_str)
                    _emit_spatial_telemetry("downloading_photo", active=True, total_items=total_candidates, current_file=item_name_str, file_pct=22.0, sub_step=1)

                    try:
                        item_prov = str(item.get("provider") or source.get("provider") or "").lower()
                        item_src = PROVIDERS.get(item_prov, src)
                        item_creds = item.get("credentials") or source.get("credentials") or {}
                        dl_dest = item_in_dir / safe_name(item_name_str)

                        await download_with_retry(
                            lambda: item_src.download_file(item_creds, item, dl_dest, job),
                            progress=job,
                            label=item_name_str,
                        )
                        job.files_downloaded += 1

                        local_images: list[tuple[Path, str]] = []
                        if cur_opts.get("extract") and _is_archive_item(item):
                            extract_archives(
                                item_in_dir,
                                password=cur_opts.get("archivePassword"),
                                passwords=cur_opts.get("archivePasswords"),
                                progress=job,
                            )
                            dl_dest.unlink(missing_ok=True)
                            for p in sorted(item_in_dir.rglob("*")):
                                if p.is_file() and _is_supported_spatial_media(p.name):
                                    sub_rel = p.relative_to(item_in_dir).parent.as_posix()
                                    sub_rel = "" if sub_rel == "." else sub_rel
                                    comb_sub = "/".join(x for x in (rel_sub_dir, sub_rel) if x)
                                    local_images.append((p, comb_sub))
                        else:
                            local_images.append((dl_dest, rel_sub_dir))

                        sub_total = len(local_images)
                        if sub_total == 0:
                            job.files_skipped += 1
                            done_items_count += 1
                            if bf_entry is not None:
                                bf_entry.update({"status": "skipped", "skipReason": "Archive không có ảnh/video", "percent": 100})
                            _finish_items(job, source, [item])
                            _update_overall_progress()
                            continue

                        item_tracker = {"remaining": sub_total}
                        for media_idx, (img_path, img_sub_dir) in enumerate(local_images):
                            orig_sz = img_path.stat().st_size
                            img_name = img_path.name
                            if _is_supported_spatial_video(img_name):
                                staged_vid = work_root / f"vid_{idx}_{worker_id}_{media_idx}_{safe_name(img_name)}"
                                shutil.move(str(img_path), str(staged_vid))
                                if bf_entry is not None:
                                    bf_entry.update({"status": "active", "stage": "Đã tải Video, chờ dựng 3D", "percent": 38})
                                await decoded_queue.put({
                                    "idx": idx,
                                    "item": item,
                                    "bf_entry": bf_entry,
                                    "item_tracker": item_tracker,
                                    "media_kind": "video",
                                    "video_path": staged_vid,
                                    "img_name": img_name,
                                    "img_sub_dir": img_sub_dir,
                                    "exp_folder_name": exp_folder_name,
                                    "orig_sz": orig_sz,
                                    "eff_target": eff_target,
                                    "eff_dst": eff_dst,
                                    "target_folder_obj": target_folder_obj,
                                    "scope_key": scope_key,
                                    "checker": checker,
                                })
                            else:
                                # Pre-decode into RGB numpy array on CPU thread & delete file immediately!
                                img_rgb, f_px, f_35mm = await asyncio.to_thread(
                                    decode_image_for_sharp,
                                    img_path,
                                    cur_focal,
                                )
                                img_path.unlink(missing_ok=True)
                                if bf_entry is not None:
                                    bf_entry.update({"status": "active", "stage": "Đã nạp RAM, chờ dựng 3D", "percent": 38})
                                await decoded_queue.put({
                                    "idx": idx,
                                    "item": item,
                                    "bf_entry": bf_entry,
                                    "item_tracker": item_tracker,
                                    "media_kind": "image",
                                    "img_name": img_name,
                                    "img_sub_dir": img_sub_dir,
                                    "exp_folder_name": exp_folder_name,
                                    "orig_sz": orig_sz,
                                    "img_rgb": img_rgb,
                                    "f_px": f_px,
                                    "f_35mm": f_35mm,
                                    "eff_target": eff_target,
                                    "eff_dst": eff_dst,
                                    "target_folder_obj": target_folder_obj,
                                    "scope_key": scope_key,
                                    "checker": checker,
                                })
                    finally:
                        active_dl_count = max(0, active_dl_count - 1)
                        shutil.rmtree(item_tmp, ignore_errors=True)

                except JobCancelled as exc:
                    fatal_errors.append(exc)
                    return
                except ProviderFailure as exc:
                    if is_skippable_download_failure(exc):
                        job.files_failed += 1
                        job.files_skipped += 1
                        done_items_count += 1
                        if bf_entry is not None:
                            bf_entry.update({"status": "skipped", "skipReason": f"{exc.code}: {exc.message}", "percent": 100})
                        _mark_item_skipped(job, source, item, f"{exc.code}: {exc.message}")
                        _update_overall_progress()
                    else:
                        fatal_errors.append(exc)
                        return
                except Exception as exc:
                    job.files_failed += 1
                    job.files_skipped += 1
                    done_items_count += 1
                    if bf_entry is not None:
                        bf_entry.update({"status": "skipped", "skipReason": str(exc), "percent": 100})
                    job.log(f"[{idx}/{total_candidates}] [ERROR] {item_name_str} | Lỗi tải/đọc: {exc}")
                    _mark_item_skipped(job, source, item, str(exc), log_skip=False)
                    _update_overall_progress()

        # ---------------------------------------------------------------------
        # STAGE 2: Continuous GPU/CPU Inference + Offloaded CPU Gzip Packing
        # ---------------------------------------------------------------------
        async def _infer_worker() -> None:
            nonlocal active_infer_count, latest_splats, latest_infer_ms, latest_active_name, done_items_count
            loop = asyncio.get_running_loop()
            pending_pack_tasks: set[asyncio.Task[None]] = set()

            async def _pack_and_enqueue_upload(pkt: dict[str, Any], raw_pred: dict[str, Any], cur_q: str) -> None:
                try:
                    blob, meta = await loop.run_in_executor(pack_executor, pack_raw_splats_result, raw_pred, cur_q)
                    raw_pred.clear()
                    await upload_queue.put({**pkt, "blob": blob, "meta": meta, "quality": cur_q})
                except Exception as exc:
                    nonlocal done_items_count
                    job.files_failed += 1
                    job.files_skipped += 1
                    pkt["item_tracker"]["remaining"] -= 1
                    if pkt["item_tracker"]["remaining"] <= 0:
                        done_items_count += 1
                        if pkt["bf_entry"] is not None:
                            pkt["bf_entry"].update({"status": "skipped", "skipReason": str(exc), "percent": 100})
                        _mark_item_skipped(job, source, pkt["item"], str(exc))
                        _update_overall_progress()

            while not fatal_errors:
                pkt = await decoded_queue.get()
                if pkt is None:
                    break
                job.check_cancelled()
                cur_opts = _live_options(job, options)
                cur_q = str(cur_opts.get("spatial_quality") or quality or "balanced").strip().lower()
                cur_engine = str(cur_opts.get("spatial_engine") or engine or "sharp").strip().lower()

                active_infer_count += 1
                latest_active_name = pkt["img_name"]
                is_vid_pkt = pkt.get("media_kind") == "video"
                if pkt["bf_entry"] is not None:
                    stage_lbl = (
                        "Đang dựng Video 3D (LDV 2-Lớp)"
                        if is_vid_pkt
                        else (
                            "Đang xử lý Apple Depth Pro HD"
                            if cur_engine in {"depth_lama", "depth_pro"}
                            else (
                                "Đang dựng Generative 3D World"
                                if cur_engine in {"world_3d", "generative_world"}
                                else "Đang xử lý Spatial 3D"
                            )
                        )
                    )
                    pkt["bf_entry"].update({
                        "status": "active",
                        "stage": stage_lbl,
                        "percent": 62,
                    })
                job.set(status="running", step="optimizing", current_file=pkt["img_name"])
                _emit_spatial_telemetry("predicting_3d", active=True, total_items=total_candidates, current_file=pkt["img_name"], file_pct=62.0, sub_step=2)

                try:
                    if is_vid_pkt:
                        vid_path: Path = pkt.pop("video_path")
                        out_depth_mp4 = work_root / f"out_depth_{pkt['idx']}_{safe_name(pkt['img_name'])}.mp4"
                        try:
                            meta = await asyncio.to_thread(
                                generate_video_depth_mp4_from_path,
                                vid_path,
                                out_depth_mp4,
                            )
                            blob = out_depth_mp4.read_bytes()
                        finally:
                            vid_path.unlink(missing_ok=True)
                            out_depth_mp4.unlink(missing_ok=True)
                        latest_infer_ms = float(meta.get("inferMs") or 0.0)
                        if latest_infer_ms > 0:
                            infer_times_ms.append(latest_infer_ms)
                        await upload_queue.put({**pkt, "blob": blob, "meta": meta, "quality": "video_depth"})
                    else:
                        img_rgb = pkt.pop("img_rgb")
                        if cur_engine in {"depth_lama", "depth_pro"}:
                            blob, meta = await asyncio.to_thread(
                                generate_depth_lama_vbsplat_from_rgb,
                                img_rgb,
                                pkt["f_px"],
                                pkt["f_35mm"],
                                quality=cur_q,
                            )
                            del img_rgb
                            latest_infer_ms = float(meta.get("inferMs") or 0.0)
                            if latest_infer_ms > 0:
                                infer_times_ms.append(latest_infer_ms)
                            await upload_queue.put({**pkt, "blob": blob, "meta": meta, "quality": cur_q})
                        elif cur_engine in {"world_3d", "generative_world"}:
                            blob, meta = await asyncio.to_thread(
                                generate_generative_world_vbsplat_from_rgb,
                                img_rgb,
                                pkt["f_px"],
                                pkt["f_35mm"],
                                quality=cur_q,
                            )
                            del img_rgb
                            latest_infer_ms = float(meta.get("inferMs") or 0.0)
                            if latest_infer_ms > 0:
                                infer_times_ms.append(latest_infer_ms)
                            await upload_queue.put({**pkt, "blob": blob, "meta": meta, "quality": cur_q})
                        else:
                            raw_pred = await asyncio.to_thread(
                                predict_raw_splats_from_rgb,
                                img_rgb,
                                pkt["f_px"],
                                pkt["f_35mm"],
                            )
                            del img_rgb
                            latest_infer_ms = float(raw_pred.get("infer_ms") or 0.0)
                            if latest_infer_ms > 0:
                                infer_times_ms.append(latest_infer_ms)

                            if pkt["bf_entry"] is not None:
                                pkt["bf_entry"].update({"status": "active", "stage": "Đang đóng gói .vbsplat", "percent": 78})

                            # Offload gzip compression to CPU thread pool so GPU immediately starts NEXT image!
                            t_pack = asyncio.create_task(_pack_and_enqueue_upload(pkt, raw_pred, cur_q))
                            pending_pack_tasks.add(t_pack)
                            t_pack.add_done_callback(pending_pack_tasks.discard)
                except JobCancelled as exc:
                    fatal_errors.append(exc)
                    break
                except Exception as exc:
                    job.files_failed += 1
                    job.files_skipped += 1
                    pkt["item_tracker"]["remaining"] -= 1
                    if pkt["item_tracker"]["remaining"] <= 0:
                        done_items_count += 1
                        if pkt["bf_entry"] is not None:
                            pkt["bf_entry"].update({"status": "skipped", "skipReason": str(exc), "percent": 100})
                        job.log(f"[{pkt['idx']}/{total_candidates}] [ERROR] {pkt['img_name']} | Lỗi dựng 3D: {exc}")
                        _mark_item_skipped(job, source, pkt["item"], str(exc), log_skip=False)
                        _update_overall_progress()
                finally:
                    active_infer_count = max(0, active_infer_count - 1)

            if pending_pack_tasks:
                await asyncio.gather(*list(pending_pack_tasks), return_exceptions=True)

        # ---------------------------------------------------------------------
        # STAGE 3: Concurrent VAULTDATA Cloud Upload Pool
        # ---------------------------------------------------------------------
        async def _upload_worker(worker_id: int) -> None:
            nonlocal active_ul_count, created_3d_count, total_splats_sum, total_vbsplat_bytes, latest_splats, done_items_count
            while not fatal_errors:
                up_pkt = await upload_queue.get()
                if up_pkt is None:
                    return
                job.check_cancelled()

                idx = up_pkt["idx"]
                img_name = up_pkt["img_name"]
                img_sub_dir = up_pkt["img_sub_dir"]
                exp_folder_name = up_pkt["exp_folder_name"]
                blob: bytes = up_pkt.pop("blob")
                meta: dict[str, Any] = up_pkt["meta"]
                bf_entry = up_pkt["bf_entry"]
                eff_target = up_pkt["eff_target"]
                eff_dst = up_pkt["eff_dst"]
                target_folder_obj = up_pkt["target_folder_obj"]
                checker = up_pkt["checker"]
                scope_key = up_pkt["scope_key"]

                comp_name = make_spatial_companion_name(img_name)
                vd_rel_path = f"{img_sub_dir}/VAULTDATA/{comp_name}".lstrip("/")
                upload_ref = {**target_folder_obj, "relative_path": vd_rel_path}
                out_file = work_root / f"ul_{idx}_{worker_id}_{safe_name(comp_name)}"

                active_ul_count += 1
                num_splats = int(meta.get("numSplats") or 0)
                infer_ms = float(meta.get("inferMs") or 0.0)
                latest_splats = num_splats
                if bf_entry is not None:
                    bf_entry.update({"status": "active", "stage": "Đang đồng bộ VAULTDATA", "percent": 90})
                _emit_spatial_telemetry("uploading_vaultdata", active=True, total_items=total_candidates, current_file=img_name, file_pct=90.0, sub_step=3)

                try:
                    out_file.write_bytes(blob)
                    active_dst = PROVIDERS.get(str(eff_target.get("provider") or "").lower(), eff_dst)
                    vd_dir_key = f"{scope_key}:{img_sub_dir}/VAULTDATA"
                    creds = eff_target.get("credentials") or {}

                    async def _do_upload_once() -> None:
                        # Serialize ONLY the first upload into a new VAULTDATA folder so parallel workers
                        # never create duplicate `VAULTDATA` directories on Drive/PikPak/TeraBox.
                        if vd_dir_key not in vd_dir_ready:
                            dir_lock = vd_dir_locks.setdefault(vd_dir_key, asyncio.Lock())
                            async with dir_lock:
                                if vd_dir_key not in vd_dir_ready:
                                    await active_dst.upload_file(creds, out_file, upload_ref, job)
                                    vd_dir_ready.add(vd_dir_key)
                                    return
                        await active_dst.upload_file(creds, out_file, upload_ref, job)

                    max_upload_retries = 2
                    for ul_attempt in range(max_upload_retries + 1):
                        try:
                            await _do_upload_once()
                            break
                        except JobCancelled:
                            raise
                        except Exception as ul_exc:
                            if ul_attempt >= max_upload_retries or not _is_retryable_upload_exc(ul_exc):
                                raise
                            is_rl = isinstance(ul_exc, ProviderFailure) and ul_exc.code == "PROVIDER_RATE_LIMITED"
                            wait_s = (4.0 if is_rl else 1.5) * (ul_attempt + 1)
                            job.log(f"[{idx}/{total_candidates}] [RETRY {ul_attempt + 1}/{max_upload_retries}] {img_name} | Thử lại upload sau {wait_s:.0f}s")
                            await sleep_cancellable(wait_s, job)

                    cur_opts = _live_options(job, options)
                    checker.record_uploaded(vd_rel_path, cur_opts, size=len(blob), already_prefixed=True)
                    job.files_uploaded += 1
                    created_3d_count += 1
                    total_splats_sum += num_splats
                    total_vbsplat_bytes += len(blob)

                    mb_size = len(blob) / (1024.0 * 1024.0)
                    rel_display = f"{img_sub_dir}/{img_name}".lstrip("/") if img_sub_dir else img_name
                    if exp_folder_name:
                        rel_display = f"{exp_folder_name}/{rel_display}".lstrip("/")

                    job.optimized_files.append({
                        "name": rel_display,
                        "source_name": rel_display,
                        "output_name": f"VAULTDATA/{comp_name}",
                        "original_size": up_pkt["orig_sz"],
                        "optimized_size": len(blob),
                        "mode": "spatial3d",
                        "splats": num_splats,
                        "infer_ms": infer_ms,
                        "quality": up_pkt["quality"],
                        "status": "VAULTDATA",
                    })

                    up_pkt["item_tracker"]["remaining"] -= 1
                    if up_pkt["item_tracker"]["remaining"] <= 0:
                        done_items_count += 1
                        _finish_items(job, source, [up_pkt["item"]])
                        if bf_entry is not None:
                            bf_entry.update({
                                "status": "done",
                                "outputName": f"VAULTDATA/{comp_name}",
                                "outputSizeBytes": len(blob),
                                "splats": num_splats,
                                "inferMs": round(infer_ms),
                                "percent": 100,
                            })

                    prog = _update_overall_progress()
                    stat_parts: list[str] = []
                    if num_splats > 0:
                        stat_parts.append(f"{num_splats:,} splats")
                    elif meta.get("frames"):
                        stat_parts.append(f"{int(meta['frames'])} frames")
                    stat_parts.append(f"{mb_size:.2f} MB")
                    dur_txt = _format_duration_s(infer_ms)
                    if dur_txt:
                        stat_parts.append(dur_txt)
                    job.log(f"[{done_items_count}/{total_candidates}] DONE  {img_name} | " + " | ".join(stat_parts))
                    _emit_spatial_telemetry("uploading_vaultdata", active=True, total_items=total_candidates, current_file=img_name, file_pct=100.0, overall_pct=prog, sub_step=3)
                except JobCancelled as exc:
                    fatal_errors.append(exc)
                    return
                except Exception as exc:
                    job.files_failed += 1
                    job.files_skipped += 1
                    up_pkt["item_tracker"]["remaining"] -= 1
                    if up_pkt["item_tracker"]["remaining"] <= 0:
                        done_items_count += 1
                        if bf_entry is not None:
                            bf_entry.update({"status": "skipped", "skipReason": str(exc), "percent": 100})
                        job.log(f"[{idx}/{total_candidates}] [ERROR] {img_name} | Lỗi upload VAULTDATA: {exc}")
                        _mark_item_skipped(job, source, up_pkt["item"], str(exc), log_skip=False)
                        _update_overall_progress()
                finally:
                    active_ul_count = max(0, active_ul_count - 1)
                    out_file.unlink(missing_ok=True)
                    del blob

        # Orchestrate all 3 stages concurrently!
        dl_tasks = [asyncio.create_task(_download_worker(i)) for i in range(PREFETCH_DOWNLOAD_CONCURRENCY)]
        infer_task = asyncio.create_task(_infer_worker())
        ul_tasks = [asyncio.create_task(_upload_worker(i)) for i in range(UPLOAD_VAULTDATA_CONCURRENCY)]

        await asyncio.gather(*dl_tasks)
        await decoded_queue.put(None)
        await infer_task
        for _ in range(UPLOAD_VAULTDATA_CONCURRENCY):
            await upload_queue.put(None)
        await asyncio.gather(*ul_tasks)

        if fatal_errors:
            raise fatal_errors[0]

        if expanded_folders:
            _finish_items(job, source, expanded_folders)

        _set_job_prog_attr("download", 100.0)
        _set_job_prog_attr("optimize", 100.0)
        _set_job_prog_attr("upload", 100.0)
        _emit_spatial_telemetry("completed", active=False, total_items=total_candidates, file_pct=100.0, overall_pct=100.0, sub_step=4)
    finally:
        pack_executor.shutdown(wait=False)
        # Clean all temporary directories & immediately release GPU VRAM!
        shutil.rmtree(work_root, ignore_errors=True)
        for d_key in ("input", "output", "work"):
            d_path = dirs.get(d_key)
            if isinstance(d_path, Path) and d_path.exists():
                shutil.rmtree(d_path, ignore_errors=True)
                d_path.mkdir(parents=True, exist_ok=True)
        offload_sharp_from_vram()
        offload_world_diffusion_from_vram()
        offload_video_depth_from_vram()
