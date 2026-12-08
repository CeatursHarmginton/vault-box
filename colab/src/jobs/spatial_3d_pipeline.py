from __future__ import annotations

import asyncio
import hashlib
import posixpath
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import httpx

from ..ai_spatial_sharp import (
    VBSPLAT_COMPANION_SLOT,
    VIDEO_DEPTH_COMPANION_SLOT,
    decode_image_for_sharp,
    ensure_sharp_installed,
    generate_vbsplat_from_image_path,
    generate_video_depth_mp4_from_path,
    get_spatial_3d_status,
    is_sharp_installed,
    offload_sharp_from_vram,
    offload_video_depth_from_vram,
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


def _vd_pool_norm_parent(prov: str, parent_id: Any) -> str:
    raw = str(parent_id or "").strip()
    if prov == "terabox":
        if not raw or raw == "/":
            return "/"
        return posixpath.normpath("/" + raw.replace("\\", "/").lstrip("/"))
    if prov == "drive":
        clean = raw[3:] if raw.startswith("id:") else raw
        return clean or "root"
    return raw


def _vd_pool_item_identity(
    item: dict[str, Any],
    source: dict[str, Any],
    eff_target: dict[str, Any],
    target_folder_obj: dict[str, Any],
    item_name: str,
) -> dict[str, str]:
    prov = str(item.get("_source_provider") or eff_target.get("provider") or source.get("provider") or "").strip().lower()
    acct = str(item.get("_source_account_id") or eff_target.get("accountId") or eff_target.get("account_id") or source.get("accountId") or source.get("account_id") or "").strip()
    raw_parent = item.get("real_parent_id") or item.get("parent_id") or target_folder_obj.get("path") or target_folder_obj.get("id") or ""
    norm_parent = _vd_pool_norm_parent(prov, raw_parent)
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

    slot = VIDEO_DEPTH_COMPANION_SLOT if _is_supported_spatial_video(clean_name) else VBSPLAT_COMPANION_SLOT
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


def _should_route_item_to_pool(vd_pool_cfg: dict[str, Any], prov: str, acct: str) -> bool:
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
        return True
    return bool(vd_pool_cfg.get("use_pool"))


def _is_pool_quota_exc(exc: BaseException) -> bool:
    msg = str(exc or "").lower()
    return any(tok in msg for tok in ("quota", "insufficient", "storage", "full", "507", "space", "exceeded", "readonly", "read-only"))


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
    engine = "sharp"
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

    def _pick_primary_active_entry() -> dict[str, Any] | None:
        active_entries = [bf for bf in batch_files_state if str(bf.get("status") or "").lower() == "active"]
        if not active_entries:
            return None
        for phase_prio in ("spatial3d", "upload", "download"):
            for bf in active_entries:
                if bf.get("activePhase") == phase_prio:
                    return bf
        return active_entries[0]

    def _snapshot_files_for_telemetry() -> list[dict[str, Any]]:
        if len(batch_files_state) <= 160:
            return [dict(bf) for bf in batch_files_state]
        active = [dict(bf) for bf in batch_files_state if bf.get("status") == "active"]
        pending = [dict(bf) for bf in batch_files_state if bf.get("status") == "pending"][:60]
        finished = [dict(bf) for bf in batch_files_state if bf.get("status") in {"done", "skipped"}]
        keep_done = max(20, 160 - len(active) - len(pending))
        merged = finished[-keep_done:] + active + pending
        merged.sort(key=lambda x: int(x.get("index") or 0))
        return merged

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

        primary = _pick_primary_active_entry() if active else None
        eff_phase = phase
        eff_sub_step = sub_step
        eff_cur_file = current_file or latest_active_name
        eff_file_pct = float(file_pct)
        eff_spatial_pct = 0.0
        eff_media_kind = "image"
        eff_sub_stage = ""
        eff_stage_lbl = ""
        eff_frames_done = 0
        eff_frames_total = 0
        eff_fps = 0.0
        eff_file_eta = 0.0
        eff_infer_elapsed = 0.0
        eff_step_idx = 0
        eff_step_tot = 0
        eff_model_name = ""
        eff_cur_idx = min(max(1, total_items), finished + 1) if active else total_items

        if primary is not None:
            p_phase = str(primary.get("activePhase") or "")
            if p_phase == "spatial3d":
                eff_phase = "predicting_3d"
                eff_sub_step = 2
            elif p_phase == "upload":
                eff_phase = "uploading_vaultdata"
                eff_sub_step = 3
            elif p_phase == "download":
                eff_phase = "downloading_photo"
                eff_sub_step = 1
            eff_cur_file = str(primary.get("name") or eff_cur_file)
            eff_file_pct = float(primary.get("percent") or eff_file_pct)
            eff_spatial_pct = float(primary.get("spatialPercent") or 0.0)
            eff_media_kind = str(primary.get("mediaKind") or "image")
            eff_sub_stage = str(primary.get("subStage") or "")
            eff_stage_lbl = str(primary.get("stage") or "")
            eff_frames_done = int(primary.get("framesDone") or 0)
            eff_frames_total = int(primary.get("framesTotal") or 0)
            eff_fps = float(primary.get("fps") or 0.0)
            eff_file_eta = float(primary.get("etaSeconds") or 0.0)
            eff_infer_elapsed = float(primary.get("inferElapsedSec") or 0.0)
            eff_step_idx = int(primary.get("stepIndex") or 0)
            eff_step_tot = int(primary.get("stepTotal") or 0)
            eff_model_name = str(primary.get("modelName") or "")
            eff_cur_idx = int(primary.get("index") or eff_cur_idx)

        if overall_pct is not None:
            calc_overall = overall_pct
        elif total_items > 0 and batch_files_state:
            pct_sum = sum(
                100.0 if bf.get("status") in {"done", "skipped"} else min(99.0, max(0.0, float(bf.get("percent") or 0.0)))
                for bf in batch_files_state
            )
            calc_overall = pct_sum / max(1, total_items)
        else:
            calc_overall = (finished / max(1, total_items)) * 100.0 if total_items > 0 else 0.0

        job.set_upscale_progress(
            {
                "taskMode": "spatial3d",
                "active": active,
                "phase": eff_phase,
                "subStep": eff_sub_step,
                "subStage": eff_sub_stage,
                "stageLabel": eff_stage_lbl,
                "mediaKind": eff_media_kind,
                "quality": quality,
                "engine": engine,
                "focalMode": focal_mode,
                "modelName": eff_model_name,
                "hasGpu": bool(hw_st.get("hasGpu")),
                "gpuName": str(hw_st.get("gpuName") or ""),
                "vramTotalGb": float(hw_st.get("vramGb") or 0.0),
                "cpuCores": int(hw_st.get("cpuCores") or 2),
                "device": "cuda" if hw_st.get("hasGpu") else "cpu",
                "totalItems": total_items,
                "completedItems": created_3d_count,
                "skippedItems": int(job.files_skipped),
                "failedItems": int(job.files_failed),
                "currentIndex": eff_cur_idx,
                "currentFile": eff_cur_file,
                "filePercent": round(eff_file_pct, 1),
                "spatialPercent": round(eff_spatial_pct, 1),
                "overallPercent": round(min(100.0, max(0.0, calc_overall)), 1),
                "framesDone": eff_frames_done,
                "framesTotal": eff_frames_total,
                "fps": round(eff_fps, 2),
                "fileEtaSeconds": eff_file_eta,
                "inferElapsedSec": round(eff_infer_elapsed, 1),
                "stepIndex": eff_step_idx,
                "stepTotal": eff_step_tot,
                "lastSplats": int(latest_splats),
                "totalSplats": int(total_splats_sum),
                "totalVbsplatBytes": int(total_vbsplat_bytes),
                "lastInferMs": round(latest_infer_ms, 1),
                "avgInferMs": avg_ms,
                "etaSeconds": eta_sec,
                "activeDownloads": active_dl_count,
                "activeInfer": active_infer_count,
                "activeUploads": active_ul_count,
                "heartbeatAt": round(time.time(), 2),
                "files": _snapshot_files_for_telemetry(),
            },
            merge=False,
        )

    work_root = dirs["work"] / "spatial3d"
    work_root.mkdir(parents=True, exist_ok=True)
    pack_executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vbsplat-pack")

    try:
        _emit_spatial_telemetry("scanning_folders", active=True, overall_pct=2.0)

        # Warm up Apple ML-SHARP in parallel with folder scanning!
        sharp_warmup_task: asyncio.Task[Any] | None = None
        if not is_sharp_installed():
            job.set(status="running", step="optimizing")
            _emit_spatial_telemetry("installing_sharp", active=True, overall_pct=4.0)
            job.log("[Spatial-3D] Đang cài đặt & khởi tạo Apple ML-SHARP song song với bước quét thư mục...")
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
            c_name = _item_name(cand)
            batch_files_state.append({
                "index": idx_pre,
                "name": c_name,
                "mediaKind": "video" if _is_supported_spatial_video(c_name) else "image",
                "status": "pending",
                "percent": 0,
                "spatialPercent": 0,
                "stage": "Đang chờ xử lý",
                "subStage": "queued",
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

                    vd_pool_cfg = cur_opts.get("_vd_pool") or {}
                    pool_ident = _vd_pool_item_identity(item, source, eff_target, target_folder_obj, item_name_str)
                    existing_pool_keys = set(vd_pool_cfg.get("existing_keys") or [])
                    pool_hit = (
                        bool(vd_pool_cfg.get("enabled"))
                        and (
                            f"{pool_ident['acct']}|{pool_ident['stable_id']}|{pool_ident['slot']}" in existing_pool_keys
                            or (
                                bool(pool_ident["fallback_path"])
                                and f"{pool_ident['acct']}|path:{pool_ident['fallback_path']}|{pool_ident['slot']}" in existing_pool_keys
                            )
                        )
                    )

                    if skip_existing and not _is_archive_item(item):
                        already_there = pool_hit
                        if not already_there:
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
                    is_vid_item = _is_supported_spatial_video(item_name_str)
                    if bf_entry is not None:
                        bf_entry.update({
                            "status": "active",
                            "activePhase": "download",
                            "mediaKind": "video" if is_vid_item else "image",
                            "stage": "Đang tải tệp gốc...",
                            "subStage": "downloading",
                            "percent": 6,
                            "spatialPercent": 0,
                        })
                    job.set(status="running", step="optimizing", current_file=item_name_str)
                    _emit_spatial_telemetry("downloading_photo", active=True, total_items=total_candidates, current_file=item_name_str, file_pct=6.0, sub_step=1)

                    try:
                        item_prov = str(item.get("provider") or source.get("provider") or "").lower()
                        item_src = PROVIDERS.get(item_prov, src)
                        item_creds = item.get("credentials") or source.get("credentials") or {}
                        dl_dest = item_in_dir / safe_name(item_name_str)

                        async def _watch_dl_bytes() -> None:
                            last_pct_sent = -1.0
                            while True:
                                await asyncio.sleep(0.45)
                                if bf_entry is None:
                                    continue
                                af = job.active_files.get(item_name_str) or job.active_files.get(item_k) or {}
                                b_done = int(af.get("bytes_done") or 0)
                                b_tot = int(af.get("size") or item.get("size") or 0)
                                if b_tot > 0 and b_done > 0:
                                    ratio = min(1.0, b_done / float(b_tot))
                                    dl_pct = round(6.0 + ratio * 28.0, 1)
                                    if abs(dl_pct - last_pct_sent) >= 1.0:
                                        last_pct_sent = dl_pct
                                        mb_d = b_done / (1024.0 * 1024.0)
                                        mb_t = b_tot / (1024.0 * 1024.0)
                                        bf_entry.update({
                                            "bytesDone": b_done,
                                            "bytesTotal": b_tot,
                                            "stage": f"Đang tải tệp ({mb_d:.1f}/{mb_t:.1f} MB)",
                                            "percent": dl_pct,
                                        })
                                        _emit_spatial_telemetry("downloading_photo", active=True, total_items=total_candidates)

                        dl_watch_task = asyncio.create_task(_watch_dl_bytes())
                        try:
                            await download_with_retry(
                                lambda: item_src.download_file(item_creds, item, dl_dest, job),
                                progress=job,
                                label=item_name_str,
                            )
                        finally:
                            dl_watch_task.cancel()
                            try:
                                await dl_watch_task
                            except asyncio.CancelledError:
                                pass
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
                                    bf_entry.update({
                                        "status": "active",
                                        "activePhase": "queued_3d",
                                        "mediaKind": "video",
                                        "stage": "Đã tải Video, chờ GPU dựng 3D",
                                        "subStage": "queued_3d",
                                        "percent": 36,
                                        "spatialPercent": 0,
                                    })
                                _emit_spatial_telemetry("downloading_photo", active=True, total_items=total_candidates)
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
                                if bf_entry is not None:
                                    bf_entry.update({
                                        "status": "active",
                                        "activePhase": "download",
                                        "stage": "Đang giải mã & chuẩn bị ảnh...",
                                        "subStage": "decoding_image",
                                        "percent": 34,
                                    })
                                img_rgb, f_px, f_35mm = await asyncio.to_thread(
                                    decode_image_for_sharp,
                                    img_path,
                                    cur_focal,
                                )
                                img_path.unlink(missing_ok=True)
                                if bf_entry is not None:
                                    bf_entry.update({
                                        "status": "active",
                                        "activePhase": "queued_3d",
                                        "mediaKind": "image",
                                        "stage": "Đã nạp RAM, chờ GPU dựng 3D",
                                        "subStage": "queued_3d",
                                        "percent": 36,
                                        "spatialPercent": 0,
                                    })
                                _emit_spatial_telemetry("downloading_photo", active=True, total_items=total_candidates)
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

            def _make_infer_progress_bridge(bf_target: dict[str, Any] | None, t_start: float) -> Callable[[dict[str, Any]], None]:
                state_lock = {"last_emit": 0.0, "last_sub": ""}

                def _apply_and_emit(info: dict[str, Any]) -> None:
                    if bf_target is not None and bf_target.get("status") == "active":
                        ratio = float(info.get("inferRatio") or 0.0)
                        ratio = max(0.0, min(1.0, ratio))
                        sp_pct = round(max(float(bf_target.get("spatialPercent") or 0.0), ratio * 100.0), 1)
                        file_pct = round(max(float(bf_target.get("percent") or 38.0), 38.0 + ratio * 50.0), 1)
                        upd: dict[str, Any] = {
                            "percent": min(88.0, file_pct),
                            "spatialPercent": min(100.0, sp_pct),
                            "inferElapsedSec": round(max(0.0, time.monotonic() - t_start), 1),
                        }
                        if info.get("stage"):
                            upd["stage"] = str(info["stage"])
                        if info.get("subStage"):
                            upd["subStage"] = str(info["subStage"])
                        if "framesDone" in info:
                            upd["framesDone"] = int(info["framesDone"] or 0)
                        if "framesTotal" in info:
                            upd["framesTotal"] = int(info["framesTotal"] or 0)
                        if "fps" in info:
                            upd["fps"] = float(info["fps"] or 0.0)
                        if "etaSeconds" in info:
                            upd["etaSeconds"] = float(info["etaSeconds"] or 0.0)
                        if "stepIndex" in info:
                            upd["stepIndex"] = int(info["stepIndex"] or 0)
                        if "stepTotal" in info:
                            upd["stepTotal"] = int(info["stepTotal"] or 0)
                        if info.get("modelName"):
                            upd["modelName"] = str(info["modelName"])
                        if info.get("splats"):
                            upd["splats"] = int(info["splats"])
                        bf_target.update(upd)
                    _emit_spatial_telemetry("predicting_3d", active=True, total_items=total_candidates)

                def _cb(info: dict[str, Any]) -> None:
                    now_m = time.monotonic()
                    sub_s = str(info.get("subStage") or "")
                    should_emit = (sub_s != state_lock["last_sub"]) or ((now_m - state_lock["last_emit"]) >= 0.32) or float(info.get("inferRatio") or 0.0) >= 0.99
                    if not should_emit:
                        return
                    state_lock["last_emit"] = now_m
                    state_lock["last_sub"] = sub_s
                    try:
                        loop.call_soon_threadsafe(_apply_and_emit, dict(info))
                    except RuntimeError:
                        pass

                return _cb

            async def _pack_and_enqueue_upload(pkt: dict[str, Any], raw_pred: dict[str, Any], cur_q: str, t_start: float) -> None:
                bf_t = pkt.get("bf_entry")
                if bf_t is not None and bf_t.get("status") == "active":
                    bf_t.update({
                        "activePhase": "packing",
                        "stage": "Đang lượng tử hóa & nén .vbsplat...",
                        "subStage": "packing_vbsplat",
                        "percent": max(float(bf_t.get("percent") or 78.0), 82.0),
                        "spatialPercent": max(float(bf_t.get("spatialPercent") or 85.0), 88.0),
                    })
                try:
                    blob, meta = await loop.run_in_executor(pack_executor, pack_raw_splats_result, raw_pred, cur_q)
                    raw_pred.clear()
                    if bf_t is not None and bf_t.get("status") == "active":
                        bf_t.update({
                            "percent": 88.0,
                            "spatialPercent": 100.0,
                            "splats": int(meta.get("numSplats") or 0),
                            "inferElapsedSec": round(max(0.0, time.monotonic() - t_start), 1),
                        })
                    await upload_queue.put({**pkt, "blob": blob, "meta": meta, "quality": cur_q})
                except Exception as exc:
                    nonlocal done_items_count
                    job.files_failed += 1
                    job.files_skipped += 1
                    pkt["item_tracker"]["remaining"] -= 1
                    if pkt["item_tracker"]["remaining"] <= 0:
                        done_items_count += 1
                        if pkt["bf_entry"] is not None:
                            pkt["bf_entry"].update({"status": "skipped", "activePhase": "done", "skipReason": str(exc), "percent": 100})
                        _mark_item_skipped(job, source, pkt["item"], str(exc))
                        _update_overall_progress()

            while not fatal_errors:
                pkt = await decoded_queue.get()
                if pkt is None:
                    break
                job.check_cancelled()
                cur_opts = _live_options(job, options)
                cur_q = str(cur_opts.get("spatial_quality") or quality or "balanced").strip().lower()

                active_infer_count += 1
                latest_active_name = pkt["img_name"]
                is_vid_pkt = pkt.get("media_kind") == "video"
                bf_ent = pkt["bf_entry"]
                t_infer_start = time.monotonic()
                if bf_ent is not None:
                    stage_lbl = (
                        "Đang khởi chạy dựng Video 3D (LDV 2-Lớp)..."
                        if is_vid_pkt
                        else "Đang khởi chạy Apple ML-SHARP 3D..."
                    )
                    bf_ent.update({
                        "status": "active",
                        "activePhase": "spatial3d",
                        "mediaKind": "video" if is_vid_pkt else "image",
                        "stage": stage_lbl,
                        "subStage": "starting_3d",
                        "percent": 38.0,
                        "spatialPercent": 2.0,
                        "framesDone": 0,
                        "framesTotal": 0,
                        "fps": 0.0,
                        "etaSeconds": 0.0,
                        "inferElapsedSec": 0.0,
                    })
                job.set(status="running", step="optimizing", current_file=pkt["img_name"])
                _emit_spatial_telemetry("predicting_3d", active=True, total_items=total_candidates, current_file=pkt["img_name"], file_pct=38.0, sub_step=2)

                infer_cb = _make_infer_progress_bridge(bf_ent, t_infer_start)

                async def _infer_heartbeat() -> None:
                    while True:
                        await asyncio.sleep(5.0)
                        if bf_ent is not None and bf_ent.get("status") == "active" and bf_ent.get("activePhase") == "spatial3d":
                            bf_ent["inferElapsedSec"] = round(max(0.0, time.monotonic() - t_infer_start), 1)
                            _emit_spatial_telemetry("predicting_3d", active=True, total_items=total_candidates)

                hb_task = asyncio.create_task(_infer_heartbeat())
                try:
                    if is_vid_pkt:
                        vid_path: Path = pkt.pop("video_path")
                        out_depth_mp4 = work_root / f"out_depth_{pkt['idx']}_{safe_name(pkt['img_name'])}.mp4"
                        try:
                            meta = await asyncio.to_thread(
                                generate_video_depth_mp4_from_path,
                                vid_path,
                                out_depth_mp4,
                                progress_cb=infer_cb,
                            )
                            blob = out_depth_mp4.read_bytes()
                        finally:
                            vid_path.unlink(missing_ok=True)
                            out_depth_mp4.unlink(missing_ok=True)
                        latest_infer_ms = float(meta.get("inferMs") or 0.0)
                        if latest_infer_ms > 0:
                            infer_times_ms.append(latest_infer_ms)
                        if bf_ent is not None and bf_ent.get("status") == "active":
                            tot_vf = int(meta.get("frames") or bf_ent.get("framesDone") or 0)
                            bf_ent.update({
                                "percent": 88.0,
                                "spatialPercent": 100.0,
                                "framesDone": tot_vf,
                                "framesTotal": tot_vf,
                                "etaSeconds": 0.0,
                                "inferElapsedSec": round(max(0.0, time.monotonic() - t_infer_start), 1),
                            })
                        await upload_queue.put({**pkt, "blob": blob, "meta": meta, "quality": "video_depth"})
                    else:
                        img_rgb = pkt.pop("img_rgb")
                        raw_pred = await asyncio.to_thread(
                            predict_raw_splats_from_rgb,
                            img_rgb,
                            pkt["f_px"],
                            pkt["f_35mm"],
                            progress_cb=infer_cb,
                        )
                        del img_rgb
                        latest_infer_ms = float(raw_pred.get("infer_ms") or 0.0)
                        if latest_infer_ms > 0:
                            infer_times_ms.append(latest_infer_ms)

                        if bf_ent is not None:
                            bf_ent.update({
                                "status": "active",
                                "activePhase": "packing",
                                "stage": "Đang đóng gói .vbsplat",
                                "subStage": "packing_vbsplat",
                                "percent": 80.0,
                                "spatialPercent": 85.0,
                            })
                            _emit_spatial_telemetry("predicting_3d", active=True, total_items=total_candidates)

                        # Offload gzip compression to CPU thread pool so GPU immediately starts NEXT image!
                        t_pack = asyncio.create_task(_pack_and_enqueue_upload(pkt, raw_pred, cur_q, t_infer_start))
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
                            pkt["bf_entry"].update({"status": "skipped", "activePhase": "done", "skipReason": str(exc), "percent": 100})
                        job.log(f"[{pkt['idx']}/{total_candidates}] [ERROR] {pkt['img_name']} | Lỗi dựng 3D: {exc}")
                        _mark_item_skipped(job, source, pkt["item"], str(exc), log_skip=False)
                        _update_overall_progress()
                finally:
                    hb_task.cancel()
                    try:
                        await hb_task
                    except asyncio.CancelledError:
                        pass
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
                num_frames = int(meta.get("frames") or 0)
                infer_ms = float(meta.get("inferMs") or 0.0)
                latest_splats = num_splats
                if bf_entry is not None:
                    bf_entry.update({
                        "status": "active",
                        "activePhase": "upload",
                        "stage": "Đang đồng bộ VAULTDATA...",
                        "subStage": "uploading_vaultdata",
                        "percent": 90.0,
                        "spatialPercent": 100.0,
                    })
                _emit_spatial_telemetry("uploading_vaultdata", active=True, total_items=total_candidates, current_file=img_name, file_pct=90.0, sub_step=3)

                try:
                    out_file.write_bytes(blob)
                    cur_opts = _live_options(job, options)
                    vd_pool_cfg = cur_opts.get("_vd_pool") or {}
                    pool_ident = _vd_pool_item_identity(up_pkt["item"], source, eff_target, target_folder_obj, img_name)
                    use_drive_pool = _should_route_item_to_pool(vd_pool_cfg, pool_ident["prov"], pool_ident["acct"])

                    active_dst = PROVIDERS.get(str(eff_target.get("provider") or "").lower(), eff_dst)
                    vd_dir_key = f"{scope_key}:{img_sub_dir}/VAULTDATA"
                    creds = eff_target.get("credentials") or {}
                    uploaded_to_pool = False
                    pool_up_res: dict[str, Any] = {}

                    async def _do_upload_to_pool() -> dict[str, Any]:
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
                                    res = await drive_prov.upload_file(p_creds, out_file, p_ref, job)
                                    vd_dir_ready.add(p_dir_key)
                                    return res if isinstance(res, dict) else {}
                        res = await drive_prov.upload_file(p_creds, out_file, p_ref, job)
                        return res if isinstance(res, dict) else {}

                    async def _do_upload_once() -> None:
                        nonlocal uploaded_to_pool, pool_up_res
                        if use_drive_pool:
                            pool_up_res = await _do_upload_to_pool()
                            uploaded_to_pool = True
                            return
                        # Serialize ONLY the first upload into a new VAULTDATA folder so parallel workers
                        # never create duplicate `VAULTDATA` directories on Drive/PikPak/TeraBox.
                        try:
                            if vd_dir_key not in vd_dir_ready:
                                dir_lock = vd_dir_locks.setdefault(vd_dir_key, asyncio.Lock())
                                async with dir_lock:
                                    if vd_dir_key not in vd_dir_ready:
                                        await active_dst.upload_file(creds, out_file, upload_ref, job)
                                        vd_dir_ready.add(vd_dir_key)
                                        return
                            await active_dst.upload_file(creds, out_file, upload_ref, job)
                        except Exception as origin_exc:
                            if vd_pool_cfg.get("enabled") and vd_pool_cfg.get("credentials") and _is_pool_quota_exc(origin_exc):
                                job.log(f"[{idx}/{total_candidates}] [POOL-FALLBACK] {img_name} | Tài khoản gốc đầy/chỉ đọc, chuyển sang Drive Pool")
                                pool_up_res = await _do_upload_to_pool()
                                uploaded_to_pool = True
                                return
                            raise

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

                    if not uploaded_to_pool:
                        checker.record_uploaded(vd_rel_path, cur_opts, size=len(blob), already_prefixed=True)
                    job.files_uploaded += 1
                    created_3d_count += 1
                    total_splats_sum += num_splats
                    total_vbsplat_bytes += len(blob)

                    mb_size = len(blob) / (1024.0 * 1024.0)
                    rel_display = f"{img_sub_dir}/{img_name}".lstrip("/") if img_sub_dir else img_name
                    if exp_folder_name:
                        rel_display = f"{exp_folder_name}/{rel_display}".lstrip("/")

                    opt_entry: dict[str, Any] = {
                        "name": rel_display,
                        "source_name": rel_display,
                        "output_name": f"DrivePool/{pool_ident['shard']}/{pool_ident['pool_filename']}" if uploaded_to_pool else f"VAULTDATA/{comp_name}",
                        "original_size": up_pkt["orig_sz"],
                        "optimized_size": len(blob),
                        "mode": "spatial3d",
                        "splats": num_splats,
                        "infer_ms": infer_ms,
                        "quality": up_pkt["quality"],
                        "status": "DrivePool" if uploaded_to_pool else "VAULTDATA",
                    }
                    if uploaded_to_pool:
                        raw_pfid = str(pool_up_res.get("id") or "")
                        clean_pfid = raw_pfid[3:] if raw_pfid.startswith("id:") else raw_pfid
                        p_parents = pool_up_res.get("parents") or []
                        p_folder = str(p_parents[0]) if isinstance(p_parents, list) and p_parents else str(vd_pool_cfg.get("shards_folder_id") or "")
                        opt_entry["storage_location"] = "pool"
                        opt_entry["pool_record"] = {
                            "src_provider": pool_ident["prov"],
                            "src_account_id": pool_ident["acct"],
                            "src_stable_id": pool_ident["stable_id"],
                            "src_fallback_path": pool_ident["fallback_path"],
                            "src_parent_id": pool_ident["parent_id"],
                            "src_filename": pool_ident["filename"],
                            "slot": pool_ident["slot"],
                            "category": "spatial3d",
                            "mime_type": "video/mp4" if pool_ident["slot"] == VIDEO_DEPTH_COMPANION_SLOT else "application/octet-stream",
                            "sha1": hashlib.sha1(blob).hexdigest(),
                            "key_hash": pool_ident["key_hash"],
                            "pool_account_id": str(vd_pool_cfg.get("pool_account_id") or ""),
                            "pool_folder_id": p_folder,
                            "pool_file_id": clean_pfid,
                            "pool_filename": pool_ident["pool_filename"],
                            "size_bytes": len(blob),
                        }
                    job.optimized_files.append(opt_entry)

                    up_pkt["item_tracker"]["remaining"] -= 1
                    if up_pkt["item_tracker"]["remaining"] <= 0:
                        done_items_count += 1
                        _finish_items(job, source, [up_pkt["item"]])
                        if bf_entry is not None:
                            bf_entry.update({
                                "status": "done",
                                "activePhase": "done",
                                "subStage": "completed",
                                "stage": "Đã lưu vào Drive Pool" if uploaded_to_pool else "Đã lưu vào VAULTDATA",
                                "outputName": opt_entry["output_name"],
                                "outputSizeBytes": len(blob),
                                "splats": num_splats,
                                "frames": num_frames,
                                "inferMs": round(infer_ms),
                                "spatialPercent": 100.0,
                                "percent": 100.0,
                            })

                    prog = _update_overall_progress()
                    stat_parts: list[str] = []
                    if num_splats > 0:
                        stat_parts.append(f"{num_splats:,} splats")
                    elif num_frames > 0:
                        stat_parts.append(f"{num_frames} frames")
                    stat_parts.append(f"{mb_size:.2f} MB")
                    dur_txt = _format_duration_s(infer_ms)
                    if dur_txt:
                        stat_parts.append(dur_txt)
                    job.log(f"[{done_items_count}/{total_candidates}] DONE  {img_name} | " + " | ".join(stat_parts))
                    _emit_spatial_telemetry("uploading_vaultdata", active=True, total_items=total_candidates, current_file=img_name, file_pct=100.0, sub_step=3)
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
                            bf_entry.update({"status": "skipped", "activePhase": "done", "skipReason": str(exc), "percent": 100})
                        job.log(f"[{idx}/{total_candidates}] [ERROR] {img_name} | Lỗi upload VAULTDATA: {exc}")
                        _mark_item_skipped(job, source, up_pkt["item"], str(exc), log_skip=False)
                        _update_overall_progress()
                        _emit_spatial_telemetry("uploading_vaultdata", active=True, total_items=total_candidates)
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
        offload_video_depth_from_vram()
