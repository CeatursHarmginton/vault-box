from __future__ import annotations

import asyncio
import base64
import json
import shutil
import time
from pathlib import Path
from typing import Any

from ..ai_autotag import (
    AUTOTAG_COMPANION_SLOT,
    AUTOTAG_FEATURE_VERSIONS,
    AUTOTAG_PREVIEW_CLIP_SLOT,
    AUTOTAG_SHEET_SLOT,
    AUTOTAG_STORYBOARD_SLOT,
    CorruptVideoError,
    analyze_video_autotag_sync,
    cut_highlights_ffmpeg_sync,
    ensure_autotag_installed,
    get_autotag_status,
    inspect_autotag_completeness,
    merge_autotag_payloads,
)
from ..providers import PROVIDERS
from ..providers.base import ProviderFailure, download_with_retry, is_skippable_download_failure, safe_name
from ..utils.media_converter import is_file_filter_enabled, should_download_file_item
from .progress import JobCancelled, JobState
from .vd_pool_utils import (
    make_scoped_companion_filename,
    should_route_item_to_pool,
    upload_companion_with_pool,
    vd_pool_item_identity,
)

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v", ".ts", ".flv", ".wmv"}


def _is_vaultdata_rel(path_str: str) -> bool:
    parts = [p.strip().upper() for p in str(path_str or "").replace("\\", "/").split("/") if p.strip()]
    return "VAULTDATA" in parts


def _is_supported_video(name: str, item: dict[str, Any] | None = None) -> bool:
    if isinstance(item, dict) and (item.get("is_encrypted") or str(item.get("media_kind") or "").lower() == "video"):
        return True
    lower = str(name or "").lower()
    if lower.endswith(".vbx"):
        return True
    return Path(lower).suffix.lower() in VIDEO_EXTENSIONS


def _opt_bool(opts: dict[str, Any], *keys: str, default: bool = False) -> bool:
    for k in keys:
        if k in opts and opts[k] is not None:
            v = opts[k]
            if isinstance(v, bool):
                return v
            if isinstance(v, (int, float)):
                return bool(v)
            s = str(v).strip().lower()
            if s in {"1", "true", "yes", "on"}:
                return True
            if s in {"0", "false", "no", "off", ""}:
                return False
            return bool(v)
    return default


def _call_analyze_sync(
    video_path: str,
    *,
    preset: str,
    min_highlight_score: float,
    progress_cb: Any,
    include_rating: bool,
    include_tags: bool,
    include_preview: bool,
    include_storyboard: bool,
    include_preview_clip: bool = False,
    include_preview_clip_audio: bool = False,
    existing_segments: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    import inspect

    fn = analyze_video_autotag_sync
    extra_kw: dict[str, Any] = {}
    try:
        sig = inspect.signature(fn)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        params = sig.parameters
        if has_varkw or "include_rating" in params:
            extra_kw["include_rating"] = include_rating
        if has_varkw or "include_tags" in params:
            extra_kw["include_tags"] = include_tags
        if has_varkw or "include_preview" in params:
            extra_kw["include_preview"] = include_preview
        if has_varkw or "include_storyboard" in params:
            extra_kw["include_storyboard"] = include_storyboard
        if has_varkw or "include_preview_clip" in params:
            extra_kw["include_preview_clip"] = include_preview_clip
        if has_varkw or "include_preview_clip_audio" in params:
            extra_kw["include_preview_clip_audio"] = include_preview_clip_audio
        if (has_varkw or "existing_segments" in params) and existing_segments:
            extra_kw["existing_segments"] = existing_segments
    except Exception:
        extra_kw = {
            "include_rating": include_rating,
            "include_tags": include_tags,
            "include_preview": include_preview,
            "include_storyboard": include_storyboard,
            "include_preview_clip": include_preview_clip,
            "existing_segments": existing_segments,
        }
    return fn(
        video_path,
        preset=preset,
        min_highlight_score=min_highlight_score,
        progress_cb=progress_cb,
        **extra_kw,
    )


async def run_autotag_batch_job(
    job: JobState,
    dirs: dict[str, Path],
    source: dict[str, Any],
    target: dict[str, Any],
    options: dict[str, Any],
    src: Any,
    dst: Any,
) -> None:
    """
    Batch CPU Auto-Tag pipeline for Optimize Pool 'autotag' with full live telemetry:
      Stage 0: Expand folders & skip non-video / already-tagged items
      Stage 1: Download video -> run CPU Auto-Tag (NudeNet + Motion + Audio + optional MobileCLIP2)
      Stage 2: Upload `<name>__autotag.json` into VAULTDATA (and optional `_highlights.mp4` if auto-cut enabled)
    """
    from .transfer_job import (
        _TargetFileChecker,
        _ensure_item_parent_resolved,
        _expand_folder_files,
        _finish_items,
        _is_item_already_completed,
        _item_name,
        _item_upload_target,
        _live_options,
        _mark_item_skipped,
        _record_optimized_skip,
    )

    live_opts = _live_options(job, options)
    preset = str(live_opts.get("autotag_preset") or live_opts.get("autotagPreset") or "balanced").strip().lower()
    if preset not in {"fast", "balanced", "detail"}:
        preset = "balanced"
    min_score = float(live_opts.get("autotag_min_score") or live_opts.get("autotagMinScore") or 7.0)
    skip_existing = _opt_bool(live_opts, "autotag_skip_existing", "autotagSkipExisting", default=True) and not _opt_bool(live_opts, "force_reoptimize", "forceReoptimize", default=False)
    include_rating = _opt_bool(live_opts, "autotag_include_rating", "autotagIncludeRating", default=True)
    include_tags = _opt_bool(live_opts, "autotag_include_tags", "autotagIncludeTags", default=True)
    include_preview = _opt_bool(live_opts, "autotag_include_preview", "autotagIncludePreview", default=True)
    include_storyboard = _opt_bool(live_opts, "autotag_include_storyboard", "autotagIncludeStoryboard", default=True)
    include_preview_clip = _opt_bool(live_opts, "autotag_include_preview_clip", "autotagIncludePreviewClip", default=False)
    force_preview_clip = _opt_bool(live_opts, "autotag_force_preview_clip", "autotagForcePreviewClip", default=False) and include_preview_clip
    preview_clip_audio = _opt_bool(live_opts, "autotag_preview_clip_audio", "autotagPreviewClipAudio", default=True) and include_preview_clip
    fill_missing = _opt_bool(live_opts, "autotag_fill_missing", "autotagFillMissing", default=False)
    upgrade_outdated = _opt_bool(live_opts, "autotag_upgrade_outdated", "autotagUpgradeOutdated", default=False)
    if not (include_rating or include_tags or include_preview or include_storyboard or include_preview_clip):
        raise ValueError("Phải chọn ít nhất 1 thành phần AI Metadata (AI Rating, Tags, Preview Frame, Storyboard hoặc Preview Clip).")
    auto_cut = _opt_bool(live_opts, "autotag_auto_cut", "autotagAutoCut", default=False)
    cut_fast_copy = _opt_bool(live_opts, "autotag_fast_copy", "autotagFastCopy", default=True)

    t_pipeline_start = time.monotonic()
    work_root = dirs["work"] / "autotag"
    work_root.mkdir(parents=True, exist_ok=True)

    batch_files_state: list[dict[str, Any]] = []
    infer_times_ms: list[float] = []
    tagged_count = 0
    done_count = 0
    total_segments_sum = 0
    total_highlights_sum = 0
    total_json_bytes = 0
    hw_cores = 2
    hw_has_gpu = False

    def _snapshot_files() -> list[dict[str, Any]]:
        if len(batch_files_state) <= 160:
            return [dict(bf) for bf in batch_files_state]
        active = [dict(bf) for bf in batch_files_state if bf.get("status") == "active"]
        pending = [dict(bf) for bf in batch_files_state if bf.get("status") == "pending"][:60]
        finished = [dict(bf) for bf in batch_files_state if bf.get("status") in {"done", "skipped"}]
        keep_done = max(20, 160 - len(active) - len(pending))
        merged = finished[-keep_done:] + active + pending
        merged.sort(key=lambda x: int(x.get("index") or 0))
        return merged

    def _pick_active_entry() -> dict[str, Any] | None:
        actives = [bf for bf in batch_files_state if str(bf.get("status") or "") == "active"]
        if not actives:
            return None
        for wanted_phase in ("autotag", "upload", "download"):
            hit = next((bf for bf in actives if str(bf.get("activePhase") or "") == wanted_phase), None)
            if hit is not None:
                return hit
        return actives[0]

    def _emit_telemetry(
        phase: str,
        *,
        active: bool = True,
        total_items: int = 0,
        current_file: str = "",
        file_pct: float = 0.0,
        overall_pct: float | None = None,
        sub_step: int = 0,
        stage_label: str = "",
    ) -> None:
        if not hasattr(job, "set_upscale_progress"):
            return
        avg_ms = round(sum(infer_times_ms) / len(infer_times_ms), 1) if infer_times_ms else 0.0
        skipped_cnt = int(job.files_skipped)
        finished = tagged_count + skipped_cnt
        rem_items = max(0, total_items - finished)
        elapsed = max(0.1, time.monotonic() - t_pipeline_start)
        sec_per_item = (elapsed / tagged_count) if tagged_count >= 1 else (avg_ms / 1000.0 if avg_ms > 0 else 0.0)
        batch_eta = round(rem_items * sec_per_item, 1) if (active and sec_per_item > 0 and rem_items > 0) else 0.0

        primary = _pick_active_entry() if active else None
        eff_file = current_file or (str(primary.get("name") or "") if primary else "")
        eff_file_pct = float(primary.get("percent") or file_pct) if primary else float(file_pct)
        eff_stage_lbl = stage_label or (str(primary.get("stage") or "") if primary else "")
        eff_sub_stage = str(primary.get("subStage") or "") if primary else ""
        eff_frames_done = int(primary.get("framesDone") or 0) if primary else 0
        eff_frames_tot = int(primary.get("framesTotal") or 0) if primary else 0
        eff_fps = float(primary.get("fps") or 0.0) if primary else 0.0
        eff_file_eta = float(primary.get("etaSeconds") or 0.0) if primary else 0.0
        eff_cur_idx = int(primary.get("index") or min(max(1, total_items), finished + 1)) if primary else min(max(1, total_items), finished + 1)

        if overall_pct is not None:
            eff_overall = float(overall_pct)
        elif total_items > 0:
            eff_overall = ((finished + (eff_file_pct / 100.0 if active else 0.0)) / total_items) * 100.0
        else:
            eff_overall = 0.0
        eff_overall = round(min(100.0, max(0.0, eff_overall)), 1)

        if isinstance(job.progress, dict):
            job.progress["percent"] = eff_overall
        else:
            setattr(job.progress, "percent", eff_overall)

        job.set_upscale_progress(
            {
                "active": active,
                "taskMode": "autotag",
                "phase": phase,
                "subStep": sub_step,
                "subStage": eff_sub_stage,
                "stageLabel": eff_stage_lbl,
                "currentIndex": eff_cur_idx,
                "currentFile": eff_file,
                "mediaKind": "video",
                "filePercent": round(eff_file_pct, 1),
                "spatialPercent": round(eff_file_pct, 1),
                "overallPercent": eff_overall,
                "totalItems": total_items,
                "completedItems": tagged_count,
                "skippedItems": skipped_cnt,
                "framesDone": eff_frames_done,
                "framesTotal": eff_frames_tot,
                "fps": eff_fps,
                "fileEtaSeconds": eff_file_eta,
                "etaSeconds": eff_file_eta if eff_file_eta > 0 else batch_eta,
                "avgInferMs": avg_ms,
                "hasGpu": hw_has_gpu,
                "cpuCores": hw_cores,
                "preset": preset,
                "minScore": min_score,
                "totalSegments": total_segments_sum,
                "totalHighlights": total_highlights_sum,
                "totalVbsplatBytes": total_json_bytes,
                "files": _snapshot_files(),
            },
            merge=True,
        )

    _emit_telemetry("installing_autotag", active=True, overall_pct=2.0, sub_step=0, stage_label="Đang kiểm tra & nạp model ONNX...")
    job.set(status="running", step="optimizing", current_file="")
    if include_rating or include_tags:
        job.log(f"[AI Metadata] Đang kiểm tra & nạp model ONNX (preset={preset}, minScore={min_score}, rating={include_rating}, tags={include_tags})...")
        await asyncio.to_thread(ensure_autotag_installed, True, (preset != "fast") and include_tags)
        st = get_autotag_status()
        hw_cores = int(st.get("cpuCores") or 2)
        hw_has_gpu = bool(st.get("accelerator") == "gpu")
        accel_desc = f"GPU CUDA (batch={st.get('gpuBatchSize', 8)}, {hw_cores} CPU cores)" if hw_has_gpu else f"{hw_cores} CPU cores"
        job.log(f"[AI Metadata] Sẵn sàng trên {accel_desc}.")
    else:
        job.log("[AI Metadata] Chế độ Preview/Storyboard nhanh — bỏ qua nạp model ONNX AI.")

    # Stage 0: Expand folders and filter video candidates
    _emit_telemetry("scanning_folders", active=True, overall_pct=3.0, sub_step=0, stage_label="Đang quét danh sách video...")
    raw_items = list(source.get("items") or [])
    candidates: list[dict[str, Any]] = []
    expanded_folders: list[dict[str, Any]] = []

    for item in raw_items:
        job.check_cancelled()
        item_name_str = _item_name(item)
        if _is_item_already_completed(job, source, item):
            continue
        is_dir = bool(item.get("is_folder") or item.get("type") == "folder")
        if is_dir:
            if _is_vaultdata_rel(item_name_str):
                _finish_items(job, source, [item])
                continue
            f_prov = str(item.get("provider") or source.get("provider") or "").strip().lower()
            f_src = PROVIDERS.get(f_prov, src)
            f_creds = item.get("credentials") or source.get("credentials") or {}
            children = await _expand_folder_files(f_src, f_creds, item, item_name_str, job)
            kept = 0
            for ch in children or []:
                ch_rel = str(ch.get("_relative_path") or _item_name(ch))
                ch_name = _item_name(ch)
                if _is_vaultdata_rel(ch_rel) or ch_name.endswith(f"__{AUTOTAG_COMPANION_SLOT}"):
                    continue
                if is_file_filter_enabled(live_opts) and not should_download_file_item(ch, live_opts):
                    job.files_skipped += 1
                    continue
                if not _is_supported_video(ch_name):
                    job.files_skipped += 1
                    continue
                ch_enriched = dict(ch)
                ch_enriched.setdefault("provider", f_prov)
                ch_enriched.setdefault("credentials", f_creds)
                f_acc = item.get("accountId") or item.get("account_id")
                if f_acc:
                    ch_enriched.setdefault("accountId", f_acc)
                    ch_enriched.setdefault("account_id", f_acc)
                if item.get("target_credentials"):
                    ch_enriched.setdefault("target_credentials", item["target_credentials"])
                if isinstance(item.get("relay"), dict) and item["relay"].get("used"):
                    ch_enriched.setdefault("relay", dict(item["relay"]))
                ch_enriched["_upscale_expanded_folder_name"] = item_name_str.strip("/")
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
        if not _is_supported_video(item_name_str):
            job.files_skipped += 1
            _record_optimized_skip(job, item, "Skipped (Not a supported video)")
            _finish_items(job, source, [item])
            continue
        candidates.append(item)

    total_candidates = len(candidates)
    cand_name_counts: dict[tuple[str, str], int] = {}
    for cand in candidates:
        c_name = safe_name(_item_name(cand))
        c_parent = str(cand.get("real_parent_id") or cand.get("parent_id") or target.get("folder", {}).get("id") or target.get("folder", {}).get("path") or "/")
        c_rel = str(cand.get("_relative_path") or "").replace("\\", "/").strip("/")
        c_dir = c_rel.rsplit("/", 1)[0] if "/" in c_rel else ""
        nk = (f"{c_parent}:{c_dir}", c_name)
        cand_name_counts[nk] = cand_name_counts.get(nk, 0) + 1
    job.files_to_download = total_candidates
    job.files_to_upload = total_candidates
    if total_candidates == 0:
        _emit_telemetry("completed", active=False, total_items=0, overall_pct=100.0, sub_step=4)
        job.log("[Auto-Tag] Không có video hợp lệ nào để phân tích.")
        if expanded_folders:
            _finish_items(job, source, expanded_folders)
        return

    for idx_pre, cand in enumerate(candidates, 1):
        batch_files_state.append({
            "index": idx_pre,
            "name": _item_name(cand),
            "mediaKind": "video",
            "status": "pending",
            "percent": 0.0,
            "spatialPercent": 0.0,
            "stage": "Đang chờ xử lý",
            "subStage": "queued",
            "framesDone": 0,
            "framesTotal": 0,
            "fps": 0.0,
        })

    _emit_telemetry("preparing", active=True, total_items=total_candidates, overall_pct=4.0, sub_step=1)

    checkers_by_scope: dict[str, _TargetFileChecker] = {}
    vd_dir_locks: dict[str, asyncio.Lock] = {}
    vd_dir_ready: set[str] = set()
    loop = asyncio.get_running_loop()

    PREFETCH_MAX_IN_FLIGHT = 3
    ready_q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    prefetch_sem = asyncio.Semaphore(PREFETCH_MAX_IN_FLIGHT)
    checker_init_lock = asyncio.Lock()
    item_q: asyncio.Queue[tuple[int, dict[str, Any]] | None] = asyncio.Queue()
    for _c_idx, _c_item in enumerate(candidates, 1):
        item_q.put_nowait((_c_idx, _c_item))
    num_dl_workers = min(PREFETCH_MAX_IN_FLIGHT, max(1, len(candidates)))
    for _ in range(num_dl_workers):
        item_q.put_nowait(None)

    async def _prefetch_worker() -> None:
        nonlocal done_count
        while True:
            entry = await item_q.get()
            if entry is None:
                return
            idx, item = entry
            await prefetch_sem.acquire()
            released_sem = False
            handed_off = False
            try:
                job.check_cancelled()
                vid_name = safe_name(_item_name(item))
                bf_entry = batch_files_state[idx - 1]
                item_tmp = work_root / f"item_{idx}_{int(time.time() * 1000)}"
                item_tmp.mkdir(parents=True, exist_ok=True)
                try:
                    await _ensure_item_parent_resolved(job, source, target, live_opts, src, item)
                    eff_target, eff_dst = _item_upload_target(source, target, dst, item, live_opts)
                    target_folder_obj = dict(eff_target.get("folder") or {})
                    target_root_id = str(target_folder_obj.get("id") or target_folder_obj.get("path") or "/").strip()
                    scope_key = f"{eff_target.get('provider')}:{eff_target.get('accountId') or eff_target.get('account_id')}:{target_root_id}"
                    async with checker_init_lock:
                        checker = checkers_by_scope.get(scope_key)
                        if checker is None:
                            checker = _TargetFileChecker(eff_dst, eff_target, live_opts, job=job)
                            checkers_by_scope[scope_key] = checker

                    exp_folder_name = str(item.get("_upscale_expanded_folder_name") or "").strip("/")
                    raw_rel = str(item.get("_relative_path") or "").replace("\\", "/").strip("/")
                    rel_sub_dir = ""
                    if exp_folder_name and raw_rel:
                        parts = [p for p in raw_rel.split("/") if p]
                        if parts and parts[0] == exp_folder_name:
                            parts = parts[1:]
                        if len(parts) > 1:
                            rel_sub_dir = "/".join(parts[:-1])

                    c_parent = str(item.get("real_parent_id") or item.get("parent_id") or target.get("folder", {}).get("id") or target.get("folder", {}).get("path") or "/")
                    c_rel_raw = str(item.get("_relative_path") or "").replace("\\", "/").strip("/")
                    c_dir_raw = c_rel_raw.rsplit("/", 1)[0] if "/" in c_rel_raw else ""
                    is_dup_name = cand_name_counts.get((f"{c_parent}:{c_dir_raw}", vid_name), 1) > 1
                    item_fid_clean = str(item.get("real_file_id") or item.get("id") or item.get("path") or "").strip()
                    if item_fid_clean.startswith("id:"):
                        item_fid_clean = item_fid_clean[3:]
                    scoped_fid = item_fid_clean if is_dup_name else ""

                    comp_name = make_scoped_companion_filename(vid_name, AUTOTAG_COMPANION_SLOT, scoped_file_id=scoped_fid)
                    vd_rel_path = f"{rel_sub_dir}/VAULTDATA/{comp_name}".lstrip("/")
                    sheet_comp_name = make_scoped_companion_filename(vid_name, AUTOTAG_SHEET_SLOT, scoped_file_id=scoped_fid)
                    vd_sheet_rel_path = f"{rel_sub_dir}/VAULTDATA/{sheet_comp_name}".lstrip("/")
                    sb_comp_name = make_scoped_companion_filename(vid_name, AUTOTAG_STORYBOARD_SLOT, scoped_file_id=scoped_fid)
                    vd_sb_rel_path = f"{rel_sub_dir}/VAULTDATA/{sb_comp_name}".lstrip("/")
                    pclip_comp_name = make_scoped_companion_filename(vid_name, AUTOTAG_PREVIEW_CLIP_SLOT, scoped_file_id=scoped_fid)
                    vd_pclip_rel_path = f"{rel_sub_dir}/VAULTDATA/{pclip_comp_name}".lstrip("/")

                    cur_skip_opts = _live_options(job, options)
                    vd_pool_skip_cfg = cur_skip_opts.get("_vd_pool") or {}
                    pool_ident_skip = vd_pool_item_identity(
                        item, source, eff_target, target_folder_obj, vid_name, slot=AUTOTAG_COMPANION_SLOT
                    )
                    existing_pool_keys = set(vd_pool_skip_cfg.get("existing_keys") or [])

                    def _pool_has_slot(slot_name: str) -> bool:
                        if not bool(vd_pool_skip_cfg.get("enabled")):
                            return False
                        if f"{pool_ident_skip['acct']}|{pool_ident_skip['stable_id']}|{slot_name}" in existing_pool_keys:
                            return True
                        if pool_ident_skip["fallback_path"] and f"{pool_ident_skip['acct']}|path:{pool_ident_skip['fallback_path']}|{slot_name}" in existing_pool_keys:
                            return True
                        return False

                    pool_hit = _pool_has_slot(AUTOTAG_COMPANION_SLOT)

                    need_rating = include_rating
                    need_tags = include_tags
                    need_preview = include_preview
                    need_storyboard = include_storyboard
                    need_preview_clip = include_preview_clip
                    existing_json_obj: dict[str, Any] | None = None

                    if skip_existing:
                        if pool_hit:
                            exists_already = True
                        else:
                            try:
                                exists_already = await checker.relative_path_exists(vd_rel_path, live_opts, already_prefixed=True)
                            except Exception:
                                exists_already = False
                        if exists_already:
                            skip_where = "Drive Pool" if pool_hit else "VAULTDATA"
                            should_skip_now = True
                            skip_reason_txt = f"Đã có autotag.json trong {skip_where}"
                            if fill_missing or upgrade_outdated or force_preview_clip:
                                should_skip_now = False
                                has_sheet_file = _pool_has_slot(AUTOTAG_SHEET_SLOT)
                                if not has_sheet_file:
                                    try:
                                        has_sheet_file = await checker.relative_path_exists(vd_sheet_rel_path, live_opts, already_prefixed=True)
                                    except Exception:
                                        has_sheet_file = False
                                has_sb_file = _pool_has_slot(AUTOTAG_STORYBOARD_SLOT)
                                if not has_sb_file:
                                    try:
                                        has_sb_file = await checker.relative_path_exists(vd_sb_rel_path, live_opts, already_prefixed=True)
                                    except Exception:
                                        has_sb_file = False
                                has_pclip_file = _pool_has_slot(AUTOTAG_PREVIEW_CLIP_SLOT)
                                if not has_pclip_file and include_preview_clip:
                                    try:
                                        has_pclip_file = await checker.relative_path_exists(vd_pclip_rel_path, live_opts, already_prefixed=True)
                                    except Exception:
                                        has_pclip_file = False

                                # Fast index hint check before downloading small autotag.json
                                hints_map = (vd_pool_skip_cfg.get("ai_index_hints") or cur_skip_opts.get("_ai_index_hints") or {})
                                src_prov_l = str(source.get("provider") or "").lower()
                                src_acct_l = str(source.get("accountId") or source.get("account_id") or "")
                                hint_entry = (
                                    hints_map.get(f"{src_prov_l}|{src_acct_l}|{item_fid_clean}")
                                    or hints_map.get(f"{src_prov_l}|{src_acct_l}|name:{vid_name}")
                                    or hints_map.get(f"{pool_ident_skip['acct']}|{pool_ident_skip['stable_id']}")
                                )
                                hint_complete = False
                                if isinstance(hint_entry, dict):
                                    hint_fv = hint_entry.get("featureVersions") if isinstance(hint_entry.get("featureVersions"), dict) else {}
                                    def _hint_ok(feat: str, present_flag: bool) -> bool:
                                        if not present_flag:
                                            return False
                                        if upgrade_outdated and int(hint_fv.get(feat) or 0) < int(AUTOTAG_FEATURE_VERSIONS.get(feat, 1)):
                                            return False
                                        return True

                                    hint_complete = (
                                        (not include_rating or _hint_ok("rating", bool(hint_entry.get("rating"))))
                                        and (not include_tags or _hint_ok("tags", bool(hint_entry.get("tags"))))
                                        and (not include_preview or (_hint_ok("preview", bool(hint_entry.get("preview"))) and has_sheet_file))
                                        and (not include_storyboard or (_hint_ok("storyboard", bool(hint_entry.get("storyboard"))) and has_sb_file))
                                        and (not include_preview_clip or (not force_preview_clip and _hint_ok("previewClip", bool(hint_entry.get("previewClip"))) and (not preview_clip_audio or bool(hint_entry.get("previewClipHasAudio"))) and has_pclip_file))
                                        and bool(hint_entry.get("duration"))
                                    )
                                if hint_complete:
                                    should_skip_now = True
                                    skip_reason_txt = f"Đã đủ & mới nhất AI Metadata ({skip_where} + Index)"
                                else:
                                    json_dl_dest = item_tmp / "__existing_autotag.json"
                                    loaded_json: dict[str, Any] | None = None
                                    if pool_hit:
                                        id_map = vd_pool_skip_cfg.get("existing_json_file_ids") or {}
                                        p_entry = (
                                            id_map.get(f"{pool_ident_skip['acct']}|{pool_ident_skip['stable_id']}")
                                            or (id_map.get(f"{pool_ident_skip['acct']}|path:{pool_ident_skip['fallback_path']}") if pool_ident_skip["fallback_path"] else None)
                                        )
                                        if p_entry:
                                            p_fid = str(p_entry.get("file_id") or "") if isinstance(p_entry, dict) else str(p_entry)
                                            p_aid = str(p_entry.get("account_id") or "") if isinstance(p_entry, dict) else ""
                                            pool_accts = list(vd_pool_skip_cfg.get("pool_accounts") or [])
                                            acct_creds = None
                                            for pa in pool_accts:
                                                if not isinstance(pa, dict):
                                                    continue
                                                pa_id = str(pa.get("accountId") or pa.get("account_id") or "")
                                                if not p_aid or pa_id == p_aid:
                                                    acct_creds = pa.get("credentials") or {}
                                                    break
                                            if acct_creds is None and (
                                                not p_aid
                                                or p_aid == str(vd_pool_skip_cfg.get("pool_account_id") or "")
                                            ):
                                                acct_creds = vd_pool_skip_cfg.get("credentials")
                                            drive_prov = PROVIDERS.get("drive")
                                            if drive_prov and p_fid and acct_creds is not None and hasattr(drive_prov, "download_file"):
                                                try:
                                                    dl_res = await drive_prov.download_file(acct_creds, {"id": p_fid, "name": "autotag.json"}, json_dl_dest, job)
                                                    cand_p = Path(dl_res) if dl_res else json_dl_dest
                                                    if cand_p.is_dir():
                                                        cand_p = cand_p / "autotag.json"
                                                    if cand_p.is_file():
                                                        loaded_json = json.loads(cand_p.read_text(encoding="utf-8", errors="ignore"))
                                                except Exception:
                                                    loaded_json = None
                                    if loaded_json is None:
                                        try:
                                            vd_item = await checker.get_relative_file_item(vd_rel_path, live_opts, already_prefixed=True)
                                        except Exception:
                                            vd_item = None
                                        if vd_item:
                                            active_dst = PROVIDERS.get(str(eff_target.get("provider") or "").lower(), eff_dst)
                                            t_creds = eff_target.get("credentials") or {}
                                            if active_dst and hasattr(active_dst, "download_file"):
                                                try:
                                                    dl_res = await active_dst.download_file(t_creds, vd_item, json_dl_dest, job)
                                                    cand_p = Path(dl_res) if dl_res else json_dl_dest
                                                    if cand_p.is_dir():
                                                        cand_p = cand_p / str(vd_item.get("name") or comp_name)
                                                    if cand_p.is_file():
                                                        loaded_json = json.loads(cand_p.read_text(encoding="utf-8", errors="ignore"))
                                                except Exception:
                                                    loaded_json = None
                                    if isinstance(loaded_json, dict) and loaded_json:
                                        existing_json_obj = loaded_json
                                        comp_state = inspect_autotag_completeness(
                                            loaded_json,
                                            has_sheet_file=has_sheet_file,
                                            has_sb_file=has_sb_file,
                                            has_preview_clip_file=has_pclip_file,
                                        )
                                        up_to_date = comp_state.get("upToDate") if isinstance(comp_state.get("upToDate"), dict) else {}
                                        use_selective = bool(fill_missing or upgrade_outdated)
                                        need_rating = bool(
                                            include_rating
                                            and (not use_selective or not comp_state["rating"] or (upgrade_outdated and not up_to_date.get("rating")))
                                        )
                                        need_tags = bool(
                                            include_tags
                                            and (not use_selective or not comp_state["tags"] or (upgrade_outdated and not up_to_date.get("tags")))
                                        )
                                        need_preview = bool(
                                            include_preview
                                            and (not use_selective or not comp_state["preview"] or (upgrade_outdated and not up_to_date.get("preview")))
                                        )
                                        need_storyboard = bool(
                                            include_storyboard
                                            and (not use_selective or not comp_state["storyboard"] or (upgrade_outdated and not up_to_date.get("storyboard")))
                                        )
                                        need_preview_clip = bool(
                                            include_preview_clip
                                            and (
                                                not use_selective
                                                or not comp_state.get("previewClip")
                                                or (upgrade_outdated and not up_to_date.get("previewClip"))
                                                or (force_preview_clip and not comp_state.get("previewClipUpgraded"))
                                                or (preview_clip_audio and not comp_state.get("previewClipHasAudio"))
                                            )
                                        )
                                        if not (need_rating or need_tags or need_preview or need_storyboard or need_preview_clip):
                                            if not comp_state["duration"]:
                                                if include_storyboard:
                                                    need_storyboard = True
                                                elif include_preview:
                                                    need_preview = True
                                                elif include_rating:
                                                    need_rating = True
                                                elif include_tags:
                                                    need_tags = True
                                            else:
                                                should_skip_now = True
                                                skip_reason_txt = f"Đã ở version mới nhất ({skip_where})"
                                    else:
                                        need_rating = include_rating
                                        need_tags = include_tags
                                        need_preview = include_preview
                                        need_storyboard = include_storyboard
                                        need_preview_clip = include_preview_clip

                                if not should_skip_now:
                                    missing_labels = [
                                        lbl for flag, lbl in (
                                            (need_rating, "Rating"),
                                            (need_tags, "Tags"),
                                            (need_preview, "Preview"),
                                            (need_storyboard, "Storyboard"),
                                            (need_preview_clip, "Preview Clip"),
                                        ) if flag
                                    ]
                                    job.log(f"[{idx}/{total_candidates}] BACKFILL {vid_name} | Bổ sung: {', '.join(missing_labels) or 'Duration'}")

                            if should_skip_now:
                                job.files_skipped += 1
                                done_count += 1
                                bf_entry.update({"status": "skipped", "skipReason": skip_reason_txt, "percent": 100.0})
                                _record_optimized_skip(job, item, f"Skipped ({skip_reason_txt})")
                                _finish_items(job, source, [item])
                                job.log(f"[{idx}/{total_candidates}] SKIP  {vid_name} | {skip_reason_txt}")
                                cur_primary = _pick_active_entry()
                                if cur_primary is None or cur_primary.get("activePhase") == "download":
                                    _emit_telemetry("skipping", total_items=total_candidates, current_file=vid_name, file_pct=100.0, sub_step=1)
                                continue

                    bf_entry.update({
                        "status": "active",
                        "activePhase": "download",
                        "stage": "Đang tải video về Colab CPU...",
                        "subStage": "downloading_video",
                        "percent": 5.0,
                    })
                    cur_primary = _pick_active_entry()
                    if cur_primary is None or cur_primary is bf_entry:
                        job.set(status="running", step="optimizing", current_file=vid_name)
                        _emit_telemetry("downloading_video", total_items=total_candidates, current_file=vid_name, file_pct=5.0, sub_step=1)

                    item_prov = str(item.get("provider") or item.get("_source_provider") or source.get("provider") or "").lower()
                    item_src = PROVIDERS.get(item_prov, src)
                    item_creds = item.get("credentials") or source.get("credentials") or {}
                    dl_dest = item_tmp / vid_name
                    raw_item_name = _item_name(item)

                    async def _watch_dl_bytes() -> None:
                        last_pct_sent = -1.0
                        while True:
                            await asyncio.sleep(0.45)
                            af = (
                                job.active_files.get(raw_item_name)
                                or job.active_files.get(vid_name)
                                or {}
                            )
                            b_done = int(af.get("bytes_done") or 0)
                            b_tot = int(af.get("size") or item.get("size") or 0)
                            if b_tot > 0 and b_done > 0:
                                ratio = min(1.0, b_done / float(b_tot))
                                dl_pct = round(5.0 + ratio * 12.0, 1)
                                if abs(dl_pct - last_pct_sent) >= 0.8:
                                    last_pct_sent = dl_pct
                                    mb_d = b_done / (1024.0 * 1024.0)
                                    mb_t = b_tot / (1024.0 * 1024.0)
                                    bf_entry.update({
                                        "bytesDone": b_done,
                                        "bytesTotal": b_tot,
                                        "stage": f"Đang tải video ({mb_d:.1f}/{mb_t:.1f} MB)",
                                        "percent": dl_pct,
                                    })
                                    if _pick_active_entry() is bf_entry:
                                        _emit_telemetry("downloading_video", total_items=total_candidates, current_file=vid_name, file_pct=dl_pct, sub_step=1)

                    async def _download_once_into(dest_file: Path) -> tuple[Path, int]:
                        dl_watch_task = asyncio.create_task(_watch_dl_bytes())
                        try:
                            await download_with_retry(
                                lambda: item_src.download_file(item_creds, item, dest_file, job),
                                progress=job,
                                label=vid_name,
                            )
                        finally:
                            dl_watch_task.cancel()
                            try:
                                await dl_watch_task
                            except asyncio.CancelledError:
                                pass
                        actual = dest_file
                        if not actual.is_file():
                            found = [p for p in item_tmp.glob("*") if p.is_file()]
                            if not found:
                                raise FileNotFoundError(f"Downloaded video missing for {vid_name}")
                            actual = found[0]
                        from .encrypted_pipeline import auto_decrypt_if_vbx_sync
                        actual, _, _ = await asyncio.to_thread(auto_decrypt_if_vbx_sync, actual, options, item_tmp, job)
                        return actual, int(actual.stat().st_size)

                    def _download_looks_bad(path_obj: Path, actual_bytes: int) -> str:
                        if actual_bytes <= 0:
                            return "file rỗng (0 bytes)"
                        try:
                            with path_obj.open("rb") as fh:
                                head = fh.read(512).lstrip().lower()
                            if any(head.startswith(p) for p in (b"<!doctype", b"<html", b"<?xml", b'{"error', b'{"errno')):
                                return "server trả trang lỗi HTML/JSON thay vì video"
                        except Exception:
                            pass
                        return ""

                    dl_path, orig_sz = await _download_once_into(dl_dest)
                    bad_reason = _download_looks_bad(dl_path, orig_sz)
                    if bad_reason:
                        job.log(f"[{idx}/{total_candidates}] [WARN] {vid_name} | {bad_reason}, đang tải lại...")
                        try:
                            dl_path.unlink(missing_ok=True)
                        except Exception:
                            pass
                        dl_path, orig_sz = await _download_once_into(dl_dest)
                        bad_reason_2 = _download_looks_bad(dl_path, orig_sz)
                        if bad_reason_2:
                            raise CorruptVideoError(f"Tải về lỗi sau 2 lần thử: {bad_reason_2}")
                    job.files_downloaded += 1

                    await ready_q.put({
                        "idx": idx,
                        "item": item,
                        "vid_name": vid_name,
                        "bf_entry": bf_entry,
                        "item_tmp": item_tmp,
                        "dl_path": dl_path,
                        "orig_sz": orig_sz,
                        "item_src": item_src,
                        "item_creds": item_creds,
                        "dl_dest": dl_dest,
                        "eff_target": eff_target,
                        "eff_dst": eff_dst,
                        "target_folder_obj": target_folder_obj,
                        "scope_key": scope_key,
                        "checker": checker,
                        "rel_sub_dir": rel_sub_dir,
                        "comp_name": comp_name,
                        "vd_rel_path": vd_rel_path,
                        "scoped_fid": scoped_fid,
                        "item_fid_clean": item_fid_clean,
                        "need_rating": need_rating,
                        "need_tags": need_tags,
                        "need_preview": need_preview,
                        "need_storyboard": need_storyboard,
                        "need_preview_clip": need_preview_clip,
                        "existing_json_obj": existing_json_obj,
                    })
                    handed_off = True
                except JobCancelled as exc:
                    await ready_q.put({"fatal": exc})
                    return
                except ProviderFailure as exc:
                    if is_skippable_download_failure(exc):
                        job.files_failed += 1
                        job.files_skipped += 1
                        done_count += 1
                        bf_entry.update({"status": "skipped", "activePhase": "done", "skipReason": f"{exc.code}: {exc.message}", "percent": 100.0})
                        _mark_item_skipped(job, source, item, f"{exc.code}: {exc.message}")
                    else:
                        await ready_q.put({"fatal": exc})
                        return
                except Exception as exc:
                    job.files_failed += 1
                    job.files_skipped += 1
                    done_count += 1
                    bf_entry.update({"status": "skipped", "activePhase": "done", "skipReason": str(exc), "percent": 100.0})
                    job.log(f"[{idx}/{total_candidates}] [ERROR] {vid_name} | {exc}")
                    _mark_item_skipped(job, source, item, str(exc), log_skip=False)
                finally:
                    if not handed_off:
                        shutil.rmtree(item_tmp, ignore_errors=True)
            finally:
                if not handed_off and not released_sem:
                    prefetch_sem.release()
                    released_sem = True

    async def _prefetch_downloader() -> None:
        workers = [asyncio.create_task(_prefetch_worker()) for _ in range(num_dl_workers)]
        try:
            await asyncio.gather(*workers)
        except Exception as exc:
            for w in workers:
                if not w.done():
                    w.cancel()
            await ready_q.put({"fatal": exc})
        finally:
            for w in workers:
                if not w.done():
                    w.cancel()
            await ready_q.put(None)

    dl_task = asyncio.create_task(_prefetch_downloader())
    try:
        while True:
            pkt = await ready_q.get()
            if pkt is None:
                break
            if "fatal" in pkt:
                raise pkt["fatal"]
            prefetch_sem.release()

            idx = pkt["idx"]
            item = pkt["item"]
            vid_name = pkt["vid_name"]
            bf_entry = pkt["bf_entry"]
            item_tmp = pkt["item_tmp"]
            dl_path = pkt["dl_path"]
            orig_sz = pkt["orig_sz"]
            eff_target = pkt["eff_target"]
            eff_dst = pkt["eff_dst"]
            target_folder_obj = pkt["target_folder_obj"]
            scope_key = pkt["scope_key"]
            checker = pkt["checker"]
            rel_sub_dir = pkt["rel_sub_dir"]
            comp_name = pkt["comp_name"]
            vd_rel_path = pkt["vd_rel_path"]
            scoped_fid = str(pkt.get("scoped_fid") or "")
            item_fid_clean = str(pkt.get("item_fid_clean") or "")
            need_rating = bool(pkt.get("need_rating", include_rating))
            need_tags = bool(pkt.get("need_tags", include_tags))
            need_preview = bool(pkt.get("need_preview", include_preview))
            need_storyboard = bool(pkt.get("need_storyboard", include_storyboard))
            need_preview_clip = bool(pkt.get("need_preview_clip", include_preview_clip))
            existing_json_obj = pkt.get("existing_json_obj")

            try:
                job.check_cancelled()
                bf_entry.update({
                    "activePhase": "autotag",
                    "stage": f"Đang quét AI trên {'GPU' if hw_has_gpu else 'CPU'} ({preset})...",
                    "subStage": "analyzing_gpu" if hw_has_gpu else "analyzing_cpu",
                    "percent": 18.0,
                })
                job.set(status="running", step="optimizing", current_file=vid_name)
                _emit_telemetry("analyzing_cpu", total_items=total_candidates, current_file=vid_name, file_pct=18.0, sub_step=2)

                last_emit_ts = {"t": 0.0}

                def _apply_progress(ev: dict[str, Any]) -> None:
                    raw_pct = float(ev.get("percent") or 10.0)
                    mapped_pct = min(88.0, max(18.0, 18.0 + (raw_pct / 100.0) * 70.0))
                    f_done = int(ev.get("framesDone") or 0)
                    f_tot = int(ev.get("expectedFrames") or 0)
                    fps_v = float(ev.get("fps") or 0.0)
                    eta_v = round((f_tot - f_done) / fps_v, 1) if (f_tot > f_done and fps_v > 0.05) else 0.0
                    bf_entry.update({
                        "percent": round(mapped_pct, 1),
                        "spatialPercent": round(raw_pct, 1),
                        "stage": str(ev.get("message") or bf_entry["stage"]),
                        "subStage": str(ev.get("stage") or "analyzing_cpu"),
                        "framesDone": f_done,
                        "framesTotal": f_tot,
                        "fps": fps_v,
                        "etaSeconds": eta_v,
                    })
                    _emit_telemetry("analyzing_cpu", total_items=total_candidates, current_file=vid_name, file_pct=mapped_pct, sub_step=2)

                def _progress_cb(ev: dict[str, Any]) -> None:
                    now_m = time.monotonic()
                    if (now_m - last_emit_ts["t"]) < 0.35 and float(ev.get("percent") or 0) < 94.0:
                        return
                    last_emit_ts["t"] = now_m
                    try:
                        loop.call_soon_threadsafe(_apply_progress, dict(ev))
                    except RuntimeError:
                        pass

                t0 = time.monotonic()
                try:
                    tag_data = await asyncio.to_thread(
                        _call_analyze_sync,
                        str(dl_path),
                        preset=preset,
                        min_highlight_score=min_score,
                        progress_cb=_progress_cb,
                        include_rating=need_rating,
                        include_tags=need_tags,
                        include_preview=need_preview,
                        include_storyboard=need_storyboard,
                        include_preview_clip=need_preview_clip,
                        include_preview_clip_audio=preview_clip_audio,
                        existing_segments=(existing_json_obj.get("segments") if isinstance(existing_json_obj, dict) else None),
                    )
                except CorruptVideoError as first_corrupt_exc:
                    retry_src = pkt.get("item_src")
                    retry_creds = pkt.get("item_creds") or {}
                    retry_dest = pkt.get("dl_dest") or dl_path
                    if retry_src is None:
                        raise
                    job.log(f"[{idx}/{total_candidates}] [WARN] {vid_name} | {first_corrupt_exc} -> Đang tải lại để kiểm tra...")
                    try:
                        dl_path.unlink(missing_ok=True)
                    except Exception:
                        pass
                    await download_with_retry(
                        lambda: retry_src.download_file(retry_creds, item, retry_dest, job),
                        progress=job,
                        label=vid_name,
                    )
                    if retry_dest.is_file():
                        dl_path = retry_dest
                        orig_sz = int(dl_path.stat().st_size)
                    t0 = time.monotonic()
                    tag_data = await asyncio.to_thread(
                        _call_analyze_sync,
                        str(dl_path),
                        preset=preset,
                        min_highlight_score=min_score,
                        progress_cb=_progress_cb,
                        include_rating=need_rating,
                        include_tags=need_tags,
                        include_preview=need_preview,
                        include_storyboard=need_storyboard,
                        include_preview_clip=need_preview_clip,
                        include_preview_clip_audio=preview_clip_audio,
                        existing_segments=(existing_json_obj.get("segments") if isinstance(existing_json_obj, dict) else None),
                    )
                infer_ms = round((time.monotonic() - t0) * 1000.0, 1)
                infer_times_ms.append(infer_ms)

                sheet_b64 = str(tag_data.pop("_sheetBytesBase64", "") or "")
                storyboard_b64 = str(tag_data.pop("_storyboardBytesBase64", "") or "")
                preview_clip_b64 = str(tag_data.pop("_previewClipBytesBase64", "") or "")
                if isinstance(existing_json_obj, dict) and existing_json_obj:
                    tag_data = merge_autotag_payloads(
                        existing_json_obj,
                        tag_data,
                        generated_rating=need_rating,
                        generated_tags=need_tags,
                        generated_preview=need_preview,
                        generated_storyboard=need_storyboard,
                        generated_preview_clip=need_preview_clip,
                    )
                if item_fid_clean:
                    tag_data["sourceFileId"] = item_fid_clean
                if orig_sz > 0:
                    tag_data["sourceFileSize"] = int(orig_sz)
                json_bytes = json.dumps(tag_data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                out_json_path = item_tmp / comp_name
                out_json_path.write_bytes(json_bytes)

                bf_entry.update({
                    "activePhase": "upload",
                    "stage": "Đang lưu AI Metadata & Keyframes vào VAULTDATA...",
                    "subStage": "uploading_vaultdata",
                    "percent": 92.0,
                    "spatialPercent": 100.0,
                })
                _emit_telemetry("uploading_vaultdata", total_items=total_candidates, current_file=vid_name, file_pct=92.0, sub_step=3)

                active_dst = PROVIDERS.get(str(eff_target.get("provider") or "").lower(), eff_dst)
                creds = eff_target.get("credentials") or {}
                upload_ref = {**target_folder_obj, "relative_path": vd_rel_path}
                cur_opts = _live_options(job, options)
                vd_pool_cfg = cur_opts.get("_vd_pool") or {}
                pool_ident_json = vd_pool_item_identity(
                    item, source, eff_target, target_folder_obj, vid_name, slot=AUTOTAG_COMPANION_SLOT
                )
                use_pool_json = should_route_item_to_pool(
                    vd_pool_cfg,
                    pool_ident_json["prov"],
                    pool_ident_json["acct"],
                    category="autotag",
                    size_bytes=len(json_bytes),
                )
                vd_dir_key = f"{scope_key}:{rel_sub_dir}/VAULTDATA"
                pool_records: list[dict[str, Any]] = []

                uploaded_json_pool, json_pool_rec = await upload_companion_with_pool(
                    job=job,
                    local_path=out_json_path,
                    content_bytes=json_bytes,
                    pool_ident=pool_ident_json,
                    category="autotag",
                    mime_type="application/json",
                    vd_pool_cfg=vd_pool_cfg,
                    use_drive_pool=use_pool_json,
                    active_dst=active_dst,
                    creds=creds,
                    upload_ref=upload_ref,
                    vd_dir_key=vd_dir_key,
                    vd_dir_locks=vd_dir_locks,
                    vd_dir_ready=vd_dir_ready,
                    log_prefix=f"[{idx}/{total_candidates}] [POOL-FALLBACK] {vid_name}",
                )
                if uploaded_json_pool and json_pool_rec:
                    pool_records.append(json_pool_rec)
                else:
                    checker.record_uploaded(vd_rel_path, cur_opts, size=len(json_bytes), already_prefixed=True)

                if sheet_b64:
                    try:
                        sheet_bytes = base64.b64decode(sheet_b64.encode("ascii"))
                        if sheet_bytes:
                            sheet_comp_name = make_scoped_companion_filename(
                                vid_name, AUTOTAG_SHEET_SLOT, scoped_file_id=scoped_fid
                            )
                            vd_sheet_rel_path = f"{rel_sub_dir}/VAULTDATA/{sheet_comp_name}".lstrip("/")
                            out_sheet_path = item_tmp / sheet_comp_name
                            out_sheet_path.write_bytes(sheet_bytes)
                            sheet_ref = {**target_folder_obj, "relative_path": vd_sheet_rel_path}
                            pool_ident_sheet = vd_pool_item_identity(
                                item, source, eff_target, target_folder_obj, vid_name, slot=AUTOTAG_SHEET_SLOT
                            )
                            use_pool_sheet = uploaded_json_pool or should_route_item_to_pool(
                                vd_pool_cfg,
                                pool_ident_sheet["prov"],
                                pool_ident_sheet["acct"],
                                category="autotag",
                                size_bytes=len(sheet_bytes),
                            )
                            uploaded_sheet_pool, sheet_pool_rec = await upload_companion_with_pool(
                                job=job,
                                local_path=out_sheet_path,
                                content_bytes=sheet_bytes,
                                pool_ident=pool_ident_sheet,
                                category="autotag",
                                mime_type="application/octet-stream",
                                vd_pool_cfg=vd_pool_cfg,
                                use_drive_pool=use_pool_sheet,
                                active_dst=active_dst,
                                creds=creds,
                                upload_ref=sheet_ref,
                                vd_dir_key=vd_dir_key,
                                vd_dir_locks=vd_dir_locks,
                                vd_dir_ready=vd_dir_ready,
                                log_prefix=f"[{idx}/{total_candidates}] [POOL-FALLBACK] {vid_name}",
                            )
                            if uploaded_sheet_pool and sheet_pool_rec:
                                pool_records.append(sheet_pool_rec)
                            else:
                                checker.record_uploaded(vd_sheet_rel_path, cur_opts, size=len(sheet_bytes), already_prefixed=True)
                    except Exception as sheet_exc:
                        job.log(f"[{idx}/{total_candidates}] [WARN] Lưu ảnh đại diện thất bại ({sheet_exc}), đã lưu JSON.")

                if storyboard_b64:
                    try:
                        sb_bytes = base64.b64decode(storyboard_b64.encode("ascii"))
                        if sb_bytes:
                            sb_comp_name = make_scoped_companion_filename(
                                vid_name, AUTOTAG_STORYBOARD_SLOT, scoped_file_id=scoped_fid
                            )
                            vd_sb_rel_path = f"{rel_sub_dir}/VAULTDATA/{sb_comp_name}".lstrip("/")
                            out_sb_path = item_tmp / sb_comp_name
                            out_sb_path.write_bytes(sb_bytes)
                            sb_ref = {**target_folder_obj, "relative_path": vd_sb_rel_path}
                            pool_ident_sb = vd_pool_item_identity(
                                item, source, eff_target, target_folder_obj, vid_name, slot=AUTOTAG_STORYBOARD_SLOT
                            )
                            use_pool_sb = uploaded_json_pool or should_route_item_to_pool(
                                vd_pool_cfg,
                                pool_ident_sb["prov"],
                                pool_ident_sb["acct"],
                                category="autotag",
                                size_bytes=len(sb_bytes),
                            )
                            uploaded_sb_pool, sb_pool_rec = await upload_companion_with_pool(
                                job=job,
                                local_path=out_sb_path,
                                content_bytes=sb_bytes,
                                pool_ident=pool_ident_sb,
                                category="autotag",
                                mime_type="application/octet-stream",
                                vd_pool_cfg=vd_pool_cfg,
                                use_drive_pool=use_pool_sb,
                                active_dst=active_dst,
                                creds=creds,
                                upload_ref=sb_ref,
                                vd_dir_key=vd_dir_key,
                                vd_dir_locks=vd_dir_locks,
                                vd_dir_ready=vd_dir_ready,
                                log_prefix=f"[{idx}/{total_candidates}] [POOL-FALLBACK] {vid_name}",
                            )
                            if uploaded_sb_pool and sb_pool_rec:
                                pool_records.append(sb_pool_rec)
                            else:
                                checker.record_uploaded(vd_sb_rel_path, cur_opts, size=len(sb_bytes), already_prefixed=True)
                    except Exception as sb_exc:
                        job.log(f"[{idx}/{total_candidates}] [WARN] Lưu storyboard thất bại ({sb_exc}), đã lưu JSON.")

                if preview_clip_b64:
                    try:
                        pclip_bytes = base64.b64decode(preview_clip_b64.encode("ascii"))
                        if pclip_bytes:
                            pclip_comp_name = make_scoped_companion_filename(
                                vid_name, AUTOTAG_PREVIEW_CLIP_SLOT, scoped_file_id=scoped_fid
                            )
                            vd_pclip_rel_path = f"{rel_sub_dir}/VAULTDATA/{pclip_comp_name}".lstrip("/")
                            out_pclip_path = item_tmp / pclip_comp_name
                            out_pclip_path.write_bytes(pclip_bytes)
                            pclip_ref = {**target_folder_obj, "relative_path": vd_pclip_rel_path}
                            pool_ident_pclip = vd_pool_item_identity(
                                item, source, eff_target, target_folder_obj, vid_name, slot=AUTOTAG_PREVIEW_CLIP_SLOT
                            )
                            use_pool_pclip = uploaded_json_pool or should_route_item_to_pool(
                                vd_pool_cfg,
                                pool_ident_pclip["prov"],
                                pool_ident_pclip["acct"],
                                category="autotag",
                                size_bytes=len(pclip_bytes),
                            )
                            uploaded_pclip_pool, pclip_pool_rec = await upload_companion_with_pool(
                                job=job,
                                local_path=out_pclip_path,
                                content_bytes=pclip_bytes,
                                pool_ident=pool_ident_pclip,
                                category="autotag",
                                mime_type="video/mp4",
                                vd_pool_cfg=vd_pool_cfg,
                                use_drive_pool=use_pool_pclip,
                                active_dst=active_dst,
                                creds=creds,
                                upload_ref=pclip_ref,
                                vd_dir_key=vd_dir_key,
                                vd_dir_locks=vd_dir_locks,
                                vd_dir_ready=vd_dir_ready,
                                log_prefix=f"[{idx}/{total_candidates}] [POOL-FALLBACK] {vid_name}",
                            )
                            if uploaded_pclip_pool and pclip_pool_rec:
                                pool_records.append(pclip_pool_rec)
                            else:
                                checker.record_uploaded(vd_pclip_rel_path, cur_opts, size=len(pclip_bytes), already_prefixed=True)
                    except Exception as pclip_exc:
                        job.log(f"[{idx}/{total_candidates}] [WARN] Lưu preview clip thất bại ({pclip_exc}), đã lưu JSON.")

                hl_uploaded_name = ""
                if auto_cut:
                    hl_segs = [s for s in (tag_data.get("segments") or []) if float(s.get("score") or 0.0) >= min_score]
                    if hl_segs:
                        bf_entry.update({"stage": f"Đang cắt {len(hl_segs)} đoạn highlight...", "percent": 95.0})
                        _emit_telemetry("uploading_vaultdata", total_items=total_candidates, current_file=vid_name, file_pct=95.0, sub_step=3)
                        hl_name = f"{Path(vid_name).stem}_highlights.mp4"
                        hl_out = item_tmp / hl_name
                        job.log(f"[{idx}/{total_candidates}] AUTO-CUT {vid_name} | {len(hl_segs)} đoạn hay (>= {min_score})")
                        await asyncio.to_thread(
                            cut_highlights_ffmpeg_sync,
                            str(dl_path),
                            hl_segs,
                            str(hl_out),
                            padding_ms=800,
                            fast_copy=cut_fast_copy,
                        )
                        hl_rel = f"{rel_sub_dir}/{hl_name}".lstrip("/")
                        await active_dst.upload_file(creds, hl_out, {**target_folder_obj, "relative_path": hl_rel}, job)
                        hl_uploaded_name = hl_rel

                job.files_uploaded += 1
                tagged_count += 1
                done_count += 1
                seg_count = len(tag_data.get("segments") or [])
                hl_count = int(tag_data.get("highlightCount") or 0)
                total_segments_sum += seg_count
                total_highlights_sum += hl_count
                total_json_bytes += len(json_bytes)

                base_dest_label = (
                    f"DrivePool/{pool_ident_json['shard']}/{pool_ident_json['pool_filename']}"
                    if pool_records
                    else f"VAULTDATA/{comp_name}"
                )
                out_display = base_dest_label + (f" + {hl_uploaded_name}" if hl_uploaded_name else "")
                opt_entry: dict[str, Any] = {
                    "name": vid_name,
                    "source_name": vid_name,
                    "output_name": out_display,
                    "original_size": orig_sz,
                    "optimized_size": len(json_bytes),
                    "mode": "autotag",
                    "segments": seg_count,
                    "highlights": hl_count,
                    "infer_ms": infer_ms,
                    "status": "DrivePool" if pool_records else "VAULTDATA",
                }
                if pool_records:
                    opt_entry["storage_location"] = "pool"
                    opt_entry["pool_record"] = pool_records[0]
                    opt_entry["pool_records"] = pool_records
                if isinstance(tag_data, dict):
                    kf_raw = tag_data.get("keyFrames") if isinstance(tag_data.get("keyFrames"), dict) else {}
                    sb_raw = tag_data.get("storyboard") if isinstance(tag_data.get("storyboard"), dict) else {}
                    opt_entry["autotag_index_summary"] = {
                        "overallScore": tag_data.get("overallScore"),
                        "userEditedScore": tag_data.get("userEditedScore"),
                        "highlightCount": tag_data.get("highlightCount"),
                        "minHighlightScore": tag_data.get("minHighlightScore"),
                        "durationMs": tag_data.get("durationMs"),
                        "analyzedAt": tag_data.get("analyzedAt"),
                        "sourceFileId": tag_data.get("sourceFileId"),
                        "sourceFileSize": tag_data.get("sourceFileSize"),
                        "features": tag_data.get("features"),
                        "summary": tag_data.get("summary"),
                        "videoMeta": tag_data.get("videoMeta"),
                        "visualSignature": tag_data.get("visualSignature"),
                        "storyboard": {"count": int(sb_raw.get("count") or 0)} if sb_raw else {},
                        "keyFrames": {
                            "cols": kf_raw.get("cols"),
                            "rows": kf_raw.get("rows"),
                            "cellWidth": kf_raw.get("cellWidth"),
                            "cellHeight": kf_raw.get("cellHeight"),
                            "count": kf_raw.get("count"),
                            "bestFrameIdx": kf_raw.get("bestFrameIdx"),
                            "frames": [
                                {
                                    "idx": f.get("idx", f_i),
                                    "col": f.get("col", 0),
                                    "row": f.get("row", 0),
                                    "timeMs": f.get("timeMs", 0),
                                    "score": f.get("score", 0.0),
                                }
                                for f_i, f in enumerate(kf_raw.get("frames") or [])
                                if isinstance(f, dict)
                            ],
                        }
                        if kf_raw
                        else {},
                    }
                job.optimized_files.append(opt_entry)
                if not need_rating and isinstance(tag_data.get("features"), dict) and not tag_data["features"].get("rating"):
                    kf_dict = tag_data.get("keyFrames") if isinstance(tag_data.get("keyFrames"), dict) else {}
                    kf_count = len(kf_dict.get("frames") or [])
                    stage_done_txt = f"Preview/Storyboard ({kf_count} frame)"
                else:
                    stage_done_txt = f"{seg_count} phân đoạn ({hl_count} hay)"
                bf_entry.update({
                    "status": "done",
                    "activePhase": "done",
                    "subStage": "completed",
                    "stage": stage_done_txt,
                    "outputName": out_display,
                    "outputSizeBytes": len(json_bytes),
                    "segments": seg_count,
                    "highlights": hl_count,
                    "inferMs": round(infer_ms),
                    "spatialPercent": 100.0,
                    "percent": 100.0,
                })
                _finish_items(job, source, [item])
                st_info = tag_data.get("stats") or {}
                reused_n = int(st_info.get("reusedFrames") or 0)
                reuse_note = f" (tái sử dụng {reused_n} frame tĩnh)" if reused_n > 0 else ""
                job.log(
                    f"[{done_count}/{total_candidates}] DONE  {vid_name} | {stage_done_txt} | "
                    f"{infer_ms / 1000.0:.1f}s{reuse_note}"
                )
                _emit_telemetry("uploading_vaultdata", total_items=total_candidates, current_file=vid_name, file_pct=100.0, sub_step=3)

            except JobCancelled:
                raise
            except ProviderFailure as exc:
                if is_skippable_download_failure(exc):
                    job.files_failed += 1
                    job.files_skipped += 1
                    done_count += 1
                    bf_entry.update({"status": "skipped", "activePhase": "done", "skipReason": f"{exc.code}: {exc.message}", "percent": 100.0})
                    _mark_item_skipped(job, source, item, f"{exc.code}: {exc.message}")
                else:
                    raise
            except Exception as exc:
                job.files_failed += 1
                job.files_skipped += 1
                done_count += 1
                bf_entry.update({"status": "skipped", "activePhase": "done", "skipReason": str(exc), "percent": 100.0})
                job.log(f"[{idx}/{total_candidates}] [ERROR] {vid_name} | {exc}")
                _mark_item_skipped(job, source, item, str(exc), log_skip=False)
            finally:
                shutil.rmtree(item_tmp, ignore_errors=True)
    finally:
        if not dl_task.done():
            dl_task.cancel()
        try:
            await dl_task
        except (asyncio.CancelledError, Exception):
            pass
        while not ready_q.empty():
            leftover = ready_q.get_nowait()
            if isinstance(leftover, dict) and isinstance(leftover.get("item_tmp"), Path):
                shutil.rmtree(leftover["item_tmp"], ignore_errors=True)

    if expanded_folders:
        _finish_items(job, source, expanded_folders)
    _emit_telemetry("completed", active=False, total_items=total_candidates, overall_pct=100.0, sub_step=4)
    job.log(f"[AI Metadata {'GPU' if hw_has_gpu else 'CPU'}] Hoàn tất batch: {job.files_uploaded} video đã xuất metadata (tổng {time.monotonic() - t_pipeline_start:.1f}s).")
