from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

from ..config import JOBS_DIR
from ..jobs.progress import JobCancelled, JobState
from ..providers import PROVIDERS
from ..providers.base import ProviderFailure, close_shared_clients, safe_name
from ..security import redact
from ..utils.media_converter import _probe_media_json
from ..utils.temp_storage import cleanup_job, job_dirs
from .ffmpeg_graph import (
    build_ffmpeg_render_args,
    build_stream_copy_plan,
    compute_timeline_duration_ms,
    select_render_strategy,
    slice_edit_spec_window,
)
from .runtime_profiler import RuntimeProfile, probe_video_runtime
from .smart_fetcher import PreparedEditorInputs, prepare_editor_inputs


def is_video_edit_payload(payload: dict[str, Any] | None) -> bool:
    if not isinstance(payload, dict):
        return False
    mode = str(payload.get("mode") or payload.get("job_type") or "").strip().lower()
    if mode in ("video_edit", "editor", "editor_render"):
        return True
    return isinstance(payload.get("editSpec"), dict)


def validate_edited_video(out_path: Path, expected_dur_sec: float, target_fmt: str) -> tuple[bool, str]:
    if not out_path.is_file():
        return False, "Rendered output file was not created"
    sz = out_path.stat().st_size
    if sz <= 0:
        return False, "Rendered output file is empty (0 bytes)"
    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        return True, "ok"

    probe = _probe_media_json(out_path)
    if not probe:
        return False, "ffprobe could not read rendered container"
    streams = probe.get("streams") or []
    v_streams = [
        s for s in streams
        if s.get("codec_type") == "video" and (s.get("disposition") or {}).get("attached_pic", 0) == 0
    ]
    if not v_streams:
        return False, "Rendered output is missing video stream"

    out_dur = 0.0
    try:
        out_dur = float((probe.get("format") or {}).get("duration") or 0.0)
    except (TypeError, ValueError):
        out_dur = 0.0

    if expected_dur_sec > 1.5 and out_dur > 0.0:
        tol = max(3.5, expected_dur_sec * 0.08)
        if abs(out_dur - expected_dur_sec) > tol:
            return False, f"Rendered duration mismatch (expected ~{expected_dur_sec:.1f}s, got {out_dur:.1f}s)"

    dec_res = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(out_path), "-t", "1", "-f", "null", "-"],
        capture_output=True,
        text=True,
        timeout=45,
    )
    if dec_res.returncode != 0:
        tail = (dec_res.stderr or "").strip()[-220:]
        return False, f"Frame decode check failed: {tail}"
    return True, "ok"


def _run_ffmpeg_with_progress_sync(
    cmd: list[str],
    total_dur_sec: float,
    cancel_check: Callable[[], None],
    on_progress: Callable[[float, float, float], None] | None = None,
    timeout_sec: float = 10800.0,
) -> tuple[int, str]:
    """
    Execute FFmpeg while parsing `-progress pipe:1` (`out_time_us`, `fps`, `speed`) in real time
    and checking `cancel_check()` every 250ms.
    """
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="ignore",
        bufsize=1,
    )
    stderr_lines: list[str] = []
    state = {"fps": 0.0, "speed_x": 0.0, "out_sec": 0.0}

    def _read_stdout() -> None:
        if not proc.stdout:
            return
        for raw in proc.stdout:
            line = raw.strip()
            if "=" not in line:
                continue
            k, _, v = line.partition("=")
            v = v.strip()
            if k == "fps":
                try:
                    state["fps"] = float(v)
                except ValueError:
                    pass
            elif k == "speed":
                m = re.match(r"^\s*([0-9.]+)\s*x", v)
                if m:
                    try:
                        state["speed_x"] = float(m.group(1))
                    except ValueError:
                        pass
            elif k in ("out_time_us", "out_time_ms"):
                try:
                    us = float(v)
                    if us >= 0:
                        state["out_sec"] = us / 1_000_000.0
                except ValueError:
                    pass
            elif k == "progress" and on_progress is not None:
                pct = 100.0 if v == "end" else min(99.5, (state["out_sec"] / max(0.1, total_dur_sec)) * 100.0)
                on_progress(max(0.0, pct), state["fps"], state["speed_x"])

    def _read_stderr() -> None:
        if not proc.stderr:
            return
        for raw in proc.stderr:
            stderr_lines.append(raw.rstrip())
            if len(stderr_lines) > 120:
                del stderr_lines[:40]

    t_out = threading.Thread(target=_read_stdout, daemon=True)
    t_err = threading.Thread(target=_read_stderr, daemon=True)
    t_out.start()
    t_err.start()

    start_ts = time.monotonic()
    try:
        while True:
            try:
                cancel_check()
            except BaseException:
                proc.kill()
                proc.wait(timeout=5)
                raise
            if (time.monotonic() - start_ts) > timeout_sec:
                proc.kill()
                proc.wait(timeout=5)
                return -1, f"FFmpeg render timed out after {int(timeout_sec)}s"
            ret = proc.poll()
            if ret is not None:
                t_out.join(timeout=2.0)
                t_err.join(timeout=2.0)
                return ret, "\n".join(stderr_lines[-30:])
            time.sleep(0.25)
    finally:
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass


async def _execute_stream_copy_pipeline(
    job: JobState,
    edit_spec: dict[str, Any],
    prepared: PreparedEditorInputs,
    work_dir: Path,
    out_path: Path,
    total_dur_sec: float,
    runtime: RuntimeProfile | None = None,
) -> tuple[bool, str]:
    plan = build_stream_copy_plan(
        edit_spec,
        prepared.asset_paths,
        work_dir / "copy_segments",
        out_path,
        asset_offsets_ms=prepared.asset_offsets_ms,
        runtime=runtime,
    )
    total_steps = len(plan.trim_steps) + 1
    for i, step in enumerate(plan.trim_steps):
        job.check_cancelled()
        job.log(f"[Stream-Copy] {step.description} ({i + 1}/{len(plan.trim_steps)})...")
        ret, err = await asyncio.to_thread(
            _run_ffmpeg_with_progress_sync,
            step.args,
            max(1.0, total_dur_sec / max(1, len(plan.trim_steps))),
            job.check_cancelled,
            None,
        )
        if ret != 0:
            return False, err or f"Trim step {i + 1} failed"
        pct = ((i + 1) / total_steps) * 90.0
        job.set_phase_progress(pct=pct, phase="convert")
        job.set_upscale_progress({"renderPct": round(pct, 1), "strategy": "stream_copy", "stage": "trimming"})

    plan.concat_list_path.write_text(plan.concat_list_content, encoding="utf-8")
    job.log("[Stream-Copy] Merging lossless segments with faststart...")
    ret, err = await asyncio.to_thread(
        _run_ffmpeg_with_progress_sync,
        plan.concat_args,
        total_dur_sec,
        job.check_cancelled,
        None,
    )
    if ret != 0:
        return False, err or "Stream copy concat failed"
    return validate_edited_video(out_path, total_dur_sec, str((edit_spec.get("output") or {}).get("format") or "mp4"))


async def _execute_parallel_chunked_pipeline(
    job: JobState,
    edit_spec: dict[str, Any],
    prepared: PreparedEditorInputs,
    work_dir: Path,
    out_path: Path,
    runtime: RuntimeProfile,
    total_dur_ms: float,
) -> tuple[bool, str]:
    workers = max(2, runtime.recommended_chunk_workers)
    chunk_dir = work_dir / "parallel_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    fmt = str((edit_spec.get("output") or {}).get("format") or "mp4").lower()
    chunk_dur_ms = total_dur_ms / workers

    chunk_pcts = [0.0] * workers
    chunk_speeds = [0.0] * workers
    chunk_fps = [0.0] * workers
    prog_lock = threading.Lock()

    mode_desc = f"Dual/Multi-GPU ({runtime.gpu_count}x {runtime.gpu_name})" if runtime.gpu_count >= 2 else f"High-Core CPU ({workers} parallel workers on {runtime.cpu_cores} vCPUs)"
    job.log(f"[Parallel-Render] Splitting {total_dur_ms/1000:.1f}s timeline into {workers} chunks ({mode_desc})...")

    async def _render_chunk(idx: int) -> tuple[int, Path, int, str]:
        w_start = idx * chunk_dur_ms
        w_end = total_dur_ms if idx == workers - 1 else (idx + 1) * chunk_dur_ms
        sub_spec = slice_edit_spec_window(edit_spec, w_start, w_end)
        chunk_file = chunk_dir / f"chunk_{idx:03d}.{fmt}"
        gpu_idx = (idx % runtime.gpu_count) if (runtime.has_nvenc and runtime.gpu_count >= 2) else None
        cmd = build_ffmpeg_render_args(
            sub_spec,
            prepared.asset_paths,
            chunk_file,
            runtime,
            asset_offsets_ms=prepared.asset_offsets_ms,
            force_cpu=not runtime.has_nvenc,
            allow_cuda_decode=runtime.cuda_hwaccel,
            gpu_index=gpu_idx,
            progress_pipe=True,
        )

        def _on_chunk_prog(pct: float, fps: float, spd: float) -> None:
            with prog_lock:
                chunk_pcts[idx] = pct
                chunk_fps[idx] = fps
                chunk_speeds[idx] = spd
                avg_pct = sum(chunk_pcts) / workers
                tot_fps = sum(chunk_fps)
                tot_spd = sum(chunk_speeds)
            job.set_phase_progress(pct=min(96.0, avg_pct * 0.96), phase="convert")
            job.set_upscale_progress({
                "renderPct": round(min(96.0, avg_pct * 0.96), 1),
                "fps": round(tot_fps, 1),
                "speedX": round(tot_spd, 2),
                "strategy": "parallel_chunked",
                "workers": workers,
                "runtimeTier": runtime.tier,
            })

        ret, err = await asyncio.to_thread(
            _run_ffmpeg_with_progress_sync,
            cmd,
            max(0.5, (w_end - w_start) / 1000.0),
            job.check_cancelled,
            _on_chunk_prog,
        )
        return idx, chunk_file, ret, err

    results = await asyncio.gather(*(_render_chunk(i) for i in range(workers)))
    ordered_files: list[Path] = []
    for idx, c_file, ret, err in sorted(results, key=lambda r: r[0]):
        if ret != 0 or not c_file.is_file():
            return False, f"Chunk #{idx + 1} failed: {err}"
        ordered_files.append(c_file)

    concat_txt = chunk_dir / "chunks_concat.txt"
    concat_txt.write_text(
        "\n".join(f"file '{p.resolve().as_posix().replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'" for p in ordered_files) + "\n",
        encoding="utf-8",
    )
    stitch_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "concat", "-safe", "0",
        "-i", str(concat_txt),
        "-c", "copy",
    ]
    if fmt in ("mp4", "mov"):
        stitch_cmd.extend(["-movflags", "+faststart"])
    stitch_cmd.append(str(out_path))

    job.log(f"[Parallel-Render] Stitching {len(ordered_files)} rendered chunks losslessly...")
    ret, err = await asyncio.to_thread(
        _run_ffmpeg_with_progress_sync,
        stitch_cmd,
        total_dur_ms / 1000.0,
        job.check_cancelled,
        None,
    )
    if ret != 0:
        return False, f"Chunk stitch failed: {err}"
    return validate_edited_video(out_path, total_dur_ms / 1000.0, fmt)


async def _execute_single_pass_pipeline(
    job: JobState,
    edit_spec: dict[str, Any],
    prepared: PreparedEditorInputs,
    out_path: Path,
    runtime: RuntimeProfile,
    total_dur_sec: float,
    *,
    force_cpu: bool = False,
    allow_cuda_decode: bool = True,
    label: str = "GPU/CPU Render",
) -> tuple[bool, str]:
    cmd = build_ffmpeg_render_args(
        edit_spec,
        prepared.asset_paths,
        out_path,
        runtime,
        asset_offsets_ms=prepared.asset_offsets_ms,
        force_cpu=force_cpu,
        allow_cuda_decode=allow_cuda_decode,
        progress_pipe=True,
    )
    enc_idx = cmd.index("-c:v") + 1 if "-c:v" in cmd else -1
    encoder_name = cmd[enc_idx] if 0 < enc_idx < len(cmd) else ("libx264" if force_cpu else "auto")
    job.log(f"[Render] Starting {label} (encoder={encoder_name}, runtime={runtime.summary_label})...")

    def _on_prog(pct: float, fps: float, spd: float) -> None:
        rem_sec = max(0.0, (total_dur_sec * (1.0 - pct / 100.0)) / max(0.05, spd)) if spd > 0 else 0.0
        job.set_phase_progress(pct=pct, phase="convert")
        job.set_upscale_progress({
            "renderPct": round(pct, 1),
            "fps": round(fps, 1),
            "speedX": round(spd, 2),
            "etaSeconds": int(round(rem_sec)),
            "encoder": encoder_name,
            "runtimeTier": runtime.tier,
            "runtimeLabel": runtime.summary_label,
        })

    ret, err = await asyncio.to_thread(
        _run_ffmpeg_with_progress_sync,
        cmd,
        total_dur_sec,
        job.check_cancelled,
        _on_prog,
    )
    if ret != 0:
        return False, err or f"{label} exited with code {ret}"
    fmt = str((edit_spec.get("output") or {}).get("format") or "mp4")
    return validate_edited_video(out_path, total_dur_sec, fmt)


async def run_video_edit_job(job: JobState) -> None:
    """
    Full Colab execution lifecycle for `mode == 'video_edit'`:
      Phase 1 (download) -> Phase 2 (convert/render) -> Phase 3 (upload / stage output).
    """
    dirs = job_dirs(job.job_id)
    payload = job.payload or {}
    options = payload.setdefault("options", {}) if isinstance(payload.get("options"), dict) else {}
    edit_spec = payload.get("editSpec") or {}
    target = payload.get("target") or {}

    try:
        from ..providers.drive import _track_drive_job
        _track_drive_job(job)
        runtime = await asyncio.to_thread(probe_video_runtime, False, dirs["work"])
        job.log(f"[Runtime] Detected Colab environment: {runtime.summary_label}")
        if not runtime.ffmpeg_available:
            raise ProviderFailure("FFMPEG_MISSING", "FFmpeg is not installed on this Colab worker.")

        output_cfg = edit_spec.get("output") or {}
        fmt = str(output_cfg.get("format") or "mp4").lower().lstrip(".")
        raw_out_name = str(output_cfg.get("filename") or payload.get("outputName") or f"edited_video.{fmt}").strip()
        if not raw_out_name.lower().endswith(f".{fmt}"):
            raw_out_name = f"{Path(raw_out_name).stem}.{fmt}"
        out_filename = safe_name(raw_out_name)
        temp_render_path = dirs["output"] / out_filename

        # ── Phase 1: Smart Source Preparation (skip if staged output already exists for upload retry) ──
        resume_upload_only = bool(options.get("retryUploadOnly")) and (
            temp_render_path.is_file() or (JOBS_DIR / job.job_id / "exports" / out_filename).is_file()
        )
        if resume_upload_only:
            staged_cand = JOBS_DIR / job.job_id / "exports" / out_filename
            if not temp_render_path.is_file() and staged_cand.is_file():
                temp_render_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(staged_cand, temp_render_path)
            final_size = temp_render_path.stat().st_size
            job.set_phase_progress(pct=100.0, phase="download")
            job.set_phase_progress(pct=100.0, phase="convert")
            job.log(f"[Retry Upload] Reusing rendered '{out_filename}' ({final_size / (1024**2):.2f} MB) without re-rendering!")
        else:
            job.set(status="running", step="downloading", current_file=out_filename)
            prepared = await prepare_editor_inputs(job, dirs, edit_spec, runtime)
            job.set_phase_progress(pct=100.0, phase="download")

            # ── Phase 2: Adaptive Multi-Runtime Video Render ─────────────────────
            job.check_cancelled()
            job.set(status="running", step="converting", current_file=out_filename)
            total_dur_ms = compute_timeline_duration_ms(edit_spec)
            total_dur_sec = max(0.1, total_dur_ms / 1000.0)

            strategy = select_render_strategy(edit_spec, runtime, prepared.media_probes)
            job.log(f"[Strategy] Selected pipeline '{strategy}' for {total_dur_sec:.1f}s timeline -> {out_filename}")
            job.set_upscale_progress({
                "renderPct": 0.0,
                "strategy": strategy,
                "runtimeTier": runtime.tier,
                "runtimeLabel": runtime.summary_label,
            })

            render_t0 = time.monotonic()
            ok = False
            last_err = ""

            if strategy == "stream_copy":
                ok, last_err = await _execute_stream_copy_pipeline(
                    job, edit_spec, prepared, dirs["work"], temp_render_path, total_dur_sec, runtime=runtime
                )
                if not ok:
                    job.log(f"[Fallback] Lossless Stream Copy could not be used ({last_err[:160]}). Switching to full hardware/CPU render...")
                    temp_render_path.unlink(missing_ok=True)

            if not ok and strategy == "parallel_chunked":
                ok, last_err = await _execute_parallel_chunked_pipeline(
                    job, edit_spec, prepared, dirs["work"], temp_render_path, runtime, total_dur_ms
                )
                if not ok:
                    job.log(f"[Fallback] Parallel chunked render failed ({last_err[:160]}). Retrying single-pass render...")
                    temp_render_path.unlink(missing_ok=True)

            if not ok and runtime.has_nvenc and str(output_cfg.get("runtimePreference") or "auto").lower() != "cpu_only":
                ok, last_err = await _execute_single_pass_pipeline(
                    job,
                    edit_spec,
                    prepared,
                    temp_render_path,
                    runtime,
                    total_dur_sec,
                    force_cpu=False,
                    allow_cuda_decode=runtime.cuda_hwaccel,
                    label="Hardware NVENC + CUDA",
                )
                if not ok and runtime.cuda_hwaccel:
                    job.log(f"[Fallback] CUDA hardware decode encountered stream issue ({last_err[:140]}). Retrying CPU Decode + NVENC...")
                    temp_render_path.unlink(missing_ok=True)
                    ok, last_err = await _execute_single_pass_pipeline(
                        job,
                        edit_spec,
                        prepared,
                        temp_render_path,
                        runtime,
                        total_dur_sec,
                        force_cpu=False,
                        allow_cuda_decode=False,
                        label="CPU Decode + Hardware NVENC",
                    )
                if not ok:
                    job.log(f"[Fallback] NVENC pipeline failed ({last_err[:140]}). Falling back to universal CPU encoder...")
                    temp_render_path.unlink(missing_ok=True)

            if not ok:
                ok, last_err = await _execute_single_pass_pipeline(
                    job,
                    edit_spec,
                    prepared,
                    temp_render_path,
                    runtime,
                    total_dur_sec,
                    force_cpu=True,
                    allow_cuda_decode=False,
                    label="Optimized CPU Render",
                )

            if not ok or not temp_render_path.is_file():
                raise ProviderFailure("RENDER_FAILED", f"Video render failed: {last_err or 'unknown FFmpeg error'}")

            render_elapsed = max(0.1, time.monotonic() - render_t0)
            final_size = temp_render_path.stat().st_size
            job.set_phase_progress(pct=100.0, phase="convert")
            job.set_upscale_progress({
                "renderPct": 100.0,
                "etaSeconds": 0,
                "stagedExportFilename": out_filename,
                "stagedExportSize": final_size,
            })
            job.converted_files.append({
                "category": "video",
                "source_name": "timeline",
                "output_name": out_filename,
                "target_format": fmt,
                "converted_size": final_size,
                "render_seconds": round(render_elapsed, 2),
                "runtime_tier": runtime.tier,
                "validated": True,
            })
            job.log(
                f"[Render] Completed '{out_filename}' ({final_size / (1024**2):.2f} MB) in {render_elapsed:.1f}s ({total_dur_sec / render_elapsed:.2f}x realtime)!"
            )

            # Always keep a staged export copy on Colab so failed uploads can retry or be direct-downloaded
            export_stage_dir = JOBS_DIR / job.job_id / "exports"
            export_stage_dir.mkdir(parents=True, exist_ok=True)
            staged_output_file: Path = export_stage_dir / out_filename
            if temp_render_path.resolve() != staged_output_file.resolve():
                shutil.copy2(temp_render_path, staged_output_file)

            # Fast-regenerate preview sheet, storyboard, and preview clip (no ONNX) when source had AI metadata
            remapped_ai_meta = options.get("remappedAiMetadata")
            staged_ai_meta = False
            if isinstance(remapped_ai_meta, dict) and remapped_ai_meta:
                try:
                    import base64
                    import json as _json
                    from ..ai_autotag import _fast_extract_preview_and_storyboard_only, encode_vbsheet_bytes

                    out_probe = _probe_media_json(temp_render_path) or {}
                    v_st = next(
                        (s for s in (out_probe.get("streams") or []) if s.get("codec_type") == "video"),
                        {},
                    )
                    out_dur_ms = int(round(float((out_probe.get("format") or {}).get("duration") or total_dur_sec) * 1000.0))
                    out_w = int(v_st.get("width") or (remapped_ai_meta.get("videoMeta") or {}).get("width") or 640)
                    out_h = int(v_st.get("height") or (remapped_ai_meta.get("videoMeta") or {}).get("height") or 360)
                    fast_out = await asyncio.to_thread(
                        _fast_extract_preview_and_storyboard_only,
                        str(temp_render_path),
                        meta={"width": out_w, "height": out_h},
                        duration_ms=max(1000, out_dur_ms),
                        include_preview=True,
                        include_storyboard=True,
                        include_preview_clip=True,
                        include_preview_clip_audio=True,
                        existing_segments=remapped_ai_meta.get("segments") if isinstance(remapped_ai_meta.get("segments"), list) else None,
                    )
                    sheet_b64 = fast_out.pop("_sheetBytesBase64", "")
                    sb_b64 = fast_out.pop("_storyboardBytesBase64", "")
                    pclip_b64 = fast_out.pop("_previewClipBytesBase64", "")
                    if sheet_b64:
                        (export_stage_dir / "_vb_edit_sheet.bin").write_bytes(encode_vbsheet_bytes(base64.b64decode(sheet_b64)))
                    if sb_b64:
                        (export_stage_dir / "_vb_edit_storyboard.bin").write_bytes(encode_vbsheet_bytes(base64.b64decode(sb_b64)))
                    if pclip_b64:
                        (export_stage_dir / "_vb_edit_preview_clip.mp4").write_bytes(base64.b64decode(pclip_b64))
                    (export_stage_dir / "_vb_edit_ai_meta.json").write_text(
                        _json.dumps({
                            "durationMs": fast_out.get("durationMs") or out_dur_ms,
                            "videoMeta": fast_out.get("videoMeta") or {},
                            "keyFrames": fast_out.get("keyFrames"),
                            "storyboard": fast_out.get("storyboard"),
                            "previewClip": fast_out.get("previewClip"),
                        }, ensure_ascii=False),
                        encoding="utf-8",
                    )
                    staged_ai_meta = True
                    job.log("[AI Metadata] Preserved AI rating & fast-regenerated preview/storyboard/clip.")
                except Exception as ai_exc:
                    job.log(f"[AI Metadata] Fast post-edit metadata extraction skipped: {ai_exc}")

        # ── Phase 3: Upload Result to Cloud Target (if configured) ───────────
        target_prov = str(target.get("provider") or "").strip().lower()
        if target_prov and target_prov != "local":
            dst = PROVIDERS.get(target_prov)
            if not dst:
                raise ProviderFailure("UNKNOWN_PROVIDER", f"Unknown target provider '{target_prov}'")
            job.check_cancelled()
            job.set(status="running", step="uploading", current_file=out_filename)
            job.files_to_upload = 1
            job.start_file(out_filename, phase="upload", size=final_size)

            target_folder = dict(target.get("folder") or {})
            target_ref = {
                **target_folder,
                "id": str(target_folder.get("id") or target_folder.get("path") or ""),
                "path": str(target_folder.get("path") or target_folder.get("id") or "/"),
                "relative_path": out_filename,
            }
            creds = target.get("credentials") or {}
            upload_res = await dst.upload_file(creds, temp_render_path, target_ref, job)
            job.finish_file(out_filename, phase="upload", size=final_size)
            job.files_uploaded = 1
            job.uploaded_files.add(out_filename)
            job.set_phase_progress(pct=100.0, phase="upload")
            job.completed_items.append({
                "name": out_filename,
                "size": final_size,
                "provider": target_prov,
                "accountId": target.get("accountId") or target.get("account_id"),
                "folderId": target_ref["id"],
                "uploadResult": upload_res if isinstance(upload_res, dict) else {},
            })
            job.log(f"[Upload] Uploaded rendered video '{out_filename}' to {target_prov} successfully!")
        else:
            job.set_phase_progress(pct=100.0, phase="upload")
            job.log(f"[Export] Rendered video '{out_filename}' staged for direct PC download.")

        job.set(status="completed", step="completed", current_file="")

    except JobCancelled:
        job.set(status="cancelled", step="cancelled")
        job.log("[Cancelled] Video edit render job cancelled by user.")
    except ProviderFailure as exc:
        job.error = {"code": exc.code, "message": exc.message, "details": redact(exc.details)}
        job.set(status="failed", step="failed")
        job.log(f"[ERROR] {exc.code}: {exc.message}")
    except Exception as exc:
        job.error = {"code": "RENDER_ERROR", "message": str(exc), "details": {}}
        job.set(status="failed", step="failed")
        job.log(f"[ERROR] Unexpected error during video render: {exc}")
    finally:
        await close_shared_clients()
        if job.status == "completed" and options.get("cleanupAfterFinish", True):
            if options.get("download_to_pc") or str((target or {}).get("provider") or "").lower() == "local" or locals().get("staged_ai_meta"):
                for sub_k in ("input", "work", "output"):
                    shutil.rmtree(dirs[sub_k], ignore_errors=True)
            else:
                cleanup_job(job.job_id)
        if isinstance(job.payload, dict):
            for side in ("source", "target"):
                if isinstance(job.payload.get(side), dict):
                    job.payload[side].pop("credentials", None)
                    for it in job.payload[side].get("items") or []:
                        if isinstance(it, dict):
                            it.pop("credentials", None)
            job.payload.pop("inlineAssets", None)
            if isinstance(job.payload.get("editSpec"), dict):
                job.payload["editSpec"].pop("inlineAssets", None)
        job.save_state()
