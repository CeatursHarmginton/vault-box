from __future__ import annotations

import asyncio
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

class JobCancelled(RuntimeError):
    pass

@dataclass
class JobProgress:
    download: float = 0
    extract: float = 0
    convert: float = 0
    optimize: float = 0
    upload: float = 0

@dataclass
class JobState:
    job_id: str
    payload: dict[str, Any]
    status: str = "pending"
    step: str = "pending"
    progress: JobProgress = field(default_factory=JobProgress)
    current_file: str = ""
    last_active_file: str = ""
    active_files: dict[str, dict[str, Any]] = field(default_factory=dict)
    file_sizes: dict[str, int] = field(default_factory=dict)
    downloaded_files: set[str] = field(default_factory=set)
    uploaded_files: set[str] = field(default_factory=set)
    bytes_done: int = 0
    bytes_total: int = 0
    speed: float = 0
    logs: list[str] = field(default_factory=list)
    error: dict[str, Any] | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    cancel: bool = False
    _tick_at: float = field(default_factory=time.time)
    _tick_bytes: int = 0
    _phase: str = ""
    _phase_done: int = 0
    _phase_total: int = 0
    _phase_total_keys: set[tuple[str, str]] = field(default_factory=set)
    _phase_done_by_name: dict[str, int] = field(default_factory=dict)
    _phase_total_by_name: dict[str, int] = field(default_factory=dict)
    _file_accounted_bytes: dict[tuple[str, str], int] = field(default_factory=dict)
    files_downloaded: int = 0
    files_to_download: int = 0
    files_uploaded: int = 0
    files_skipped: int = 0
    files_failed: int = 0
    files_to_upload: int = 0
    confirm_event: threading.Event = field(default_factory=threading.Event, compare=False, hash=False)
    confirm_action: str | None = None
    preview_event: threading.Event = field(default_factory=threading.Event, compare=False, hash=False)
    preview_action: str | None = None
    _preview_approved_all: bool = field(default=False, compare=False, hash=False)
    optimized_files: list[dict[str, Any]] = field(default_factory=list)
    converted_files: list[dict[str, Any]] = field(default_factory=list)
    metadata_carryovers: list[dict[str, Any]] = field(default_factory=list)
    completed_items: list[dict[str, Any]] = field(default_factory=list)
    failed_items: list[dict[str, Any]] = field(default_factory=list)
    failed_files: list[dict[str, Any]] = field(default_factory=list)
    item_timings: dict[str, dict[str, Any]] = field(default_factory=dict)
    upscale_progress: dict[str, Any] = field(default_factory=dict)
    auth_refresh_request: dict[str, Any] | None = None
    session_refresh_request: dict[str, Any] | None = None
    session_refresh_event: threading.Event = field(default_factory=threading.Event, compare=False, hash=False)
    shared_domain_cookies: dict[str, dict[str, Any]] = field(default_factory=dict, compare=False, hash=False)
    _last_item_end_time: float | None = field(default=None, compare=False, hash=False)

    def __post_init__(self) -> None:
        if isinstance(self.payload, dict):
            pre_comp = self.payload.get("pre_completed_items")
            if isinstance(pre_comp, list) and pre_comp and not self.completed_items:
                self.completed_items = [dict(x) for x in pre_comp if isinstance(x, dict)]
            pre_opt = self.payload.get("pre_optimized_files")
            if isinstance(pre_opt, list) and pre_opt and not self.optimized_files:
                self.optimized_files = [dict(x) for x in pre_opt if isinstance(x, dict)]
            src_obj = self.payload.get("source")
            if isinstance(src_obj, dict) and isinstance(src_obj.get("shared_domain_cookies"), dict) and not self.shared_domain_cookies:
                self.shared_domain_cookies = {
                    str(dk): dict(dv)
                    for dk, dv in src_obj["shared_domain_cookies"].items()
                    if isinstance(dv, dict)
                }

    def set_upscale_progress(self, data: dict[str, Any] | None = None, *, merge: bool = True) -> None:
        if data is None:
            self.upscale_progress = {}
        elif merge and isinstance(self.upscale_progress, dict):
            self.upscale_progress = {**self.upscale_progress, **data}
        else:
            self.upscale_progress = dict(data)
        self.updated_at = time.time()

    def start_item(self, key: str, name: str = "") -> None:
        now = time.time()
        timing = {
            "startTime": now,
            "endTime": None,
            "duration": 0,
            "status": "active",
            "name": name,
        }
        self.item_timings[key] = timing
        if name and name not in self.item_timings:
            self.item_timings[name] = timing
        self.updated_at = now

    def finish_item(self, key: str, status: str = "done", name: str = "", duration: float | None = None) -> None:
        now = time.time()
        existing = self.item_timings.get(key) or (self.item_timings.get(name) if name else {}) or {}
        start_t = float(existing.get("startTime") or getattr(self, "_last_item_end_time", None) or self.created_at or (now - 1.0))
        if duration is not None and duration > 0:
            dur = round(duration, 2)
        else:
            dur = max(0.1, round(now - start_t, 2))
        extra_fields = {
            k: v for k, v in existing.items()
            if k not in ("startTime", "endTime", "duration", "status", "name")
        }
        timing = {
            **extra_fields,
            "startTime": start_t,
            "endTime": now,
            "duration": dur,
            "status": status,
            "name": name or existing.get("name", ""),
        }
        self.item_timings[key] = timing
        if name:
            self.item_timings[name] = timing
        self._last_item_end_time = now
        self.updated_at = now

    def start_file(self, name: str, phase: str = "download", size: int = 0, key: str | None = None) -> None:
        if not name:
            return
        now = time.time()
        base_name = name.replace("\\", "/").rstrip("/").split("/")[-1]
        self.current_file = base_name or name
        self.last_active_file = self.current_file
        file_info = {
            "name": base_name or name,
            "phase": phase,
            "size": size,
            "bytes_done": 0,
            "started_at": now,
        }
        self.active_files[name] = file_info
        if base_name and base_name != name:
            self.active_files[base_name] = file_info
        if key:
            self.active_files[key] = file_info
        if size > 0:
            self.file_sizes[name] = size
            if base_name:
                self.file_sizes[base_name] = size
            if key:
                self.file_sizes[key] = size
        self.updated_at = now

    def finish_file(self, name: str, phase: str = "download", size: int = 0, key: str | None = None) -> None:
        if not name:
            return
        now = time.time()
        base_name = name.replace("\\", "/").rstrip("/").split("/")[-1]
        self.active_files.pop(name, None)
        if base_name:
            self.active_files.pop(base_name, None)
        if key:
            self.active_files.pop(key, None)
        if phase == "download":
            self.downloaded_files.add(name)
            if base_name:
                self.downloaded_files.add(base_name)
            if key:
                self.downloaded_files.add(key)
        elif phase == "upload":
            self.uploaded_files.add(name)
            if base_name:
                self.uploaded_files.add(base_name)
            if key:
                self.uploaded_files.add(key)
        if size > 0:
            self.file_sizes[name] = size
            if base_name:
                self.file_sizes[base_name] = size
            if key:
                self.file_sizes[key] = size
        if self.current_file in (name, base_name, key):
            self.last_active_file = self.current_file
            if self.active_files:
                first_active = next(iter(self.active_files.values()))
                self.current_file = str(first_active.get("name") or next(iter(self.active_files.keys())))
                self.last_active_file = self.current_file or self.last_active_file
            else:
                self.current_file = ""
        self.updated_at = now

    def log(self, message: str) -> None:
        self.logs.append(message)
        self.logs = self.logs[-500:]
        self.updated_at = time.time()

    def fail_file(self, name: str, code: str, message: str) -> None:
        """Record a file the provider would not hand over, so the run can move on without it."""
        self.files_failed += 1
        self.failed_files.append({"name": name, "code": code, "message": message})
        self.failed_files = self.failed_files[-200:]
        self.log(f"[SKIP] Download failed after retries, skipping file: {name} ({message})")

    def set(self, *, status: str | None = None, step: str | None = None, current_file: str | None = None) -> None:
        changed = False
        if status and getattr(self, "_waiting_for_account", False) and status in {"running", "downloading", "uploading", "extracting", "converting", "pending"}:
            status = None
        if status and status != self.status:
            self.status = status
            changed = True
        if step and step != self.step:
            self.step = step
            changed = True
        if current_file is not None:
            self.current_file = current_file
            if current_file:
                self.last_active_file = current_file
        self.updated_at = time.time()
        if changed:
            self.save_state()

    def _compute_phase_percent(self, phase: str, done_bytes: int, total_bytes: int) -> float:
        if total_bytes <= 0:
            return float(getattr(self.progress, phase, 0) or 0)
        byte_ratio = min(1.0, max(0.0, done_bytes / total_bytes))
        expected_files = (
            self.files_to_download
            if phase == "download"
            else (self.files_to_upload if phase == "upload" else 0)
        )
        known_files = sum(1 for p, _ in self._phase_total_keys if p == phase)
        if expected_files > 1 and 0 < known_files < expected_files:
            scaled_pct = byte_ratio * (known_files / expected_files) * 100.0
            prev_pct = float(getattr(self.progress, phase, 0) or 0)
            return min(100.0, max(prev_pct, scaled_pct))
        return min(100.0, byte_ratio * 100.0)

    def add_bytes(self, n: int, total: int = 0, phase: str = "download", total_key: str | None = None) -> None:
        if phase != self._phase:
            # Phases interleave across optimize batches (download A, upload A, download B, ...).
            # Resume this phase's own running totals so the bar never restarts per batch.
            self._phase = phase
            self._phase_done = self._phase_done_by_name.get(phase, 0)
            self._phase_total = self._phase_total_by_name.get(phase, 0)
        if total_key and total:
            key = (phase, total_key)
            if key not in self._phase_total_keys:
                self._phase_total += total
                self._phase_total_keys.add(key)
        elif total and total != self._phase_total:
            self._phase_done = 0
            self._phase_total = total
        self.bytes_done += n
        self._phase_done += n
        self._phase_done_by_name[phase] = self._phase_done
        if self._phase_total:
            self.bytes_total = self._phase_total
            setattr(self.progress, phase, self._compute_phase_percent(phase, self._phase_done, self._phase_total))
            self._phase_total_by_name[phase] = self._phase_total
        matched_key = total_key or self.current_file
        if matched_key:
            base_k = matched_key.replace("\\", "/").rstrip("/").split("/")[-1]
            acc_key = (phase, base_k or matched_key)
            self._file_accounted_bytes[acc_key] = self._file_accounted_bytes.get(acc_key, 0) + n
            target_entry = self.active_files.get(matched_key) or self.active_files.get(base_k)
            if target_entry:
                target_entry["bytes_done"] = target_entry.get("bytes_done", 0) + n
                if total > 0 and not target_entry.get("size"):
                    target_entry["size"] = total
        now = time.time()
        elapsed = now - self._tick_at
        if elapsed >= 1:
            self.speed = (self.bytes_done - self._tick_bytes) / elapsed
            self._tick_at = now
            self._tick_bytes = self.bytes_done
        self.updated_at = now

    def sync_resumed_file_bytes(self, name: str, done_bytes: int, total: int = 0, phase: str = "download") -> None:
        """Reconcile byte counters when resuming an existing partial file so bytes are never double-counted."""
        if not name or done_bytes < 0:
            return
        base_k = name.replace("\\", "/").rstrip("/").split("/")[-1] or name
        acc_key = (phase, base_k)
        already_counted = self._file_accounted_bytes.get(acc_key, 0)
        delta = done_bytes - already_counted
        if phase != self._phase:
            self._phase = phase
            self._phase_done = self._phase_done_by_name.get(phase, 0)
            self._phase_total = self._phase_total_by_name.get(phase, 0)
        if total > 0:
            key = (phase, name)
            key_base = (phase, base_k)
            if key not in self._phase_total_keys and key_base not in self._phase_total_keys:
                self._phase_total += total
                self._phase_total_keys.add(key)
                if base_k != name:
                    self._phase_total_keys.add(key_base)
        if delta != 0:
            self.bytes_done = max(0, self.bytes_done + delta)
            self._phase_done = max(0, self._phase_done + delta)
            self._phase_done_by_name[phase] = self._phase_done
            self._file_accounted_bytes[acc_key] = done_bytes
            self._tick_bytes = max(0, self._tick_bytes + delta)
        if self._phase_total:
            self.bytes_total = self._phase_total
            setattr(self.progress, phase, self._compute_phase_percent(phase, self._phase_done, self._phase_total))
            self._phase_total_by_name[phase] = self._phase_total
        target_entry = self.active_files.get(name) or self.active_files.get(base_k)
        if target_entry:
            target_entry["bytes_done"] = done_bytes
            if total > 0 and not target_entry.get("size"):
                target_entry["size"] = total
        self.updated_at = time.time()

    def set_phase_progress(
        self,
        done_bytes: int = 0,
        total_bytes: int = 0,
        pct: float = 0.0,
        speed: float = 0.0,
        phase: str = "download",
    ) -> None:
        if phase != self._phase:
            self._phase = phase
        if total_bytes > 0:
            self._phase_total = total_bytes
            self.bytes_total = total_bytes
            self._phase_total_by_name[phase] = total_bytes
        if done_bytes > 0:
            self._phase_done = done_bytes
            self.bytes_done = done_bytes
            self._phase_done_by_name[phase] = done_bytes
        elif (self._phase_total > 0 or total_bytes > 0) and pct > 0:
            tot = total_bytes or self._phase_total
            calc_done = int(tot * (pct / 100.0))
            self._phase_done = calc_done
            self.bytes_done = calc_done
            self._phase_done_by_name[phase] = calc_done
        if pct > 0:
            setattr(self.progress, phase, min(100.0, pct))
        elif self._phase_total > 0:
            setattr(self.progress, phase, min(100.0, (self._phase_done / self._phase_total) * 100.0))
        if speed > 0:
            self.speed = speed
        now = time.time()
        self.updated_at = now

    def check_cancelled(self) -> None:
        if self.cancel:
            raise JobCancelled("JOB_CANCELLED")

    def update_options(self, new_options: dict[str, Any] | None) -> dict[str, Any]:
        """Update this job's transfer options in-place so running tasks see changes immediately."""
        if not isinstance(self.payload, dict):
            self.payload = {}
        cur = self.payload.get("options")
        if not isinstance(cur, dict):
            cur = {}
            self.payload["options"] = cur
        if not isinstance(new_options, dict) or not new_options:
            return cur

        alias_pairs = (
            ("extract", "unzip"),
            ("auto_skip", "autoSkip"),
            ("preserveFolderStructure", "preserve_folder_structure"),
            ("cleanupAfterFinish", "cleanup_after_finish"),
            ("parallel_download", "parallelDownload"),
            ("download_concurrency", "downloadConcurrency"),
            ("download_threads", "downloadThreads"),
            ("upload_concurrency", "uploadConcurrency"),
            ("upload_threads", "uploadThreads"),
            ("set_video_thumbnail", "setVideoThumbnail"),
            ("video_thumbnail_Time", "videoThumbnailTime"),
            ("trim_intro", "trimIntro"),
            ("trim_intro_seconds", "trimIntroSeconds"),
            ("optimize_image", "optimizeImage"),
            ("skip_broken_segments", "skipBrokenSegments"),
            ("max_skipped_segments", "maxSkippedSegments"),
            ("backup_chunk_segments", "backupChunkSegments"),
            ("backup_chunk_mb", "backupChunkMb"),
            ("backup_chunk_and_mode", "backupChunkAndMode"),
            ("backup_chunk_mode", "backupChunkMode"),
            ("transfer_strategy", "transferStrategy"),
            ("fresh_url", "freshUrl"),
            ("archive_password", "archivePassword"),
            ("archive_passwords", "archivePasswords"),
            ("auto_convert", "autoConvert"),
            ("file_filter", "fileFilter"),
            ("optimize_mode", "optimizeMode"),
            ("model_preset", "modelPreset"),
            ("target_resolution", "targetResolution"),
            ("pre_downscale_mode", "preDownscaleMode"),
            ("resource_target_pct", "resourceTargetPct"),
            ("size_profile", "sizeProfile"),
            ("encoder_choice", "encoderChoice"),
            ("torch_compile_mode", "torchCompileMode"),
            ("clean_temp_and_cache", "cleanTempAndCache"),
            ("delete_uploaded_source_in_colab", "deleteUploadedSourceInColab"),
            ("preview_seconds", "previewSeconds"),
            ("start_time", "startTime"),
            ("batch_size", "batchSize"),
            ("denoise_strength", "denoiseStrength"),
            ("use_fp16", "useFp16"),
            ("overwrite_output", "overwriteOutput"),
            ("upscale_strategy", "upscaleStrategy"),
            ("upscale_part_minutes", "upscalePartMinutes"),
            ("upscale_resume_check", "upscaleResumeCheck"),
            ("upscale_auto_clean_parts", "upscaleAutoCleanParts"),
            ("preview_before_full", "previewBeforeFull"),
            ("preview_count", "previewCount"),
            ("preview_clip_seconds", "previewClipSeconds"),
            ("preview_mode", "previewMode"),
            ("preview_timestamps", "previewTimestamps"),
            ("preview_side_by_side", "previewSideBySide"),
            ("preview_pause_confirm", "previewPauseConfirm"),
            ("autotag_preset", "autotagPreset"),
            ("autotag_min_score", "autotagMinScore"),
            ("autotag_skip_existing", "autotagSkipExisting"),
            ("autotag_auto_cut", "autotagAutoCut"),
            ("autotag_fast_copy", "autotagFastCopy"),
        )
        normalized = dict(new_options)
        for k1, k2 in alias_pairs:
            if k1 in normalized and k2 not in normalized:
                normalized[k2] = normalized[k1]
            elif k2 in normalized and k1 not in normalized:
                normalized[k1] = normalized[k2]
        if "download_concurrency" in normalized:
            normalized.setdefault("max_concurrent_items", normalized["download_concurrency"])
        if "download_threads" in normalized:
            normalized.setdefault("threads_per_item", normalized["download_threads"])
        if "upload_concurrency" in normalized:
            normalized.setdefault("upload_parallel", normalized["upload_concurrency"])
        if "backup_chunk_mode" in normalized and "backup_chunk_and_mode" not in normalized:
            is_and = str(normalized["backup_chunk_mode"]).strip().lower() == "and"
            normalized["backup_chunk_and_mode"] = is_and
            normalized["backupChunkAndMode"] = is_and

        changed_keys: list[str] = []
        primary_keys = {k1 for k1, _ in alias_pairs} | {
            "min_target_mb", "max_target_mb", "upscale", "scale", "quality", "format", "replace",
        }
        for k, v in normalized.items():
            if cur.get(k) != v and k in primary_keys:
                changed_keys.append(f"{k}={v}")

        cur.update(normalized)
        if not cur.get("auto_skip") and not cur.get("autoSkip"):
            setattr(self, "_target_checker", None)

        if changed_keys:
            summary = ", ".join(changed_keys[:8])
            if len(changed_keys) > 8:
                summary += f" (+{len(changed_keys) - 8})"
            self.log(f"[Live-Options] Đã cập nhật Transfer Options cho Job #{self.job_id}: {summary}")
        for dyn_sem in list(getattr(self, "_dynamic_semaphores", None) or []):
            try:
                dyn_sem.notify_limit_changed()
            except Exception:
                pass
        self.updated_at = time.time()
        self.save_state()
        return cur

    def view(self) -> dict[str, Any]:
        from ..utils.media_converter import is_auto_convert_enabled
        from ..video_editor.job_runner import is_video_edit_payload
        raw_options = dict(self.payload.get("options") or {}) if isinstance(self.payload, dict) else {}
        options = {
            k: v for k, v in raw_options.items()
            if k not in {"_vd_pool", "_ai_index_hints", "_vd_pool_repatriation"}
        }
        is_edit = is_video_edit_payload(self.payload if isinstance(self.payload, dict) else None)
        if is_edit:
            phases = ["download", "convert", "upload"]
        else:
            phases = ["download"]
            if options.get("extract"):
                phases.append("extract")
            if is_auto_convert_enabled(options):
                phases.append("convert")
            if options.get("optimize_image"):
                phases.append("optimize")
            phases.append("upload")
        active_files = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in list(self.active_files.items())
        }
        phase_done_vals = list(self._phase_done_by_name.values())
        phase_total_vals = list(self._phase_total_by_name.values())
        step_phase = {
            "downloading": "download",
            "uploading": "upload",
            "extracting": "extract",
            "converting": "convert",
            "optimizing": "optimize",
        }.get(str(self.step or "").lower())
        if step_phase and step_phase in self._phase_done_by_name:
            cur_phase_done = self._phase_done_by_name[step_phase]
            cur_phase_total = self._phase_total_by_name.get(step_phase, 0) or self.bytes_total
        else:
            cur_phase_done = self._phase_done or self.bytes_done
            cur_phase_total = self._phase_total or self.bytes_total
        src_items = ((self.payload.get("source") or {}).get("items") or []) if isinstance(self.payload, dict) else []
        return {
            "jobId": self.job_id,
            "jobType": "video_edit" if is_edit else str((self.payload or {}).get("mode") or "transfer"),
            "status": self.status,
            "step": self.step,
            "progress": dict(self.progress.__dict__),
            "phases": phases,
            "options": options,
            "currentFile": self.current_file,
            "lastActiveFile": self.last_active_file or self.current_file,
            "activeFiles": active_files,
            "fileSizes": dict(self.file_sizes),
            "downloadedFiles": list(self.downloaded_files),
            "uploadedFiles": list(self.uploaded_files),
            "bytesDone": cur_phase_done,
            "bytesTotal": cur_phase_total,
            "bytesOverallDone": sum(phase_done_vals) or self.bytes_done,
            "bytesOverallTotal": sum(phase_total_vals) or self.bytes_total,
            "bytesCumulative": self.bytes_done,
            "speed": self.speed,
            "logs": list(self.logs[-500:]),
            "error": self.error,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
            "filesDownloaded": self.files_downloaded,
            "filesToDownload": self.files_to_download,
            "filesUploaded": self.files_uploaded,
            "filesSkipped": self.files_skipped,
            "filesFailed": self.files_failed,
            "filesToUpload": self.files_to_upload,
            "optimizedFiles": list(self.optimized_files),
            "convertedFiles": list(self.converted_files),
            "metadataCarryovers": list(self.metadata_carryovers),
            "completedItems": list(self.completed_items),
            "failedItems": list(self.failed_items),
            "failedFiles": list(self.failed_files[-50:]),
            "itemTimings": {
                k: (dict(v) if isinstance(v, dict) else v)
                for k, v in list(self.item_timings.items())
            },
            "upscaleProgress": dict(self.upscale_progress) if isinstance(self.upscale_progress, dict) else {},
            "authRefreshRequest": dict(self.auth_refresh_request) if isinstance(self.auth_refresh_request, dict) else None,
            "sessionRefreshRequest": dict(self.session_refresh_request) if isinstance(self.session_refresh_request, dict) else None,
            "confirmAction": self.confirm_action,
            # Source item list, so the app can rebuild the per-item queue view after a
            # restart or when it reconnects to a job it did not start itself.
            "items": [dict(item) for item in list(src_items) if isinstance(item, dict)],
            "targetProvider": (self.payload.get("target") or {}).get("provider") if isinstance(self.payload, dict) else None,
            "targetAccountId": ((self.payload.get("target") or {}).get("accountId") or (self.payload.get("target") or {}).get("account_id")) if isinstance(self.payload, dict) else None,
        }

    def save_state(self) -> None:
        try:
            from ..config import JOBS_DIR
            job_dir = JOBS_DIR / self.job_id
            job_dir.mkdir(parents=True, exist_ok=True)
            state_file = job_dir / "job_state.json"
            
            safe_payload = {}
            if isinstance(self.payload, dict):
                for k, v in self.payload.items():
                    if k in ("source", "target") and isinstance(v, dict):
                        safe_payload[k] = {sk: sv for sk, sv in v.items() if sk not in ("credentials", "shared_domain_cookies")}
                    elif k == "options" and isinstance(v, dict):
                        safe_payload[k] = {ok: ov for ok, ov in v.items() if ok not in ("vbx_rmk_b64", "encrypt_rmk_b64", "password", "master_password")}
                    else:
                        safe_payload[k] = v

            data = {
                "job_id": self.job_id,
                "payload": safe_payload,
                "status": self.status,
                "step": self.step,
                "progress": self.progress.__dict__,
                "current_file": self.current_file,
                "last_active_file": self.last_active_file or self.current_file,
                "downloaded_files": list(self.downloaded_files),
                "uploaded_files": list(self.uploaded_files),
                "bytes_done": self.bytes_done,
                "bytes_total": self.bytes_total,
                "files_downloaded": self.files_downloaded,
                "files_to_download": self.files_to_download,
                "files_uploaded": self.files_uploaded,
                "files_to_upload": self.files_to_upload,
                "files_skipped": self.files_skipped,
                "files_failed": self.files_failed,
                "converted_files": self.converted_files,
                "metadata_carryovers": self.metadata_carryovers,
                "completed_items": self.completed_items,
                "failed_items": self.failed_items,
                "item_timings": self.item_timings,
                "logs": self.logs[-500:],
                "error": self.error,
                "created_at": self.created_at,
                "updated_at": self.updated_at,
            }
            state_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    @classmethod
    def load_from_state_file(cls, path: Path) -> JobState | None:
        try:
            if not path.is_file():
                return None
            data = json.loads(path.read_text(encoding="utf-8"))
            job_id = data.get("job_id") or path.parent.name
            payload = data.get("payload") or {}
            job = cls(job_id=job_id, payload=payload)
            saved_status = data.get("status", "interrupted")
            saved_step = data.get("step", "interrupted")
            if saved_status in {"running", "downloading", "uploading", "extracting", "converting", "pending"}:
                job.status = "interrupted"
                job.step = "interrupted"
                job.error = {"code": "INTERRUPTED", "message": "Local server was stopped or restarted while transfer was in progress. Click 'Resume Transfer' to continue.", "details": {}}
                job.logs = data.get("logs") or []
                job.logs.append("[System] Local server restarted while transfer was in progress. Click 'Resume Transfer' to continue.")
            else:
                job.status = saved_status
                job.step = saved_step
                job.error = data.get("error")
                job.logs = data.get("logs") or []
            job.created_at = data.get("created_at", time.time())
            job.updated_at = data.get("updated_at", time.time())
            job.current_file = data.get("current_file") or ""
            job.last_active_file = data.get("last_active_file") or job.current_file
            job.files_downloaded = data.get("files_downloaded", 0)
            job.files_to_download = data.get("files_to_download", 0)
            job.files_uploaded = data.get("files_uploaded", 0)
            job.files_to_upload = data.get("files_to_upload", 0)
            job.files_skipped = data.get("files_skipped", 0)
            job.files_failed = data.get("files_failed", 0)
            job.downloaded_files = set(data.get("downloaded_files") or [])
            job.uploaded_files = set(data.get("uploaded_files") or [])
            job.converted_files = data.get("converted_files") or []
            job.metadata_carryovers = data.get("metadata_carryovers") or []
            job.completed_items = data.get("completed_items") or []
            job.failed_items = data.get("failed_items") or []
            job.item_timings = data.get("item_timings") or {}
            job.bytes_done = data.get("bytes_done", 0)
            job.bytes_total = data.get("bytes_total", 0)
            return job
        except Exception:
            return None
