from __future__ import annotations

import asyncio
import shutil
import time
import unicodedata
from pathlib import Path, PurePosixPath
from typing import Any

from ..extract.extractor import extract_archives, is_archive_name
from ..config import FOLDER_DOWNLOAD_CONCURRENCY, IS_KAGGLE, UPLOAD_FILE_CONCURRENCY
from ..providers import PROVIDERS
from ..providers.base import ProviderFailure, close_shared_clients, dict_lock, download_with_retry, is_skippable_download_failure, safe_name
from ..security import redact
from ..utils.ai_upscaler import is_upscaled_filename
from ..utils.image_optimizer import VIDEO_EXTENSIONS
from ..utils.media_converter import (
    convert_directory,
    is_auto_convert_enabled,
    is_file_filter_enabled,
    parse_file_filter,
    resolve_conversion_decision,
    resolve_conversion_target,
    should_download_file_item,
)
from ..utils.temp_storage import cleanup_job, job_dirs
from .progress import JobCancelled, JobState

CONFIRM_TIMEOUT_SECONDS = 120
COLAB_DEFAULT_FREE_BYTES = 80 * 1024 ** 3
MIN_FREE_DISK_BYTES = 5 * 1024 ** 3  # 5 GB safety reserve

def _get_free_disk_bytes(path: Path) -> int:
    try:
        return shutil.disk_usage(path).free
    except Exception:
        return COLAB_DEFAULT_FREE_BYTES

def _is_disk_low(path: Path, needed_bytes: int = 0, min_reserve: int = MIN_FREE_DISK_BYTES) -> bool:
    free = _get_free_disk_bytes(path)
    return free < (min_reserve + max(0, needed_bytes))

def _should_process_video_thumbnails(options: dict[str, Any], payload: dict[str, Any] | None = None) -> bool:
    payload = payload or {}
    is_opt = bool(
        options.get("optimize_image")
        or options.get("is_optimize_page")
        or payload.get("is_optimize_page")
        or payload.get("job_type") == "optimize"
        or payload.get("mode") == "optimize"
    )
    if is_opt:
        return False
    return bool(options.get("set_video_thumbnail", False) or options.get("trim_intro", False))


def _is_auto_skip_enabled(options: dict[str, Any] | None) -> bool:
    opts = options or {}
    return bool(opts.get("auto_skip") or opts.get("autoSkip"))


def _filter_file_items_for_download(
    job: JobState,
    source: dict[str, Any],
    file_items: list[dict[str, Any]],
    options: dict[str, Any] | None,
    *,
    mark_completed: bool = True,
) -> list[dict[str, Any]]:
    if not file_items or not is_file_filter_enabled(options):
        return file_items
    kept: list[dict[str, Any]] = []
    skipped_items: list[dict[str, Any]] = []
    for it in file_items:
        if should_download_file_item(it, options):
            kept.append(it)
        else:
            it_label = str(it.get("_relative_path") or _item_name(it))
            job.files_skipped += 1
            job.log(f"[File-Filter] Skipped file excluded by filter: {it_label}")
            if mark_completed and not it.get("_parent_folder"):
                skipped_items.append(it)
    if skipped_items:
        _finish_items(job, source, skipped_items)
    return kept


async def _run_auto_convert_stage(
    job: JobState,
    input_root: Path,
    output_parent_dir: Path,
    outputs: list[Path],
    options: dict[str, Any],
    source: dict[str, Any],
    fallback_items: list[dict[str, Any]] | None = None,
) -> tuple[Path, list[Path]]:
    live_opts = _live_options(job, options)
    if not is_auto_convert_enabled(live_opts):
        return input_root, outputs

    job.set(status="running", step="converting")
    conv_dest = output_parent_dir / "converted"
    conv_dest.mkdir(parents=True, exist_ok=True)
    summary = await asyncio.to_thread(
        convert_directory,
        input_root,
        conv_dest,
        live_opts,
        job,
        cancel_check=job.check_cancelled,
    )
    job.converted_files.extend(summary.get("converted") or [])
    failed_list = summary.get("failed") or []
    if failed_list:
        source_refs = getattr(job, "_source_refs", None) or {}
        for fail_entry in failed_list:
            job.files_failed += 1
            job.files_skipped += 1
            src_p_str = str(fail_entry.get("source_path") or "")
            ref_item = source_refs.get(src_p_str)
            if ref_item is None and fallback_items and len(fallback_items) == 1:
                ref_item = fallback_items[0]
            if isinstance(ref_item, dict):
                _mark_item_skipped(
                    job,
                    source,
                    ref_item,
                    f"Conversion/validation failed: {fail_entry.get('error') or 'invalid output'}",
                )
    valid_outputs = summary.get("outputs") or []
    return conv_dest, valid_outputs


def _norm_check_name(name: str) -> str:
    return unicodedata.normalize("NFC", str(name or "").strip()).casefold()


def _norm_check_file_name(name: str, *, case_sensitive: bool = True) -> str:
    cleaned = unicodedata.normalize("NFC", str(name or "").strip())
    return cleaned if case_sensitive else cleaned.casefold()


def _parse_optional_size(raw: Any) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, str) and not raw.strip():
        return None
    try:
        val = int(raw)
        return val if val >= 0 else None
    except (TypeError, ValueError):
        return None


def _matches_target_size(
    target_sizes: list[int | None],
    expected_size: int | None,
    *,
    transforms_size: bool = False,
) -> bool:
    if not target_sizes:
        return False
    if expected_size is not None and expected_size > 0:
        if transforms_size:
            return any(sz is None or sz > 0 for sz in target_sizes)
        return any(sz is None or sz == expected_size for sz in target_sizes)
    return any(sz is None or sz > 0 for sz in target_sizes)


class _TargetFileChecker:
    """Lazily lists and caches target directories to check whether individual files already exist at destination."""

    def __init__(self, dst: Any, target: dict[str, Any], options: dict[str, Any] | None = None, job: JobState | None = None) -> None:
        self.dst = dst
        self.target = target
        self.options = options or {}
        self.job = job
        self._dir_cache: dict[str, tuple[dict[str, list[int | None]], dict[str, list[str]]]] = {}
        self._dir_file_items: dict[str, dict[str, dict[str, Any]]] = {}
        self._dir_locks: dict[str, asyncio.Lock] = {}
        self._uploaded_rel_sizes: dict[str, list[int | None]] = {}

    def _live_target(self) -> dict[str, Any]:
        if self.job is not None and isinstance(getattr(self.job, "payload", None), dict):
            live_t = self.job.payload.get("target")
            if isinstance(live_t, dict) and live_t:
                return live_t
        return self.target

    def _case_sensitive_files(self) -> bool:
        live_t = self._live_target()
        provider = str(live_t.get("provider") or self.target.get("provider") or "").strip().lower()
        return not (provider == "local" and os.name == "nt")

    @staticmethod
    def _add_sub_id(mapping: dict[str, list[str]], key: str, sub_id: str) -> None:
        if not key or not sub_id:
            return
        bucket = mapping.setdefault(key, [])
        if sub_id not in bucket:
            bucket.append(sub_id)

    @staticmethod
    def _add_file_size(mapping: dict[str, list[int | None]], key: str, size: int | None) -> None:
        if not key:
            return
        bucket = mapping.setdefault(key, [])
        if size not in bucket:
            bucket.append(size)

    async def _list_dir(self, folder_id: str) -> tuple[dict[str, list[int | None]], dict[str, list[str]]]:
        norm_id = str(folder_id or "/").strip() or "/"
        if norm_id.startswith("id:"):
            norm_id = norm_id[3:].strip() or "/"
        if norm_id in self._dir_cache:
            return self._dir_cache[norm_id]
        async with dict_lock(self._dir_locks, norm_id):
            if norm_id in self._dir_cache:
                return self._dir_cache[norm_id]
            live_t = self._live_target()
            active_dst = PROVIDERS.get(str(live_t.get("provider") or self.target.get("provider") or "").lower(), self.dst)
            case_sensitive = self._case_sensitive_files()
            files_map: dict[str, list[int | None]] = {}
            dir_items_map: dict[str, dict[str, Any]] = {}
            subfolders_map: dict[str, list[str]] = {}
            list_succeeded = True
            if hasattr(active_dst, "list_files"):
                last_exc: Exception | None = None
                res: Any = None
                for attempt in range(3):
                    try:
                        creds = live_t.get("credentials") or self.target.get("credentials") or {}
                        res = await active_dst.list_files(creds, norm_id)
                        last_exc = None
                        break
                    except Exception as exc:
                        last_exc = exc
                        if attempt < 2:
                            await asyncio.sleep(0.6 * (attempt + 1))
                if last_exc is not None:
                    list_succeeded = False
                    if self.job is not None:
                        self.job.log(f"[Auto-Skip] Cảnh báo: Không thể đọc danh sách thư mục đích ({norm_id[:48]}): {last_exc}")
                else:
                    items = (res or {}).get("items") or (res or {}).get("files") or []
                    for it in items:
                        if not isinstance(it, dict):
                            continue
                        raw_name = str(it.get("name") or it.get("server_filename") or it.get("path") or "").strip()
                        if not raw_name:
                            continue
                        base_name = PurePosixPath(raw_name.replace("\\", "/")).name
                        if not base_name:
                            continue
                        is_dir = bool(it.get("type") == "folder" or it.get("is_folder") or it.get("isdir"))
                        if is_dir:
                            if base_name.lower().endswith(("__backup_resume", "__upscale_resume")):
                                continue
                            sub_id = str(it.get("id") or it.get("path") or "").strip()
                            if sub_id:
                                self._add_sub_id(subfolders_map, _norm_check_name(base_name), sub_id)
                                self._add_sub_id(subfolders_map, _norm_check_name(safe_name(base_name, is_dir=True)), sub_id)
                                self._add_sub_id(subfolders_map, _norm_check_name(safe_name(base_name)), sub_id)
                        else:
                            if base_name.lower().endswith(("__backup_resume", "__upscale_resume")) or base_name.lower().startswith("_resume_manifest"):
                                continue
                            item_size = _parse_optional_size(it.get("size"))
                            n_base = _norm_check_file_name(base_name, case_sensitive=case_sensitive)
                            n_safe = _norm_check_file_name(safe_name(base_name), case_sensitive=case_sensitive)
                            self._add_file_size(files_map, n_base, item_size)
                            self._add_file_size(files_map, n_safe, item_size)
                            it_copy = dict(it)
                            dir_items_map.setdefault(n_base, it_copy)
                            dir_items_map.setdefault(n_safe, it_copy)
            if list_succeeded:
                self._dir_cache[norm_id] = (files_map, subfolders_map)
                self._dir_file_items[norm_id] = dir_items_map
            return files_map, subfolders_map

    async def _exists_in_dir_path(
        self,
        root_id: str,
        dir_parts: list[str],
        candidate_names: set[str],
        *,
        expected_size: int | None = None,
        transforms_size: bool = False,
    ) -> bool:
        clean_parts = [p for p in dir_parts if p and p not in (".", "..")]

        async def _walk(curr_id: str, depth: int) -> bool:
            if depth >= len(clean_parts):
                files_map, _ = await self._list_dir(curr_id)
                for cand in candidate_names:
                    target_sizes = files_map.get(cand)
                    if target_sizes and _matches_target_size(target_sizes, expected_size, transforms_size=transforms_size):
                        return True
                return False
            part = clean_parts[depth]
            _, subfolders = await self._list_dir(curr_id)
            matched_ids: list[str] = []
            for k in (
                _norm_check_name(part),
                _norm_check_name(safe_name(part, is_dir=True)),
                _norm_check_name(safe_name(part)),
            ):
                for sid in subfolders.get(k) or []:
                    if sid not in matched_ids:
                        matched_ids.append(sid)
            for next_id in matched_ids:
                if await _walk(next_id, depth + 1):
                    return True
            return False

        return await _walk(root_id, 0)

    def _normalize_full_rel_key(self, dir_parts: list[str], file_name: str) -> str:
        norm_dirs = [_norm_check_name(safe_name(p, is_dir=True)) for p in dir_parts if p and p not in (".", "..")]
        norm_file = _norm_check_file_name(safe_name(file_name), case_sensitive=self._case_sensitive_files())
        return "/".join([*norm_dirs, norm_file])

    def record_uploaded(
        self,
        rel_path: str,
        options: dict[str, Any] | None = None,
        *,
        size: int | None = None,
        already_prefixed: bool = False,
    ) -> None:
        opts = options if options is not None else self.options
        clean_rel = str(rel_path or "").replace("\\", "/").strip("/")
        if not already_prefixed:
            prefix = str(opts.get("upload_prefix") or "").replace("\\", "/").strip("/")
            if prefix:
                clean_rel = f"{prefix}/{clean_rel}".strip("/")
        parts = [p for p in clean_rel.split("/") if p and p not in (".", "..")]
        if not parts:
            return
        dir_parts, file_name = parts[:-1], parts[-1]
        case_sensitive = self._case_sensitive_files()
        norm_size = _parse_optional_size(size)
        self._add_file_size(self._uploaded_rel_sizes, self._normalize_full_rel_key(dir_parts, file_name), norm_size)
        # Also update root dir cache immediately when uploading directly to root_id
        if not dir_parts:
            live_t = self._live_target()
            target_folder_obj = live_t.get("folder") or {}
            root_id = str(target_folder_obj.get("id") or target_folder_obj.get("path") or "/").strip() or "/"
            if root_id.startswith("id:"):
                root_id = root_id[3:].strip() or "/"
            if root_id in self._dir_cache:
                files_map, _ = self._dir_cache[root_id]
                self._add_file_size(files_map, _norm_check_file_name(file_name, case_sensitive=case_sensitive), norm_size)
                self._add_file_size(files_map, _norm_check_file_name(safe_name(file_name), case_sensitive=case_sensitive), norm_size)

    async def relative_path_exists(
        self,
        rel_path: str,
        options: dict[str, Any] | None = None,
        *,
        expected_size: int | None = None,
        already_prefixed: bool = False,
    ) -> bool:
        opts = options if options is not None else self.options
        clean_rel = str(rel_path or "").replace("\\", "/").strip("/")
        if not already_prefixed:
            prefix = str(opts.get("upload_prefix") or "").replace("\\", "/").strip("/")
            if prefix:
                clean_rel = f"{prefix}/{clean_rel}".strip("/")
        parts = [p for p in clean_rel.split("/") if p and p not in (".", "..")]
        if not parts:
            return False
        dir_parts, file_name = parts[:-1], parts[-1]
        norm_expected = _parse_optional_size(expected_size)
        uploaded_sizes = self._uploaded_rel_sizes.get(self._normalize_full_rel_key(dir_parts, file_name))
        if uploaded_sizes and _matches_target_size(uploaded_sizes, norm_expected, transforms_size=False):
            return True
        live_t = self._live_target()
        target_folder_obj = live_t.get("folder") or {}
        root_id = str(target_folder_obj.get("id") or target_folder_obj.get("path") or "/").strip() or "/"
        case_sensitive = self._case_sensitive_files()
        cand_names = {
            _norm_check_file_name(file_name, case_sensitive=case_sensitive),
            _norm_check_file_name(safe_name(file_name), case_sensitive=case_sensitive),
        }
        cand_names.discard("")
        if not cand_names:
            return False
        return await self._exists_in_dir_path(
            root_id,
            dir_parts,
            cand_names,
            expected_size=norm_expected,
            transforms_size=False,
        )

    async def get_relative_file_item(
        self,
        rel_path: str,
        options: dict[str, Any] | None = None,
        *,
        already_prefixed: bool = False,
    ) -> dict[str, Any] | None:
        opts = options if options is not None else self.options
        clean_rel = str(rel_path or "").replace("\\", "/").strip("/")
        if not already_prefixed:
            prefix = str(opts.get("upload_prefix") or "").replace("\\", "/").strip("/")
            if prefix:
                clean_rel = f"{prefix}/{clean_rel}".strip("/")
        parts = [p for p in clean_rel.split("/") if p and p not in (".", "..")]
        if not parts:
            return None
        dir_parts, file_name = parts[:-1], parts[-1]
        live_t = self._live_target()
        target_folder_obj = live_t.get("folder") or {}
        root_id = str(target_folder_obj.get("id") or target_folder_obj.get("path") or "/").strip() or "/"
        case_sensitive = self._case_sensitive_files()
        cand_names = [
            _norm_check_file_name(file_name, case_sensitive=case_sensitive),
            _norm_check_file_name(safe_name(file_name), case_sensitive=case_sensitive),
        ]
        cand_names = [c for c in cand_names if c]
        if not cand_names:
            return None

        async def _walk_item(curr_id: str, depth: int) -> dict[str, Any] | None:
            if depth >= len(dir_parts):
                await self._list_dir(curr_id)
                items_map = self._dir_file_items.get(str(curr_id).removeprefix("id:").strip() or "/") or {}
                for cand in cand_names:
                    found = items_map.get(cand)
                    if found:
                        return dict(found)
                return None
            part = dir_parts[depth]
            _, subfolders = await self._list_dir(curr_id)
            matched_ids: list[str] = []
            for k in (
                _norm_check_name(part),
                _norm_check_name(safe_name(part, is_dir=True)),
                _norm_check_name(safe_name(part)),
            ):
                if k and k in subfolders:
                    for sub_id in subfolders[k]:
                        if sub_id not in matched_ids:
                            matched_ids.append(sub_id)
            for sub_id in matched_ids:
                res = await _walk_item(sub_id, depth + 1)
                if res:
                    return res
            return None

        return await _walk_item(root_id, 0)

    async def item_exists(
        self,
        item: dict[str, Any],
        options: dict[str, Any] | None = None,
        folder_name: str = "",
    ) -> bool:
        opts = options if options is not None else self.options
        live_t = self._live_target()
        target_folder_obj = live_t.get("folder") or {}
        root_id = str(target_folder_obj.get("id") or target_folder_obj.get("path") or "/").strip() or "/"
        case_sensitive = self._case_sensitive_files()

        raw_item_name = str(item.get("name") or item.get("server_filename") or "").strip()
        if not raw_item_name:
            raw_item_name = _item_name(item)
        rel = str(item.get("_relative_path") or raw_item_name or "").replace("\\", "/").strip("/")
        parts = [p for p in rel.split("/") if p and p not in (".", "..")]
        file_name = parts[-1] if parts else safe_name(raw_item_name or "file")
        dir_parts = parts[:-1]

        cand_names = {
            _norm_check_file_name(file_name, case_sensitive=case_sensitive),
            _norm_check_file_name(safe_name(file_name), case_sensitive=case_sensitive),
        }
        for raw_cand in (raw_item_name, str(item.get("raw_name") or "").strip()):
            if raw_cand:
                base_raw = PurePosixPath(raw_cand.replace("\\", "/")).name
                if base_raw:
                    cand_names.add(_norm_check_file_name(base_raw, case_sensitive=case_sensitive))
                    cand_names.add(_norm_check_file_name(safe_name(base_raw), case_sensitive=case_sensitive))

        mime_str = str(item.get("mimeType") or (item.get("meta") or {}).get("mimeType") or "").lower()
        is_google_doc = mime_str.startswith("application/vnd.google-apps.")
        if is_google_doc:
            stem = PurePosixPath(file_name).stem or file_name
            for ext in (".pdf", ".docx", ".xlsx", ".pptx"):
                cand_names.add(_norm_check_file_name(f"{stem}{ext}", case_sensitive=case_sensitive))
                cand_names.add(_norm_check_file_name(safe_name(f"{stem}{ext}"), case_sensitive=case_sensitive))

        item_url = str(item.get("path") or item.get("id") or item.get("url") or "").lower()
        item_prov = str(item.get("provider") or (item.get("meta") or {}).get("provider") or "").lower()
        is_stream_like = (
            any(k in item_url for k in (".m3u8", ".mpd", "/hls/", "stream"))
            or item_prov == "links"
            or file_name.lower().endswith((".m3u8", ".mpd", ".ts"))
        )
        if is_stream_like:
            try:
                from .hls_backup_pipeline import generate_final_video_name
                final_vid = generate_final_video_name(file_name)
                cand_names.add(_norm_check_file_name(final_vid, case_sensitive=case_sensitive))
                cand_names.add(_norm_check_file_name(safe_name(final_vid), case_sensitive=case_sensitive))
            except Exception:
                pass

        transforms_size = bool(
            is_auto_convert_enabled(opts)
            or opts.get("ai_upscale")
            or opts.get("upscale")
            or opts.get("optimize_image")
        )
        if is_auto_convert_enabled(opts):
            conv_target = resolve_conversion_target(item, opts) or resolve_conversion_target(file_name, opts)
            if conv_target:
                stem = PurePosixPath(file_name).stem or file_name
                conv_name = f"{stem}.{conv_target}"
                cand_names.add(_norm_check_file_name(conv_name, case_sensitive=case_sensitive))
                cand_names.add(_norm_check_file_name(safe_name(conv_name), case_sensitive=case_sensitive))

        cand_names.discard("")
        if not cand_names:
            return False

        raw_size = _parse_optional_size(item.get("size"))
        expected_size: int | None = None
        if raw_size is not None and raw_size > 0 and not is_google_doc and not (
            is_stream_like and file_name.lower().endswith((".m3u8", ".mpd", ".ts"))
        ):
            expected_size = raw_size

        upload_prefix = str(opts.get("upload_prefix") or "").replace("\\", "/").strip("/")
        parent_prefix = str(item.get("_parent_prefix") or "").replace("\\", "/").strip("/")
        prefix_parts = [p for p in upload_prefix.split("/") if p and p not in (".", "..")]
        if parent_prefix:
            for pp in parent_prefix.split("/"):
                if pp and pp not in (".", "..") and (not prefix_parts or _norm_check_name(prefix_parts[-1]) != _norm_check_name(pp)):
                    prefix_parts.append(pp)

        candidate_dir_paths: list[list[str]] = []

        full_dir_parts = prefix_parts + dir_parts
        candidate_dir_paths.append(full_dir_parts)

        if dir_parts and root_id not in ("/", "root", ""):
            if folder_name and _norm_check_name(dir_parts[0]) in (_norm_check_name(folder_name), _norm_check_name(safe_name(folder_name, is_dir=True))):
                stripped = prefix_parts + dir_parts[1:]
                if stripped not in candidate_dir_paths:
                    candidate_dir_paths.append(stripped)
            elif len(dir_parts) >= 1:
                stripped = prefix_parts + dir_parts[1:]
                if stripped not in candidate_dir_paths:
                    candidate_dir_paths.append(stripped)

        if opts.get("preserveFolderStructure") is False and [] not in candidate_dir_paths:
            candidate_dir_paths.append([])

        for d_path in candidate_dir_paths:
            for cn in (file_name, *cand_names):
                uploaded_sizes = self._uploaded_rel_sizes.get(self._normalize_full_rel_key(d_path, cn))
                if uploaded_sizes and _matches_target_size(uploaded_sizes, expected_size, transforms_size=transforms_size):
                    return True
            if await self._exists_in_dir_path(
                root_id,
                d_path,
                cand_names,
                expected_size=expected_size,
                transforms_size=transforms_size,
            ):
                return True
        return False


def _get_target_checker(
    job: JobState,
    dst: Any,
    target: dict[str, Any],
    options: dict[str, Any] | None = None,
) -> _TargetFileChecker:
    checker = getattr(job, "_target_checker", None)
    if isinstance(checker, _TargetFileChecker):
        return checker
    checker = _TargetFileChecker(dst=dst, target=target, options=options, job=job)
    job._target_checker = checker
    return checker


def _live_options(job: JobState | None, fallback: dict[str, Any] | None = None) -> dict[str, Any]:
    """Always return the live options dict from job.payload['options'], keeping fallback synced."""
    if job is not None and isinstance(getattr(job, "payload", None), dict):
        opts = job.payload.get("options")
        if not isinstance(opts, dict):
            opts = dict(fallback) if isinstance(fallback, dict) else {}
            job.payload["options"] = opts
        elif isinstance(fallback, dict) and fallback is not opts:
            # Propagate live updates into derived sub_options while preserving local upload_prefix
            saved_prefix = fallback.get("upload_prefix")
            fallback.update(opts)
            if saved_prefix is not None and "upload_prefix" not in opts:
                fallback["upload_prefix"] = saved_prefix
        return opts
    return fallback if isinstance(fallback, dict) else {}


def _live_dl_concurrency(job: JobState | None, default_concurrency: int = FOLDER_DOWNLOAD_CONCURRENCY, fallback: dict[str, Any] | None = None) -> int:
    opts = _live_options(job, fallback)
    parallel_val = opts.get("parallel_download")
    if parallel_val is None:
        parallel_val = opts.get("parallelDownload")
    if parallel_val is False:
        return 1
    raw = opts.get("download_concurrency") or opts.get("downloadConcurrency") or opts.get("max_concurrent_items") or default_concurrency
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return max(1, int(default_concurrency))


def _live_ul_concurrency(job: JobState | None, default_concurrency: int = UPLOAD_FILE_CONCURRENCY, fallback: dict[str, Any] | None = None) -> int:
    opts = _live_options(job, fallback)
    raw = opts.get("upload_concurrency") or opts.get("uploadConcurrency") or opts.get("upload_parallel") or default_concurrency
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return max(1, int(default_concurrency))


class _DynamicSemaphore:
    """Async semaphore whose concurrency limit is evaluated dynamically from live job options."""

    def __init__(self, limit_fn: Any, job: JobState | None = None) -> None:
        self._limit_fn = limit_fn if callable(limit_fn) else (lambda: int(limit_fn or 1))
        self._active = 0
        self._cond = asyncio.Condition()
        try:
            self._loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None
        if job is not None:
            sems = getattr(job, "_dynamic_semaphores", None)
            if not isinstance(sems, list):
                sems = []
                setattr(job, "_dynamic_semaphores", sems)
            sems.append(self)

    def current_limit(self) -> int:
        try:
            return max(1, int(self._limit_fn()))
        except Exception:
            return 1

    def notify_limit_changed(self) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        try:
            running: asyncio.AbstractEventLoop | None = None
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                pass
            if running is loop:
                self._schedule_wakeup()
            else:
                # JobState.update_options() runs on the server/relay event loop thread while
                # transfer jobs run on a dedicated worker thread event loop; always marshal
                # wakeup onto the Condition's owning loop.
                loop.call_soon_threadsafe(self._schedule_wakeup)
        except RuntimeError:
            pass

    def _schedule_wakeup(self) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        async def _wake() -> None:
            async with self._cond:
                self._cond.notify_all()

        try:
            loop.create_task(_wake())
        except Exception:
            pass

    async def acquire(self) -> bool:
        if self._loop is None:
            self._loop = asyncio.get_running_loop()
        async with self._cond:
            while self._active >= self.current_limit():
                await self._cond.wait()
            self._active += 1
            return True

    def release(self) -> None:
        self._active = max(0, self._active - 1)
        self.notify_limit_changed()

    async def __aenter__(self) -> "_DynamicSemaphore":
        await self.acquire()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        async with self._cond:
            self._active = max(0, self._active - 1)
            self._cond.notify_all()


async def run_transfer(job: JobState) -> None:
    dirs = job_dirs(job.job_id)
    payload = job.payload
    try:
        job._dynamic_semaphores = []
        job.set(status="running", step="downloading")
        source = payload["source"]
        target = payload["target"]
        if not isinstance(payload.get("options"), dict):
            payload["options"] = dict(payload.get("options") or {})
        options = payload["options"]
        src = PROVIDERS[str(source.get("provider") or "").lower()]
        dst = PROVIDERS[str(target.get("provider") or "").lower()]
        from ..providers.drive import _track_drive_job
        _track_drive_job(job)
        job.files_downloaded = 0
        job.files_to_download = 0
        job.files_uploaded = 0
        job.files_skipped = 0
        job.files_to_upload = 0
        job.converted_files = []
        job._upload_log_done = 0
        if _is_auto_skip_enabled(options):
            _get_target_checker(job, dst, target, options)

        job.log(f"Job start: {source.get('provider')} -> {target.get('provider')}")
        job.log(f"Accounts: source={source.get('accountId') or source.get('account_id') or '-'} target={target.get('accountId') or target.get('account_id') or '-'}")

        items = source.get("items") or []
        fallback_drive_creds: dict[str, Any] = {}
        if str(source.get("provider") or "").lower() == "drive":
            fallback_drive_creds = source.get("credentials") or {}
        elif str(target.get("provider") or "").lower() == "drive":
            fallback_drive_creds = target.get("credentials") or {}

        meta_changed = False
        for item in items:
            if not isinstance(item, dict):
                continue
            item_prov = str(item.get("provider") or (item.get("meta") or {}).get("provider") or source.get("provider") or "").lower()
            item_src = PROVIDERS.get(item_prov, src)
            item_url = str(item.get("id") or item.get("path") or item.get("url") or "").strip()
            if item_prov == "links" and item_url and hasattr(item_src, "is_folder_link") and item_src.is_folder_link(item_url) is True:
                item["type"] = "folder"
                item["is_folder"] = True
                if isinstance(item.get("meta"), dict):
                    item["meta"]["type"] = "folder"
                cur_name = str(item.get("name") or "").strip()
                if cur_name.lower().endswith(".mp4"):
                    cur_name = cur_name[:-4].strip()
                if not cur_name or cur_name.startswith(("http://", "https://")) or "#" in cur_name:
                    clean_tail = item_url.split("#", 1)[0].split("?", 1)[0].rstrip("/").split("/")[-1]
                    cur_name = safe_name(clean_tail or "cloud_folder", is_dir=True)
                item["name"] = cur_name
            if item_prov == "links" and item_url and hasattr(item_src, "resolve_item_metadata"):
                old_name = str(item.get("name") or "").strip()
                old_is_folder = bool(item.get("type") == "folder" or item.get("is_folder"))
                resolve_creds = item.get("credentials") or source.get("credentials") or fallback_drive_creds
                try:
                    await item_src.resolve_item_metadata(
                        resolve_creds,
                        item,
                        resolve_file_names=(
                            _is_auto_skip_enabled(options)
                            or is_file_filter_enabled(options)
                            or is_auto_convert_enabled(options)
                        ),
                    )
                except Exception as meta_exc:
                    job.log(f"[Metadata] Lưu ý khi truy vấn tên từ link ({item_url[:60]}): {meta_exc}")
                new_name = str(item.get("name") or "").strip()
                new_is_folder = bool(item.get("type") == "folder" or item.get("is_folder"))
                if (new_name and new_name != old_name) or (new_is_folder != old_is_folder):
                    meta_changed = True
                    if new_is_folder and new_name and new_name != old_name:
                        job.log(f"[Folder] Đã nhận diện tên thư mục gốc: '{new_name}' (thay cho {old_name or 'ID'})")
                    elif new_is_folder and not old_is_folder:
                        job.log(f"[Folder] Đã nhận diện liên kết thư mục: '{new_name or item_url[:60]}'")
        if meta_changed:
            job.save_state()
        from .session_refresh import pop_failed_items_for_refreshed_domains, seed_shared_domain_sessions_from_items
        seed_shared_domain_sessions_from_items(job, items)
        pending_items = list(items)
        if job.completed_items and items:
            pending_items = [it for it in items if not _is_item_already_completed(job, source, it)]
            skipped_done = len(items) - len(pending_items)
            if skipped_done > 0:
                job.log(f"[Resume] Giữ nguyên {skipped_done} mục đã hoàn tất trước đó; tiếp tục xử lý {len(pending_items)} mục còn lại.")
            if not pending_items:
                job.log("[Resume] Tất cả các mục đều đã hoàn tất trước đó.")
                job.set(status="completed", step="completed")
                return
        has_folder_batch = any((item.get("type") == "folder" or item.get("is_folder")) for item in pending_items)
        has_mixed_source_scope = len({_item_scope(source, item) for item in pending_items}) > 1
        if str(options.get("optimize_mode") or "").strip().lower() == "build_streamer_profile" or bool(options.get("build_streamer_profile")):
            from ..utils.streamer_profile import (
                build_streamer_profile_from_videos,
                pack_streamer_profile_zip,
                sample_remote_stream_frames,
                update_streamer_profile_manifest,
            )
            from .vd_pool_utils import (
                should_route_item_to_pool,
                upload_companion_with_pool,
                vd_pool_item_identity,
            )

            profile_name = str(options.get("streamer_profile_name") or options.get("profile_name") or "Streamer Profile").strip()
            profile_id = options.get("streamer_profile_id") or options.get("profile_id")
            ref_exts = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".ts", ".m4v", ".flv", ".png", ".jpg", ".jpeg", ".webp"}
            video_only_exts = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".ts", ".m4v", ".flv"}
            expanded_refs: list[dict[str, Any]] = []
            anchor_item = pending_items[0] if pending_items else {}
            anchor_is_dir = bool(anchor_item.get("is_folder") or anchor_item.get("isdir") or anchor_item.get("type") == "folder")
            for item in pending_items:
                item_creds = item.get("credentials") if isinstance(item.get("credentials"), dict) else (source.get("credentials") or {})
                is_dir = bool(item.get("is_folder") or item.get("isdir") or item.get("type") == "folder")
                if is_dir:
                    job.log(f"[Profile] Scanning reference folder: {_item_name(item) or item.get('id')}")
                    sub_files = await _expand_folder_files(src, item_creds, item, job=job)
                    for sf in sub_files:
                        sf_name = _item_name(sf) or ""
                        if Path(sf_name).suffix.lower() in ref_exts:
                            expanded_refs.append(sf)
                else:
                    expanded_refs.append(item)
            max_ref_clips = max(1, min(12, int(options.get("profile_max_clips") or 8)))
            ref_candidates = expanded_refs[:max_ref_clips]
            if not ref_candidates:
                raise ProviderFailure("NO_REFERENCE_VIDEOS", "No video/image files found in the selected reference items.")

            max_samples_per_vid = max(8, min(96, int(options.get("profile_max_samples") or 48)))
            max_face_bank = max(12, min(96, int(options.get("profile_max_face_bank") or 48)))
            job.set(status="running", step="downloading", total_files=len(ref_candidates), files_to_download=len(ref_candidates))
            dl_dir = dirs["download"] / "profile_refs"
            dl_dir.mkdir(parents=True, exist_ok=True)
            downloaded_paths: list[Path] = []
            pre_sampled_items: list[tuple[str, list[Any]]] = []

            async def _resolve_stream_url(item_obj: dict[str, Any], creds_obj: dict[str, Any]) -> tuple[str | None, dict[str, str]]:
                prov_name = str(source.get("provider") or "").strip().lower()
                try:
                    if prov_name == "drive" and hasattr(src, "_web_session"):
                        fid = str(item_obj.get("id") or item_obj.get("path") or "").strip()
                        if fid.startswith("id:"):
                            fid = fid[3:]
                        if not fid:
                            return None, {}
                        if src._web_session(creds_obj):
                            info = await src._web_download_info(creds_obj, fid)
                            hdrs = dict(src._web_headers(creds_obj, auth=False) or {})
                            ck_jar = src._cookie_jar(creds_obj) or {}
                            if ck_jar:
                                hdrs["Cookie"] = "; ".join(f"{k}={v}" for k, v in ck_jar.items())
                            return info.get("url"), hdrs
                        if not src._use_mount(creds_obj):
                            url = f"https://www.googleapis.com/drive/v3/files/{fid}?alt=media&supportsAllDrives=true"
                            return url, dict(src._headers(creds_obj) or {})
                    elif prov_name == "pikpak" and hasattr(src, "_file_info"):
                        from ..providers.pikpak import PikPakSession
                        fid = str(item_obj.get("id") or "").strip()
                        if fid:
                            ps = PikPakSession(creds_obj)
                            info = await src._file_info(ps, fid)
                            urls = src._extract_download_urls(info)
                            if urls:
                                return str(urls[0]), {}
                    elif prov_name == "terabox" and hasattr(src, "_session"):
                        s = await src._session(creds_obj)
                        tpath = (await src._resolve_file_paths(creds_obj, item_obj))[0]
                        meta = await src._dlink(s, tpath)
                        dlink = meta.get("dlink")
                        if dlink:
                            return str(dlink), {
                                "User-Agent": "Mozilla/5.0",
                                "Referer": f"{s.base}/",
                                "Cookie": "; ".join(f"{k}={v}" for k, v in s.cookies.items()),
                            }
                    elif prov_name == "links":
                        raw_url = str(item_obj.get("url") or item_obj.get("id") or "").strip()
                        if raw_url.startswith(("http://", "https://")):
                            return raw_url, {}
                except Exception:
                    return None, {}
                return None, {}

            for idx, item in enumerate(ref_candidates, start=1):
                job.check_cancelled()
                item_name = _item_name(item) or f"ref_{idx}.mp4"
                job.set(current_file=item_name, files_downloaded=idx - 1)
                item_creds = item.get("credentials") if isinstance(item.get("credentials"), dict) else (source.get("credentials") or {})

                used_remote_seek = False
                if Path(item_name).suffix.lower() in video_only_exts:
                    stream_url, stream_hdrs = await _resolve_stream_url(item, item_creds)
                    if stream_url:
                        job.log(f"[Profile] Fast remote-seek sampling {idx}/{len(ref_candidates)}: {item_name}")
                        remote_frames = await asyncio.to_thread(
                            sample_remote_stream_frames,
                            stream_url,
                            headers=stream_hdrs,
                            max_samples=max_samples_per_vid,
                            log_fn=job.log,
                        )
                        if remote_frames:
                            pre_sampled_items.append((item_name, remote_frames))
                            used_remote_seek = True

                if not used_remote_seek:
                    local_dest = dl_dir / safe_name(item_name)
                    job.log(f"[Profile] Downloading reference clip {idx}/{len(ref_candidates)}: {item_name}")
                    await src.download_file(item_creds, item, local_dest, progress=job)
                    if local_dest.is_file():
                        downloaded_paths.append(local_dest)
                job.set(files_downloaded=idx)

            if not downloaded_paths and not pre_sampled_items:
                raise ProviderFailure("NO_REFERENCE_VIDEOS", "No reference clips could be sampled or downloaded to build Streamer Profile.")
            job.set(step="optimizing", current_file=profile_name)
            manifest = await asyncio.to_thread(
                build_streamer_profile_from_videos,
                profile_name,
                downloaded_paths,
                profile_id=profile_id,
                max_samples_per_video=max_samples_per_vid,
                min_sharpness=float(options.get("profile_min_sharpness") or 25.0),
                max_face_bank=max_face_bank,
                append=bool(options.get("profile_append", True)),
                pre_sampled_items=pre_sampled_items,
                log_fn=job.log,
            )
            shutil.rmtree(dl_dir, ignore_errors=True)

            # Persist Streamer Profile bundle into origin VAULTDATA/ (or fallback to Drive Pool if full/readonly)
            pid = str(manifest.get("profile_id") or "")
            bundle_name = f"{pid}__streamer_profile.zip"
            bundle_zip = dirs["output"] / bundle_name
            pack_streamer_profile_zip(pid, bundle_zip)
            bundle_bytes = bundle_zip.read_bytes()

            cur_opts = _live_options(job, options)
            vd_pool_cfg = cur_opts.get("_vd_pool") or {}
            src_prov = str(source.get("provider") or "").lower()
            src_acct = str(source.get("accountId") or source.get("account_id") or "")
            src_creds = source.get("credentials") or {}
            if anchor_is_dir:
                vd_parent_id = str(anchor_item.get("id") or anchor_item.get("path") or "/")
            else:
                vd_parent_id = str(
                    anchor_item.get("real_parent_id")
                    or anchor_item.get("parent_id")
                    or ("root" if src_prov == "drive" else "/")
                )
            upload_ref = {"id": vd_parent_id, "relative_path": f"VAULTDATA/{bundle_name}"}
            pool_ident = vd_pool_item_identity(
                anchor_item,
                source,
                target,
                {"id": vd_parent_id, "path": vd_parent_id},
                bundle_name,
                slot=f"streamer_profile.{pid}.zip",
            )
            use_drive_pool = should_route_item_to_pool(
                vd_pool_cfg,
                pool_ident["prov"],
                pool_ident["acct"],
                category="streamer_profile",
                size_bytes=len(bundle_bytes),
            )
            vd_locks: dict[str, asyncio.Lock] = {}
            vd_ready: set[str] = set()
            job.set(step="uploading", current_file=bundle_name)
            try:
                uploaded_to_pool, pool_rec = await upload_companion_with_pool(
                    job=job,
                    local_path=bundle_zip,
                    content_bytes=bundle_bytes,
                    pool_ident=pool_ident,
                    category="streamer_profile",
                    mime_type="application/zip",
                    vd_pool_cfg=vd_pool_cfg,
                    use_drive_pool=use_drive_pool,
                    active_dst=src,
                    creds=src_creds,
                    upload_ref=upload_ref,
                    vd_dir_key=f"{src_prov}:{src_acct}:{vd_parent_id}/VAULTDATA",
                    vd_dir_locks=vd_locks,
                    vd_dir_ready=vd_ready,
                    log_prefix=f"[Profile] {bundle_name}",
                )
                storage_loc = "pool" if uploaded_to_pool else "vaultdata"
                updated = update_streamer_profile_manifest(
                    pid,
                    {
                        "storage_location": storage_loc,
                        "vaultdata_bundle": bundle_name,
                        "vaultdata_parent_id": vd_parent_id,
                        **({"pool_record": pool_rec} if pool_rec else {}),
                    },
                )
                if updated:
                    manifest = updated
                opt_entry: dict[str, Any] = {
                    "name": bundle_name,
                    "output_name": f"DrivePool/{pool_ident['shard']}/{pool_ident['pool_filename']}" if uploaded_to_pool else f"VAULTDATA/{bundle_name}",
                    "optimized_size": len(bundle_bytes),
                    "mode": "streamer_profile",
                    "status": "DrivePool" if uploaded_to_pool else "VAULTDATA",
                    "storage_location": storage_loc,
                }
                if pool_rec:
                    opt_entry["pool_record"] = pool_rec
                job.optimized_files = [*(getattr(job, "optimized_files", None) or []), opt_entry]
                job.log(
                    f"[Profile] Saved '{bundle_name}' to {'Drive Pool (fallback/offload)' if uploaded_to_pool else 'origin VAULTDATA/'}"
                )
            except Exception as up_exc:
                job.log(f"[Profile] Warning: Could not upload profile bundle to VAULTDATA/Pool ({up_exc}); kept in local Colab/Drive cache.")
            finally:
                bundle_zip.unlink(missing_ok=True)

            job.set(status="completed", step="completed", streamer_profile=manifest)
            job.log(f"Done: Built Streamer Profile '{manifest.get('name')}' (id={pid})")
            return

        if str(options.get("optimize_mode") or "").strip().lower() == "autotag" or bool(options.get("autotag")):
            from .autotag_pipeline import run_autotag_batch_job
            await run_autotag_batch_job(job, dirs, source, target, options, src, dst)
            job.log(
                f"Done: AI Metadata CPU completed for {job.files_uploaded}/{job.files_to_download} video(s) -> VAULTDATA "
                f"(skipped {job.files_skipped} item(s))"
            )
            _log_skip_summary(job)
            if job.failed_items and not job.completed_items and job.files_skipped == 0:
                raise ProviderFailure(
                    "AUTOTAG_FAILED",
                    f"All {len(job.failed_items)} item(s) failed during AI Metadata CPU analysis",
                    {"failedItems": job.failed_items[:5]},
                )
            job.set(status="completed", step="completed")
            return
        if str(options.get("optimize_mode") or "").strip().lower() == "spatial3d" or bool(options.get("spatial_3d")):
            from .spatial_3d_pipeline import run_spatial_3d_batch_job
            await run_spatial_3d_batch_job(job, dirs, source, target, options, src, dst)
            job.log(
                f"Done: Spatial 3D generated for {job.files_uploaded}/{job.files_to_download} item(s) -> VAULTDATA "
                f"(skipped {job.files_skipped} item(s))"
            )
            _log_skip_summary(job)
            if job.failed_items and not job.completed_items and job.files_skipped == 0:
                raise ProviderFailure(
                    "SPATIAL_3D_FAILED",
                    f"All {len(job.failed_items)} item(s) failed during Spatial 3D generation",
                    {"failedItems": job.failed_items[:5]},
                )
            job.set(status="completed", step="completed")
            return
        if str(options.get("optimize_mode") or "").strip().lower() == "encrypted" or bool(options.get("encrypted")):
            from .encrypted_pipeline import run_encrypted_batch_job
            await run_encrypted_batch_job(job, dirs, source, target, options, src, dst)
            job.log(
                f"Done: Encrypted Pool processed {job.files_uploaded}/{job.files_to_download} item(s) "
                f"(skipped {job.files_skipped} item(s))"
            )
            _log_skip_summary(job)
            if job.failed_items and not job.completed_items and job.files_skipped == 0:
                raise ProviderFailure(
                    "ENCRYPTED_POOL_FAILED",
                    f"All {len(job.failed_items)} item(s) failed during Encrypted Pool processing",
                    {"failedItems": job.failed_items[:5]},
                )
            job.set(status="completed", step="completed")
            return
        if options.get("optimize_image") and (len(pending_items) > 1 or options.get("upscale")):
            await _run_optimized_batches(job, dirs, source, target, options, src, dst)
            job.log(f"Done: Downloaded {job.files_downloaded}/{job.files_to_download} file(s), Uploaded {job.files_uploaded}/{job.files_to_upload} file(s) (skipped {job.files_skipped} file(s))")
            _log_skip_summary(job)
            if job.failed_items and not job.completed_items:
                raise ProviderFailure("DOWNLOAD_FAILED", f"All {len(job.failed_items)} item(s) skipped after retries", {"failedItems": job.failed_items[:5]})
            job.set(status="completed", step="completed")
            return

        async def _execute_transfer_round(round_items: list[dict[str, Any]]) -> bool:
            """Run one transfer round over round_items. Return True if the round already finalized early."""
            nonlocal has_folder_batch
            has_folder_batch = any((item.get("type") == "folder" or item.get("is_folder")) for item in round_items)
            file_items = [item for item in round_items if not (item.get("type") == "folder" or item.get("is_folder"))]
            if is_file_filter_enabled(options) and file_items:
                file_items = _filter_file_items_for_download(job, source, file_items, options, mark_completed=True)
                if not file_items and not has_folder_batch:
                    job.log(f"[File-Filter] All {job.files_skipped} source file(s) skipped by download filter. Completed!")
                    _mark_remaining_items_completed(job, source)
                    _log_skip_summary(job)
                    return True
            if options.get("optimize_image"):
                live_opts = _live_options(job, options)
                is_upscale_mode = bool(live_opts.get("upscale"))
                force_reopt = bool(live_opts.get("force_reoptimize"))
                auto_convert_on = is_auto_convert_enabled(live_opts)
                has_explicit_ff = isinstance(live_opts.get("file_filter") or live_opts.get("fileFilter"), dict)
                filtered_file_items: list[dict[str, Any]] = []
                for item in file_items:
                    item_label = item.get("name") or item.get("id") or "file"
                    if _is_video_item(item):
                        already_upscaled = is_upscaled_filename(_item_name(item))
                        if is_upscale_mode:
                            if already_upscaled and not force_reopt:
                                job.files_skipped += 1
                                _record_optimized_skip(job, item, "Skipped (Already upscaled)")
                                job.log(f"[SKIP] Video already has -upscaled suffix: {item_label}")
                                continue
                        else:
                            if already_upscaled:
                                job.files_skipped += 1
                                _record_optimized_skip(job, item, "Skipped (Upscaled video)")
                                job.log(f"[SKIP] Upscaled video ignored in downscale mode: {item_label}")
                                continue
                            if not has_explicit_ff and not (auto_convert_on and resolve_conversion_decision(item, live_opts)[1]):
                                job.files_skipped += 1
                                _record_optimized_skip(job, item, "Skipped")
                                job.log(f"[SKIP] Video ignored by image optimizer: {item_label}")
                                continue
                    if not has_explicit_ff and not live_opts.get("extract") and _is_archive_item(item):
                        job.files_skipped += 1
                        _record_optimized_skip(job, item, "Skipped")
                        job.log(f"[SKIP] Archive ignored by image optimizer: {item_label}")
                        continue
                    filtered_file_items.append(item)
                file_items = filtered_file_items
            job.files_to_download = max(job.files_to_download, len(file_items))

            strategy = str(options.get("transfer_strategy") or options.get("transferStrategy") or "").lower()
            has_backup_folder = any(
                str(it.get("name") or it.get("path") or it.get("id") or "").endswith("__backup_resume")
                for it in round_items
            )
            if options.get("resume_from_backup") or has_backup_folder:
                strategy = "backup_resume"

            if strategy:
                job.log(f"Transfer strategy: {strategy}")

            if not options.get("optimize_image"):
                if strategy in ("backup_resume", "backup", "resume"):
                    await _run_backup_resume_batches(job, dirs, source, target, options, src, dst, round_items)
                    return False

                if strategy in ("file_by_file", "file", "streaming", "pipeline"):
                    await _run_file_pipeline_batches(job, dirs, source, target, options, src, dst, round_items)
                    return False

                if strategy in ("smart_folder", "folder"):
                    await _run_smart_folder_batches(job, dirs, source, target, options, src, dst, round_items)
                    return False

            if not options.get("optimize_image") and not has_folder_batch and len(file_items) > 1 and _needs_download_batches(file_items, dirs["input"], options):
                await _run_plain_file_batches(job, dirs, source, target, options, src, dst, file_items)
                return False

            downloaded: list[Path] = []
            has_folder_source = False
            is_links_provider = (
                str(source.get("provider") or "").lower() == "links"
                or any(str(i.get("provider") or (i.get("meta") or {}).get("provider") or source.get("provider") or "").lower() == "links" for i in file_items)
            )
            default_concurrency = 1 if is_links_provider else FOLDER_DOWNLOAD_CONCURRENCY
            concurrency = _live_dl_concurrency(job, default_concurrency, options)
            sem = _DynamicSemaphore(lambda: _live_dl_concurrency(job, default_concurrency, options), job=job)

            async def download_one(item: dict[str, Any]) -> list[Path]:
                async with sem:
                    job.check_cancelled()
                    live_opts = _live_options(job, options)
                    item_name = _item_name(item)
                    item_size = _item_size(item)
                    item_k = _queue_item_key(source, item)

                    if not should_download_file_item(item, live_opts):
                        job.files_skipped += 1
                        job.log(f"[File-Filter] Skipped file excluded by filter: {item_name}")
                        _finish_items(job, source, [item])
                        return []

                    if _is_auto_skip_enabled(live_opts):
                        checker = _get_target_checker(job, dst, target, live_opts)
                        if await checker.item_exists(item, live_opts):
                            job.files_skipped += 1
                            job.log(f"[Auto-Skip] File đã tồn tại ở đích, bỏ qua tải: {item_name}")
                            _finish_items(job, source, [item])
                            return []

                    rel_parts = _item_rel_dir_parts(item, live_opts)
                    dl_dir = dirs["input"].joinpath(*rel_parts) if rel_parts else dirs["input"]
                    dl_dir.mkdir(parents=True, exist_ok=True)

                    if item_name:
                        safe_cand = safe_name(item_name)
                        cand_paths = [dl_dir / safe_cand]
                        if not safe_cand.lower().endswith((".mp4", ".mkv", ".webm", ".ts")):
                            cand_paths.append(dl_dir / f"{safe_cand}.mp4")
                        for existing in cand_paths:
                            if existing.is_file() and existing.stat().st_size > 0:
                                prev_ref = (getattr(job, "_source_refs", None) or {}).get(str(existing.resolve()))
                                if prev_ref and _queue_item_key(source, prev_ref) != item_k:
                                    continue
                                part_files = list(dl_dir.glob(f"{existing.name}*.part*")) + list(dl_dir.glob(f".tmp_ytdlp_*{existing.stem[:8]}*"))
                                if not part_files:
                                    job.log(f"[Cache-Hit] File already downloaded in workspace: {existing.name} ({existing.stat().st_size} bytes). Skipping re-download.")
                                    job.start_file(item_name, phase="download", size=existing.stat().st_size, key=item_k)
                                    job.finish_file(item_name, phase="download", size=existing.stat().st_size, key=item_k)
                                    if item_k != item_name:
                                        job.file_sizes[item_k] = existing.stat().st_size
                                    job.files_downloaded += 1
                                    _remember_source_ref(job, existing, item)
                                    return [existing]

                    job.start_file(item_name, phase="download", size=item_size, key=item_k)
                    job.start_item(item_k, name=item_name)
                    item_prov = str(item.get("provider") or (item.get("meta") or {}).get("provider") or source.get("provider") or "").lower()
                    item_src = PROVIDERS.get(item_prov, src)
                    item_creds = item.get("credentials") or source.get("credentials") or {}
                    try:
                        path = await download_with_retry(
                            lambda: item_src.download_file(item_creds, item, dl_dir, job),
                            progress=job, label=item_name,
                        )
                        actual_size = path.stat().st_size if (path and path.exists()) else item_size
                        job.finish_file(item_name, phase="download", size=actual_size, key=item_k)
                        if item_k != item_name:
                            job.file_sizes[item_k] = actual_size
                        job.files_downloaded += 1
                        job.downloaded_files.add(item_name)
                        job.save_state()
                        job.log(f"[{job.files_downloaded}/{job.files_to_download or len(file_items)}] Downloaded: {item_name}")
                        _remember_source_ref(job, path, item)
                        return [path]
                    except ProviderFailure as exc:
                        job.finish_file(item_name, phase="download", key=item_k)
                        if not is_skippable_download_failure(exc):
                            raise
                        _mark_item_skipped(job, source, item, exc.message)
                        return []
                    except Exception:
                        job.finish_file(item_name, phase="download", key=item_k)
                        raise

            for item in round_items:
                job.check_cancelled()
                item_type = item.get("type") or ("folder" if item.get("is_folder") else "file")
                if item_type == "folder":
                    has_folder_source = True
                    raw_name = str(item.get("name") or item.get("path") or item.get("id") or "folder").replace("\\", "/")
                    pfx_parts = [
                        safe_name(p, is_dir=True)
                        for p in str(item.get("_parent_prefix") or "").replace("\\", "/").strip("/").split("/")
                        if p and p not in (".", "..")
                    ] if options.get("preserveFolderStructure") is not False else []
                    folder_dir = dirs["input"].joinpath(*pfx_parts, safe_name(PurePosixPath(raw_name).name or raw_name))
                    folder_dir.mkdir(parents=True, exist_ok=True)
                    failed_before = job.files_failed
                    item_prov = str(item.get("provider") or (item.get("meta") or {}).get("provider") or source.get("provider") or "").lower()
                    item_src = PROVIDERS.get(item_prov, src)
                    item_creds = item.get("credentials") or source.get("credentials") or {}
                    try:
                        downloaded.extend(await item_src.download_folder(item_creds, item, folder_dir, job))
                    except ProviderFailure as exc:
                        if not is_skippable_download_failure(exc):
                            raise
                        _mark_item_skipped(job, source, item, exc.message)
                        continue
                    if job.files_failed > failed_before:
                        _mark_item_skipped(job, source, item, f"{job.files_failed - failed_before} file(s) unavailable after retries")
                else:
                    continue
            if file_items and _is_auto_skip_enabled(options):
                checker = _get_target_checker(job, dst, target, options)
                missing_file_items: list[dict[str, Any]] = []
                for it in file_items:
                    if await checker.item_exists(it, options):
                        it_name = _item_name(it)
                        job.files_skipped += 1
                        job.log(f"[Auto-Skip] File đã tồn tại ở đích, bỏ qua tải: {it_name}")
                        _finish_items(job, source, [it])
                    else:
                        missing_file_items.append(it)
                file_items = missing_file_items
                job.files_to_download = len(file_items)
            if file_items:
                from ..providers.pikpak import register_pikpak_relay_candidates
                register_pikpak_relay_candidates(job, file_items)
                effective_concurrency = max(1, min(concurrency, len(file_items)))
                job.log(f"Downloading {len(file_items)} file(s), up to {effective_concurrency} in parallel")
                if str(source.get("provider") or "").lower() == "links":
                    for batch in await asyncio.gather(*(download_one(item) for item in file_items)):
                        downloaded.extend(batch)
                    downloaded = [
                        p for p in sorted(dirs["input"].rglob("*")) 
                        if p.is_file() 
                        and not p.name.endswith((".aria2", ".ytdl", ".part", ".tmp"))
                        and not (p.name.lower() in ("cookies.txt", "cookie.txt", "cookies.json") or p.name.lower().startswith("cookie"))
                        and ".part-Frag" not in p.name
                        and not p.name.startswith(".tmp")
                        and not p.name.startswith(".")
                        and p.stat().st_size > 0
                    ]
                else:
                    for batch in await asyncio.gather(*(download_one(item) for item in file_items)):
                        downloaded.extend(batch)
            if not downloaded and options.get("optimize_image") and job.files_skipped:
                job.log("No image files found for optimization.")
                _mark_remaining_items_completed(job, source)
                _log_skip_summary(job)
                return True
            if not downloaded and _is_auto_skip_enabled(options) and job.files_skipped and not job.failed_items:
                job.log(f"[Auto-Skip] Toàn bộ {job.files_skipped} file đã tồn tại ở đích. Hoàn tất!")
                _mark_remaining_items_completed(job, source)
                _log_skip_summary(job)
                return True
            if not downloaded and is_file_filter_enabled(options) and job.files_skipped and not job.failed_items:
                job.log(f"[File-Filter] Không có file nào cần tải (đã lọc bỏ {job.files_skipped} file). Hoàn tất!")
                _mark_remaining_items_completed(job, source)
                _log_skip_summary(job)
                return True
            if not downloaded:
                if job.failed_items:
                    raise ProviderFailure("DOWNLOAD_FAILED", f"All {len(job.failed_items)} item(s) skipped after retries; nothing downloaded", {"failedItems": job.failed_items[:5]})
                raise ProviderFailure("SOURCE_FILE_NOT_FOUND", "No source files downloaded")
            stray = [p for p in downloaded if not p.is_relative_to(dirs["input"])]
            if stray:
                raise ProviderFailure("DOWNLOAD_FAILED", "Downloaded files landed outside the job directory", {"paths": [str(p) for p in stray[:5]]})
            missing = [p for p in downloaded if not p.is_file()]
            if missing:
                raise ProviderFailure("DOWNLOAD_FAILED", "Downloaded files missing on disk", {"paths": [str(p) for p in missing[:5]]})
            job.log(f"Downloaded files: {len(downloaded)}")

            out_root = dirs["input"]
            outputs = downloaded
            if options.get("extract"):
                job.log("Extract enabled: scanning downloaded files for archives...")
                extract_root = dirs["output"] / "extracted"
                extract_root.mkdir(parents=True, exist_ok=True)
                outputs = await extract_archives(dirs["input"], extract_root, job, _archive_passwords(options), bool(options.get("deleteArchiveAfterExtract")))
                out_root = extract_root
                job.log(f"Extract stage output files: {len(outputs)}")

            if is_file_filter_enabled(options) and out_root.exists():
                ff_cfg = parse_file_filter(options)
                if not (options.get("extract") and ff_cfg.categories == ["archive"] and not ff_cfg.formats):
                    for p in list(out_root.rglob("*")):
                        if p.is_file() and not should_download_file_item(p.name, options):
                            p.unlink(missing_ok=True)
                    outputs = [p for p in out_root.rglob("*") if p.is_file()]

            if is_auto_convert_enabled(_live_options(job, options)):
                out_root, outputs = await _run_auto_convert_stage(
                    job, out_root, dirs["output"], outputs, options, source, fallback_items=round_items,
                )
                if not outputs:
                    if job.failed_items:
                        raise ProviderFailure("CONVERT_FAILED", f"All {len(job.failed_items)} item(s) failed conversion/validation", {"failedItems": job.failed_items[:5]})
                    raise ProviderFailure("CONVERT_FAILED", "No valid files produced after conversion")

            if options.get("optimize_image"):
                job.set(step="optimizing")
                job.log("Starting AI upscale..." if options.get("upscale") else "Starting image optimization...")
                from ..utils.image_optimizer import optimize_directory
                opt_input = out_root
                opt_dest = dirs["output"] / "optimized"
                opt_dest.mkdir(parents=True, exist_ok=True)
                job.optimized_files = await asyncio.to_thread(
                    optimize_directory, opt_input, opt_dest, options, job,
                    cancel_check=job.check_cancelled,
                )
                out_root = opt_dest
                outputs = [p for p in out_root.rglob("*") if p.is_file()]
                skipped_in_opt = sum(
                    1
                    for f in (job.optimized_files or [])
                    if str(f.get("status") or "").lower().startswith("skip")
                    and not (out_root / str(f.get("name") or "")).is_file()
                )
                if skipped_in_opt:
                    job.files_skipped += skipped_in_opt
                if not outputs:
                    job.log("All candidate files already meet optimization/upscale criteria; skipping upload.")
                    _mark_remaining_items_completed(job, source)
                    _log_skip_summary(job)
                    return True

                has_converted = bool(getattr(job, "converted_files", None))
                actual_compressed = [
                    f for f in (job.optimized_files or [])
                    if not str(f.get("status") or "").lower().startswith("skip")
                ]
                if actual_compressed or has_converted:
                    conf_mode = options.get("confirm_action") or options.get("confirmation_mode")
                    if conf_mode == "replace":
                        action = "replace"
                        job.log("Confirmation strategy: replace original files directly.")
                    elif conf_mode in ("upload_new", "auto") or options.get("_auto_confirm_upload_new") or options.get("is_optimize_page") is False:
                        action = "upload_new"
                        options["_auto_confirm_upload_new"] = True
                        job.log("Confirmation strategy: auto upload as new (fallback to replace if failed).")
                    else:
                        action = _wait_for_confirmation(job, len(actual_compressed) or len(getattr(job, "converted_files", [])))

                    if action == "replace":
                        options["replace"] = True
                    elif action == "upload_new":
                        options["replace"] = False
                        options["upload_prefix"] = "results"
                        if has_folder_source:
                            options["upload_prefix"] = f"results/{_selected_folder_name(source)} (optimized)"
                else:
                    job.log("No files were compressed or converted, skipping confirmation.")

                job.set(status="running", step="uploading")
            if _should_process_video_thumbnails(options, payload):
                try:
                    from ..utils.video_thumbnail import process_video_thumbnails
                    outputs = await asyncio.to_thread(
                        process_video_thumbnails,
                        outputs,
                        options,
                        job,
                    )
                except Exception as exc:
                    job.log(f"[Thumbnail] Warning during video thumbnailing: {exc}")
            job.set(step="uploading")
            eff_target = target
            eff_dst = dst
            if options.get("optimize_image") and round_items and isinstance(round_items[0], dict):
                await _ensure_item_parent_resolved(job, source, target, _live_options(job, options), src, round_items[0])
                eff_target, eff_dst = _item_upload_target(source, target, dst, round_items[0], _live_options(job, options))
            has_subpath_outputs = any(p.is_file() and p.parent != out_root for p in outputs)
            preserve_tree = bool(options.get("preserveFolderStructure") or has_folder_source or has_subpath_outputs)
            if len(outputs) == 1 and outputs[0].is_file() and not preserve_tree:
                job.files_to_upload = 1
                result = await _upload_one_with_retry(job, eff_target, options, eff_dst, outputs[0])
            else:
                upload_root = out_root
                if options.get("optimize_image") and has_folder_source:
                    folder_root = _only_child_dir(out_root)
                    if folder_root:
                        upload_root = folder_root
                if out_root == dirs["input"] and len(outputs) == 1 and not preserve_tree:
                    job.files_to_upload = 1
                    result = await _upload_one_with_retry(job, eff_target, options, eff_dst, outputs[0])
                else:
                    if not any(p.is_file() for p in upload_root.rglob("*")):
                        raise ProviderFailure("UPLOAD_FAILED", "No files staged for upload", {"root": str(upload_root)})
                    if options.get("optimize_image"):
                        first_src_dict = round_items[0] if (round_items and isinstance(round_items[0], dict)) else {}
                        upload_item = {**first_src_dict, "_replace_refs": _optimized_replace_refs(job, job.optimized_files, out_root, upload_root, opt_input)}
                        result = await _upload_outputs_with_retry(job, eff_target, options, eff_dst, upload_root, upload_item)
                    else:
                        while True:
                            attempt_gen = await wait_for_retry_gate(job)
                            try:
                                live_opts_up = _live_options(job, options)
                                if live_opts_up.get("encrypt_file") or live_opts_up.get("encryptFile"):
                                    from .encrypted_pipeline import encrypt_transfer_outputs_sync
                                    await asyncio.to_thread(encrypt_transfer_outputs_sync, upload_root, None, live_opts_up, job)
                                active_dst = PROVIDERS.get(str(target.get("provider") or "").lower(), dst)
                                result = await active_dst.upload_folder(target.get("credentials") or {}, upload_root, _upload_target(target.get("folder") or {}, "", options), job)
                                job._auto_refreshed_attempt_gen = None
                                if not getattr(job, "_waiting_for_account", False):
                                    job.error = None
                                break
                            except ProviderFailure as exc:
                                if exc.code not in {"UPLOAD_FAILED", "INVALID_PROVIDER_CREDENTIALS", "PROVIDER_TOKEN_EXPIRED", "PROVIDER_NEEDS_VERIFY"}:
                                    raise
                                if _fallback_auto_upload_new_to_replace(job, options, exc):
                                    continue
                                if await _try_auto_refresh_target_session(job, target, exc, attempt_gen=attempt_gen):
                                    continue
                                await _invoke_wait_for_retry_account(job, target, exc, attempt_gen=attempt_gen)
                                continue
            _mark_remaining_items_completed(job, source)
            return False

        round_items = list(pending_items)
        for recovery_round in range(4):
            round_failed_exc: ProviderFailure | None = None
            try:
                await _execute_transfer_round(round_items)
            except ProviderFailure as exc:
                if exc.code == "DOWNLOAD_FAILED" and job.failed_items:
                    round_failed_exc = exc
                else:
                    raise
            retry_items = pop_failed_items_for_refreshed_domains(job, source)
            if retry_items:
                job.error = None
                job.log(f"[Bunny-Shield] Phát hiện {len(retry_items)} file bị lỗi trước khi cập nhật cookie mới — tự động tải lại (lượt {recovery_round + 1})...")
                round_items = retry_items
                continue
            if round_failed_exc is not None:
                raise round_failed_exc
            break

        job.log(f"Done: Downloaded {job.files_downloaded}/{job.files_to_download} file(s), Uploaded {job.files_uploaded}/{job.files_to_upload} file(s) (skipped {job.files_skipped} file(s))")
        _log_skip_summary(job)
        if job.failed_items and not job.completed_items:
            raise ProviderFailure("DOWNLOAD_FAILED", f"All {len(job.failed_items)} item(s) skipped after retries", {"failedItems": job.failed_items[:5]})
        job.set(status="completed", step="completed")
    except JobCancelled:
        job.error = {"code": "JOB_CANCELLED", "message": "Job cancelled", "details": {}}
        _mark_remaining_items_failed(job, source, "Cancelled")
        job.set(status="cancelled", step="cancelled")
    except ProviderFailure as exc:
        job.error = {"code": exc.code, "message": exc.message, "details": exc.details}
        job.log(f"Failed: {exc.code} {exc.message}")
        _mark_remaining_items_failed(job, source, f"{exc.code}: {exc.message}")
        job.set(status="failed", step="failed")
    except Exception as exc:
        err_msg = str(exc).strip()
        if isinstance(exc, (KeyError, IndexError, AttributeError, TypeError, ValueError)):
            err_msg = f"{exc.__class__.__name__}: {err_msg}" if err_msg else exc.__class__.__name__
        job.error = {"code": "TRANSFER_FAILED", "message": err_msg or "Unexpected transfer error", "details": {"type": exc.__class__.__name__}}
        job.log(f"Failed: {err_msg or exc.__class__.__name__}")
        _mark_remaining_items_failed(job, source, err_msg or exc.__class__.__name__)
        job.set(status="failed", step="failed")
    finally:
        # Nested finally: an await here can be interrupted by cancellation, and the credential
        # scrubbing below must run either way.
        try:
            from ..providers.pikpak import flush_pikpak_relay_coordinator
            saved_relay_cfg = (payload.get("source") or {}).get("relayConfig") if isinstance(payload, dict) else None
            try:
                await flush_pikpak_relay_coordinator(job, saved_relay_cfg)
            except Exception:
                pass
            await close_shared_clients()
        finally:
            try:
                from ..utils.video_thumbnail import clear_cached_thumbnails
                clear_cached_thumbnails()
            except Exception:
                pass
            if (payload.get("options") or {}).get("cleanupAfterFinish", True):
                if job.status == "completed":
                    cleanup_job(job.job_id)
                elif job.status in {"cancelled", "failed"}:
                    for _dk in ("input", "output", "work"):
                        _dp = dirs.get(_dk)
                        if isinstance(_dp, Path):
                            shutil.rmtree(_dp, ignore_errors=True)
            # Drop provider credential refs and loop-bound semaphores after run.
            job._dynamic_semaphores = []
            payload.get("source", {}).pop("credentials", None)
            payload.get("source", {}).pop("relayConfig", None)
            payload.get("target", {}).pop("credentials", None)
            job.save_state()


def _upload_target(folder: dict[str, Any], relative_path: str, options: dict[str, Any]) -> dict[str, Any]:
    prefix = str(options.get("upload_prefix") or "").strip("/")
    if not prefix:
        return {**folder, **({"relative_path": relative_path} if relative_path else {})}
    return {**folder, "relative_path": f"{prefix}/{relative_path}".rstrip("/")}

async def _run_optimized_batches(job: JobState, dirs: dict[str, Path], source: dict[str, Any], target: dict[str, Any], options: dict[str, Any], src: Any, dst: Any) -> None:
    import inspect
    from ..utils.image_optimizer import optimize_directory
    from .upscale_resume_pipeline import (
        UpscalePartResumeController,
        assemble_completed_upscale_resume_folder,
        inspect_upscale_resume_folder_input,
        is_upscale_resume_folder_name,
    )

    running_loop = asyncio.get_running_loop()
    action: str | None = None
    candidates: list[dict[str, Any]] = []
    expanded_parent_folders: list[dict[str, Any]] = []

    for item in source.get("items") or []:
        item_ref = _queue_item_ref(source, item)
        item_k = _queue_item_key(source, item)
        item_name_str = _item_name(item)
        item_type = item.get("type") or ("folder" if item.get("is_folder") else "file")

        if _is_item_already_completed(job, source, item):
            job.log(f"[Resume] Mục đã hoàn tất ở phiên trước, bỏ qua: {item_name_str}")
            continue

        live_opts = _live_options(job, options)
        has_explicit_ff = isinstance(live_opts.get("file_filter") or live_opts.get("fileFilter"), dict)

        # In AI Upscale mode, expand regular source folders into individual file candidates so each video
        # is downloaded, upscaled (with part-resume), uploaded, and cleaned up one by one instead of all at once.
        if (
            live_opts.get("upscale")
            and item_type == "folder"
            and not is_upscale_resume_folder_name(item_name_str)
        ):
            f_prov = str(item.get("provider") or (item.get("meta") or {}).get("provider") or source.get("provider") or "").lower()
            f_src = PROVIDERS.get(f_prov, src)
            f_creds = item.get("credentials") or source.get("credentials") or {}
            if hasattr(f_src, "list_files"):
                raw_fname = str(item.get("name") or item.get("path") or item.get("id") or "folder").replace("\\", "/")
                f_clean_name = safe_name(PurePosixPath(raw_fname).name or raw_fname, is_dir=True)
                expanded_children = await _expand_folder_files(f_src, f_creds, item, f_clean_name, job)
                if expanded_children:
                    kept_children = 0
                    force_reopt_f = bool(live_opts.get("force_reoptimize"))
                    for ch in expanded_children:
                        ch_name = _item_name(ch)
                        if is_file_filter_enabled(live_opts) and not should_download_file_item(ch, live_opts):
                            job.files_skipped += 1
                            continue
                        if _is_video_item(ch) and is_upscaled_filename(ch_name) and not force_reopt_f:
                            job.files_skipped += 1
                            _record_optimized_skip(job, ch, "Skipped (Already upscaled)")
                            continue
                        if not has_explicit_ff and not live_opts.get("extract") and _is_archive_item(ch):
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
                        kept_children += 1
                    expanded_parent_folders.append(item)
                    if kept_children == 0:
                        _finish_items(job, source, [item])
                    continue

        if item_type != "folder" and is_file_filter_enabled(options) and not should_download_file_item(item, options):
            job.files_skipped += 1
            _record_optimized_skip(job, item, "Skipped")
            job.log(f"[File-Filter] Skipped file excluded by filter: {item.get('name') or item.get('id') or 'file'}")
            job.finish_item(item_k, status="skipped", name=item_name_str)
            timing = job.item_timings.get(item_k) or {}
            job.completed_items.append({
                **item_ref,
                "startTime": timing.get("startTime"),
                "endTime": timing.get("endTime"),
                "duration": timing.get("duration"),
            })
            continue

        if item_type != "folder" and _is_video_item(item):
            is_upscale_mode = bool(live_opts.get("upscale"))
            force_reopt = bool(live_opts.get("force_reoptimize"))
            already_upscaled = is_upscaled_filename(item_name_str)
            if is_upscale_mode:
                if already_upscaled and not force_reopt:
                    job.files_skipped += 1
                    _record_optimized_skip(job, item, "Skipped (Already upscaled)")
                    job.log(f"[SKIP] Video already has -upscaled suffix: {item.get('name') or item.get('id') or 'file'}")
                    job.finish_item(item_k, status="skipped", name=item_name_str)
                    timing = job.item_timings.get(item_k) or {}
                    job.completed_items.append({
                        **item_ref,
                        "startTime": timing.get("startTime"),
                        "endTime": timing.get("endTime"),
                        "duration": timing.get("duration"),
                    })
                    continue
            else:
                if already_upscaled:
                    job.files_skipped += 1
                    _record_optimized_skip(job, item, "Skipped (Upscaled video)")
                    job.log(f"[SKIP] Upscaled video ignored in downscale mode: {item.get('name') or item.get('id') or 'file'}")
                    job.finish_item(item_k, status="skipped", name=item_name_str)
                    timing = job.item_timings.get(item_k) or {}
                    job.completed_items.append({
                        **item_ref,
                        "startTime": timing.get("startTime"),
                        "endTime": timing.get("endTime"),
                        "duration": timing.get("duration"),
                    })
                    continue
                auto_convert_on = is_auto_convert_enabled(live_opts)
                should_convert = auto_convert_on and resolve_conversion_decision(item, live_opts)[1]
                if not has_explicit_ff and not should_convert:
                    job.files_skipped += 1
                    _record_optimized_skip(job, item, "Skipped")
                    job.log(f"[SKIP] Video ignored by image optimizer: {item.get('name') or item.get('id') or 'file'}")
                    job.finish_item(item_k, status="skipped", name=item_name_str)
                    timing = job.item_timings.get(item_k) or {}
                    job.completed_items.append({
                        **item_ref,
                        "startTime": timing.get("startTime"),
                        "endTime": timing.get("endTime"),
                        "duration": timing.get("duration"),
                    })
                    continue
        if not has_explicit_ff and item_type != "folder" and not options.get("extract") and _is_archive_item(item):
            job.files_skipped += 1
            _record_optimized_skip(job, item, "Skipped")
            job.log(f"[SKIP] Archive ignored by image optimizer: {item.get('name') or item.get('id') or 'file'}")
            job.finish_item(item_k, status="skipped", name=item_name_str)
            timing = job.item_timings.get(item_k) or {}
            job.completed_items.append({
                **item_ref,
                "startTime": timing.get("startTime"),
                "endTime": timing.get("endTime"),
                "duration": timing.get("duration"),
            })
            continue

        candidates.append(item)

    if not candidates:
        job.log("All source items were excluded by filter or optimizer criteria. Completed!")
        _log_skip_summary(job)
        job.set(status="completed", step="completed")
        return

    live_opts_pre = _live_options(job, options)
    parent_sem = asyncio.Semaphore(6)

    async def _resolve_cand_parent(cand_it: dict[str, Any]) -> None:
        async with parent_sem:
            await _ensure_item_parent_resolved(job, source, target, live_opts_pre, src, cand_it)

    await asyncio.gather(*(_resolve_cand_parent(c) for c in candidates))

    def _cand_group_scope(cand_it: dict[str, Any]) -> tuple[str, str, str]:
        dl_prov, dl_acc = _item_scope(source, cand_it)
        up_target, _ = _item_upload_target(source, target, dst, cand_it, live_opts_pre)
        up_prov = str(up_target.get("provider") or "").lower()
        up_acc = str(up_target.get("accountId") or up_target.get("account_id") or "")
        t_fold = up_target.get("folder") if isinstance(up_target.get("folder"), dict) else {}
        fold_k = str(t_fold.get("id") or t_fold.get("path") or "")
        return (f"{dl_prov}->{up_prov}", f"{dl_acc}->{up_acc}", fold_k)

    if options.get("upscale"):
        # Videos, archives, and folders ALWAYS execute 1 item per batch (file-by-file) so completed videos
        # are uploaded immediately. Images NEVER split into parts; they run full-file (1-by-1 up to 10 images,
        # or micro-batches of 8 images when >10 to keep Spandrel VRAM weights warm while uploading continuously).
        total_img_cands = sum(
            1
            for c in candidates
            if _item_type(c) != "folder" and not _is_video_item(c) and not _is_archive_item(c)
        )
        img_chunk_cap = 1 if total_img_cands <= 10 else 8
        groups: list[list[dict[str, Any]]] = []
        cur_img_group: list[dict[str, Any]] = []
        cur_img_scope: tuple[str, str, str] | None = None
        for cand in candidates:
            is_solo = (
                _item_type(cand) == "folder"
                or _is_video_item(cand)
                or _is_archive_item(cand)
                or is_upscale_resume_folder_name(_item_name(cand))
            )
            if is_solo:
                if cur_img_group:
                    groups.append(cur_img_group)
                    cur_img_group = []
                    cur_img_scope = None
                groups.append([cand])
            else:
                sc = _cand_group_scope(cand)
                if cur_img_group and (sc != cur_img_scope or len(cur_img_group) >= img_chunk_cap):
                    groups.append(cur_img_group)
                    cur_img_group = []
                cur_img_group.append(cand)
                cur_img_scope = sc
        if cur_img_group:
            groups.append(cur_img_group)
    else:
        groupable = not any((_item_type(item) == "folder") for item in candidates) and len({_cand_group_scope(item) for item in candidates}) <= 1
        groups = _download_batches(candidates, dirs["input"], options, job) if groupable else [[item] for item in candidates]

    for index, batch_items in enumerate(groups):
        job.check_cancelled()
        for item in batch_items:
            job.start_item(_queue_item_key(source, item), name=_item_name(item))
        item = batch_items[0]
        orig_queue_items = list(batch_items)
        item_type = _item_type(item) if len(batch_items) == 1 else "batch"
        batch_input = dirs["input"] / f"batch-{index}"
        batch_output = dirs["output"] / f"batch-{index}" / "optimized"
        batch_input.mkdir(parents=True, exist_ok=True)
        batch_output.mkdir(parents=True, exist_ok=True)

        src_resume_prov: Any = None
        src_resume_creds: dict[str, Any] = {}
        src_resume_fid: str | None = None
        direct_assembled_from_resume = False
        batch_results: list[dict[str, Any]] = []

        # Direct handling when user selects a `*__upscale_resume` folder from Cloud Explorer
        if options.get("upscale") and len(batch_items) == 1 and is_upscale_resume_folder_name(_item_name(item)):
            r_prov_name = str(item.get("provider") or (item.get("meta") or {}).get("provider") or source.get("provider") or "").lower()
            r_src = PROVIDERS.get(r_prov_name, src)
            r_creds = item.get("credentials") or source.get("credentials") or {}
            r_fid = str(item.get("id") or item.get("path") or "").strip()
            if r_fid.startswith("id:"):
                r_fid = r_fid[3:].strip()
            inspect_dir = dirs["work"] / f"up_inspect_{index}"
            manifest_in, orig_src_item, rem_items = await inspect_upscale_resume_folder_input(
                job, inspect_dir, source, r_src, item
            )
            shutil.rmtree(inspect_dir, ignore_errors=True)
            if manifest_in and manifest_in.get("is_complete") and rem_items:
                job.set(status="running", step="optimizing")
                job.log(f"[UPSCALE-RESUME] Folder '{_item_name(item)}' đã đủ 100% parts -> Ghép trực tiếp MP4 hoàn chỉnh...")
                assembled_out = await assemble_completed_upscale_resume_folder(
                    job, dirs["work"] / f"up_assemble_{index}", batch_output, r_src, r_creds, manifest_in, rem_items, options
                )
                shutil.rmtree(dirs["work"] / f"up_assemble_{index}", ignore_errors=True)
                out_sz = assembled_out.stat().st_size
                batch_results = [{
                    "name": assembled_out.name,
                    "source_name": str(manifest_in.get("source_filename") or assembled_out.name),
                    "original_size": out_sz,
                    "optimized_size": out_sz,
                    "status": f"Upscaled ({manifest_in.get('target_resolution', '1080p')})",
                    "quality": str(manifest_in.get("selected_model") or "AI"),
                    "mode": "upscale",
                }]
                job.optimized_files.extend(batch_results)
                direct_assembled_from_resume = True
                src_resume_prov = r_src
                src_resume_creds = r_creds
                src_resume_fid = r_fid
                item_type = "file"
                if not _extract_known_item_parent(item) and isinstance(orig_src_item, dict):
                    orig_pid = _extract_known_item_parent(orig_src_item)
                    if orig_pid:
                        item["parent_id"] = orig_pid
                        item["parentId"] = orig_pid
                await _ensure_item_parent_resolved(job, source, target, _live_options(job, options), r_src, item)
            elif manifest_in and isinstance(orig_src_item, dict) and (orig_src_item.get("id") or orig_src_item.get("path")):
                job.log(
                    f"[UPSCALE-RESUME] Đọc manifest từ '{_item_name(item)}' -> Tải file gốc '{orig_src_item.get('name')}' để chạy tiếp các part còn thiếu..."
                )
                src_resume_prov = r_src
                src_resume_creds = r_creds
                src_resume_fid = r_fid
                restored_src = {**orig_src_item, "credentials": r_creds}
                if not _extract_known_item_parent(restored_src):
                    resume_dir_pid = _extract_known_item_parent(item)
                    if resume_dir_pid:
                        restored_src["parent_id"] = resume_dir_pid
                        restored_src["parentId"] = resume_dir_pid
                await _ensure_item_parent_resolved(job, source, target, _live_options(job, options), r_src, restored_src)
                batch_items = [restored_src]
                item = restored_src
                item_type = "file"

        item_failed = False
        optimize_input = batch_input
        active_resume_controllers: list[UpscalePartResumeController] = []

        if not direct_assembled_from_resume:
            job.set(status="running", step="downloading")
            failed_before = job.files_failed
            concurrency = int(options.get("download_concurrency") or FOLDER_DOWNLOAD_CONCURRENCY)
            sem = asyncio.Semaphore(max(1, concurrency))

            async def _download_one_opt(batch_item: dict[str, Any]) -> list[Path]:
                async with sem:
                    try:
                        return await _download_batch_item(job, source, src, batch_item, batch_input)
                    except ProviderFailure as exc:
                        # Retries are already exhausted inside the download; move to the next queue item
                        # and leave this one in the queue so it can be picked up again later.
                        if not is_skippable_download_failure(exc):
                            raise
                        _mark_item_skipped(job, source, batch_item, exc.message)
                        return []

            downloaded = []
            for batch in await asyncio.gather(*(_download_one_opt(batch_item) for batch_item in batch_items)):
                downloaded.extend(batch)
            item_failed = job.files_failed > failed_before
            if item_failed:
                for batch_item in orig_queue_items:
                    _mark_item_skipped(job, source, batch_item, f"{job.files_failed - failed_before} file(s) unavailable after retries")
            if not downloaded:
                job.log(f"No media files found for optimization: {_batch_name(orig_queue_items)}")
                shutil.rmtree(batch_input, ignore_errors=True)
                shutil.rmtree(batch_output.parent, ignore_errors=True)
                if not item_failed:
                    _finish_items(job, source, orig_queue_items)
                continue
            _validate_downloads(downloaded, batch_input)
            job.log(f"Downloaded files: {len(downloaded)}")

            optimize_input = batch_input
            if options.get("extract"):
                job.log("Extract enabled: scanning downloaded files for archives...")
                batch_extract = dirs["output"] / f"batch-{index}" / "extracted"
                outputs = await extract_archives(batch_input, batch_extract, job, _archive_passwords(options), bool(options.get("deleteArchiveAfterExtract")))
                optimize_input = batch_extract
                job.log(f"Extract stage output files: {len(outputs)}")

            if is_file_filter_enabled(options) and optimize_input.exists():
                ff_cfg = parse_file_filter(options)
                if not (options.get("extract") and ff_cfg.categories == ["archive"] and not ff_cfg.formats):
                    for p in list(optimize_input.rglob("*")):
                        if p.is_file() and not should_download_file_item(p.name, options):
                            p.unlink(missing_ok=True)

            if is_auto_convert_enabled(_live_options(job, options)):
                conv_outputs = [p for p in optimize_input.rglob("*") if p.is_file()]
                conv_root, conv_outputs = await _run_auto_convert_stage(
                    job, optimize_input, dirs["output"] / f"batch-{index}", conv_outputs, options, source, fallback_items=orig_queue_items,
                )
                if conv_outputs:
                    optimize_input = conv_root

            job.set(step="optimizing")
            opt_label = "AI upscale" if options.get("upscale") else "image optimization"
            job.log(f"Starting {opt_label}: {_batch_name(orig_queue_items)}")

            opt_extra_kw: dict[str, Any] = {}
            if options.get("upscale") and "part_resume_factory" in inspect.signature(optimize_directory).parameters:
                item_target_pre, item_dst_pre = _item_upload_target(source, target, dst, item, _live_options(job, options))

                def _make_part_resume_hooks(
                    v_path: Path,
                    rel_path: Path,
                    _it_target: dict[str, Any] = item_target_pre,
                    _it_dst: Any = item_dst_pre,
                    _item: dict[str, Any] = item,
                    _idx: int = index,
                    _s_prov: Any = src_resume_prov,
                    _s_creds: dict[str, Any] = src_resume_creds,
                    _s_fid: str | None = src_resume_fid,
                ) -> UpscalePartResumeController:
                    src_ref = (getattr(job, "_source_refs", None) or {}).get(str(v_path.resolve())) or _item
                    cur_live_opts = _live_options(job, options)
                    eff_hook_target, eff_hook_dst = (
                        _item_upload_target(source, target, dst, src_ref, cur_live_opts)
                        if isinstance(src_ref, dict) and src_ref is not _item
                        else (_it_target, _it_dst)
                    )
                    rel_parent = rel_path.parent.as_posix()
                    if rel_parent == ".":
                        rel_parent = ""
                    exp_fname = str(src_ref.get("_upscale_expanded_folder_name") or _item.get("_upscale_expanded_folder_name") or "").strip("/")
                    if exp_fname and (src_ref.get("_upscale_expanded_folder_root_id") or _item.get("_upscale_expanded_folder_root_id")):
                        if rel_parent == exp_fname:
                            rel_parent = ""
                        elif rel_parent.startswith(f"{exp_fname}/"):
                            rel_parent = rel_parent[len(exp_fname) + 1 :]
                    ctrl = UpscalePartResumeController(
                        loop=running_loop,
                        job=job,
                        source=source,
                        target=eff_hook_target,
                        options=cur_live_opts,
                        dst_provider=eff_hook_dst,
                        work_root=dirs["work"] / f"up_ctrl_{_idx}_{len(active_resume_controllers)}",
                        rel_dir_posix=rel_parent,
                        source_item=src_ref,
                        src_resume_provider=_s_prov,
                        src_resume_creds=_s_creds,
                        src_resume_folder_id=_s_fid,
                    )
                    active_resume_controllers.append(ctrl)
                    return ctrl

                opt_extra_kw["part_resume_factory"] = _make_part_resume_hooks

            batch_results = await asyncio.to_thread(
                optimize_directory, optimize_input, batch_output, _live_options(job, options), job,
                cancel_check=job.check_cancelled,
                **opt_extra_kw,
            )
            job.optimized_files.extend(batch_results)

        skipped_in_batch = sum(
            1
            for f in (batch_results or [])
            if str(f.get("status") or "").lower().startswith("skip")
            and not (batch_output / str(f.get("name") or "")).is_file()
        )
        if skipped_in_batch:
            job.files_skipped += skipped_in_batch
        parts_only_in_batch = any(bool(f.get("parts_only")) for f in (batch_results or []))
        batch_files = [p for p in batch_output.rglob("*") if p.is_file()]
        has_converted_batch = bool(getattr(job, "converted_files", None))
        if not batch_files:
            if parts_only_in_batch:
                job.log(f"[UPSCALE-RESUME] Đã sao lưu đủ 100% parts lên Cloud (Space-Saver): {_batch_name(orig_queue_items)}")
            else:
                opt_label_empty = "AI upscale" if options.get("upscale") else "image optimization"
                job.log(f"No output files staged after {opt_label_empty}: {_batch_name(orig_queue_items)}")
            shutil.rmtree(batch_input, ignore_errors=True)
            shutil.rmtree(batch_output.parent, ignore_errors=True)
            if not item_failed:
                _finish_items(job, source, orig_queue_items)
            continue

        actual_batch_processed = [
            f for f in (batch_results or [])
            if not str(f.get("status") or "").lower().startswith("skip")
        ]
        if (actual_batch_processed or has_converted_batch or batch_files) and action is None:
            conf_mode = options.get("confirm_action") or options.get("confirmation_mode")
            if conf_mode == "replace":
                action = "replace"
                job.log("Confirmation strategy: replace original files directly.")
            elif conf_mode in ("upload_new", "auto") or options.get("_auto_confirm_upload_new") or options.get("is_optimize_page") is False:
                action = "upload_new"
                options["_auto_confirm_upload_new"] = True
                job.log("Confirmation strategy: auto upload as new (fallback to replace if failed).")
            else:
                action = _wait_for_confirmation(job, len(batch_results) or len(getattr(job, "converted_files", [])) or len(batch_files))
        action = action or ("replace" if options.get("replace") else "upload_new")
        options["replace"] = action == "replace"
        options.pop("upload_prefix", None)
        exp_folder_name = str(item.get("_upscale_expanded_folder_name") or "").strip()
        if action == "upload_new":
            if item_type == "folder":
                options["upload_prefix"] = f"results/{_item_name(item)} (optimized)"
            elif exp_folder_name:
                options["upload_prefix"] = f"results/{exp_folder_name} (optimized)"
            else:
                options["upload_prefix"] = "results"

        upload_root = batch_output
        if item_type == "folder" or exp_folder_name:
            folder_root = _only_child_dir(batch_output)
            if folder_root:
                upload_root = folder_root
        job.set(status="running", step="uploading")
        item_target, item_dst = _item_upload_target(source, target, dst, item, _live_options(job, options))
        upload_item = {**item, "_replace_refs": _optimized_replace_refs(job, batch_results, batch_output, upload_root, optimize_input)}
        await _upload_outputs_with_retry(job, item_target, options, item_dst, upload_root, upload_item)

        # Only delete `<stem>__upscale_resume` temporary folders AFTER the final `-upscaled.mp4` is safely uploaded!
        for ctrl in active_resume_controllers:
            await ctrl.cleanup_remote_resume_folder()
        if direct_assembled_from_resume and src_resume_fid and src_resume_prov and bool(options.get("upscale_auto_clean_parts", True)):
            try:
                del_src_ref = {
                    "id": src_resume_fid,
                    "path": str(orig_queue_items[0].get("path") or _item_name(orig_queue_items[0])),
                    "name": _item_name(orig_queue_items[0]),
                    "type": "folder",
                }
                if hasattr(src_resume_prov, "delete_item"):
                    await src_resume_prov.delete_item(src_resume_creds, del_src_ref)
                elif hasattr(src_resume_prov, "delete_file"):
                    await src_resume_prov.delete_file(src_resume_creds, del_src_ref)
                job.log(f"[CLEANUP] Đã dọn folder resume nguồn '{_item_name(orig_queue_items[0])}' sau khi ghép & upload thành công.")
            except Exception:
                pass

        shutil.rmtree(batch_input, ignore_errors=True)
        shutil.rmtree(batch_output.parent, ignore_errors=True)
        if not item_failed:
            _finish_items(job, source, [q_it for q_it in orig_queue_items if not _item_is_failed(job, source, q_it)])

    if expanded_parent_folders and not job.failed_items:
        _finish_items(job, source, expanded_parent_folders)

    if not job.optimized_files and not getattr(job, "converted_files", None) and job.files_skipped:
        job.log("No files found for optimization or conversion.")

async def _run_plain_file_batches(job: JobState, dirs: dict[str, Path], source: dict[str, Any], target: dict[str, Any], options: dict[str, Any], src: Any, dst: Any, file_items: list[dict[str, Any]]) -> None:
    if is_file_filter_enabled(options) and file_items:
        file_items = _filter_file_items_for_download(job, source, file_items, options, mark_completed=True)
        if not file_items:
            job.log("[File-Filter] Toàn bộ file riêng lẻ bị loại bỏ bởi bộ lọc tải xuống. Bỏ qua tải!")
            return
    if _is_auto_skip_enabled(options) and file_items:
        checker = _get_target_checker(job, dst, target, options)
        missing_files: list[dict[str, Any]] = []
        for it in file_items:
            parent_pf = str(it.get("_parent_prefix") or "").strip("/")
            sub_opts = dict(options)
            if parent_pf:
                existing_pfx = str(options.get("upload_prefix") or "").strip("/")
                sub_opts["upload_prefix"] = f"{existing_pfx}/{parent_pf}".strip("/") if existing_pfx else parent_pf
            if await checker.item_exists(it, sub_opts, folder_name=parent_pf):
                it_name = _item_name(it)
                job.files_skipped += 1
                job.log(f"[Auto-Skip] File đã tồn tại ở đích, bỏ qua tải: {it_name}")
                _finish_items(job, source, [it])
            else:
                missing_files.append(it)
        file_items = missing_files
        if not file_items:
            job.log("[Auto-Skip] Toàn bộ file riêng lẻ đã tồn tại ở đích. Bỏ qua tải!")
            return
    job.files_to_download = len(file_items)
    from ..providers.pikpak import register_pikpak_relay_candidates
    register_pikpak_relay_candidates(job, file_items)
    if not options.get("extract") and (not job.files_to_upload or not getattr(job, "_pipeline_preallocated", False)):
        job.files_to_upload = max(job.files_to_upload, len(file_items))
        job._pipeline_preallocated = True
    groups = _download_batches(file_items, dirs["input"], options, job)
    is_links_provider = (
        str(source.get("provider") or "").lower() == "links"
        or any(str(i.get("provider") or (i.get("meta") or {}).get("provider") or source.get("provider") or "").lower() == "links" for i in file_items)
    )
    default_concurrency = 1 if is_links_provider else FOLDER_DOWNLOAD_CONCURRENCY
    concurrency = _live_dl_concurrency(job, default_concurrency, options)
    sem = _DynamicSemaphore(lambda: _live_dl_concurrency(job, default_concurrency, options), job=job)

    async def download_one(item: dict[str, Any], batch_input: Path) -> list[Path]:
        async with sem:
            job.check_cancelled()
            live_opts = _live_options(job, options)
            item_name = _item_name(item)
            item_size = _item_size(item)
            item_k = _queue_item_key(source, item)

            if not should_download_file_item(item, live_opts):
                job.files_skipped += 1
                job.log(f"[File-Filter] Skipped file excluded by filter: {item_name}")
                _finish_items(job, source, [item])
                return []

            if _is_auto_skip_enabled(live_opts):
                checker = _get_target_checker(job, dst, target, live_opts)
                parent_pf = str(item.get("_parent_prefix") or "").strip("/")
                sub_opts = dict(live_opts)
                if parent_pf:
                    existing_pfx = str(live_opts.get("upload_prefix") or "").strip("/")
                    sub_opts["upload_prefix"] = f"{existing_pfx}/{parent_pf}".strip("/") if existing_pfx else parent_pf
                if await checker.item_exists(item, sub_opts, folder_name=parent_pf):
                    job.files_skipped += 1
                    job.log(f"[Auto-Skip] File đã tồn tại ở đích, bỏ qua tải: {item_name}")
                    _finish_items(job, source, [item])
                    return []

            rel_parts = _item_rel_dir_parts(item, live_opts)
            dl_dir = batch_input.joinpath(*rel_parts) if rel_parts else batch_input
            dl_dir.mkdir(parents=True, exist_ok=True)

            if item_name:
                safe_cand = safe_name(item_name)
                cand_paths = [dl_dir / safe_cand]
                if not safe_cand.lower().endswith((".mp4", ".mkv", ".webm", ".ts")):
                    cand_paths.append(dl_dir / f"{safe_cand}.mp4")
                for existing in cand_paths:
                    if existing.is_file() and existing.stat().st_size > 0:
                        prev_ref = (getattr(job, "_source_refs", None) or {}).get(str(existing.resolve()))
                        if prev_ref and _queue_item_key(source, prev_ref) != item_k:
                            continue
                        part_files = list(dl_dir.glob(f"{existing.name}*.part*")) + list(dl_dir.glob(f".tmp_ytdlp_*{existing.stem[:8]}*"))
                        if not part_files:
                            job.log(f"[Cache-Hit] File already downloaded in batch: {existing.name} ({existing.stat().st_size} bytes). Skipping re-download.")
                            job.start_file(item_name, phase="download", size=existing.stat().st_size, key=item_k)
                            job.finish_file(item_name, phase="download", size=existing.stat().st_size, key=item_k)
                            if item_k != item_name:
                                job.file_sizes[item_k] = existing.stat().st_size
                            job.files_downloaded += 1
                            _remember_source_ref(job, existing, item)
                            return [existing]

            job.start_file(item_name, phase="download", size=item_size, key=item_k)
            job.start_item(item_k, name=item_name)
            item_prov = str(item.get("provider") or (item.get("meta") or {}).get("provider") or source.get("provider") or "").lower()
            item_src = PROVIDERS.get(item_prov, src)
            item_creds = item.get("credentials") or source.get("credentials") or {}
            try:
                path = await download_with_retry(
                    lambda: item_src.download_file(item_creds, item, dl_dir, job),
                    progress=job, label=item_name,
                )
                actual_size = path.stat().st_size if (path and path.exists()) else item_size
                job.finish_file(item_name, phase="download", size=actual_size, key=item_k)
                if item_k != item_name:
                    job.file_sizes[item_k] = actual_size
                job.files_downloaded += 1
                job.log(f"[{job.files_downloaded}/{job.files_to_download or len(file_items)}] Downloaded: {item_name}")
                _remember_source_ref(job, path, item)
                return [path]
            except ProviderFailure as exc:
                job.finish_file(item_name, phase="download", key=item_k)
                if not is_skippable_download_failure(exc):
                    raise
                _mark_item_skipped(job, source, item, exc.message)
                return []
            except Exception:
                job.finish_file(item_name, phase="download", key=item_k)
                raise

    for index, batch_items in enumerate(groups):
        batch_input = dirs["input"] / f"batch-{index}"
        batch_output = dirs["output"] / f"batch-{index}"
        batch_input.mkdir(parents=True, exist_ok=True)
        for item in batch_items:
            job.start_item(_queue_item_key(source, item), name=_item_name(item))
        job.set(status="running", step="downloading")
        effective_concurrency = max(1, min(concurrency, len(batch_items)))
        job.log(f"Downloading batch {index + 1}/{len(groups)} ({len(batch_items)} files), up to {effective_concurrency} in parallel")
        if str(source.get("provider") or "").lower() == "links":
            downloaded = [path for batch in await asyncio.gather(*(download_one(item, batch_input) for item in batch_items)) for path in batch]
            downloaded = [
                p for p in sorted(batch_input.rglob("*"))
                if p.is_file()
                and not p.name.endswith((".aria2", ".ytdl", ".part", ".tmp"))
                and not (p.name.lower() in ("cookies.txt", "cookie.txt", "cookies.json") or p.name.lower().startswith("cookie"))
                and ".part-Frag" not in p.name
                and not p.name.startswith(".tmp")
                and not p.name.startswith(".")
                and p.stat().st_size > 0
            ]
        else:
            downloaded = [path for batch in await asyncio.gather(*(download_one(item, batch_input) for item in batch_items)) for path in batch]
        downloaded = [p for p in downloaded if p.is_file()]
        if not downloaded:
            shutil.rmtree(batch_input, ignore_errors=True)
            shutil.rmtree(batch_output, ignore_errors=True)
            continue
        _validate_downloads(downloaded, batch_input)
        upload_root = batch_input
        outputs = downloaded
        if options.get("extract"):
            job.log("Extract enabled: scanning downloaded files for archives...")
            upload_root = batch_output / "extracted"
            outputs = await extract_archives(batch_input, upload_root, job, _archive_passwords(options), bool(options.get("deleteArchiveAfterExtract")))
            job.log(f"Extract stage output files: {len(outputs)}")

        if is_auto_convert_enabled(_live_options(job, options)):
            upload_root, outputs = await _run_auto_convert_stage(
                job, upload_root, batch_output, outputs, options, source, fallback_items=batch_items,
            )
            if not outputs:
                shutil.rmtree(batch_input, ignore_errors=True)
                shutil.rmtree(batch_output, ignore_errors=True)
                continue

        job.set(status="running", step="uploading")
        await _upload_outputs_with_retry(job, target, options, dst, upload_root, {"type": "folder"})
        shutil.rmtree(batch_input, ignore_errors=True)
        shutil.rmtree(batch_output, ignore_errors=True)
        _finish_items(job, source, [item for item in batch_items if not _item_is_failed(job, source, item)])

async def _expand_folder_files(
    provider: Any,
    credentials: dict[str, Any],
    folder_item: dict[str, Any],
    current_rel_prefix: str = "",
    job: JobState | None = None,
    _scan_sem: asyncio.Semaphore | None = None,
) -> list[dict[str, Any]]:
    """Recursively list all files in folder_item with their relative paths."""
    folder_id = str(folder_item.get("id") or folder_item.get("path") or "/")
    scan_sem = _scan_sem or asyncio.Semaphore(6)
    listing = folder_item.pop("_prefetched_listing", None) if isinstance(folder_item.get("_prefetched_listing"), dict) else None
    if listing is None:
        try:
            if not hasattr(provider, "list_files"):
                return []
            async with scan_sem:
                listing = await provider.list_files(credentials, folder_id)
        except Exception as exc:
            if job:
                job.log(f"[Warning] Không thể liệt kê nội dung thư mục '{folder_item.get('name') or folder_id}': {exc}")
            return []

    items = listing.get("items") or listing.get("files") or []
    files_result: list[dict[str, Any]] = []
    sub_tasks: list[Any] = []

    for child in items:
        child_type = child.get("type") or ("folder" if (child.get("is_folder") or child.get("isdir")) else "file")
        raw_name = str(child.get("name") or child.get("server_filename") or child.get("id") or "item").replace("\\", "/")
        clean_base_name = PurePosixPath(raw_name).name or raw_name
        if clean_base_name.strip().upper() in {"VAULTDATA", "_VAULTBOX_DATA"}:
            continue
        child_name = safe_name(clean_base_name, is_dir=(child_type == "folder"))
        rel_from_child = str(child.get("_relative_path") or "").replace("\\", "/").strip("/")
        if rel_from_child and "/" in rel_from_child:
            rel_segs = [p for p in rel_from_child.split("/") if p and p not in (".", "..")]
            safe_rel = "/".join(safe_name(p, is_dir=(i < len(rel_segs) - 1)) for i, p in enumerate(rel_segs))
            child_rel = f"{current_rel_prefix}/{safe_rel}" if current_rel_prefix else safe_rel
        else:
            child_rel = f"{current_rel_prefix}/{child_name}" if current_rel_prefix else child_name

        if child_type == "folder":
            sub_tasks.append(_expand_folder_files(provider, credentials, child, child_rel, job, _scan_sem=scan_sem))
        else:
            child_copy = dict(child)
            child_copy["_relative_path"] = child_rel
            child_copy["_parent_folder"] = folder_item
            files_result.append(child_copy)

    if sub_tasks:
        if job and current_rel_prefix and "/" not in current_rel_prefix:
            job.log(f"[Pipeline] Thư mục '{current_rel_prefix}': phát hiện {len(sub_tasks)} thư mục con và {len(files_result)} file gốc, đang quét chi tiết...")
        sub_lists = await asyncio.gather(*sub_tasks)
        for sl in sub_lists:
            files_result.extend(sl)

    return files_result


async def _expand_all_items_to_files(
    source: dict[str, Any],
    items: list[dict[str, Any]],
    src: Any,
    job: JobState | None = None,
) -> list[dict[str, Any]]:
    all_files: list[dict[str, Any]] = []
    fallback_drive_creds: dict[str, Any] = {}
    if job is not None and isinstance(getattr(job, "payload", None), dict):
        tgt = job.payload.get("target") or {}
        if str(tgt.get("provider") or "").lower() == "drive":
            fallback_drive_creds = tgt.get("credentials") or {}

    for item in items:
        item_type = item.get("type") or ("folder" if (item.get("is_folder") or item.get("isdir")) else "file")
        item_prov = str(item.get("provider") or (item.get("meta") or {}).get("provider") or source.get("provider") or "").lower()
        item_src = PROVIDERS.get(item_prov, src)
        item_creds = item.get("credentials") or source.get("credentials") or (fallback_drive_creds if item_prov == "links" else {})

        if item_type == "folder":
            raw_name = str(item.get("name") or item.get("path") or item.get("id") or "folder").replace("\\", "/")
            folder_name = safe_name(PurePosixPath(raw_name).name or raw_name, is_dir=True)
            job_opts = (job.payload.get("options") if job and isinstance(getattr(job, "payload", None), dict) else None) or {}
            pfx_parts = [
                safe_name(p, is_dir=True)
                for p in str(item.get("_parent_prefix") or "").replace("\\", "/").strip("/").split("/")
                if p and p not in (".", "..")
            ] if job_opts.get("preserveFolderStructure") is not False else []
            folder_rel_root = "/".join([*pfx_parts, folder_name]) if pfx_parts else folder_name
            folder_files = await _expand_folder_files(item_src, item_creds, item, folder_rel_root, job)
            if job and folder_files:
                job.log(f"[Pipeline] Đã quét xong thư mục '{folder_rel_root}': tổng cộng {len(folder_files)} file.")
            all_files.extend(folder_files)
        else:
            file_copy = dict(item)
            job_opts = (job.payload.get("options") if job and isinstance(getattr(job, "payload", None), dict) else None) or {}
            rel_parts = _item_rel_dir_parts(file_copy, job_opts)
            if rel_parts:
                file_copy["_relative_path"] = "/".join([*rel_parts, _item_name(item)])
            elif "_relative_path" not in file_copy:
                file_copy["_relative_path"] = _item_name(item)
            all_files.append(file_copy)
    return all_files


async def _resolve_smart_folder_units(
    source: dict[str, Any],
    items: list[dict[str, Any]],
    src: Any,
    job: JobState | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    If any folder item contains subfolders, expand it into individual subfolders
    so each subfolder is processed, uploaded, and cleaned up independently.
    """
    resolved_folders: list[dict[str, Any]] = []
    resolved_files: list[dict[str, Any]] = []
    fallback_drive_creds: dict[str, Any] = {}
    if job is not None and isinstance(getattr(job, "payload", None), dict):
        tgt = job.payload.get("target") or {}
        if str(tgt.get("provider") or "").lower() == "drive":
            fallback_drive_creds = tgt.get("credentials") or {}

    for item in items:
        item_type = item.get("type") or ("folder" if (item.get("is_folder") or item.get("isdir")) else "file")
        if item_type != "folder":
            resolved_files.append(item)
            continue

        item_prov = str(item.get("provider") or (item.get("meta") or {}).get("provider") or source.get("provider") or "").lower()
        item_src = PROVIDERS.get(item_prov, src)
        item_creds = item.get("credentials") or source.get("credentials") or (fallback_drive_creds if item_prov == "links" else {})
        raw_name = str(item.get("name") or item.get("path") or item.get("id") or "folder").replace("\\", "/")
        f_name = safe_name(PurePosixPath(raw_name).name or raw_name, is_dir=True)
        folder_id = str(item.get("id") or item.get("path") or "/")

        if not hasattr(item_src, "list_files"):
            resolved_folders.append(item)
            continue

        try:
            prefetched = item.get("_prefetched_listing") if isinstance(item.get("_prefetched_listing"), dict) else None
            listing = item.pop("_prefetched_listing", None) if prefetched is not None else None
            if listing is None:
                listing = await item_src.list_files(item_creds, folder_id)
            resolved_title = str(listing.get("name") or "").strip()
            if resolved_title and item_prov == "links":
                from ..providers.links import is_placeholder_link_name
                if is_placeholder_link_name(item.get("name"), folder_id):
                    f_name = safe_name(resolved_title, is_dir=True)
                    item["name"] = f_name
            children = listing.get("items") or listing.get("files") or []
        except Exception:
            resolved_folders.append(item)
            continue

        subfolders = [
            c for c in children
            if (c.get("type") == "folder" or c.get("is_folder") or c.get("isdir"))
            and str(c.get("name") or c.get("server_filename") or "").strip().upper() not in {"VAULTDATA", "_VAULTBOX_DATA"}
        ]
        child_files = [
            c for c in children
            if not (c.get("type") == "folder" or c.get("is_folder") or c.get("isdir"))
            and str(c.get("name") or c.get("server_filename") or "").strip().upper() not in {"VAULTDATA", "_VAULTBOX_DATA"}
        ]

        if subfolders:
            if job:
                job.log(f"[Smart Folder] Phát hiện thư mục '{f_name}' chứa {len(subfolders)} thư mục con -> Tự động tách thành từng thư mục con để tải & dọn dẹp độc lập.")
            for sf in subfolders:
                sf_copy = dict(sf)
                sf_copy["_parent_prefix"] = f_name
                sf_copy.setdefault("credentials", item_creds)
                sf_copy.setdefault("provider", item_prov)
                resolved_folders.append(sf_copy)
            for cf in child_files:
                cf_copy = dict(cf)
                cf_copy["_parent_prefix"] = f_name
                cf_copy.setdefault("credentials", item_creds)
                cf_copy.setdefault("provider", item_prov)
                resolved_files.append(cf_copy)
        else:
            if prefetched is not None:
                item["_prefetched_listing"] = listing
            resolved_folders.append(item)

    return resolved_folders, resolved_files


async def _run_smart_folder_batches(
    job: JobState,
    dirs: dict[str, Path],
    source: dict[str, Any],
    target: dict[str, Any],
    options: dict[str, Any],
    src: Any,
    dst: Any,
    items: list[dict[str, Any]],
) -> None:
    folder_items, file_items = await _resolve_smart_folder_units(source, items, src, job)
    total_groups = len(folder_items) + (1 if file_items else 0)

    job.log(f"[Smart Folder] Bắt đầu truyền tải theo từng thư mục ({len(folder_items)} folder, {len(file_items)} file)")

    for idx, f_item in enumerate(folder_items, 1):
        job.check_cancelled()
        raw_name = str(f_item.get("name") or f_item.get("path") or f_item.get("id") or f"folder_{idx}").replace("\\", "/")
        f_name = safe_name(PurePosixPath(raw_name).name or raw_name)
        f_key = _queue_item_key(source, f_item)
        job.start_item(f_key, name=f_name)

        job.log(f"[Smart Folder {idx}/{total_groups}] >>> Bắt đầu xử lý thư mục: {f_name}")
        batch_input = dirs["input"] / f"folder-batch-{idx}"
        batch_output = dirs["output"] / f"folder-batch-{idx}"
        folder_dir = batch_input / f_name
        folder_dir.mkdir(parents=True, exist_ok=True)
        batch_output.mkdir(parents=True, exist_ok=True)

        job.set(status="running", step="downloading")
        f_prov = str(f_item.get("provider") or (f_item.get("meta") or {}).get("provider") or source.get("provider") or "").lower()
        f_src = PROVIDERS.get(f_prov, src)
        f_creds = f_item.get("credentials") or source.get("credentials") or {}
        failed_before = job.files_failed

        sub_options = dict(options)
        parent_pfx = str(f_item.get("_parent_prefix") or "").strip("/")
        if parent_pfx:
            existing_pfx = str(options.get("upload_prefix") or "").strip("/")
            sub_options["upload_prefix"] = f"{existing_pfx}/{parent_pfx}".strip("/") if existing_pfx else parent_pfx

        folder_files: list[dict[str, Any]] = []
        if hasattr(f_src, "list_files"):
            try:
                folder_files = await _expand_folder_files(f_src, f_creds, f_item, f_name, job)
            except Exception:
                folder_files = []

        if folder_files and is_file_filter_enabled(options):
            kept_folder_files: list[dict[str, Any]] = []
            for it in folder_files:
                if should_download_file_item(it, options):
                    kept_folder_files.append(it)
                else:
                    it_rel = it.get("_relative_path") or f"{f_name}/{_item_name(it)}"
                    job.files_skipped += 1
                    job.log(f"[File-Filter] Skipped file in folder '{f_name}' excluded by filter: {it_rel}")
            folder_files = kept_folder_files
            if not folder_files:
                job.log(f"[Smart Folder {idx}/{total_groups}] [File-Filter] Toàn bộ file trong thư mục '{f_name}' bị loại bỏ bởi bộ lọc tải xuống. Bỏ qua thư mục!")
                _finish_items(job, source, [f_item])
                shutil.rmtree(batch_input, ignore_errors=True)
                shutil.rmtree(batch_output, ignore_errors=True)
                continue

        if folder_files and _is_auto_skip_enabled(options):
            checker = _get_target_checker(job, dst, target, options)
            missing_folder_files: list[dict[str, Any]] = []
            skipped_in_folder = 0
            for it in folder_files:
                if await checker.item_exists(it, sub_options, folder_name=f_name):
                    it_rel = it.get("_relative_path") or f"{f_name}/{_item_name(it)}"
                    job.files_skipped += 1
                    skipped_in_folder += 1
                    job.log(f"[Auto-Skip] File đã tồn tại ở đích, bỏ qua tải: {it_rel}")
                else:
                    missing_folder_files.append(it)
            if skipped_in_folder:
                job.log(f"[Auto-Skip] Thư mục '{f_name}': Đã bỏ qua {skipped_in_folder}/{len(folder_files)} file đã có ở đích, còn {len(missing_folder_files)} file cần tải.")
            if not missing_folder_files:
                job.log(f"[Smart Folder {idx}/{total_groups}] [Auto-Skip] Toàn bộ file trong thư mục '{f_name}' đã tồn tại ở đích. Bỏ qua thư mục!")
                _finish_items(job, source, [f_item])
                shutil.rmtree(batch_input, ignore_errors=True)
                shutil.rmtree(batch_output, ignore_errors=True)
                continue
            folder_files = missing_folder_files

        if folder_files:
            needs_batches = _needs_download_batches(folder_files, dirs["input"], options)
            file_batches = _download_batches(folder_files, dirs["input"], options, job) if needs_batches else [folder_files]
            if len(file_batches) > 1:
                total_sz = sum(_item_size(it) for it in folder_files)
                job.log(f"[Smart Folder {idx}/{total_groups}] [Disk Guard] Thư mục {f_name} có {len(folder_files)} file ({_gb(total_sz)}GB) vượt ngân sách đĩa Colab -> Tự động chia thành {len(file_batches)} đợt tải & upload để giải phóng đĩa liên tục.")

            for b_idx, b_files in enumerate(file_batches, 1):
                job.check_cancelled()
                from ..providers.pikpak import register_pikpak_relay_candidates
                register_pikpak_relay_candidates(job, b_files)
                if len(file_batches) > 1:
                    job.log(f"[Smart Folder {idx}/{total_groups}] Đợt {b_idx}/{len(file_batches)}: Đang tải {len(b_files)} file của thư mục {f_name}...")

                conc = _live_dl_concurrency(job, FOLDER_DOWNLOAD_CONCURRENCY, options)
                dl_sem = _DynamicSemaphore(lambda: _live_dl_concurrency(job, FOLDER_DOWNLOAD_CONCURRENCY, options), job=job)

                async def dl_sub(it: dict[str, Any]) -> list[Path]:
                    async with dl_sem:
                        job.check_cancelled()
                        live_opts = _live_options(job, sub_options)
                        it_name = _item_name(it)
                        it_rel = it.get("_relative_path") or f"{f_name}/{it_name}"
                        it_size = _item_size(it)
                        it_k = _queue_item_key(source, it)
                        if not should_download_file_item(it, live_opts):
                            job.files_skipped += 1
                            job.log(f"[File-Filter] Skipped file excluded by filter: {it_rel}")
                            return []
                        if _is_auto_skip_enabled(live_opts):
                            checker = _get_target_checker(job, dst, target, live_opts)
                            if await checker.item_exists(it, sub_options, folder_name=f_name):
                                job.files_skipped += 1
                                job.log(f"[Auto-Skip] File đã tồn tại ở đích, bỏ qua tải: {it_rel}")
                                return []
                        target_dir = batch_input / PurePosixPath(it_rel).parent
                        target_dir.mkdir(parents=True, exist_ok=True)
                        job.start_file(it_name, phase="download", size=it_size, key=it_k)
                        it_prov = str(it.get("provider") or (it.get("meta") or {}).get("provider") or f_prov).lower()
                        it_src = PROVIDERS.get(it_prov, f_src)
                        it_creds = it.get("credentials") if (isinstance(it.get("credentials"), dict) and (it.get("credentials") or it_prov == "links")) else f_creds
                        try:
                            p = await download_with_retry(
                                lambda: it_src.download_file(it_creds, it, target_dir, job),
                                progress=job, label=it_name,
                            )
                            act_sz = p.stat().st_size if (p and p.exists()) else it_size
                            job.finish_file(it_name, phase="download", size=act_sz, key=it_k)
                            job.files_downloaded += 1
                            job.log(f"[{job.files_downloaded}/{job.files_to_download or job.files_downloaded}] Downloaded: {it_name}")
                            _remember_source_ref(job, p, it)
                            return [p]
                        except ProviderFailure as exc:
                            job.finish_file(it_name, phase="download", key=it_k)
                            if not is_skippable_download_failure(exc):
                                raise
                            _mark_item_skipped(job, source, it, exc.message)
                            return []

                batch_downloaded = [p for batch in await asyncio.gather(*(dl_sub(it) for it in b_files)) for p in batch if p.is_file()]
                if not batch_downloaded:
                    continue

                upload_root = batch_input
                outputs = batch_downloaded
                live_opts = _live_options(job, sub_options)
                if live_opts.get("extract"):
                    extract_root = batch_output / "extracted"
                    outputs = await extract_archives(batch_input, extract_root, job, _archive_passwords(live_opts), bool(live_opts.get("deleteArchiveAfterExtract")))
                    upload_root = extract_root

                if is_auto_convert_enabled(live_opts):
                    upload_root, outputs = await _run_auto_convert_stage(
                        job, upload_root, batch_output, outputs, sub_options, source, fallback_items=[f_item],
                    )
                    if not outputs:
                        shutil.rmtree(batch_input, ignore_errors=True)
                        shutil.rmtree(batch_output, ignore_errors=True)
                        batch_input.mkdir(parents=True, exist_ok=True)
                        batch_output.mkdir(parents=True, exist_ok=True)
                        continue

                if _should_process_video_thumbnails(live_opts, job.payload):
                    try:
                        from ..utils.video_thumbnail import process_video_thumbnails
                        outputs = await asyncio.to_thread(process_video_thumbnails, outputs, live_opts, job)
                    except Exception as exc:
                        job.log(f"[Thumbnail] Warning during video thumbnailing: {exc}")

                job.set(status="running", step="uploading")
                if len(file_batches) > 1:
                    job.log(f"[Smart Folder {idx}/{total_groups}] [Disk Guard] Đang upload đợt {b_idx}/{len(file_batches)} ({len(outputs)} files) của thư mục {f_name}...")
                else:
                    job.log(f"[Smart Folder {idx}/{total_groups}] Đang upload thư mục {f_name} ({len(outputs)} files) lên đích...")

                job._upload_log_total = len(folder_files)
                _live_options(job, sub_options)
                await _upload_outputs_with_retry(job, target, sub_options, dst, upload_root, f_item)

                if _live_options(job, sub_options).get("cleanupAfterFinish", True) or len(file_batches) > 1:
                    shutil.rmtree(batch_input, ignore_errors=True)
                    shutil.rmtree(batch_output, ignore_errors=True)
                    batch_input.mkdir(parents=True, exist_ok=True)
                    batch_output.mkdir(parents=True, exist_ok=True)
                    if len(file_batches) > 1:
                        job.log(f"[Smart Folder {idx}/{total_groups}] [Disk Guard] Đã dọn dẹp đĩa đợt {b_idx}/{len(file_batches)}, giải phóng không gian Colab ({_gb(_get_free_disk_bytes(dirs['input']))}GB trống) để tải đợt tiếp.")

            _finish_items(job, source, [f_item])
            job.log(f"[Smart Folder {idx}/{total_groups}] ✓ Hoàn tất thư mục: {f_name}")
            shutil.rmtree(batch_input, ignore_errors=True)
            shutil.rmtree(batch_output, ignore_errors=True)
        else:
            try:
                downloaded = await f_src.download_folder(f_creds, f_item, folder_dir, job)
            except ProviderFailure as exc:
                if not is_skippable_download_failure(exc):
                    raise
                _mark_item_skipped(job, source, f_item, exc.message)
                shutil.rmtree(batch_input, ignore_errors=True)
                shutil.rmtree(batch_output, ignore_errors=True)
                continue

            if job.files_failed > failed_before:
                _mark_item_skipped(job, source, f_item, f"{job.files_failed - failed_before} file(s) unavailable after retries")

            if not downloaded:
                job.log(f"[Smart Folder {idx}/{total_groups}] Thư mục trống hoặc không có file: {f_name}")
                shutil.rmtree(batch_input, ignore_errors=True)
                shutil.rmtree(batch_output, ignore_errors=True)
                if not (job.files_failed > failed_before):
                    _finish_items(job, source, [f_item])
                continue

            upload_root = batch_input
            outputs = downloaded
            live_opts = _live_options(job, sub_options)
            if live_opts.get("extract"):
                job.log(f"[Smart Folder {idx}/{total_groups}] Giải nén các file nén trong thư mục {f_name}...")
                extract_root = batch_output / "extracted"
                outputs = await extract_archives(batch_input, extract_root, job, _archive_passwords(live_opts), bool(live_opts.get("deleteArchiveAfterExtract")))
                upload_root = extract_root
                job.log(f"Extract stage output files: {len(outputs)}")

            if is_auto_convert_enabled(live_opts):
                upload_root, outputs = await _run_auto_convert_stage(
                    job, upload_root, batch_output, outputs, sub_options, source, fallback_items=[f_item],
                )
                if not outputs:
                    shutil.rmtree(batch_input, ignore_errors=True)
                    shutil.rmtree(batch_output, ignore_errors=True)
                    _finish_items(job, source, [f_item])
                    continue

            if _should_process_video_thumbnails(live_opts, job.payload):
                try:
                    from ..utils.video_thumbnail import process_video_thumbnails
                    outputs = await asyncio.to_thread(
                        process_video_thumbnails,
                        outputs,
                        live_opts,
                        job,
                    )
                except Exception as exc:
                    job.log(f"[Thumbnail] Warning during video thumbnailing: {exc}")

            job.set(status="running", step="uploading")
            job.log(f"[Smart Folder {idx}/{total_groups}] Đang upload thư mục {f_name} ({len(outputs)} files) lên đích...")
            job._upload_log_total = len(outputs)
            _live_options(job, sub_options)
            await _upload_outputs_with_retry(job, target, sub_options, dst, upload_root, f_item)

            if _live_options(job, sub_options).get("cleanupAfterFinish", True):
                shutil.rmtree(batch_input, ignore_errors=True)
                shutil.rmtree(batch_output, ignore_errors=True)
                job.log(f"[Smart Folder {idx}/{total_groups}] Đã dọn dẹp đĩa tạm Colab cho thư mục {f_name}.")

            _finish_items(job, source, [f_item])
            job.log(f"[Smart Folder {idx}/{total_groups}] ✓ Hoàn tất thư mục: {f_name}")

    if file_items:
        file_grp = len(folder_items) + 1
        job.log(f"[Smart Folder {file_grp}/{total_groups}] >>> Bắt đầu xử lý {len(file_items)} file riêng lẻ...")
        await _run_plain_file_batches(job, dirs, source, target, options, src, dst, file_items)

    if not job.failed_items:
        _mark_remaining_items_completed(job, source)


async def _run_file_pipeline_batches(
    job: JobState,
    dirs: dict[str, Path],
    source: dict[str, Any],
    target: dict[str, Any],
    options: dict[str, Any],
    src: Any,
    dst: Any,
    items: list[dict[str, Any]],
) -> None:
    job.log("[Pipeline] Đang kiểm tra và quét danh sách file...")
    file_items = await _expand_all_items_to_files(source, items, src, job)

    if not file_items:
        file_items = [it for it in items if not (it.get("type") == "folder" or it.get("is_folder"))]
        folder_items = [it for it in items if (it.get("type") == "folder" or it.get("is_folder"))]
        if folder_items:
            job.log(f"[Pipeline] Xử lý {len(folder_items)} thư mục theo smart folder...")
            await _run_smart_folder_batches(job, dirs, source, target, options, src, dst, folder_items)
            if not file_items:
                return

    if not file_items:
        return

    if is_file_filter_enabled(options) and file_items:
        file_items = _filter_file_items_for_download(job, source, file_items, options, mark_completed=True)
        if not file_items:
            job.log(f"[Pipeline] [File-Filter] Toàn bộ file đã bị loại bỏ bởi bộ lọc tải xuống. Hoàn tất!")
            _mark_remaining_items_completed(job, source)
            return

    if _is_auto_skip_enabled(options) and file_items:
        job.log(f"[Auto-Skip] Đang kiểm tra đối chiếu {len(file_items)} file với thư mục đích...")
        checker = _get_target_checker(job, dst, target, options)
        missing_files: list[dict[str, Any]] = []
        for it in file_items:
            parent_folder = it.get("_parent_folder") or {}
            f_name = safe_name(PurePosixPath(str(parent_folder.get("name") or parent_folder.get("path") or "")).name, is_dir=True) if parent_folder else ""
            if await checker.item_exists(it, options, folder_name=f_name):
                rel_p = it.get("_relative_path") or _item_name(it)
                job.files_skipped += 1
                job.log(f"[Auto-Skip] File đã tồn tại ở đích, bỏ qua tải: {rel_p}")
                if not it.get("_parent_folder"):
                    _finish_items(job, source, [it])
            else:
                missing_files.append(it)
        if job.files_skipped and missing_files:
            job.log(f"[Auto-Skip] Đã bỏ qua {job.files_skipped} file đã có ở đích, còn {len(missing_files)} file cần tải.")
        file_items = missing_files
        if not file_items:
            job.log(f"[Pipeline] [Auto-Skip] Toàn bộ {job.files_skipped} file đã tồn tại ở đích. Hoàn tất!")
            _mark_remaining_items_completed(job, source)
            return

    job.files_to_download = len(file_items)
    job.files_to_upload = len(file_items)
    from ..providers.pikpak import register_pikpak_relay_candidates
    register_pikpak_relay_candidates(job, file_items)
    job._pipeline_preallocated = True
    job._upload_log_total = len(file_items)
    job._upload_log_done = 0

    dl_concurrency = _live_dl_concurrency(job, FOLDER_DOWNLOAD_CONCURRENCY, options)
    ul_concurrency = _live_ul_concurrency(job, UPLOAD_FILE_CONCURRENCY, options)
    dl_sem = _DynamicSemaphore(lambda: _live_dl_concurrency(job, FOLDER_DOWNLOAD_CONCURRENCY, options), job=job)
    ul_sem = _DynamicSemaphore(lambda: _live_ul_concurrency(job, UPLOAD_FILE_CONCURRENCY, options), job=job)
    pipeline_gate = _UploadGate()
    job._upload_gate = pipeline_gate

    job.log(f"[Pipeline] Bắt đầu truyền tải File-by-File ({len(file_items)} file, download: {max(1, dl_concurrency)} items song song, upload: {max(1, ul_concurrency)} items song song)")

    async def process_one_file(idx: int, item: dict[str, Any]) -> None:
        item_name = _item_name(item)
        item_size = _item_size(item)
        item_k = _queue_item_key(source, item)
        item_prov = str(item.get("provider") or (item.get("meta") or {}).get("provider") or source.get("provider") or "").lower()
        item_src = PROVIDERS.get(item_prov, src)
        item_creds = item.get("credentials") or source.get("credentials") or {}
        rel_path = item.get("_relative_path") or item_name

        pipe_in = dirs["input"] / f"pipe-{idx}"
        pipe_out = dirs["output"] / f"pipe-{idx}"
        pipe_in.mkdir(parents=True, exist_ok=True)

        if "/" in rel_path:
            parent_parts = [
                safe_name(p, is_dir=True)
                for p in PurePosixPath(rel_path).parent.parts
                if p and p not in (".", "..", "/")
            ]
            save_parent = pipe_in.joinpath(*parent_parts) if parent_parts else pipe_in
            save_parent.mkdir(parents=True, exist_ok=True)
            dl_dest = save_parent
        else:
            dl_dest = pipe_in

        wait_attempts = 0
        while _is_disk_low(dirs["input"], needed_bytes=item_size, min_reserve=MIN_FREE_DISK_BYTES) and wait_attempts < 60:
            job.log(f"[Disk Guard] Dung lượng đĩa còn thấp ({_gb(_get_free_disk_bytes(dirs['input']))}GB). Chờ upload hoàn tất để giải phóng đĩa trước khi tải {item_name}...")
            await asyncio.sleep(2.0)
            wait_attempts += 1
            job.check_cancelled()

        async with dl_sem:
            job.check_cancelled()
            live_opts = _live_options(job, options)
            if not should_download_file_item(item, live_opts):
                job.files_skipped += 1
                job.log(f"[File-Filter] Skipped file excluded by filter: {rel_path}")
                if not item.get("_parent_folder"):
                    _finish_items(job, source, [item])
                shutil.rmtree(pipe_in, ignore_errors=True)
                return
            if _is_auto_skip_enabled(live_opts):
                checker = _get_target_checker(job, dst, target, live_opts)
                parent_folder = item.get("_parent_folder") or {}
                f_name = safe_name(PurePosixPath(str(parent_folder.get("name") or parent_folder.get("path") or "")).name, is_dir=True) if parent_folder else ""
                if await checker.item_exists(item, live_opts, folder_name=f_name):
                    job.files_skipped += 1
                    job.log(f"[Auto-Skip] File đã tồn tại ở đích, bỏ qua tải: {rel_path}")
                    if not item.get("_parent_folder"):
                        _finish_items(job, source, [item])
                    shutil.rmtree(pipe_in, ignore_errors=True)
                    return
            job.start_file(item_name, phase="download", size=item_size, key=item_k)
            job.start_item(item_k, name=item_name)
            sz_label = f" ({item_size / (1024 * 1024):.1f} MB)" if item_size > 0 else ""
            job.log(f"[Pipeline] ↓ Đang tải: {rel_path}{sz_label}")
            try:
                path = await download_with_retry(
                    lambda: item_src.download_file(item_creds, item, dl_dest, job),
                    progress=job, label=item_name,
                )
                actual_name = path.name if (path and path.exists()) else item_name
                actual_size = path.stat().st_size if (path and path.exists()) else item_size
                job.finish_file(item_name, phase="download", size=actual_size, key=item_k)
                if item_k != item_name:
                    job.file_sizes[item_k] = actual_size
                job.files_downloaded += 1
                job.log(f"[{job.files_downloaded}/{job.files_to_download}] Downloaded: {actual_name}")
                _remember_source_ref(job, path, item)
            except ProviderFailure as exc:
                job.finish_file(item_name, phase="download", key=item_k)
                if not is_skippable_download_failure(exc):
                    raise
                _mark_item_skipped(job, source, item, exc.message)
                shutil.rmtree(pipe_in, ignore_errors=True)
                return
            except Exception:
                job.finish_file(item_name, phase="download", key=item_k)
                shutil.rmtree(pipe_in, ignore_errors=True)
                raise

        upload_root = pipe_in
        outputs = [p for p in upload_root.rglob("*") if p.is_file()]
        if options.get("extract") and is_archive_name(path.name):
            pipe_out.mkdir(parents=True, exist_ok=True)
            upload_root = pipe_out / "extracted"
            outputs = await extract_archives(pipe_in, upload_root, job, _archive_passwords(options), bool(options.get("deleteArchiveAfterExtract")))

        if is_auto_convert_enabled(_live_options(job, options)):
            pipe_out.mkdir(parents=True, exist_ok=True)
            upload_root, outputs = await _run_auto_convert_stage(
                job, upload_root, pipe_out, outputs, options, source, fallback_items=[item],
            )
            if not outputs:
                if options.get("cleanupAfterFinish", True):
                    shutil.rmtree(pipe_in, ignore_errors=True)
                    shutil.rmtree(pipe_out, ignore_errors=True)
                return

        if _should_process_video_thumbnails(options, job.payload):
            try:
                from ..utils.video_thumbnail import process_video_thumbnails
                files_to_thumb = [p for p in upload_root.rglob("*") if p.is_file()]
                await asyncio.to_thread(process_video_thumbnails, files_to_thumb, options, job)
            except Exception as exc:
                job.log(f"[Thumbnail] Warning during video thumbnailing: {exc}")

        try:
            async with ul_sem:
                if job.files_downloaded >= job.files_to_download:
                    job.set(status="running", step="uploading")
                job.log(f"[Pipeline] Upload ngay file vừa tải: {rel_path}")
                await _upload_outputs_with_retry(job, target, options, dst, upload_root, item)
            _finish_items(job, source, [item])
        except JobCancelled:
            raise
        except Exception as exc:
            if pipeline_gate.abort is not None and isinstance(pipeline_gate.abort, JobCancelled):
                raise pipeline_gate.abort
            job.files_skipped += 1
            _mark_item_skipped(job, source, item, f"Upload error: {exc}")
            job.log(f"[Pipeline] [SKIP] Lỗi upload cho {item_name}: {exc}. Bỏ qua file này và tiếp tục...")
        finally:
            if options.get("cleanupAfterFinish", True):
                shutil.rmtree(pipe_in, ignore_errors=True)
                shutil.rmtree(pipe_out, ignore_errors=True)

    try:
        await asyncio.gather(*(process_one_file(i, item) for i, item in enumerate(file_items)))
    finally:
        job._upload_gate = None
    if not job.failed_items:
        _mark_remaining_items_completed(job, source)


async def _download_batch_item(job: JobState, source: dict[str, Any], src: Any, item: dict[str, Any], batch_input: Path) -> list[Path]:
    item_type = item.get("type") or ("folder" if item.get("is_folder") else "file")
    item_prov = str(item.get("provider") or (item.get("meta") or {}).get("provider") or source.get("provider") or "").lower()
    item_src = PROVIDERS.get(item_prov, src)
    item_creds = item.get("credentials") or source.get("credentials") or {}
    if item_type == "folder":
        raw_name = str(item.get("name") or item.get("path") or item.get("id") or "folder").replace("\\", "/")
        folder_dir = batch_input / safe_name(PurePosixPath(raw_name).name or raw_name)
        folder_dir.mkdir(parents=True, exist_ok=True)
        return await item_src.download_folder(item_creds, item, folder_dir, job)
    job.files_to_download += 1
    item_name = _item_name(item)
    item_size = _item_size(item)
    item_k = _queue_item_key(source, item)
    dl_dest = batch_input
    rel_sub = str(item.get("_relative_path") or "").replace("\\", "/").strip("/")
    if rel_sub and "/" in rel_sub:
        rel_parts = [p for p in rel_sub.split("/")[:-1] if p and p not in (".", "..")]
        if rel_parts:
            dl_dest = batch_input.joinpath(*(safe_name(p, is_dir=True) for p in rel_parts))
            dl_dest.mkdir(parents=True, exist_ok=True)
    job.start_file(item_name, phase="download", size=item_size, key=item_k)
    job.start_item(item_k, name=item_name)
    try:
        path = await download_with_retry(
            lambda: item_src.download_file(item_creds, item, dl_dest, job),
            progress=job, label=item_name,
        )
        actual_size = path.stat().st_size if (path and path.exists()) else item_size
        job.finish_file(item_name, phase="download", size=actual_size, key=item_k)
        if item_k != item_name:
            job.file_sizes[item_k] = actual_size
        job.files_downloaded += 1
        job.log(f"[{job.files_downloaded}/{job.files_to_download}] Downloaded: {item_name}")
        _remember_source_ref(job, path, item)
        return [path]
    except Exception:
        job.finish_file(item_name, phase="download", key=item_k)
        raise

async def _run_backup_resume_batches(
    job: JobState,
    dirs: dict[str, Path],
    source: dict[str, Any],
    target: dict[str, Any],
    options: dict[str, Any],
    src: Any,
    dst: Any,
    items: list[dict[str, Any]],
) -> None:
    from .hls_backup_pipeline import run_resumable_backup_pipeline
    file_items = [it for it in items if not (it.get("type") == "folder" or it.get("is_folder"))]
    raw_folder_items = [it for it in items if (it.get("type") == "folder" or it.get("is_folder"))]

    resume_folder_items = []
    plain_folder_items = []
    for it in raw_folder_items:
        f_name = str(it.get("name") or it.get("path") or it.get("id") or "")
        if f_name.endswith("__backup_resume") or options.get("resume_from_backup"):
            resume_folder_items.append(it)
        else:
            plain_folder_items.append(it)

    pipeline_items = list(file_items) + resume_folder_items
    job.files_to_download = len(pipeline_items)
    job.files_to_upload = len(pipeline_items)

    dl_concurrency = _live_dl_concurrency(job, FOLDER_DOWNLOAD_CONCURRENCY, options)
    dl_sem = _DynamicSemaphore(lambda: _live_dl_concurrency(job, FOLDER_DOWNLOAD_CONCURRENCY, options), job=job)

    skip_segs = options.get("skip_broken_segments") or options.get("skipBrokenSegments")
    skip_msg = ""
    if skip_segs:
        max_sk = options.get("max_skipped_segments") or options.get("maxSkippedSegments")
        try:
            max_sk_str = f"tối đa {int(max_sk)}" if max_sk and int(max_sk) > 0 else "không giới hạn"
        except (ValueError, TypeError):
            max_sk_str = "không giới hạn"
        skip_msg = f", bỏ qua segment lỗi: {max_sk_str}"
    job.log(f"[Backup-Resume] Kích hoạt chế độ Sao lưu phân đoạn Resumable ({len(pipeline_items)} mục, song song: {dl_concurrency} items{skip_msg})")

    async def process_one_item(idx: int, item: dict[str, Any]) -> None:
        item_name = _item_name(item)
        item_k = _queue_item_key(source, item)
        item_url = str(item.get("path") or item.get("id") or item.get("url") or "")
        is_backup_folder = (item in resume_folder_items) or item_name.endswith("__backup_resume") or options.get("resume_from_backup")
        is_stream = is_backup_folder or any(k in item_url.lower() for k in (".m3u8", ".mpd", "/hls/", "stream")) or str(source.get("provider") or "").lower() == "links"

        item_safe_id = f"{idx}_{safe_name(item_name)}"
        item_dirs = {
            "input": dirs["input"] / f"resume_in_{item_safe_id}",
            "work": dirs["work"] / f"resume_work_{item_safe_id}",
            "output": dirs["output"] / f"resume_out_{item_safe_id}",
        }
        for d in item_dirs.values():
            d.mkdir(parents=True, exist_ok=True)

        async with dl_sem:
            job.check_cancelled()
            if is_stream:
                job.start_item(item_k, name=item_name)
                attempt_gen = get_retry_generation(job)
                try:
                    live_dst = PROVIDERS.get(str(target.get("provider") or "").lower(), dst)
                    final_file = await run_resumable_backup_pipeline(
                        job, item_dirs, source, target, options, src, live_dst, item
                    )
                    if final_file is not None:
                        # Fully completed: all segments backed up + merged + uploaded
                        job.files_downloaded += 1
                        job.files_uploaded += 1
                        job.uploaded_files.add(item_name)
                        _finish_items(job, source, [item])
                        job.log(f"[Backup-Resume] Hoàn tất truyền tải file: {item_name}")
                    elif item.get("_auto_skipped"):
                        _finish_items(job, source, [item])
                    else:
                        # Partial session: segments backed up to cloud but not yet fully merged
                        job.files_downloaded += 1
                        _finish_items(job, source, [item])
                        job.log(f"[Backup-Resume] Phiên backup chưa hoàn tất, dữ liệu an toàn trên Cloud. Resume lần sau để tiếp tục: {item_name}")
                except JobCancelled:
                    raise
                except _ItemSkippedFailure as exc:
                    job.finish_item(item_k, status="failed", name=item_name)
                    timing = job.item_timings.get(item_k) or {}
                    job.failed_items.append({
                        **_queue_item_ref(source, item),
                        "name": item_name,
                        "reason": str(exc),
                        "startTime": timing.get("startTime"),
                        "endTime": timing.get("endTime"),
                        "duration": timing.get("duration"),
                    })
                    job.files_skipped += 1
                    job.log(f"[Backup-Resume] [SKIP] {item_name}: {exc.message}")
                except Exception as exc:
                    retried = False
                    while True:
                        exc_str = str(exc).lower()
                        is_auth_error = (
                            isinstance(exc, ProviderFailure)
                            and exc.code in ("INVALID_PROVIDER_CREDENTIALS", "PROVIDER_TOKEN_EXPIRED", "UPLOAD_FAILED")
                        ) or "session expired" in exc_str or "revoked" in exc_str or "relogin" in exc_str
                        if not is_auth_error:
                            break
                        job.log(f"[Backup-Resume] Upload bị lỗi xác thực ({exc}). Đang yêu cầu làm mới session/tài khoản đích...")
                        try:
                            auth_fail = exc if isinstance(exc, ProviderFailure) else ProviderFailure("INVALID_PROVIDER_CREDENTIALS", str(exc))
                            await _invoke_wait_for_retry_account(job, target, auth_fail, attempt_gen=attempt_gen)
                            attempt_gen = get_retry_generation(job)
                            active_dst = PROVIDERS.get(str(target.get("provider") or "").lower(), dst)

                            # Re-create temp dirs
                            for d in item_dirs.values():
                                d.mkdir(parents=True, exist_ok=True)
                            final_file = await run_resumable_backup_pipeline(
                                job, item_dirs, source, target, options, src, active_dst, item
                            )
                            retried = True
                            if final_file is not None:
                                job.files_downloaded += 1
                                job.files_uploaded += 1
                                job.uploaded_files.add(item_name)
                                _finish_items(job, source, [item])
                                job.log(f"[Backup-Resume] Hoàn tất truyền tải file sau retry: {item_name}")
                            elif item.get("_auto_skipped"):
                                _finish_items(job, source, [item])
                            else:
                                job.files_downloaded += 1
                                _finish_items(job, source, [item])
                                job.log(f"[Backup-Resume] Phiên backup chưa hoàn tất sau retry, dữ liệu an toàn trên Cloud: {item_name}")
                            break
                        except _ItemSkippedFailure as skip_err:
                            job.log(f"[Backup-Resume] Bỏ qua mục sau khi chờ tài khoản mới: {skip_err.message}")
                            break
                        except JobCancelled:
                            raise
                        except Exception as retry_exc:
                            job.log(f"[Backup-Resume] Retry gặp lỗi: {retry_exc}")
                            exc = retry_exc

                    if not retried:
                        job.finish_item(item_k, status="failed", name=item_name)
                        timing = job.item_timings.get(item_k) or {}
                        job.failed_items.append({
                            **_queue_item_ref(source, item),
                            "name": item_name,
                            "reason": str(exc),
                            "startTime": timing.get("startTime"),
                            "endTime": timing.get("endTime"),
                            "duration": timing.get("duration"),
                        })
                        job.files_skipped += 1
                        job.log(f"[Backup-Resume] [SKIP] Lỗi xử lý luồng cho {item_name}: {exc}. Bỏ qua mục này và tiếp tục xử lý các mục còn lại...")
                finally:
                    for temp_d in item_dirs.values():
                        if temp_d and temp_d.is_dir():
                            shutil.rmtree(temp_d, ignore_errors=True)
            else:
                # Fallback to standard pipeline batch for regular files
                try:
                    await _run_file_pipeline_batches(job, item_dirs, source, target, options, src, dst, [item])
                finally:
                    for temp_d in item_dirs.values():
                        if temp_d and temp_d.is_dir():
                            shutil.rmtree(temp_d, ignore_errors=True)

    if pipeline_items:
        await asyncio.gather(*(process_one_item(idx, item) for idx, item in enumerate(pipeline_items)))

    if plain_folder_items:
        await _run_smart_folder_batches(job, dirs, source, target, options, src, dst, plain_folder_items)

def _download_batches(items: list[dict[str, Any]], root: Path, options: dict[str, Any], job: JobState) -> list[list[dict[str, Any]]]:
    budget = _download_budget(root, options)
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    used = 0
    for item in items:
        size = _item_size(item)
        if current and size and used + size > budget:
            groups.append(current)
            current, used = [], 0
        if size > budget:
            actual_free = shutil.disk_usage(root).free
            if size > actual_free:
                job.log(f"[BUDGET] Warning: {_item_name(item)} is {_gb(size)}GB, above free disk {_gb(actual_free)}GB; download may fail.")
            else:
                job.log(f"[BUDGET] Warning: {_item_name(item)} is {_gb(size)}GB, above safe batch {_gb(budget)}GB; allowing because disk has {_gb(actual_free)}GB free.")
        current.append(item)
        used += size
    if current:
        groups.append(current)
    if len(groups) > 1:
        job.log(f"[BUDGET] Split downloads into {len(groups)} batch(es), safe batch {_gb(budget)}GB.")
    return groups

def _needs_download_batches(items: list[dict[str, Any]], root: Path, options: dict[str, Any]) -> bool:
    budget = _download_budget(root, options)
    total = sum(_item_size(item) for item in items)
    return bool(total and total > budget)

def _download_budget(root: Path, options: dict[str, Any]) -> int:
    free = min(shutil.disk_usage(root).free, COLAB_DEFAULT_FREE_BYTES)
    if options.get("extract") or options.get("upscale"):
        return max(1, free // 3)
    if options.get("optimize_image"):
        return max(1, free // 2)
    return max(1, free)

def _item_size(item: dict[str, Any]) -> int:
    try:
        return max(0, int(item.get("size") or item.get("file_size") or item.get("bytes") or 0))
    except (TypeError, ValueError):
        return 0

def _gb(size: int) -> str:
    return f"{size / 1024 ** 3:.1f}"

def _batch_name(items: list[dict[str, Any]]) -> str:
    return _item_name(items[0]) if len(items) == 1 else f"{len(items)} file batch"

def _item_type(item: dict[str, Any]) -> str:
    return item.get("type") or ("folder" if item.get("is_folder") else "file")

def _finish_items(job: JobState, source: dict[str, Any], items: list[dict[str, Any]]) -> None:
    seen_completed = {
        (str(entry.get("provider") or ""), str(entry.get("accountId") or entry.get("account_id") or ""), str(entry.get("id") or ""))
        for entry in (job.completed_items or [])
    }
    for item in items:
        item_k = _queue_item_key(source, item)
        name = _item_name(item)
        ref = _queue_item_ref(source, item)
        key = (str(ref.get("provider") or ""), str(ref.get("accountId") or ref.get("account_id") or ""), str(ref.get("id") or ""))
        job.finish_item(item_k, status="done", name=name)
        timing = job.item_timings.get(item_k) or {}
        extra_meta = {
            mk: timing[mk]
            for mk in ("segmentsTotal", "segmentsDone", "segmentsSkipped", "partsCount", "finalBytes", "outputName", "spaceSaved")
            if mk in timing and timing[mk] is not None
        }
        if key not in seen_completed:
            job.completed_items.append({
                **ref,
                "name": name,
                "startTime": timing.get("startTime"),
                "endTime": timing.get("endTime"),
                "duration": timing.get("duration"),
                **extra_meta,
            })
            seen_completed.add(key)
    job.save_state()

def _item_rel_dir_parts(item: dict[str, Any], options: dict[str, Any] | None = None) -> list[str]:
    opts = options or {}
    if opts.get("preserveFolderStructure") is False or opts.get("preserve_folder_structure") is False:
        return []
    rel = str(item.get("_relative_path") or item.get("relative_path") or "").replace("\\", "/").strip("/")
    if rel and "/" in rel:
        raw_dir = PurePosixPath(rel).parent.as_posix()
    else:
        raw_dir = str(item.get("relative_dir") or item.get("_parent_prefix") or "").replace("\\", "/").strip("/")
    if not raw_dir or raw_dir == ".":
        return []
    return [safe_name(p, is_dir=True) for p in raw_dir.split("/") if p and p not in (".", "..")]


def _item_scope(source: dict[str, Any], item: dict[str, Any]) -> tuple[str, str]:
    provider = str(item.get("provider") or (item.get("meta") or {}).get("provider") or source.get("provider") or "").lower()
    account = str(item.get("accountId") or item.get("account_id") or (item.get("meta") or {}).get("accountId") or (item.get("meta") or {}).get("account_id") or source.get("accountId") or source.get("account_id") or "")
    return provider, account


def _logical_item_scope(source: dict[str, Any], item: dict[str, Any]) -> tuple[str, str]:
    provider, account = _item_scope(source, item)
    relay = item.get("relay") if isinstance(item.get("relay"), dict) else {}
    if relay.get("used"):
        orig_prov = str(relay.get("provider") or "").lower() or provider
        relay_acc = str(relay.get("accountId") or relay.get("account_id") or "")
        orig_acc = str(relay.get("sourceAccountId") or "").strip()
        if not orig_acc:
            if provider != "links" and account and account != relay_acc:
                orig_acc = account
            else:
                src_acc = str(source.get("accountId") or source.get("account_id") or "")
                if src_acc and src_acc != relay_acc:
                    orig_acc = src_acc
        return orig_prov, orig_acc
    return provider, account


def _record_optimized_skip(job: JobState, item: dict[str, Any], status: str) -> None:
    name = str(item.get("name") or item.get("path") or item.get("id") or "file").replace("\\", "/")
    size = int(item.get("size") or item.get("bytes") or 0)
    job.optimized_files.append({
        "name": name,
        "source_name": name,
        "original_size": size,
        "optimized_size": size,
        "status": status,
        "quality": "-",
    })

def _is_same_as_source_mode(options: dict[str, Any] | None) -> bool:
    opts = options or {}
    dest_mode = str(opts.get("destination_mode") or opts.get("destinationMode") or "").strip().lower()
    if dest_mode == "custom" or opts.get("custom_destination_path"):
        return False
    if dest_mode == "source":
        return True
    if bool(opts.get("is_optimize_page") or opts.get("spatial_3d")) or str(opts.get("optimize_mode") or "").strip().lower() == "spatial3d":
        return True
    return False


def _should_use_source_item_folder(
    source: dict[str, Any],
    target: dict[str, Any],
    options: dict[str, Any] | None,
    item: dict[str, Any],
) -> bool:
    opts = options or {}
    dest_mode = str(opts.get("destination_mode") or opts.get("destinationMode") or "").strip().lower()
    if dest_mode == "custom" or opts.get("custom_destination_path"):
        return False

    orig_prov, orig_acc = _logical_item_scope(source, item)
    if _is_same_as_source_mode(opts):
        return bool(orig_prov and orig_prov != "links")

    provider, account = _item_scope(source, item)
    source_provider, source_account = _item_scope({}, source)
    target_provider = str(target.get("provider") or "").lower()
    target_account = str(target.get("accountId") or target.get("account_id") or "")
    relay = item.get("relay") if isinstance(item.get("relay"), dict) else {}
    src_relay = source.get("relay") if isinstance(source.get("relay"), dict) else {}

    if relay.get("used") or (src_relay.get("used") and source_provider == "links"):
        if orig_prov and orig_prov == target_provider and (not orig_acc or orig_acc == target_account):
            if opts.get("optimize_image"):
                t_folder = target.get("folder") if isinstance(target.get("folder"), dict) else {}
                raw_tf = str(t_folder.get("id") or t_folder.get("path") or "").strip()
                if raw_tf in {"", "/", "root", "id:root"}:
                    return True
        return False

    if target_provider != source_provider or target_account != source_account:
        return False
    if opts.get("optimize_image"):
        t_folder = target.get("folder") if isinstance(target.get("folder"), dict) else {}
        raw_tf = str(t_folder.get("id") or t_folder.get("path") or "").strip()
        if raw_tf in {"", "/", "root", "id:root"}:
            return True
    return False


async def _ensure_item_parent_resolved(
    job: JobState,
    source: dict[str, Any],
    target: dict[str, Any],
    options: dict[str, Any] | None,
    src: Any,
    item: dict[str, Any],
) -> None:
    if not isinstance(item, dict):
        return
    if not _should_use_source_item_folder(source, target, options, item):
        return
    if item.get("_upscale_expanded_folder_root_id"):
        return
    item_type = item.get("type") or ("folder" if item.get("is_folder") else "file")
    item_name_str = _item_name(item)
    if item_type == "folder" and not item_name_str.lower().endswith("__upscale_resume"):
        return
    if _extract_known_item_parent(item):
        return

    provider, _ = _item_scope(source, item)
    orig_prov, orig_acc = _logical_item_scope(source, item)
    target_prov = str(target.get("provider") or "").lower()
    target_acc = str(target.get("accountId") or target.get("account_id") or "")
    relay = item.get("relay") if isinstance(item.get("relay"), dict) else {}
    lookup_prov = orig_prov or provider
    lookup_item = item
    if relay.get("used"):
        if item.get("target_credentials"):
            lookup_creds = item["target_credentials"]
        elif lookup_prov == target_prov and (not orig_acc or orig_acc == target_acc):
            lookup_creds = target.get("credentials") or {}
        else:
            lookup_creds = item.get("credentials") or source.get("credentials") or {}
        orig_id = relay.get("sourceId") or relay.get("sourcePath")
        if orig_id:
            lookup_item = {**item, "id": orig_id, "path": orig_id}
    else:
        lookup_creds = (
            item.get("target_credentials")
            or item.get("credentials")
            or (source.get("credentials") if (not orig_acc or orig_acc == str(source.get("accountId") or source.get("account_id") or "")) else None)
            or (target.get("credentials") if lookup_prov == target_prov and (not orig_acc or orig_acc == target_acc) else None)
            or {}
        )

    prov_impl = PROVIDERS.get(lookup_prov, src)
    if not hasattr(prov_impl, "resolve_item_parent_id"):
        return
    try:
        resolved_pid = await prov_impl.resolve_item_parent_id(lookup_creds, lookup_item)
    except Exception:
        resolved_pid = None
    if resolved_pid:
        is_root_pid = resolved_pid in {"/", "root"}
        item["parent_id"] = resolved_pid
        item["parentId"] = resolved_pid
        if is_root_pid:
            item["parent_is_root"] = True
        if isinstance(item.get("meta"), dict):
            item["meta"]["parent_id"] = resolved_pid
            item["meta"]["parentId"] = resolved_pid
            if is_root_pid:
                item["meta"]["parent_is_root"] = True
        src_refs = getattr(job, "_source_refs", None)
        if isinstance(src_refs, dict):
            target_id = str(item.get("id") or "")
            for s_ref in src_refs.values():
                if isinstance(s_ref, dict) and target_id and str(s_ref.get("id") or "") == target_id:
                    s_ref["parent_id"] = resolved_pid
                    s_ref["parentId"] = resolved_pid
                    if is_root_pid:
                        s_ref["parent_is_root"] = True
        job.log(f"[Source-Folder] Đã xác định thư mục chứa '{item_name_str}': {resolved_pid}")


def _is_non_first_source_item(source: dict[str, Any], item: dict[str, Any]) -> bool:
    src_items = source.get("items") if isinstance(source.get("items"), list) else []
    dict_items = [it for it in src_items if isinstance(it, dict)]
    if len(dict_items) <= 1:
        return False
    first_key = _queue_item_key(source, dict_items[0])
    cur_key = _queue_item_key(source, item)
    return bool(first_key and cur_key and cur_key != first_key)


def _item_upload_target(
    source: dict[str, Any],
    target: dict[str, Any],
    dst: Any,
    item: dict[str, Any],
    options: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Any]:
    orig_prov, orig_acc = _logical_item_scope(source, item)
    target_provider = str(target.get("provider") or "").lower()
    target_account = str(target.get("accountId") or target.get("account_id") or "")
    use_item_folder = _should_use_source_item_folder(source, target, options, item)
    relay = item.get("relay") if isinstance(item.get("relay"), dict) else {}

    if not use_item_folder:
        return target, dst

    eff_prov = orig_prov if (orig_prov and orig_prov != "links") else target_provider
    same_target_acc = (eff_prov == target_provider) and (not orig_acc or orig_acc == target_account)
    eff_acc = (orig_acc or target_account) if same_target_acc else orig_acc

    # Never allow item 2+ or an item from another account to fall back to items[0]'s target.folder!
    fallback_folder = (
        {"id": "/", "path": "/"}
        if (not same_target_acc or _is_non_first_source_item(source, item))
        else (target.get("folder") or {})
    )
    eff_folder = _item_target_folder(fallback_folder, item)

    if same_target_acc:
        eff_creds = (
            item.get("target_credentials")
            or target.get("credentials")
            or (item.get("credentials") if not relay.get("used") else None)
            or {}
        )
    else:
        eff_creds = (
            item.get("target_credentials")
            or (item.get("credentials") if not relay.get("used") else None)
            or target.get("credentials")
            or {}
        )

    return {
        **target,
        "provider": eff_prov,
        "accountId": eff_acc,
        "account_id": eff_acc,
        "credentials": eff_creds,
        "folder": eff_folder,
    }, PROVIDERS.get(eff_prov, dst)

def _mark_item_skipped(
    job: JobState,
    source: dict[str, Any],
    item: dict[str, Any],
    reason: str,
    *,
    log_skip: bool = True,
) -> None:
    """Park a queue item: skipped this run, still in the queue for the next one."""
    ref = _queue_item_ref(source, item)
    key = (str(ref.get("provider") or ""), str(ref.get("accountId") or ref.get("account_id") or ""), str(ref.get("id") or ""))
    if any((str(f.get("provider") or ""), str(f.get("accountId") or f.get("account_id") or ""), str(f.get("id") or "")) == key for f in job.failed_items):
        return
    item_k = _queue_item_key(source, item)
    job.finish_item(item_k, status="skipped", name=_item_name(item))
    timing = job.item_timings.get(item_k) or {}
    job.failed_items.append({
        **ref,
        "name": _item_name(item),
        "reason": reason,
        "startTime": timing.get("startTime"),
        "endTime": timing.get("endTime"),
        "duration": timing.get("duration"),
    })
    if log_skip:
        job.log(f"[SKIP] Kept in queue, moving to the next item: {_item_name(item)} ({reason})")

def _mark_remaining_items_completed(job: JobState, source: dict[str, Any]) -> None:
    """Name every item that was not skipped, so the queue drops exactly those."""
    seen = {(str(entry.get("provider") or ""), str(entry.get("accountId") or entry.get("account_id") or ""), str(entry.get("id") or "")) for entry in (*job.failed_items, *job.completed_items)}
    unseen_items = []
    for item in source.get("items") or []:
        ref = _queue_item_ref(source, item)
        key = (str(ref.get("provider") or ""), str(ref.get("accountId") or ref.get("account_id") or ""), str(ref.get("id") or ""))
        if key not in seen:
            unseen_items.append((item, ref, key))
            seen.add(key)

    if not unseen_items:
        return

    now = time.time()
    elapsed = max(1.0, now - float(job.created_at or now))
    avg_dur = max(0.1, round(elapsed / len(unseen_items), 2))

    for item, ref, _ in unseen_items:
        item_k = _queue_item_key(source, item)
        job.finish_item(item_k, status="done", name=_item_name(item), duration=avg_dur)
        timing = job.item_timings.get(item_k) or {}
        job.completed_items.append({
            **ref,
            "startTime": timing.get("startTime"),
            "endTime": timing.get("endTime"),
            "duration": timing.get("duration"),
        })

def _is_item_already_completed(job: JobState, source: dict[str, Any], item: dict[str, Any]) -> bool:
    ref = _queue_item_ref(source, item)
    prov = str(ref.get("provider") or "").lower()
    acc = str(ref.get("accountId") or ref.get("account_id") or "")
    ref_id = str(ref.get("id") or "")
    ref_path = str(ref.get("path") or "")
    item_k = _queue_item_key(source, item)
    item_name = _item_name(item)
    raw_name = str(item.get("name") or "").strip()

    for entry in (job.completed_items or []):
        e_prov = str(entry.get("provider") or "").lower()
        e_acc = str(entry.get("accountId") or entry.get("account_id") or "")
        e_id = str(entry.get("id") or "")
        e_path = str(entry.get("path") or "")
        e_name = str(entry.get("name") or "").strip()
        if ref_id and e_id == ref_id and (not e_prov or not prov or e_prov == prov) and (not e_acc or not acc or e_acc == acc):
            return True
        if ref_path and e_path == ref_path and (not e_prov or not prov or e_prov == prov) and (not e_acc or not acc or e_acc == acc):
            return True
        if not ref_id and not ref_path and e_name and e_name.lower() in {item_name.lower(), raw_name.lower()}:
            return True

    for f_entry in (job.failed_items or []):
        f_prov = str(f_entry.get("provider") or "").lower()
        f_acc = str(f_entry.get("accountId") or f_entry.get("account_id") or "")
        f_id = str(f_entry.get("id") or "")
        f_path = str(f_entry.get("path") or "")
        if ref_id and f_id == ref_id and (not f_prov or not prov or f_prov == prov) and (not f_acc or not acc or f_acc == acc):
            return False
        if ref_path and f_path == ref_path and (not f_prov or not prov or f_prov == prov) and (not f_acc or not acc or f_acc == acc):
            return False

    for tk in (item_k, ref_id, ref_path):
        if tk and isinstance(job.item_timings.get(tk), dict):
            st = job.item_timings[tk].get("status")
            if st in ("failed", "skipped"):
                return False
            if st == "done":
                return True

    same_name_count = sum(
        1 for it in (source.get("items") or [])
        if isinstance(it, dict) and _item_name(it).lower() == item_name.lower()
    )
    if same_name_count <= 1:
        for tk in (item_name, raw_name):
            if tk and isinstance(job.item_timings.get(tk), dict) and job.item_timings[tk].get("status") == "done":
                return True

        item_type = item.get("type") or ("folder" if item.get("is_folder") else "file")
        options = (job.payload or {}).get("options") or {}
        is_extracted_archive = bool(options.get("extract")) and _is_archive_item(item)
        if item_type != "folder" and not is_extracted_archive and job.uploaded_files:
            uploaded_set = {str(u) for u in job.uploaded_files}
            uploaded_basenames = {PurePosixPath(str(u).replace("\\", "/")).name for u in job.uploaded_files}
            if item_name in uploaded_set or item_name in uploaded_basenames:
                return True
            if raw_name and (raw_name in uploaded_set or raw_name in uploaded_basenames):
                return True

    return False

def _mark_remaining_items_failed(job: JobState, source: dict[str, Any], reason: str) -> None:
    """Mark any uncompleted item as failed in job.failed_items when a job fails or is cancelled."""
    completed_keys = {
        (str(entry.get("provider") or ""), str(entry.get("accountId") or entry.get("account_id") or ""), str(entry.get("id") or ""))
        for entry in (job.completed_items or [])
    }
    failed_keys = {
        (str(entry.get("provider") or ""), str(entry.get("accountId") or entry.get("account_id") or ""), str(entry.get("id") or ""))
        for entry in (job.failed_items or [])
    }
    for item in (source.get("items") or []):
        ref = _queue_item_ref(source, item)
        key = (str(ref.get("provider") or ""), str(ref.get("accountId") or ref.get("account_id") or ""), str(ref.get("id") or ""))
        item_k = _queue_item_key(source, item)
        item_name = _item_name(item)

        if key in completed_keys or _is_item_already_completed(job, source, item):
            if key not in completed_keys:
                job.finish_item(item_k, status="done", name=item_name)
                timing = job.item_timings.get(item_k) or job.item_timings.get(item_name) or {}
                job.completed_items.append({
                    **ref,
                    "name": item_name,
                    "startTime": timing.get("startTime"),
                    "endTime": timing.get("endTime"),
                    "duration": timing.get("duration"),
                })
                completed_keys.add(key)
            if key in failed_keys:
                job.failed_items = [
                    f for f in job.failed_items
                    if (str(f.get("provider") or ""), str(f.get("accountId") or f.get("account_id") or ""), str(f.get("id") or "")) != key
                ]
                failed_keys.discard(key)
            continue

        if key not in failed_keys:
            job.finish_item(item_k, status="failed", name=item_name)
            timing = job.item_timings.get(item_k) or {}
            job.failed_items.append({
                **ref,
                "name": item_name,
                "reason": reason,
                "startTime": timing.get("startTime"),
                "endTime": timing.get("endTime"),
                "duration": timing.get("duration"),
            })
            failed_keys.add(key)
    job.active_files.clear()

def _log_skip_summary(job: JobState) -> None:
    if not job.failed_items:
        return
    job.log(f"[SKIP] {len(job.failed_items)} item(s) skipped and left in the queue: {', '.join(str(entry.get('name') or entry.get('id')) for entry in job.failed_items[:10])}")
    if job.files_failed:
        job.log(f"[SKIP] {job.files_failed} file(s) could not be downloaded after retries.")

async def _upload_outputs(job: JobState, target: dict[str, Any], options: dict[str, Any], dst: Any, upload_root: Path, item: dict[str, Any]) -> None:
    files = [p for p in upload_root.rglob("*") if p.is_file()]
    if not files:
        raise ProviderFailure("UPLOAD_FAILED", "No files staged for upload", {"root": str(upload_root)})
    live_opts = _live_options(job, options)
    if live_opts.get("encrypt_file") or live_opts.get("encryptFile"):
        from .encrypted_pipeline import encrypt_transfer_outputs_sync
        await asyncio.to_thread(encrypt_transfer_outputs_sync, upload_root, files, live_opts, job)
        files = [p for p in upload_root.rglob("*") if p.is_file()]
    item_type = item.get("type") or ("folder" if item.get("is_folder") else "file")
    shared_gate = getattr(job, "_upload_gate", None)
    if len(files) == 1 and item_type != "folder":
        if not getattr(job, "_pipeline_preallocated", False) or job.files_to_upload == 0:
            job.files_to_upload += 1
        f0_sz = files[0].stat().st_size if files[0].exists() else 0
        job.start_file(files[0].name, phase="upload", size=f0_sz)
        try:
            rel0 = files[0].relative_to(upload_root).as_posix() if upload_root != files[0] else files[0].name
            await _upload_path_with_retry(job, target, options, dst, files[0], rel0, item, shared_gate)
            job.uploaded_files.add(rel0)
            job.finish_file(files[0].name, phase="upload", size=f0_sz)
            job.finish_item(files[0].name, status="done", name=files[0].name)
            if not options.get("extract"):
                src_ref_item = getattr(job, "_source_refs", {}).get(str(files[0].resolve()))
                if src_ref_item and not src_ref_item.get("_parent_folder"):
                    _finish_items(job, (job.payload or {}).get("source") or {}, [src_ref_item])
        except Exception:
            job.finish_file(files[0].name, phase="upload")
            raise
        if shared_gate is not None and shared_gate.abort is not None:
            raise shared_gate.abort
        return
    if not getattr(job, "_pipeline_preallocated", False) or job.files_to_upload == 0:
        job.files_to_upload += len(files)
    upload_concurrency = _live_ul_concurrency(job, UPLOAD_FILE_CONCURRENCY, options)
    workers = max(1, min(upload_concurrency, len(files)))
    gate = shared_gate or _UploadGate()
    sem = _DynamicSemaphore(lambda: max(1, min(_live_ul_concurrency(job, UPLOAD_FILE_CONCURRENCY, options), len(files))), job=job)
    prefix = str(_live_options(job, options).get("upload_prefix") or options.get("upload_prefix") or "").strip("/")

    async def one(path: Path) -> None:
        async with sem:
            if gate.abort is not None:
                return
            rel = path.relative_to(upload_root).as_posix()
            upload_key = f"{prefix}/{rel}" if prefix else rel
            file_sz = path.stat().st_size if path.exists() else 0
            if upload_key in job.uploaded_files:
                job.log(f"[Cache-Hit] File already uploaded: {upload_key}. Skipping re-upload.")
                job.files_uploaded += 1
                job._upload_log_done = getattr(job, "_upload_log_done", 0) + 1
                job.finish_item(path.name, status="done", name=path.name)
                return
            job.start_file(path.name, phase="upload", size=file_sz)
            try:
                await _upload_path_with_retry(job, target, options, dst, path, rel, item, gate)
                job.uploaded_files.add(upload_key)
                job.save_state()
                job.finish_file(path.name, phase="upload", size=file_sz)
                job.finish_item(path.name, status="done", name=path.name)
                if not options.get("extract"):
                    src_ref_item = getattr(job, "_source_refs", {}).get(str(path.resolve()))
                    if src_ref_item and not src_ref_item.get("_parent_folder"):
                        _finish_items(job, (job.payload or {}).get("source") or {}, [src_ref_item])
            except Exception:
                job.finish_file(path.name, phase="upload")
                raise

    results = await asyncio.gather(*(one(p) for p in sorted(files)), return_exceptions=True)
    if gate.abort is not None:
        raise gate.abort
    for outcome in results:
        if isinstance(outcome, BaseException):
            raise outcome

class _UploadGate:
    """Shared stop gate for the parallel uploaders of one batch.

    On UPLOAD_FAILED every worker parks on `resume`; exactly one runs the recovery
    (auto-replace fallback, or the wait for another target account) and bumps
    `generation`, so workers that failed against the old account just retry
    instead of each asking the user again.
    """

    def __init__(self) -> None:
        self.lock = asyncio.Lock()
        self.resume = asyncio.Event()
        self.resume.set()
        self.generation = 0
        self.abort: BaseException | None = None

class _ItemSkippedFailure(ProviderFailure):
    def __init__(self, message: str = "Upload skipped"):
        super().__init__("ITEM_SKIPPED", message)

async def _recover_upload(
    job: JobState,
    target: dict[str, Any],
    options: dict[str, Any],
    exc: ProviderFailure,
    gate: _UploadGate | None,
    attempt_gen: int,
    job_attempt_gen: int | None = None,
) -> bool:
    """Run one recovery round. Returns True when the caller should retry the file."""
    if gate is None:
        if _fallback_auto_upload_new_to_replace(job, options, exc):
            return True
        try:
            await _invoke_wait_for_retry_account(job, target, exc, attempt_gen=job_attempt_gen)
            return True
        except _ItemSkippedFailure:
            return False
    gate.resume.clear()
    async with gate.lock:
        if gate.abort is not None:
            return False
        if gate.generation != attempt_gen:
            gate.resume.set()
            return True  # recovered by another worker while this upload was in flight.
        try:
            if not _fallback_auto_upload_new_to_replace(job, options, exc):
                await _invoke_wait_for_retry_account(job, target, exc, attempt_gen=job_attempt_gen)
        except _ItemSkippedFailure:
            return False
        except BaseException as err:
            gate.abort = err
            return False
        finally:
            gate.generation += 1
            gate.resume.set()
    return True

def _is_clipped_video_transform(options: dict[str, Any] | None) -> bool:
    opts = options or {}
    try:
        preview_sec = float(opts.get("preview_seconds") or opts.get("previewSeconds") or 0)
    except Exception:
        preview_sec = 0.0
    if preview_sec > 0:
        return True
    start_t = str(opts.get("start_time") or opts.get("startTime") or "").strip()
    if start_t and start_t not in {"0", "0:0", "0:00", "00:00", "0:00:00", "00:00:00", "00:00:00.000", "0:00:00.000"}:
        return True
    return False


def _extract_uploaded_dst_ref(
    eff_target: dict[str, Any],
    target_ref: dict[str, Any],
    upload_res: Any,
    local_path: Path,
    *,
    fallback_parent: str = "",
) -> dict[str, Any]:
    dst_prov = str(eff_target.get("provider") or "").strip().lower()
    dst_acct = str(eff_target.get("accountId") or eff_target.get("account_id") or "").strip()
    folder_obj = eff_target.get("folder") if isinstance(eff_target.get("folder"), dict) else {}
    raw_parent = str(
        target_ref.get("id")
        or target_ref.get("path")
        or folder_obj.get("path")
        or folder_obj.get("id")
        or fallback_parent
        or ""
    ).strip()

    res = upload_res if isinstance(upload_res, dict) else {}
    inner_file = res.get("file") if isinstance(res.get("file"), dict) else {}
    task_obj = res.get("task") if isinstance(res.get("task"), dict) else {}

    dst_name = str(
        inner_file.get("name")
        or res.get("new_name")
        or res.get("name")
        or local_path.name
    ).strip() or local_path.name

    dst_fid = ""
    dst_fs_id = str(inner_file.get("fs_id") or res.get("fs_id") or "").strip()
    dst_parent = raw_parent

    if dst_prov == "pikpak":
        dst_fid = str(
            res.get("final_id")
            or inner_file.get("id")
            or task_obj.get("file_id")
            or res.get("id")
            or ""
        ).strip()
        dst_parent = str(inner_file.get("parent_id") or raw_parent or "").strip()
    elif dst_prov == "terabox":
        rel = str(target_ref.get("relative_path") or dst_name).replace("\\", "/").strip("/")
        if res.get("old_path") and res.get("new_name"):
            old_p = str(res["old_path"]).replace("\\", "/")
            p_dir = str(PurePosixPath(old_p).parent)
            p_dir = "/" if p_dir in {"", "."} else p_dir
            dst_fid = f"{p_dir.rstrip('/')}/{res['new_name']}" if p_dir != "/" else f"/{res['new_name']}"
            dst_parent = p_dir
        else:
            cand_path = str(inner_file.get("path") or res.get("path") or "").strip()
            if cand_path:
                dst_fid = cand_path
                p_dir = str(PurePosixPath(cand_path).parent)
                dst_parent = "/" if p_dir in {"", "."} else p_dir
            else:
                base_p = "/" if raw_parent in {"", "/"} else raw_parent.rstrip("/")
                dst_fid = f"{base_p}/{rel}" if base_p != "/" else f"/{rel}"
                p_dir = str(PurePosixPath(dst_fid).parent)
                dst_parent = "/" if p_dir in {"", "."} else p_dir
    else:
        dst_fid = str(inner_file.get("id") or res.get("id") or res.get("path") or "").strip()
        if dst_fid.startswith("id:"):
            dst_fid = dst_fid[3:].strip()
        parents = inner_file.get("parents") or res.get("parents")
        if isinstance(parents, list) and parents:
            p0 = parents[0]
            dst_parent = str(p0.get("id") if isinstance(p0, dict) else p0 or raw_parent).strip()
        elif dst_prov == "local" and dst_fid:
            dst_parent = str(Path(dst_fid).parent)
        if dst_parent.startswith("id:"):
            dst_parent = dst_parent[3:].strip()

    try:
        dst_size = int(inner_file.get("size") or res.get("size") or (local_path.stat().st_size if local_path.exists() else 0) or 0)
    except Exception:
        dst_size = 0

    return {
        "provider": dst_prov,
        "account_id": dst_acct,
        "parent_id": dst_parent,
        "file_id": dst_fid,
        "fs_id": dst_fs_id,
        "name": dst_name,
        "size": dst_size,
    }


async def _record_vaultdata_companion_copy(
    job: JobState,
    source: dict[str, Any],
    eff_target: dict[str, Any],
    target_ref: dict[str, Any],
    upload_res: Any,
    local_path: Path,
    src_item: dict[str, Any] | None,
    options: dict[str, Any],
) -> None:
    """Emit a `transfer_copy` carryover so Backend copies any VAULTDATA companions to `dst`."""
    if not isinstance(src_item, dict):
        return
    live_opts = _live_options(job, options)
    if live_opts.get("replace") or live_opts.get("optimize_image") or live_opts.get("extract") or getattr(job, "converted_files", None):
        return

    src_prov, src_acct = _logical_item_scope(source, src_item)
    if not src_prov or src_prov == "links" or not src_acct or src_acct == "mount":
        return

    relay = src_item.get("relay") if isinstance(src_item.get("relay"), dict) else {}
    src_fid = str(
        relay.get("sourcePath")
        or relay.get("sourceId")
        or src_item.get("real_file_id")
        or src_item.get("path")
        or src_item.get("id")
        or ""
    ).strip()
    if src_fid.startswith("id:"):
        src_fid = src_fid[3:].strip()
    src_name = str(src_item.get("name") or PurePosixPath(src_fid.replace("\\", "/")).name or "").strip()
    if not (src_fid or src_name):
        return
    src_parent = _extract_known_item_parent(src_item)
    src_fs_id = str(src_item.get("fs_id") or "").strip()
    try:
        src_size = int(src_item.get("size") or src_item.get("bytes") or 0)
    except Exception:
        src_size = 0

    dst_ref = _extract_uploaded_dst_ref(
        eff_target,
        target_ref,
        upload_res,
        local_path,
        fallback_parent=src_parent,
    )
    dst_prov = str(dst_ref.get("provider") or "").strip().lower()
    dst_acct = str(dst_ref.get("account_id") or "").strip()
    if not dst_prov or not dst_acct or dst_acct == "mount":
        return

    entry_id = f"copy:{src_prov}:{src_acct}:{src_fid or src_name}->{dst_prov}:{dst_acct}:{dst_ref.get('file_id') or dst_ref.get('parent_id')}:{dst_ref.get('name')}"
    if any(isinstance(x, dict) and x.get("id") == entry_id for x in job.metadata_carryovers):
        return

    job.metadata_carryovers.append({
        "id": entry_id,
        "transform": "transfer_copy",
        "mode": "copy",
        "src": {
            "provider": src_prov,
            "account_id": src_acct,
            "parent_id": src_parent,
            "file_id": src_fid,
            "fs_id": src_fs_id,
            "name": src_name,
            "size": src_size,
        },
        "dst": dst_ref,
    })
    job.save_state()


async def _record_video_metadata_carryover(
    job: JobState,
    source: dict[str, Any],
    eff_target: dict[str, Any],
    target_ref: dict[str, Any],
    upload_res: Any,
    local_path: Path,
    src_item: dict[str, Any] | None,
    options: dict[str, Any],
) -> None:
    if not isinstance(src_item, dict):
        return
    if local_path.suffix.lower() not in VIDEO_EXTENSIONS and not _is_video_item(src_item):
        return
    if _is_clipped_video_transform(options):
        return
    is_replace_mode = bool((options or {}).get("replace"))
    live_opts = _live_options(job, options)
    is_transform = bool(
        live_opts.get("upscale")
        or live_opts.get("optimize_image")
        or getattr(job, "converted_files", None)
    )
    if not is_transform or _is_clipped_video_transform(live_opts):
        return
    is_replace_mode = is_replace_mode or bool(live_opts.get("replace"))

    src_prov, src_acct = _logical_item_scope(source, src_item)
    relay = src_item.get("relay") if isinstance(src_item.get("relay"), dict) else {}
    src_fid = str(
        relay.get("sourcePath")
        or relay.get("sourceId")
        or src_item.get("real_file_id")
        or src_item.get("path")
        or src_item.get("id")
        or ""
    ).strip()
    if src_fid.startswith("id:"):
        src_fid = src_fid[3:].strip()
    src_name = str(src_item.get("name") or PurePosixPath(src_fid.replace("\\", "/")).name or "").strip()
    if not (src_fid or src_name):
        return
    src_parent = _extract_known_item_parent(src_item)
    src_fs_id = str(src_item.get("fs_id") or "").strip()
    try:
        src_size = int(src_item.get("size") or src_item.get("bytes") or 0)
    except Exception:
        src_size = 0

    dst_ref = _extract_uploaded_dst_ref(
        eff_target,
        target_ref,
        upload_res,
        local_path,
        fallback_parent=src_parent,
    )
    if not dst_ref.get("file_id") and live_opts.get("replace") and src_prov == dst_ref.get("provider"):
        dst_ref["file_id"] = src_fid

    try:
        from ..utils.video_meta_probe import probe_output_video_meta

        new_video_meta = await asyncio.to_thread(probe_output_video_meta, local_path)
    except Exception:
        new_video_meta = {}

    if not isinstance(new_video_meta, dict):
        new_video_meta = {}
    if not new_video_meta.get("fileSize") and dst_ref.get("size"):
        new_video_meta["fileSize"] = int(dst_ref["size"])

    mode = "replace" if is_replace_mode else "upload_new"
    transform = "upscale" if live_opts.get("upscale") else ("convert" if getattr(job, "converted_files", None) else "downscale")
    entry_id = f"{src_prov}:{src_acct}:{src_fid or src_name}->{dst_ref.get('file_id') or dst_ref.get('name')}:{mode}"
    if any(isinstance(x, dict) and x.get("id") == entry_id for x in job.metadata_carryovers):
        return

    job.metadata_carryovers.append({
        "id": entry_id,
        "transform": transform,
        "mode": mode,
        "src": {
            "provider": src_prov,
            "account_id": src_acct,
            "parent_id": src_parent,
            "file_id": src_fid,
            "fs_id": src_fs_id,
            "name": src_name,
            "size": src_size,
        },
        "dst": dst_ref,
        "videoMeta": new_video_meta,
    })
    job.save_state()


async def _upload_path_with_retry(job: JobState, target: dict[str, Any], options: dict[str, Any], dst: Any, path: Path, rel: str, item: dict[str, Any], gate: _UploadGate | None = None) -> None:
    live_opts = _live_options(job, options)
    file_sz = path.stat().st_size if path.exists() else None

    # Resolve per-file upload target when `item` carries `_replace_refs` or `job._source_refs`
    # so even multi-file batches (replace OR upload_new) route each file to its own source folder & account!
    job_source = (getattr(job, "payload", None) or {}).get("source") or {}
    refs_map = item.get("_replace_refs") if isinstance(item.get("_replace_refs"), dict) else {}
    per_file_ref = (
        refs_map.get(str(rel).replace("\\", "/"))
        or refs_map.get(path.name)
        or (getattr(job, "_source_refs", None) or {}).get(str(path.resolve()))
    )
    eff_target = target
    eff_dst = dst
    eff_item = item
    item_is_regular_folder = (_item_type(item) == "folder") and not str(item.get("name") or item.get("id") or "").lower().rstrip("/").endswith("__upscale_resume")
    if (
        isinstance(per_file_ref, dict)
        and not item_is_regular_folder
        and not per_file_ref.get("_parent_folder")
        and _should_use_source_item_folder(job_source, target, live_opts, per_file_ref)
    ):
        eff_target, eff_dst = _item_upload_target(job_source, target, dst, per_file_ref, live_opts)
        eff_item = {**per_file_ref, **({"_replace_refs": refs_map} if refs_map else {})}

    if _is_auto_skip_enabled(live_opts) and not live_opts.get("replace"):
        checker = _get_target_checker(job, eff_dst, eff_target, live_opts)
        if await checker.relative_path_exists(rel, live_opts, expected_size=file_sz):
            job.files_skipped += 1
            job._upload_log_done = getattr(job, "_upload_log_done", 0) + 1
            job.log(f"[Auto-Skip] File đã tồn tại ở đích, bỏ qua upload: {rel}")
            return
    retry_count = 0
    while retry_count < 3:
        retry_count += 1
        attempt_gen = 0
        if gate is not None:
            await gate.resume.wait()
            if gate.abort is not None:
                return
            attempt_gen = gate.generation
        job_attempt_gen = await wait_for_retry_gate(job)
        active_dst = PROVIDERS.get(str(eff_target.get("provider") or "").lower(), eff_dst)
        use_src_fold = not item_is_regular_folder and _should_use_source_item_folder(job_source, eff_target, live_opts, eff_item)
        folder = _item_target_folder(eff_target.get("folder") or {}, eff_item) if (options.get("replace") or use_src_fold) else (eff_target.get("folder") or {})
        target_ref = _upload_target(folder, rel, options)
        try:
            source_ref = _replacement_source_ref(item, path, rel) if options.get("replace") and hasattr(active_dst, "replace_file") else None
            if source_ref:
                upload_res = await active_dst.replace_file(eff_target.get("credentials") or {}, path, source_ref, job)
            else:
                upload_res = await active_dst.upload_file(eff_target.get("credentials") or {}, path, target_ref, job)
                cur_checker = getattr(job, "_target_checker", None)
                if isinstance(cur_checker, _TargetFileChecker):
                    cur_checker.record_uploaded(rel, options, size=file_sz)
            orig_src_for_meta = (
                per_file_ref
                if isinstance(per_file_ref, dict)
                else (
                    eff_item
                    if isinstance(eff_item, dict) and (_item_type(eff_item) != "folder")
                    else ((job_source.get("items") or [None])[0] if len(job_source.get("items") or []) == 1 else None)
                )
            )
            await _record_video_metadata_carryover(
                job, job_source, eff_target, target_ref, upload_res, path, orig_src_for_meta, options
            )
            await _record_vaultdata_companion_copy(
                job, job_source, eff_target, target_ref, upload_res, path, orig_src_for_meta, options
            )
            job.files_uploaded += 1
            job._auto_refreshed_attempt_gen = None
            if not getattr(job, "_waiting_for_account", False):
                job.error = None
            job._upload_log_done = getattr(job, "_upload_log_done", 0) + 1
            total_up = getattr(job, "files_to_upload", 0) or getattr(job, "_upload_log_total", 0) or job._upload_log_done or 1
            job.log(f"[{job._upload_log_done}/{total_up}] Uploaded: {path.name}")
            return
        except _ItemSkippedFailure as exc:
            failed_ref = item if (item.get("id") or item.get("path") or item.get("relay")) else (source_ref or item)
            _mark_item_skipped(job, job.payload.get("source") or {}, failed_ref, exc.message)
            job.files_skipped += 1
            job._upload_log_done = getattr(job, "_upload_log_done", 0) + 1
            total_up = getattr(job, "files_to_upload", 0) or getattr(job, "_upload_log_total", 0) or job._upload_log_done or 1
            job.log(f"[{job._upload_log_done}/{total_up}] [SKIP] Upload failed for {path.name}: {exc.message}. Skipping to next file...")
            return
        except ProviderFailure as exc:
            if _is_rename_failure(exc):
                failed_ref = item if (item.get("id") or item.get("path") or item.get("relay")) else (source_ref or item)
                _mark_item_skipped(job, job.payload.get("source") or {}, failed_ref, exc.message)
                job.files_skipped += 1
                job._upload_log_done = getattr(job, "_upload_log_done", 0) + 1
                total_up = getattr(job, "files_to_upload", 0) or getattr(job, "_upload_log_total", 0) or job._upload_log_done or 1
                job.log(f"[{job._upload_log_done}/{total_up}] Skipped (rename failed): {path.name}")
                return
            auto_replace = bool(options.get("_auto_confirm_upload_new")) and not options.get("replace")
            if not auto_replace:
                if "duplicated" in exc.message.lower() or "repeated" in exc.message.lower():
                    job.files_skipped += 1
                    job._upload_log_done = getattr(job, "_upload_log_done", 0) + 1
                    total_up = getattr(job, "files_to_upload", 0) or getattr(job, "_upload_log_total", 0) or job._upload_log_done or 1
                    job.log(f"[{job._upload_log_done}/{total_up}] Skipped (duplicate): {path.name}")
                    return
                if exc.code not in {"UPLOAD_FAILED", "INVALID_PROVIDER_CREDENTIALS", "PROVIDER_TOKEN_EXPIRED", "PROVIDER_NEEDS_VERIFY"}:
                    raise
            if await _try_auto_refresh_target_session(job, target, exc, attempt_gen=job_attempt_gen if job_attempt_gen is not None else attempt_gen):
                retry_count = 0
                continue
            try:
                recovered = await _recover_upload(job, target, options, exc, gate, attempt_gen, job_attempt_gen=job_attempt_gen)
            except _ItemSkippedFailure:
                recovered = False
            if recovered:
                retry_count = 0
                continue
            if gate is not None and gate.abort is not None:
                return
            if not IS_KAGGLE:
                raise exc
            failed_ref = item if (item.get("id") or item.get("path") or item.get("relay")) else (source_ref or item)
            _mark_item_skipped(job, job.payload.get("source") or {}, failed_ref, exc.message)
            job.files_skipped += 1
            job._upload_log_done = getattr(job, "_upload_log_done", 0) + 1
            total_up = getattr(job, "files_to_upload", 0) or getattr(job, "_upload_log_total", 0) or job._upload_log_done or 1
            job.log(f"[{job._upload_log_done}/{total_up}] [SKIP] Upload error on {path.name}: {exc.message}. Continuing with remaining files...")
            return

async def _upload_one_with_retry(job: JobState, target: dict[str, Any], options: dict[str, Any], dst: Any, path: Path) -> dict[str, Any]:
    live_opts = _live_options(job, options)
    if live_opts.get("encrypt_file") or live_opts.get("encryptFile"):
        from .encrypted_pipeline import encrypt_transfer_outputs_sync
        _, enc_outs = await asyncio.to_thread(encrypt_transfer_outputs_sync, path.parent, [path], live_opts, job)
        if enc_outs and enc_outs[0].is_file():
            path = enc_outs[0]
    file_sz = path.stat().st_size if path.exists() else 0
    if _is_auto_skip_enabled(live_opts) and not live_opts.get("replace"):
        checker = _get_target_checker(job, dst, target, live_opts)
        if await checker.relative_path_exists(path.name, live_opts, expected_size=file_sz if path.exists() else None):
            job.files_skipped += 1
            job.finish_file(path.name, phase="upload")
            job.log(f"[Auto-Skip] File đã tồn tại ở đích, bỏ qua upload: {path.name}")
            return {"ok": True, "uploaded": 0, "skipped": 1, "items": []}
    if path.name in job.uploaded_files:
        job.log(f"[Cache-Hit] File already uploaded: {path.name}. Skipping re-upload.")
        job.files_uploaded = 1
        job.finish_file(path.name, phase="upload", size=file_sz)
        return {"ok": True, "uploaded": 1, "skipped": 0, "items": [{"name": path.name}]}
    job.start_file(path.name, phase="upload", size=file_sz)
    try:
        while True:
            attempt_gen = await wait_for_retry_gate(job)
            try:
                active_dst = PROVIDERS.get(str(target.get("provider") or "").lower(), dst)
                job_source = job.payload.get("source") or {}
                source = job_source.get("items") or []
                source_ref = {**source[0], "name": path.name} if source and options.get("replace") and hasattr(active_dst, "replace_file") else None
                one_target_ref = _upload_target(target.get("folder") or {}, path.name, options)
                result = await (active_dst.replace_file(target.get("credentials") or {}, path, source_ref, job) if source_ref else active_dst.upload_file(target.get("credentials") or {}, path, one_target_ref, job))
                if not source_ref:
                    cur_checker = getattr(job, "_target_checker", None)
                    if isinstance(cur_checker, _TargetFileChecker):
                        cur_checker.record_uploaded(path.name, options, size=file_sz if path.exists() else None)
                src_ref_item = getattr(job, "_source_refs", {}).get(str(path.resolve()))
                orig_src_for_meta = src_ref_item or (source[0] if len(source) == 1 and isinstance(source[0], dict) else None)
                await _record_video_metadata_carryover(
                    job, job_source, target, one_target_ref, result, path, orig_src_for_meta, options
                )
                await _record_vaultdata_companion_copy(
                    job, job_source, target, one_target_ref, result, path, orig_src_for_meta, options
                )
                job.files_uploaded = 1
                job._auto_refreshed_attempt_gen = None
                job.uploaded_files.add(path.name)
                job.save_state()
                if not getattr(job, "_waiting_for_account", False):
                    job.error = None
                job.finish_file(path.name, phase="upload", size=file_sz)
                job.finish_item(path.name, status="done", name=path.name)
                if not options.get("extract"):
                    if src_ref_item and not src_ref_item.get("_parent_folder"):
                        _finish_items(job, job_source, [src_ref_item])
                job.log(f"[1/1] Uploaded: {path.name}")
                return result
            except _ItemSkippedFailure as exc:
                source = (job.payload.get("source") or {}).get("items") or []
                if source:
                    _mark_item_skipped(job, job.payload.get("source") or {}, source[0], exc.message)
                job.files_skipped = 1
                job.finish_file(path.name, phase="upload")
                job.log(f"[1/1] [SKIP] Upload failed for {path.name}: {exc.message}")
                return {"ok": True, "uploaded": 0, "skipped": 1, "items": []}
            except ProviderFailure as exc:
                if _is_rename_failure(exc):
                    source = (job.payload.get("source") or {}).get("items") or []
                    if source:
                        _mark_item_skipped(job, job.payload.get("source") or {}, source[0], exc.message)
                    job.files_skipped = 1
                    job.finish_file(path.name, phase="upload")
                    job.log(f"[1/1] Skipped (rename failed): {path.name}")
                    return {"ok": True, "uploaded": 0, "skipped": 1, "items": []}
                if _fallback_auto_upload_new_to_replace(job, options, exc):
                    continue
                if "duplicated" in exc.message.lower() or "repeated" in exc.message.lower():
                    job.files_skipped = 1
                    job.finish_file(path.name, phase="upload")
                    job.log(f"[1/1] Skipped (duplicate): {path.name}")
                    return {"ok": True, "uploaded": 0, "skipped": 1, "items": []}
                if exc.code not in {"UPLOAD_FAILED", "INVALID_PROVIDER_CREDENTIALS", "PROVIDER_TOKEN_EXPIRED", "PROVIDER_NEEDS_VERIFY"}:
                    raise
                if await _try_auto_refresh_target_session(job, target, exc, attempt_gen=attempt_gen):
                    continue
                try:
                    await _invoke_wait_for_retry_account(job, target, exc, attempt_gen=attempt_gen)
                except _ItemSkippedFailure:
                    source = (job.payload.get("source") or {}).get("items") or []
                    if source:
                        _mark_item_skipped(job, job.payload.get("source") or {}, source[0], exc.message)
                    job.files_skipped = 1
                    job.finish_file(path.name, phase="upload")
                    job.log(f"[1/1] [SKIP] Upload failed for {path.name}: {exc.message}")
                    return {"ok": True, "uploaded": 0, "skipped": 1, "items": []}
    except Exception:
        job.finish_file(path.name, phase="upload")
        raise

async def _upload_outputs_with_retry(job: JobState, target: dict[str, Any], options: dict[str, Any], dst: Any, upload_root: Path, item: dict[str, Any]) -> None:
    while True:
        attempt_gen = await wait_for_retry_gate(job)
        try:
            active_dst = PROVIDERS.get(str(target.get("provider") or "").lower(), dst)
            await _upload_outputs(job, target, options, active_dst, upload_root, item)
            job._auto_refreshed_attempt_gen = None
            if not getattr(job, "_waiting_for_account", False):
                job.error = None
            return
        except _ItemSkippedFailure as exc:
            job.log(f"[SKIP] Upload outputs skipped: {exc.message}")
            return
        except ProviderFailure as exc:
            if exc.code not in {"UPLOAD_FAILED", "INVALID_PROVIDER_CREDENTIALS", "PROVIDER_TOKEN_EXPIRED", "PROVIDER_NEEDS_VERIFY"}:
                raise
            if _fallback_auto_upload_new_to_replace(job, options, exc):
                continue
            if await _try_auto_refresh_target_session(job, target, exc, attempt_gen=attempt_gen):
                continue
            try:
                await _invoke_wait_for_retry_account(job, target, exc, attempt_gen=attempt_gen)
            except _ItemSkippedFailure:
                job.log(f"[SKIP] Upload outputs skipped: {exc.message}")
                return
            continue

def _fallback_auto_upload_new_to_replace(job: JobState, options: dict[str, Any], exc: ProviderFailure) -> bool:
    if not options.get("_auto_confirm_upload_new") or options.get("replace"):
        return False
    if exc.code != "UPLOAD_FAILED":
        return False
    options["_auto_confirm_upload_new"] = False
    if options.get("extract"):
        job.log(f"Auto upload_new failed ({exc.message}); keeping upload_new for extracted archive outputs.")
        return False
    options["replace"] = True
    options.pop("upload_prefix", None)
    job.log(f"Auto upload_new failed ({exc.message}); retrying with replace.")
    return True

def _is_rename_failure(exc: ProviderFailure) -> bool:
    return exc.code == "UPLOAD_FAILED" and "rename" in f"{exc.message} {exc.details}".lower()

def _item_is_failed(job: JobState, source: dict[str, Any], item: dict[str, Any]) -> bool:
    ref = _queue_item_ref(source, item)
    key = (str(ref.get("provider") or ""), str(ref.get("accountId") or ref.get("account_id") or ""), str(ref.get("id") or ""))
    return any((str(f.get("provider") or ""), str(f.get("accountId") or f.get("account_id") or ""), str(f.get("id") or "")) == key for f in job.failed_items)

def _extract_target_account(t: dict[str, Any] | None) -> str:
    if not isinstance(t, dict):
        return ""
    creds = t.get("credentials") if isinstance(t.get("credentials"), dict) else {}
    return str(
        t.get("accountId")
        or t.get("account_id")
        or creds.get("account_id")
        or creds.get("accountId")
        or creds.get("account")
        or ""
    )


def get_retry_generation(job: JobState) -> int:
    return int(getattr(job, "_retry_generation", 0) or 0)


def _get_retry_gate(job: JobState) -> asyncio.Event:
    gate = getattr(job, "_retry_gate", None)
    if gate is None:
        gate = asyncio.Event()
        gate.set()
        job._retry_gate = gate
    return gate


async def wait_for_retry_gate(job: JobState) -> int:
    await _get_retry_gate(job).wait()
    job.check_cancelled()
    return get_retry_generation(job)


def apply_retry_target_update(
    job: JobState,
    incoming_target: dict[str, Any] | None = None,
    *,
    target_ref: dict[str, Any] | None = None,
    orig_creds_ref: dict[str, Any] | None = None,
    old_acc_override: str | None = None,
    old_prov_override: str | None = None,
    old_folder_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload_target = job.payload.setdefault("target", {}) if isinstance(getattr(job, "payload", None), dict) else {}
    base_target = target_ref if isinstance(target_ref, dict) else payload_target

    old_acc = old_acc_override if old_acc_override is not None else _extract_target_account(base_target)
    old_prov = (
        old_prov_override.lower()
        if old_prov_override is not None
        else str(base_target.get("provider") or "").lower()
    )
    old_folder = (
        dict(old_folder_override)
        if isinstance(old_folder_override, dict)
        else dict(base_target.get("folder") or {})
    )
    orig_creds = orig_creds_ref if isinstance(orig_creds_ref, dict) else (
        base_target.get("credentials") if isinstance(base_target.get("credentials"), dict) else None
    )

    inc = dict(incoming_target or {})
    merged = dict(payload_target)
    for k, v in inc.items():
        if k == "folder" and not v and "folder" in merged and "folder" not in (incoming_target or {}):
            continue
        merged[k] = v

    new_creds = inc.get("credentials") if isinstance(inc.get("credentials"), dict) else (
        merged.get("credentials") if isinstance(merged.get("credentials"), dict) else {}
    )
    new_acc = _extract_target_account(inc) or _extract_target_account(merged)
    new_prov = str(inc.get("provider") or merged.get("provider") or old_prov).lower()

    account_changed = bool(old_acc and new_acc and new_acc != old_acc)
    provider_changed = bool(old_prov and new_prov and new_prov != old_prov)
    same_session_refresh = (not account_changed and not provider_changed) and (
        (bool(old_acc) and bool(new_acc) and old_acc == new_acc)
        or (
            isinstance(orig_creds, dict)
            and (
                orig_creds.get("auth_mode") in ("web_session", "oauth")
                or new_creds.get("auth_mode") in ("web_session", "oauth")
            )
        )
        or (not old_acc and not new_acc)
    )

    if new_prov == "drive" and isinstance(new_creds, dict) and new_creds:
        from ..providers.drive import sync_drive_live_credentials
        sync_drive_live_credentials({**new_creds, **({"account_id": new_acc} if new_acc else {})})

    if account_changed or provider_changed:
        if merged.get("folder") == old_folder:
            merged["folder"] = {}
        if isinstance(new_creds, dict):
            merged["credentials"] = dict(new_creds)
    else:
        if not inc.get("folder") and old_folder and not merged.get("folder"):
            merged["folder"] = dict(old_folder)
        if same_session_refresh and isinstance(orig_creds, dict) and isinstance(new_creds, dict) and new_creds:
            new_creds_copy = dict(new_creds)
            orig_creds.clear()
            orig_creds.update(new_creds_copy)
            merged["credentials"] = orig_creds

    if account_changed or provider_changed or merged.get("folder") != old_folder:
        setattr(job, "_target_checker", None)

    if isinstance(payload_target, dict) and payload_target is not merged:
        payload_target.clear()
        payload_target.update(merged)
    if isinstance(target_ref, dict) and target_ref is not payload_target:
        target_ref.clear()
        target_ref.update(merged)
    return merged


async def _wait_for_retry_account(
    job: JobState,
    target: dict[str, Any],
    exc: ProviderFailure,
    *,
    attempt_gen: int | None = None,
) -> None:
    retry_lock = getattr(job, "_retry_lock", None)
    if retry_lock is None:
        retry_lock = asyncio.Lock()
        job._retry_lock = retry_lock

    was_locked = retry_lock.locked()
    async with retry_lock:
        gen_advanced = attempt_gen is not None and get_retry_generation(job) != attempt_gen
        if gen_advanced or (attempt_gen is None and was_locked):
            job.check_cancelled()
            if job.confirm_action == "cancel":
                raise JobCancelled()
            if not gen_advanced:
                if IS_KAGGLE and job.confirm_action is None:
                    raise _ItemSkippedFailure(exc.message)
                if job.confirm_action != "retry_upload":
                    raise exc
            cur_payload_target = job.payload.get("target") if isinstance(getattr(job, "payload", None), dict) else None
            if isinstance(cur_payload_target, dict) and target is not cur_payload_target:
                target.clear()
                target.update(cur_payload_target)
            return

        if was_locked and not gen_advanced:
            job.check_cancelled()
            if job.confirm_action == "cancel":
                raise JobCancelled()
            if IS_KAGGLE and job.confirm_action is None:
                raise _ItemSkippedFailure(exc.message)

        orig_creds_ref = target.get("credentials") if isinstance(target.get("credentials"), dict) else None
        old_acc = _extract_target_account(target)
        old_prov = str(target.get("provider") or "").lower()
        old_folder = dict(target.get("folder") or {})

        gate = _get_retry_gate(job)
        gate.clear()
        job._waiting_for_account = True
        try:
            job.error = {"code": exc.code, "message": exc.message, "details": exc.details}
            job.log(f"Upload failed: {exc.message}. Waiting for another target account{' (auto-skipping in 30s)...' if IS_KAGGLE else '...'}")
            job.confirm_action = None
            job.confirm_event.clear()
            job.set(status="waiting_target_account", step="uploading")
            deadline = (time.monotonic() + 30.0) if IS_KAGGLE else None
            while not job.confirm_event.is_set():
                job.check_cancelled()
                if deadline is not None and time.monotonic() >= deadline:
                    job.log("[Auto-Skip] No replacement account provided within 30s. Skipping failed file and continuing...")
                    job._waiting_for_account = False
                    job.set(status="running", step="uploading")
                    raise _ItemSkippedFailure(exc.message)
                await asyncio.sleep(0.005)
            if job.confirm_action == "cancel":
                raise JobCancelled()
            if job.confirm_action != "retry_upload":
                raise exc

            incoming = job.payload.get("target") if isinstance(getattr(job, "payload", None), dict) else {}
            apply_retry_target_update(
                job,
                incoming if isinstance(incoming, dict) else {},
                target_ref=target,
                orig_creds_ref=orig_creds_ref,
                old_acc_override=old_acc,
                old_prov_override=old_prov,
                old_folder_override=old_folder,
            )
            job._retry_generation = get_retry_generation(job) + 1
            job._waiting_for_account = False
            job.error = None
            job.set(status="running", step="uploading")
        finally:
            job._waiting_for_account = False
            gate.set()


_DEFAULT_WAIT_FOR_RETRY_ACCOUNT = _wait_for_retry_account


async def _try_auto_refresh_target_session(
    job: JobState,
    target: dict[str, Any],
    exc: ProviderFailure,
    *,
    attempt_gen: int | None = None,
) -> bool:
    """Attempt one automatic web-session refresh before pausing for manual account switch."""
    prov_name = str(target.get("provider") or "").strip().lower()
    active_dst = PROVIDERS.get(prov_name)
    if active_dst is None or not hasattr(active_dst, "_refresh_web_session"):
        return False
    msg_low = f"{exc.message} {exc.details}".lower()
    is_session_or_verify = (
        exc.code in {"INVALID_PROVIDER_CREDENTIALS", "PROVIDER_TOKEN_EXPIRED", "PROVIDER_NEEDS_VERIFY"}
        or any(tok in msg_low for tok in ("460030", "dragdrop", "session", "token", "verify", "401", "403", "credential"))
    )
    if not is_session_or_verify:
        return False
    cur_gen = attempt_gen if attempt_gen is not None else get_retry_generation(job)
    if getattr(job, "_auto_refreshed_attempt_gen", None) == cur_gen:
        return False
    lock = getattr(job, "_auto_refresh_lock", None)
    if lock is None:
        lock = asyncio.Lock()
        job._auto_refresh_lock = lock
    async with lock:
        if getattr(job, "_auto_refreshed_attempt_gen", None) == cur_gen:
            return bool(getattr(job, "_auto_refreshed_ok", False))
        try:
            refreshed = bool(await active_dst._refresh_web_session(target.get("credentials") or {}))
        except Exception:
            refreshed = False
        job._auto_refreshed_attempt_gen = cur_gen
        job._auto_refreshed_ok = refreshed
        if refreshed:
            job.log(f"[Auth-Refresh] Đã tự động làm mới phiên web cho {prov_name}, đang thử upload lại...")
        return refreshed


async def _invoke_wait_for_retry_account(
    job: JobState,
    target: dict[str, Any],
    exc: ProviderFailure,
    *,
    attempt_gen: int | None = None,
) -> None:
    fn = _wait_for_retry_account
    if attempt_gen is not None and fn is _DEFAULT_WAIT_FOR_RETRY_ACCOUNT:
        await fn(job, target, exc, attempt_gen=attempt_gen)
    else:
        await fn(job, target, exc)

def _wait_for_confirmation(job: JobState, count: int) -> str:
    job.set(status="waiting_confirmation", step="optimized")
    job.log(f"Optimization finished: processed {count} images. Waiting for confirmation...")
    deadline = time.monotonic() + CONFIRM_TIMEOUT_SECONDS
    while not job.confirm_event.wait(timeout=1.0):
        job.check_cancelled()
        if time.monotonic() >= deadline:
            job.confirm_action = "upload_new"
            (job.payload.get("options") or {})["_auto_confirm_upload_new"] = True
            job.log("Confirmation timeout after 120s; auto action=upload_new")
            break
    job.log(f"User confirmation received: action={job.confirm_action}")
    if job.confirm_action == "cancel":
        raise JobCancelled()
    return job.confirm_action or "upload_new"

def _validate_downloads(downloaded: list[Path], root: Path) -> None:
    stray = [p for p in downloaded if not p.is_relative_to(root)]
    if stray:
        raise ProviderFailure("DOWNLOAD_FAILED", "Downloaded files landed outside the job directory", {"paths": [str(p) for p in stray[:5]]})
    missing = [p for p in downloaded if not p.is_file()]
    if missing:
        raise ProviderFailure("DOWNLOAD_FAILED", "Downloaded files missing on disk", {"paths": [str(p) for p in missing[:5]]})

def _remember_source_ref(job: JobState, path: Path, item: dict[str, Any]) -> None:
    refs = getattr(job, "_source_refs", None)
    if refs is None:
        refs = {}
        setattr(job, "_source_refs", refs)
    entry = dict(item)
    if "parent_id" not in entry and "parentId" not in entry and "real_parent_id" not in entry:
        pf = entry.get("_parent_folder")
        if isinstance(pf, dict):
            pf_id = str(pf.get("id") or pf.get("path") or "").strip()
            if pf_id:
                entry["parent_id"] = pf_id
                entry["parentId"] = pf_id
    refs[str(path.resolve())] = entry

def _optimized_replace_refs(job: JobState, results: list[dict[str, Any]], output_root: Path, upload_root: Path, input_root: Path) -> dict[str, dict[str, Any]]:
    source_refs = getattr(job, "_source_refs", {})
    by_stem = {Path(key).stem: ref for key, ref in source_refs.items()}
    out: dict[str, dict[str, Any]] = {}
    for result in results:
        name = str(result.get("name") or "").replace("\\", "/")
        source_name = str(result.get("source_name") or "").replace("\\", "/")
        if not name:
            continue
        ref = source_refs.get(str((input_root / source_name).resolve())) if source_name else None
        if not ref:
            out_stem = PurePosixPath(name).stem
            stem_candidates: list[str] = []
            if source_name:
                stem_candidates.append(PurePosixPath(source_name).stem)
            stem_candidates.append(out_stem)
            if out_stem.lower().endswith("-upscaled"):
                stem_candidates.append(out_stem[:-9])
            for st in stem_candidates:
                if st and st in by_stem:
                    ref = by_stem[st]
                    break
        if not ref:
            continue
        output_path = output_root / name
        if output_path.is_relative_to(upload_root):
            out[output_path.relative_to(upload_root).as_posix()] = ref
    return out

def _replacement_source_ref(item: dict[str, Any], path: Path, rel: str) -> dict[str, Any] | None:
    refs = item.get("_replace_refs") if isinstance(item.get("_replace_refs"), dict) else {}
    ref = refs.get(str(rel).replace("\\", "/")) or refs.get(path.name)
    if ref:
        return {**ref, "name": path.name}
    relay = item.get("relay") if isinstance(item.get("relay"), dict) else {}
    if not (item.get("path") or item.get("id") or relay.get("sourcePath") or relay.get("sourceId")):
        return None
    item_type = item.get("type") or ("folder" if item.get("is_folder") else "file")
    return {**item, "name": path.name} if item_type != "folder" else None

def _extract_known_item_parent(item: dict[str, Any]) -> str:
    if not isinstance(item, dict):
        return ""
    relay = item.get("relay") if isinstance(item.get("relay"), dict) else {}
    meta = item.get("meta") if isinstance(item.get("meta"), dict) else {}
    parents = item.get("parents")
    first_parent = ""
    if isinstance(parents, list) and parents:
        p0 = parents[0]
        first_parent = str(p0.get("id") if isinstance(p0, dict) else p0 or "").strip()
    explicit = str(
        relay.get("parent_id")
        or item.get("real_parent_id")
        or item.get("parent_id")
        or item.get("parentId")
        or first_parent
        or meta.get("real_parent_id")
        or meta.get("parent_id")
        or meta.get("parentId")
        or ""
    ).strip()
    if explicit.startswith("id:"):
        explicit = explicit[3:].strip()
    prov = str(relay.get("provider") or item.get("provider") or meta.get("provider") or "").strip().lower()
    is_explicit_root = bool(relay.get("parent_is_root") or item.get("parent_is_root") or meta.get("parent_is_root"))
    if explicit == "/":
        if is_explicit_root or prov == "terabox":
            return "/"
        explicit = ""
    if explicit and explicit != "*":
        return explicit
    if is_explicit_root:
        return "root" if prov == "drive" else "/"

    raw = str(relay.get("sourcePath") or relay.get("sourceId") or item.get("path") or item.get("id") or "").replace("\\", "/").strip()
    if raw and "/" in raw and not raw.startswith(("http://", "https://")):
        parent = str(PurePosixPath(raw).parent)
        if parent and parent != ".":
            return parent
    return ""


def _item_target_folder(folder: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    exp_root = str(item.get("_upscale_expanded_folder_root_id") or "").strip()
    if exp_root:
        return {**folder, "id": exp_root, "path": exp_root}
    item_type = item.get("type") or ("folder" if item.get("is_folder") else "file")
    relay = item.get("relay") if isinstance(item.get("relay"), dict) else {}
    raw = str(relay.get("sourcePath") or relay.get("sourceId") or item.get("path") or item.get("id") or "")
    raw_name = str(item.get("name") or raw).replace("\\", "/").rstrip("/")
    is_resume_dir = raw_name.lower().endswith("__upscale_resume")
    if item_type == "folder" and not is_resume_dir and raw:
        return {**folder, "id": raw, "path": raw}
    known_parent = _extract_known_item_parent(item)
    if known_parent:
        return {**folder, "id": known_parent, "path": known_parent}
    return folder

def _item_name(item: dict[str, Any]) -> str:
    raw_name = str(item.get("name") or item.get("path") or item.get("id") or "item").replace("\\", "/")
    return safe_name(PurePosixPath(raw_name).name or raw_name)

def _queue_item_ref(source: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    orig_prov, orig_acc = _logical_item_scope(source, item)
    account = orig_acc or item.get("accountId") or item.get("account_id") or (item.get("meta") or {}).get("accountId") or (item.get("meta") or {}).get("account_id") or source.get("accountId") or source.get("account_id")
    relay = item.get("relay") if isinstance(item.get("relay"), dict) else {}
    original = relay.get("sourcePath") or relay.get("sourceId")
    item_id = original or item.get("id") or item.get("path") or item.get("url")
    item_path = original or item.get("path") or item.get("id") or item.get("url")
    ref_prov = (orig_prov if relay.get("used") and orig_prov else None) or item.get("provider") or (item.get("meta") or {}).get("provider") or source.get("provider")
    ref = {
        "provider": ref_prov,
        "id": item_id,
        "path": item_path,
        "name": item.get("name") or _item_name(item),
    }
    if account:
        ref["accountId"] = account
        ref["account_id"] = account
    explicit_pid = _extract_known_item_parent(item)
    if explicit_pid and explicit_pid != "*":
        ref["parent_id"] = explicit_pid
        ref["parentId"] = explicit_pid
    if item.get("parent_is_root") or relay.get("parent_is_root") or explicit_pid in {"/", "root"}:
        ref["parent_is_root"] = True
    return ref

def _queue_item_key(source: dict[str, Any], item: dict[str, Any]) -> str:
    provider = str(item.get("provider") or (item.get("meta") or {}).get("provider") or source.get("provider") or "").lower()
    account = str(item.get("accountId") or item.get("account_id") or (item.get("meta") or {}).get("accountId") or (item.get("meta") or {}).get("account_id") or source.get("accountId") or source.get("account_id") or "")
    relay = item.get("relay") if isinstance(item.get("relay"), dict) else {}
    original = relay.get("sourcePath") or relay.get("sourceId")
    item_id = str(original or item.get("id") or item.get("path") or item.get("url") or item.get("name") or "")
    return f"{provider}:{account}:{item_id}"

def _is_video_item(item: dict[str, Any]) -> bool:
    return Path(str(item.get("name") or item.get("path") or item.get("id") or "")).suffix.lower() in VIDEO_EXTENSIONS

def _is_archive_item(item: dict[str, Any]) -> bool:
    return is_archive_name(str(item.get("name") or item.get("path") or item.get("id") or ""))

def _archive_passwords(options: dict[str, Any]) -> Any:
    return options.get("archive_passwords") or options.get("archivePasswords") or options.get("archivePassword") or options.get("archive_password")

def _selected_folder_name(source: dict[str, Any]) -> str:
    folder = next((item for item in source.get("items") or [] if item.get("type") == "folder" or item.get("is_folder")), {})
    raw_name = str(folder.get("name") or folder.get("path") or folder.get("id") or "folder").replace("\\", "/")
    return safe_name(PurePosixPath(raw_name).name or raw_name)

def _only_child_dir(path: Path) -> Path | None:
    children = [child for child in path.iterdir()]
    return children[0] if len(children) == 1 and children[0].is_dir() else None
