from __future__ import annotations

import asyncio
import base64
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..jobs.progress import JobState
from ..providers import PROVIDERS
from ..providers.base import ProviderFailure, download_with_retry, safe_name
from ..utils.media_converter import _probe_media_json
from .runtime_profiler import RuntimeProfile

PARTIAL_FETCH_MIN_BYTES = 200 * 1024 * 1024  # 200 MB
PARTIAL_FETCH_MAX_RATIO = 0.38               # Only partial-fetch when <38% of source duration is needed


@dataclass
class PreparedEditorInputs:
    asset_paths: dict[str, Path] = field(default_factory=dict)
    asset_offsets_ms: dict[str, float] = field(default_factory=dict)
    media_probes: dict[str, dict[str, Any]] = field(default_factory=dict)


def _decode_inline_assets(inline_assets: list[dict[str, Any]], inline_dir: Path, asset_paths: dict[str, Path]) -> None:
    if not inline_assets:
        return
    inline_dir.mkdir(parents=True, exist_ok=True)
    for idx, entry in enumerate(inline_assets):
        if not isinstance(entry, dict):
            continue
        asset_id = str(entry.get("id") or entry.get("assetId") or f"inline_{idx}").strip()
        raw_data = str(entry.get("dataUrl") or entry.get("base64") or "").strip()
        if not raw_data:
            continue
        ext = str(entry.get("ext") or "png").lstrip(".").lower() or "png"
        if raw_data.startswith("data:"):
            header, _, b64_part = raw_data.partition(",")
            if "image/jpeg" in header:
                ext = "jpg"
            elif "image/webp" in header:
                ext = "webp"
            elif "audio/mpeg" in header:
                ext = "mp3"
            elif "audio/wav" in header:
                ext = "wav"
        else:
            b64_part = raw_data

        raw_name = safe_name(str(entry.get("name") or f"{asset_id}.{ext}"))
        if "." not in raw_name:
            raw_name = f"{raw_name}.{ext}"
        dest = inline_dir / f"{idx:03d}_{raw_name}"
        dest.write_bytes(base64.b64decode(b64_part))
        asset_paths[asset_id] = dest
        if entry.get("name"):
            asset_paths[str(entry["name"])] = dest


def _compute_needed_trim_window_ms(asset_id: str, item: dict[str, Any], edit_spec: dict[str, Any]) -> tuple[float, float] | None:
    explicit = item.get("trimWindowMs")
    if isinstance(explicit, (list, tuple)) and len(explicit) == 2:
        try:
            lo, hi = float(explicit[0]), float(explicit[1])
            if hi > lo >= 0:
                return lo, hi
        except (TypeError, ValueError):
            pass

    candidates = {
        s for s in (
            asset_id,
            str(item.get("assetId") or ""),
            str(item.get("id") or ""),
            str(item.get("path") or ""),
            str(item.get("name") or ""),
        )
        if s
    }
    min_in: float | None = None
    max_out: float | None = None

    for clip_list in (edit_spec.get("visualClips") or [], edit_spec.get("audioClips") or []):
        for clip in clip_list:
            if not isinstance(clip, dict):
                continue
            c_refs = {
                str(clip.get(k) or "")
                for k in ("assetId", "sourceRef", "id", "path")
                if clip.get(k)
            }
            if not (candidates & c_refs):
                continue
            mtype = str(clip.get("mediaType") or "video")
            if mtype in ("image", "textPng"):
                return None
            in_ms = max(0.0, float(clip.get("inPoint") or 0.0))
            speed = max(0.1, float(clip.get("speed") or 1.0))
            out_ms = in_ms + max(50.0, float(clip.get("duration") or 0.0)) * speed
            min_in = in_ms if min_in is None else min(min_in, in_ms)
            max_out = out_ms if max_out is None else max(max_out, out_ms)

    if min_in is None or max_out is None or max_out <= min_in:
        return None
    return min_in, max_out


def _try_partial_range_fetch_sync(
    range_url: str,
    headers: dict[str, str] | None,
    min_in_ms: float,
    max_out_ms: float,
    dest_dir: Path,
    stem: str,
    cancel_check: Any,
) -> Path | None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        return None
    pad_start_sec = max(0.0, (min_in_ms / 1000.0) - 5.0)
    pad_end_sec = (max_out_ms / 1000.0) + 3.0
    dest_mkv = dest_dir / f"{safe_name(stem)}__range_slice.mkv"
    dest_mkv.unlink(missing_ok=True)

    cmd = ["ffmpeg", "-y", "-hide_banner", "-v", "error"]
    if headers:
        hdr_lines = "".join(f"{k}: {v}\r\n" for k, v in headers.items() if k and v)
        if hdr_lines:
            cmd.extend(["-headers", hdr_lines])
    cmd.extend([
        "-ss",
        f"{pad_start_sec:.3f}",
        "-to",
        f"{pad_end_sec:.3f}",
        "-i",
        range_url,
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c",
        "copy",
        "-copyts",
        str(dest_mkv),
    ])

    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        while proc.poll() is None:
            if cancel_check:
                cancel_check()
            proc.wait(timeout=0.3)
    except subprocess.TimeoutExpired:
        # Loop continues while process runs; enforce hard cap via poll loop if needed
        pass
    except BaseException:
        proc.kill()
        dest_mkv.unlink(missing_ok=True)
        raise

    # Wait until completion with overall 180s cap
    import time
    t0 = time.monotonic()
    while proc.poll() is None:
        if cancel_check:
            cancel_check()
        if time.monotonic() - t0 > 180.0:
            proc.kill()
            dest_mkv.unlink(missing_ok=True)
            return None
        time.sleep(0.25)

    if proc.returncode != 0 or not dest_mkv.is_file() or dest_mkv.stat().st_size < 1024:
        dest_mkv.unlink(missing_ok=True)
        return None

    probe = _probe_media_json(dest_mkv)
    if not probe or not (probe.get("streams") or []):
        dest_mkv.unlink(missing_ok=True)
        return None
    return dest_mkv


async def prepare_editor_inputs(
    job: JobState,
    dirs: dict[str, Path],
    edit_spec: dict[str, Any],
    runtime: RuntimeProfile,
) -> PreparedEditorInputs:
    """
    Download/decode all media inputs referenced by `edit_spec`:
      1. Decode inline base64 PNGs (Vietnamese Unicode rendered titles / overlays).
      2. Smart Partial HTTP Range Fetch when cutting short clips out of huge cloud videos.
      3. Multi-account parallel provider downloads (with Drive Mount fast-path).
      4. Probe all prepared media via ffprobe for codec/stream-copy verification.
    """
    payload = job.payload or {}
    source = payload.get("source") or {}
    options = payload.get("options") or {}
    prepared = PreparedEditorInputs()

    input_dir = dirs["input"] / "editor_sources"
    inline_dir = dirs["work"] / "inline_assets"
    input_dir.mkdir(parents=True, exist_ok=True)

    inline_assets = list(edit_spec.get("inlineAssets") or payload.get("inlineAssets") or [])
    if inline_assets:
        await asyncio.to_thread(_decode_inline_assets, inline_assets, inline_dir, prepared.asset_paths)
        job.log(f"[Editor] Prepared {len(inline_assets)} inline overlay asset(s).")

    items = [it for it in (source.get("items") or []) if isinstance(it, dict)]
    if not items:
        return prepared

    job.files_to_download = len(items)
    conc = max(1, min(len(items), int(options.get("download_concurrency") or runtime.recommended_download_concurrency)))
    sem = asyncio.Semaphore(conc)
    smart_range_enabled = bool(options.get("smart_range_fetch", True))

    async def _fetch_one(idx: int, item: dict[str, Any]) -> None:
        async with sem:
            job.check_cancelled()
            asset_id = str(item.get("assetId") or item.get("id") or item.get("path") or f"asset_{idx}").strip()
            item_name = str(item.get("name") or Path(str(item.get("path") or asset_id)).name or f"source_{idx}.mp4")
            item_size = int(item.get("size") or 0)
            src_dur_ms = float(item.get("durationMs") or item.get("sourceDurationMs") or 0.0)
            item_prov = str(item.get("provider") or source.get("provider") or "").lower()
            item_creds = item.get("credentials") or source.get("credentials") or {}

            # 1. Check Smart Partial Range Fetch eligibility for huge cloud videos
            range_url = str(item.get("directRangeUrl") or "").strip()
            if not range_url and item_prov == "links":
                cand_u = str(item.get("url") or item.get("id") or "").strip()
                if cand_u.startswith(("http://", "https://")) and not any(x in cand_u.lower() for x in ("mega.nz", "terabox", "1024tera")):
                    range_url = cand_u

            win = _compute_needed_trim_window_ms(asset_id, item, edit_spec) if smart_range_enabled else None
            if (
                range_url
                and win is not None
                and item_size >= PARTIAL_FETCH_MIN_BYTES
                and src_dur_ms > 15_000.0
                and ((win[1] - win[0]) / src_dur_ms) <= PARTIAL_FETCH_MAX_RATIO
            ):
                job.start_file(item_name, phase="download", size=item_size, key=asset_id)
                job.log(
                    f"[Smart-Range] Cutting needed window [{win[0]/1000:.1f}s .. {win[1]/1000:.1f}s] directly via HTTP Range for '{item_name}' (skipping full {item_size / (1024**2):.0f} MB download)..."
                )
                range_headers = item.get("rangeHeaders") if isinstance(item.get("rangeHeaders"), dict) else None
                sliced_path = await asyncio.to_thread(
                    _try_partial_range_fetch_sync,
                    range_url,
                    range_headers,
                    win[0],
                    win[1],
                    input_dir,
                    f"{idx:03d}_{Path(item_name).stem}",
                    job.check_cancelled,
                )
                if sliced_path and sliced_path.is_file():
                    sz = sliced_path.stat().st_size
                    job.add_bytes(sz, sz, phase="download", total_key=asset_id)
                    job.finish_file(item_name, phase="download", size=sz, key=asset_id)
                    job.files_downloaded += 1
                    job.log(f"[Smart-Range] Ready: {sliced_path.name} ({sz / (1024**2):.1f} MB fetched vs {item_size / (1024**2):.1f} MB original)")
                    _register_asset_keys(prepared, asset_id, item, sliced_path, offset_ms=0.0)
                    return
                job.log(f"[Smart-Range] Range slice unavailable for '{item_name}', falling back to full parallel download...")

            # 2. Full provider download (includes Drive Mount bypass, PikPak/TeraBox/Links parallel stream)
            local_sub = input_dir / f"{idx:03d}"
            local_sub.mkdir(parents=True, exist_ok=True)

            existing_files = [p for p in local_sub.iterdir() if p.is_file() and not p.name.endswith((".part", ".tmp", ".aria2"))]
            if existing_files and existing_files[0].stat().st_size > 0:
                cached = existing_files[0]
                job.files_downloaded += 1
                job.log(f"[Cache-Hit] Reusing downloaded input: {cached.name}")
                _register_asset_keys(prepared, asset_id, item, cached, offset_ms=0.0)
                return

            provider_obj = PROVIDERS.get(item_prov)
            if not provider_obj:
                raise ProviderFailure("UNKNOWN_PROVIDER", f"Unsupported source provider '{item_prov}' for {item_name}")

            job.start_file(item_name, phase="download", size=item_size, key=asset_id)
            try:
                dl_path = await download_with_retry(
                    lambda: provider_obj.download_file(item_creds, item, local_sub, job),
                    progress=job,
                    label=item_name,
                )
                actual_sz = dl_path.stat().st_size if dl_path.exists() else item_size
                job.finish_file(item_name, phase="download", size=actual_sz, key=asset_id)
                job.files_downloaded += 1
                job.log(f"[Download] [{job.files_downloaded}/{job.files_to_download}] Downloaded '{item_name}' ({actual_sz / (1024**2):.1f} MB)")
                _register_asset_keys(prepared, asset_id, item, dl_path, offset_ms=0.0)
            except Exception:
                job.finish_file(item_name, phase="download", key=asset_id)
                raise

    await asyncio.gather(*(_fetch_one(i, it) for i, it in enumerate(items)))

    # 3. Probe unique media files for stream compatibility & audio detection
    unique_paths = {p.resolve(): p for p in prepared.asset_paths.values() if p.is_file()}
    probes_by_resolved: dict[Path, dict[str, Any]] = {}
    for resolved_p, orig_p in unique_paths.items():
        probe = await asyncio.to_thread(_probe_media_json, orig_p)
        if isinstance(probe, dict):
            probes_by_resolved[resolved_p] = probe

    for key, path_obj in prepared.asset_paths.items():
        pr = probes_by_resolved.get(path_obj.resolve())
        if pr:
            prepared.media_probes[key] = pr

    # Backfill clip `hasAudio` from actual ffprobe streams when unspecified
    for clip in edit_spec.get("visualClips") or []:
        if not isinstance(clip, dict) or str(clip.get("mediaType") or "video") != "video":
            continue
        for k in ("assetId", "sourceRef", "id", "path"):
            ref = str(clip.get(k) or "").strip()
            if ref and ref in prepared.media_probes:
                streams = prepared.media_probes[ref].get("streams") or []
                clip["hasAudio"] = any(s.get("codec_type") == "audio" for s in streams)
                break

    return prepared


def _register_asset_keys(
    prepared: PreparedEditorInputs,
    asset_id: str,
    item: dict[str, Any],
    local_path: Path,
    offset_ms: float = 0.0,
) -> None:
    keys = {
        asset_id,
        str(item.get("assetId") or "").strip(),
        str(item.get("id") or "").strip(),
        str(item.get("path") or "").strip(),
        str(item.get("name") or "").strip(),
    }
    for k in keys:
        if k:
            prepared.asset_paths[k] = local_path
            if offset_ms > 0:
                prepared.asset_offsets_ms[k] = offset_ms
