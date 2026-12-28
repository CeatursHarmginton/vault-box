from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .runtime_profiler import RuntimeProfile


@dataclass
class StreamCopyStep:
    description: str
    args: list[str]
    temp_file: Path | None = None


@dataclass
class StreamCopyPlan:
    trim_steps: list[StreamCopyStep]
    concat_list_path: Path
    concat_list_content: str
    concat_args: list[str]


def _even_dim(val: Any, fallback: int) -> int:
    try:
        n = max(2, int(round(float(val))))
    except (TypeError, ValueError):
        n = fallback
    return n if n % 2 == 0 else n + 1


def _increase_bitrate(rate: str, factor: float) -> str:
    m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*([kKmM]?)\s*$", str(rate or "8M"))
    if not m:
        return str(rate or "8M")
    val = float(m.group(1))
    unit = m.group(2) or ""
    return f"{max(1, int(round(val * factor)))}{unit}"


def _format_speed_label(speed: float) -> str:
    spd = float(speed or 1.0)
    if abs(spd - round(spd)) < 0.01:
        return f"{int(round(spd))}x"
    return f"{spd:.2f}".rstrip("0").rstrip(".") + "x"


def _load_badge_font(size_px: int) -> Any:
    from PIL import ImageFont

    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/SFNSDisplay.ttf",
    ]
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size_px)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size_px)
    except Exception:
        return ImageFont.load_default()


def generate_speed_badge_png(speed: float, badge_dir: Path, video_height: int = 1080) -> Path | None:
    """Render a compact, 2x-supersampled cinematic fast-forward pill PNG (e.g. '2x ▶▶')."""
    try:
        from PIL import Image, ImageDraw, ImageFilter
    except ImportError:
        return None

    label = _format_speed_label(speed)
    safe_key = re.sub(r"[^a-zA-Z0-9_.-]+", "_", label)
    badge_dir.mkdir(parents=True, exist_ok=True)
    out_path = badge_dir / f"speed_badge_v3_{safe_key}_{int(video_height)}.png"
    if out_path.is_file() and out_path.stat().st_size > 0:
        return out_path

    scale = max(0.55, min(2.4, float(video_height or 1080) / 1080.0))
    ss = 2  # 2x supersampling for crisp anti-aliased edges
    s = scale * ss

    font_size = max(16, int(round(24 * s)))
    font = _load_badge_font(font_size)

    tmp_img = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    tmp_draw = ImageDraw.Draw(tmp_img)
    bbox = tmp_draw.textbbox((0, 0), label, font=font)
    text_w = max(12, bbox[2] - bbox[0])
    text_h = max(14, bbox[3] - bbox[1])

    pad_x = int(round(18 * s))
    pad_y = int(round(9 * s))
    tri_w = int(round(8.5 * s))
    tri_h = int(round(12 * s))
    tri_gap = int(round(2 * s))
    icon_w = tri_w * 2 + tri_gap
    icon_gap = int(round(8 * s))
    shadow_pad = int(round(10 * s))

    pill_w = pad_x + text_w + icon_gap + icon_w + pad_x
    pill_h = max(int(round(40 * s)), text_h + pad_y * 2)
    radius = pill_h // 2

    canvas_w = pill_w + shadow_pad * 2
    canvas_h = pill_h + shadow_pad * 2

    # Subtle soft drop shadow
    shadow = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    s_draw = ImageDraw.Draw(shadow)
    s_draw.rounded_rectangle(
        [shadow_pad, shadow_pad + int(round(2 * s)), shadow_pad + pill_w, shadow_pad + pill_h + int(round(2 * s))],
        radius=radius,
        fill=(0, 0, 0, 105),
    )
    shadow = shadow.filter(ImageFilter.GaussianBlur(radius=max(1, int(round(3.5 * s)))))

    # Compact translucent dark capsule
    pill = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    p_draw = ImageDraw.Draw(pill)
    px0, py0 = shadow_pad, shadow_pad
    px1, py1 = shadow_pad + pill_w, shadow_pad + pill_h
    p_draw.rounded_rectangle(
        [px0, py0, px1, py1],
        radius=radius,
        fill=(8, 10, 15, 162),
        outline=(255, 255, 255, 38),
        width=max(1, int(round(1.0 * s))),
    )

    cy_mid = (py0 + py1) / 2.0

    # Speed text (e.g. "2x")
    tx = px0 + pad_x - bbox[0]
    ty = cy_mid - (bbox[1] + bbox[3]) / 2.0
    p_draw.text((tx, ty), label, font=font, fill=(255, 255, 255, 246))

    # Crisp solid double-triangle fast-forward icon (▶▶)
    ix0 = px0 + pad_x + text_w + icon_gap
    half_h = tri_h / 2.0
    for idx_tri in (0, 1):
        ox = ix0 + idx_tri * (tri_w + tri_gap)
        pts = [
            (ox, cy_mid - half_h),
            (ox + tri_w, cy_mid),
            (ox, cy_mid + half_h),
        ]
        p_draw.polygon(pts, fill=(255, 255, 255, 235))

    merged = Image.alpha_composite(shadow, pill)
    final_img = merged.resize((max(2, canvas_w // ss), max(2, canvas_h // ss)), Image.Resampling.LANCZOS)
    final_img.save(out_path, format="PNG")
    return out_path


def _probe_source_video_bitrate_kbps(src_path: Path) -> int | None:
    """Probe source video bitrate in kbps via ffprobe so re-encoded segments never bloat file size."""
    import subprocess
    if not src_path.is_file():
        return None
    for entry in ("stream=bit_rate", "format=bit_rate"):
        try:
            cmd = [
                "ffprobe", "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", entry,
                "-of", "default=nw=1:nk=1",
                str(src_path),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=6)
            val = (res.stdout or "").strip().splitlines()[0].strip() if res.stdout else ""
            if val.isdigit() and int(val) > 0:
                return max(150, int(round(int(val) / 1000.0)))
        except Exception:
            pass
    return None


def _build_atempo_chain(speed: float) -> list[str]:
    filters: list[str] = []
    rem = max(0.1, min(16.0, float(speed or 1.0)))
    while rem > 2.0:
        filters.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5:
        filters.append("atempo=0.5")
        rem /= 0.5
    if abs(rem - 1.0) > 0.005:
        filters.append(f"atempo={rem:.4f}")
    return filters


def _build_color_filters(cc: dict[str, Any] | None) -> list[str]:
    if not isinstance(cc, dict):
        return []
    out: list[str] = []
    b = float(cc.get("brightness") or 0.0)
    c = float(cc.get("contrast") if cc.get("contrast") is not None else 1.0)
    s = float(cc.get("saturation") if cc.get("saturation") is not None else 1.0)
    if abs(b) > 0.005 or abs(c - 1.0) > 0.005 or abs(s - 1.0) > 0.005:
        out.append(f"eq=brightness={b:.3f}:contrast={c:.3f}:saturation={s:.3f}")
    temp = float(cc.get("temperature") or 0.0)
    hue_shift = float(cc.get("hue") or 0.0) + (temp * -12.0 if temp else 0.0)
    if abs(hue_shift) > 0.2:
        out.append(f"hue=h={hue_shift:.1f}")
    return out


def _build_crop_filter(crop: dict[str, Any] | None) -> str | None:
    if not isinstance(crop, dict):
        return None
    left = max(0.0, min(90.0, float(crop.get("left") or 0.0))) / 100.0
    right = max(0.0, min(90.0, float(crop.get("right") or 0.0))) / 100.0
    top = max(0.0, min(90.0, float(crop.get("top") or 0.0))) / 100.0
    bottom = max(0.0, min(90.0, float(crop.get("bottom") or 0.0))) / 100.0
    if left <= 0.001 and right <= 0.001 and top <= 0.001 and bottom <= 0.001:
        return None
    w_factor = max(0.05, 1.0 - left - right)
    h_factor = max(0.05, 1.0 - top - bottom)
    return f"crop=iw*{w_factor:.4f}:ih*{h_factor:.4f}:iw*{left:.4f}:ih*{top:.4f}"


def _has_non_default_transform(tr: dict[str, Any] | None) -> bool:
    if not isinstance(tr, dict):
        return False
    return (
        abs(float(tr.get("x") or 0.0)) > 0.5
        or abs(float(tr.get("y") or 0.0)) > 0.5
        or abs(float(tr.get("scaleX") if tr.get("scaleX") is not None else 1.0) - 1.0) > 0.01
        or abs(float(tr.get("scaleY") if tr.get("scaleY") is not None else 1.0) - 1.0) > 0.01
        or abs(float(tr.get("rotation") or 0.0)) > 0.2
        or abs(float(tr.get("opacity") if tr.get("opacity") is not None else 1.0) - 1.0) > 0.01
    )


def _has_visual_modifications(clip: dict[str, Any]) -> bool:
    speed = float(clip.get("speed") or 1.0)
    if abs(speed - 1.0) > 0.005:
        return True
    if _has_non_default_transform(clip.get("transform")):
        return True
    if _build_crop_filter(clip.get("crop")) is not None:
        return True
    if _build_color_filters(clip.get("colorCorrection")):
        return True
    if float(clip.get("fadeInMs") or 0.0) > 20.0 or float(clip.get("fadeOutMs") or 0.0) > 20.0:
        return True
    if clip.get("muted") or abs(float(clip.get("volume") if clip.get("volume") is not None else 1.0) - 1.0) > 0.01:
        return True
    return False


def _is_sequential_single_track(visual_clips: list[dict[str, Any]], audio_clips: list[dict[str, Any]]) -> bool:
    if audio_clips or not visual_clips:
        return False
    layers = {int(c.get("layerOrder") or 0) for c in visual_clips}
    if len(layers) > 1:
        return False
    by_time = sorted(visual_clips, key=lambda c: float(c.get("startTime") or 0.0))
    cursor = 0.0
    for clip in by_time:
        mtype = str(clip.get("mediaType") or "video")
        if mtype != "video" or _has_non_default_transform(clip.get("transform")):
            return False
        start_ms = float(clip.get("startTime") or 0.0)
        if abs(start_ms - cursor) > 85.0:
            return False
        cursor = start_ms + float(clip.get("duration") or 0.0)
    return True


def _probes_compatible_for_stream_copy(
    visual_clips: list[dict[str, Any]],
    target_fmt: str,
    media_probes: dict[str, dict[str, Any]] | None,
) -> bool:
    if not media_probes:
        return False
    compat_by_fmt: dict[str, set[str]] = {
        "mp4": {"h264", "hevc", "mpeg4", "av1"},
        "mov": {"h264", "hevc", "mpeg4", "prores"},
        "mkv": {"h264", "hevc", "vp8", "vp9", "av1", "mpeg4"},
        "webm": {"vp8", "vp9", "av1"},
    }
    allowed_codecs = compat_by_fmt.get(target_fmt, {"h264", "hevc"})
    signatures: set[tuple[str, int, int, str]] = set()
    for clip in visual_clips:
        ref = str(clip.get("assetId") or clip.get("sourceRef") or clip.get("path") or "")
        probe = media_probes.get(ref)
        if not isinstance(probe, dict):
            return False
        streams = probe.get("streams") or []
        v_stream = next(
            (s for s in streams if s.get("codec_type") == "video" and (s.get("disposition") or {}).get("attached_pic", 0) == 0),
            None,
        )
        if not v_stream:
            return False
        codec = str(v_stream.get("codec_name") or "").lower()
        if codec not in allowed_codecs:
            return False
        w = int(v_stream.get("width") or 0)
        h = int(v_stream.get("height") or 0)
        pix_fmt = str(v_stream.get("pix_fmt") or "yuv420p")
        if w <= 0 or h <= 0:
            return False
        signatures.add((codec, w, h, pix_fmt))
    return len(signatures) == 1


def compute_timeline_duration_ms(edit_spec: dict[str, Any]) -> float:
    canvas = edit_spec.get("canvas") or {}
    explicit = float(canvas.get("exportDurationMs") or edit_spec.get("exportDurationMs") or 0.0)
    visuals = edit_spec.get("visualClips") or []
    audios = edit_spec.get("audioClips") or []
    max_v = max((float(c.get("startTime") or 0.0) + float(c.get("duration") or 0.0) for c in visuals), default=0.0)
    max_a = max((float(a.get("startTime") or 0.0) + float(a.get("duration") or 0.0) for a in audios), default=0.0)
    return max(100.0, explicit, max_v, max_a)


def _is_speed_only_or_unmodified(clip: dict[str, Any]) -> bool:
    """True when clip has either no modifications or only speed/badge/audio-gain changes."""
    if _has_non_default_transform(clip.get("transform")):
        return False
    if _build_crop_filter(clip.get("crop")) is not None:
        return False
    if _build_color_filters(clip.get("colorCorrection")):
        return False
    if float(clip.get("fadeInMs") or 0.0) > 20.0 or float(clip.get("fadeOutMs") or 0.0) > 20.0:
        return False
    return True


def _has_any_speed_change(visuals: list[dict[str, Any]]) -> bool:
    return any(abs(float(c.get("speed") or 1.0) - 1.0) > 0.005 for c in visuals)


def select_render_strategy(
    edit_spec: dict[str, Any],
    runtime: RuntimeProfile,
    media_probes: dict[str, dict[str, Any]] | None = None,
) -> str:
    """
    Choose optimal execution pipeline:
      - 'stream_copy': Lossless keyframe trim + concat (or hybrid: stream-copy 1x clips + re-encode speed segments)
      - 'parallel_chunked': Multi-GPU (2x T4) or High-Core CPU/TPU VM split-and-stitch
      - 'sequential_concat': Single-track filter trim + concat
      - 'composited_multitrack': Full multi-layer RGBA compositor + audio mixer
    """
    output_cfg = edit_spec.get("output") or {}
    render_mode = str(output_cfg.get("renderMode") or ("stream_copy" if output_cfg.get("useCopyMode") else "auto")).lower()
    target_fmt = str(output_cfg.get("format") or "mp4").lower()
    visuals = list(edit_spec.get("visualClips") or [])
    audios = list(edit_spec.get("audioClips") or [])

    if render_mode in ("stream_copy", "copy", "force_copy"):
        video_only = [v for v in visuals if str(v.get("mediaType") or "video") == "video"]
        if video_only:
            return "stream_copy"

    is_seq = _is_sequential_single_track(visuals, audios)
    if render_mode == "auto" and is_seq:
        out_scale = float(output_cfg.get("outputScale") or 100.0)
        preset = str(output_cfg.get("preset") or "original").lower()
        all_unmodified = all(not _has_visual_modifications(c) for c in visuals)
        hybrid_eligible = (
            all(_is_speed_only_or_unmodified(c) for c in visuals)
            and any(not _has_visual_modifications(c) for c in visuals)
            and _has_any_speed_change(visuals)
        )
        if abs(out_scale - 100.0) < 0.5 and preset in ("original", "auto") and (all_unmodified or hybrid_eligible):
            if _probes_compatible_for_stream_copy(visuals, target_fmt, media_probes):
                return "stream_copy"

    total_dur_ms = compute_timeline_duration_ms(edit_spec)
    allow_parallel = bool(output_cfg.get("allowParallelChunks", True))
    if (
        allow_parallel
        and target_fmt in ("mp4", "mkv", "mov")
        and total_dur_ms >= 20_000.0
        and runtime.recommended_chunk_workers >= 2
    ):
        return "parallel_chunked"

    if is_seq:
        return "sequential_concat"
    return "composited_multitrack"


def _resolve_clip_local_path(clip: dict[str, Any], asset_paths: dict[str, Path]) -> str:
    for key_field in ("assetId", "sourceRef", "inlineId", "id", "path"):
        raw = str(clip.get(key_field) or "").strip()
        if raw and raw in asset_paths:
            return str(asset_paths[raw])
    fallback = str(clip.get("path") or "").strip()
    if fallback:
        return fallback
    raise ValueError(f"Missing resolved local input path for clip {clip.get('id') or clip.get('assetId')}")


def _effective_in_point_ms(clip: dict[str, Any], asset_offsets_ms: dict[str, float] | None = None) -> float:
    raw_in = max(0.0, float(clip.get("inPoint") or 0.0))
    if not asset_offsets_ms:
        return raw_in
    for key_field in ("assetId", "sourceRef", "id", "path"):
        k = str(clip.get(key_field) or "").strip()
        if k and k in asset_offsets_ms:
            return max(0.0, raw_in - float(asset_offsets_ms[k]))
    return raw_in


def build_stream_copy_plan(
    edit_spec: dict[str, Any],
    asset_paths: dict[str, Path],
    work_dir: Path,
    output_path: Path,
    asset_offsets_ms: dict[str, float] | None = None,
    runtime: RuntimeProfile | None = None,
) -> StreamCopyPlan:
    output_cfg = edit_spec.get("output") or {}
    canvas_cfg = edit_spec.get("canvas") or {}
    fmt = str(output_cfg.get("format") or "mp4").lower()
    visuals = [
        c for c in (edit_spec.get("visualClips") or [])
        if str(c.get("mediaType") or "video") == "video"
    ]
    visuals.sort(key=lambda c: float(c.get("startTime") or 0.0))
    if not visuals:
        raise ValueError("Stream Copy requires at least one video clip on the timeline.")

    work_dir.mkdir(parents=True, exist_ok=True)
    badge_dir = work_dir / "badges"
    trim_steps: list[StreamCopyStep] = []
    concat_entries: list[Path] = []
    sample_rate = int(output_cfg.get("sampleRate") or canvas_cfg.get("sampleRate") or 48000)

    for idx, clip in enumerate(visuals):
        src_str = _resolve_clip_local_path(clip, asset_paths)
        src_path = Path(src_str)
        eff_in_ms = _effective_in_point_ms(clip, asset_offsets_ms)
        dur_ms = max(50.0, float(clip.get("duration") or 0.0))
        src_dur_ms = float(clip.get("sourceDuration") or 0.0)
        raw_in_ms = float(clip.get("inPoint") or 0.0)
        speed = max(0.1, float(clip.get("speed") or 1.0))
        vol = float(clip.get("volume") if clip.get("volume") is not None else 1.0)
        is_muted = bool(clip.get("muted")) or vol <= 0.001
        needs_speed_reencode = abs(speed - 1.0) > 0.005 or is_muted or abs(vol - 1.0) > 0.01

        if needs_speed_reencode:
            # Hybrid segment re-encode: only this clip is re-encoded with setpts + pitch-preserving atempo (+ badge)
            seg_path = work_dir / f"seg_speed_{idx:04d}.{fmt}"
            src_trim_dur = (dur_ms * speed) / 1000.0
            tl_dur_sec = dur_ms / 1000.0
            target_w = _even_dim(clip.get("sourceWidth") or output_cfg.get("width") or canvas_cfg.get("width") or 1920, 1920)
            target_h = _even_dim(clip.get("sourceHeight") or output_cfg.get("height") or canvas_cfg.get("height") or 1080, 1080)
            clip_fps = int(round(float(clip.get("sourceFps") or output_cfg.get("fps") or canvas_cfg.get("fps") or 30)))
            clip_fps = max(1, clip_fps)

            args: list[str] = [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{eff_in_ms / 1000.0:.3f}",
                "-t", f"{src_trim_dur:.3f}",
                "-i", str(src_path),
            ]
            want_badge = abs(speed - 1.0) > 0.005 and bool(clip.get("speedBadge", speed > 1.005))
            badge_png = generate_speed_badge_png(speed, badge_dir, video_height=target_h) if want_badge else None
            if badge_png is not None:
                args.extend(["-loop", "1", "-t", f"{tl_dur_sec:.3f}", "-i", str(badge_png)])

            v_chain = [
                f"setpts={(1.0 / speed):.4f}*(PTS-STARTPTS)" if abs(speed - 1.0) > 0.005 else "setpts=PTS-STARTPTS",
                f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease",
                f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:black",
                "setsar=1",
                f"fps={clip_fps}",
                "format=yuv420p",
            ]
            filter_parts: list[str] = []
            if badge_png is not None:
                mx = max(14, int(round(24 * (target_h / 1080.0))))
                my = max(14, int(round(22 * (target_h / 1080.0))))
                b_fade = ["format=rgba", "fade=t=in:st=0:d=0.22:alpha=1"]
                if tl_dur_sec > 0.55:
                    b_fade.append(f"fade=t=out:st={max(0.0, tl_dur_sec - 0.22):.3f}:d=0.22:alpha=1")
                filter_parts.append(f"[0:v]{','.join(v_chain)}[v_pre]")
                filter_parts.append(f"[1:v]{','.join(b_fade)}[b_anim]")
                filter_parts.append(f"[v_pre][b_anim]overlay=x=W-w-{mx}:y={my}:shortest=1:format=auto[vout]")
            else:
                filter_parts.append(f"[0:v]{','.join(v_chain)}[vout]")

            has_audio = bool(clip.get("hasAudio", True))
            if has_audio and not is_muted:
                a_chain = [
                    "asetpts=PTS-STARTPTS",
                    *_build_atempo_chain(speed),
                ]
                if abs(vol - 1.0) > 0.01:
                    a_chain.append(f"volume={vol:.3f}")
                a_chain.append(f"aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts=stereo")
                filter_parts.append(f"[0:a]{','.join(a_chain)}[aout]")
            else:
                filter_parts.append(
                    f"anullsrc=channel_layout=stereo:sample_rate={sample_rate},atrim=duration={tl_dur_sec:.3f},asetpts=PTS-STARTPTS[aout]"
                )

            args.extend(["-filter_complex", ";".join(filter_parts), "-map", "[vout]", "-map", "[aout]"])
            src_kbps = int(round(float(clip.get("sourceBitrate") or 0) / 1000.0)) if clip.get("sourceBitrate") else None
            if not src_kbps or src_kbps <= 0:
                src_kbps = _probe_source_video_bitrate_kbps(src_path)
            seg_output_cfg = dict(output_cfg)
            if src_kbps and src_kbps > 0:
                # Cap re-encoded segment bitrate near source bitrate so speeding up never bloats file size
                cap_kbps = max(250, int(round(src_kbps * 1.15)))
                seg_output_cfg["videoBitrate"] = f"{cap_kbps}k"
                seg_output_cfg["quality"] = max(23, int(seg_output_cfg.get("quality") or 23))
            if runtime is not None:
                args.extend(_build_video_encoder_args(seg_output_cfg, target_w, target_h, runtime, max_bitrate_kbps=src_kbps))
            else:
                enc_args = ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(seg_output_cfg.get("quality") or 23)]
                if src_kbps and src_kbps > 0:
                    cap_kbps = max(250, int(round(src_kbps * 1.15)))
                    enc_args.extend(["-maxrate", f"{cap_kbps}k", "-bufsize", f"{cap_kbps * 2}k"])
                args.extend(enc_args)
            args.extend(["-r", str(clip_fps), "-pix_fmt", "yuv420p"])
            args.extend(_build_audio_encoder_args(seg_output_cfg, sample_rate))
            args.extend(["-avoid_negative_ts", "make_zero", str(seg_path)])
            trim_steps.append(StreamCopyStep(description=f"Speed segment #{idx + 1} ({speed}x)", args=args, temp_file=seg_path))
            concat_entries.append(seg_path)
            continue

        has_start_trim = eff_in_ms > 50.0
        has_end_trim = src_dur_ms > 0 and abs(dur_ms - (src_dur_ms - raw_in_ms)) > 120.0

        if not has_start_trim and not has_end_trim and src_path.suffix.lower().lstrip(".") == fmt:
            concat_entries.append(src_path)
            continue

        seg_path = work_dir / f"seg_copy_{idx:04d}.{fmt}"
        args = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-ss",
            f"{eff_in_ms / 1000.0:.3f}",
            "-i",
            str(src_path),
            "-t",
            f"{dur_ms / 1000.0:.3f}",
            "-map",
            "0:v:0",
            "-map",
            "0:a:0?",
            "-c:v",
            "copy",
        ]
        if fmt == "webm":
            args.extend(["-c:a", "libopus", "-b:a", "160k"])
        else:
            args.extend(["-c:a", "aac", "-b:a", "192k", "-ar", str(sample_rate), "-ac", "2"])
        args.extend(["-avoid_negative_ts", "make_zero", str(seg_path)])
        trim_steps.append(StreamCopyStep(description=f"Trim clip #{idx + 1}", args=args, temp_file=seg_path))
        concat_entries.append(seg_path)

    def _escape_concat_path(p: Path) -> str:
        posix = p.resolve().as_posix().replace("'", "'\\''")
        return f"file '{posix}'"

    concat_content = "\n".join(_escape_concat_path(p) for p in concat_entries) + "\n"
    concat_list_path = work_dir / "concat_list.txt"

    concat_args = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_list_path),
        "-c",
        "copy",
    ]
    if fmt in ("mp4", "mov"):
        concat_args.extend(["-movflags", "+faststart"])
    concat_args.append(str(output_path))

    return StreamCopyPlan(
        trim_steps=trim_steps,
        concat_list_path=concat_list_path,
        concat_list_content=concat_content,
        concat_args=concat_args,
    )


def _build_video_encoder_args(
    output_cfg: dict[str, Any],
    target_w: int,
    target_h: int,
    runtime: RuntimeProfile,
    *,
    force_cpu: bool = False,
    gpu_index: int | None = None,
    max_bitrate_kbps: int | None = None,
) -> list[str]:
    fmt = str(output_cfg.get("format") or "mp4").lower()
    quality = max(12, min(40, int(output_cfg.get("quality") or 21)))
    bitrate = str(output_cfg.get("videoBitrate") or "8M")
    req_codec = str(output_cfg.get("videoCodec") or "auto").lower()
    runtime_pref = str(output_cfg.get("runtimePreference") or "auto").lower()

    if fmt == "webm":
        cpu_used = "5" if runtime.cpu_cores <= 2 else "3"
        return [
            "-c:v",
            "libvpx-vp9",
            "-crf",
            str(max(18, quality + 6)),
            "-b:v",
            "0",
            "-deadline",
            "good",
            "-cpu-used",
            cpu_used,
            "-row-mt",
            "1",
        ]

    want_gpu = (not force_cpu) and runtime.has_nvenc and runtime_pref != "cpu_only"
    max_dim = max(target_w, target_h)

    if want_gpu:
        # Choose best NVENC codec for runtime + resolution
        nvenc_codec = ""
        if req_codec in ("av1", "av1_nvenc") and runtime.av1_nvenc and fmt in ("mp4", "mkv"):
            nvenc_codec = "av1_nvenc"
        elif req_codec.startswith("h265") or req_codec.startswith("hevc"):
            if runtime.hevc_nvenc and max_dim <= 8192:
                nvenc_codec = "hevc_nvenc"
            elif runtime.h264_nvenc and max_dim <= 4096:
                nvenc_codec = "h264_nvenc"
        else:
            # auto or h264 requested
            if max_dim > 4096 and runtime.hevc_nvenc:
                nvenc_codec = "hevc_nvenc"
            elif runtime.h264_nvenc and max_dim <= 4096:
                nvenc_codec = "h264_nvenc"
            elif runtime.hevc_nvenc:
                nvenc_codec = "hevc_nvenc"

        if nvenc_codec:
            is_pro_gpu = runtime.tier in ("gpu_l4_pro", "gpu_ampere_pro")
            preset = "p5" if is_pro_gpu else "p4"
            args = ["-c:v", nvenc_codec, "-preset", preset, "-tune", "hq", "-rc", "vbr", "-cq", str(quality)]
            if gpu_index is not None:
                args.extend(["-gpu", str(gpu_index)])
            args.extend([
                "-b:v",
                bitrate,
                "-maxrate",
                _increase_bitrate(bitrate, 1.35),
                "-bufsize",
                _increase_bitrate(bitrate, 2.0),
                "-spatial-aq",
                "1",
                "-temporal-aq",
                "1",
            ])
            if is_pro_gpu:
                args.extend(["-rc-lookahead", "24", "-multipass", "fullres"])
            else:
                args.extend(["-rc-lookahead", "16"])
            if nvenc_codec == "hevc_nvenc" and fmt in ("mp4", "mov"):
                args.extend(["-tag:v", "hvc1"])
            return args

    # CPU Encoder Tuning (2-vCPU Standard vs 8-96 vCPU High-Core)
    if req_codec in ("av1",) and runtime.libsvtav1 and runtime.cpu_cores >= 8:
        return ["-c:v", "libsvtav1", "-preset", "8", "-crf", str(max(20, quality + 4))]

    use_x265 = (
        (req_codec.startswith("h265") or req_codec.startswith("hevc"))
        and runtime.libx265
        and runtime.cpu_cores >= 4  # Avoid libx265 crawl on 2-core Free Colab unless >=4 cores
    )
    if use_x265:
        preset_cpu = "fast" if runtime.cpu_cores >= 8 else "veryfast"
        args = ["-c:v", "libx265", "-preset", preset_cpu, "-crf", str(quality)]
        if fmt in ("mp4", "mov"):
            args.extend(["-tag:v", "hvc1"])
        return args

    if runtime.cpu_cores <= 2:
        cpu_preset = "veryfast"
    elif runtime.cpu_cores <= 4:
        cpu_preset = "veryfast"
    else:
        cpu_preset = "fast"

    cpu_args = ["-c:v", "libx264", "-preset", cpu_preset, "-crf", str(quality), "-threads", "0"]
    if max_bitrate_kbps and max_bitrate_kbps > 0:
        cap_kbps = max(250, int(round(max_bitrate_kbps * 1.15)))
        cpu_args.extend(["-maxrate", f"{cap_kbps}k", "-bufsize", f"{cap_kbps * 2}k"])
    return cpu_args


def _build_audio_encoder_args(output_cfg: dict[str, Any], sample_rate: int) -> list[str]:
    fmt = str(output_cfg.get("format") or "mp4").lower()
    abitrate = str(output_cfg.get("audioBitrate") or "192k")
    channels = max(1, min(8, int(output_cfg.get("audioChannels") or 2)))
    if fmt == "webm":
        return ["-c:a", "libopus", "-b:a", abitrate]
    return ["-c:a", "aac", "-b:a", abitrate, "-ac", str(channels), "-ar", str(sample_rate)]


def _scale_flag_for_runtime(runtime: RuntimeProfile, *, force_cpu: bool = False) -> str:
    if not force_cpu and runtime.has_nvenc:
        return "lanczos"
    if runtime.cpu_cores <= 2:
        return "bicubic"
    return "lanczos"


def build_ffmpeg_render_args(
    edit_spec: dict[str, Any],
    asset_paths: dict[str, Path],
    output_path: Path,
    runtime: RuntimeProfile,
    *,
    asset_offsets_ms: dict[str, float] | None = None,
    force_cpu: bool = False,
    allow_cuda_decode: bool = True,
    gpu_index: int | None = None,
    progress_pipe: bool = True,
) -> list[str]:
    canvas = edit_spec.get("canvas") or {}
    output_cfg = edit_spec.get("output") or {}

    target_w = _even_dim(output_cfg.get("width") or canvas.get("width") or 1920, 1920)
    target_h = _even_dim(output_cfg.get("height") or canvas.get("height") or 1080, 1080)
    req_fps = max(1, min(120, int(round(float(output_cfg.get("fps") or canvas.get("fps") or 30)))))
    sample_rate = max(8000, int(output_cfg.get("sampleRate") or canvas.get("sampleRate") or 48000))
    fmt = str(output_cfg.get("format") or "mp4").lower()

    visuals = sorted(
        list(edit_spec.get("visualClips") or []),
        key=lambda c: (int(c.get("layerOrder") or 0), float(c.get("startTime") or 0.0)),
    )
    audios = list(edit_spec.get("audioClips") or [])

    src_fps_candidates = [
        int(round(float(c["sourceFps"])))
        for c in visuals
        if c.get("sourceFps") and float(c["sourceFps"]) >= 1.0
    ]
    fps = min(req_fps, max(src_fps_candidates)) if src_fps_candidates else req_fps

    if not visuals and not audios:
        raise ValueError("Timeline has no audible or visual clips to render.")

    scale_alg = _scale_flag_for_runtime(runtime, force_cpu=force_cpu)
    use_hw_decode = (
        allow_cuda_decode
        and not force_cpu
        and runtime.cuda_hwaccel
        and runtime.has_nvenc
        and fmt != "webm"
    )

    args: list[str] = ["ffmpeg", "-y", "-hide_banner", "-v", "error"]
    if progress_pipe:
        args.extend(["-progress", "pipe:1", "-nostats"])

    # Limit filter graph threads on low-RAM 2-core VMs to avoid OOM on large timelines
    if runtime.cpu_cores <= 2:
        args.extend(["-filter_threads", "2", "-filter_complex_threads", "2"])

    if _is_sequential_single_track(visuals, audios):
        by_time = sorted(visuals, key=lambda c: float(c.get("startTime") or 0.0))
        badge_dir = output_path.parent / ".vbx_badge_cache"
        badge_inputs: dict[int, int] = {}
        next_input_idx = len(by_time)

        for i, clip in enumerate(by_time):
            in_path = _resolve_clip_local_path(clip, asset_paths)
            if use_hw_decode:
                if gpu_index is not None:
                    args.extend(["-hwaccel_device", str(gpu_index)])
                args.extend(["-hwaccel", "cuda"])
            args.extend(["-i", in_path])

        for i, clip in enumerate(by_time):
            speed = max(0.1, float(clip.get("speed") or 1.0))
            want_badge = abs(speed - 1.0) > 0.005 and bool(clip.get("speedBadge", speed > 1.005))
            if want_badge:
                badge_png = generate_speed_badge_png(speed, badge_dir, video_height=target_h)
                if badge_png is not None:
                    tl_dur_sec = max(0.05, float(clip.get("duration") or 0.0) / 1000.0)
                    args.extend(["-loop", "1", "-t", f"{tl_dur_sec:.3f}", "-i", str(badge_png)])
                    badge_inputs[i] = next_input_idx
                    next_input_idx += 1

        margin_x = max(14, int(round(24 * (target_h / 1080.0))))
        margin_y = max(14, int(round(22 * (target_h / 1080.0))))

        filter_parts: list[str] = []
        for i, clip in enumerate(by_time):
            speed = max(0.1, float(clip.get("speed") or 1.0))
            eff_in_sec = _effective_in_point_ms(clip, asset_offsets_ms) / 1000.0
            dur_ms = max(50.0, float(clip.get("duration") or 0.0))
            src_trim_dur = (dur_ms * speed) / 1000.0
            tl_dur_sec = dur_ms / 1000.0

            v_chain = [
                f"trim=start={eff_in_sec:.3f}:duration={src_trim_dur:.3f}",
                f"setpts={(1.0 / speed):.4f}*(PTS-STARTPTS)" if abs(speed - 1.0) > 0.005 else "setpts=PTS-STARTPTS",
            ]
            crop_f = _build_crop_filter(clip.get("crop"))
            if crop_f:
                v_chain.append(crop_f)
            v_chain.extend(_build_color_filters(clip.get("colorCorrection")))
            v_chain.extend([
                f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease:flags={scale_alg}",
                f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:black",
                "setsar=1",
                f"fps={fps}",
                "format=yuv420p",
            ])
            fade_in_sec = float(clip.get("fadeInMs") or 0.0) / 1000.0
            fade_out_sec = float(clip.get("fadeOutMs") or 0.0) / 1000.0
            if fade_in_sec > 0.02:
                v_chain.append(f"fade=t=in:st=0:d={fade_in_sec:.3f}")
            if fade_out_sec > 0.02 and tl_dur_sec > fade_out_sec:
                v_chain.append(f"fade=t=out:st={max(0.0, tl_dur_sec - fade_out_sec):.3f}:d={fade_out_sec:.3f}")
            if i in badge_inputs:
                b_idx = badge_inputs[i]
                b_fade = ["format=rgba", "fade=t=in:st=0:d=0.22:alpha=1"]
                if tl_dur_sec > 0.55:
                    b_fade.append(f"fade=t=out:st={max(0.0, tl_dur_sec - 0.22):.3f}:d=0.22:alpha=1")
                filter_parts.append(f"[{i}:v]{','.join(v_chain)}[v_pre{i}]")
                filter_parts.append(f"[{b_idx}:v]{','.join(b_fade)}[b_anim{i}]")
                filter_parts.append(
                    f"[v_pre{i}][b_anim{i}]overlay=x=W-w-{margin_x}:y={margin_y}:shortest=1:format=auto[v{i}]"
                )
            else:
                filter_parts.append(f"[{i}:v]{','.join(v_chain)}[v{i}]")

            has_audio = bool(clip.get("hasAudio", True))
            vol = float(clip.get("volume") if clip.get("volume") is not None else 1.0)
            if has_audio and not clip.get("muted") and vol > 0.001:
                a_chain = [
                    f"atrim=start={eff_in_sec:.3f}:duration={src_trim_dur:.3f}",
                    "asetpts=PTS-STARTPTS",
                    *_build_atempo_chain(speed),
                ]
                if abs(vol - 1.0) > 0.01:
                    a_chain.append(f"volume={vol:.3f}")
                if fade_in_sec > 0.02:
                    a_chain.append(f"afade=t=in:st=0:d={fade_in_sec:.3f}")
                if fade_out_sec > 0.02 and tl_dur_sec > fade_out_sec:
                    a_chain.append(f"afade=t=out:st={max(0.0, tl_dur_sec - fade_out_sec):.3f}:d={fade_out_sec:.3f}")
                a_chain.append(f"aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts=stereo")
                filter_parts.append(f"[{i}:a]{','.join(a_chain)}[a{i}]")
            else:
                filter_parts.append(
                    f"anullsrc=channel_layout=stereo:sample_rate={sample_rate},atrim=duration={tl_dur_sec:.3f},asetpts=PTS-STARTPTS[a{i}]"
                )

        concat_in = "".join(f"[v{i}][a{i}]" for i in range(len(by_time)))
        filter_parts.append(f"{concat_in}concat=n={len(by_time)}:v=1:a=1[outv][outa]")
        args.extend(["-filter_complex", ";".join(filter_parts), "-map", "[outv]", "-map", "[outa]"])
    else:
        total_dur_sec = compute_timeline_duration_ms(edit_spec) / 1000.0
        for clip in visuals:
            mtype = str(clip.get("mediaType") or "video")
            in_path = _resolve_clip_local_path(clip, asset_paths)
            dur_sec = max(0.05, float(clip.get("duration") or 0.0) / 1000.0)
            if mtype in ("image", "textPng"):
                args.extend(["-loop", "1", "-t", f"{dur_sec:.3f}", "-i", in_path])
            else:
                if use_hw_decode:
                    if gpu_index is not None:
                        args.extend(["-hwaccel_device", str(gpu_index)])
                    args.extend(["-hwaccel", "cuda"])
                args.extend(["-i", in_path])

        audio_offset = len(visuals)
        for ac in audios:
            args.extend(["-i", _resolve_clip_local_path(ac, asset_paths)])

        bg_color = str(canvas.get("backgroundColor") or "black").strip() or "black"
        filter_parts = [f"color=c={bg_color}:s={target_w}x{target_h}:r={fps}:d={total_dur_sec:.3f}[base0]"]
        prev_canvas = "base0"
        audio_mix_labels: list[str] = []

        for idx, clip in enumerate(visuals):
            mtype = str(clip.get("mediaType") or "video")
            speed = max(0.1, float(clip.get("speed") or 1.0))
            start_sec = max(0.0, float(clip.get("startTime") or 0.0) / 1000.0)
            dur_sec = max(0.05, float(clip.get("duration") or 0.0) / 1000.0)
            end_sec = start_sec + dur_sec
            eff_in_sec = _effective_in_point_ms(clip, asset_offsets_ms) / 1000.0
            src_trim_dur = (float(clip.get("duration") or 0.0) * speed) / 1000.0

            tr = clip.get("transform") if isinstance(clip.get("transform"), dict) else {}
            scale_x = max(0.05, float(tr.get("scaleX") if tr.get("scaleX") is not None else 1.0))
            scale_y = max(0.05, float(tr.get("scaleY") if tr.get("scaleY") is not None else 1.0))
            scaled_w = _even_dim(target_w * scale_x, target_w)
            scaled_h = _even_dim(target_h * scale_y, target_h)

            v_chain: list[str] = []
            if mtype in ("image", "textPng"):
                v_chain.extend([f"trim=duration={dur_sec:.3f}", "setpts=PTS-STARTPTS"])
            else:
                v_chain.extend([
                    f"trim=start={eff_in_sec:.3f}:duration={src_trim_dur:.3f}",
                    f"setpts={(1.0 / speed):.4f}*(PTS-STARTPTS)" if abs(speed - 1.0) > 0.005 else "setpts=PTS-STARTPTS",
                ])

            crop_f = _build_crop_filter(clip.get("crop"))
            if crop_f:
                v_chain.append(crop_f)
            v_chain.extend(_build_color_filters(clip.get("colorCorrection")))

            if mtype == "textPng":
                v_chain.extend([f"scale={scaled_w}:{scaled_h}:flags={scale_alg}", "format=rgba"])
            else:
                v_chain.extend([
                    f"scale={scaled_w}:{scaled_h}:force_original_aspect_ratio=decrease:flags={scale_alg}",
                    "format=rgba",
                ])

            rot = float(tr.get("rotation") or 0.0)
            if abs(rot) > 0.2:
                rad = (rot * math.pi) / 180.0
                v_chain.append(f"rotate={rad:.4f}:c=none:ow=rotw({rad:.4f}):oh=roth({rad:.4f})")

            opacity = max(0.0, min(1.0, float(tr.get("opacity") if tr.get("opacity") is not None else 1.0)))
            if opacity < 0.995:
                v_chain.append(f"colorchannelmixer=aa={opacity:.3f}")

            fade_in_sec = float(clip.get("fadeInMs") or 0.0) / 1000.0
            fade_out_sec = float(clip.get("fadeOutMs") or 0.0) / 1000.0
            if fade_in_sec > 0.02:
                v_chain.append(f"fade=t=in:st=0:d={fade_in_sec:.3f}:alpha=1")
            if fade_out_sec > 0.02 and dur_sec > fade_out_sec:
                v_chain.append(f"fade=t=out:st={max(0.0, dur_sec - fade_out_sec):.3f}:d={fade_out_sec:.3f}:alpha=1")

            v_chain.append(f"setpts=PTS+{start_sec:.3f}/TB")

            layer_lbl = f"vl{idx}"
            next_canvas = f"base{idx + 1}"
            filter_parts.append(f"[{idx}:v]{','.join(v_chain)}[{layer_lbl}]")

            off_x = int(round(float(tr.get("x") or 0.0)))
            off_y = int(round(float(tr.get("y") or 0.0)))
            filter_parts.append(
                f"[{prev_canvas}][{layer_lbl}]overlay=x='(W-w)/2+{off_x}':y='(H-h)/2+{off_y}':eof_action=pass:enable='between(t,{start_sec:.3f},{end_sec:.3f})'[{next_canvas}]"
            )
            prev_canvas = next_canvas

            has_audio = bool(clip.get("hasAudio", True))
            vol = float(clip.get("volume") if clip.get("volume") is not None else 1.0)
            if mtype == "video" and has_audio and not clip.get("muted") and vol > 0.001:
                delay_ms = max(0, int(round(float(clip.get("startTime") or 0.0))))
                a_chain = [
                    f"atrim=start={eff_in_sec:.3f}:duration={src_trim_dur:.3f}",
                    "asetpts=PTS-STARTPTS",
                    *_build_atempo_chain(speed),
                ]
                if abs(vol - 1.0) > 0.01:
                    a_chain.append(f"volume={vol:.3f}")
                if fade_in_sec > 0.02:
                    a_chain.append(f"afade=t=in:st=0:d={fade_in_sec:.3f}")
                if fade_out_sec > 0.02 and dur_sec > fade_out_sec:
                    a_chain.append(f"afade=t=out:st={max(0.0, dur_sec - fade_out_sec):.3f}:d={fade_out_sec:.3f}")
                if delay_ms > 0:
                    a_chain.append(f"adelay={delay_ms}|{delay_ms}")
                a_chain.append(f"aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts=stereo")
                a_lbl = f"va{idx}"
                filter_parts.append(f"[{idx}:a]{','.join(a_chain)}[{a_lbl}]")
                audio_mix_labels.append(f"[{a_lbl}]")

        for idx, ac in enumerate(audios):
            in_idx = audio_offset + idx
            speed = max(0.1, float(ac.get("speed") or 1.0))
            eff_in_sec = _effective_in_point_ms(ac, asset_offsets_ms) / 1000.0
            dur_ms = max(50.0, float(ac.get("duration") or 0.0))
            src_trim_dur = (dur_ms * speed) / 1000.0
            dur_sec = dur_ms / 1000.0
            delay_ms = max(0, int(round(float(ac.get("startTime") or 0.0))))
            fade_in_sec = float(ac.get("fadeInMs") or 0.0) / 1000.0
            fade_out_sec = float(ac.get("fadeOutMs") or 0.0) / 1000.0
            vol = float(ac.get("volume") if ac.get("volume") is not None else 1.0)

            a_chain = [
                f"atrim=start={eff_in_sec:.3f}:duration={src_trim_dur:.3f}",
                "asetpts=PTS-STARTPTS",
                *_build_atempo_chain(speed),
            ]
            if abs(vol - 1.0) > 0.01:
                a_chain.append(f"volume={vol:.3f}")
            if fade_in_sec > 0.02:
                a_chain.append(f"afade=t=in:st=0:d={fade_in_sec:.3f}")
            if fade_out_sec > 0.02 and dur_sec > fade_out_sec:
                a_chain.append(f"afade=t=out:st={max(0.0, dur_sec - fade_out_sec):.3f}:d={fade_out_sec:.3f}")
            if delay_ms > 0:
                a_chain.append(f"adelay={delay_ms}|{delay_ms}")
            a_chain.append(f"aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts=stereo")
            a_lbl = f"ta{idx}"
            filter_parts.append(f"[{in_idx}:a]{','.join(a_chain)}[{a_lbl}]")
            audio_mix_labels.append(f"[{a_lbl}]")

        badge_dir = output_path.parent / ".vbx_badge_cache"
        badge_margin_x = max(14, int(round(24 * (target_h / 1080.0))))
        badge_margin_y = max(14, int(round(22 * (target_h / 1080.0))))
        next_badge_input_idx = audio_offset + len(audios)
        for idx, clip in enumerate(visuals):
            mtype = str(clip.get("mediaType") or "video")
            if mtype != "video":
                continue
            speed = max(0.1, float(clip.get("speed") or 1.0))
            want_badge = abs(speed - 1.0) > 0.005 and bool(clip.get("speedBadge", speed > 1.005))
            if not want_badge:
                continue
            badge_png = generate_speed_badge_png(speed, badge_dir, video_height=target_h)
            if badge_png is None:
                continue
            start_sec = max(0.0, float(clip.get("startTime") or 0.0) / 1000.0)
            dur_sec = max(0.05, float(clip.get("duration") or 0.0) / 1000.0)
            end_sec = start_sec + dur_sec
            args.extend(["-loop", "1", "-t", f"{dur_sec:.3f}", "-i", str(badge_png)])
            b_fade = ["format=rgba", "fade=t=in:st=0:d=0.22:alpha=1"]
            if dur_sec > 0.55:
                b_fade.append(f"fade=t=out:st={max(0.0, dur_sec - 0.22):.3f}:d=0.22:alpha=1")
            b_fade.append(f"setpts=PTS+{start_sec:.3f}/TB")
            b_lbl = f"b_anim_{idx}"
            filter_parts.append(f"[{next_badge_input_idx}:v]{','.join(b_fade)}[{b_lbl}]")
            next_canvas = f"base_sb_{idx}"
            filter_parts.append(
                f"[{prev_canvas}][{b_lbl}]overlay=x=W-w-{badge_margin_x}:y={badge_margin_y}:eof_action=pass:enable='between(t,{start_sec:.3f},{end_sec:.3f})'[{next_canvas}]"
            )
            prev_canvas = next_canvas
            next_badge_input_idx += 1

        filter_parts.append(f"[{prev_canvas}]format=yuv420p[outv]")
        filter_parts.append(
            f"anullsrc=channel_layout=stereo:sample_rate={sample_rate},atrim=duration={total_dur_sec:.3f},asetpts=PTS-STARTPTS[abed]"
        )
        if audio_mix_labels:
            total_in = len(audio_mix_labels) + 1
            filter_parts.append(
                f"[abed]{''.join(audio_mix_labels)}amix=inputs={total_in}:duration=first:dropout_transition=0:normalize=0[outa]"
            )
        else:
            filter_parts.append("[abed]acopy[outa]")

        args.extend(["-filter_complex", ";".join(filter_parts), "-map", "[outv]", "-map", "[outa]"])

    effective_out_cfg = dict(output_cfg)
    max_src_kbps: int | None = None
    if str(output_cfg.get("preset") or "original").lower() in ("original", "auto"):
        src_kbps_list: list[int] = []
        for vc in visuals:
            if str(vc.get("mediaType") or "video") != "video":
                continue
            sb = vc.get("sourceBitrate")
            if sb and float(sb) > 0:
                src_kbps_list.append(max(150, int(round(float(sb) / 1000.0))))
            else:
                try:
                    p = Path(_resolve_clip_local_path(vc, asset_paths))
                    pk = _probe_source_video_bitrate_kbps(p)
                    if pk:
                        src_kbps_list.append(pk)
                except Exception:
                    pass
        if src_kbps_list:
            max_src_kbps = max(src_kbps_list)
            cap_kbps = max(250, int(round(max_src_kbps * 1.15)))
            effective_out_cfg["videoBitrate"] = f"{cap_kbps}k"
            effective_out_cfg["quality"] = max(23, int(effective_out_cfg.get("quality") or 23))

    args.extend(
        _build_video_encoder_args(
            effective_out_cfg,
            target_w,
            target_h,
            runtime,
            force_cpu=force_cpu,
            gpu_index=gpu_index,
            max_bitrate_kbps=max_src_kbps,
        )
    )
    args.extend(["-r", str(fps), "-pix_fmt", "yuv420p"])
    args.extend(_build_audio_encoder_args(output_cfg, sample_rate))
    if fmt in ("mp4", "mov"):
        args.extend(["-movflags", "+faststart"])
    args.append(str(output_path))
    return args


def slice_edit_spec_window(edit_spec: dict[str, Any], window_start_ms: float, window_end_ms: float) -> dict[str, Any]:
    """
    Slice `edit_spec` to `[window_start_ms, window_end_ms]` for multi-GPU (2x T4) or High-Core CPU chunked rendering.
    """
    win_dur = max(100.0, window_end_ms - window_start_ms)
    sliced = copy.deepcopy(edit_spec)
    sliced.setdefault("canvas", {})["exportDurationMs"] = win_dur
    sliced["exportDurationMs"] = win_dur

    def _slice_clip_list(clips: list[dict[str, Any]], is_visual: bool) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for c in clips:
            c_start = float(c.get("startTime") or 0.0)
            c_dur = float(c.get("duration") or 0.0)
            c_end = c_start + c_dur
            if c_end <= window_start_ms or c_start >= window_end_ms:
                continue
            ov_start = max(window_start_ms, c_start)
            ov_end = min(window_end_ms, c_end)
            left_cut = ov_start - c_start
            speed = float(c.get("speed") or 1.0)
            mtype = str(c.get("mediaType") or "video") if is_visual else "audio"

            new_c = copy.deepcopy(c)
            new_c["startTime"] = ov_start - window_start_ms
            new_c["duration"] = ov_end - ov_start
            if mtype not in ("image", "textPng"):
                new_c["inPoint"] = float(c.get("inPoint") or 0.0) + left_cut * speed
            if left_cut > 1.0:
                new_c["fadeInMs"] = 0.0
            if (c_end - ov_end) > 1.0:
                new_c["fadeOutMs"] = 0.0
            out.append(new_c)
        return out

    sliced["visualClips"] = _slice_clip_list(list(edit_spec.get("visualClips") or []), is_visual=True)
    sliced["audioClips"] = _slice_clip_list(list(edit_spec.get("audioClips") or []), is_visual=False)
    return sliced
