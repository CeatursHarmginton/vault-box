from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _resolution_tier_label(w: int, h: int) -> str:
    long_edge = max(int(w or 0), int(h or 0))
    short_edge = min(int(w or 0), int(h or 0))
    if long_edge >= 3800 or short_edge >= 2100:
        return "4K"
    if short_edge >= 1400:
        return "1440p"
    if short_edge >= 1000:
        return "1080p"
    if short_edge >= 700:
        return "720p"
    if short_edge >= 460:
        return "480p"
    return "SD"


def _probe_ffprobe(video_path: Path) -> dict[str, Any] | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,duration,bit_rate",
        "-show_entries",
        "format=duration,bit_rate",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        if res.returncode != 0:
            return None
        data = json.loads(res.stdout or "{}")
    except Exception:
        return None

    streams = data.get("streams") or []
    v_stream = next((s for s in streams if str(s.get("codec_type") or "") == "video"), None)
    if v_stream is None and streams:
        first = streams[0]
        if first.get("width") and first.get("height"):
            v_stream = first
    if not v_stream:
        return None

    has_audio = any(str(s.get("codec_type") or "") == "audio" for s in streams)
    fmt = data.get("format") or {}
    try:
        dur_s = float(v_stream.get("duration") or fmt.get("duration") or 0.0)
    except Exception:
        dur_s = 0.0
    w = int(v_stream.get("width") or 0)
    h = int(v_stream.get("height") or 0)
    codec = str(v_stream.get("codec_name") or "").lower()
    raw_fps = str(v_stream.get("r_frame_rate") or "0/1")
    fps_val = 0.0
    try:
        if "/" in raw_fps:
            num, den = raw_fps.split("/", 1)
            fps_val = round(float(num) / max(1.0, float(den)), 2)
        else:
            fps_val = round(float(raw_fps), 2)
    except Exception:
        fps_val = 0.0

    br_raw = v_stream.get("bit_rate") or fmt.get("bit_rate") or 0
    try:
        br_kbps = int(round(int(br_raw) / 1000.0))
    except Exception:
        br_kbps = 0

    return {
        "durationMs": int(round(max(0.0, dur_s) * 1000.0)),
        "width": w,
        "height": h,
        "fps": fps_val,
        "codec": codec,
        "bitRateKbps": br_kbps,
        "hasAudio": has_audio,
    }


def _sample_sharpness_and_light(video_path: Path, sample_count: int = 6) -> dict[str, Any]:
    try:
        import cv2  # type: ignore
        import numpy as np
    except Exception:
        return {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}
    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        laps: list[float] = []
        brights: list[float] = []

        if total_frames > 2:
            indices = sorted({max(0, min(total_frames - 1, int(total_frames * r))) for r in (0.12, 0.28, 0.45, 0.62, 0.78, 0.9)})
            for f_idx in indices[:sample_count]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    continue
                if w <= 0 or h <= 0:
                    h, w = frame.shape[:2]
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if max(gray.shape[:2]) > 480:
                    scale = 480.0 / float(max(gray.shape[:2]))
                    gray = cv2.resize(
                        gray,
                        (max(16, int(gray.shape[1] * scale)), max(16, int(gray.shape[0] * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                laps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
                brights.append(float(np.mean(gray)) / 255.0)
        else:
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                if w <= 0 or h <= 0:
                    h, w = frame.shape[:2]
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                laps.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
                brights.append(float(np.mean(gray)) / 255.0)

        out: dict[str, Any] = {}
        if w > 0 and h > 0:
            out["width"] = w
            out["height"] = h
        if fps > 0.5 and total_frames > 0:
            out["durationMs"] = int(round((total_frames / fps) * 1000.0))
        if fps > 0.5:
            out["fps"] = round(fps, 2)
        if laps:
            avg_lap = sum(laps) / len(laps)
            out["sharpnessScore"] = round(min(10.0, max(1.0, avg_lap / 28.0)), 1)
            out["sharpnessLabel"] = "Sắc nét" if avg_lap >= 95.0 else ("Khá nét" if avg_lap >= 40.0 else "Hơi mờ")
        if brights:
            avg_bright = sum(brights) / len(brights)
            out["lightingScore"] = round(min(10.0, max(1.0, (1.0 - abs(avg_bright - 0.48) * 1.4) * 10.0)), 1)
            out["lightingLabel"] = "Sáng rõ" if avg_bright >= 0.24 else ("Trung bình" if avg_bright >= 0.13 else "Thiếu sáng")
        return out
    except Exception:
        return {}
    finally:
        cap.release()


def probe_output_video_meta(video_path: Path | str) -> dict[str, Any]:
    """Extract lightweight stream metadata (and fast sharpness sample) for an output video."""
    p = Path(video_path)
    if not p.is_file():
        return {}
    try:
        file_size = int(p.stat().st_size)
    except OSError:
        file_size = 0

    meta = _probe_ffprobe(p) or {}
    cv_meta = _sample_sharpness_and_light(p)

    w = int(meta.get("width") or cv_meta.get("width") or 0)
    h = int(meta.get("height") or cv_meta.get("height") or 0)
    dur_ms = int(meta.get("durationMs") or cv_meta.get("durationMs") or 0)
    fps_val = float(meta.get("fps") or cv_meta.get("fps") or 0.0)
    br_kbps = int(meta.get("bitRateKbps") or 0)
    if br_kbps <= 0 and dur_ms > 0 and file_size > 0:
        br_kbps = int(round((file_size * 8.0) / (dur_ms / 1000.0) / 1000.0))

    out: dict[str, Any] = {
        "fileSize": file_size,
    }
    if dur_ms > 0:
        out["durationMs"] = dur_ms
    if w > 0 and h > 0:
        out["width"] = w
        out["height"] = h
        out["resolutionLabel"] = _resolution_tier_label(w, h)
        out["orientation"] = "portrait" if h > w else "landscape"
    if fps_val > 0:
        out["fps"] = fps_val
    if meta.get("codec"):
        out["codec"] = str(meta["codec"])
    if br_kbps > 0:
        out["bitRateKbps"] = br_kbps
    if "hasAudio" in meta:
        out["hasAudio"] = bool(meta["hasAudio"])
    if "sharpnessScore" in cv_meta:
        out["sharpnessScore"] = cv_meta["sharpnessScore"]
        out["sharpnessLabel"] = cv_meta["sharpnessLabel"]
    if "lightingScore" in cv_meta:
        out["lightingScore"] = cv_meta["lightingScore"]
        out["lightingLabel"] = cv_meta["lightingLabel"]
    return out
