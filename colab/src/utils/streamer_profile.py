from __future__ import annotations

import json
import logging
import re
import shutil
import time
from pathlib import Path
from typing import Any, Callable

from ..config import BASE_DIR

logger = logging.getLogger(__name__)

PROFILE_MANIFEST_NAME = "manifest.json"
PROFILE_COLOR_NAME = "color_profile.json"
PROFILE_EMBEDDINGS_NAME = "face_embeddings.npy"
PROFILE_FACE_BANK_DIR = "face_bank"
PROFILE_LORA_NAME = "adapter.safetensors"


def get_streamer_profiles_dir(custom_dir: Path | str | None = None) -> Path:
    """Resolve the persistent directory for Streamer Reference Profiles.

    Prefers Google Drive persistence on Colab when MyDrive is mounted so profiles
    survive Colab runtime resets, otherwise falls back to BASE_DIR/streamer_profiles.
    """
    if custom_dir is not None:
        p = Path(custom_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    drive_root = Path("/content/drive/MyDrive")
    if drive_root.is_dir():
        p = drive_root / "VaultBox_StreamerProfiles"
        p.mkdir(parents=True, exist_ok=True)
        return p

    p = BASE_DIR / "streamer_profiles"
    p.mkdir(parents=True, exist_ok=True)
    return p


def sanitize_profile_id(raw_name: str) -> str:
    """Normalize a human-readable streamer/setup name into a safe filesystem ID."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(raw_name or "").strip()).strip("_").lower()
    if not cleaned:
        cleaned = f"streamer_{int(time.time())}"
    return cleaned[:64]


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def list_streamer_profiles(profiles_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Return metadata manifests for all saved Streamer Profiles, newest first."""
    root = get_streamer_profiles_dir(profiles_dir)
    items: list[dict[str, Any]] = []
    if not root.is_dir():
        return items

    for entry in root.iterdir():
        if not entry.is_dir():
            continue
        manifest = _read_json(entry / PROFILE_MANIFEST_NAME)
        if not manifest:
            continue
        face_bank_dir = entry / PROFILE_FACE_BANK_DIR
        face_count = len(list(face_bank_dir.glob("*.png"))) if face_bank_dir.is_dir() else 0
        manifest.setdefault("profile_id", entry.name)
        manifest.setdefault("name", entry.name)
        manifest["face_bank_count"] = face_count
        manifest["has_color_profile"] = (entry / PROFILE_COLOR_NAME).is_file()
        manifest["has_embeddings"] = (entry / PROFILE_EMBEDDINGS_NAME).is_file()
        manifest["has_lora_adapter"] = (entry / PROFILE_LORA_NAME).is_file()
        items.append(manifest)

    items.sort(key=lambda m: float(m.get("updated_at") or m.get("created_at") or 0.0), reverse=True)
    return items


def get_streamer_profile(profile_id: str, profiles_dir: Path | str | None = None) -> dict[str, Any] | None:
    """Fetch a single Streamer Profile manifest + color summary by ID."""
    pid = sanitize_profile_id(profile_id)
    root = get_streamer_profiles_dir(profiles_dir)
    pdir = root / pid
    manifest = _read_json(pdir / PROFILE_MANIFEST_NAME)
    if not manifest:
        return None
    face_bank_dir = pdir / PROFILE_FACE_BANK_DIR
    face_count = len(list(face_bank_dir.glob("*.png"))) if face_bank_dir.is_dir() else 0
    manifest.setdefault("profile_id", pid)
    manifest["face_bank_count"] = face_count
    manifest["has_color_profile"] = (pdir / PROFILE_COLOR_NAME).is_file()
    manifest["has_embeddings"] = (pdir / PROFILE_EMBEDDINGS_NAME).is_file()
    manifest["has_lora_adapter"] = (pdir / PROFILE_LORA_NAME).is_file()
    color_data = _read_json(pdir / PROFILE_COLOR_NAME)
    if color_data:
        manifest["color_profile"] = color_data
    return manifest


def delete_streamer_profile(profile_id: str, profiles_dir: Path | str | None = None) -> bool:
    """Delete a saved Streamer Profile directory."""
    pid = sanitize_profile_id(profile_id)
    root = get_streamer_profiles_dir(profiles_dir)
    pdir = root / pid
    if not pdir.is_dir():
        return False
    shutil.rmtree(pdir, ignore_errors=True)
    return True


def update_streamer_profile_manifest(
    profile_id: str,
    updates: dict[str, Any],
    profiles_dir: Path | str | None = None,
) -> dict[str, Any] | None:
    """Update fields in an existing Streamer Profile manifest.json."""
    pid = sanitize_profile_id(profile_id)
    root = get_streamer_profiles_dir(profiles_dir)
    manifest_path = root / pid / PROFILE_MANIFEST_NAME
    manifest = _read_json(manifest_path)
    if not manifest:
        return None
    manifest.update(updates)
    manifest["updated_at"] = time.time()
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def pack_streamer_profile_zip(
    profile_id: str,
    out_zip_path: Path | str,
    profiles_dir: Path | str | None = None,
) -> Path:
    """Archive a Streamer Profile directory into a single portable .zip bundle for VAULTDATA/DrivePool."""
    import zipfile

    pid = sanitize_profile_id(profile_id)
    root = get_streamer_profiles_dir(profiles_dir)
    pdir = root / pid
    if not pdir.is_dir():
        raise FileNotFoundError(f"Streamer profile '{pid}' not found at {pdir}")
    out_path = Path(out_zip_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(pdir.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(pdir).as_posix()
                zf.write(file_path, arcname=arcname)
    return out_path


def unpack_streamer_profile_zip(
    zip_path: Path | str,
    profile_id: str | None = None,
    profiles_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Restore a Streamer Profile .zip bundle from VAULTDATA/DrivePool into local cache."""
    import zipfile

    zp = Path(zip_path)
    if not zp.is_file():
        raise FileNotFoundError(f"Profile bundle not found: {zp}")

    with zipfile.ZipFile(zp, "r") as zf:
        manifest_bytes = zf.read(PROFILE_MANIFEST_NAME)
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        pid = sanitize_profile_id(profile_id or manifest.get("profile_id") or zp.stem.split("__")[0])
        root = get_streamer_profiles_dir(profiles_dir)
        pdir = root / pid
        pdir.mkdir(parents=True, exist_ok=True)
        for member in zf.infolist():
            if member.is_dir():
                continue
            rel = Path(member.filename)
            if rel.is_absolute() or ".." in rel.parts:
                continue
            dest = pdir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(zf.read(member.filename))
        manifest["profile_id"] = pid
        (pdir / PROFILE_MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return manifest


def _compute_laplacian_sharpness(rgb_u8: Any) -> float:
    """Estimate frame sharpness via 2D discrete Laplacian variance (pure numpy)."""
    import numpy as np

    arr = np.asarray(rgb_u8, dtype=np.float32)
    if arr.ndim == 3:
        gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    else:
        gray = arr
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def _sample_video_frames(
    video_path: Path,
    max_samples: int = 24,
) -> list[Any]:
    """Sample evenly spaced RGB uint8 frames from a video using OpenCV or ffmpeg."""
    import numpy as np

    frames: list[Any] = []
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total > 0:
                step = max(1, total // max(1, max_samples))
                indices = list(range(0, total, step))[:max_samples]
                for idx in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, bgr = cap.read()
                    if ok and bgr is not None:
                        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            else:
                while len(frames) < max_samples:
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break
                    frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            cap.release()
            if frames:
                return frames
    except Exception:
        pass

    # Fallback: read single/sparse frames via Pillow if image-like or ffmpeg raw pipe
    try:
        from PIL import Image

        with Image.open(video_path) as im:
            frames.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
            return frames
    except Exception:
        pass

    return frames


def _format_ffmpeg_headers(headers: dict[str, str] | None) -> str:
    if not headers:
        return ""
    lines = []
    for k, v in headers.items():
        clean_k = str(k or "").replace("\r", "").replace("\n", "").strip()
        clean_v = str(v or "").replace("\r", "").replace("\n", "").strip()
        if clean_k and clean_v:
            lines.append(f"{clean_k}: {clean_v}")
    return ("\r\n".join(lines) + "\r\n") if lines else ""


def sample_remote_stream_frames(
    stream_url: str,
    *,
    headers: dict[str, str] | None = None,
    max_samples: int = 48,
    timeout_sec: int = 20,
    log_fn: Callable[[str], None] | None = None,
) -> list[Any]:
    """Sample evenly spaced RGB frames from a remote HTTP video via ffmpeg fast range-seek.

    Avoids downloading multi-GB VODs to local disk. Returns [] if the remote source
    cannot be probed or seeked so callers can fall back to regular download.
    """
    import concurrent.futures
    import io
    import subprocess
    import numpy as np
    from PIL import Image

    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if not ffprobe or not ffmpeg or not stream_url:
        return []

    hdr_str = _format_ffmpeg_headers(headers)
    probe_cmd = [ffprobe, "-v", "error"]
    if hdr_str:
        probe_cmd.extend(["-headers", hdr_str])
    probe_cmd.extend([
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        stream_url,
    ])
    try:
        res = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=timeout_sec)
        dur = float((res.stdout or "0").strip().splitlines()[0]) if res.returncode == 0 else 0.0
    except Exception:
        dur = 0.0

    if dur <= 1.0:
        return []

    n = max(1, int(max_samples))
    start_t = dur * 0.05
    end_t = dur * 0.95
    if n == 1:
        timestamps = [dur * 0.5]
    else:
        step = (end_t - start_t) / (n - 1)
        timestamps = [start_t + i * step for i in range(n)]

    def _grab_at(ts: float) -> Any | None:
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
        if hdr_str:
            cmd.extend(["-headers", hdr_str])
        cmd.extend([
            "-ss", f"{ts:.3f}",
            "-i", stream_url,
            "-frames:v", "1",
            "-f", "image2pipe",
            "-vcodec", "png",
            "pipe:1",
        ])
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout_sec)
            if proc.returncode != 0 or not proc.stdout:
                return None
            with Image.open(io.BytesIO(proc.stdout)) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8)
        except Exception:
            return None

    frames: list[Any] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for fr in pool.map(_grab_at, timestamps):
            if fr is not None:
                frames.append(fr)

    if log_fn and frames:
        log_fn(f"[Profile] Remote-seek sampled {len(frames)}/{n} frames (duration={dur/60:.1f}m, 0 GB downloaded)")
    return frames


def select_angle_balanced_faces(
    face_candidates: list[dict[str, Any]],
    max_face_bank: int = 48,
) -> list[dict[str, Any]]:
    """Select sharpest faces balanced evenly across center, left, and right head angles."""
    if max_face_bank <= 0 or not face_candidates:
        return []

    buckets: dict[str, list[dict[str, Any]]] = {"center": [], "left": [], "right": []}
    for fc in face_candidates:
        b = str(fc.get("bucket") or "center")
        if b not in buckets:
            b = "center"
        buckets[b].append(fc)

    for b_list in buckets.values():
        b_list.sort(key=lambda item: float(item.get("sharpness") or 0.0), reverse=True)

    quota = max(1, max_face_bank // 3)
    selected: list[dict[str, Any]] = []
    selected_ids: set[int] = set()

    for b_key in ("center", "left", "right"):
        for fc in buckets[b_key][:quota]:
            if len(selected) >= max_face_bank:
                break
            selected.append(fc)
            selected_ids.add(id(fc))

    if len(selected) < max_face_bank:
        leftover = [fc for fc in face_candidates if id(fc) not in selected_ids]
        leftover.sort(key=lambda item: float(item.get("sharpness") or 0.0), reverse=True)
        selected.extend(leftover[: max_face_bank - len(selected)])

    return selected


def _fallback_face_embedding(face_rgb_u8: Any) -> Any:
    """Deterministic lightweight face descriptor when InsightFace is unavailable."""
    import numpy as np
    from PIL import Image

    im = Image.fromarray(face_rgb_u8).resize((32, 32), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    # Combine downsampled spatial luminance + coarse RGB grid -> 128-d L2-normalized vector
    gray = (0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]).reshape(8, 4, 8, 4).mean(axis=(1, 3))
    rgb_pool = arr.reshape(4, 8, 4, 8, 3).mean(axis=(1, 3)).reshape(-1)  # 48 dims
    vec = np.concatenate([gray.reshape(-1), rgb_pool, np.zeros(128 - 64 - 48, dtype=np.float32)])
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-6)


def _detect_faces_and_embeddings(
    rgb_u8: Any,
    insight_app: Any = None,
) -> list[dict[str, Any]]:
    """Detect faces in an RGB uint8 frame and return bbox, embedding, and angle bucket."""
    import numpy as np

    h, w = rgb_u8.shape[:2]
    results: list[dict[str, Any]] = []

    if insight_app is not None:
        try:
            bgr = rgb_u8[..., ::-1]
            faces = insight_app.get(bgr)
            for f in faces or []:
                bbox = [int(round(v)) for v in f.bbox[:4]]
                x1, y1, x2, y2 = max(0, bbox[0]), max(0, bbox[1]), min(w, bbox[2]), min(h, bbox[3])
                if x2 - x1 < 24 or y2 - y1 < 24:
                    continue
                emb = getattr(f, "normed_embedding", None)
                if emb is None:
                    raw_emb = getattr(f, "embedding", None)
                    if raw_emb is not None:
                        emb = raw_emb / max(float(np.linalg.norm(raw_emb)), 1e-6)
                if emb is None:
                    emb = _fallback_face_embedding(rgb_u8[y1:y2, x1:x2])
                pose = getattr(f, "pose", None)
                yaw = float(pose[1]) if pose is not None and len(pose) >= 2 else 0.0
                bucket = "left" if yaw < -12.0 else ("right" if yaw > 12.0 else "center")
                results.append(
                    {
                        "bbox": (x1, y1, x2, y2),
                        "embedding": np.asarray(emb, dtype=np.float32),
                        "bucket": bucket,
                        "yaw": yaw,
                    }
                )
            return results
        except Exception:
            pass

    # OpenCV Haar Cascade fallback (works on CPU without extra model downloads)
    try:
        import cv2  # type: ignore

        gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
        cascade_path = getattr(cv2.data, "haarcascades", "") + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        if not cascade.empty():
            rects = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40))
            for (x, y, fw, fh) in rects:
                x1, y1 = max(0, int(x)), max(0, int(y))
                x2, y2 = min(w, int(x + fw)), min(h, int(y + fh))
                crop = rgb_u8[y1:y2, x1:x2]
                results.append(
                    {
                        "bbox": (x1, y1, x2, y2),
                        "embedding": _fallback_face_embedding(crop),
                        "bucket": "center",
                        "yaw": 0.0,
                    }
                )
    except Exception:
        pass

    return results


def create_empty_streamer_profile(
    profile_name: str,
    *,
    note: str = "",
    profile_id: str | None = None,
    profiles_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Create an empty Streamer Profile manifest so users can incrementally add reference clips."""
    clean_name = str(profile_name or "").strip()
    if not clean_name:
        raise ValueError("profile_name is required")
    pid = sanitize_profile_id(profile_id or clean_name)
    root = get_streamer_profiles_dir(profiles_dir)
    pdir = root / pid
    face_bank_dir = pdir / PROFILE_FACE_BANK_DIR
    pdir.mkdir(parents=True, exist_ok=True)
    face_bank_dir.mkdir(parents=True, exist_ok=True)

    existing = _read_json(pdir / PROFILE_MANIFEST_NAME)
    if existing:
        if note and not existing.get("note"):
            existing["note"] = str(note).strip()
            existing["updated_at"] = time.time()
            (pdir / PROFILE_MANIFEST_NAME).write_text(
                json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        return existing

    now_ts = time.time()
    manifest = {
        "profile_id": pid,
        "name": clean_name,
        "note": str(note or "").strip(),
        "created_at": now_ts,
        "updated_at": now_ts,
        "source_videos": [],
        "sampled_frames": 0,
        "kept_sharp_frames": 0,
        "face_bank_count": 0,
        "face_angles": {"center": 0, "left": 0, "right": 0},
        "embedding_backend": "none",
        "avg_sharpness": 0.0,
        "has_color_profile": False,
        "has_embeddings": False,
        "has_lora_adapter": False,
    }
    (pdir / PROFILE_MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def build_streamer_profile_from_videos(
    profile_name: str,
    video_paths: list[Path | str],
    *,
    profile_id: str | None = None,
    profiles_dir: Path | str | None = None,
    max_samples_per_video: int = 48,
    min_sharpness: float = 25.0,
    max_face_bank: int = 48,
    append: bool = True,
    pre_sampled_items: list[tuple[str, list[Any]]] | None = None,
    log_fn: Callable[[str], None] | None = None,
    progress_fn: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Phase 1: Build or incrementally append to a Streamer Reference Profile."""
    import numpy as np
    from PIL import Image

    log = log_fn or (lambda msg: logger.info("%s", msg))
    pid = sanitize_profile_id(profile_id or profile_name)
    root = get_streamer_profiles_dir(profiles_dir)
    pdir = root / pid
    face_bank_dir = pdir / PROFILE_FACE_BANK_DIR
    pdir.mkdir(parents=True, exist_ok=True)
    face_bank_dir.mkdir(parents=True, exist_ok=True)

    existing_manifest = _read_json(pdir / PROFILE_MANIFEST_NAME) or {}
    existing_color = _read_json(pdir / PROFILE_COLOR_NAME) if append else None
    existing_embs = None
    if append and (pdir / PROFILE_EMBEDDINGS_NAME).is_file():
        try:
            loaded_embs = np.load(pdir / PROFILE_EMBEDDINGS_NAME)
            if loaded_embs.ndim == 2 and loaded_embs.shape[0] > 0:
                existing_embs = loaded_embs.astype(np.float32)
        except Exception:
            existing_embs = None

    if not append:
        for old_png in face_bank_dir.glob("*.png"):
            old_png.unlink(missing_ok=True)

    insight_app = None
    try:
        from insightface.app import FaceAnalysis  # type: ignore

        insight_app = FaceAnalysis(name="buffalo_l", providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
        insight_app.prepare(ctx_id=0, det_size=(640, 640))
    except Exception:
        insight_app = None

    valid_paths = [Path(vp) for vp in video_paths if Path(vp).is_file()]
    pre_items = [(str(name), list(frs)) for name, frs in (pre_sampled_items or []) if frs]
    if not valid_paths and not pre_items:
        raise FileNotFoundError("No valid reference video/image files or sampled frames found to build Streamer Profile.")

    sampled_frames: list[tuple[float, Any]] = []
    source_names: list[str] = []
    for s_name, raw_frames in pre_items:
        source_names.append(s_name)
        for fr in raw_frames:
            sampled_frames.append((_compute_laplacian_sharpness(fr), fr))
        log(f"[Profile] Using {len(raw_frames)} pre-sampled frames from {s_name}")

    total_vids = len(valid_paths)
    for v_idx, vp in enumerate(valid_paths, start=1):
        if progress_fn:
            progress_fn((v_idx - 1) / max(1, total_vids) * 0.45, f"Sampling {vp.name}")
        raw_frames = _sample_video_frames(vp, max_samples=max_samples_per_video)
        source_names.append(vp.name)
        for fr in raw_frames:
            sharp = _compute_laplacian_sharpness(fr)
            sampled_frames.append((sharp, fr))
        log(f"[Profile] Sampled {len(raw_frames)} frames from {vp.name}")

    if not sampled_frames:
        raise RuntimeError("Could not decode any frames from reference media.")

    # Prefer sharp frames; if all frames fall below min_sharpness (e.g. soft lighting), keep top half
    sharp_kept = [(s, f) for s, f in sampled_frames if s >= min_sharpness]
    if len(sharp_kept) < 3:
        sampled_frames.sort(key=lambda item: item[0], reverse=True)
        sharp_kept = sampled_frames[: max(3, len(sampled_frames) // 2)]

    # Compute color & lighting statistics across kept frames
    if progress_fn:
        progress_fn(0.55, "Computing color & lighting profile")
    rgb_means: list[Any] = []
    rgb_stds: list[Any] = []
    luma_p5s: list[float] = []
    luma_p50s: list[float] = []
    luma_p95s: list[float] = []
    for _, fr in sharp_kept:
        f32 = fr.astype(np.float32) / 255.0
        rgb_means.append(f32.mean(axis=(0, 1)))
        rgb_stds.append(f32.std(axis=(0, 1)))
        luma = 0.299 * f32[..., 0] + 0.587 * f32[..., 1] + 0.114 * f32[..., 2]
        luma_p5s.append(float(np.percentile(luma, 5)))
        luma_p50s.append(float(np.percentile(luma, 50)))
        luma_p95s.append(float(np.percentile(luma, 95)))

    color_profile = {
        "rgb_mean": [round(float(x), 5) for x in np.mean(rgb_means, axis=0)],
        "rgb_std": [round(max(0.02, float(x)), 5) for x in np.mean(rgb_stds, axis=0)],
        "luma_p5": round(float(np.mean(luma_p5s)), 5),
        "luma_p50": round(float(np.mean(luma_p50s)), 5),
        "luma_p95": round(float(np.mean(luma_p95s)), 5),
        "sample_count": len(sharp_kept),
    }
    if append and existing_color and int(existing_color.get("sample_count") or 0) > 0:
        old_n = int(existing_color.get("sample_count") or 0)
        new_n = len(sharp_kept)
        tot_n = max(1, old_n + new_n)
        w_old, w_new = old_n / tot_n, new_n / tot_n
        old_mean = existing_color.get("rgb_mean") or color_profile["rgb_mean"]
        old_std = existing_color.get("rgb_std") or color_profile["rgb_std"]
        color_profile = {
            "rgb_mean": [round(float(old_mean[c]) * w_old + float(color_profile["rgb_mean"][c]) * w_new, 5) for c in range(3)],
            "rgb_std": [round(max(0.02, float(old_std[c]) * w_old + float(color_profile["rgb_std"][c]) * w_new), 5) for c in range(3)],
            "luma_p5": round(float(existing_color.get("luma_p5", color_profile["luma_p5"])) * w_old + color_profile["luma_p5"] * w_new, 5),
            "luma_p50": round(float(existing_color.get("luma_p50", color_profile["luma_p50"])) * w_old + color_profile["luma_p50"] * w_new, 5),
            "luma_p95": round(float(existing_color.get("luma_p95", color_profile["luma_p95"])) * w_old + color_profile["luma_p95"] * w_new, 5),
            "sample_count": tot_n,
        }
    (pdir / PROFILE_COLOR_NAME).write_text(json.dumps(color_profile, indent=2), encoding="utf-8")

    # Extract Face Identity Embeddings & diverse Face Bank
    if progress_fn:
        progress_fn(0.75, "Extracting face identity & angle bank")
    face_candidates: list[dict[str, Any]] = []
    for sharp_score, fr in sharp_kept:
        detected = _detect_faces_and_embeddings(fr, insight_app=insight_app)
        for det in detected:
            x1, y1, x2, y2 = det["bbox"]
            # Pad slightly around face bbox for natural restoration context
            h, w = fr.shape[:2]
            pw = int((x2 - x1) * 0.18)
            ph = int((y2 - y1) * 0.18)
            cx1, cy1 = max(0, x1 - pw), max(0, y1 - ph)
            cx2, cy2 = min(w, x2 + pw), min(h, y2 + ph)
            crop = fr[cy1:cy2, cx1:cx2]
            face_candidates.append(
                {
                    "sharpness": sharp_score,
                    "crop": crop,
                    "embedding": det["embedding"],
                    "bucket": det["bucket"],
                    "yaw": det["yaw"],
                }
            )

    existing_pngs = sorted(face_bank_dir.glob("*.png")) if append else []
    face_offset = len(existing_pngs)
    remaining_slots = max(0, max_face_bank - face_offset) if append else max_face_bank
    selected_faces = select_angle_balanced_faces(face_candidates, max_face_bank=remaining_slots) if remaining_slots > 0 else []

    saved_embeddings: list[Any] = []
    angle_counts: dict[str, int] = dict(existing_manifest.get("face_angles") or {"center": 0, "left": 0, "right": 0}) if append else {"center": 0, "left": 0, "right": 0}
    for f_idx, fc in enumerate(selected_faces):
        out_name = f"face_{face_offset + f_idx:03d}_{fc['bucket']}.png"
        Image.fromarray(fc["crop"]).save(face_bank_dir / out_name, format="PNG")
        saved_embeddings.append(fc["embedding"])
        angle_counts[fc["bucket"]] = angle_counts.get(fc["bucket"], 0) + 1

    if saved_embeddings:
        new_emb_matrix = np.stack(saved_embeddings, axis=0).astype(np.float32)
        if existing_embs is not None and existing_embs.shape[1] == new_emb_matrix.shape[1]:
            emb_matrix = np.concatenate([existing_embs, new_emb_matrix], axis=0)[:max_face_bank]
        else:
            emb_matrix = new_emb_matrix
        np.save(pdir / PROFILE_EMBEDDINGS_NAME, emb_matrix)
    elif existing_embs is not None:
        np.save(pdir / PROFILE_EMBEDDINGS_NAME, existing_embs)
    else:
        np.save(pdir / PROFILE_EMBEDDINGS_NAME, np.zeros((0, 128), dtype=np.float32))

    now_ts = time.time()
    prev_sources = list(existing_manifest.get("source_videos") or []) if append else []
    merged_sources = list(dict.fromkeys([*prev_sources, *source_names]))
    total_face_count = len(list(face_bank_dir.glob("*.png")))
    total_sampled = (int(existing_manifest.get("sampled_frames") or 0) if append else 0) + len(sampled_frames)
    total_sharp = (int(existing_manifest.get("kept_sharp_frames") or 0) if append else 0) + len(sharp_kept)
    manifest = {
        "profile_id": pid,
        "name": str(existing_manifest.get("name") or profile_name or pid).strip() or pid,
        "note": str(existing_manifest.get("note") or ""),
        "created_at": float(existing_manifest.get("created_at") or now_ts),
        "updated_at": now_ts,
        "source_videos": merged_sources,
        "sampled_frames": total_sampled,
        "kept_sharp_frames": total_sharp,
        "face_bank_count": total_face_count,
        "face_angles": angle_counts,
        "embedding_backend": "insightface" if insight_app is not None else "opencv_fallback",
        "avg_sharpness": round(float(np.mean([s for s, _ in sharp_kept])), 2),
        "has_color_profile": True,
        "has_embeddings": (total_face_count > 0) or (existing_embs is not None),
        "has_lora_adapter": (pdir / PROFILE_LORA_NAME).is_file(),
    }
    (pdir / PROFILE_MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    if progress_fn:
        progress_fn(1.0, "Completed Streamer Profile")
    log(
        f"[Profile] Built '{manifest['name']}' (id={pid}) | "
        f"sharp_frames={len(sharp_kept)} | faces={len(selected_faces)} | angles={angle_counts}"
    )
    return manifest


def load_streamer_profile_runtime(
    profile_id: str | None,
    profiles_dir: Path | str | None = None,
) -> dict[str, Any] | None:
    """Load a Streamer Profile into memory for fast Phase 2 inference."""
    if not profile_id or str(profile_id).strip().lower() in {"", "none", "off", "null"}:
        return None
    pid = sanitize_profile_id(str(profile_id))
    root = get_streamer_profiles_dir(profiles_dir)
    pdir = root / pid
    manifest = _read_json(pdir / PROFILE_MANIFEST_NAME)
    if not manifest:
        return None

    color_profile = _read_json(pdir / PROFILE_COLOR_NAME) or {}
    embeddings = None
    emb_path = pdir / PROFILE_EMBEDDINGS_NAME
    if emb_path.is_file():
        try:
            import numpy as np

            arr = np.load(emb_path)
            if arr.ndim == 2 and arr.shape[0] > 0:
                embeddings = arr.astype(np.float32)
        except Exception:
            embeddings = None

    face_bank_dir = pdir / PROFILE_FACE_BANK_DIR
    face_bank_paths = sorted(face_bank_dir.glob("*.png")) if face_bank_dir.is_dir() else []

    return {
        "profile_id": pid,
        "manifest": manifest,
        "color_profile": color_profile,
        "face_embeddings": embeddings,
        "face_bank_paths": face_bank_paths,
        "lora_path": (pdir / PROFILE_LORA_NAME) if (pdir / PROFILE_LORA_NAME).is_file() else None,
    }


def apply_temporal_frame_blend(
    sr_batch: Any,
    prev_frame: Any | None,
    strength: float = 0.25,
    motion_threshold: float = 0.08,
) -> tuple[Any, Any]:
    """Motion-aware temporal smoothing on [B, 3, H, W] float tensor in [0, 1].

    Reduces high-frequency flicker in static/slow regions while preserving fast motion
    without ghosting.
    """
    import torch

    alpha = max(0.0, min(0.75, float(strength)))
    if sr_batch.ndim != 4 or sr_batch.shape[0] == 0 or alpha <= 1e-4:
        last = sr_batch[-1:].detach().clone() if sr_batch.ndim == 4 and sr_batch.shape[0] > 0 else prev_frame
        return sr_batch, last

    out = sr_batch.clone()
    cur_prev = prev_frame.to(device=out.device, dtype=out.dtype) if prev_frame is not None else None
    if cur_prev is not None and cur_prev.shape[1:] != out.shape[1:]:
        cur_prev = None

    for i in range(out.shape[0]):
        cur = out[i : i + 1]
        if cur_prev is not None:
            diff = torch.abs(cur - cur_prev).mean(dim=1, keepdim=True)
            # Smooth weight drops to 0 when per-pixel motion exceeds motion_threshold
            motion_weight = torch.clamp(1.0 - (diff / max(motion_threshold, 1e-4)), 0.0, 1.0)
            blend_w = alpha * motion_weight
            cur = cur * (1.0 - blend_w) + cur_prev * blend_w
            out[i : i + 1] = cur
        cur_prev = cur.detach()

    return out, (cur_prev.detach().clone() if cur_prev is not None else None)


def apply_color_profile_alignment(
    sr_batch: Any,
    color_profile: dict[str, Any] | None,
    strength: float = 0.35,
) -> Any:
    """Apply gentle Reinhard-style RGB mean/std alignment toward the Streamer Profile."""
    import torch

    w = max(0.0, min(1.0, float(strength)))
    if not color_profile or w <= 1e-4 or sr_batch.ndim != 4 or sr_batch.shape[0] == 0:
        return sr_batch

    ref_mean_raw = color_profile.get("rgb_mean")
    ref_std_raw = color_profile.get("rgb_std")
    if not isinstance(ref_mean_raw, list) or len(ref_mean_raw) != 3:
        return sr_batch
    if not isinstance(ref_std_raw, list) or len(ref_std_raw) != 3:
        return sr_batch

    ref_mean = torch.tensor(ref_mean_raw, device=sr_batch.device, dtype=sr_batch.dtype).view(1, 3, 1, 1)
    ref_std = torch.tensor(ref_std_raw, device=sr_batch.device, dtype=sr_batch.dtype).view(1, 3, 1, 1).clamp(min=0.02)

    cur_mean = sr_batch.mean(dim=(2, 3), keepdim=True)
    cur_std = sr_batch.std(dim=(2, 3), keepdim=True).clamp(min=0.02)

    aligned = ((sr_batch - cur_mean) / cur_std) * ref_std + ref_mean
    aligned = aligned.clamp(0.0, 1.0)
    return (sr_batch * (1.0 - w) + aligned * w).clamp(0.0, 1.0)


def restore_faces_with_profile_identity(
    sr_batch: Any,
    profile_rt: dict[str, Any] | None,
    *,
    reference_strength: float = 0.65,
    sim_threshold: float = 0.42,
    face_restorer: Any = None,
) -> Any:
    """Identity-guarded face enhancement on [B, 3, H, W] float tensor in [0, 1].

    Only enhances faces whose identity embedding matches the Streamer Profile above
    `sim_threshold`, preventing accidental identity leakage onto guests or posters.
    """
    import numpy as np
    import torch

    strength = max(0.0, min(1.0, float(reference_strength)))
    if not profile_rt or strength <= 1e-4 or sr_batch.ndim != 4 or sr_batch.shape[0] == 0:
        return sr_batch

    ref_embs = profile_rt.get("face_embeddings")
    if ref_embs is None or getattr(ref_embs, "shape", (0,))[0] == 0:
        return sr_batch

    # Normalize reference embeddings once
    ref_norms = np.linalg.norm(ref_embs, axis=1, keepdims=True)
    ref_normed = ref_embs / np.maximum(ref_norms, 1e-6)

    out = sr_batch.clone()
    orig_dtype = out.dtype
    orig_device = out.device

    for i in range(out.shape[0]):
        frame_u8 = (
            (out[i].detach().float().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0)
            .round()
            .astype(np.uint8)
        )
        faces = _detect_faces_and_embeddings(frame_u8, insight_app=None)
        if not faces:
            continue

        h, w = frame_u8.shape[:2]
        for f in faces:
            emb = f["embedding"]
            if emb.shape[0] != ref_normed.shape[1]:
                continue
            emb_normed = emb / max(float(np.linalg.norm(emb)), 1e-6)
            sims = ref_normed @ emb_normed
            max_sim = float(np.max(sims))
            if max_sim < sim_threshold:
                # Safety guard: skip non-matching faces (guests, background posters)
                continue

            x1, y1, x2, y2 = f["bbox"]
            if x2 - x1 < 16 or y2 - y1 < 16:
                continue

            crop_t = out[i : i + 1, :, y1:y2, x1:x2].float()
            if face_restorer is not None:
                try:
                    restored_crop = face_restorer(crop_t, fidelity=1.0 - 0.5 * strength)
                except Exception:
                    restored_crop = crop_t
            else:
                # Detail-preserving unsharp contrast enhancement fallback
                blurred = torch.nn.functional.avg_pool2d(
                    torch.nn.functional.pad(crop_t, (1, 1, 1, 1), mode="reflect"),
                    kernel_size=3,
                    stride=1,
                )
                restored_crop = (crop_t + (0.35 * strength) * (crop_t - blurred)).clamp(0.0, 1.0)

            # Soft elliptical feather mask so face blends seamlessly into frame
            ch, cw = y2 - y1, x2 - x1
            yy = torch.linspace(-1.0, 1.0, ch, device=orig_device, dtype=torch.float32).view(1, 1, ch, 1)
            xx = torch.linspace(-1.0, 1.0, cw, device=orig_device, dtype=torch.float32).view(1, 1, 1, cw)
            dist = torch.sqrt(xx * xx + yy * yy)
            feather = torch.clamp(1.0 - (dist - 0.55) / 0.45, 0.0, 1.0) * strength

            blended = crop_t * (1.0 - feather) + restored_crop.to(device=orig_device, dtype=torch.float32) * feather
            out[i : i + 1, :, y1:y2, x1:x2] = blended.to(dtype=orig_dtype)

    return out
