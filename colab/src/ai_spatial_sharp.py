from __future__ import annotations

import asyncio
import base64
import gzip
import importlib.util
import inspect
import io
import json
import logging
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from PIL import ExifTags, Image, ImageFilter, TiffTags
from pydantic import BaseModel, Field

from .security import require_token

logger = logging.getLogger("vaultbox.colab.spatial_sharp")


def _emit_spatial_cb(progress_cb: Callable[[dict[str, Any]], None] | None, **fields: Any) -> None:
    if progress_cb is None:
        return
    try:
        progress_cb(fields)
    except Exception:
        pass

router = APIRouter(prefix="/ai/spatial", tags=["colab-spatial-3d"], dependencies=[Depends(require_token)])

SHARP_REPO_GIT = "git+https://github.com/apple/ml-sharp.git"
SHARP_GDRIVE_MODEL_URL = "https://drive.google.com/drive/folders/1lBZxriJ8-cQX2AdGwL1VzCYkWFTsymLN?usp=sharing"
SHARP_DEFAULT_MODEL_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"
VBSPLAT_MAGIC = b"VBS1"
VBSPLAT_COMPANION_SLOT = "spatial3d.vbsplat"
VIDEO_DEPTH_COMPANION_SLOT = "spatial3d.depth.mp4"

QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "compact": {"max_splats": 420_000, "min_opacity": 0.015},
    "balanced": {"max_splats": 780_000, "min_opacity": 0.010},
    "ultra": {"max_splats": 1_200_000, "min_opacity": 0.005},
    "hd_boost": {"max_splats": 1_550_000, "min_opacity": 0.0035},
    "native_max": {"max_splats": 2_500_000, "min_opacity": 0.0005},
}

FOCAL_PRESETS_MM: dict[str, float | None] = {
    "auto": None,
    "auto_exif": None,
    "wide_24mm": 24.0,
    "standard_30mm": 30.0,
    "standard_35mm": 35.0,
    "portrait_50mm": 50.0,
    "portrait_85mm": 85.0,
}

_MODEL_LOCK = threading.Lock()
_INSTALL_LOCK = threading.Lock()
_SHARP_PREDICTOR: Any = None
_SHARP_DEVICE: str = "cpu"
_SHARP_LAST_USED: float = 0.0
_IDLE_OFFLOAD_TIMER: threading.Timer | None = None
_IDLE_VRAM_TIMEOUT_SEC: float = 45.0
_INFER_ASYNC_LOCK = asyncio.Lock()


def is_sharp_installed() -> bool:
    return importlib.util.find_spec("sharp") is not None


def get_spatial_3d_status() -> dict[str, Any]:
    installed = is_sharp_installed()
    has_gpu = False
    gpu_name = ""
    vram_gb = 0.0
    try:
        import torch
        if torch.cuda.is_available():
            has_gpu = True
            gpu_name = str(torch.cuda.get_device_name(0) or "")
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    except Exception:
        if shutil.which("nvidia-smi"):
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=3,
                ).strip()
                if out:
                    parts = [p.strip() for p in out.splitlines()[0].split(",")]
                    has_gpu = True
                    gpu_name = parts[0]
                    if len(parts) > 1:
                        vram_gb = round(float(parts[1]) / 1024.0, 2)
            except Exception:
                pass

    return {
        "installed": installed,
        "modelLoaded": _SHARP_PREDICTOR is not None,
        "device": _SHARP_DEVICE if _SHARP_PREDICTOR is not None else ("cuda" if has_gpu else "cpu"),
        "hasGpu": has_gpu,
        "gpuName": gpu_name,
        "vramGb": vram_gb,
        "cpuCores": int(os.cpu_count() or 2),
        "companionSlot": VBSPLAT_COMPANION_SLOT,
        "qualityPresets": list(QUALITY_PRESETS.keys()),
    }


def ensure_sharp_installed(preload_weights: bool = True) -> dict[str, Any]:
    """Install apple/ml-sharp lightweight inference deps (skipping slow gsplat C++ compilation)."""
    with _INSTALL_LOCK:
        if not is_sharp_installed():
            logger.info("[Spatial-3D] Installing apple/ml-sharp (lightweight inference mode)...")
            subprocess.check_call(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "--no-cache-dir",
                    "timm",
                    "plyfile",
                    "pillow-heif",
                    "scipy",
                    "imageio",
                ]
            )
            subprocess.check_call(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "--no-cache-dir",
                    "--no-deps",
                    SHARP_REPO_GIT,
                ]
            )
            importlib.invalidate_caches()

    if preload_weights:
        _get_or_load_predictor()
        _schedule_idle_vram_offload()

    return get_spatial_3d_status()


def _trim_host_and_cuda_memory() -> None:
    """Force Python GC, Linux glibc `malloc_trim(0)` (crucial for Colab 12.7 GB System RAM!), and CUDA cache flush."""
    import gc
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
    if "torch" in sys.modules:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def offload_sharp_from_vram() -> None:
    """Release ML-SHARP from GPU VRAM and free host RAM (`sharp` reloads in <0.7s from local disk cache via mmap)."""
    global _SHARP_PREDICTOR, _SHARP_DEVICE, _IDLE_OFFLOAD_TIMER
    with _MODEL_LOCK:
        if _IDLE_OFFLOAD_TIMER is not None:
            _IDLE_OFFLOAD_TIMER.cancel()
            _IDLE_OFFLOAD_TIMER = None
        if _SHARP_PREDICTOR is not None:
            _SHARP_PREDICTOR = None
            _SHARP_DEVICE = "cpu"
            _trim_host_and_cuda_memory()
            logger.info("[Spatial-3D] Released ML-SHARP from GPU VRAM & host RAM.")


def _schedule_idle_vram_offload(delay_sec: float = _IDLE_VRAM_TIMEOUT_SEC) -> None:
    global _IDLE_OFFLOAD_TIMER

    def _check_and_offload() -> None:
        if (time.monotonic() - _SHARP_LAST_USED) >= (delay_sec - 1.0):
            offload_sharp_from_vram()

    with _MODEL_LOCK:
        if _IDLE_OFFLOAD_TIMER is not None:
            _IDLE_OFFLOAD_TIMER.cancel()
        t = threading.Timer(delay_sec, _check_and_offload)
        t.daemon = True
        t.start()
        _IDLE_OFFLOAD_TIMER = t


def unload_sharp_predictor(remove_disk_checkpoint: bool = False) -> None:
    """Release both VRAM and RAM (and optionally disk checkpoint) when full cleanup is needed."""
    global _SHARP_PREDICTOR, _SHARP_DEVICE, _IDLE_OFFLOAD_TIMER
    with _MODEL_LOCK:
        if _IDLE_OFFLOAD_TIMER is not None:
            _IDLE_OFFLOAD_TIMER.cancel()
            _IDLE_OFFLOAD_TIMER = None
        if _SHARP_PREDICTOR is not None:
            _SHARP_PREDICTOR = None
            _SHARP_DEVICE = "cpu"
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        if remove_disk_checkpoint:
            for root_cand in (Path(tempfile.gettempdir()) / "vaultbox_models", Path("/content/vaultbox_models")):
                shutil.rmtree(root_cand / "sharp", ignore_errors=True)


def _download_sharp_from_gdrive_folder(ckpt_dir: Path, ckpt_file: Path) -> bool:
    """Download Apple ML-SHARP checkpoint from Google Drive folder first, falling back to Apple CDN on error."""
    if ckpt_file.is_file() and ckpt_file.stat().st_size > 100_000_000:
        return True
    try:
        try:
            import gdown  # type: ignore
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "gdown"])
            import gdown  # type: ignore

        logger.info("[Spatial-3D] Downloading Apple ML-SHARP checkpoint from Google Drive folder...")
        gdown.download_folder(
            url=SHARP_GDRIVE_MODEL_URL,
            output=str(ckpt_dir),
            quiet=False,
            remaining_ok=True,
        )
        if not ckpt_file.is_file():
            for cand in sorted(ckpt_dir.rglob("*.pt"), key=lambda p: p.stat().st_size, reverse=True):
                if cand.stat().st_size > 100_000_000:
                    if cand != ckpt_file:
                        shutil.move(str(cand), str(ckpt_file))
                    break
        return ckpt_file.is_file() and ckpt_file.stat().st_size > 100_000_000
    except Exception as exc:
        logger.warning("[Spatial-3D] Google Drive SHARP download failed (%s), falling back to Apple CDN.", exc)
        return False


def _get_or_load_predictor() -> tuple[Any, Any]:
    global _SHARP_PREDICTOR, _SHARP_DEVICE, _SHARP_LAST_USED
    with _MODEL_LOCK:
        if not is_sharp_installed():
            ensure_sharp_installed(preload_weights=False)

        import gc
        import torch
        from sharp.models import PredictorParams, create_predictor

        device_str = "cuda" if torch.cuda.is_available() else "cpu"
        if device_str == "cpu":
            try:
                torch.set_num_threads(max(2, int(os.cpu_count() or 2)))
            except Exception:
                pass
        else:
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            except Exception:
                pass

        if _SHARP_PREDICTOR is not None:
            if _SHARP_DEVICE != device_str:
                _SHARP_PREDICTOR.to(device_str)
                _SHARP_DEVICE = device_str
            _SHARP_LAST_USED = time.monotonic()
            return _SHARP_PREDICTOR, torch.device(device_str)

        logger.info("[Spatial-3D] Loading Apple ML-SHARP checkpoint onto %s...", device_str)
        ckpt_dir = Path(tempfile.gettempdir()) / "vaultbox_models" / "sharp"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_file = ckpt_dir / "sharp_2572gikvuh.pt"

        legacy_content_dir = Path("/content/vaultbox_models")
        legacy_ckpt = legacy_content_dir / "sharp" / "sharp_2572gikvuh.pt"
        if not ckpt_file.is_file() and legacy_ckpt.is_file():
            try:
                shutil.move(str(legacy_ckpt), str(ckpt_file))
                shutil.rmtree(legacy_content_dir, ignore_errors=True)
            except Exception:
                ckpt_file = legacy_ckpt

        if not (ckpt_file.is_file() and ckpt_file.stat().st_size > 100_000_000):
            _download_sharp_from_gdrive_folder(ckpt_dir, ckpt_file)

        if ckpt_file.is_file() and ckpt_file.stat().st_size > 100_000_000:
            try:
                state_dict = torch.load(ckpt_file, map_location="cpu", weights_only=True, mmap=True)
            except TypeError:
                state_dict = torch.load(ckpt_file, map_location="cpu", weights_only=True)
        else:
            state_dict = torch.hub.load_state_dict_from_url(
                SHARP_DEFAULT_MODEL_URL,
                model_dir=str(ckpt_dir),
                file_name="sharp_2572gikvuh.pt",
                map_location="cpu",
                progress=True,
            )

        predictor = create_predictor(PredictorParams())
        predictor.load_state_dict(state_dict)
        del state_dict
        _trim_host_and_cuda_memory()
        predictor.eval()
        predictor.to(device_str)

        _SHARP_PREDICTOR = predictor
        _SHARP_DEVICE = device_str
        _SHARP_LAST_USED = time.monotonic()
        return _SHARP_PREDICTOR, torch.device(device_str)


def _extract_exif_focal_35mm(img_pil: Image.Image) -> float:
    try:
        exif_raw = img_pil.getexif()
        exif_ifd = exif_raw.get_ifd(0x8769) if exif_raw else {}
        exif_dict = {ExifTags.TAGS[k]: v for k, v in exif_ifd.items() if k in ExifTags.TAGS}
        tiff_dict = {TiffTags.TAGS_V2[k].name: v for k, v in exif_raw.items() if k in TiffTags.TAGS_V2}
        merged = {**exif_dict, **tiff_dict}

        orient = merged.get("Orientation", 1)
        f_35 = merged.get("FocalLengthIn35mmFilm") or merged.get("FocalLenIn35mmFilm")
        if f_35 is not None:
            f_val = float(f_35)
            if f_val >= 1.0:
                return f_val
        f_raw = merged.get("FocalLength")
        if f_raw is not None:
            f_val = float(f_raw)
            if 0.5 < f_val < 10.0:
                return f_val * 8.4
            if f_val >= 10.0:
                return f_val
        _ = orient
    except Exception:
        pass
    return 30.0


def _load_rgb_and_focal(path: Path, focal_mode: str = "auto") -> tuple[np.ndarray, float, float]:
    """Load RGB uint8 array with EXIF auto-rotation and compute (f_px, f_35mm)."""
    suffix = path.suffix.lower()
    if suffix in {".heic", ".heif"}:
        import pillow_heif
        heif_file = pillow_heif.open_heif(path, convert_hdr_to_8bit=True)
        img_pil = heif_file.to_pillow()
    else:
        img_pil = Image.open(path)

    f_35mm = _extract_exif_focal_35mm(img_pil)
    try:
        orient = img_pil.getexif().get(274, 1)
        if orient == 3:
            img_pil = img_pil.transpose(Image.ROTATE_180)
        elif orient == 6:
            img_pil = img_pil.transpose(Image.ROTATE_270)
        elif orient == 8:
            img_pil = img_pil.transpose(Image.ROTATE_90)
    except Exception:
        pass

    override_mm = FOCAL_PRESETS_MM.get(str(focal_mode or "auto").strip().lower())
    if override_mm is not None and override_mm > 0:
        f_35mm = float(override_mm)

    img_rgb = np.asarray(img_pil.convert("RGB"), dtype=np.uint8)
    h, w = img_rgb.shape[:2]
    f_px = float(f_35mm * math.sqrt(w * w + h * h) / math.sqrt(36.0 * 36.0 + 24.0 * 24.0))
    return img_rgb, f_px, f_35mm


def _linear_to_srgb_uint8(linear_rgb: np.ndarray) -> np.ndarray:
    c = np.clip(linear_rgb, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 1e-8), 1.0 / 2.4) - 0.055)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(np.uint8)


def pack_vbsplat_bytes(
    *,
    xyz: np.ndarray,
    scales: np.ndarray,
    quats: np.ndarray,
    colors_linear: np.ndarray,
    opacities: np.ndarray,
    width: int,
    height: int,
    f_px: float,
    f_35mm: float = 30.0,
    quality: str = "balanced",
    max_splats_override: int | None = None,
    max_offset_override: list[float] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """
    Compress 3D Gaussians into VaultBox Compact Splat (.vbsplat / VBS1) format:
    - Prunes transparent/invalid splats and caps count by quality preset.
    - Quantizes perspective-projected (X/Z, Y/Z, 1/Z) to uint16 for uniform sub-pixel accuracy
      at all depths (near and far) + maximum gzip compressibility.
    - Stores Structure-of-Arrays (SoA) gzipped stream (~4-6 MB instead of 60 MB .ply).
    """
    q_preset_key = str(quality or "balanced").strip().lower()
    if q_preset_key == "max":
        q_preset_key = "native_max"
    preset = QUALITY_PRESETS.get(q_preset_key, QUALITY_PRESETS["balanced"])
    max_splats = int(max_splats_override) if (max_splats_override and max_splats_override > 0) else int(preset["max_splats"])
    min_opacity = float(preset["min_opacity"])

    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    scales = np.asarray(scales, dtype=np.float32).reshape(-1, 3)
    quats = np.asarray(quats, dtype=np.float32).reshape(-1, 4)
    colors_linear = np.asarray(colors_linear, dtype=np.float32).reshape(-1, 3)
    opacities = np.asarray(opacities, dtype=np.float32).reshape(-1)

    z = xyz[:, 2]
    valid = (
        np.isfinite(xyz).all(axis=1)
        & np.isfinite(scales).all(axis=1)
        & np.isfinite(quats).all(axis=1)
        & (z > 0.08)
        & (opacities >= min_opacity)
    )
    xyz = xyz[valid]
    scales = scales[valid]
    quats = quats[valid]
    colors_linear = colors_linear[valid]
    opacities = opacities[valid]

    if len(xyz) == 0:
        raise ValueError("No valid 3D Gaussians generated for image")

    # Importance pruning if above max_splats: balance opacity and screen-space coverage (scale / z)
    # so large distant background splats are never pruned away in favor of tiny foreground splats!
    if len(xyz) > max_splats:
        mean_scale = np.maximum(scales.mean(axis=1), 1e-4)
        ang_cover = np.clip(mean_scale / np.maximum(xyz[:, 2], 0.25), 0.0005, 0.05)
        importance = opacities * (ang_cover ** 0.25)
        keep_idx = np.argpartition(importance, -max_splats)[-max_splats:]
        keep_idx.sort()
        xyz = xyz[keep_idx]
        scales = scales[keep_idx]
        quats = quats[keep_idx]
        colors_linear = colors_linear[keep_idx]
        opacities = opacities[keep_idx]

    # Multi-Tier Progressive LOD Ordering (5 tiers: 20%, 40%, 65%, 85%, 100%)
    # Blends visual importance with stratified golden-ratio coverage so ANY prefix slider (15%..100%)
    # covers the whole image uniformly with zero holes while keeping spatial locality inside each tier for gzip!
    n = int(len(xyz))
    tier_offsets = [n]
    if n >= 2048:
        imp_raw = opacities * (1.0 / np.maximum(xyz[:, 2], 0.25)) ** 0.30
        imp_span = max(float(imp_raw.max() - imp_raw.min()), 1e-6)
        imp_norm = (imp_raw - float(imp_raw.min())) / imp_span
        strat_jitter = (((np.arange(n, dtype=np.uint64) + 1) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)).astype(np.float32) / 4294967296.0
        lod_score = 0.55 * imp_norm + 0.45 * strat_jitter

        order_desc = np.argsort(-lod_score, kind="mergesort")
        cuts = [
            max(1, int(round(n * 0.20))),
            max(1, int(round(n * 0.40))),
            max(1, int(round(n * 0.65))),
            max(1, int(round(n * 0.85))),
            n,
        ]
        reordered_chunks: list[np.ndarray] = []
        tier_offsets = []
        prev_c = 0
        for c_end in cuts:
            if c_end <= prev_c:
                continue
            seg = np.sort(order_desc[prev_c:c_end])
            reordered_chunks.append(seg)
            prev_c = c_end
            tier_offsets.append(prev_c)
        perm = np.concatenate(reordered_chunks)
        xyz = xyz[perm]
        scales = scales[perm]
        quats = quats[perm]
        colors_linear = colors_linear[perm]
        opacities = opacities[perm]

    z = xyz[:, 2]

    # Compute exact Apple SHARP PinholeCameraModel depth quantiles & safe trajectory bounds
    q_min, q_focus, q_max = [float(v) for v in np.quantile(z, [0.002, 0.10, 0.998])]
    focus_depth = max(2.0, q_focus) if q_min >= 1.2 else max(q_min * 1.35, q_focus)
    diag = math.sqrt((width / max(f_px, 1.0)) ** 2 + (height / max(f_px, 1.0)) ** 2)
    max_lat_m = round(0.085 * diag * q_min, 5)
    max_med_m = round(0.16 * q_min, 5)

    # Projective disparity parameterization: u = X/Z, v = Y/Z, disp = 1/Z
    inv_z = 1.0 / np.clip(z, 0.08, 500.0)
    u_proj = xyz[:, 0] * inv_z
    v_proj = xyz[:, 1] * inv_z

    u_min, u_max = float(u_proj.min()), float(u_proj.max())
    v_min, v_max = float(v_proj.min()), float(v_proj.max())
    d_min, d_max = float(inv_z.min()), float(inv_z.max())

    def _quant16(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
        span = max(hi - lo, 1e-8)
        norm = np.clip((arr - lo) / span, 0.0, 1.0)
        return np.rint(norm * 65535.0).astype("<u2")

    q_u = _quant16(u_proj, u_min, u_max)
    q_v = _quant16(v_proj, v_min, v_max)
    q_d = _quant16(inv_z, d_min, d_max)

    # Log-scales quantized to uint8 using outlier-resistant [0.05%, 99.95%] quantiles for 2.5x finer precision on detail splats
    log_scales = np.log(np.clip(scales, 1e-6, 20.0))
    if n >= 256:
        q_lo, q_hi = np.quantile(log_scales, [0.0005, 0.9995], axis=0)
        s_min = [float(v) for v in q_lo]
        s_max = [float(max(q_hi[i], q_lo[i] + 1e-5)) for i in range(3)]
    else:
        s_min = [float(v) for v in log_scales.min(axis=0)]
        s_max = [float(v) for v in log_scales.max(axis=0)]
    q_scales = np.empty((n, 3), dtype=np.uint8)
    for c_idx in range(3):
        span = max(s_max[c_idx] - s_min[c_idx], 1e-6)
        q_scales[:, c_idx] = np.clip(
            np.rint((log_scales[:, c_idx] - s_min[c_idx]) / span * 255.0), 0, 255
        ).astype(np.uint8)

    # Canonicalize unit quaternions (w >= 0) and quantize [-1, 1] -> [0, 255]
    q_norm = np.linalg.norm(quats, axis=1, keepdims=True)
    quats_unit = np.where(q_norm > 1e-8, quats / np.maximum(q_norm, 1e-8), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    neg_w = quats_unit[:, 0] < 0
    quats_unit[neg_w] *= -1.0
    q_quats = np.clip(np.rint((quats_unit * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    # Colors (linearRGB -> sRGB uint8) & Opacity uint8
    q_rgb = _linear_to_srgb_uint8(colors_linear)
    q_opa = np.clip(np.rint(np.clip(opacities, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)

    # Pack Structure-of-Arrays (SoA) buffer for optimal gzip compression
    soa_parts = [
        q_u.tobytes(),
        q_v.tobytes(),
        q_d.tobytes(),
        q_scales[:, 0].tobytes(),
        q_scales[:, 1].tobytes(),
        q_scales[:, 2].tobytes(),
        q_quats[:, 0].tobytes(),
        q_quats[:, 1].tobytes(),
        q_quats[:, 2].tobytes(),
        q_quats[:, 3].tobytes(),
        q_rgb[:, 0].tobytes(),
        q_rgb[:, 1].tobytes(),
        q_rgb[:, 2].tobytes(),
        q_opa.tobytes(),
    ]
    raw_soa = b"".join(soa_parts)
    compressed_soa = gzip.compress(raw_soa, compresslevel=6, mtime=0)

    meta = {
        "version": 1,
        "format": "vbsplat-soa-gzip",
        "numSplats": n,
        "width": int(width),
        "height": int(height),
        "fPx": round(float(f_px), 3),
        "f35mm": round(float(f_35mm), 2),
        "projBounds": {
            "uMin": u_min,
            "uMax": u_max,
            "vMin": v_min,
            "vMax": v_max,
            "invZMin": d_min,
            "invZMax": d_max,
        },
        "scaleLogMin": s_min,
        "scaleLogMax": s_max,
        "depthRange": {
            "min": round(q_min, 4),
            "focus": round(focus_depth, 4),
            "max": round(q_max, 4),
        },
        "maxOffset": list(max_offset_override) if max_offset_override else [max_lat_m, max_lat_m, max_med_m],
        "rawBytes": len(raw_soa),
        "quality": q_preset_key if q_preset_key in QUALITY_PRESETS else str(quality or "balanced").lower(),
        "lodOrdered": True,
        "tierOffsets": tier_offsets,
        "compressedSoaBytes": len(compressed_soa),
    }
    if extra_meta:
        meta.update(extra_meta)
    header_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    blob = VBSPLAT_MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + compressed_soa
    meta["compressedBytes"] = len(blob)
    return blob, meta


def decode_image_for_sharp(image_path: Path, focal_mode: str = "auto") -> tuple[np.ndarray, float, float]:
    """Decode RGB uint8 array + calibrated focal length on CPU before GPU stage."""
    return _load_rgb_and_focal(image_path, focal_mode=focal_mode)


def predict_raw_splats_from_rgb(
    img_rgb: np.ndarray,
    f_px: float,
    f_35mm: float,
    *,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run neural 3D Gaussian prediction ONLY (no gzip packing) and immediately flush CUDA activation cache."""
    global _SHARP_LAST_USED
    t0 = time.perf_counter()
    _emit_spatial_cb(
        progress_cb,
        subStage="loading_model",
        stage="Đang nạp mô hình Apple ML-SHARP...",
        inferRatio=0.08,
        stepIndex=1,
        stepTotal=4,
    )
    predictor, device = _get_or_load_predictor()

    import torch
    import torch.nn.functional as F
    from sharp.utils.gaussians import unproject_gaussians

    height, width = img_rgb.shape[:2]
    internal_shape = (1536, 1536)

    _emit_spatial_cb(
        progress_cb,
        subStage="sharp_infer",
        stage=f"Đang suy luận 3D Gaussians ({width}x{height})...",
        inferRatio=0.28,
        stepIndex=2,
        stepTotal=4,
    )
    with torch.inference_mode():
        image_pt = torch.from_numpy(np.ascontiguousarray(img_rgb)).float().to(device).permute(2, 0, 1) / 255.0
        disparity_factor = torch.tensor([f_px / float(width)], dtype=torch.float32, device=device)
        try:
            image_resized_pt = F.interpolate(
                image_pt[None],
                size=(internal_shape[1], internal_shape[0]),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).clamp_(0.0, 1.0)
        except TypeError:
            image_resized_pt = F.interpolate(
                image_pt[None],
                size=(internal_shape[1], internal_shape[0]),
                mode="bilinear",
                align_corners=True,
            )
        del image_pt
        gaussians_ndc = predictor(image_resized_pt, disparity_factor)
        del image_resized_pt

        _emit_spatial_cb(
            progress_cb,
            subStage="unproject_gaussians",
            stage="Đang chiếu điểm 3D & trích xuất tensor...",
            inferRatio=0.68,
            stepIndex=3,
            stepTotal=4,
        )
        intrinsics = torch.tensor(
            [
                [f_px, 0.0, width / 2.0, 0.0],
                [0.0, f_px, height / 2.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=torch.float32,
            device=device,
        )
        intrinsics_resized = intrinsics.clone()
        intrinsics_resized[0] *= internal_shape[0] / float(width)
        intrinsics_resized[1] *= internal_shape[1] / float(height)

        gaussians = unproject_gaussians(
            gaussians_ndc,
            torch.eye(4, dtype=torch.float32, device=device),
            intrinsics_resized,
            internal_shape,
        )
        del gaussians_ndc

        xyz_np = gaussians.mean_vectors.flatten(0, 1).detach().cpu().numpy()
        scales_np = gaussians.singular_values.flatten(0, 1).detach().cpu().numpy()
        quats_np = gaussians.quaternions.flatten(0, 1).detach().cpu().numpy()
        colors_np = gaussians.colors.flatten(0, 1).detach().cpu().numpy()
        opa_np = gaussians.opacities.flatten(0, 1).detach().cpu().numpy()
        del gaussians

    if device.type == "cuda":
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    _SHARP_LAST_USED = time.monotonic()
    _schedule_idle_vram_offload()
    infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "xyz": xyz_np,
        "scales": scales_np,
        "quats": quats_np,
        "colors": colors_np,
        "opacities": opa_np,
        "width": width,
        "height": height,
        "f_px": f_px,
        "f_35mm": f_35mm,
        "device": str(device.type),
        "infer_ms": infer_ms,
    }


def pack_raw_splats_result(
    raw_pred: dict[str, Any],
    quality: str = "balanced",
    *,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """CPU-bound quantization + gzip packing (can run in parallel thread pool while GPU predicts next photo)."""
    t_pack = time.perf_counter()
    _emit_spatial_cb(
        progress_cb,
        subStage="packing_vbsplat",
        stage="Đang lượng tử hóa & nén .vbsplat...",
        inferRatio=0.86,
        stepIndex=4,
        stepTotal=4,
    )
    blob, meta = pack_vbsplat_bytes(
        xyz=raw_pred["xyz"],
        scales=raw_pred["scales"],
        quats=raw_pred["quats"],
        colors_linear=raw_pred["colors"],
        opacities=raw_pred["opacities"],
        width=raw_pred["width"],
        height=raw_pred["height"],
        f_px=raw_pred["f_px"],
        f_35mm=raw_pred["f_35mm"],
        quality=quality,
    )
    meta["device"] = raw_pred["device"]
    meta["inferMs"] = raw_pred["infer_ms"]
    meta["packMs"] = round((time.perf_counter() - t_pack) * 1000.0, 1)
    _trim_host_and_cuda_memory()
    _emit_spatial_cb(
        progress_cb,
        subStage="packed_vbsplat",
        stage="Đã đóng gói xong cảnh 3D (.vbsplat)",
        inferRatio=1.0,
        stepIndex=4,
        stepTotal=4,
        splats=int(meta.get("numSplats") or 0),
    )
    return blob, meta


def generate_vbsplat_from_image_path(
    image_path: Path,
    *,
    quality: str = "balanced",
    focal_mode: str = "auto",
    hd_boost: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Run Apple ML-SHARP on `image_path` and return `(vbsplat_bytes, metadata_dict)`."""
    img_rgb, f_px, f_35mm = decode_image_for_sharp(image_path, focal_mode=focal_mode)
    q_norm = str(quality or "balanced").strip().lower()
    if q_norm == "max":
        q_norm = "native_max"
    eff_quality = "hd_boost" if (hd_boost and q_norm != "native_max") else q_norm
    if hd_boost or eff_quality == "hd_boost":
        # Halo-free micro-contrast edge enhancement before neural 3D unprojection
        pil_boosted = Image.fromarray(img_rgb).filter(ImageFilter.UnsharpMask(radius=1.15, percent=68, threshold=2))
        img_rgb = np.asarray(pil_boosted, dtype=np.uint8)
    raw_pred = predict_raw_splats_from_rgb(img_rgb, f_px, f_35mm)
    blob, meta = pack_raw_splats_result(raw_pred, quality=eff_quality)
    meta["hdBoost"] = bool(hd_boost or eff_quality == "hd_boost")
    return blob, meta


# ============================================================================
# SHARED OCCLUSION & LAMA HD INPAINTING HELPERS (FOR TEMPORAL LDV VIDEO 3D)
# ============================================================================
_LAMA_LOCK = threading.Lock()
_LAMA_MODEL: Any = None
_LAMA_UNAVAILABLE = False


def _get_or_load_lama_inpainter() -> Any | None:
    global _LAMA_MODEL, _LAMA_UNAVAILABLE
    if _LAMA_UNAVAILABLE:
        return None
    with _LAMA_LOCK:
        if _LAMA_MODEL is not None:
            try:
                import torch
                dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                if hasattr(_LAMA_MODEL, "model") and hasattr(_LAMA_MODEL.model, "to"):
                    _LAMA_MODEL.model.to(dev)
                    _LAMA_MODEL.device = dev
            except Exception:
                pass
            return _LAMA_MODEL
        if _LAMA_UNAVAILABLE:
            return None
        try:
            if importlib.util.find_spec("simple_lama_inpainting") is None:
                subprocess.check_call(
                    [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "--no-deps", "simple-lama-inpainting"],
                )
                importlib.invalidate_caches()
            import torch
            from simple_lama_inpainting import SimpleLama

            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            lama = SimpleLama(device=dev)
            if hasattr(lama, "model") and hasattr(lama.model, "to"):
                lama.model.to(dev)
                lama.device = dev
            _LAMA_MODEL = lama
            logger.info("[Spatial-3D] LaMa AI Inpainter ready on %s", dev)
            return _LAMA_MODEL
        except Exception as exc:
            logger.warning("[Spatial-3D] LaMa inpainter unavailable, using fast GPU/NumPy fallback: %s", exc)
            _LAMA_UNAVAILABLE = True
            return None


def _numpy_depth_smooth_and_occlusion_pull(
    rgb_arr: np.ndarray,
    d_in: np.ndarray,
    radius_px: int = 84,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Pure-NumPy equivalent of `_gpu_depth_smooth_and_occlusion_pull` for CPU-only / test environments without PyTorch."""
    d_2d = np.asarray(d_in, dtype=np.float32)
    if d_2d.ndim == 4:
        d_2d = d_2d[0, 0]
    elif d_2d.ndim == 3:
        d_2d = d_2d[0]
    h, w = d_2d.shape[:2]
    rgb_f = np.asarray(rgb_arr, dtype=np.float32) / 255.0

    pad_d = np.pad(d_2d, 2, mode="edge")
    pad_c = np.pad(rgb_f, ((2, 2), (2, 2), (0, 0)), mode="edge")
    acc = np.zeros_like(d_2d)
    wsum = np.zeros_like(d_2d)
    inv_2d2 = -0.5 / (0.040 * 0.040)
    inv_2c2 = -0.5 / (0.052 * 0.052)
    inv_2s2 = -0.5 / (1.35 * 1.35)
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            nb_d = pad_d[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]
            nb_c = pad_c[2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]
            dd = nb_d - d_2d
            cd2 = np.mean((nb_c - rgb_f) ** 2, axis=2)
            wt = math.exp((dx * dx + dy * dy) * inv_2s2) * np.exp(dd * dd * inv_2d2 + cd2 * inv_2c2)
            acc += nb_d * wt
            wsum += wt
    d_smooth = acc / np.maximum(wsum, 1e-6)

    p5 = np.pad(d_smooth, 2, mode="edge")
    nb5 = [p5[r : r + h, c : c + w] for r in range(5) for c in range(5)]
    d_min_5 = np.minimum.reduce(nb5)

    p3 = np.pad(d_smooth, 1, mode="edge")
    nb3 = [p3[r : r + h, c : c + w] for r in range(3) for c in range(3)]
    d_min_3 = np.minimum.reduce(nb3)
    d_max_3 = np.maximum.reduce(nb3)

    fg_cliff = (d_smooth - d_min_5) > 0.036
    mid_air_bridge = ((d_max_3 - d_min_3) > 0.082) & (d_smooth < d_max_3 - 0.020) & (d_smooth > d_min_3 + 0.020)

    def _dilate_bool(m: np.ndarray, r_px: int = 1) -> np.ndarray:
        cur = m
        for _ in range(r_px):
            pm = np.pad(cur, 1, mode="edge")
            cur = np.logical_or.reduce([pm[ry : ry + cur.shape[0], cx : cx + cur.shape[1]] for ry in range(3) for cx in range(3)])
        return cur

    ref_bg_d = np.where(fg_cliff, d_min_5, 99.0).astype(np.float32)
    fill_zone = fg_cliff.copy()
    for _ in range(radius_px):
        pr = np.pad(ref_bg_d, 1, mode="edge")
        nb_bg = np.minimum.reduce([pr[ry : ry + h, cx : cx + w] for ry in range(3) for cx in range(3)])
        fill_zone = _dilate_bool(fill_zone, 1) & (d_smooth > nb_bg + 0.024)
        ref_bg_d = np.where(fill_zone, nb_bg, 99.0).astype(np.float32)

    fg_full = fill_zone.copy()
    ref_fg_bg = ref_bg_d.copy()
    prev_cnt = int(np.sum(fg_full))
    for step_i in range(min(320, max(h, w) // 2)):
        pr = np.pad(ref_fg_bg, 1, mode="edge")
        nb_bg = np.minimum.reduce([pr[ry : ry + h, cx : cx + w] for ry in range(3) for cx in range(3)])
        fg_full = _dilate_bool(fg_full, 1) & (d_smooth > nb_bg + 0.020)
        ref_fg_bg = np.where(fg_full, nb_bg, 99.0).astype(np.float32)
        if (step_i & 7) == 7:
            cur_cnt = int(np.sum(fg_full))
            if cur_cnt == prev_cnt:
                break
            prev_cnt = cur_cnt

    hole_for_pull = fill_zone | mid_air_bridge
    donor_exclude = fg_full | mid_air_bridge
    if float(np.mean(donor_exclude)) > 0.94:
        donor_exclude = hole_for_pull

    bg_d = np.where(donor_exclude, 99.0, d_smooth).astype(np.float32)
    bg_rgb = np.asarray(rgb_arr, dtype=np.float32).copy()
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    # Coarse 4x global flood
    ch, cw = max(8, h // 4), max(8, w // 4)
    ys_c = np.linspace(0, h - 1, ch).round().astype(np.intp)
    xs_c = np.linspace(0, w - 1, cw).round().astype(np.intp)
    c_bg_d = bg_d[np.ix_(ys_c, xs_c)].copy()
    c_bg_r = bg_rgb[np.ix_(ys_c, xs_c)].copy()
    for step_c in range(max(ch, cw) + 4):
        pd = np.pad(c_bg_d, 1, mode="edge")
        pr = np.pad(c_bg_r, ((1, 1), (1, 1), (0, 0)), mode="edge")
        bd, br = c_bg_d.copy(), c_bg_r.copy()
        for dy, dx in offsets:
            nd = pd[1 + dy : 1 + dy + ch, 1 + dx : 1 + dx + cw]
            nr = pr[1 + dy : 1 + dy + ch, 1 + dx : 1 + dx + cw]
            tk = (nd < 90.0) & (nd < bd - 1e-4)
            bd = np.where(tk, nd, bd)
            br = np.where(tk[:, :, None], nr, br)
        c_bg_d, c_bg_r = bd, br
        if (step_c & 15) == 15 and not np.any(c_bg_d >= 90.0):
            break

    up_y = np.clip(np.round(np.linspace(0, ch - 1, h)).astype(np.intp), 0, ch - 1)
    up_x = np.clip(np.round(np.linspace(0, cw - 1, w)).astype(np.intp), 0, cw - 1)
    up_bg_d = c_bg_d[np.ix_(up_y, up_x)]
    up_bg_r = c_bg_r[np.ix_(up_y, up_x)]

    for _ in range(min(48, radius_px + 6)):
        pd = np.pad(bg_d, 1, mode="edge")
        pr = np.pad(bg_rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
        bd, br = bg_d.copy(), bg_rgb.copy()
        for dy, dx in offsets:
            nd = pd[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            nr = pr[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            tk = (nd < 90.0) & (nd < bd - 1e-4)
            bd = np.where(tk, nd, bd)
            br = np.where(tk[:, :, None], nr, br)
        bg_d, bg_rgb = bd, br

    unres = bg_d >= 90.0
    bg_d = np.where(unres, up_bg_d, bg_d)
    bg_rgb = np.where(unres[:, :, None], up_bg_r, bg_rgb)
    still_unres = bg_d >= 90.0
    if np.any(still_unres):
        bg_d = np.where(still_unres, np.clip(d_smooth - 0.22, 0.0, 1.0), bg_d)

    # Full-subject continuous Layer-2 backdrop (never leave hollow interior holes behind wide or soft-bokeh subjects!)
    soft_fg = (d_smooth - up_bg_d) > 0.038
    full_backdrop_zone = fg_full | fill_zone | soft_fg | mid_air_bridge
    bg_d = np.where(full_backdrop_zone, np.minimum(bg_d, up_bg_d), bg_d)
    for _ in range(2):
        p_bd = np.pad(bg_d, 2, mode="edge")
        sm_bd = (
            p_bd[0:h, 0:w] + p_bd[0:h, 2 : 2 + w] + p_bd[0:h, 4 : 4 + w]
            + p_bd[2 : 2 + h, 0:w] + p_bd[2 : 2 + h, 2 : 2 + w] + p_bd[2 : 2 + h, 4 : 4 + w]
            + p_bd[4 : 4 + h, 0:w] + p_bd[4 : 4 + h, 2 : 2 + w] + p_bd[4 : 4 + h, 4 : 4 + w]
        ) / 9.0
        bg_d = np.where(full_backdrop_zone, sm_bd, bg_d)
    bg_d = np.where(full_backdrop_zone, np.minimum(bg_d, np.clip(d_smooth - 0.022, 0.0, 1.0)), bg_d)
    layer2_mask = full_backdrop_zone & ((d_smooth - bg_d) > 0.012)
    lama_mask = _dilate_bool(fg_full | soft_fg | mid_air_bridge, 2)
    if float(np.mean(lama_mask)) > 0.88:
        lama_mask = _dilate_bool(fill_zone | mid_air_bridge, 3)
    seeded_rgb = np.where((donor_exclude | soft_fg)[:, :, None], np.clip(np.rint(bg_rgb), 0, 255).astype(np.uint8), rgb_arr)
    return d_smooth, bg_d, seeded_rgb, layer2_mask, mid_air_bridge, lama_mask, None, None


def _run_lama_hd_inpaint(
    seed_rgb: np.ndarray,
    mask_bool: np.ndarray,
    lama: Any,
    max_inpaint_edge: int = 1280,
) -> np.ndarray:
    """Run LaMa at optimal Fourier receptive-field resolution (`<=1280px`) and blend sharply back into `seed_rgb`."""
    h, w = seed_rgb.shape[:2]
    scale = min(1.0, float(max_inpaint_edge) / float(max(1, w, h)))
    iw = max(64, int(round(w * scale / 8.0) * 8))
    ih = max(64, int(round(h * scale / 8.0) * 8))

    seed_pil = Image.fromarray(seed_rgb, mode="RGB")
    mask_pil = Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L")
    if (iw, ih) != (w, h):
        seed_in = seed_pil.resize((iw, ih), Image.Resampling.BILINEAR)
        mask_in = mask_pil.resize((iw, ih), Image.Resampling.NEAREST)
    else:
        seed_in = seed_pil
        mask_in = mask_pil

    out_pil = lama(seed_in, mask_in)
    if out_pil.size != (w, h):
        out_pil = out_pil.resize((w, h), Image.Resampling.LANCZOS)
    out_arr = np.asarray(out_pil.convert("RGB"), dtype=np.uint8)
    res = seed_rgb.copy()
    res[mask_bool] = out_arr[mask_bool]
    return res


# ============================================================================
# TEMPORAL 2-LAYER 16-BIT LAYERED DEPTH VIDEO ENGINE (`LDV 2x2` -> H.264 `-crf 12`)
#   - Stage 1: DA3-Large Sliding-Window Streaming (or Depth-Anything-V2-Large)
#   - Stage 2: Bidirectional Optical-Flow Real-Background Harvesting + Keyframe LaMa
#   - Stage 3: Luma-Linear 16-bit 2x2 Quadrant Atlas (`TL=L1_Coarse`, `TR=L2_Disp`,
#              `BL=L2_RGB`, `BR=L1_Fine + 12x12 LDV Signature`)
# ============================================================================
_DEPTH_VIDEO_LOCK = threading.Lock()
_DEPTH_VIDEO_PIPE: tuple[Any, Any, str] | None = None
_DEPTH_VIDEO_DEVICE: str = "cpu"
_DEPTH_VIDEO_LAST_USED: float = 0.0
_DEPTH_VIDEO_TIMER: threading.Timer | None = None

_DA3_VIDEO_MODEL: Any = None
_DA3_VIDEO_MODEL_ID: str = ""
_DA3_VIDEO_DEVICE: str = "cpu"
_DA3_UNAVAILABLE: bool = False

DA3_REPO_GIT = "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"
DA3_VIDEO_CANDIDATES = (
    "depth-anything/DA3-LARGE-1.1",
    "depth-anything/DA3-LARGE",
    "depth-anything/da3-large",
    "depth-anything/DA3-BASE-1.1",
    "depth-anything/da3-base",
)
DEPTH_VIDEO_FALLBACK_CANDIDATES = (
    "depth-anything/Depth-Anything-V2-Large-hf",
    "depth-anything/Depth-Anything-V2-Base-hf",
    "depth-anything/Depth-Anything-V2-Small-hf",
)

LDV_STAMP_SIZE = 12  # Bottom-right 12x12 barcode: left 6px = 250, right 6px = 12


def offload_video_depth_from_vram() -> None:
    """Release DA3, video depth models, and LaMa from VRAM & host RAM to stay well under Colab's 12.7 GB RAM."""
    global _DEPTH_VIDEO_PIPE, _DEPTH_VIDEO_DEVICE, _DEPTH_VIDEO_TIMER, _DA3_VIDEO_MODEL, _DA3_VIDEO_DEVICE, _LAMA_MODEL
    with _LAMA_LOCK:
        if _LAMA_MODEL is not None:
            _LAMA_MODEL = None
    with _DEPTH_VIDEO_LOCK:
        if _DEPTH_VIDEO_TIMER is not None:
            _DEPTH_VIDEO_TIMER.cancel()
            _DEPTH_VIDEO_TIMER = None
        _DA3_VIDEO_MODEL = None
        _DA3_VIDEO_DEVICE = "cpu"
        _DEPTH_VIDEO_PIPE = None
        _DEPTH_VIDEO_DEVICE = "cpu"
    _trim_host_and_cuda_memory()


def _schedule_idle_video_depth_offload(delay_sec: float = 45.0) -> None:
    global _DEPTH_VIDEO_TIMER

    def _cb() -> None:
        if (time.monotonic() - _DEPTH_VIDEO_LAST_USED) >= (delay_sec - 1.0):
            offload_video_depth_from_vram()

    with _DEPTH_VIDEO_LOCK:
        if _DEPTH_VIDEO_TIMER is not None:
            _DEPTH_VIDEO_TIMER.cancel()
        t = threading.Timer(delay_sec, _cb)
        t.daemon = True
        t.start()
        _DEPTH_VIDEO_TIMER = t


class _Da3OptionalExportStub(types.ModuleType):
    """Lightweight stub for unused DA3 3D-export modules (`pycolmap`, `open3d`, `evo`) on Python 3.13 Colab."""

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        child_name = f"{self.__name__}.{name}"
        child = sys.modules.get(child_name)
        if child is None:
            child = _Da3OptionalExportStub(child_name)
            sys.modules[child_name] = child
        return child

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self


def _prepare_headless_da3_runtime_env() -> None:
    """Silence MoviePy/SDL2/ALSA headless audio warnings on Colab and stub missing export-only C++ packages."""
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    xdg_cur = os.environ.get("XDG_RUNTIME_DIR") or ""
    if not xdg_cur or not Path(xdg_cur).is_dir():
        xdg_dir = Path(tempfile.gettempdir()) / "vb_xdg_runtime"
        xdg_dir.mkdir(parents=True, exist_ok=True)
        try:
            xdg_dir.chmod(0o700)
        except Exception:
            pass
        os.environ["XDG_RUNTIME_DIR"] = str(xdg_dir)

    # `depth_anything_3.api` eagerly imports `.glb`/`.colmap` exporters (`pycolmap`, `open3d`, `evo`, `gsplat`)
    # even when only `model.inference(pil_frames)` depth prediction is used (`export_format=None`).
    for opt_mod in ("pycolmap", "open3d", "evo", "evo.core", "evo.core.trajectory", "gsplat"):
        root_mod = opt_mod.split(".", 1)[0]
        if root_mod not in sys.modules and importlib.util.find_spec(root_mod) is None:
            sys.modules[root_mod] = _Da3OptionalExportStub(root_mod)
        if opt_mod not in sys.modules and isinstance(sys.modules.get(root_mod), _Da3OptionalExportStub):
            sys.modules[opt_mod] = _Da3OptionalExportStub(opt_mod)


def _try_get_or_load_da3_video_model() -> tuple[Any, Any, str] | None:
    """
    Attempt to load `ByteDance-Seed/Depth-Anything-3` (`DA3-LARGE-1.1` / `DA3-LARGE`) safely with `--no-deps`
    so Colab's CUDA PyTorch is never overwritten. Returns `(da3_model, device, model_id)` or `None`.
    """
    global _DA3_VIDEO_MODEL, _DA3_VIDEO_MODEL_ID, _DA3_VIDEO_DEVICE, _DA3_UNAVAILABLE
    if _DA3_UNAVAILABLE:
        return None
    import torch
    if not torch.cuda.is_available():
        return None

    with _DEPTH_VIDEO_LOCK:
        if _DA3_VIDEO_MODEL is not None:
            if _DA3_VIDEO_DEVICE != "cuda":
                _DA3_VIDEO_MODEL.to("cuda")
                _DA3_VIDEO_DEVICE = "cuda"
            return _DA3_VIDEO_MODEL, torch.device("cuda"), _DA3_VIDEO_MODEL_ID

        try:
            with _INSTALL_LOCK:
                missing_core = [
                    pkg for mod, pkg in (
                        ("einops", "einops"),
                        ("omegaconf", "omegaconf"),
                        ("huggingface_hub", "huggingface_hub"),
                        ("safetensors", "safetensors"),
                        ("addict", "addict"),
                        ("plyfile", "plyfile"),
                        ("trimesh", "trimesh"),
                        ("e3nn", "e3nn"),
                    )
                    if importlib.util.find_spec(mod) is None
                ]
                if missing_core:
                    subprocess.check_call(
                        [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", *missing_core],
                    )
                if importlib.util.find_spec("pycolmap") is None:
                    try:
                        subprocess.check_call(
                            [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "pycolmap"],
                        )
                    except Exception:
                        pass
                if importlib.util.find_spec("depth_anything_3") is None:
                    subprocess.check_call(
                        [
                            sys.executable,
                            "-m",
                            "pip",
                            "install",
                            "-q",
                            "--no-cache-dir",
                            "--no-deps",
                            "--ignore-requires-python",
                            DA3_REPO_GIT,
                        ],
                    )
                importlib.invalidate_caches()

            _prepare_headless_da3_runtime_env()
            from depth_anything_3.api import DepthAnything3

            cache_dir = Path(tempfile.gettempdir()) / "vaultbox_models" / "da3_video"
            cache_dir.mkdir(parents=True, exist_ok=True)
            for mid in DA3_VIDEO_CANDIDATES:
                try:
                    m = DepthAnything3.from_pretrained(mid, cache_dir=str(cache_dir))
                    m.eval()
                    m.to("cuda")
                    _DA3_VIDEO_MODEL = m
                    _DA3_VIDEO_MODEL_ID = mid
                    _DA3_VIDEO_DEVICE = "cuda"
                    logger.info("[Spatial-3D] DA3-Streaming video model ready: %s (cuda)", mid)
                    return m, torch.device("cuda"), mid
                except Exception as inner_exc:
                    logger.warning("[Spatial-3D] Could not load %s: %s", mid, inner_exc)
            _DA3_UNAVAILABLE = True
            return None
        except Exception as exc:
            logger.warning("[Spatial-3D] DA3-Streaming unavailable, using Depth-Anything-V2-Large fallback: %s", exc)
            _DA3_UNAVAILABLE = True
            return None


def _get_or_load_video_depth_model() -> tuple[Any, Any, Any, str]:
    global _DEPTH_VIDEO_PIPE, _DEPTH_VIDEO_DEVICE, _DEPTH_VIDEO_LAST_USED
    with _DEPTH_VIDEO_LOCK:
        if importlib.util.find_spec("transformers") is None:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "transformers"],
            )
            importlib.invalidate_caches()

        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
        cache_dir = Path(tempfile.gettempdir()) / "vaultbox_models" / "depth_video"
        cache_dir.mkdir(parents=True, exist_ok=True)

        if _DEPTH_VIDEO_PIPE is not None:
            proc, model, mid = _DEPTH_VIDEO_PIPE
            if _DEPTH_VIDEO_DEVICE != dev_str:
                model.to(dev_str)
                _DEPTH_VIDEO_DEVICE = dev_str
            _DEPTH_VIDEO_LAST_USED = time.monotonic()
            return proc, model, torch.device(dev_str), mid

        candidates = DEPTH_VIDEO_FALLBACK_CANDIDATES if dev_str == "cuda" else DEPTH_VIDEO_FALLBACK_CANDIDATES[-1:]
        last_exc: Exception | None = None
        for mid in candidates:
            try:
                proc = AutoImageProcessor.from_pretrained(mid, cache_dir=str(cache_dir))
                model = AutoModelForDepthEstimation.from_pretrained(mid, cache_dir=str(cache_dir))
                model.eval()
                model.to(dev_str)
                _DEPTH_VIDEO_PIPE = (proc, model, mid)
                _DEPTH_VIDEO_DEVICE = dev_str
                _DEPTH_VIDEO_LAST_USED = time.monotonic()
                logger.info("[Spatial-3D] Video Depth model ready: %s (%s)", mid, dev_str)
                return proc, model, torch.device(dev_str), mid
            except Exception as exc:
                last_exc = exc
                logger.warning("[Spatial-3D] Video Depth candidate %s failed: %s", mid, exc)
        assert last_exc is not None
        raise last_exc


def _probe_video_info(video_path: Path) -> tuple[int, int, float, float]:
    """Return (width, height, fps, duration_sec) via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate:format=duration",
        "-of", "json",
        str(video_path),
    ]
    out = subprocess.check_output(cmd, text=True, timeout=20)
    info = json.loads(out or "{}")
    st = (info.get("streams") or [{}])[0]
    w = max(64, int(st.get("width") or 1280))
    h = max(64, int(st.get("height") or 720))
    r_str = str(st.get("r_frame_rate") or "24/1")
    if "/" in r_str:
        num, den = r_str.split("/", 1)
        fps = float(num) / max(float(den), 1.0)
    else:
        fps = float(r_str or 24.0)
    fps = max(8.0, min(60.0, fps))
    dur = float((info.get("format") or {}).get("duration") or 0.0)
    return w, h, fps, dur


def _align_overlap_disparity(
    prev_tail: np.ndarray,
    cur_chunk: np.ndarray,
    overlap: int,
    has_cut_in_overlap: bool = False,
) -> np.ndarray:
    """
    Affine scale-shift alignment + smooth linear cross-fade across `overlap` shared frames
    between sliding-window chunks (`DA3-Streaming` style). Resets cleanly on scene cuts.
    """
    ov = min(int(overlap), len(prev_tail), len(cur_chunk))
    if ov <= 0 or has_cut_in_overlap:
        return cur_chunk

    cur_head = cur_chunk[:ov]
    p_flat = prev_tail[-ov:].reshape(-1)[::4]
    c_flat = cur_head.reshape(-1)[::4]

    p_q20, p_med, p_q80 = [float(v) for v in np.quantile(p_flat, [0.20, 0.50, 0.80])]
    c_q20, c_med, c_q80 = [float(v) for v in np.quantile(c_flat, [0.20, 0.50, 0.80])]
    c_iqr = max(c_q80 - c_q20, 1e-4)
    p_iqr = max(p_q80 - p_q20, 1e-4)

    scale = float(np.clip(p_iqr / c_iqr, 0.45, 2.25))
    shift = p_med - scale * c_med
    aligned = cur_chunk * scale + shift

    # Smooth cross-fade across the `ov` shared frames so transition boundary has 0 flicker
    out = aligned.copy()
    for k in range(ov):
        w_prev = float(ov - k) / float(ov + 1)
        out[k] = w_prev * prev_tail[-ov + k] + (1.0 - w_prev) * aligned[k]
    return out


def pack_ldv_2x2_atlas_frame(
    disp_l1: np.ndarray,
    disp_l2: np.ndarray,
    rgb_l2: np.ndarray,
) -> np.ndarray:
    """
    Pack a `(dh, dw)` frame into a `(2*dh, 2*dw, 3)` uint8 Luma-Linear 16-bit LDV Atlas:
      - Top-Left `(0:dh, 0:dw)`:     `L1_Disp_Coarse` (`R=G=B = round(disp_l1 * 255)`)
      - Top-Right `(0:dh, dw:2*dw)`: `L2_Disp` (`R=G=B = round(disp_l2 * 255)`)
      - Bottom-Left `(dh:2*dh, 0:dw)`: `L2_RGB` (Harvested + AI-inpainted background RGB)
      - Bottom-Right `(dh:2*dh, dw:2*dw)`: `L1_Disp_Fine` (`R=G=B = round((disp_l1*255 - q_coarse + 0.5)*255)`)
        + `12x12` `[250 | 12]` self-identifying LDV barcode in bottom-right corner!
    """
    dh, dw = disp_l1.shape[:2]
    d1 = np.clip(np.asarray(disp_l1, dtype=np.float32), 0.0, 1.0)
    d2 = np.clip(np.asarray(disp_l2, dtype=np.float32), 0.0, 1.0)

    scaled_255 = d1 * 255.0
    q_coarse_f = np.rint(scaled_255)
    q_coarse = np.clip(q_coarse_f, 0.0, 255.0).astype(np.uint8)
    rem = scaled_255 - q_coarse_f  # strictly in [-0.5, +0.5]
    q_fine = np.clip(np.rint((rem + 0.5) * 255.0), 0.0, 255.0).astype(np.uint8)
    q_l2 = np.clip(np.rint(d2 * 255.0), 0.0, 255.0).astype(np.uint8)

    atlas = np.empty((dh * 2, dw * 2, 3), dtype=np.uint8)
    atlas[0:dh, 0:dw, 0] = q_coarse
    atlas[0:dh, 0:dw, 1] = q_coarse
    atlas[0:dh, 0:dw, 2] = q_coarse

    atlas[0:dh, dw : 2 * dw, 0] = q_l2
    atlas[0:dh, dw : 2 * dw, 1] = q_l2
    atlas[0:dh, dw : 2 * dw, 2] = q_l2

    atlas[dh : 2 * dh, 0:dw] = np.asarray(rgb_l2, dtype=np.uint8)

    atlas[dh : 2 * dh, dw : 2 * dw, 0] = q_fine
    atlas[dh : 2 * dh, dw : 2 * dw, 1] = q_fine
    atlas[dh : 2 * dh, dw : 2 * dw, 2] = q_fine

    # Stamp 12x12 self-describing LDV marker (aligned to even YUV420 macroblock edges)
    st = min(LDV_STAMP_SIZE, dh // 2, dw // 2)
    half_st = max(2, st // 2)
    y0 = 2 * dh - st
    x0 = 2 * dw - 2 * half_st
    atlas[y0 : 2 * dh, x0 : x0 + half_st] = 250
    atlas[y0 : 2 * dh, x0 + half_st : 2 * dw] = 12
    return atlas


def unpack_ldv_2x2_atlas_frame(atlas: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Decode `(disp_l1_16bit, disp_l2, rgb_l2, is_valid_ldv)` from a `(2*dh, 2*dw, 3)` LDV frame."""
    ah, aw = atlas.shape[:2]
    dh, dw = ah // 2, aw // 2
    st = min(LDV_STAMP_SIZE, dh // 2, dw // 2)
    half_st = max(2, st // 2)
    left_bar = float(atlas[ah - half_st : ah, aw - 2 * half_st : aw - half_st, 1].mean())
    right_bar = float(atlas[ah - half_st : ah, aw - half_st : aw, 1].mean())
    is_ldv = (left_bar > 195.0) and (right_bar < 65.0)

    c_luma = atlas[0:dh, 0:dw, 1].astype(np.float32) / 255.0
    f_luma = atlas[dh:ah, dw:aw, 1].astype(np.float32) / 255.0
    # Zero out fine residual under the tiny 12x12 corner barcode so corner depth stays exact
    f_luma[dh - st : dh, dw - 2 * half_st : dw] = 0.5
    disp_l1 = np.clip(c_luma + (f_luma - 0.5) / 255.0, 0.0, 1.0)
    disp_l2 = atlas[0:dh, dw:aw, 1].astype(np.float32) / 255.0
    rgb_l2 = atlas[dh:ah, 0:dw].copy()
    return disp_l1, disp_l2, rgb_l2, is_ldv


def _numpy_synthesize_temporal_background_subvideo(
    rgb_seq: list[np.ndarray],
    disp_seq: list[np.ndarray],
    cut_flags: list[bool],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Pure-NumPy temporal background harvesting for CPU-only / PyTorch-free test environments."""
    t_len = len(rgb_seq)
    if t_len == 0:
        return [], []
    shot_id = [0] * t_len
    cur_s = 0
    for i in range(1, t_len):
        if cut_flags[i]:
            cur_s += 1
        shot_id[i] = cur_s

    fg_masks: list[np.ndarray] = []
    bg_disps: list[np.ndarray] = []
    seed_rgbs: list[np.ndarray] = []
    for rgb, d in zip(rgb_seq, disp_seq):
        _, bg_d, seeded_r, l2_m, _, _, _, _ = _numpy_depth_smooth_and_occlusion_pull(rgb, d, radius_px=36)
        fg_m = (d - bg_d) > 0.030
        fg_masks.append(fg_m | l2_m)
        bg_disps.append(bg_d)
        seed_rgbs.append(seeded_r)

    out_rgbs: list[np.ndarray] = []
    deltas = (-16, -10, -5, 5, 10, 16)
    for ti in range(t_len):
        occ = fg_masks[ti]
        if not np.any(occ):
            out_rgbs.append(rgb_seq[ti].copy())
            continue
        acc = np.zeros_like(rgb_seq[ti], dtype=np.float32)
        wsum = np.zeros(occ.shape, dtype=np.float32)
        for dt_s in deltas:
            tj = ti + dt_s
            if tj < 0 or tj >= t_len or shot_id[tj] != shot_id[ti]:
                continue
            vis_j = ~fg_masks[tj] & (disp_seq[tj] <= bg_disps[ti] + 0.14)
            if not np.any(vis_j):
                continue
            wt = 1.0 / (1.0 + abs(dt_s) * 0.12)
            wf = vis_j.astype(np.float32) * wt
            acc += rgb_seq[tj].astype(np.float32) * wf[:, :, None]
            wsum += wf
        hit = wsum > 1e-3
        harv = np.where(hit[:, :, None], np.clip(np.rint(acc / np.maximum(wsum[:, :, None], 1e-4)), 0, 255).astype(np.uint8), seed_rgbs[ti])
        out_rgbs.append(np.where(occ[:, :, None], harv, rgb_seq[ti]))
    return bg_disps, out_rgbs


def _synthesize_temporal_background_subvideo(
    rgb_seq: list[np.ndarray],
    disp_seq: list[np.ndarray],
    cut_flags: list[bool],
    device: Any,
    lama: Any | None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Recover temporally flicker-free `(l2_disp_seq, l2_rgb_seq)` for a sub-video window:
      1. Extracts foreground silhouettes & globally propagates background depth `l2_disp` on GPU.
      2. Bidirectional Real-Pixel Temporal Background Harvesting: estimates global background translation
         `(dx, dy)` across past & future frames within the same shot and warps genuinely visible background
         pixels into areas currently occluded by moving actors/limbs!
      3. Keyframe LaMa HD Inpainting + temporal propagation fills any static unrevealed occlusion zones.
    """
    if importlib.util.find_spec("torch") is None:
        return _numpy_synthesize_temporal_background_subvideo(rgb_seq, disp_seq, cut_flags)

    import torch
    import torch.nn.functional as F

    t_len = len(rgb_seq)
    if t_len == 0:
        return [], []
    dh, dw = disp_seq[0].shape[:2]

    # Segment indices into shot-consistent ranges (never harvest pixels across a scene cut!)
    shot_id = [0] * t_len
    cur_shot = 0
    for idx in range(1, t_len):
        if cut_flags[idx]:
            cur_shot += 1
        shot_id[idx] = cur_shot

    with torch.inference_mode():
        d_t = torch.from_numpy(np.stack(disp_seq, axis=0)).to(device=device, dtype=torch.float32).unsqueeze(1)  # (T,1,H,W)
        rgb_t = torch.from_numpy(np.stack(rgb_seq, axis=0)).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)  # (T,3,H,W)

        d_min_5 = -F.max_pool2d(-F.pad(d_t, (3, 3, 3, 3), mode="replicate"), kernel_size=7, stride=1)
        fg_cliff = (d_t - d_min_5) > 0.036

        # Expand foreground mask across FULL moving subject body (never stop halfway at 65px creating blocky cliffs!),
        # while keeping local cliff reference `ref_bg` so limb-over-body (e.g. hand on thigh) stops cleanly at the limb!
        max_fg_iters = min(260, max(dh, dw) // 2)
        fg_mask = fg_cliff.clone()
        ref_bg = torch.where(fg_cliff, d_min_5, torch.full_like(d_t, 99.0))
        prev_fg_sum = int(fg_mask.sum().item())
        for step_f in range(max_fg_iters):
            nb_bg = -F.max_pool2d(-F.pad(ref_bg, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
            exp_m = F.max_pool2d(fg_mask.float(), kernel_size=3, stride=1, padding=1) > 0.5
            fg_mask = exp_m & (d_t > nb_bg + 0.024)
            ref_bg = torch.where(fg_mask, nb_bg, torch.full_like(d_t, 99.0))
            if (step_f & 7) == 7:
                cur_fg_sum = int(fg_mask.sum().item())
                if cur_fg_sum == prev_fg_sum:
                    break
                prev_fg_sum = cur_fg_sum

        # Dilate foreground mask 4px outward so silhouette motion blur never contaminates harvested background!
        fg_dilated = F.max_pool2d(fg_mask.float(), kernel_size=9, stride=1, padding=4) > 0.5
        for ti in range(t_len):
            if float(fg_dilated[ti].float().mean().item()) > 0.88:
                fg_dilated[ti] = F.max_pool2d(fg_cliff[ti : ti + 1].float(), kernel_size=9, stride=1, padding=4)[0] > 0.5

        # Boundary-Locked 5-Level Multi-Scale Harmonic Push-Pull Interpolation:
        # Preserves LOCAL unoccluded background (e.g. skin thigh right under a hand, room wall right behind outer torso)
        # with 100% C1-smooth depth & color — completely eliminating blocky rectangular towers and dark-wall bleeding!
        valid_w0 = (~fg_dilated).float()
        wd0 = d_t * valid_w0
        wr0 = rgb_t * valid_w0

        pyr_wd = [wd0]
        pyr_wr = [wr0]
        pyr_w = [valid_w0]
        cur_h, cur_w = dh, dw
        for _ in range(5):
            cur_h = max(4, (cur_h + 1) // 2)
            cur_w = max(4, (cur_w + 1) // 2)
            pyr_wd.append(F.interpolate(pyr_wd[-1], size=(cur_h, cur_w), mode="area"))
            pyr_wr.append(F.interpolate(pyr_wr[-1], size=(cur_h, cur_w), mode="area"))
            pyr_w.append(F.interpolate(pyr_w[-1], size=(cur_h, cur_w), mode="area"))

        # Diffuse at coarsest level so 100% of pixels have positive weight even behind wide close-up actors
        c_wd, c_wr, c_w = pyr_wd[-1], pyr_wr[-1], pyr_w[-1]
        for _ in range(12):
            c_wd = F.avg_pool2d(F.pad(c_wd, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
            c_wr = F.avg_pool2d(F.pad(c_wr, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
            c_w = F.avg_pool2d(F.pad(c_w, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)

        rec_d = c_wd / torch.clamp(c_w, min=1e-5)
        rec_r = c_wr / torch.clamp(c_w, min=1e-5)
        still_zero = c_w <= 1e-5
        if bool(still_zero.any().item()):
            rec_d = torch.where(still_zero, torch.clamp(F.interpolate(d_t, size=rec_d.shape[2:], mode="area") - 0.18, min=0.0), rec_d)
            rec_r = torch.where(still_zero.expand_as(rec_r), F.interpolate(rgb_t, size=rec_r.shape[2:], mode="area"), rec_r)

        # Pull smooth harmonic solution back up to full `(dh, dw)` resolution
        for lvl in range(len(pyr_w) - 2, -1, -1):
            lh, lw = pyr_w[lvl].shape[2:]
            up_d = F.interpolate(rec_d, size=(lh, lw), mode="bilinear", align_corners=False)
            up_r = F.interpolate(rec_r, size=(lh, lw), mode="bilinear", align_corners=False)
            w_l = pyr_w[lvl]
            alpha_l = torch.clamp(w_l / 0.35, 0.0, 1.0)
            fine_d = pyr_wd[lvl] / torch.clamp(w_l, min=1e-4)
            fine_r = pyr_wr[lvl] / torch.clamp(w_l, min=1e-4)
            rec_d = alpha_l * fine_d + (1.0 - alpha_l) * up_d
            rec_r = alpha_l * fine_r + (1.0 - alpha_l) * up_r

        bg_seed_r = rec_r
        bg_d = torch.where(fg_dilated, torch.minimum(rec_d, torch.clamp(d_t - 0.025, min=0.0)), d_t)
        # Smooth `bg_d` with 9x9 separable filter so Layer-2 mesh has zero sharp steps or Z-buffer combs!
        bg_d = F.avg_pool2d(F.pad(bg_d, (4, 4, 4, 4), mode="replicate"), kernel_size=9, stride=1)
        bg_d = torch.minimum(bg_d, torch.clamp(d_t - 0.018, min=0.0))

        # Temporal smoothing on `bg_d` within each shot so Layer-2 background mesh never breathes
        for ti in range(1, t_len):
            if shot_id[ti] == shot_id[ti - 1]:
                bg_d[ti] = 0.62 * bg_d[ti] + 0.38 * bg_d[ti - 1]

        # Downsampled luma for ultra-fast integer translation camera-motion alignment between frames
        luma_low = F.interpolate(
            rgb_t[:, 0:1] * 0.299 + rgb_t[:, 1:2] * 0.587 + rgb_t[:, 2:3] * 0.114,
            size=(max(24, dh // 4), max(24, dw // 4)),
            mode="area",
        )
        bg_valid_low = F.interpolate((~fg_dilated).float(), size=luma_low.shape[2:], mode="nearest") > 0.5

        def _estimate_bg_shift_px(t_src: int, t_ref: int) -> tuple[int, int]:
            # Coarse 4x search in [-6..+6] (~[-24..+24] full-res pixels) on unoccluded background
            la = luma_low[t_ref, 0]
            lb = luma_low[t_src, 0]
            ma = bg_valid_low[t_ref, 0]
            mb = bg_valid_low[t_src, 0]
            lh, lw = la.shape
            best_err = 1e9
            best_dx, best_dy = 0, 0
            for cy in range(-5, 6, 2):
                y1a, y2a = max(0, cy), min(lh, lh + cy)
                y1b, y2b = max(0, -cy), min(lh, lh - cy)
                if y2a - y1a < 8:
                    continue
                for cx in range(-5, 6, 2):
                    x1a, x2a = max(0, cx), min(lw, lw + cx)
                    x1b, x2b = max(0, -cx), min(lw, lw - cx)
                    if x2a - x1a < 8:
                        continue
                    m_ov = ma[y1a:y2a, x1a:x2a] & mb[y1b:y2b, x1b:x2b]
                    cnt = int(m_ov.sum().item())
                    if cnt < 32:
                        continue
                    err = float(torch.abs(la[y1a:y2a, x1a:x2a][m_ov] - lb[y1b:y2b, x1b:x2b][m_ov]).mean().item())
                    if err < best_err:
                        best_err = err
                        best_dx, best_dy = cx * 4, cy * 4
            return best_dx, best_dy

        # Bidirectional Real-Pixel Temporal Background Harvesting across past & future frames!
        harvest_acc = torch.zeros_like(rgb_t)
        harvest_w = torch.zeros_like(d_t)
        temporal_deltas = (-24, -16, -10, -5, 5, 10, 16, 24)

        for ti in range(t_len):
            occ_i = fg_dilated[ti, 0]
            if not bool(occ_i.any().item()):
                continue
            for dt_step in temporal_deltas:
                tj = ti + dt_step
                if tj < 0 or tj >= t_len or shot_id[tj] != shot_id[ti]:
                    continue
                dx, dy = _estimate_bg_shift_px(tj, ti)
                # Shift donor frame `tj` by `(dx, dy)` onto `ti`
                y1_dst, y2_dst = max(0, dy), min(dh, dh + dy)
                y1_src, y2_src = max(0, -dy), min(dh, dh - dy)
                x1_dst, x2_dst = max(0, dx), min(dw, dw + dx)
                x1_src, x2_src = max(0, -dx), min(dw, dw - dx)
                if (y2_dst - y1_dst) < 8 or (x2_dst - x1_dst) < 8:
                    continue

                donor_vis = ~fg_dilated[tj, 0, y1_src:y2_src, x1_src:x2_src]
                donor_d = d_t[tj, 0, y1_src:y2_src, x1_src:x2_src]
                target_bg_d = bg_d[ti, 0, y1_dst:y2_dst, x1_dst:x2_dst]
                # Accept donor pixel only if it wasn't occluded in `tj` AND sits near background depth!
                valid_hit = donor_vis & (donor_d <= target_bg_d + 0.14)
                if not bool(valid_hit.any().item()):
                    continue

                w_time = 1.0 / (1.0 + abs(dt_step) * 0.12)
                hit_f = valid_hit.float() * w_time
                harvest_acc[ti, :, y1_dst:y2_dst, x1_dst:x2_dst] += rgb_t[tj, :, y1_src:y2_src, x1_src:x2_src] * hit_f.unsqueeze(0)
                harvest_w[ti, 0, y1_dst:y2_dst, x1_dst:x2_dst] += hit_f

        has_harvest = harvest_w > 1e-3
        harvested_rgb = torch.where(
            has_harvest.expand_as(rgb_t),
            harvest_acc / torch.clamp(harvest_w, min=1e-4),
            bg_seed_r,
        )
        # Outside `fg_dilated`, Layer-2 uses exact real background pixels from frame `ti`!
        l2_rgb_t = torch.where(fg_dilated.expand_as(rgb_t), harvested_rgb, rgb_t)
        still_static_hole = fg_dilated & (~has_harvest)

        l2_disp_np = [bg_d[i, 0].detach().cpu().numpy() for i in range(t_len)]
        l2_rgb_np = [
            l2_rgb_t[i].permute(1, 2, 0).clamp(0, 255).round().to(torch.uint8).cpu().numpy()
            for i in range(t_len)
        ]
        static_holes_np = [still_static_hole[i, 0].detach().cpu().numpy() for i in range(t_len)]
        del d_t, rgb_t, bg_d, bg_seed_r, harvest_acc, harvest_w, l2_rgb_t

    # 3. Keyframe LaMa HD Inpainting for static unrevealed holes (every 12th frame + temporal EMA lock)
    if lama is not None:
        last_inpainted_patch: np.ndarray | None = None
        last_shot = -1
        for ti in range(t_len):
            hole_m = static_holes_np[ti]
            hole_cnt = int(np.sum(hole_m))
            if hole_cnt < 48:
                continue
            if shot_id[ti] != last_shot or last_inpainted_patch is None or (ti % 12) == 0:
                try:
                    last_inpainted_patch = _run_lama_hd_inpaint(l2_rgb_np[ti], hole_m, lama, max_inpaint_edge=960)
                    last_shot = shot_id[ti]
                except Exception:
                    last_inpainted_patch = None
            if last_inpainted_patch is not None:
                cur_frame = l2_rgb_np[ti].copy()
                cur_frame[hole_m] = np.clip(
                    np.rint(0.78 * last_inpainted_patch[hole_m].astype(np.float32) + 0.22 * cur_frame[hole_m].astype(np.float32)),
                    0,
                    255,
                ).astype(np.uint8)
                l2_rgb_np[ti] = cur_frame

    # Gentle temporal stabilization on `l2_rgb_np` inside occluded regions for zero flicker
    for ti in range(1, t_len):
        if shot_id[ti] == shot_id[ti - 1]:
            m_occ = static_holes_np[ti]
            if np.any(m_occ):
                blended = np.clip(
                    np.rint(0.62 * l2_rgb_np[ti].astype(np.float32) + 0.38 * l2_rgb_np[ti - 1].astype(np.float32)),
                    0,
                    255,
                ).astype(np.uint8)
                l2_rgb_np[ti][m_occ] = blended[m_occ]

    return l2_disp_np, l2_rgb_np


def generate_video_depth_mp4_from_path(
    video_path: Path,
    out_mp4_path: Path,
    *,
    max_fps: float = 24.0,
    max_long_edge: int = 768,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """
    Generate a 2-Layer 16-bit Layered Depth Video (`LDV 2x2`, H.264 `-crf 12`) companion stream on Colab T4:
      - Stage 1: Sliding-Window `DA3-Large` (with affine overlap alignment & OOM auto-backoff) or
        `Depth-Anything-V2-Large` + GPU 3x3 RGB-guided Joint Bilateral silhouette sharpening.
      - Stage 2: Sub-video (`40` frames) Bidirectional Optical-Flow Real-Background Harvesting + Keyframe LaMa.
      - Stage 3: Encodes `(2*dw) x (2*dh)` Luma-Linear 16-bit 2x2 Atlas (`spatial3d.depth.mp4`).
    """
    global _DEPTH_VIDEO_LAST_USED
    t0 = time.perf_counter()
    offload_sharp_from_vram()

    _emit_spatial_cb(
        progress_cb,
        subStage="probing_video",
        stage="Đang phân tích thông số Video & nạp mô hình 3D...",
        inferRatio=0.02,
        framesDone=0,
        framesTotal=0,
    )
    orig_w, orig_h, src_fps, dur_sec = _probe_video_info(video_path)
    import torch
    import torch.nn.functional as F

    da3_bundle = _try_get_or_load_da3_video_model()
    v2_proc: Any = None
    v2_model: Any = None
    if da3_bundle is not None:
        da3_model, device, depth_model_id = da3_bundle
        use_da3 = True
    else:
        da3_model = None
        v2_proc, v2_model, device, depth_model_id = _get_or_load_video_depth_model()
        use_da3 = False

    lama = _get_or_load_lama_inpainter() if device.type == "cuda" else None

    eff_max_edge = max(256, int(max_long_edge or 768))
    if device.type != "cuda":
        eff_max_edge = min(eff_max_edge, 512)
    target_fps = round(min(src_fps, max_fps if device.type == "cuda" else 12.0), 3)
    est_total_frames = max(1, int(round(dur_sec * target_fps))) if dur_sec > 0 else 0
    scale = min(1.0, float(eff_max_edge) / float(max(orig_w, orig_h)))
    dw = max(64, int(round(orig_w * scale / 4.0) * 4))
    dh = max(64, int(round(orig_h * scale / 4.0) * 4))
    atlas_w, atlas_h = dw * 2, dh * 2

    def _emit_vid_prog(
        sub_stage: str,
        stage_lbl: str,
        work_frames: float,
        *,
        infer_ratio_override: float | None = None,
    ) -> None:
        tot_f = max(est_total_frames, int(round(work_frames))) if est_total_frames > 0 else 0
        done_f = max(0, int(round(work_frames)))
        elapsed_s = max(0.05, time.perf_counter() - t0)
        cur_fps = round(work_frames / elapsed_s, 2) if (work_frames >= 2 and elapsed_s >= 0.4) else 0.0
        eta_s = round((tot_f - done_f) / max(0.1, cur_fps), 1) if (tot_f > done_f and cur_fps > 0.05) else 0.0
        if infer_ratio_override is not None:
            ratio = max(0.0, min(1.0, float(infer_ratio_override)))
        elif tot_f > 0:
            ratio = max(0.04, min(0.95, 0.04 + 0.91 * (work_frames / float(tot_f))))
        else:
            ratio = min(0.90, 0.08 + 0.78 * (1.0 - math.exp(-work_frames / 120.0)))
        _emit_spatial_cb(
            progress_cb,
            subStage=sub_stage,
            stage=stage_lbl,
            framesDone=done_f,
            framesTotal=tot_f,
            fps=cur_fps,
            etaSeconds=eta_s,
            inferRatio=round(ratio, 3),
            modelName=str(depth_model_id),
        )

    _emit_vid_prog("loading_model", f"Đã nạp {depth_model_id} · Đang giải mã Video ({dw}x{dh} @ {target_fps:g}fps)...", 0.0, infer_ratio_override=0.04)

    dec_cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        "-vf", f"fps={target_fps},scale={dw}:{dh}:flags=bicubic",
        "-pix_fmt", "rgb24",
        "-f", "rawvideo",
        "pipe:1",
    ]
    enc_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{atlas_w}x{atlas_h}",
        "-r", str(target_fps),
        "-i", "pipe:0",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "fast" if device.type == "cuda" else "veryfast",
        "-crf", "12" if device.type == "cuda" else "15",
        "-g", "15",
        "-bf", "0",
        "-movflags", "+faststart",
        "-an",
        str(out_mp4_path),
    ]

    frame_bytes = dw * dh * 3
    dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    da3_chunk_size = 14
    da3_overlap = 4
    subvideo_len = 24 if device.type == "cuda" else 12

    prev_da3_tail: np.ndarray | None = None
    prev_da3_tail_pil: list[Image.Image] = []
    ema_depth: np.ndarray | None = None
    prev_luma: np.ndarray | None = None
    smooth_lo: float | None = None
    smooth_hi: float | None = None
    total_frames = 0

    def _refine_joint_bilateral_gpu(rgb_list: list[np.ndarray], raw_disp_np: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            pred = torch.from_numpy(raw_disp_np).to(device=device, dtype=torch.float32).unsqueeze(1)
            rgb_bt = (
                torch.from_numpy(np.stack(rgb_list, axis=0))
                .to(device=device, dtype=torch.float32)
                .permute(0, 3, 1, 2)
                / 255.0
            )
            p_lo = torch.quantile(pred.flatten(1), 0.015, dim=1).view(-1, 1, 1, 1)
            p_hi = torch.quantile(pred.flatten(1), 0.985, dim=1).view(-1, 1, 1, 1)
            pred_n = torch.clamp((pred - p_lo) / torch.clamp(p_hi - p_lo, min=1e-5), 0.0, 1.0)
            pad_d = F.pad(pred_n, (1, 1, 1, 1), mode="replicate")
            pad_c = F.pad(rgb_bt, (1, 1, 1, 1), mode="replicate")
            acc_d = pred_n.clone()
            wsum_d = torch.ones_like(pred_n)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nb_d = pad_d[:, :, 1 + dy : 1 + dy + dh, 1 + dx : 1 + dx + dw]
                    nb_c = pad_c[:, :, 1 + dy : 1 + dy + dh, 1 + dx : 1 + dx + dw]
                    dd = nb_d - pred_n
                    dc2 = ((nb_c - rgb_bt) ** 2).mean(dim=1, keepdim=True)
                    wt = torch.exp(dd * dd * (-0.5 / (0.045 * 0.045)) + dc2 * (-0.5 / (0.055 * 0.055)))
                    acc_d = acc_d + nb_d * wt
                    wsum_d = wsum_d + wt
            out_n = (acc_d / wsum_d) * torch.clamp(p_hi - p_lo, min=1e-5) + p_lo
            res = out_n.squeeze(1).detach().cpu().numpy()
            del pred, rgb_bt, p_lo, p_hi, pred_n, pad_d, pad_c, acc_d, wsum_d, out_n
            return res

    def _predict_disparity_for_subvideo(rgb_frames: list[np.ndarray], cuts: list[bool]) -> list[np.ndarray]:
        nonlocal use_da3, da3_chunk_size, prev_da3_tail, prev_da3_tail_pil, v2_proc, v2_model, depth_model_id
        n_f = len(rgb_frames)
        raw_disps: list[np.ndarray] = []

        if use_da3 and da3_model is not None:
            try:
                pil_frames = [Image.fromarray(f, mode="RGB") for f in rgb_frames]
                pos = 0
                local_chunks: list[np.ndarray] = []
                while pos < n_f:
                    cross_subvideo_bridge = (pos == 0 and prev_da3_tail is not None and len(prev_da3_tail_pil) > 0)
                    if cross_subvideo_bridge:
                        ov_used = len(prev_da3_tail_pil)
                        take_new = min(n_f, max(2, da3_chunk_size - ov_used))
                        win_pil = prev_da3_tail_pil + pil_frames[0:take_new]
                        win_start = 0
                    else:
                        win_start = max(0, pos - da3_overlap) if pos > 0 else 0
                        ov_used = pos - win_start
                        take_new = min(n_f, pos + da3_chunk_size) - pos
                        win_pil = pil_frames[win_start : pos + take_new]

                    while True:
                        try:
                            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                                pred_obj = da3_model.inference(win_pil)
                            d_arr = np.asarray(
                                pred_obj.depth.detach().cpu().numpy() if hasattr(pred_obj.depth, "detach") else pred_obj.depth,
                                dtype=np.float32,
                            )
                            break
                        except RuntimeError as oom_exc:
                            if "out of memory" in str(oom_exc).lower() and da3_chunk_size > 6:
                                import gc
                                gc.collect()
                                torch.cuda.empty_cache()
                                da3_chunk_size = max(6, da3_chunk_size // 2)
                                if cross_subvideo_bridge:
                                    take_new = min(n_f, max(2, da3_chunk_size - ov_used))
                                    win_pil = prev_da3_tail_pil + pil_frames[0:take_new]
                                else:
                                    take_new = min(n_f, pos + da3_chunk_size) - pos
                                    win_pil = pil_frames[win_start : pos + take_new]
                                continue
                            raise

                    # Resize to `(dh, dw)` and invert metric/ray depth -> linear `1/Z` disparity (`near = large`)!
                    d_t = torch.from_numpy(d_arr).unsqueeze(1).float()
                    if d_t.shape[2:] != (dh, dw):
                        d_t = F.interpolate(d_t, size=(dh, dw), mode="bicubic", align_corners=False)
                    disp_chunk = (1.0 / np.maximum(d_t.squeeze(1).numpy(), 1e-4)).astype(np.float32)

                    if cross_subvideo_bridge and prev_da3_tail is not None:
                        aligned = _align_overlap_disparity(prev_da3_tail, disp_chunk, ov_used, has_cut_in_overlap=bool(cuts[0]))
                        local_chunks.append(aligned[ov_used:])
                    elif ov_used > 0 and len(local_chunks) > 0:
                        has_cut = any(cuts[win_start : pos + 1])
                        aligned = _align_overlap_disparity(local_chunks[-1], disp_chunk, ov_used, has_cut_in_overlap=has_cut)
                        local_chunks[-1][-ov_used:] = aligned[:ov_used]
                        local_chunks.append(aligned[ov_used:])
                    else:
                        local_chunks.append(disp_chunk)

                    pos += max(1, take_new)
                    cur_f_est = total_frames + min(n_f, pos) * 0.55
                    tot_lbl = f"/{max(est_total_frames, total_frames + n_f)}f" if est_total_frames > 0 else "f"
                    _emit_vid_prog(
                        "depth_inference",
                        f"Đang ước lượng chiều sâu Video ({total_frames + min(n_f, pos)}{tot_lbl} · {depth_model_id})...",
                        cur_f_est,
                    )

                merged_disp = np.concatenate(local_chunks, axis=0)[:n_f]
                tail_n = min(da3_overlap, len(merged_disp))
                prev_da3_tail = merged_disp[-tail_n:].copy()
                prev_da3_tail_pil = pil_frames[-tail_n:]
                refined = _refine_joint_bilateral_gpu(rgb_frames, merged_disp)
                return [refined[i] for i in range(n_f)]
            except Exception as da3_exc:
                logger.warning("[Spatial-3D] DA3 video inference fallback to V2-Large: %s", da3_exc)
                use_da3 = False
                if v2_model is None:
                    v2_proc, v2_model, _, depth_model_id = _get_or_load_video_depth_model()

        assert v2_proc is not None and v2_model is not None
        bsz = 8 if device.type == "cuda" else 2
        for b0 in range(0, n_f, bsz):
            sub_rgb = rgb_frames[b0 : b0 + bsz]
            inputs = v2_proc(images=sub_rgb, return_tensors="pt")
            pv = inputs["pixel_values"].to(device)
            with torch.inference_mode():
                if device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        outputs = v2_model(pixel_values=pv)
                else:
                    outputs = v2_model(pixel_values=pv)
                pred = F.interpolate(
                    outputs.predicted_depth.unsqueeze(1).float(),
                    size=(dh, dw),
                    mode="bicubic",
                    align_corners=False,
                ).squeeze(1).detach().cpu().numpy()
            del pv, outputs
            refined_b = _refine_joint_bilateral_gpu(sub_rgb, pred)
            for i in range(len(sub_rgb)):
                raw_disps.append(refined_b[i])
            done_in_win = min(n_f, b0 + len(sub_rgb))
            cur_f_est = total_frames + done_in_win * 0.55
            tot_lbl = f"/{max(est_total_frames, total_frames + n_f)}f" if est_total_frames > 0 else "f"
            _emit_vid_prog(
                "depth_inference",
                f"Đang ước lượng chiều sâu Video ({total_frames + done_in_win}{tot_lbl} · {depth_model_id})...",
                cur_f_est,
            )
        return raw_disps

    def _process_subvideo_window(rgb_window: list[np.ndarray]) -> None:
        nonlocal ema_depth, prev_luma, smooth_lo, smooth_hi, total_frames
        if not rgb_window:
            return

        cuts: list[bool] = []
        lumas: list[np.ndarray] = []
        luma_diffs: list[np.ndarray] = []
        for rgb in rgb_window:
            luma = rgb[:, :, 0].astype(np.float32) * 0.299 + rgb[:, :, 1].astype(np.float32) * 0.587 + rgb[:, :, 2].astype(np.float32) * 0.114
            ldiff = np.abs(luma - prev_luma) if prev_luma is not None else np.zeros_like(luma)
            is_cut = prev_luma is not None and float(np.mean(ldiff)) > 34.0
            prev_luma = luma
            cuts.append(is_cut)
            lumas.append(luma)
            luma_diffs.append(ldiff)

        raw_disps = _predict_disparity_for_subvideo(rgb_window, cuts)
        norm_disps: list[np.ndarray] = []

        for d_raw, ldiff, is_cut in zip(raw_disps, luma_diffs, cuts):
            q_lo, q_hi = [float(v) for v in np.quantile(d_raw[::2, ::2], [0.015, 0.985])]
            if smooth_lo is None or is_cut:
                smooth_lo, smooth_hi = q_lo, q_hi
            else:
                smooth_lo = smooth_lo * 0.86 + q_lo * 0.14
                smooth_hi = smooth_hi * 0.86 + q_hi * 0.14

            span = max((smooth_hi or 1.0) - (smooth_lo or 0.0), 1e-5)
            d_norm = np.clip((d_raw - (smooth_lo or 0.0)) / span, 0.0, 1.0).astype(np.float32)

            if ema_depth is None or is_cut:
                ema_depth = d_norm
            else:
                depth_diff = np.abs(d_norm - ema_depth)
                # Gentler EMA when DA3 cross-view attention is active so fast motion stays razor-crisp
                base_alpha = 0.80 if use_da3 else 0.66
                motion_w = np.clip(np.maximum((ldiff - 4.5) / 13.0, (depth_diff - 0.035) / 0.095), 0.0, 1.0)
                alpha_cur = base_alpha + (1.0 - base_alpha) * motion_w
                ema_depth = (alpha_cur * d_norm + (1.0 - alpha_cur) * ema_depth).astype(np.float32)

            norm_disps.append(ema_depth)

        win_n = len(rgb_window)
        tot_lbl = f"/{max(est_total_frames, total_frames + win_n)}f" if est_total_frames > 0 else "f"
        _emit_vid_prog(
            "bg_synthesis",
            f"Đang tách nền & nội suy hậu cảnh 3D ({total_frames + win_n}{tot_lbl})...",
            total_frames + win_n * 0.72,
        )
        l2_disps, l2_rgbs = _synthesize_temporal_background_subvideo(
            rgb_window, norm_disps, cuts, device=device, lama=lama
        )

        assert enc_proc.stdin is not None
        for idx_f, (d1, d2, r2) in enumerate(zip(norm_disps, l2_disps, l2_rgbs), 1):
            atlas_frame = pack_ldv_2x2_atlas_frame(d1, d2, r2)
            enc_proc.stdin.write(atlas_frame.tobytes())
            total_frames += 1
            if (idx_f % 12) == 0 or idx_f == win_n:
                _emit_vid_prog(
                    "encoding_atlas",
                    f"Đang mã hóa Video 3D LDV 2-Lớp ({total_frames}{tot_lbl})...",
                    float(total_frames),
                )
        del raw_disps, norm_disps, l2_disps, l2_rgbs, lumas, luma_diffs
        _trim_host_and_cuda_memory()

    try:
        win_buf: list[np.ndarray] = []
        assert dec_proc.stdout is not None
        while True:
            raw = dec_proc.stdout.read(frame_bytes)
            if not raw or len(raw) < frame_bytes:
                break
            frame_np = np.frombuffer(raw, dtype=np.uint8).reshape((dh, dw, 3)).copy()
            win_buf.append(frame_np)
            if len(win_buf) >= subvideo_len:
                _process_subvideo_window(win_buf)
                win_buf.clear()
        if win_buf:
            _process_subvideo_window(win_buf)
            win_buf.clear()
    finally:
        try:
            if dec_proc.stdout:
                dec_proc.stdout.close()
            dec_proc.wait(timeout=10)
        except Exception:
            dec_proc.kill()
        try:
            if enc_proc.stdin:
                enc_proc.stdin.close()
            _emit_vid_prog(
                "finalizing_mp4",
                f"Đang hoàn tất luồng MP4 chiều sâu 3D ({total_frames}f)...",
                float(total_frames),
                infer_ratio_override=0.97,
            )
            enc_proc.wait(timeout=45)
        except Exception:
            enc_proc.kill()
        if device.type == "cuda":
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        _DEPTH_VIDEO_LAST_USED = time.monotonic()
        _schedule_idle_video_depth_offload()

    if total_frames == 0 or not out_mp4_path.is_file():
        raise RuntimeError("Không thể trích xuất khung hình video để tạo luồng chiều sâu 3D")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "format": "vbldv-2x2",
        "layeredVideo": True,
        "bitDepth": 16,
        "depthModel": depth_model_id,
        "width": orig_w,
        "height": orig_h,
        "depthWidth": dw,
        "depthHeight": dh,
        "atlasWidth": atlas_w,
        "atlasHeight": atlas_h,
        "fps": target_fps,
        "frames": total_frames,
        "durationSec": round(dur_sec, 2),
        "device": str(device.type),
        "inferMs": elapsed_ms,
        "compressedBytes": int(out_mp4_path.stat().st_size),
    }


class SpatialSetupRequest(BaseModel):
    preload_weights: bool = True


class SpatialGenerateRequest(BaseModel):
    image_url: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    image_b64: str = ""
    filename: str = "image.jpg"
    quality: str = "balanced"
    focal_mode: str = "auto"
    hd_boost: bool = False
    engine: str = "sharp"


class SpatialVideoDepthRequest(BaseModel):
    video_url: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    video_b64: str = ""
    filename: str = "video.mp4"
    max_fps: float = 24.0
    max_long_edge: int = 768


async def _download_temp_image(req: SpatialGenerateRequest, dest_dir: Path) -> Path:
    suffix = Path(req.filename or "image.jpg").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif", ".avif", ".tif", ".tiff"}:
        suffix = ".jpg"
    img_path = dest_dir / f"input{suffix}"

    if req.image_b64:
        raw_b64 = req.image_b64.split(",", 1)[-1] if "," in req.image_b64 else req.image_b64
        img_path.write_bytes(base64.b64decode(raw_b64))
        return img_path

    if not req.image_url:
        raise HTTPException(status_code=400, detail="Either image_url or image_b64 is required")

    async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
        resp = await client.get(req.image_url, headers=req.headers or {})
        resp.raise_for_status()
        img_path.write_bytes(resp.content)
    return img_path


async def run_spatial_generate_bytes(req: SpatialGenerateRequest) -> tuple[bytes, dict[str, Any]]:
    async with _INFER_ASYNC_LOCK:
        with tempfile.TemporaryDirectory(prefix="vb_sharp_") as tmp_str:
            tmp_dir = Path(tmp_str)
            img_path = await _download_temp_image(req, tmp_dir)
            blob, meta = await asyncio.to_thread(
                generate_vbsplat_from_image_path,
                img_path,
                quality=req.quality,
                focal_mode=req.focal_mode,
                hd_boost=req.hd_boost,
            )
            return blob, meta


async def run_spatial_video_depth_bytes(req: SpatialVideoDepthRequest) -> tuple[bytes, dict[str, Any]]:
    async with _INFER_ASYNC_LOCK:
        with tempfile.TemporaryDirectory(prefix="vb_vdepth_") as tmp_str:
            tmp_dir = Path(tmp_str)
            ext = Path(req.filename or "video.mp4").suffix.lower() or ".mp4"
            in_vid = tmp_dir / f"source{ext}"
            out_mp4 = tmp_dir / "spatial3d.depth.mp4"

            if req.video_b64:
                raw_b64 = req.video_b64.split(",", 1)[-1] if "," in req.video_b64 else req.video_b64
                in_vid.write_bytes(base64.b64decode(raw_b64))
            elif req.video_url:
                async with httpx.AsyncClient(timeout=300.0, follow_redirects=True) as client:
                    async with client.stream("GET", req.video_url, headers=req.headers or {}) as resp:
                        resp.raise_for_status()
                        with in_vid.open("wb") as fp:
                            async for chunk in resp.aiter_bytes(chunk_size=512 * 1024):
                                fp.write(chunk)
            else:
                raise HTTPException(status_code=400, detail="Either video_url or video_b64 is required")

            meta = await asyncio.to_thread(
                generate_video_depth_mp4_from_path,
                in_vid,
                out_mp4,
                max_fps=req.max_fps,
                max_long_edge=req.max_long_edge,
            )
            return out_mp4.read_bytes(), meta


@router.get("/status")
async def spatial_status_endpoint() -> dict[str, Any]:
    return {"ok": True, **get_spatial_3d_status()}


@router.post("/setup")
async def spatial_setup_endpoint(payload: SpatialSetupRequest) -> dict[str, Any]:
    st = await asyncio.to_thread(ensure_sharp_installed, payload.preload_weights)
    return {"ok": True, **st}


@router.post("/generate")
async def spatial_generate_endpoint(payload: SpatialGenerateRequest) -> Response:
    try:
        blob, meta = await run_spatial_generate_bytes(payload)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("[Spatial-3D] Generation failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return Response(
        content=blob,
        media_type="application/octet-stream",
        headers={
            "X-Spatial-Meta": json.dumps(meta, separators=(",", ":")),
            "Content-Length": str(len(blob)),
        },
    )


@router.post("/generate-upload")
async def spatial_generate_upload_endpoint(
    file: UploadFile = File(...),
    quality: str = Form("balanced"),
    focal_mode: str = Form("auto"),
    hd_boost: bool = Form(False),
    engine: str = Form("sharp"),
) -> Response:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image upload")
    req = SpatialGenerateRequest(
        image_b64=base64.b64encode(raw).decode("ascii"),
        filename=file.filename or "frame.jpg",
        quality=quality,
        focal_mode=focal_mode,
        hd_boost=hd_boost,
        engine=engine,
    )
    blob, meta = await run_spatial_generate_bytes(req)
    return Response(
        content=blob,
        media_type="application/octet-stream",
        headers={
            "X-Spatial-Meta": json.dumps(meta, separators=(",", ":")),
            "Content-Length": str(len(blob)),
        },
    )


@router.post("/generate-video-depth")
async def spatial_generate_video_depth_endpoint(payload: SpatialVideoDepthRequest) -> Response:
    try:
        blob, meta = await run_spatial_video_depth_bytes(payload)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("[Spatial-3D] Video depth stream generation failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return Response(
        content=blob,
        media_type="video/mp4",
        headers={
            "X-Spatial-Meta": json.dumps(meta, separators=(",", ":")),
            "Content-Length": str(len(blob)),
        },
    )
