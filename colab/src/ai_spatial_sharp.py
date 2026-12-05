from __future__ import annotations

import asyncio
import base64
import gzip
import importlib.util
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
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile
from PIL import ExifTags, Image, ImageFilter, TiffTags
from pydantic import BaseModel, Field

from .security import require_token

logger = logging.getLogger("vaultbox.colab.spatial_sharp")

router = APIRouter(prefix="/ai/spatial", tags=["colab-spatial-3d"], dependencies=[Depends(require_token)])

SHARP_REPO_GIT = "git+https://github.com/apple/ml-sharp.git"
SHARP_DEFAULT_MODEL_URL = "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"
VBSPLAT_MAGIC = b"VBS1"
VBSPLAT_COMPANION_SLOT = "spatial3d.vbsplat"
VIDEO_DEPTH_COMPANION_SLOT = "spatial3d.depth.mp4"

QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "compact": {"max_splats": 420_000, "min_opacity": 0.015},
    "balanced": {"max_splats": 780_000, "min_opacity": 0.010},
    "ultra": {"max_splats": 1_200_000, "min_opacity": 0.005},
    "hd_boost": {"max_splats": 1_550_000, "min_opacity": 0.0035},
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


def offload_sharp_from_vram() -> None:
    """Move predictor off GPU to CPU RAM and flush CUDA cache so idle VRAM drops back to ~0 GB."""
    global _SHARP_DEVICE, _IDLE_OFFLOAD_TIMER
    with _MODEL_LOCK:
        if _IDLE_OFFLOAD_TIMER is not None:
            _IDLE_OFFLOAD_TIMER.cancel()
            _IDLE_OFFLOAD_TIMER = None
        if _SHARP_PREDICTOR is not None and _SHARP_DEVICE == "cuda":
            try:
                import gc
                import torch
                _SHARP_PREDICTOR.to("cpu")
                _SHARP_DEVICE = "cpu"
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                logger.info("[Spatial-3D] Offloaded ML-SHARP from GPU VRAM (idle memory freed).")
            except Exception:
                pass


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

        if ckpt_file.is_file() and ckpt_file.stat().st_size > 100_000_000:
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
        gc.collect()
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
) -> tuple[bytes, dict[str, Any]]:
    """
    Compress 3D Gaussians into VaultBox Compact Splat (.vbsplat / VBS1) format:
    - Prunes transparent/invalid splats and caps count by quality preset.
    - Quantizes perspective-projected (X/Z, Y/Z, 1/Z) to uint16 for uniform sub-pixel accuracy
      at all depths (near and far) + maximum gzip compressibility.
    - Stores Structure-of-Arrays (SoA) gzipped stream (~4-6 MB instead of 60 MB .ply).
    """
    preset = QUALITY_PRESETS.get(str(quality or "balanced").lower(), QUALITY_PRESETS["balanced"])
    max_splats = int(preset["max_splats"])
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
        "maxOffset": [max_lat_m, max_lat_m, max_med_m],
        "rawBytes": len(raw_soa),
        "quality": quality,
        "lodOrdered": True,
        "tierOffsets": tier_offsets,
        "compressedSoaBytes": len(compressed_soa),
    }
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
) -> dict[str, Any]:
    """Run neural 3D Gaussian prediction ONLY (no gzip packing) and immediately flush CUDA activation cache."""
    global _SHARP_LAST_USED
    t0 = time.perf_counter()
    predictor, device = _get_or_load_predictor()

    import torch
    import torch.nn.functional as F
    from sharp.utils.gaussians import unproject_gaussians

    height, width = img_rgb.shape[:2]
    internal_shape = (1536, 1536)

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


def pack_raw_splats_result(raw_pred: dict[str, Any], quality: str = "balanced") -> tuple[bytes, dict[str, Any]]:
    """CPU-bound quantization + gzip packing (can run in parallel thread pool while GPU predicts next photo)."""
    t_pack = time.perf_counter()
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
    eff_quality = "hd_boost" if hd_boost else quality
    if hd_boost or str(eff_quality).lower() == "hd_boost":
        # Halo-free micro-contrast edge enhancement before neural 3D unprojection
        pil_boosted = Image.fromarray(img_rgb).filter(ImageFilter.UnsharpMask(radius=1.15, percent=68, threshold=2))
        img_rgb = np.asarray(pil_boosted, dtype=np.uint8)
    raw_pred = predict_raw_splats_from_rgb(img_rgb, f_px, f_35mm)
    blob, meta = pack_raw_splats_result(raw_pred, quality=eff_quality)
    meta["hdBoost"] = bool(hd_boost or str(eff_quality).lower() == "hd_boost")
    return blob, meta


# ============================================================================
# DEPTH-ANYTHING-V2 + LAMA AI INPAINTING 2-LAYER ENGINE (Fast & Crisp)
# ============================================================================
_LAMA_LOCK = threading.Lock()
_LAMA_MODEL: Any = None
_LAMA_UNAVAILABLE = False

_DEPTH_LAMA_LONG_EDGES: dict[str, int] = {
    "compact": 640,
    "balanced": 800,
    "ultra": 960,
    "hd_boost": 1120,
}

_DEPTH_IMAGE_LOCK = threading.Lock()
_DEPTH_IMAGE_PIPE: tuple[Any, Any] | None = None
_DEPTH_IMAGE_DEVICE: str = "cpu"
_DEPTH_IMAGE_LAST_USED: float = 0.0
_DEPTH_IMAGE_TIMER: threading.Timer | None = None
DEPTH_IMAGE_MODEL_CANDIDATES = (
    "depth-anything/Depth-Anything-V2-Large-hf",
    "depth-anything/Depth-Anything-V2-Base-hf",
    "depth-anything/Depth-Anything-V2-Small-hf",
)


def offload_image_depth_from_vram() -> None:
    """Move still-image Depth-Anything-V2 model off GPU VRAM when idle."""
    global _DEPTH_IMAGE_DEVICE, _DEPTH_IMAGE_TIMER
    with _DEPTH_IMAGE_LOCK:
        if _DEPTH_IMAGE_TIMER is not None:
            _DEPTH_IMAGE_TIMER.cancel()
            _DEPTH_IMAGE_TIMER = None
        if _DEPTH_IMAGE_PIPE is not None and _DEPTH_IMAGE_DEVICE == "cuda":
            try:
                import gc
                import torch
                _, model = _DEPTH_IMAGE_PIPE
                model.to("cpu")
                _DEPTH_IMAGE_DEVICE = "cpu"
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


def _schedule_idle_image_depth_offload(delay_sec: float = 45.0) -> None:
    global _DEPTH_IMAGE_TIMER

    def _cb() -> None:
        if (time.monotonic() - _DEPTH_IMAGE_LAST_USED) >= (delay_sec - 1.0):
            offload_image_depth_from_vram()

    with _DEPTH_IMAGE_LOCK:
        if _DEPTH_IMAGE_TIMER is not None:
            _DEPTH_IMAGE_TIMER.cancel()
        t = threading.Timer(delay_sec, _cb)
        t.daemon = True
        t.start()
        _DEPTH_IMAGE_TIMER = t


def _get_or_load_image_depth_model() -> tuple[Any, Any, Any]:
    global _DEPTH_IMAGE_PIPE, _DEPTH_IMAGE_DEVICE, _DEPTH_IMAGE_LAST_USED
    with _DEPTH_IMAGE_LOCK:
        if importlib.util.find_spec("transformers") is None:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "transformers"],
            )
            importlib.invalidate_caches()

        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
        cache_dir = Path(tempfile.gettempdir()) / "vaultbox_models" / "depth_image"
        cache_dir.mkdir(parents=True, exist_ok=True)

        if _DEPTH_IMAGE_PIPE is not None:
            proc, model = _DEPTH_IMAGE_PIPE
            if _DEPTH_IMAGE_DEVICE != dev_str:
                model.to(dev_str)
                _DEPTH_IMAGE_DEVICE = dev_str
            _DEPTH_IMAGE_LAST_USED = time.monotonic()
            return proc, model, torch.device(dev_str)

        last_exc: Exception | None = None
        for model_id in DEPTH_IMAGE_MODEL_CANDIDATES:
            try:
                proc = AutoImageProcessor.from_pretrained(model_id, cache_dir=str(cache_dir))
                model = AutoModelForDepthEstimation.from_pretrained(model_id, cache_dir=str(cache_dir))
                model.eval()
                model.to(dev_str)
                _DEPTH_IMAGE_PIPE = (proc, model)
                _DEPTH_IMAGE_DEVICE = dev_str
                _DEPTH_IMAGE_LAST_USED = time.monotonic()
                logger.info("[Spatial-3D] Image Depth model ready: %s (%s)", model_id, dev_str)
                return proc, model, torch.device(dev_str)
            except Exception as exc:
                last_exc = exc
                logger.warning("[Spatial-3D] Could not load %s: %s", model_id, exc)
        assert last_exc is not None
        raise last_exc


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


def _gpu_depth_smooth_and_occlusion_pull(
    rgb_arr: np.ndarray,
    d_norm_t: Any,
    radius_px: int = 60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """
    Run RGB-guided 5x5 Joint Bilateral depth sharpening, mid-air cliff-band detection,
    deep inward occlusion synthesis, full-foreground LaMa masking (plus optional 2nd-layer
    midground occlusion mask), and GPU background pull directly on PyTorch CUDA/CPU.
    """
    import torch
    import torch.nn.functional as F

    # d_norm_t shape: (1, 1, H, W) on device (cuda or cpu)
    dev = d_norm_t.device
    h, w = int(d_norm_t.shape[2]), int(d_norm_t.shape[3])

    rgb_t = torch.from_numpy(rgb_arr).to(device=dev, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)  # (1,3,H,W)
    rgb_norm = rgb_t / 255.0

    # 1. RGB-guided 5x5 Joint Bilateral depth refinement: snaps blurry upsampled depth edges onto RGB silhouettes
    pad_d = F.pad(d_norm_t, (2, 2, 2, 2), mode="replicate")
    pad_c = F.pad(rgb_norm, (2, 2, 2, 2), mode="replicate")
    acc = torch.zeros_like(d_norm_t)
    wsum = torch.zeros_like(d_norm_t)
    inv_2d2 = -0.5 / (0.042 * 0.042)
    inv_2c2 = -0.5 / (0.055 * 0.055)
    inv_2s2 = -0.5 / (1.35 * 1.35)
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            nb_d = pad_d[:, :, 2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]
            nb_c = pad_c[:, :, 2 + dy : 2 + dy + h, 2 + dx : 2 + dx + w]
            d_diff = nb_d - d_norm_t
            c_diff2 = ((nb_c - rgb_norm) ** 2).mean(dim=1, keepdim=True)
            wt = math.exp((dx * dx + dy * dy) * inv_2s2) * torch.exp(d_diff * d_diff * inv_2d2 + c_diff2 * inv_2c2)
            acc = acc + nb_d * wt
            wsum = wsum + wt
    d_smooth = acc / torch.clamp(wsum, min=1e-6)

    # 2. Detect foreground silhouettes & mid-air depth transition ramp (`cliff_band`)
    d_min_5 = -F.max_pool2d(-F.pad(d_smooth, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
    d_max_5 = F.max_pool2d(F.pad(d_smooth, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
    fg_cliff = (d_smooth - d_min_5) > 0.032
    cliff_band = ((d_max_5 - d_min_5) > 0.038) & (d_smooth < d_max_5 - 0.012) & (d_smooth > d_min_5 + 0.010)

    # 3. Expand fill_zone strictly inward into higher-depth foreground (covering full parallax width)
    ref_bg_d = torch.where(fg_cliff, d_min_5, torch.full_like(d_smooth, 99.0))
    fill_zone = fg_cliff
    for _ in range(radius_px):
        nb_bg = -F.max_pool2d(-F.pad(ref_bg_d, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        expanded = F.max_pool2d(fill_zone.float(), kernel_size=3, stride=1, padding=1) > 0.5
        fill_zone = expanded & (d_smooth > nb_bg + 0.025)
        ref_bg_d = torch.where(fill_zone, nb_bg, torch.full_like(d_smooth, 99.0))

    # Continue expanding inward to capture the ENTIRE foreground object body so LaMa never sees
    # unmasked foreground interior pixels and never bleeds foreground color into Layer-2!
    fg_full = fill_zone.clone()
    ref_fg_bg = ref_bg_d.clone()
    max_body_steps = min(240, max(h, w) // 2)
    prev_cnt = int(fg_full.sum().item())
    for step_i in range(max_body_steps):
        nb_bg = -F.max_pool2d(-F.pad(ref_fg_bg, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        expanded = F.max_pool2d(fg_full.float(), kernel_size=3, stride=1, padding=1) > 0.5
        fg_full = expanded & (d_smooth > nb_bg + 0.022)
        ref_fg_bg = torch.where(fg_full, nb_bg, torch.full_like(d_smooth, 99.0))
        if (step_i & 7) == 7:
            cur_cnt = int(fg_full.sum().item())
            if cur_cnt == prev_cnt:
                break
            prev_cnt = cur_cnt

    # Dilate LaMa mask 3px outward across cliff transition so LaMa context is pure background
    lama_mask_t = F.max_pool2d((fg_full | cliff_band).float(), kernel_size=7, stride=1, padding=3) > 0.5
    if float(lama_mask_t.float().mean().item()) > 0.92:
        lama_mask_t = F.max_pool2d((fill_zone | cliff_band).float(), kernel_size=5, stride=1, padding=2) > 0.5

    # 4. Exclude mid-air cliff_band pixels from pull sources and pull true background depth & RGB
    hole_for_pull = fill_zone | cliff_band
    bg_d = torch.where(hole_for_pull, torch.full_like(d_smooth, 99.0), d_smooth)
    bg_rgb = rgb_t.clone()

    for step_i in range(radius_px + 6):
        pad_d2 = F.pad(bg_d, (1, 1, 1, 1), mode="replicate")
        pad_r2 = F.pad(bg_rgb, (1, 1, 1, 1), mode="replicate")
        nb_d = F.unfold(pad_d2, kernel_size=3)  # [1, 9, H*W]
        min_d, min_idx = nb_d.min(dim=1)  # [1, H*W]
        cur_d = bg_d.view(1, -1)
        improved = (min_d < 90.0) & (min_d < cur_d - 1e-4)
        nb_r = F.unfold(pad_r2, kernel_size=3).view(1, 3, 9, -1)
        cand_r = nb_r.gather(2, min_idx.view(1, 1, 1, -1).expand(1, 3, 1, -1)).squeeze(2).view_as(bg_rgb)
        take = improved.view_as(bg_d)
        bg_d = torch.where(take, min_d.view_as(bg_d), bg_d)
        bg_rgb = torch.where(take, cand_r, bg_rgb)
        if (step_i & 7) == 7 and not bool(improved.any().item()):
            break

    layer2_mask_t = hole_for_pull & (bg_d < 90.0) & ((d_smooth - bg_d) > 0.014)

    # 5. Detect 2nd-layer midground occlusions (e.g. hand over leg over background wall)
    mid_occ_np: np.ndarray | None = None
    near_lama_np: np.ndarray | None = None
    d_bg_cut = float(torch.quantile(d_smooth, 0.25).item()) + 0.14
    mid_occ_t = layer2_mask_t & (bg_d > d_bg_cut)
    if int(mid_occ_t.sum().item()) >= 100:
        mid_cut = float(torch.median(bg_d[mid_occ_t]).item()) + 0.025
        near_only_t = F.max_pool2d(((fg_full & (d_smooth > mid_cut)) | mid_occ_t).float(), kernel_size=5, stride=1, padding=2) > 0.5
        if float(near_only_t.float().mean().item()) < 0.85:
            mid_occ_np = mid_occ_t.squeeze(0).squeeze(0).detach().cpu().numpy()
            near_lama_np = near_only_t.squeeze(0).squeeze(0).detach().cpu().numpy()

    d_np = d_smooth.squeeze(0).squeeze(0).detach().cpu().numpy()
    bg_d_np = bg_d.squeeze(0).squeeze(0).detach().cpu().numpy()
    bg_rgb_np = bg_rgb.squeeze(0).permute(1, 2, 0).clamp(0, 255).round().to(torch.uint8).cpu().numpy()
    mask_np = layer2_mask_t.squeeze(0).squeeze(0).detach().cpu().numpy()
    cliff_np = cliff_band.squeeze(0).squeeze(0).detach().cpu().numpy()
    lama_mask_np = lama_mask_t.squeeze(0).squeeze(0).detach().cpu().numpy()
    return d_np, bg_d_np, bg_rgb_np, mask_np, cliff_np, lama_mask_np, mid_occ_np, near_lama_np


def generate_depth_lama_vbsplat_from_rgb(
    img_rgb: np.ndarray,
    f_px: float,
    f_35mm: float = 30.0,
    *,
    quality: str = "balanced",
) -> tuple[bytes, dict[str, Any]]:
    """
    Generate a 2-layer `.vbsplat` (`VBS1`) scene using Depth-Anything-V2 (Large/Base)
    + RGB-guided Joint Bilateral refinement + full-foreground-masked LaMa AI Inpainting.
    """
    global _DEPTH_IMAGE_LAST_USED
    import torch
    import torch.nn.functional as F

    t0 = time.monotonic()
    orig_h, orig_w = img_rgb.shape[:2]
    target_edge = _DEPTH_LAMA_LONG_EDGES.get(str(quality or "balanced").lower(), 800)
    scale = min(1.0, float(target_edge) / float(max(1, orig_w, orig_h)))
    w = max(64, int(round(orig_w * scale)))
    h = max(64, int(round(orig_h * scale)))

    pil_resized = Image.fromarray(img_rgb).resize((w, h), Image.Resampling.LANCZOS)
    rgb_arr = np.asarray(pil_resized, dtype=np.uint8)

    # 1. Estimate high-precision relative disparity via Depth-Anything-V2 on GPU
    proc, depth_model, device = _get_or_load_image_depth_model()
    inputs = proc(images=[pil_resized], return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(device)
    radius_px = max(44, min(96, int(round(max(h, w) * 0.095))))
    with torch.inference_mode():
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                outputs = depth_model(pixel_values=pixel_values)
        else:
            outputs = depth_model(pixel_values=pixel_values)
        pred = F.interpolate(
            outputs.predicted_depth.unsqueeze(1).float(),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        )
        # Quantile-normalize and run RGB-guided depth sharpening + 2-layer occlusion synthesis on GPU!
        q_lo = torch.quantile(pred, 0.01)
        q_hi = torch.quantile(pred, 0.99)
        d_norm_t = torch.clamp((pred - q_lo) / torch.clamp(q_hi - q_lo, min=1e-5), 0.0, 1.0)
        d_norm, bg_d, inpainted_rgb, layer2_mask, cliff_band, lama_mask, mid_occ_mask, near_lama_mask = _gpu_depth_smooth_and_occlusion_pull(
            rgb_arr, d_norm_t, radius_px=radius_px
        )
    del pixel_values, outputs, pred, d_norm_t
    _DEPTH_IMAGE_LAST_USED = time.monotonic()
    _schedule_idle_image_depth_offload()

    gy, gx = np.gradient(d_norm)
    grad = np.hypot(gx, gy)
    ys, xs = np.nonzero(layer2_mask)
    n2 = len(xs)

    # 2. Run LaMa AI Inpainting with FULL foreground masked (zero foreground color bleeding!)
    used_lama = False
    if n2 > 0:
        lama = _get_or_load_lama_inpainter()
        if lama is not None:
            try:
                seed_img = rgb_arr.copy()
                seed_img[layer2_mask] = inpainted_rgb[layer2_mask]
                mask_pil = Image.fromarray((lama_mask.astype(np.uint8) * 255), mode="L")
                out_pil = lama(Image.fromarray(seed_img, mode="RGB"), mask_pil)
                if out_pil.size != (w, h):
                    out_pil = out_pil.resize((w, h), Image.Resampling.BILINEAR)
                pass1_rgb = np.asarray(out_pil.convert("RGB"), dtype=np.uint8)

                # Optional Pass 2 for multi-layer midground occlusions (e.g., hand in front of leg)
                if mid_occ_mask is not None and near_lama_mask is not None:
                    try:
                        mask2_pil = Image.fromarray((near_lama_mask.astype(np.uint8) * 255), mode="L")
                        out2_pil = lama(Image.fromarray(seed_img, mode="RGB"), mask2_pil)
                        if out2_pil.size != (w, h):
                            out2_pil = out2_pil.resize((w, h), Image.Resampling.BILINEAR)
                        pass2_rgb = np.asarray(out2_pil.convert("RGB"), dtype=np.uint8)
                        pass1_rgb[mid_occ_mask] = pass2_rgb[mid_occ_mask]
                    except Exception:
                        pass

                inpainted_rgb = pass1_rgb
                used_lama = True
            except Exception as exc:
                logger.debug("[Spatial-3D] LaMa inference fallback: %s", exc)

    l2_rgb = inpainted_rgb[ys, xs] if n2 > 0 else np.empty((0, 3), dtype=np.uint8)
    l2_d = bg_d[ys, xs] if n2 > 0 else np.empty((0,), dtype=np.float32)

    # 4. Build 2-Layer + 4-edge + 4-corner outer border .vbsplat (VBS1)
    z_near, z_far = 1.35, 5.20
    inv_z_min, inv_z_max = 1.0 / z_far, 1.0 / z_near
    inv_z = inv_z_min + d_norm * (inv_z_max - inv_z_min)
    z = 1.0 / np.maximum(inv_z, 1e-4)
    focus_z = float(np.median(z))

    eff_f35 = float(f_35mm or 30.0)
    u_span_img = 36.0 / max(10.0, eff_f35)
    v_span_img = u_span_img * (h / float(w))
    du = u_span_img / max(1, w - 1)
    dv = v_span_img / max(1, h - 1)

    pad_px = 40
    u_min, u_max = -0.5 * u_span_img - pad_px * du, 0.5 * u_span_img + pad_px * du
    v_min, v_max = -0.5 * v_span_img - pad_px * dv, 0.5 * v_span_img + pad_px * dv
    u_span, v_span = u_max - u_min, v_max - v_min

    u_grid = np.linspace(-0.5 * u_span_img, 0.5 * u_span_img, w, dtype=np.float32)[None, :]
    v_grid = np.linspace(-0.5 * v_span_img, 0.5 * v_span_img, h, dtype=np.float32)[:, None]
    u_2d = np.broadcast_to(u_grid, (h, w))
    v_2d = np.broadcast_to(v_grid, (h, w))

    b_step = 2
    b_u_list, b_v_list, b_d_list, b_rgb_list, b_alpha_list = [], [], [], [], []
    bx_idx = np.arange(0, w, b_step)
    for row_y, sign_v, v_edge in ((0, -1.0, -0.5 * v_span_img), (h - 1, 1.0, 0.5 * v_span_img)):
        for k in range(2, pad_px + 1, b_step):
            b_u_list.append(u_grid[0, bx_idx])
            b_v_list.append(np.full(len(bx_idx), v_edge + sign_v * k * dv, dtype=np.float32))
            b_d_list.append(d_norm[row_y, bx_idx])
            b_rgb_list.append(rgb_arr[row_y, bx_idx])
            fade = int(round(238 - (k / float(pad_px)) * 68))
            b_alpha_list.append(np.full(len(bx_idx), fade, dtype=np.uint8))
    by_idx = np.arange(0, h, b_step)
    for col_x, sign_u, u_edge in ((0, -1.0, -0.5 * u_span_img), (w - 1, 1.0, 0.5 * u_span_img)):
        for k in range(2, pad_px + 1, b_step):
            b_u_list.append(np.full(len(by_idx), u_edge + sign_u * k * du, dtype=np.float32))
            b_v_list.append(v_grid[by_idx, 0])
            b_d_list.append(d_norm[by_idx, col_x])
            b_rgb_list.append(rgb_arr[by_idx, col_x])
            fade = int(round(238 - (k / float(pad_px)) * 68))
            b_alpha_list.append(np.full(len(by_idx), fade, dtype=np.uint8))
    # Fill the 4 diagonal corner squares so wide camera rotation never hits black corners
    c_steps = np.arange(2, pad_px + 1, b_step, dtype=np.float32)
    cu_off, cv_off = np.meshgrid(c_steps, c_steps)
    cu_off, cv_off = cu_off.ravel(), cv_off.ravel()
    c_fade = np.clip(np.rint(230 - (np.maximum(cu_off, cv_off) / float(pad_px)) * 75), 140, 230).astype(np.uint8)
    for row_y, col_x, sign_u, sign_v, u_edge, v_edge in (
        (0, 0, -1.0, -1.0, -0.5 * u_span_img, -0.5 * v_span_img),
        (0, w - 1, 1.0, -1.0, 0.5 * u_span_img, -0.5 * v_span_img),
        (h - 1, 0, -1.0, 1.0, -0.5 * u_span_img, 0.5 * v_span_img),
        (h - 1, w - 1, 1.0, 1.0, 0.5 * u_span_img, 0.5 * v_span_img),
    ):
        b_u_list.append(u_edge + sign_u * cu_off * du)
        b_v_list.append(v_edge + sign_v * cv_off * dv)
        b_d_list.append(np.full(len(cu_off), d_norm[row_y, col_x], dtype=np.float32))
        b_rgb_list.append(np.broadcast_to(rgb_arr[row_y, col_x], (len(cu_off), 3)).copy())
        b_alpha_list.append(c_fade)

    b_u = np.concatenate(b_u_list)
    b_v = np.concatenate(b_v_list)
    b_d = np.concatenate(b_d_list)
    b_rgb = np.concatenate(b_rgb_list, axis=0)
    b_alpha = np.concatenate(b_alpha_list)
    nb = len(b_u)

    yy, xx = np.mgrid[0:h, 0:w]
    coarse_mask = ((yy % 2) == 0) & ((xx % 2) == 0)
    order_idx = np.concatenate([np.flatnonzero(coarse_mask.ravel()), np.flatnonzero(~coarse_mask.ravel())])

    n1 = w * h
    n = n1 + n2 + nb
    u_l1 = u_2d.ravel()[order_idx]
    v_l1 = v_2d.ravel()[order_idx]
    inv_z_l1 = inv_z.ravel()[order_idx]
    z_l1 = z.ravel()[order_idx]
    grad_l1 = grad.ravel()[order_idx]
    l2_mask_l1 = layer2_mask.ravel()[order_idx]
    cliff_l1 = cliff_band.ravel()[order_idx]
    rgb_l1 = rgb_arr.reshape(-1, 3)[order_idx]

    px_world_l1 = (u_span_img / float(w)) * z_l1 * 0.96
    s_xy_l1 = np.maximum(1e-4, px_world_l1 * np.clip(1.0 - grad_l1 * 1.4, 0.78, 1.0))
    s_z_l1 = np.maximum(1e-4, px_world_l1 * 0.42)
    # Suppress mid-air transition cliff splats where Layer-2 seals underneath, while keeping crisp foreground edge plateau!
    alpha_l1 = np.where(l2_mask_l1 & (cliff_l1 | (grad_l1 > 0.065)), 0, 255).astype(np.uint8)

    u_parts, v_parts, inv_z_parts = [u_l1], [v_l1], [inv_z_l1]
    s_xy_parts, s_z_parts = [s_xy_l1], [s_z_l1]
    rgb_parts, alpha_parts = [rgb_l1], [alpha_l1]

    if n2 > 0:
        u_l2 = u_grid[0, xs]
        v_l2 = v_grid[ys, 0]
        inv_z_l2 = inv_z_min + l2_d * (inv_z_max - inv_z_min)
        z_l2 = 1.0 / np.maximum(inv_z_l2, 1e-4)
        px_world_l2 = (u_span_img / float(w)) * z_l2 * 1.24
        u_parts.append(u_l2); v_parts.append(v_l2); inv_z_parts.append(inv_z_l2)
        s_xy_parts.append(np.maximum(1e-4, px_world_l2)); s_z_parts.append(np.maximum(1e-4, px_world_l2 * 0.48))
        rgb_parts.append(l2_rgb); alpha_parts.append(np.full(n2, 245, dtype=np.uint8))

    if nb > 0:
        inv_z_b = inv_z_min + b_d * (inv_z_max - inv_z_min)
        z_b = 1.0 / np.maximum(inv_z_b, 1e-4)
        px_world_b = (u_span_img / float(w)) * z_b * 2.15
        u_parts.append(b_u); v_parts.append(b_v); inv_z_parts.append(inv_z_b)
        s_xy_parts.append(np.maximum(1e-4, px_world_b)); s_z_parts.append(np.maximum(1e-4, px_world_b * 0.5))
        rgb_parts.append(b_rgb); alpha_parts.append(b_alpha)

    u_flat = np.concatenate(u_parts)
    v_flat = np.concatenate(v_parts)
    inv_z_flat = np.concatenate(inv_z_parts)
    s_xy = np.concatenate(s_xy_parts)
    s_z = np.concatenate(s_z_parts)
    rgb_flat = np.concatenate(rgb_parts, axis=0)
    alpha = np.concatenate(alpha_parts)

    if n2 + nb > 0:
        coarse_n = int(np.sum(coarse_mask))
        extra_idx = np.arange(n1, n, dtype=np.int64)
        extra_early = extra_idx[::4]
        extra_late = np.delete(extra_idx, np.arange(0, len(extra_idx), 4))
        full_perm = np.concatenate([np.arange(0, coarse_n, dtype=np.int64), extra_early, np.arange(coarse_n, n1, dtype=np.int64), extra_late])
        u_flat, v_flat, inv_z_flat = u_flat[full_perm], v_flat[full_perm], inv_z_flat[full_perm]
        s_xy, s_z, rgb_flat, alpha = s_xy[full_perm], s_z[full_perm], rgb_flat[full_perm], alpha[full_perm]

    qu = np.clip(np.round(((u_flat - u_min) / u_span) * 65535.0), 0, 65535).astype("<u2")
    qv = np.clip(np.round(((v_flat - v_min) / v_span) * 65535.0), 0, 65535).astype("<u2")
    qd = np.clip(np.round(((inv_z_flat - inv_z_min) / max(1e-6, inv_z_max - inv_z_min)) * 65535.0), 0, 65535).astype("<u2")

    s_log_xy, s_log_z = np.log(s_xy), np.log(s_z)
    s_min_0, s_max_0 = float(np.min(s_log_xy)) - 0.05, float(np.max(s_log_xy)) + 0.05
    s_min_2, s_max_2 = float(np.min(s_log_z)) - 0.05, float(np.max(s_log_z)) + 0.05
    s0 = np.clip(np.round(((s_log_xy - s_min_0) / max(1e-5, s_max_0 - s_min_0)) * 255.0), 0, 255).astype(np.uint8)
    s2 = np.clip(np.round(((s_log_z - s_min_2) / max(1e-5, s_max_2 - s_min_2)) * 255.0), 0, 255).astype(np.uint8)
    qw = np.full(n, 255, dtype=np.uint8)
    qxyz = np.full(n, 128, dtype=np.uint8)

    raw_soa = b"".join([qu.tobytes(), qv.tobytes(), qd.tobytes(), s0.tobytes(), s0.tobytes(), s2.tobytes(), qw.tobytes(), qxyz.tobytes(), qxyz.tobytes(), qxyz.tobytes(), rgb_flat[:, 0].tobytes(), rgb_flat[:, 1].tobytes(), rgb_flat[:, 2].tobytes(), alpha.tobytes()])
    gz_soa = gzip.compress(raw_soa, compresslevel=3, mtime=0)
    f_px_out = float(w) * (eff_f35 / 36.0)
    infer_ms = round((time.monotonic() - t0) * 1000.0, 1)
    meta: dict[str, Any] = {
        "version": 1,
        "format": "vbsplat-soa-gzip",
        "numSplats": int(n),
        "width": int(w),
        "height": int(h),
        "origWidth": int(orig_w),
        "origHeight": int(orig_h),
        "fPx": round(f_px_out, 3),
        "f35mm": round(eff_f35, 2),
        "maxOffset": [0.16, 0.14, 0.22],
        "depthRange": {"min": z_near, "focus": round(focus_z, 3), "max": z_far},
        "projBounds": {"uMin": u_min, "uMax": u_max, "vMin": v_min, "vMax": v_max, "invZMin": inv_z_min, "invZMax": inv_z_max},
        "scaleLogMin": [s_min_0, s_min_0, s_min_2],
        "scaleLogMax": [s_max_0, s_max_0, s_max_2],
        "tierOffsets": [int(np.sum(coarse_mask)), int(n)],
        "rawBytes": len(raw_soa),
        "quality": quality,
        "engine": "depth_lama",
        "layered": "v5",
        "lamaUsed": used_lama,
        "device": "cuda" if device.type == "cuda" else "cpu",
        "inferMs": infer_ms,
        "compressedSoaBytes": len(gz_soa),
    }
    hdr_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    blob = VBSPLAT_MAGIC + struct.pack("<I", len(hdr_bytes)) + hdr_bytes + gz_soa
    meta["compressedBytes"] = len(blob)
    return blob, meta


def generate_depth_lama_vbsplat_from_image_path(
    image_path: Path,
    *,
    quality: str = "balanced",
    focal_mode: str = "auto",
) -> tuple[bytes, dict[str, Any]]:
    img_rgb, f_px, f_35mm = decode_image_for_sharp(image_path, focal_mode=focal_mode)
    return generate_depth_lama_vbsplat_from_rgb(img_rgb, f_px, f_35mm, quality=quality)


# ============================================================================
# TEMPORAL 3D VIDEO DEPTH STREAM ENGINE (Colab GPU/CPU -> H.264 `depth.mp4`)
# ============================================================================
_DEPTH_VIDEO_LOCK = threading.Lock()
_DEPTH_VIDEO_PIPE: tuple[Any, Any] | None = None
_DEPTH_VIDEO_DEVICE: str = "cpu"
_DEPTH_VIDEO_LAST_USED: float = 0.0
_DEPTH_VIDEO_TIMER: threading.Timer | None = None
DEPTH_VIDEO_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


def offload_video_depth_from_vram() -> None:
    """Move video & image depth models (and LaMa) off GPU VRAM to CPU RAM when idle."""
    global _DEPTH_VIDEO_DEVICE, _DEPTH_VIDEO_TIMER, _LAMA_MODEL
    offload_image_depth_from_vram()
    with _LAMA_LOCK:
        if _LAMA_MODEL is not None:
            try:
                import torch
                if hasattr(_LAMA_MODEL, "model") and hasattr(_LAMA_MODEL.model, "to"):
                    _LAMA_MODEL.model.to("cpu")
                    _LAMA_MODEL.device = torch.device("cpu")
            except Exception:
                pass
    with _DEPTH_VIDEO_LOCK:
        if _DEPTH_VIDEO_TIMER is not None:
            _DEPTH_VIDEO_TIMER.cancel()
            _DEPTH_VIDEO_TIMER = None
        if _DEPTH_VIDEO_PIPE is not None and _DEPTH_VIDEO_DEVICE == "cuda":
            try:
                import gc
                import torch
                _, model = _DEPTH_VIDEO_PIPE
                model.to("cpu")
                _DEPTH_VIDEO_DEVICE = "cpu"
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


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


def _get_or_load_video_depth_model() -> tuple[Any, Any, Any]:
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
            proc, model = _DEPTH_VIDEO_PIPE
            if _DEPTH_VIDEO_DEVICE != dev_str:
                model.to(dev_str)
                _DEPTH_VIDEO_DEVICE = dev_str
            _DEPTH_VIDEO_LAST_USED = time.monotonic()
            return proc, model, torch.device(dev_str)

        proc = AutoImageProcessor.from_pretrained(DEPTH_VIDEO_MODEL_ID, cache_dir=str(cache_dir))
        model = AutoModelForDepthEstimation.from_pretrained(DEPTH_VIDEO_MODEL_ID, cache_dir=str(cache_dir))
        model.eval()
        model.to(dev_str)
        _DEPTH_VIDEO_PIPE = (proc, model)
        _DEPTH_VIDEO_DEVICE = dev_str
        _DEPTH_VIDEO_LAST_USED = time.monotonic()
        return proc, model, torch.device(dev_str)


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


def generate_video_depth_mp4_from_path(
    video_path: Path,
    out_mp4_path: Path,
    *,
    max_fps: float = 20.0,
    max_long_edge: int = 512,
) -> dict[str, Any]:
    """
    Generate a temporally stabilized, scene-cut-aware H.264 `depth.mp4` companion stream on Colab:
      - Streams frames directly from ffmpeg -> batched Depth-Anything-V2 -> EMA temporal smoother -> ffmpeg libx264
      - Zero intermediate PNG disk bloat; ~50-70 FPS on T4 GPU!
    """
    global _DEPTH_VIDEO_LAST_USED
    t0 = time.perf_counter()
    orig_w, orig_h, src_fps, dur_sec = _probe_video_info(video_path)
    proc, model, device = _get_or_load_video_depth_model()

    import torch
    import torch.nn.functional as F

    target_fps = round(min(src_fps, max_fps if device.type == "cuda" else 10.0), 3)
    scale = min(1.0, float(max_long_edge) / float(max(orig_w, orig_h)))
    dw = max(64, int(round(orig_w * scale / 2.0) * 2))
    dh = max(64, int(round(orig_h * scale / 2.0) * 2))
    batch_size = 8 if device.type == "cuda" else 2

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
        "-pix_fmt", "gray",
        "-s", f"{dw}x{dh}",
        "-r", str(target_fps),
        "-i", "pipe:0",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "veryfast",
        "-crf", "22",
        "-g", "15",
        "-bf", "0",
        "-movflags", "+faststart",
        "-an",
        str(out_mp4_path),
    ]

    frame_bytes = dw * dh * 3
    dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    ema_depth: np.ndarray | None = None
    prev_luma: np.ndarray | None = None
    smooth_lo: float | None = None
    smooth_hi: float | None = None
    total_frames = 0

    def _flush_batch(rgb_frames: list[np.ndarray]) -> None:
        nonlocal ema_depth, prev_luma, smooth_lo, smooth_hi, total_frames
        if not rgb_frames:
            return
        inputs = proc(images=rgb_frames, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        with torch.inference_mode():
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = model(pixel_values=pixel_values)
            else:
                outputs = model(pixel_values=pixel_values)
            pred = F.interpolate(
                outputs.predicted_depth.unsqueeze(1).float(),
                size=(dh, dw),
                mode="bicubic",
                align_corners=False,
            )
            # Fast GPU 3x3 RGB-guided Joint Bilateral refinement so video depth edges snap cleanly onto silhouettes
            rgb_batch_t = (
                torch.from_numpy(np.stack(rgb_frames, axis=0))
                .to(device=device, dtype=torch.float32)
                .permute(0, 3, 1, 2)
                / 255.0
            )
            p_lo = torch.quantile(pred.flatten(1), 0.02, dim=1).view(-1, 1, 1, 1)
            p_hi = torch.quantile(pred.flatten(1), 0.98, dim=1).view(-1, 1, 1, 1)
            pred_n = torch.clamp((pred - p_lo) / torch.clamp(p_hi - p_lo, min=1e-5), 0.0, 1.0)
            pad_d = F.pad(pred_n, (1, 1, 1, 1), mode="replicate")
            pad_c = F.pad(rgb_batch_t, (1, 1, 1, 1), mode="replicate")
            acc_d = pred_n.clone()
            wsum_d = torch.ones_like(pred_n)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nb_d = pad_d[:, :, 1 + dy : 1 + dy + dh, 1 + dx : 1 + dx + dw]
                    nb_c = pad_c[:, :, 1 + dy : 1 + dy + dh, 1 + dx : 1 + dx + dw]
                    dd = nb_d - pred_n
                    dc2 = ((nb_c - rgb_batch_t) ** 2).mean(dim=1, keepdim=True)
                    wt = torch.exp(dd * dd * (-0.5 / (0.05 * 0.05)) + dc2 * (-0.5 / (0.06 * 0.06)))
                    acc_d = acc_d + nb_d * wt
                    wsum_d = wsum_d + wt
            pred_refined = (acc_d / wsum_d) * torch.clamp(p_hi - p_lo, min=1e-5) + p_lo
            depth_batch = pred_refined.squeeze(1).detach().cpu().numpy()
            del rgb_batch_t, p_lo, p_hi, pred_n, pad_d, pad_c, acc_d, wsum_d, pred_refined
        del pixel_values, outputs, pred

        for rgb, d_raw in zip(rgb_frames, depth_batch):
            luma = rgb[:, :, 0].astype(np.float32) * 0.299 + rgb[:, :, 1].astype(np.float32) * 0.587 + rgb[:, :, 2].astype(np.float32) * 0.114
            luma_diff = np.abs(luma - prev_luma) if prev_luma is not None else np.zeros_like(luma)
            is_cut = prev_luma is not None and float(np.mean(luma_diff)) > 34.0
            prev_luma = luma

            q_lo, q_hi = [float(v) for v in np.quantile(d_raw, [0.02, 0.98])]
            if smooth_lo is None or is_cut:
                smooth_lo, smooth_hi = q_lo, q_hi
            else:
                smooth_lo = smooth_lo * 0.80 + q_lo * 0.20
                smooth_hi = smooth_hi * 0.80 + q_hi * 0.20

            span = max((smooth_hi or 1.0) - (smooth_lo or 0.0), 1e-5)
            d_norm = np.clip((d_raw - (smooth_lo or 0.0)) / span, 0.0, 1.0)

            # Motion-adaptive per-pixel temporal EMA: static areas stay flicker-free, fast-moving limbs have 0 ghosting!
            if ema_depth is None or is_cut:
                ema_depth = d_norm
            else:
                depth_diff = np.abs(d_norm - ema_depth)
                motion_w = np.clip(np.maximum((luma_diff - 5.0) / 14.0, (depth_diff - 0.04) / 0.10), 0.0, 1.0)
                alpha_cur = 0.68 + 0.32 * motion_w
                ema_depth = alpha_cur * d_norm + (1.0 - alpha_cur) * ema_depth

            gray_u8 = np.clip(np.rint(ema_depth * 255.0), 0, 255).astype(np.uint8)
            assert enc_proc.stdin is not None
            enc_proc.stdin.write(gray_u8.tobytes())
            total_frames += 1

    try:
        batch_buf: list[np.ndarray] = []
        assert dec_proc.stdout is not None
        while True:
            raw = dec_proc.stdout.read(frame_bytes)
            if not raw or len(raw) < frame_bytes:
                break
            frame_np = np.frombuffer(raw, dtype=np.uint8).reshape((dh, dw, 3)).copy()
            batch_buf.append(frame_np)
            if len(batch_buf) >= batch_size:
                _flush_batch(batch_buf)
                batch_buf.clear()
        if batch_buf:
            _flush_batch(batch_buf)
            batch_buf.clear()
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
            enc_proc.wait(timeout=30)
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
        "format": "vbdepth-h264",
        "width": orig_w,
        "height": orig_h,
        "depthWidth": dw,
        "depthHeight": dh,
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
    max_fps: float = 20.0
    max_long_edge: int = 512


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
            if str(req.engine or "sharp").strip().lower() == "depth_lama":
                blob, meta = await asyncio.to_thread(
                    generate_depth_lama_vbsplat_from_image_path,
                    img_path,
                    quality=req.quality,
                    focal_mode=req.focal_mode,
                )
            else:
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
