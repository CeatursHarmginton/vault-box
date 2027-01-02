from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import httpx
try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image
from pydantic import BaseModel, Field

from .security import require_token

logger = logging.getLogger("vaultbox.colab.ai_autotag")

router = APIRouter(prefix="/ai/autotag", tags=["colab-autotag"], dependencies=[Depends(require_token)])

AUTOTAG_COMPANION_SLOT = "autotag.json"
AUTOTAG_SHEET_SLOT = "autotag.sheet.bin"
AUTOTAG_STORYBOARD_SLOT = "autotag.storyboard.bin"
AUTOTAG_PREVIEW_CLIP_SLOT = "autotag.preview_clip.mp4"
AUTOTAG_PIPELINE_VERSION = "cpu_meta_v7"
AUTOTAG_FEATURE_VERSIONS: dict[str, int] = {
    "rating": 3,
    "tags": 2,
    "preview": 1,
    "storyboard": 1,
    "previewClip": 2,
}

_VBSHEET_MAGIC = b"VBSHEET1"
_VBSHEET_KEY = hashlib.sha256(b"VaultBox-AI-Metadata-Sheet-v1").digest()


def encode_vbsheet_bytes(webp_bytes: bytes) -> bytes:
    if not webp_bytes:
        return b""
    n = len(webp_bytes)
    mask = (_VBSHEET_KEY * ((n // len(_VBSHEET_KEY)) + 1))[:n]
    xored = (int.from_bytes(webp_bytes, "little") ^ int.from_bytes(mask, "little")).to_bytes(n, "little")
    return _VBSHEET_MAGIC + xored


def decode_vbsheet_bytes(raw_bytes: bytes) -> bytes:
    if not raw_bytes:
        return b""
    if raw_bytes.startswith(b"RIFF") and b"WEBP" in raw_bytes[:16]:
        return raw_bytes
    if not raw_bytes.startswith(_VBSHEET_MAGIC):
        raise ValueError("Invalid VBSHEET binary header")
    payload = raw_bytes[len(_VBSHEET_MAGIC):]
    n = len(payload)
    if n == 0:
        return b""
    mask = (_VBSHEET_KEY * ((n // len(_VBSHEET_KEY)) + 1))[:n]
    return (int.from_bytes(payload, "little") ^ int.from_bytes(mask, "little")).to_bytes(n, "little")

AUTOTAG_PRESETS: dict[str, dict[str, Any]] = {
    "fast": {"sample_fps": 0.5, "nudenet_model": "320n", "use_clip": False, "max_edge": 320, "delta_thresh": 1.6, "max_reuse_ms": 4000},
    "balanced": {"sample_fps": 1.0, "nudenet_model": "320n", "use_clip": True, "max_edge": 320, "delta_thresh": 1.35, "max_reuse_ms": 3500},
    "detail": {"sample_fps": 2.0, "nudenet_model": "640m", "use_clip": True, "max_edge": 448, "delta_thresh": 0.85, "max_reuse_ms": 2000},
}

_NUDENET_640M_URL = "https://github.com/notAI-tech/NudeNet/releases/download/v3.4-weights/640m.onnx"
_MOBILECLIP_REPO = "felixhrdyn/mobileclip2-s0-onnx"

_CONTEXT_TAG_PROMPTS: list[tuple[str, str]] = [
    ("Closeup Pussy", "close up view of naked female pussy vulva spread"),
    ("Fingering/Spread", "naked woman fingering pussy or spreading legs on camera"),
    ("Blowjob", "woman sucking penis blowjob deepthroat oral sex close up"),
    ("Titfuck", "woman squeezing penis between naked breasts titfuck paizuri"),
    ("Breast/Tit", "naked woman showing large breasts tits close up"),
    ("Cowgirl", "woman riding on top in cowgirl sexual position"),
    ("Doggy", "couple in doggy style sexual position from behind"),
    ("Missionary", "couple in missionary sexual position facing each other"),
    ("Sex/Action", "two adults having explicit sexual intercourse close up"),
    ("Oral", "person performing oral intimacy close up"),
    ("Solo/Toy", "naked person masturbating or using adult toy on camera"),
    ("Striptease", "person undressing topless or posing nude teasing camera"),
    ("POV", "first person point of view intimate camera angle"),
    ("Bedroom", "couple in a bedroom on a bed indoors"),
    ("Sofa", "couple on a living room couch or sofa indoors"),
    ("Bathroom", "person in a bathroom or shower"),
    ("Couple", "two adults together intimately"),
    ("Solo", "single person posing alone on camera"),
    ("Chatting/Idle", "clothed person sitting talking to webcam or empty room"),
    ("Brand/Intro", "channel logo intro title card text graphic bumper watermark screen"),
    ("Outro/Credits", "end screen subscribe credits text banner"),
]

_INSTALL_LOCK = threading.Lock()
_MODEL_LOCK = threading.Lock()
_NUDENET_CACHE: dict[str, Any] = {}
_CLIP_CACHE: dict[str, Any] = {}
_ACTIVE_ANALYSES: dict[str, dict[str, Any]] = {}


def _cache_dir() -> Path:
    from .config import BASE_DIR
    d = BASE_DIR / "models" / "autotag"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _find_ffmpeg_bin(tool: str = "ffmpeg") -> str:
    found = shutil.which(tool)
    if found:
        return found
    return tool


def _has_nvidia_gpu() -> bool:
    """Return True if an NVIDIA CUDA GPU is accessible via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return False
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=4,
        ).strip()
        return bool(out)
    except Exception:
        return False


def _ensure_cuda_lib_paths() -> None:
    """Expose pip-installed NVIDIA libs and Colab driver libs before loading ORT/FFmpeg CUDA."""
    if os.name == "nt":
        return
    import importlib.util

    extra_dirs: list[str] = []
    for mod_name in (
        "nvidia.cublas.lib",
        "nvidia.cudnn.lib",
        "nvidia.cuda_runtime.lib",
        "nvidia.cufft.lib",
        "nvidia.curand.lib",
        "nvidia.nvjitlink.lib",
    ):
        try:
            spec = importlib.util.find_spec(mod_name)
            if spec and spec.submodule_search_locations:
                extra_dirs.extend(str(p) for p in spec.submodule_search_locations)
        except Exception:
            pass
    for sys_dir in ("/usr/lib64-nvidia", "/usr/local/nvidia/lib64", "/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"):
        if os.path.isdir(sys_dir):
            extra_dirs.append(sys_dir)
    if extra_dirs:
        cur = os.environ.get("LD_LIBRARY_PATH", "")
        merged = ":".join(dict.fromkeys([*extra_dirs, *(p for p in cur.split(":") if p)]))
        os.environ["LD_LIBRARY_PATH"] = merged


def _resolve_gpu_batch_size() -> int:
    raw = str(os.environ.get("AUTOTAG_GPU_BATCH_SIZE") or "").strip()
    if raw.isdigit():
        return max(1, min(32, int(raw)))
    return 8


def is_autotag_installed() -> bool:
    import importlib.util
    return (
        importlib.util.find_spec("onnxruntime") is not None
        and importlib.util.find_spec("cv2") is not None
        and importlib.util.find_spec("nudenet") is not None
    )


def _resolve_ort_runtime_info() -> tuple[list[str], int]:
    cores = int(os.cpu_count() or 2)
    env_threads = str(os.environ.get("AUTOTAG_ORT_THREADS") or "").strip()
    if env_threads.isdigit() and int(env_threads) >= 1:
        intra_threads = max(1, min(16, int(env_threads)))
    else:
        intra_threads = max(1, min(8, cores))
    providers = ["CPUExecutionProvider"]
    try:
        if _has_nvidia_gpu():
            _ensure_cuda_lib_paths()
        import onnxruntime as ort
        avail = list(ort.get_available_providers() or [])
        if "CUDAExecutionProvider" in avail:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    except Exception:
        pass
    return providers, intra_threads


def get_autotag_status() -> dict[str, Any]:
    installed = is_autotag_installed()
    cpu_cores = int(os.cpu_count() or 2)
    providers, intra_threads = _resolve_ort_runtime_info() if installed else (["CPUExecutionProvider"], max(1, min(8, cpu_cores)))
    has_cuda = "CUDAExecutionProvider" in providers
    return {
        "installed": installed,
        "device": "cuda" if has_cuda else "cpu",
        "accelerator": "gpu" if has_cuda else "cpu",
        "cpuCores": cpu_cores,
        "intraOpThreads": intra_threads,
        "gpuBatchSize": _resolve_gpu_batch_size() if has_cuda else 1,
        "modelsLoaded": {
            "nudenet": list(_NUDENET_CACHE.keys()),
            "mobileclip": bool(_CLIP_CACHE.get("ready")),
        },
        "presets": list(AUTOTAG_PRESETS.keys()),
        "pipeline": AUTOTAG_PIPELINE_VERSION,
    }


def _reload_onnxruntime_after_install() -> None:
    """Drop stale onnxruntime/nudenet modules and cached sessions after switching CPU->GPU ORT."""
    with _MODEL_LOCK:
        _NUDENET_CACHE.clear()
        _CLIP_CACHE.clear()
    for mod_name in list(sys.modules.keys()):
        if mod_name == "onnxruntime" or mod_name.startswith("onnxruntime."):
            sys.modules.pop(mod_name, None)


def ensure_autotag_installed(preload_weights: bool = True, use_clip: bool = True) -> dict[str, Any]:
    """Install ONNX dependencies on demand (onnxruntime-gpu when CUDA GPU is detected, else CPU onnxruntime)."""
    with _INSTALL_LOCK:
        has_gpu = _has_nvidia_gpu()
        if has_gpu:
            _ensure_cuda_lib_paths()

        if not is_autotag_installed():
            base_pkgs = [
                "opencv-python-headless>=4.9.0",
                "nudenet>=3.4.0",
                "huggingface_hub>=0.23.0",
                "tokenizers>=0.19.0",
            ]
            if has_gpu:
                logger.info("[Auto-Tag] GPU detected — installing GPU ONNX dependencies (onnxruntime-gpu, nudenet)...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", *base_pkgs])
                # nudenet pulls CPU `onnxruntime`; replace it with `onnxruntime-gpu` so CUDAExecutionProvider is active
                subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "onnxruntime"], check=False)
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "onnxruntime-gpu>=1.18.0"])
                _ensure_cuda_lib_paths()
                _reload_onnxruntime_after_install()
            else:
                logger.info("[Auto-Tag] Installing CPU ONNX dependencies (onnxruntime, opencv-python-headless, nudenet)...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "onnxruntime>=1.17.0", *base_pkgs])
        elif has_gpu:
            # Upgrade CPU-only onnxruntime to onnxruntime-gpu if GPU is available but CUDA provider is missing
            providers, _ = _resolve_ort_runtime_info()
            if "CUDAExecutionProvider" not in providers:
                try:
                    logger.info("[Auto-Tag] GPU detected with CPU-only onnxruntime — upgrading to onnxruntime-gpu...")
                    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "onnxruntime"], check=False)
                    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "onnxruntime-gpu>=1.18.0"])
                    _ensure_cuda_lib_paths()
                    _reload_onnxruntime_after_install()
                except Exception as exc:
                    logger.warning("[Auto-Tag] Could not upgrade to onnxruntime-gpu (%s); continuing on CPU.", exc)

        if preload_weights:
            _get_nudenet_detector("320n")
            if use_clip:
                try:
                    _get_mobileclip_sessions()
                except Exception as exc:
                    logger.warning("[Auto-Tag] Optional MobileCLIP preload skipped: %s", exc)
    return get_autotag_status()


def _create_onnx_session(model_path: str) -> Any:
    import onnxruntime as ort
    providers, intra_threads = _resolve_ort_runtime_info()
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = True
    try:
        opts.add_session_config_entry("session.set_denormal_as_zero", "1")
    except Exception:
        pass
    try:
        return ort.InferenceSession(model_path, sess_options=opts, providers=providers)
    except Exception as exc:
        if "CUDAExecutionProvider" in providers:
            logger.warning("[Auto-Tag] CUDAExecutionProvider failed (%s); falling back to CPUExecutionProvider.", exc)
            return ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        raise


_create_cpu_onnx_session = _create_onnx_session


def _find_bundled_nudenet_onnx() -> Path | None:
    try:
        import nudenet
        pkg_dir = Path(nudenet.__file__).resolve().parent
        for cand in ("320n.onnx", "best.onnx"):
            p = pkg_dir / cand
            if p.is_file():
                return p
    except Exception:
        pass
    return None


def _get_nudenet_detector(variant: str = "320n") -> Any:
    key = "640m" if str(variant).lower() == "640m" else "320n"
    with _MODEL_LOCK:
        if key in _NUDENET_CACHE:
            return _NUDENET_CACHE[key]
        from nudenet import NudeDetector

        providers, _ = _resolve_ort_runtime_info()
        explicit_model: Path | None = None
        if key == "640m":
            model_file = _cache_dir() / "nudenet_640m.onnx"
            if not model_file.is_file():
                try:
                    logger.info("[Auto-Tag] Downloading NudeNet 640m ONNX...")
                    urllib.request.urlretrieve(_NUDENET_640M_URL, str(model_file))
                except Exception as exc:
                    logger.warning("[Auto-Tag] 640m download failed (%s), falling back to 320n", exc)
                    key = "320n"
                    if "320n" in _NUDENET_CACHE:
                        return _NUDENET_CACHE["320n"]
            if key == "640m" and model_file.is_file():
                explicit_model = model_file

        if explicit_model is not None:
            det = NudeDetector(model_path=str(explicit_model), inference_resolution=640, providers=providers)
            onnx_path = explicit_model
        else:
            det = NudeDetector(providers=providers)
            onnx_path = _find_bundled_nudenet_onnx()

        # Re-bind onnx_session with tuned thread count & graph optimization enabled
        if onnx_path is not None and onnx_path.is_file() and hasattr(det, "onnx_session"):
            try:
                det.onnx_session = _create_onnx_session(str(onnx_path))
            except Exception as exc:
                logger.debug("[Auto-Tag] Could not tune NudeNet SessionOptions (%s)", exc)

        _NUDENET_CACHE[key] = det
        return det


def _get_mobileclip_sessions() -> dict[str, Any] | None:
    with _MODEL_LOCK:
        if _CLIP_CACHE.get("ready"):
            return _CLIP_CACHE
        if _CLIP_CACHE.get("failed"):
            return None
        try:
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer

            vis_path = hf_hub_download(repo_id=_MOBILECLIP_REPO, filename="vision_model.onnx", cache_dir=str(_cache_dir()))
            try:
                txt_path = hf_hub_download(repo_id=_MOBILECLIP_REPO, filename="text_model_quantized.onnx", cache_dir=str(_cache_dir()))
            except Exception:
                txt_path = hf_hub_download(repo_id=_MOBILECLIP_REPO, filename="text_model.onnx", cache_dir=str(_cache_dir()))
            tok_path = hf_hub_download(repo_id=_MOBILECLIP_REPO, filename="tokenizer.json", cache_dir=str(_cache_dir()))

            vis_sess = _create_cpu_onnx_session(vis_path)
            txt_sess = _create_cpu_onnx_session(txt_path)
            tokenizer = Tokenizer.from_file(tok_path)

            vis_in = vis_sess.get_inputs()[0]
            vis_shape = vis_in.shape
            img_size = int(vis_shape[2]) if len(vis_shape) >= 4 and isinstance(vis_shape[2], int) else 256

            txt_in_name = txt_sess.get_inputs()[0].name
            prompts = [p[1] for p in _CONTEXT_TAG_PROMPTS]
            encoded = tokenizer.encode_batch(prompts)
            max_len = max((len(e.ids) for e in encoded), default=77)
            ctx_len = 77 if max_len <= 77 else max_len
            txt_shape = txt_sess.get_inputs()[0].shape
            if len(txt_shape) >= 2 and isinstance(txt_shape[1], int):
                ctx_len = txt_shape[1]
            ids_mat = np.zeros((len(encoded), ctx_len), dtype=np.int64)
            for r_i, enc in enumerate(encoded):
                seq = enc.ids[:ctx_len]
                ids_mat[r_i, : len(seq)] = seq

            txt_emb = txt_sess.run(None, {txt_in_name: ids_mat})[0]
            txt_norms = np.linalg.norm(txt_emb, axis=-1, keepdims=True)
            txt_emb = txt_emb / np.maximum(txt_norms, 1e-8)

            _CLIP_CACHE.update({
                "ready": True,
                "vis_sess": vis_sess,
                "vis_in_name": vis_in.name,
                "img_size": img_size,
                "txt_emb": txt_emb,
                "tag_names": [p[0] for p in _CONTEXT_TAG_PROMPTS],
            })
            return _CLIP_CACHE
        except Exception as exc:
            logger.warning("[Auto-Tag] MobileCLIP unavailable (%s); continuing with NudeNet+Motion+Audio.", exc)
            _CLIP_CACHE["failed"] = True
            return None


def _analyze_clip_context_and_boost(
    rgb_frames: list[np.ndarray],
    emb_collector: list[np.ndarray] | None = None,
) -> tuple[list[str], float]:
    if not rgb_frames:
        return [], 0.0
    clip = _get_mobileclip_sessions()
    if not clip:
        return [], 0.0
    img_size = int(clip["img_size"])
    vis_sess = clip["vis_sess"]
    vis_in = clip["vis_in_name"]
    txt_emb = clip["txt_emb"]
    tag_names: list[str] = clip["tag_names"]

    vis_in_meta = vis_sess.get_inputs()[0]
    vis_batch_dim = vis_in_meta.shape[0] if getattr(vis_in_meta, "shape", None) else 1
    supports_batch = not isinstance(vis_batch_dim, int) or vis_batch_dim <= 0

    prep_tensors = []
    for rgb in rgb_frames[:3]:
        pil = Image.fromarray(rgb)
        w, h = pil.size
        scale = img_size / max(1, min(w, h))
        pil = pil.resize((max(img_size, round(w * scale)), max(img_size, round(h * scale))), Image.Resampling.BILINEAR)
        nw, nh = pil.size
        left, top = (nw - img_size) // 2, (nh - img_size) // 2
        pil = pil.crop((left, top, left + img_size, top + img_size))
        prep_tensors.append((np.asarray(pil, dtype=np.float32) / 255.0).transpose(2, 0, 1))

    embs = []
    if supports_batch and len(prep_tensors) > 1:
        try:
            batch_arr = np.stack(prep_tensors, axis=0)
            batch_emb = vis_sess.run(None, {vis_in: batch_arr})[0]
            batch_emb = batch_emb / np.maximum(np.linalg.norm(batch_emb, axis=-1, keepdims=True), 1e-8)
            embs = [batch_emb[i] for i in range(len(prep_tensors))]
        except Exception:
            embs = []

    if not embs:
        for t in prep_tensors:
            emb = vis_sess.run(None, {vis_in: t[None, :, :, :]})[0]
            emb = emb / np.maximum(np.linalg.norm(emb, axis=-1, keepdims=True), 1e-8)
            embs.append(emb[0])

    mean_emb = np.mean(np.stack(embs, axis=0), axis=0)
    mean_emb = mean_emb / np.maximum(np.linalg.norm(mean_emb), 1e-8)
    if emb_collector is not None:
        emb_collector.append(mean_emb.astype(np.float32))
    sims = mean_emb @ txt_emb.T  # cosine similarities
    logits = (sims - np.max(sims)) * 22.0
    probs = np.exp(logits)
    probs = probs / np.maximum(np.sum(probs), 1e-8)

    prob_map = dict(zip(tag_names, probs.tolist()))
    pussy_focus_prob = float(prob_map.get("Closeup Pussy", 0.0) + prob_map.get("Fingering/Spread", 0.0))
    blowjob_prob = float(prob_map.get("Blowjob", 0.0))
    tit_focus_prob = float(prob_map.get("Titfuck", 0.0) + prob_map.get("Breast/Tit", 0.0))
    pose_prob = float(prob_map.get("Cowgirl", 0.0) + prob_map.get("Doggy", 0.0) + prob_map.get("Missionary", 0.0))
    intense_prob = float(
        prob_map.get("Sex/Action", 0.0)
        + prob_map.get("Oral", 0.0)
        + blowjob_prob
        + prob_map.get("Solo/Toy", 0.0)
        + pussy_focus_prob
        + float(prob_map.get("Titfuck", 0.0))
        + pose_prob
    )
    idle_prob = float(prob_map.get("Chatting/Idle", 0.0))
    brand_prob = float(prob_map.get("Brand/Intro", 0.0) + prob_map.get("Outro/Credits", 0.0))
    tease_prob = float(prob_map.get("Striptease", 0.0))

    score_delta = 0.0
    if pussy_focus_prob >= 0.24:
        score_delta = 1.65
    elif blowjob_prob >= 0.22:
        score_delta = 1.55
    elif tit_focus_prob >= 0.26:
        score_delta = 1.4
    elif pose_prob >= 0.26 or intense_prob >= 0.40:
        score_delta = 1.25
    elif brand_prob >= 0.26 and intense_prob < 0.16:
        score_delta = -3.5
    elif idle_prob >= 0.36 and intense_prob < 0.16:
        score_delta = -1.35
    elif tease_prob >= 0.32:
        score_delta = 0.45

    ranked = sorted(zip(tag_names, probs.tolist(), sims.tolist()), key=lambda x: x[1], reverse=True)
    picked: list[str] = []
    for name, prob, raw_sim in ranked[:5]:
        if name in ("Chatting/Idle", "Brand/Intro", "Outro/Credits"):
            continue
        if prob >= 0.16 or raw_sim >= 0.24:
            picked.append(name)
        if len(picked) >= 3:
            break
    return picked, score_delta


def _classify_context_tags_clip(rgb_frames: list[np.ndarray]) -> list[str]:
    tags, _ = _analyze_clip_context_and_boost(rgb_frames)
    return tags


class CorruptVideoError(RuntimeError):
    """Raised when a downloaded media file is empty, non-video, or has an unreadable container."""


def _sniff_invalid_media_head(video_path: str) -> tuple[int, str]:
    p = Path(video_path)
    if not p.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    size = int(p.stat().st_size)
    if size <= 0:
        raise CorruptVideoError("File video rỗng (0 bytes)")
    try:
        with p.open("rb") as fh:
            head = fh.read(512)
    except Exception:
        return size, ""
    head_l = head.lstrip().lower()
    text_prefixes = (b"<!doctype", b"<html", b"<?xml", b'{"error', b'{"errno', b"error ", b"403 ", b"404 ")
    if any(head_l.startswith(pfx) for pfx in text_prefixes):
        snippet = head_l[:80].decode("utf-8", errors="replace").replace("\n", " ").strip()
        raise CorruptVideoError(f"File tải về là trang lỗi HTML/JSON ({size} bytes): {snippet}")
    return size, ""


def _parse_ffprobe_json(raw_json: str) -> dict[str, Any] | None:
    try:
        data = json.loads(raw_json or "{}")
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
    dur_s = float(v_stream.get("duration") or fmt.get("duration") or 0.0)
    w = int(v_stream.get("width") or 640)
    h = int(v_stream.get("height") or 360)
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
        "durationSec": max(0.0, dur_s),
        "width": w,
        "height": h,
        "fps": fps_val,
        "codec": codec,
        "bitRateKbps": br_kbps,
        "hasAudio": has_audio,
    }


def _probe_video_cv2(video_path: str) -> dict[str, Any] | None:
    try:
        import cv2  # type: ignore
    except Exception:
        return None
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            return None
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            return None
        fh, fw = frame.shape[:2]
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or fw or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or fh or 360)
        fps_val = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (0.5 <= fps_val <= 240.0):
            fps_val = 0.0
        n_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        dur_s = (n_frames / fps_val) if (n_frames > 0 and fps_val > 0.5) else 0.0
        return {
            "durationSec": max(0.0, dur_s),
            "width": max(16, w),
            "height": max(16, h),
            "fps": round(fps_val, 2) if fps_val > 0 else 0.0,
            "codec": "",
            "bitRateKbps": 0,
            "hasAudio": False,
        }
    except Exception:
        return None
    finally:
        cap.release()


def _probe_video_meta(video_path: str) -> dict[str, Any]:
    file_size, _ = _sniff_invalid_media_head(video_path)
    ffprobe = _find_ffmpeg_bin("ffprobe")
    base_entries = [
        "-show_entries", "stream=codec_type,codec_name,width,height,r_frame_rate,duration,bit_rate",
        "-show_entries", "format=duration,bit_rate",
        "-of", "json",
        video_path,
    ]
    attempts = [
        [ffprobe, "-v", "error", *base_entries],
        [
            ffprobe, "-v", "error",
            "-err_detect", "ignore_err",
            "-fflags", "+genpts+igndts+discardcorrupt",
            "-analyzeduration", "15000000",
            "-probesize", "15000000",
            *base_entries,
        ],
    ]
    last_err = ""
    for cmd in attempts:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=25)
        except Exception as exc:
            last_err = str(exc)
            continue
        if res.returncode == 0:
            parsed = _parse_ffprobe_json(res.stdout)
            if parsed is not None:
                return parsed
            last_err = "No video stream found in container"
        else:
            err_line = (res.stderr or "").strip().splitlines()
            last_err = (err_line[-1] if err_line else f"ffprobe exit code {res.returncode}")[:220]

    cv2_meta = _probe_video_cv2(video_path)
    if cv2_meta is not None:
        logger.warning("[Auto-Tag] ffprobe failed (%s), recovered via OpenCV VideoCapture: %s", last_err, Path(video_path).name)
        return cv2_meta

    size_mb = file_size / (1024.0 * 1024.0)
    raise CorruptVideoError(
        f"Không đọc được video ({size_mb:.1f} MB): {last_err or 'file hỏng hoặc sai định dạng'}"
    )


def _compute_scaled_dims(src_w: int, src_h: int, max_edge: int) -> tuple[int, int]:
    src_w = max(16, int(src_w))
    src_h = max(16, int(src_h))
    if src_w >= src_h:
        out_w = min(src_w, max_edge)
        out_h = max(16, int(round(src_h * (out_w / src_w))))
    else:
        out_h = min(src_h, max_edge)
        out_w = max(16, int(round(src_w * (out_h / src_h))))
    out_w -= out_w % 2
    out_h -= out_h % 2
    return max(16, out_w), max(16, out_h)


def _extract_audio_rms_curve(video_path: str, bucket_sec: float = 1.0) -> list[float]:
    ffmpeg = _find_ffmpeg_bin("ffmpeg")
    sr = 8000
    cmd = [
        ffmpeg, "-v", "error", "-nostdin",
        "-i", video_path,
        "-vn", "-ac", "1", "-ar", str(sr),
        "-f", "s16le", "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=90)
        raw = proc.stdout
        if not raw or len(raw) < 4:
            return []
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        step = max(1, int(sr * bucket_sec))
        n_buckets = max(1, math.ceil(len(samples) / step))
        rms_vals = []
        for i in range(n_buckets):
            seg = samples[i * step : (i + 1) * step]
            if len(seg) == 0:
                rms_vals.append(0.0)
            else:
                rms_vals.append(float(np.sqrt(np.mean(seg * seg))))
        arr = np.asarray(rms_vals, dtype=np.float32)
        ref = float(np.percentile(arr, 95)) if len(arr) >= 4 else float(np.max(arr))
        if ref <= 1e-6:
            return [0.0] * len(rms_vals)
        norm = np.clip(arr / ref, 0.0, 1.0)
        return [round(float(x), 3) for x in norm.tolist()]
    except Exception as exc:
        logger.debug("[Auto-Tag] Audio RMS extraction skipped: %s", exc)
        return []


def _iter_cv2_frames(
    video_path: str,
    width: int,
    height: int,
    sample_fps: float,
    *,
    pix_fmt: str = "bgr24",
):
    import cv2  # type: ignore

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return
    try:
        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (1.0 <= src_fps <= 240.0):
            src_fps = 30.0
        step_frames = max(1.0, src_fps / max(0.1, float(sample_fps)))
        next_target = 0.0
        raw_idx = 0
        out_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if raw_idx + 1e-6 >= next_target:
                resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
                if pix_fmt == "rgb24":
                    resized = resized[:, :, ::-1]
                t_ms = int(round((out_idx / sample_fps) * 1000.0))
                yield out_idx, t_ms, np.ascontiguousarray(resized)
                out_idx += 1
                next_target += step_frames
            raw_idx += 1
    finally:
        cap.release()


def _iter_ffmpeg_frames(
    video_path: str,
    width: int,
    height: int,
    sample_fps: float,
    *,
    pix_fmt: str = "bgr24",
):
    ffmpeg = _find_ffmpeg_bin("ffmpeg")
    frame_bytes = width * height * 3

    def _run_pipe(skip_noref: bool, tolerant: bool = False, use_cuda: bool = False):
        cmd = [ffmpeg, "-v", "error", "-nostdin", "-threads", "0"]
        if use_cuda:
            _ensure_cuda_lib_paths()
            cmd.extend(["-hwaccel", "cuda"])
        if tolerant:
            cmd.extend([
                "-err_detect", "ignore_err",
                "-fflags", "+genpts+igndts+discardcorrupt",
                "-analyzeduration", "15000000",
                "-probesize", "15000000",
            ])
        if skip_noref:
            cmd.extend(["-skip_frame", "noref"])
        cmd.extend([
            "-i", video_path,
            "-vf", f"fps={sample_fps:.4f},scale={width}:{height}:flags=fast_bilinear",
            "-pix_fmt", pix_fmt,
            "-f", "rawvideo",
            "pipe:1",
        ])
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=max(frame_bytes * 4, 65536),
            env=os.environ.copy() if use_cuda else None,
        )
        frame_q: queue.Queue[bytes | None] = queue.Queue(maxsize=4)
        stop_ev = threading.Event()

        def _reader() -> None:
            try:
                assert proc.stdout is not None
                while not stop_ev.is_set():
                    buf = proc.stdout.read(frame_bytes)
                    if not buf or len(buf) < frame_bytes:
                        break
                    while not stop_ev.is_set():
                        try:
                            frame_q.put(buf, timeout=0.25)
                            break
                        except queue.Full:
                            continue
            finally:
                try:
                    frame_q.put(None, timeout=0.25)
                except queue.Full:
                    pass

        reader_t = threading.Thread(target=_reader, daemon=True)
        reader_t.start()
        idx = 0
        try:
            while True:
                buf = frame_q.get()
                if buf is None:
                    break
                arr = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 3))
                t_ms = int(round((idx / sample_fps) * 1000.0))
                yield idx, t_ms, arr
                idx += 1
        finally:
            stop_ev.set()
            if proc.stdout:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
            reader_t.join(timeout=2.0)

    emitted_any = False
    if _has_nvidia_gpu():
        for item in _run_pipe(skip_noref=False, tolerant=False, use_cuda=True):
            emitted_any = True
            yield item
    if not emitted_any:
        for item in _run_pipe(skip_noref=True, tolerant=False, use_cuda=False):
            emitted_any = True
            yield item
    if not emitted_any:
        for item in _run_pipe(skip_noref=False, tolerant=True, use_cuda=False):
            emitted_any = True
            yield item
    if not emitted_any:
        yield from _iter_cv2_frames(video_path, width, height, sample_fps, pix_fmt=pix_fmt)


def _iter_ffmpeg_rgb_frames(
    video_path: str,
    width: int,
    height: int,
    sample_fps: float,
):
    yield from _iter_ffmpeg_frames(video_path, width, height, sample_fps, pix_fmt="rgb24")


_EXPLICIT_HIGH_LABELS = {
    "FEMALE_GENITALIA_EXPOSED": 4.9,
    "FEMALE_BREAST_EXPOSED": 3.6,
    "ANUS_EXPOSED": 3.3,
    "MALE_GENITALIA_EXPOSED": 2.4,
}
_EXPLICIT_MID_LABELS = {
    "BUTTOCKS_EXPOSED": 2.4,
}
_SOFT_LABELS = {
    "FEMALE_GENITALIA_COVERED": 1.35,
    "FEMALE_BREAST_COVERED": 1.25,
    "BUTTOCKS_COVERED": 0.95,
    "BELLY_EXPOSED": 0.6,
    "ARMPITS_EXPOSED": 0.3,
}
_TAG_FRIENDLY_MAP = {
    "FEMALE_GENITALIA_EXPOSED": "Genitalia",
    "MALE_GENITALIA_EXPOSED": "Genitalia",
    "ANUS_EXPOSED": "Anus",
    "FEMALE_BREAST_EXPOSED": "Breast",
    "BUTTOCKS_EXPOSED": "Buttocks",
    "FEMALE_BREAST_COVERED": "Lingerie/Soft",
    "FEMALE_GENITALIA_COVERED": "Lingerie/Soft",
    "BUTTOCKS_COVERED": "Lingerie/Soft",
    "BELLY_EXPOSED": "Torso",
    "FACE_FEMALE": "Face",
    "FACE_MALE": "Face",
    "FEET_EXPOSED": "Feet",
}


def _compute_luma_blur_motion(
    frame: np.ndarray,
    prev_gray_small: np.ndarray | None,
    *,
    is_bgr: bool = False,
) -> tuple[float, float, float, np.ndarray]:
    try:
        import cv2
        cvt_code = cv2.COLOR_BGR2GRAY if is_bgr else cv2.COLOR_RGB2GRAY
        small_gray = cv2.resize(cv2.cvtColor(frame, cvt_code), (160, 90), interpolation=cv2.INTER_AREA)
        lap_var = float(cv2.Laplacian(small_gray, cv2.CV_32F).var())
        diff_u8 = cv2.absdiff(small_gray, prev_gray_small) if prev_gray_small is not None else None
    except ImportError:
        rgb_src = frame[:, :, ::-1] if is_bgr else frame
        pil_gray = Image.fromarray(rgb_src).convert("L").resize((160, 90), Image.Resampling.BILINEAR)
        small_gray = np.asarray(pil_gray, dtype=np.uint8)
        g = small_gray.astype(np.float32)
        lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
        lap_var = float(np.var(lap)) if lap.size else 0.0
        diff_u8 = np.abs(small_gray.astype(np.int16) - prev_gray_small.astype(np.int16)).astype(np.uint8) if prev_gray_small is not None else None

    brightness = float(np.mean(small_gray)) / 255.0
    motion_score = 0.0
    if diff_u8 is not None:
        active_ratio = float(np.mean(diff_u8 > 12))
        mean_mag = float(np.mean(diff_u8)) / 42.0
        motion_score = float(np.clip(0.55 * mean_mag + 0.45 * min(1.0, active_ratio * 2.4), 0.0, 1.0))
    return brightness, lap_var, motion_score, small_gray


def _apply_audio_to_record(rec: dict[str, Any], aux: dict[str, Any], audio_energy: float) -> None:
    high_sum = float(aux["high_sum"])
    mid_sum = float(aux["mid_sum"])
    soft_sum = float(aux["soft_sum"])
    motion_score = float(aux["motion"])
    brightness = float(aux["brightness"])
    lap_var = float(aux["lap_var"])
    base_visual = float(aux["base_visual"])

    audio_e = float(audio_energy)
    audio_pts = audio_e * 1.55 if (high_sum > 0 or mid_sum > 0.6) else audio_e * 0.45
    score = round(float(np.clip(base_visual + audio_pts, 0.0, 10.0)), 2)

    if brightness < 0.06 or (lap_var < 16.0 and high_sum == 0 and mid_sum == 0):
        category = "static_outro"
    elif (high_sum >= 2.1 and (motion_score >= 0.36 or audio_e >= 0.50) and score >= 7.5) or score >= 8.2:
        category = "action_climax"
    elif (high_sum >= 1.35 and score >= 5.6) or (mid_sum >= 1.6 and motion_score >= 0.40 and score >= 5.8):
        category = "action_main"
    elif (high_sum >= 0.7 or mid_sum >= 1.0) and score >= 4.0:
        category = "foreplay"
    elif soft_sum >= 0.55 or mid_sum >= 0.35 or high_sum > 0:
        category = "tease_soft"
    else:
        category = "talk_intro"

    rec["score"] = score
    rec["category"] = category
    rec["audio"] = round(audio_e, 3)


def _compute_frame_visual_record(
    frame: np.ndarray,
    prev_gray_small: np.ndarray | None,
    detector: Any,
    *,
    is_bgr: bool = False,
    precomputed_detections: list[dict[str, Any]] | None = None,
    precomputed_motion: tuple[float, float, float, np.ndarray] | None = None,
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    h, w = frame.shape[:2]
    frame_area = float(max(1, h * w))

    if precomputed_motion is not None:
        brightness, lap_var, motion_score, small_gray = precomputed_motion
    else:
        brightness, lap_var, motion_score, small_gray = _compute_luma_blur_motion(frame, prev_gray_small, is_bgr=is_bgr)

    blur_penalty = 1.4 if lap_var < 22.0 else (0.5 if lap_var < 50.0 else 0.0)
    dark_penalty = 1.8 if brightness < 0.07 else (0.7 if brightness < 0.14 else 0.0)

    if precomputed_detections is not None:
        detections = precomputed_detections
    else:
        bgr = frame if is_bgr else frame[:, :, ::-1].copy()
        detections = detector.detect(bgr) or []

    high_sum = 0.0
    mid_sum = 0.0
    soft_sum = 0.0
    max_explicit_area = 0.0
    has_face = False
    has_pussy = False
    has_tit = False
    raw_labels: list[str] = []
    friendly_tags: set[str] = set()

    for det in detections:
        cls = str(det.get("class") or "")
        conf = float(det.get("score") or 0.0)
        if conf < 0.28:
            continue
        box = det.get("box") or [0, 0, 0, 0]
        bw = max(0.0, float(box[2])) if len(box) >= 4 else 0.0
        bh = max(0.0, float(box[3])) if len(box) >= 4 else 0.0
        area_ratio = (bw * bh) / frame_area
        area_boost = 1.0 + min(0.75, area_ratio * 2.6)

        if cls in ("FACE_FEMALE", "FACE_MALE"):
            has_face = True
        if cls in _EXPLICIT_HIGH_LABELS:
            # Guard against low-confidence skin-fold false positives on real cams
            if conf < 0.36:
                continue
            if cls == "FEMALE_GENITALIA_EXPOSED":
                has_pussy = True
            elif cls == "FEMALE_BREAST_EXPOSED":
                has_tit = True
            high_sum += _EXPLICIT_HIGH_LABELS[cls] * conf * area_boost
            max_explicit_area = max(max_explicit_area, area_ratio)
            raw_labels.append(cls)
        elif cls in _EXPLICIT_MID_LABELS:
            if conf < 0.30:
                continue
            mid_sum += _EXPLICIT_MID_LABELS[cls] * conf * area_boost
            max_explicit_area = max(max_explicit_area, area_ratio * 0.7)
            raw_labels.append(cls)
        elif cls in _SOFT_LABELS:
            soft_sum += _SOFT_LABELS[cls] * conf
            raw_labels.append(cls)
        elif cls in _TAG_FRIENDLY_MAP:
            raw_labels.append(cls)

        if cls in _TAG_FRIENDLY_MAP:
            friendly_tags.add(_TAG_FRIENDLY_MAP[cls])

    if max_explicit_area >= 0.14:
        friendly_tags.add("Closeup")

    combo_bonus = 0.65 if ((has_pussy and has_tit) or (high_sum > 0 and mid_sum >= 0.8)) else 0.0
    visual_explicit = min(5.9, high_sum * 0.98 + min(2.4, mid_sum * 0.85) + min(1.0, soft_sum * 0.5) + combo_bonus)
    motion_pts = motion_score * 2.5 if (high_sum > 0 or mid_sum > 0.6) else motion_score * 0.75
    face_pts = 0.55 if (has_face and (high_sum > 0 or mid_sum > 0.5)) else 0.0
    base_visual = visual_explicit + motion_pts + face_pts - blur_penalty - dark_penalty

    rec = {
        "score": round(float(np.clip(base_visual, 0.0, 10.0)), 2),
        "category": "talk_intro",
        "rawLabels": sorted(set(raw_labels)),
        "tags": sorted(friendly_tags),
        "motion": round(motion_score, 3),
        "audio": 0.0,
        "isDarkOrBlur": bool(dark_penalty > 0.8 or blur_penalty > 0.8),
    }
    aux = {
        "high_sum": high_sum,
        "mid_sum": mid_sum,
        "soft_sum": soft_sum,
        "motion": motion_score,
        "brightness": brightness,
        "lap_var": lap_var,
        "base_visual": base_visual,
    }
    return rec, small_gray, aux


def _score_frame(
    rgb: np.ndarray,
    prev_gray_small: np.ndarray | None,
    detector: Any,
    audio_energy: float,
    *,
    is_bgr: bool = False,
    precomputed_detections: list[dict[str, Any]] | None = None,
    precomputed_motion: tuple[float, float, float, np.ndarray] | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    rec, small_gray, aux = _compute_frame_visual_record(
        rgb,
        prev_gray_small,
        detector,
        is_bgr=is_bgr,
        precomputed_detections=precomputed_detections,
        precomputed_motion=precomputed_motion,
    )
    _apply_audio_to_record(rec, aux, audio_energy)
    return rec, small_gray


def _merge_frames_to_segments(
    frame_records: list[dict[str, Any]],
    duration_ms: int,
    sample_fps: float,
    use_clip: bool = True,
    clip_emb_collector: list[np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    if not frame_records:
        return []

    step_ms = int(round(1000.0 / max(0.1, sample_fps)))
    n = len(frame_records)
    eff_dur_ms = max(duration_ms, n * step_ms)

    # Adaptive smoothing & minimum segment sizing so long videos stay readable instead of 200+ hairlines
    if eff_dur_ms >= 25 * 60_000:
        half_win, bridge_ms, min_seg_ms = 4, 16000, 15000
    elif eff_dur_ms >= 5 * 60_000:
        half_win, bridge_ms, min_seg_ms = 2, 8000, 7500
    else:
        half_win, bridge_ms, min_seg_ms = 1, 3500, 2500

    smoothed_scores: list[float] = []
    for i in range(n):
        lo = max(0, i - half_win)
        hi = min(n, i + half_win + 1)
        smoothed_scores.append(sum(frame_records[j]["score"] for j in range(lo, hi)) / (hi - lo))

    cat_priority = {
        "action_climax": 5,
        "action_main": 4,
        "foreplay": 3,
        "tease_soft": 2,
        "talk_intro": 1,
        "static_outro": 0,
    }
    smoothed_cats: list[str] = []
    for i in range(n):
        lo = max(0, i - half_win)
        hi = min(n, i + half_win + 1)
        window = [frame_records[j]["category"] for j in range(lo, hi)]
        counts: dict[str, int] = {}
        for c in window:
            counts[c] = counts.get(c, 0) + 1
        best = max(counts.items(), key=lambda kv: (kv[1], cat_priority.get(kv[0], 0)))[0]
        smoothed_cats.append(best)

    raw_segments: list[dict[str, Any]] = []
    cur_start_idx = 0
    cur_cat = smoothed_cats[0]

    for i in range(1, n):
        if smoothed_cats[i] != cur_cat:
            raw_segments.append({
                "startIdx": cur_start_idx,
                "endIdx": i - 1,
                "category": cur_cat,
            })
            cur_start_idx = i
            cur_cat = smoothed_cats[i]
    raw_segments.append({
        "startIdx": cur_start_idx,
        "endIdx": n - 1,
        "category": cur_cat,
    })

    # Bridge short micro-glitches surrounded by same category
    merged: list[dict[str, Any]] = []
    i = 0
    while i < len(raw_segments):
        cur = dict(raw_segments[i])
        while (
            i + 2 < len(raw_segments)
            and raw_segments[i + 1]["category"] != cur["category"]
            and ((raw_segments[i + 1]["endIdx"] - raw_segments[i + 1]["startIdx"] + 1) * step_ms) <= bridge_ms
            and raw_segments[i + 2]["category"] == cur["category"]
        ):
            cur["endIdx"] = raw_segments[i + 2]["endIdx"]
            i += 2
        merged.append(cur)
        i += 1

    # Absorb remaining tiny fragments and coalesce adjacent same-category blocks
    final_groups: list[dict[str, Any]] = []
    for seg in merged:
        seg_dur_ms = (seg["endIdx"] - seg["startIdx"] + 1) * step_ms
        if seg_dur_ms < min_seg_ms and final_groups:
            final_groups[-1]["endIdx"] = seg["endIdx"]
        elif final_groups and final_groups[-1]["category"] == seg["category"]:
            final_groups[-1]["endIdx"] = seg["endIdx"]
        else:
            final_groups.append(dict(seg))

    out_segments: list[dict[str, Any]] = []
    for idx, grp in enumerate(final_groups):
        s_idx = grp["startIdx"]
        e_idx = grp["endIdx"]
        items = frame_records[s_idx : e_idx + 1]
        if not items:
            continue
        start_ms = int(items[0]["timeMs"])
        end_ms = min(duration_ms, int(items[-1]["timeMs"]) + step_ms) if duration_ms > 0 else int(items[-1]["timeMs"]) + step_ms
        if end_ms <= start_ms:
            end_ms = start_ms + step_ms

        scores = [smoothed_scores[j] for j in range(s_idx, e_idx + 1)]
        avg_score = round(sum(scores) / len(scores), 1)
        peak_score = round(max(scores), 1)
        avg_motion = round(sum(x["motion"] for x in items) / len(items), 2)
        max_audio = round(max(x["audio"] for x in items), 2)

        tag_freq: dict[str, int] = {}
        raw_freq: dict[str, int] = {}
        for x in items:
            for t in x["tags"]:
                tag_freq[t] = tag_freq.get(t, 0) + 1
            for rl in x["rawLabels"]:
                raw_freq[rl] = raw_freq.get(rl, 0) + 1

        top_tags = [k for k, _ in sorted(tag_freq.items(), key=lambda kv: kv[1], reverse=True)[:5]]
        top_raw = [k for k, _ in sorted(raw_freq.items(), key=lambda kv: kv[1], reverse=True)[:6]]

        peak_rel_idx = max(range(len(items)), key=lambda k: items[k]["score"])
        peak_time_ms = int(items[peak_rel_idx]["timeMs"])

        seg_cat = grp["category"]
        # Active MobileCLIP semantic calibration + context tagging (even catches occluded action or clothed false positives)
        seg_dur_ms = end_ms - start_ms
        is_edge_seg = bool(start_ms < 30000 or (duration_ms > 0 and end_ms > duration_ms - 30000))
        if use_clip and seg_cat != "static_outro" and (avg_score >= 1.5 or peak_score >= 3.2 or is_edge_seg) and (seg_dur_ms >= 2500 or peak_score >= 3.5):
            rep_rgbs = []
            mid_item = items[len(items) // 2]
            peak_item = items[peak_rel_idx]
            if mid_item.get("rgbRef") is not None:
                rep_rgbs.append(mid_item["rgbRef"])
            if peak_item is not mid_item and peak_item.get("rgbRef") is not None:
                rep_rgbs.append(peak_item["rgbRef"])
            ctx_tags, score_delta = _analyze_clip_context_and_boost(rep_rgbs, emb_collector=clip_emb_collector)
            for ct in ctx_tags:
                if ct not in top_tags:
                    top_tags.append(ct)
            if score_delta != 0.0:
                avg_score = round(float(np.clip(avg_score + score_delta, 0.0, 10.0)), 1)
                peak_score = round(float(np.clip(peak_score + score_delta, 0.0, 10.0)), 1)
                if score_delta <= -2.5:
                    avg_score = min(avg_score, 1.2)
                    peak_score = min(peak_score, 1.5)
                    seg_cat = "static_outro"
                elif score_delta > 0.5 and avg_score >= 7.6:
                    seg_cat = "action_climax"
                elif score_delta > 0.5 and avg_score >= 5.6 and seg_cat in ("talk_intro", "tease_soft", "foreplay"):
                    seg_cat = "action_main"
                elif score_delta < -0.5 and avg_score < 3.6:
                    seg_cat = "talk_intro"

        out_segments.append({
            "id": f"seg_{idx + 1:03d}",
            "startMs": start_ms,
            "endMs": end_ms,
            "category": seg_cat,
            "tags": top_tags[:7],
            "rawLabels": top_raw,
            "score": avg_score,
            "peakScore": peak_score,
            "motionLevel": avg_motion,
            "audioPeak": max_audio,
            "thumbnailTimeMs": peak_time_ms,
        })

    return out_segments


def _build_heatmap_curve(
    frame_records: list[dict[str, Any]],
    duration_ms: int,
    target_points: int = 120,
) -> list[float]:
    if not frame_records:
        return []
    total_ms = max(duration_ms, int(frame_records[-1].get("timeMs") or 0) + 1000, 1)
    n_pts = max(16, min(target_points, max(16, len(frame_records))))
    buckets: list[list[float]] = [[] for _ in range(n_pts)]
    for rec in frame_records:
        t = max(0, int(rec.get("timeMs") or 0))
        b = min(n_pts - 1, int((t / total_ms) * n_pts))
        buckets[b].append(float(rec.get("score") or 0.0))

    raw_vals: list[float] = []
    last_val = 0.0
    for b in buckets:
        if b:
            val = 0.55 * (sum(b) / len(b)) + 0.45 * max(b)
            last_val = val
            raw_vals.append(val)
        else:
            raw_vals.append(last_val)

    # 3-point light smoothing for clean YouTube-like wave
    smooth: list[float] = []
    for i in range(len(raw_vals)):
        lo = max(0, i - 1)
        hi = min(len(raw_vals), i + 2)
        smooth.append(round(sum(raw_vals[lo:hi]) / (hi - lo), 2))
    return smooth


def _gray_to_grid8x6_unit(gray: np.ndarray) -> np.ndarray:
    pil = Image.fromarray(gray.astype(np.uint8))
    small = pil.resize((8, 6), Image.Resampling.BILINEAR)
    vec = np.asarray(small, dtype=np.float32).reshape(-1)
    vec = vec - float(np.mean(vec))
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec = vec / norm
    return vec


def _quantize_unit_vec_b64(vec: np.ndarray) -> str:
    scaled = np.clip(np.round(vec * 127.0), -127, 127).astype(np.int8)
    return base64.b64encode(scaled.tobytes()).decode("ascii")


def _build_visual_signature(
    *,
    frame_aux: list[dict[str, Any]],
    duration_ms: int,
    clip_embs: list[np.ndarray] | None = None,
) -> dict[str, Any] | None:
    valid_indices = [i for i, ax in enumerate(frame_aux) if ax.get("small_gray") is not None]
    if not valid_indices:
        return None
    n = len(valid_indices)
    sample_ratios = [0.10, 0.26, 0.42, 0.58, 0.74, 0.90]
    sample_vecs: list[np.ndarray] = []
    for r in sample_ratios:
        pos = min(n - 1, max(0, int(round(r * (n - 1)))))
        gray = frame_aux[valid_indices[pos]]["small_gray"]
        sample_vecs.append(_gray_to_grid8x6_unit(gray))

    mean_vec = np.mean(np.stack(sample_vecs, axis=0), axis=0)
    mean_norm = float(np.linalg.norm(mean_vec))
    if mean_norm > 1e-6:
        mean_vec = mean_vec / mean_norm

    sig: dict[str, Any] = {
        "algo": "grid8x6_v1",
        "durationMs": int(max(0, duration_ms)),
        "meanGridB64": _quantize_unit_vec_b64(mean_vec),
        "sampleGridsB64": _quantize_unit_vec_b64(np.concatenate(sample_vecs, axis=0)),
        "sampleCount": len(sample_vecs),
    }
    if clip_embs:
        mean_clip = np.mean(np.stack(clip_embs, axis=0), axis=0)
        c_norm = float(np.linalg.norm(mean_clip))
        if c_norm > 1e-6:
            mean_clip = mean_clip / c_norm
            sig["clipB64"] = _quantize_unit_vec_b64(mean_clip)
            sig["clipDim"] = int(mean_clip.shape[0])
    return sig


def _compute_storyboard_dims(width: int, height: int) -> tuple[int, int]:
    """Compute compact storyboard tile dimensions preserving portrait vs landscape orientation."""
    w = max(16, int(width or 640))
    h = max(16, int(height or 360))
    if h > w:
        tile_w = 112
        tile_h = max(120, min(208, int(round(tile_w * (h / w)))))
        tile_h -= tile_h % 2
        if tile_h <= tile_w:
            tile_h = tile_w + 16
        return tile_w, tile_h
    tile_w = 200
    tile_h = max(84, min(200, int(round(tile_w * (h / w)))))
    tile_h -= tile_h % 2
    if tile_h > tile_w:
        tile_h = tile_w
    return tile_w, tile_h


def _target_storyboard_count(duration_ms: int) -> int:
    """Adaptive storyboard tile count (16–144 frames) scaling cleanly with video duration."""
    if int(duration_ms or 0) <= 0:
        return 64
    dur_s = max(1.0, float(duration_ms) / 1000.0)
    if dur_s <= 40.0:
        return max(8, min(20, int(round(dur_s / 2.0))))
    if dur_s <= 300.0:
        return max(24, min(48, int(round(dur_s / 5.0))))
    if dur_s <= 1800.0:
        return max(48, min(96, int(round(dur_s / 15.0))))
    return min(144, max(96, int(round(dur_s / 25.0))))


def _resize_letterbox_rgb(bgr: np.ndarray, target_w: int, target_h: int) -> Image.Image:
    return _letterbox_bgr_to_pil(bgr, target_w, target_h)


def _encode_storyboard_sheet(
    sb_samples: list[tuple[int, Image.Image]],
    frame_w: int,
    frame_h: int,
    duration_ms: int,
) -> tuple[dict[str, Any] | None, str]:
    n = len(sb_samples)
    if n < 2:
        return None, ""
    if frame_h > frame_w:
        cols = min(12, max(2, int(math.ceil(math.sqrt(n * 1.4)))))
    else:
        cols = min(12, max(2, int(math.ceil(math.sqrt(n)))))
    rows = int(math.ceil(n / cols))
    sheet = Image.new("RGB", (cols * frame_w, rows * frame_h), (11, 15, 25))
    for i, (_t_ms, im) in enumerate(sb_samples):
        sheet.paste(im, ((i % cols) * frame_w, (i // cols) * frame_h))
    buf = io.BytesIO()
    sheet.save(buf, format="WEBP", quality=62, method=1)
    masked_bytes = encode_vbsheet_bytes(buf.getvalue())
    b64_sb = base64.b64encode(masked_bytes).decode("ascii")
    dur_s = max(0.5, float(duration_ms or 0) / 1000.0)
    sampling_interval = round(max(0.25, dur_s / float(n)), 4)
    return {
        "slot": AUTOTAG_STORYBOARD_SLOT,
        "cols": cols,
        "rows": rows,
        "frameWidth": int(frame_w),
        "frameHeight": int(frame_h),
        "count": int(n),
        "samplingIntervalSec": sampling_interval,
    }, b64_sb


def extract_feature_versions(
    data: dict[str, Any] | None,
    *,
    has_rating: bool | None = None,
    has_tags: bool | None = None,
    has_preview: bool | None = None,
    has_storyboard: bool | None = None,
    has_preview_clip: bool | None = None,
) -> dict[str, int]:
    """Resolve per-feature versions from autotag.json with backward-compatible inference for older files."""
    if not isinstance(data, dict) or not data:
        return {k: 0 for k in AUTOTAG_FEATURE_VERSIONS}
    raw_fv = data.get("featureVersions") if isinstance(data.get("featureVersions"), dict) else {}
    pipeline_str = str(data.get("pipeline") or "").strip().lower()
    is_v7_plus = pipeline_str >= "cpu_meta_v7"
    is_v6_plus = pipeline_str >= "cpu_meta_v6"
    pc = data.get("previewClip") if isinstance(data.get("previewClip"), dict) else {}

    out: dict[str, int] = {}
    presence = {
        "rating": has_rating,
        "tags": has_tags,
        "preview": has_preview,
        "storyboard": has_storyboard,
        "previewClip": has_preview_clip,
    }
    for feat in AUTOTAG_FEATURE_VERSIONS:
        val = int(raw_fv.get(feat) or 0)
        if val <= 0 and presence.get(feat):
            if feat == "rating":
                val = 3 if is_v7_plus else (2 if is_v6_plus else 1)
            elif feat == "tags":
                val = 2 if is_v6_plus else 1
            elif feat == "previewClip":
                val = max(1, int(pc.get("qualityVersion") or 1)) if int(pc.get("qualityVersion") or 0) >= 2 else 1
            else:
                val = 1
        out[feat] = val
    return out


def inspect_autotag_completeness(
    data: dict[str, Any] | None,
    *,
    has_sheet_file: bool = False,
    has_sb_file: bool = False,
    has_preview_clip_file: bool = False,
) -> dict[str, Any]:
    """Return which AI Metadata components are present and up-to-date in an existing autotag.json + companion bins."""
    if not isinstance(data, dict):
        return {
            "duration": False,
            "rating": False,
            "tags": False,
            "preview": False,
            "storyboard": False,
            "previewClip": False,
            "previewClipUpgraded": False,
            "previewClipHasAudio": False,
            "featureVersions": {k: 0 for k in AUTOTAG_FEATURE_VERSIONS},
            "upToDate": {k: False for k in AUTOTAG_FEATURE_VERSIONS},
        }
    feats = data.get("features") if isinstance(data.get("features"), dict) else {}
    summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    segs = data.get("segments") if isinstance(data.get("segments"), list) else []
    curve = data.get("curve") if isinstance(data.get("curve"), list) else []
    kf = data.get("keyFrames") if isinstance(data.get("keyFrames"), dict) else {}
    sb = data.get("storyboard") if isinstance(data.get("storyboard"), dict) else {}
    pc = data.get("previewClip") if isinstance(data.get("previewClip"), dict) else {}

    has_duration = int(data.get("durationMs") or 0) > 0
    if "rating" in feats:
        has_rating = bool(feats.get("rating")) and (len(segs) > 0 or len(curve) > 0 or float(summary.get("overallScore") or 0.0) > 0.0)
    else:
        has_rating = bool(len(segs) > 0 or len(curve) > 0 or float(summary.get("overallScore") or 0.0) > 0.0)

    if "tags" in feats:
        has_tags = bool(feats.get("tags"))
    else:
        has_tags = bool(
            (isinstance(summary.get("topTags"), list) and len(summary["topTags"]) > 0)
            or isinstance(data.get("visualSignature"), dict)
            or any(isinstance(s, dict) and (s.get("tags") or []) for s in segs)
        )

    has_preview = bool(has_sheet_file and len(kf.get("frames") or []) > 0)
    has_storyboard = bool(has_sb_file and int(sb.get("count") or 0) > 1)
    has_preview_clip = bool(has_preview_clip_file and int(pc.get("durationMs") or 0) > 0)
    is_preview_clip_upgraded = bool(
        has_preview_clip and (int(pc.get("qualityVersion") or 0) >= 2 or int(pc.get("fps") or 0) >= 15)
    )
    has_preview_clip_audio = bool(has_preview_clip and pc.get("hasAudio"))
    fv = extract_feature_versions(
        data,
        has_rating=has_rating,
        has_tags=has_tags,
        has_preview=has_preview,
        has_storyboard=has_storyboard,
        has_preview_clip=has_preview_clip,
    )
    up_to_date = {
        "rating": bool(has_rating and fv.get("rating", 0) >= AUTOTAG_FEATURE_VERSIONS["rating"]),
        "tags": bool(has_tags and fv.get("tags", 0) >= AUTOTAG_FEATURE_VERSIONS["tags"]),
        "preview": bool(has_preview and fv.get("preview", 0) >= AUTOTAG_FEATURE_VERSIONS["preview"]),
        "storyboard": bool(has_storyboard and fv.get("storyboard", 0) >= AUTOTAG_FEATURE_VERSIONS["storyboard"]),
        "previewClip": bool(has_preview_clip and fv.get("previewClip", 0) >= AUTOTAG_FEATURE_VERSIONS["previewClip"]),
    }
    return {
        "duration": has_duration,
        "rating": has_rating,
        "tags": has_tags,
        "preview": has_preview,
        "storyboard": has_storyboard,
        "previewClip": has_preview_clip,
        "previewClipUpgraded": is_preview_clip_upgraded,
        "previewClipHasAudio": has_preview_clip_audio,
        "featureVersions": fv,
        "upToDate": up_to_date,
    }


def merge_autotag_payloads(
    existing: dict[str, Any] | None,
    new_data: dict[str, Any],
    *,
    generated_rating: bool = True,
    generated_tags: bool = True,
    generated_preview: bool = True,
    generated_storyboard: bool = True,
    generated_preview_clip: bool = False,
) -> dict[str, Any]:
    """Merge newly computed AI Metadata components into an existing autotag.json without wiping old fields."""
    if not isinstance(existing, dict) or not existing:
        return dict(new_data)

    import copy
    merged = copy.deepcopy(existing)
    merged["version"] = int(new_data.get("version") or merged.get("version") or 2)
    merged["pipeline"] = str(new_data.get("pipeline") or merged.get("pipeline") or AUTOTAG_PIPELINE_VERSION)
    merged["analyzedAt"] = int(new_data.get("analyzedAt") or int(time.time()))

    old_feats = merged.get("features") if isinstance(merged.get("features"), dict) else {}
    old_comp = inspect_autotag_completeness(
        existing,
        has_sheet_file=bool(old_feats.get("preview") or isinstance(existing.get("keyFrames"), dict)),
        has_sb_file=bool(old_feats.get("storyboard") or isinstance(existing.get("storyboard"), dict)),
        has_preview_clip_file=bool(old_feats.get("previewClip") or isinstance(existing.get("previewClip"), dict)),
    )
    old_fv = old_comp.get("featureVersions") or {}
    new_fv = new_data.get("featureVersions") if isinstance(new_data.get("featureVersions"), dict) else {}
    merged["featureVersions"] = {
        "rating": int(new_fv.get("rating") or AUTOTAG_FEATURE_VERSIONS["rating"]) if generated_rating else int(old_fv.get("rating") or 0),
        "tags": int(new_fv.get("tags") or AUTOTAG_FEATURE_VERSIONS["tags"]) if generated_tags else int(old_fv.get("tags") or 0),
        "preview": int(new_fv.get("preview") or AUTOTAG_FEATURE_VERSIONS["preview"]) if generated_preview else int(old_fv.get("preview") or 0),
        "storyboard": int(new_fv.get("storyboard") or AUTOTAG_FEATURE_VERSIONS["storyboard"]) if generated_storyboard else int(old_fv.get("storyboard") or 0),
        "previewClip": int(new_fv.get("previewClip") or AUTOTAG_FEATURE_VERSIONS["previewClip"]) if generated_preview_clip else int(old_fv.get("previewClip") or 0),
    }

    new_dur = int(new_data.get("durationMs") or 0)
    old_dur = int(merged.get("durationMs") or 0)
    if new_dur > 0:
        merged["durationMs"] = new_dur
    elif old_dur > 0:
        merged["durationMs"] = old_dur

    for passthrough_k in ("sourceFileId", "sourceFileSize"):
        if new_data.get(passthrough_k) and not merged.get(passthrough_k):
            merged[passthrough_k] = new_data[passthrough_k]

    old_vm = merged.get("videoMeta") if isinstance(merged.get("videoMeta"), dict) else {}
    new_vm = new_data.get("videoMeta") if isinstance(new_data.get("videoMeta"), dict) else {}
    comb_vm = dict(old_vm)
    for k, v in new_vm.items():
        if v in (None, "", 0) and comb_vm.get(k) not in (None, "", 0):
            continue
        if k in ("sharpnessScore", "sharpnessLabel", "lightingScore", "lightingLabel") and not generated_rating and not generated_preview and old_vm.get(k):
            continue
        comb_vm[k] = v
    if comb_vm:
        merged["videoMeta"] = comb_vm

    old_sum = merged.get("summary") if isinstance(merged.get("summary"), dict) else {}
    new_sum = new_data.get("summary") if isinstance(new_data.get("summary"), dict) else {}
    comb_sum = dict(old_sum)

    if generated_rating:
        merged["segments"] = list(new_data.get("segments") or [])
        merged["curve"] = list(new_data.get("curve") or [])
        merged["highlightCount"] = int(new_data.get("highlightCount") or 0)
        merged["minHighlightScore"] = float(new_data.get("minHighlightScore") or merged.get("minHighlightScore") or 7.0)
        new_overall = float(new_sum.get("overallScore") or 0.0)
        if comb_sum.get("userEditedScore"):
            comb_sum["aiOriginalScore"] = new_overall
        else:
            comb_sum["overallScore"] = new_overall
        for k in ("highlightRatio", "peakMoment", "avgMotion", "avgAudio"):
            if k in new_sum:
                comb_sum[k] = new_sum[k]
        comb_sum["hasRating"] = True
        if generated_tags or not comb_sum.get("topTags"):
            comb_sum["topTags"] = list(new_sum.get("topTags") or [])
    elif generated_tags:
        if new_sum.get("topTags"):
            comb_sum["topTags"] = list(new_sum["topTags"])
        # Enrich existing segments with any new tags if overlap exists
        old_segs = merged.get("segments") if isinstance(merged.get("segments"), list) else []
        new_segs = new_data.get("segments") if isinstance(new_data.get("segments"), list) else []
        if old_segs and new_segs:
            for os_item in old_segs:
                if not isinstance(os_item, dict):
                    continue
                s0, e0 = int(os_item.get("startMs") or 0), int(os_item.get("endMs") or 0)
                cur_tags = list(os_item.get("tags") or [])
                for ns in new_segs:
                    if not isinstance(ns, dict):
                        continue
                    s1, e1 = int(ns.get("startMs") or 0), int(ns.get("endMs") or 0)
                    if min(e0, e1) >= max(s0, s1):
                        for nt in (ns.get("tags") or []):
                            if nt and nt not in cur_tags:
                                cur_tags.append(nt)
                os_item["tags"] = cur_tags[:7]

    if generated_tags:
        if new_sum.get("topTags"):
            comb_sum["topTags"] = list(new_sum["topTags"])
        if new_data.get("visualSignature"):
            merged["visualSignature"] = new_data["visualSignature"]
        comb_sum["hasTags"] = True

    if comb_sum:
        merged["summary"] = comb_sum

    if generated_preview and isinstance(new_data.get("keyFrames"), dict):
        merged["keyFrames"] = new_data["keyFrames"]
    if generated_storyboard and isinstance(new_data.get("storyboard"), dict):
        merged["storyboard"] = new_data["storyboard"]
    if generated_preview_clip and isinstance(new_data.get("previewClip"), dict):
        merged["previewClip"] = new_data["previewClip"]

    if new_data.get("_sheetBytesBase64"):
        merged["_sheetBytesBase64"] = new_data["_sheetBytesBase64"]
    if new_data.get("_storyboardBytesBase64"):
        merged["_storyboardBytesBase64"] = new_data["_storyboardBytesBase64"]
    if new_data.get("_previewClipBytesBase64"):
        merged["_previewClipBytesBase64"] = new_data["_previewClipBytesBase64"]

    old_feats = merged.get("features") if isinstance(merged.get("features"), dict) else {}
    old_comp = inspect_autotag_completeness(
        merged,
        has_sheet_file=bool(generated_preview or old_feats.get("preview") or merged.get("keyFrames")),
        has_sb_file=bool(generated_storyboard or old_feats.get("storyboard") or merged.get("storyboard")),
        has_preview_clip_file=bool(generated_preview_clip or old_feats.get("previewClip") or merged.get("previewClip")),
    )
    merged["features"] = {
        "duration": int(merged.get("durationMs") or 0) > 0,
        "rating": bool(generated_rating or old_feats.get("rating") or old_comp["rating"]),
        "tags": bool(generated_tags or old_feats.get("tags") or old_comp["tags"]),
        "preview": bool(generated_preview or old_feats.get("preview") or isinstance(merged.get("keyFrames"), dict)),
        "storyboard": bool(generated_storyboard or old_feats.get("storyboard") or isinstance(merged.get("storyboard"), dict)),
        "previewClip": bool(generated_preview_clip or old_feats.get("previewClip") or isinstance(merged.get("previewClip"), dict)),
    }
    return merged


def _select_preview_clip_cuts(
    duration_ms: int,
    segments: list[dict[str, Any]] | None = None,
    *,
    include_audio: bool = False,
) -> list[tuple[float, float]]:
    """
    Pick highlight/spread cuts across the video for the preview clip.
    Uses longer segments when audio is enabled (or in general for smoother Shorts)
    to avoid jarring audio/scene jumps.
    """
    dur_s = max(1.0, float(duration_ms) / 1000.0) if duration_ms > 0 else 60.0
    if dur_s <= 9.5:
        return [(0.0, round(min(dur_s, 9.0), 3))]

    if include_audio:
        n_cuts = 4 if dur_s >= 20.0 else 3
        seg_dur = 3.5
        min_gap = max(4.2, (dur_s * 0.72) / max(1, n_cuts))
    else:
        n_cuts = 5 if dur_s >= 20.0 else 4
        seg_dur = 2.6
        min_gap = max(3.2, (dur_s * 0.72) / max(1, n_cuts))
    max_start = max(0.0, dur_s - seg_dur)

    chosen_starts: list[float] = []
    valid_segs: list[tuple[float, float]] = []
    fallback_segs: list[tuple[float, float]] = []
    outro_ranges_s: list[tuple[float, float]] = []
    for seg in (segments or []):
        if not isinstance(seg, dict):
            continue
        s_ms = int(seg.get("startMs") or 0)
        e_ms = int(seg.get("endMs") or 0)
        if e_ms <= s_ms:
            continue
        center_s = ((s_ms + e_ms) / 2000.0) - (seg_dur * 0.5)
        t0 = max(0.0, min(max_start, center_s))
        sc = float(seg.get("score") or 0.0)
        fallback_segs.append((sc, t0))
        if str(seg.get("category") or "") == "static_outro":
            outro_ranges_s.append((s_ms / 1000.0, e_ms / 1000.0))
            continue
        valid_segs.append((sc, t0))
    if not valid_segs:
        valid_segs = fallback_segs
        outro_ranges_s = []

    if valid_segs:
        valid_segs.sort(key=lambda x: (-x[0], x[1]))
        for _, t0 in valid_segs:
            if all(abs(t0 - ex) >= min_gap for ex in chosen_starts):
                chosen_starts.append(t0)
                if len(chosen_starts) >= n_cuts:
                    break
        # Relax gap slightly if we still need more highlight cuts
        if len(chosen_starts) < n_cuts:
            relaxed_gap = max(1.3, seg_dur + 0.2)
            for _, t0 in valid_segs:
                if all(abs(t0 - ex) >= relaxed_gap for ex in chosen_starts):
                    chosen_starts.append(t0)
                    if len(chosen_starts) >= n_cuts:
                        break

    if len(chosen_starts) < n_cuts:
        span_start = dur_s * 0.06
        span_end = max(span_start + seg_dur, dur_s * 0.92 - seg_dur)
        fill_gap = max(1.3, seg_dur + 0.2)
        def _hits_outro(ts: float) -> bool:
            te = ts + seg_dur
            return any(min(te, oe) > max(ts, os) + 0.4 for os, oe in outro_ranges_s)

        for i in range(n_cuts * 3):
            if len(chosen_starts) >= n_cuts:
                break
            frac = i / max(1, (n_cuts * 3) - 1)
            t0 = max(0.0, min(max_start, span_start + frac * (span_end - span_start)))
            if _hits_outro(t0):
                continue
            if all(abs(t0 - ex) >= fill_gap for ex in chosen_starts):
                chosen_starts.append(t0)
        if not chosen_starts:
            for i in range(n_cuts * 2):
                if len(chosen_starts) >= n_cuts:
                    break
                frac = i / max(1, (n_cuts * 2) - 1)
                t0 = max(0.0, min(max_start, span_start + frac * (span_end - span_start)))
                if all(abs(t0 - ex) >= fill_gap for ex in chosen_starts):
                    chosen_starts.append(t0)

    chosen_starts.sort()
    return [(round(t0, 3), seg_dur) for t0 in chosen_starts]


def _video_has_audio_stream(video_path: str) -> bool:
    ffprobe = _find_ffmpeg_bin("ffprobe")
    try:
        out = subprocess.check_output(
            [
                ffprobe,
                "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=codec_type",
                "-of", "csv=p=0",
                video_path,
            ],
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).decode("utf-8", errors="ignore").strip()
        return bool(out)
    except Exception:
        return False


def _build_preview_clip(
    video_path: str,
    *,
    meta: dict[str, Any],
    duration_ms: int,
    segments: list[dict[str, Any]] | None = None,
    ffmpeg_bin: str | None = None,
    include_audio: bool = False,
) -> tuple[dict[str, Any] | None, str]:
    """Extract highlight/spread cuts across the video and encode a compact 720p MP4 preview clip (optionally with AAC audio)."""
    if not video_path or not Path(video_path).is_file():
        return None, ""

    ffmpeg = ffmpeg_bin or _find_ffmpeg_bin("ffmpeg")
    src_w = max(16, int(meta.get("width") or 640))
    src_h = max(16, int(meta.get("height") or 360))
    max_edge = 720
    if src_w >= src_h:
        clip_w = min(src_w, max_edge)
        clip_h = max(16, int(round(clip_w * (src_h / src_w))))
    else:
        clip_h = min(src_h, max_edge)
        clip_w = max(16, int(round(clip_h * (src_w / src_h))))
    clip_w -= clip_w % 2
    clip_h -= clip_h % 2
    clip_w = max(16, clip_w)
    clip_h = max(16, clip_h)

    has_audio = bool(include_audio and _video_has_audio_stream(video_path))
    cuts = _select_preview_clip_cuts(duration_ms, segments=segments, include_audio=has_audio)

    target_fps = 15
    try:
        with tempfile.TemporaryDirectory(prefix="vb_pclip_") as tmp:
            out_mp4 = Path(tmp) / "preview_clip.mp4"
            cmd: list[str] = [ffmpeg, "-y", "-v", "error", "-nostdin"]
            filter_parts: list[str] = []
            concat_inputs: list[str] = []
            for idx, (t0, seg_len) in enumerate(cuts):
                cmd.extend(["-ss", f"{t0:.3f}", "-t", f"{seg_len:.3f}", "-i", video_path])
                filter_parts.append(
                    f"[{idx}:v]scale={clip_w}:{clip_h}:flags=bicubic,fps={target_fps},setsar=1[v{idx}]"
                )
                if has_audio:
                    filter_parts.append(
                        f"[{idx}:a]aresample=async=1:first_pts=0,aformat=sample_rates=44100:channel_layouts=stereo[a{idx}]"
                    )
                    concat_inputs.append(f"[v{idx}][a{idx}]")
                else:
                    concat_inputs.append(f"[v{idx}]")

            if has_audio:
                if len(cuts) > 1:
                    filter_parts.append(
                        f"{''.join(concat_inputs)}concat=n={len(cuts)}:v=1:a=1[outv][outa]"
                    )
                else:
                    filter_parts = [
                        f"[0:v]scale={clip_w}:{clip_h}:flags=bicubic,fps={target_fps},setsar=1[outv]",
                        "[0:a]aresample=async=1:first_pts=0,aformat=sample_rates=44100:channel_layouts=stereo[outa]",
                    ]
                cmd.extend([
                    "-filter_complex", ";".join(filter_parts),
                    "-map", "[outv]",
                    "-map", "[outa]",
                    "-c:a", "aac",
                    "-b:a", "64k",
                    "-c:v", "libx264",
                    "-preset", "veryfast",
                    "-crf", "24",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    str(out_mp4),
                ])
            else:
                if len(cuts) > 1:
                    filter_parts.append(
                        f"{''.join(concat_inputs)}concat=n={len(cuts)}:v=1:a=0[outv]"
                    )
                else:
                    filter_parts[0] = (
                        f"[0:v]scale={clip_w}:{clip_h}:flags=bicubic,fps={target_fps},setsar=1[outv]"
                    )
                cmd.extend([
                    "-filter_complex", ";".join(filter_parts),
                    "-map", "[outv]",
                    "-an",
                    "-c:v", "libx264",
                    "-preset", "veryfast",
                    "-crf", "24",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    str(out_mp4),
                ])
            subprocess.check_call(cmd, stderr=subprocess.DEVNULL, timeout=90)
            if not out_mp4.is_file() or out_mp4.stat().st_size == 0:
                return None, ""
            mp4_bytes = out_mp4.read_bytes()
            b64_clip = base64.b64encode(mp4_bytes).decode("ascii")
            total_clip_ms = int(round(sum(seg_len for _, seg_len in cuts) * 1000.0))
            return {
                "slot": AUTOTAG_PREVIEW_CLIP_SLOT,
                "durationMs": total_clip_ms,
                "width": clip_w,
                "height": clip_h,
                "fps": target_fps,
                "cutCount": len(cuts),
                "sizeBytes": len(mp4_bytes),
                "mimeType": "video/mp4",
                "qualityVersion": 2,
                "hasAudio": has_audio,
            }, b64_clip
    except Exception as exc:
        logger.debug("[Auto-Tag] Preview clip build skipped: %s", exc)
        return None, ""


def _extract_fast_media_frames_ffmpeg(
    video_path: str,
    width: int,
    height: int,
    sample_fps: float,
    max_frames: int,
    *,
    skip_mode: str = "noref",
    use_cuda: bool = False,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    t_start: float | None = None,
) -> list[tuple[int, np.ndarray]]:
    """Single-pass FFmpeg frame sampler for fast preview/storyboard extraction without random-seek decoding."""
    ffmpeg = _find_ffmpeg_bin("ffmpeg")
    frame_bytes = width * height * 3
    if frame_bytes <= 0 or max_frames <= 0:
        return []

    cmd = [ffmpeg, "-v", "error", "-nostdin", "-threads", "0"]
    if use_cuda:
        _ensure_cuda_lib_paths()
        cmd.extend(["-hwaccel", "cuda"])
    elif skip_mode in ("nokey", "noref"):
        cmd.extend(["-skip_frame", skip_mode])
    cmd.extend([
        "-i", video_path,
        "-vf", f"fps={sample_fps:.5f},scale={width}:{height}:flags=fast_bilinear",
        "-pix_fmt", "bgr24",
        "-f", "rawvideo",
        "pipe:1",
    ])

    t0 = t_start if t_start is not None else time.time()
    out: list[tuple[int, np.ndarray]] = []
    proc = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=max(frame_bytes * 4, 65536),
            env=os.environ.copy() if use_cuda else None,
        )
        assert proc.stdout is not None
        idx = 0
        while len(out) < max_frames:
            buf = proc.stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            arr = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 3)).copy()
            t_ms = int(round(((idx + 0.5) / sample_fps) * 1000.0))
            out.append((t_ms, arr))
            idx += 1
            if progress_cb and (idx % 10 == 0 or idx >= max_frames):
                pct = min(88.0, 10.0 + (idx / max(1, max_frames)) * 76.0)
                progress_cb({
                    "stage": "analyzing",
                    "percent": round(pct, 1),
                    "framesDone": idx,
                    "expectedFrames": max_frames,
                    "fps": round(idx / max(0.1, time.time() - t0), 1),
                    "message": f"Đang trích khung hình siêu tốc {idx}/{max_frames}...",
                })
    except Exception:
        return []
    finally:
        if proc is not None:
            if proc.stdout:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            try:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
    return out


def _pick_evenly_spaced_items(items: list[Any], count: int) -> list[Any]:
    """Pick up to `count` evenly spaced elements from `items` preserving order."""
    if count <= 0 or not items:
        return []
    n = len(items)
    if n <= count:
        return list(items)
    if count == 1:
        return [items[n // 2]]
    return [items[min(n - 1, int((i + 0.5) * n / count))] for i in range(count)]


def _fast_extract_preview_and_storyboard_only(
    video_path: str,
    *,
    meta: dict[str, Any],
    duration_ms: int,
    include_preview: bool,
    include_storyboard: bool,
    include_preview_clip: bool = False,
    include_preview_clip_audio: bool = False,
    existing_segments: list[dict[str, Any]] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Ultra-fast no-ONNX extraction for duration + preview sheet and/or storyboard."""
    t_start = time.time()
    src_w = max(16, int(meta.get("width") or 640))
    src_h = max(16, int(meta.get("height") or 360))
    dur_s = max(1.0, float(duration_ms) / 1000.0) if duration_ms > 0 else 60.0

    # Unify sampling across preview candidates and storyboard tiles to avoid redundant seeks/decodes.
    n_pv = min(36, max(12, int(math.ceil(dur_s / 18.0)))) if include_preview else 0
    n_sb = _target_storyboard_count(duration_ms) if include_storyboard else 0
    target_count = max(n_pv, n_sb)

    preview_cands: list[tuple[int, np.ndarray]] = []
    sb_samples: list[tuple[int, Image.Image]] = []
    sb_w, sb_h = _compute_storyboard_dims(src_w, src_h)

    if target_count > 0:
        ext_w, ext_h = _compute_scaled_dims(src_w, src_h, 320) if include_preview else (sb_w, sb_h)
        sample_fps = max(0.01, float(target_count) / dur_s)
        sampled_frames: list[tuple[int, np.ndarray]] = []

        # 1) Fast single-pass FFmpeg (CUDA -> nokey for long videos -> noref)
        if _has_nvidia_gpu():
            sampled_frames = _extract_fast_media_frames_ffmpeg(
                video_path, ext_w, ext_h, sample_fps, target_count,
                skip_mode="none", use_cuda=True, progress_cb=progress_cb, t_start=t_start,
            )
        if len(sampled_frames) < max(2, target_count // 2) and dur_s >= 300.0 and sample_fps <= 0.25:
            nokey_frames = _extract_fast_media_frames_ffmpeg(
                video_path, ext_w, ext_h, sample_fps, target_count,
                skip_mode="nokey", use_cuda=False, progress_cb=progress_cb, t_start=t_start,
            )
            if len(nokey_frames) > len(sampled_frames):
                sampled_frames = nokey_frames
        if len(sampled_frames) < max(2, target_count // 2):
            noref_frames = _extract_fast_media_frames_ffmpeg(
                video_path, ext_w, ext_h, sample_fps, target_count,
                skip_mode="noref", use_cuda=False, progress_cb=progress_cb, t_start=t_start,
            )
            if len(noref_frames) > len(sampled_frames):
                sampled_frames = noref_frames

        # 2) OpenCV unified-seek fallback only if FFmpeg produced no frames (e.g. broken container or unit test mocks)
        if not sampled_frames:
            want_ts = [
                int(round(((i + 0.5) / target_count) * dur_s * 1000.0))
                for i in range(target_count)
            ]
            total_seeks = max(1, len(want_ts))
            missed_ts: list[int] = []
            try:
                import cv2  # type: ignore
                cap = cv2.VideoCapture(video_path)
                if cap.isOpened():
                    try:
                        for idx_seek, t_ms in enumerate(want_ts):
                            cap.set(cv2.CAP_PROP_POS_MSEC, float(max(0, t_ms)))
                            ok, frame = cap.read()
                            if ok and frame is not None and frame.size > 0:
                                sampled_frames.append((t_ms, cv2.resize(frame, (ext_w, ext_h), interpolation=cv2.INTER_LINEAR)))
                            else:
                                missed_ts.append(t_ms)
                            if progress_cb and (idx_seek % 10 == 0 or idx_seek + 1 >= total_seeks):
                                pct = min(88.0, 10.0 + ((idx_seek + 1) / total_seeks) * 76.0)
                                progress_cb({
                                    "stage": "analyzing",
                                    "percent": round(pct, 1),
                                    "framesDone": idx_seek + 1,
                                    "expectedFrames": total_seeks,
                                    "fps": round((idx_seek + 1) / max(0.1, time.time() - t_start), 1),
                                    "message": f"Đang trích khung hình siêu tốc {idx_seek + 1}/{total_seeks}...",
                                })
                    finally:
                        cap.release()
                else:
                    missed_ts = list(want_ts)
            except Exception:
                missed_ts = list(want_ts)

            if missed_ts and len(sampled_frames) < max(2, target_count // 2):
                sampled_frames.clear()
                for _i, t_ms, bgr in _iter_ffmpeg_frames(video_path, ext_w, ext_h, min(1.0, sample_fps), pix_fmt="bgr24"):
                    sampled_frames.append((t_ms, bgr.copy()))
                    if len(sampled_frames) >= target_count:
                        break

        if include_preview and sampled_frames:
            preview_cands = _pick_evenly_spaced_items(sampled_frames, n_pv)
        if include_storyboard and sampled_frames:
            for t_ms, bgr in _pick_evenly_spaced_items(sampled_frames, n_sb):
                sb_samples.append((t_ms, _letterbox_bgr_to_pil(bgr, sb_w, sb_h)))
        sampled_frames.clear()

    frame_records: list[dict[str, Any]] = []
    frame_aux: list[dict[str, Any]] = []
    prev_gray: np.ndarray | None = None
    for t_ms, bgr in preview_cands:
        brightness, lap_var, motion_score, small_gray = _compute_luma_blur_motion(bgr, prev_gray, is_bgr=True)
        prev_gray = small_gray
        sharp_norm = min(1.0, lap_var / 140.0)
        luma_ok = 1.0 - min(1.0, abs(brightness - 0.5) * 1.6)
        fast_sc = round(float(np.clip(3.0 + sharp_norm * 3.5 + motion_score * 2.0 + luma_ok * 1.5, 0.5, 9.5)), 2)
        frame_records.append({
            "timeMs": int(t_ms),
            "score": fast_sc,
            "category": "tease_soft",
            "tags": [],
            "motion": round(motion_score, 3),
            "audio": 0.0,
        })
        frame_aux.append({
            "lap_var": lap_var,
            "brightness": brightness,
            "motion": motion_score,
            "small_gray": small_gray,
        })

    if duration_ms <= 0 and (frame_records or sb_samples):
        last_ms = max([r["timeMs"] for r in frame_records] + [t for t, _ in sb_samples] + [0])
        duration_ms = int(last_ms + 1000)

    key_frames_meta: dict[str, Any] | None = None
    sheet_b64 = ""
    if include_preview and frame_records:
        try:
            key_frames_meta, sheet_b64 = _build_representative_sheet(
                video_path=video_path,
                meta=meta,
                frame_records=frame_records,
                frame_aux=frame_aux,
                segments=[],
                duration_ms=duration_ms,
            )
        except Exception as exc:
            logger.debug("[Auto-Tag] Fast preview sheet skipped: %s", exc)
    for ax in frame_aux:
        ax.pop("small_gray", None)

    storyboard_meta: dict[str, Any] | None = None
    storyboard_b64 = ""
    if include_storyboard and len(sb_samples) >= 2:
        try:
            sb_samples.sort(key=lambda x: x[0])
            storyboard_meta, storyboard_b64 = _encode_storyboard_sheet(sb_samples, sb_w, sb_h, duration_ms)
        except Exception as exc:
            logger.debug("[Auto-Tag] Fast storyboard skipped: %s", exc)
    sb_samples.clear()

    preview_clip_meta: dict[str, Any] | None = None
    preview_clip_b64 = ""
    if include_preview_clip:
        if progress_cb:
            progress_cb({"stage": "analyzing", "percent": 90.0, "message": "Đang tạo video preview clip (hover)..."})
        preview_clip_meta, preview_clip_b64 = _build_preview_clip(
            video_path,
            meta=meta,
            duration_ms=duration_ms,
            segments=existing_segments,
            include_audio=bool(include_preview_clip_audio),
        )

    video_meta, _ = _build_video_meta_and_summary(
        meta=meta,
        frame_aux=frame_aux,
        segments=[],
        duration_ms=duration_ms,
        min_highlight_score=7.0,
    )
    out: dict[str, Any] = {
        "version": 2,
        "pipeline": AUTOTAG_PIPELINE_VERSION,
        "preset": "fast_media",
        "durationMs": int(duration_ms),
        "analyzedAt": int(time.time()),
        "elapsedSec": round(time.time() - t_start, 2),
        "stats": {"totalFrames": len(frame_records) + len(sb_samples), "analyzedFrames": 0, "reusedFrames": 0},
        "minHighlightScore": 7.0,
        "highlightCount": 0,
        "videoMeta": video_meta,
        "summary": {
            "overallScore": 0.0,
            "highlightRatio": 0.0,
            "durationMs": int(duration_ms),
            "topTags": [],
            "hasRating": False,
            "hasTags": False,
        },
        "curve": [],
        "segments": [],
        "features": {
            "duration": int(duration_ms) > 0,
            "rating": False,
            "tags": False,
            "preview": bool(include_preview and key_frames_meta),
            "storyboard": bool(include_storyboard and storyboard_meta),
            "previewClip": bool(include_preview_clip and preview_clip_meta),
        },
        "featureVersions": {
            "rating": 0,
            "tags": 0,
            "preview": AUTOTAG_FEATURE_VERSIONS["preview"] if (include_preview and key_frames_meta) else 0,
            "storyboard": AUTOTAG_FEATURE_VERSIONS["storyboard"] if (include_storyboard and storyboard_meta) else 0,
            "previewClip": AUTOTAG_FEATURE_VERSIONS["previewClip"] if (include_preview_clip and preview_clip_meta) else 0,
        },
    }
    if key_frames_meta:
        out["keyFrames"] = key_frames_meta
    if sheet_b64:
        out["_sheetBytesBase64"] = sheet_b64
    if storyboard_meta:
        out["storyboard"] = storyboard_meta
    if storyboard_b64:
        out["_storyboardBytesBase64"] = storyboard_b64
    if preview_clip_meta:
        out["previewClip"] = preview_clip_meta
    if preview_clip_b64:
        out["_previewClipBytesBase64"] = preview_clip_b64
    return out


def analyze_video_autotag_sync(
    video_path: str,
    *,
    preset: str = "balanced",
    min_highlight_score: float = 7.0,
    include_rating: bool = True,
    include_tags: bool = True,
    include_preview: bool = True,
    include_storyboard: bool = True,
    include_preview_clip: bool = False,
    include_preview_clip_audio: bool = False,
    existing_segments: list[dict[str, Any]] | None = None,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    if not (include_rating or include_tags or include_preview or include_storyboard or include_preview_clip):
        raise ValueError("Phải chọn ít nhất 1 thành phần AI Metadata (Điểm AI, Tag, Preview Frame, Storyboard hoặc Preview Clip).")

    p_cfg = AUTOTAG_PRESETS.get(str(preset or "balanced").lower(), AUTOTAG_PRESETS["balanced"])
    need_ai = bool(include_rating or include_tags)
    if not need_ai:
        if progress_cb:
            progress_cb({"stage": "probing", "percent": 4.0, "message": "Đang đọc thông số video (chế độ siêu tốc không chạy AI)..."})
        meta = _probe_video_meta(video_path)
        duration_ms = int(round(float(meta["durationSec"]) * 1000.0))
        return _fast_extract_preview_and_storyboard_only(
            video_path,
            meta=meta,
            duration_ms=duration_ms,
            include_preview=bool(include_preview),
            include_storyboard=bool(include_storyboard),
            include_preview_clip=bool(include_preview_clip),
            include_preview_clip_audio=bool(include_preview_clip_audio),
            existing_segments=existing_segments,
            progress_cb=progress_cb,
        )

    ensure_autotag_installed(preload_weights=False)
    sample_fps = float(p_cfg["sample_fps"])
    if not include_rating and include_tags:
        sample_fps = min(sample_fps, 0.5)
    nudenet_model = str(p_cfg["nudenet_model"])
    use_clip = bool(p_cfg["use_clip"]) and bool(include_tags)
    max_edge = int(p_cfg["max_edge"])
    delta_thresh = float(p_cfg.get("delta_thresh") or 1.35)
    max_reuse_ms = int(p_cfg.get("max_reuse_ms") or 3500)

    if progress_cb:
        progress_cb({"stage": "probing", "percent": 3.0, "message": "Đang đọc thông số video & âm thanh..."})

    # Overlap metadata probe, optional audio RMS extraction, and model warm-up
    audio_pool = ThreadPoolExecutor(max_workers=1) if include_rating else None
    audio_fut = audio_pool.submit(_extract_audio_rms_curve, video_path, 1.0) if audio_pool else None
    try:
        meta = _probe_video_meta(video_path)
        duration_sec = float(meta["durationSec"])
        duration_ms = int(round(duration_sec * 1000.0))
        scaled_w, scaled_h = _compute_scaled_dims(meta["width"], meta["height"], max_edge=max_edge)
        expected_frames = max(1, int(math.ceil(duration_sec * sample_fps))) if duration_sec > 0 else 1

        detector = _get_nudenet_detector(nudenet_model)
        if use_clip:
            _get_mobileclip_sessions()

        status_now = get_autotag_status()
        has_cuda = status_now.get("accelerator") == "gpu"
        gpu_batch_size = _resolve_gpu_batch_size() if has_cuda else 1
        use_gpu_batch = bool(has_cuda and hasattr(detector, "detect_batch") and gpu_batch_size > 1)
        accel_label = f"GPU batch={gpu_batch_size}" if use_gpu_batch else ("GPU" if has_cuda else f"CPU {status_now.get('intraOpThreads', 2)}T")
        if progress_cb:
            progress_cb({"stage": "analyzing", "percent": 8.0, "message": f"Đang phân tích {accel_label} ({nudenet_model}, {sample_fps} fps)..."})

        t_start = time.time()
        prev_gray: np.ndarray | None = None
        last_infer_gray: np.ndarray | None = None
        last_infer_time_ms = -10_000
        last_detections: list[dict[str, Any]] | None = None
        last_infer_explicit = False
        analyzed_frames = 0
        reused_frames = 0

        frame_records: list[dict[str, Any]] = []
        frame_aux: list[dict[str, Any]] = []
        clip_step = max(2, int(round(sample_fps * 3)))
        sb_w, sb_h = _compute_storyboard_dims(meta["width"], meta["height"])
        sb_target = _target_storyboard_count(duration_ms)
        sb_interval_ms = (float(duration_ms) / float(max(1, sb_target))) if duration_ms > 0 else 0.0
        next_sb_t_ms = 0.0
        sb_stride = 1
        sb_samples: list[tuple[int, Image.Image]] = []
        pending_gpu_slots: list[dict[str, Any]] = []
        pending_infer_count = 0

        def _is_explicit_dets(dets_list: list[dict[str, Any]]) -> bool:
            return any(
                float(d.get("score") or 0.0) >= 0.30
                and (str(d.get("class") or "") in _EXPLICIT_HIGH_LABELS or str(d.get("class") or "") in _EXPLICIT_MID_LABELS)
                for d in dets_list
            )

        def _append_scored_frame(
            *,
            f_idx: int,
            f_t_ms: int,
            f_bgr: np.ndarray,
            dets_list: list[dict[str, Any]],
            motion_tuple: tuple[float, float, float, np.ndarray],
        ) -> None:
            rec, _unused_gray, aux = _compute_frame_visual_record(
                f_bgr,
                None,
                detector,
                is_bgr=True,
                precomputed_detections=dets_list,
                precomputed_motion=motion_tuple,
            )
            rec["timeMs"] = f_t_ms
            aux["small_gray"] = motion_tuple[3]
            if use_clip and (f_idx % clip_step == 0 or rec["score"] >= 5.1):
                rec["rgbRef"] = f_bgr[:, :, ::-1].copy()
            frame_records.append(rec)
            frame_aux.append(aux)

        def _emit_frame_progress(force: bool = False) -> None:
            if not progress_cb or not frame_records:
                return
            if not force and (len(frame_records) % 5 != 0 and len(frame_records) < expected_frames):
                return
            pct = min(92.0, 8.0 + (len(frame_records) / max(1, expected_frames)) * 84.0)
            elapsed = max(0.1, time.time() - t_start)
            fps_proc = len(frame_records) / elapsed
            progress_cb({
                "stage": "analyzing",
                "percent": round(pct, 1),
                "framesDone": len(frame_records),
                "expectedFrames": expected_frames,
                "fps": round(fps_proc, 1),
                "message": f"Đang quét khung hình {len(frame_records)}/{expected_frames} ({fps_proc:.1f} fps)...",
            })

        def _flush_gpu_batch() -> None:
            nonlocal last_detections, last_infer_explicit, analyzed_frames, reused_frames, pending_infer_count
            if not pending_gpu_slots:
                return
            infer_slots = [s for s in pending_gpu_slots if s["kind"] == "infer"]
            batch_results: list[list[dict[str, Any]]] = []
            if infer_slots:
                imgs = [s["bgr"] for s in infer_slots]
                try:
                    raw_res = detector.detect_batch(imgs, batch_size=len(imgs))
                    if isinstance(raw_res, list) and len(raw_res) == len(imgs):
                        batch_results = [list(r or []) for r in raw_res]
                except Exception as exc:
                    logger.debug("[Auto-Tag] GPU detect_batch fallback to per-frame detect (%s)", exc)
                    batch_results = []
                if len(batch_results) != len(imgs):
                    batch_results = [list(detector.detect(im) or []) for im in imgs]

            infer_cursor = 0
            for slot in pending_gpu_slots:
                if slot["kind"] == "infer":
                    dets = batch_results[infer_cursor]
                    infer_cursor += 1
                    last_detections = dets
                    last_infer_explicit = _is_explicit_dets(dets)
                    analyzed_frames += 1
                else:
                    dets = last_detections or []
                    reused_frames += 1
                _append_scored_frame(
                    f_idx=slot["idx"],
                    f_t_ms=slot["t_ms"],
                    f_bgr=slot["bgr"],
                    dets_list=dets,
                    motion_tuple=slot["motion_tuple"],
                )
            pending_gpu_slots.clear()
            pending_infer_count = 0
            _emit_frame_progress(force=True)

        for idx, t_ms, bgr in _iter_ffmpeg_frames(video_path, scaled_w, scaled_h, sample_fps, pix_fmt="bgr24"):
            if include_storyboard:
                if duration_ms > 0:
                    if float(t_ms) >= next_sb_t_ms and len(sb_samples) < 144:
                        sb_samples.append((t_ms, _resize_letterbox_rgb(bgr, sb_w, sb_h)))
                        next_sb_t_ms = max(next_sb_t_ms + sb_interval_ms, float(t_ms) + sb_interval_ms * 0.5)
                elif idx % sb_stride == 0:
                    sb_samples.append((t_ms, _resize_letterbox_rgb(bgr, sb_w, sb_h)))
                    if len(sb_samples) >= 144:
                        sb_samples = sb_samples[::2]
                        sb_stride *= 2
            motion_tuple = _compute_luma_blur_motion(bgr, prev_gray, is_bgr=True)
            brightness, lap_var, motion_score, small_gray = motion_tuple
            prev_gray = small_gray

            can_reuse = False
            if last_infer_gray is not None and (last_detections is not None or pending_infer_count > 0):
                dt_infer = t_ms - last_infer_time_ms
                delta_mean = float(np.mean(np.abs(small_gray.astype(np.int16) - last_infer_gray.astype(np.int16))))
                # Tier 1: static-scene delta reuse
                if dt_infer <= max_reuse_ms and delta_mean < delta_thresh:
                    can_reuse = True
                # Tier 2: calm-region adaptive cooldown on multi-minute videos (0.5fps in low-motion non-explicit scenes)
                elif (
                    not pending_gpu_slots
                    and expected_frames >= 20
                    and last_detections is not None
                    and not last_infer_explicit
                    and motion_score < 0.30
                    and delta_mean < 4.5
                    and dt_infer < 2200
                ):
                    can_reuse = True

            if use_gpu_batch:
                if can_reuse:
                    if pending_gpu_slots:
                        pending_gpu_slots.append({
                            "kind": "reuse",
                            "idx": idx,
                            "t_ms": t_ms,
                            "bgr": bgr.copy(),
                            "motion_tuple": motion_tuple,
                        })
                    else:
                        reused_frames += 1
                        _append_scored_frame(
                            f_idx=idx,
                            f_t_ms=t_ms,
                            f_bgr=bgr,
                            dets_list=last_detections or [],
                            motion_tuple=motion_tuple,
                        )
                        _emit_frame_progress(force=(idx + 1 >= expected_frames))
                else:
                    last_infer_gray = small_gray
                    last_infer_time_ms = t_ms
                    pending_gpu_slots.append({
                        "kind": "infer",
                        "idx": idx,
                        "t_ms": t_ms,
                        "bgr": bgr.copy(),
                        "motion_tuple": motion_tuple,
                    })
                    pending_infer_count += 1
                    if pending_infer_count >= gpu_batch_size:
                        _flush_gpu_batch()
            else:
                if can_reuse:
                    dets = last_detections or []
                    reused_frames += 1
                else:
                    dets = detector.detect(bgr) or []
                    last_infer_gray = small_gray
                    last_infer_time_ms = t_ms
                    last_detections = dets
                    last_infer_explicit = _is_explicit_dets(dets)
                    analyzed_frames += 1

                _append_scored_frame(
                    f_idx=idx,
                    f_t_ms=t_ms,
                    f_bgr=bgr,
                    dets_list=dets,
                    motion_tuple=motion_tuple,
                )
                _emit_frame_progress(force=(idx + 1 >= expected_frames))

        if use_gpu_batch:
            _flush_gpu_batch()

        if audio_fut is not None:
            try:
                audio_curve = audio_fut.result(timeout=90)
            except Exception:
                audio_curve = []
        else:
            audio_curve = []
    finally:
        if audio_pool is not None:
            audio_pool.shutdown(wait=False)

    for rec, aux in zip(frame_records, frame_aux):
        sec_idx = int(rec["timeMs"] // 1000)
        audio_e = audio_curve[sec_idx] if 0 <= sec_idx < len(audio_curve) else 0.0
        _apply_audio_to_record(rec, aux, audio_e)

    if not frame_records:
        raise CorruptVideoError("Không trích xuất được khung hình nào từ video (file có thể bị hỏng hoặc thiếu dữ liệu hình ảnh)")

    if duration_ms <= 0 and frame_records:
        duration_ms = int(frame_records[-1]["timeMs"]) + int(round(1000.0 / sample_fps))

    if progress_cb:
        progress_cb({"stage": "merging", "percent": 95.0, "message": "Đang gom phân đoạn & gắn thẻ ngữ cảnh..."})

    clip_embs: list[np.ndarray] = []
    segments = _merge_frames_to_segments(
        frame_records, duration_ms, sample_fps, use_clip=use_clip, clip_emb_collector=clip_embs
    )
    # Free temporary RGB refs
    for r in frame_records:
        r.pop("rgbRef", None)

    highlight_count = sum(1 for s in segments if float(s.get("score") or 0.0) >= float(min_highlight_score)) if include_rating else 0
    elapsed_total = round(time.time() - t_start, 2)
    heatmap_curve = _build_heatmap_curve(frame_records, duration_ms, target_points=120) if include_rating else []
    video_meta, summary_meta = _build_video_meta_and_summary(
        meta=meta,
        frame_aux=frame_aux,
        segments=segments,
        duration_ms=duration_ms,
        min_highlight_score=float(min_highlight_score),
    )
    if not include_rating:
        summary_meta["overallScore"] = 0.0
        summary_meta["highlightRatio"] = 0.0
        summary_meta["hasRating"] = False
        segments = []
    else:
        summary_meta["hasRating"] = True

    if not include_tags:
        summary_meta["topTags"] = []
        summary_meta["hasTags"] = False
        for seg in segments:
            if isinstance(seg, dict):
                seg["tags"] = []
    else:
        summary_meta["hasTags"] = True

    visual_sig = _build_visual_signature(frame_aux=frame_aux, duration_ms=duration_ms, clip_embs=clip_embs) if include_tags else None
    key_frames_meta: dict[str, Any] | None = None
    sheet_b64 = ""
    if include_preview:
        try:
            key_frames_meta, sheet_b64 = _build_representative_sheet(
                video_path=video_path,
                meta=meta,
                frame_records=frame_records,
                frame_aux=frame_aux,
                segments=segments,
                duration_ms=duration_ms,
            )
        except Exception as exc:
            logger.debug("[Auto-Tag] Representative sheet extraction skipped: %s", exc)
    for ax in frame_aux:
        ax.pop("small_gray", None)

    storyboard_meta: dict[str, Any] | None = None
    storyboard_b64 = ""
    if include_storyboard:
        try:
            storyboard_meta, storyboard_b64 = _encode_storyboard_sheet(sb_samples, sb_w, sb_h, duration_ms)
        except Exception as exc:
            logger.debug("[Auto-Tag] Storyboard sheet build skipped: %s", exc)
    sb_samples.clear()

    preview_clip_meta: dict[str, Any] | None = None
    preview_clip_b64 = ""
    if include_preview_clip:
        if progress_cb:
            progress_cb({"stage": "analyzing", "percent": 96.0, "message": "Đang tạo video preview clip (hover)..."})
        preview_clip_meta, preview_clip_b64 = _build_preview_clip(
            video_path,
            meta=meta,
            duration_ms=duration_ms,
            segments=segments or existing_segments,
            include_audio=bool(include_preview_clip_audio),
        )

    out_payload: dict[str, Any] = {
        "version": 2,
        "pipeline": AUTOTAG_PIPELINE_VERSION,
        "preset": preset,
        "durationMs": duration_ms,
        "analyzedAt": int(time.time()),
        "elapsedSec": elapsed_total,
        "stats": {
            "totalFrames": len(frame_records),
            "analyzedFrames": analyzed_frames,
            "reusedFrames": reused_frames,
        },
        "minHighlightScore": float(min_highlight_score),
        "highlightCount": highlight_count,
        "videoMeta": video_meta,
        "summary": summary_meta,
        "curve": heatmap_curve,
        "segments": segments,
        "features": {
            "duration": int(duration_ms) > 0,
            "rating": bool(include_rating),
            "tags": bool(include_tags),
            "preview": bool(include_preview and key_frames_meta),
            "storyboard": bool(include_storyboard and storyboard_meta),
            "previewClip": bool(include_preview_clip and preview_clip_meta),
        },
        "featureVersions": {
            "rating": AUTOTAG_FEATURE_VERSIONS["rating"] if include_rating else 0,
            "tags": AUTOTAG_FEATURE_VERSIONS["tags"] if include_tags else 0,
            "preview": AUTOTAG_FEATURE_VERSIONS["preview"] if (include_preview and key_frames_meta) else 0,
            "storyboard": AUTOTAG_FEATURE_VERSIONS["storyboard"] if (include_storyboard and storyboard_meta) else 0,
            "previewClip": AUTOTAG_FEATURE_VERSIONS["previewClip"] if (include_preview_clip and preview_clip_meta) else 0,
        },
    }
    if visual_sig:
        out_payload["visualSignature"] = visual_sig
    if key_frames_meta:
        out_payload["keyFrames"] = key_frames_meta
    if sheet_b64:
        out_payload["_sheetBytesBase64"] = sheet_b64
    if storyboard_meta:
        out_payload["storyboard"] = storyboard_meta
    if storyboard_b64:
        out_payload["_storyboardBytesBase64"] = storyboard_b64
    if preview_clip_meta:
        out_payload["previewClip"] = preview_clip_meta
    if preview_clip_b64:
        out_payload["_previewClipBytesBase64"] = preview_clip_b64
    return out_payload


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


def _build_video_meta_and_summary(
    *,
    meta: dict[str, Any],
    frame_aux: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    duration_ms: int,
    min_highlight_score: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    w = int(meta.get("width") or 640)
    h = int(meta.get("height") or 360)
    laps = [float(a.get("lap_var") or 0.0) for a in frame_aux]
    brights = [float(a.get("brightness") or 0.0) for a in frame_aux]
    avg_lap = (sum(laps) / len(laps)) if laps else 60.0
    avg_bright = (sum(brights) / len(brights)) if brights else 0.45

    sharp_score = round(min(10.0, max(1.0, avg_lap / 28.0)), 1)
    sharp_lbl = "Sắc nét" if avg_lap >= 95.0 else ("Khá nét" if avg_lap >= 40.0 else "Hơi mờ")
    light_score = round(min(10.0, max(1.0, (1.0 - abs(avg_bright - 0.48) * 1.4) * 10.0)), 1)
    light_lbl = "Sáng rõ" if avg_bright >= 0.24 else ("Trung bình" if avg_bright >= 0.13 else "Thiếu sáng")

    video_meta = {
        "width": w,
        "height": h,
        "resolutionLabel": _resolution_tier_label(w, h),
        "orientation": "portrait" if h > w else "landscape",
        "fps": float(meta.get("fps") or 0.0),
        "codec": str(meta.get("codec") or ""),
        "bitRateKbps": int(meta.get("bitRateKbps") or 0),
        "hasAudio": bool(meta.get("hasAudio", True)),
        "sharpnessScore": sharp_score,
        "sharpnessLabel": sharp_lbl,
        "lightingScore": light_score,
        "lightingLabel": light_lbl,
    }

    total_seg_dur = sum(max(1, int(s.get("endMs") or 0) - int(s.get("startMs") or 0)) for s in segments)
    eff_dur = max(1, duration_ms, total_seg_dur)
    hl_dur = sum(
        max(1, int(s.get("endMs") or 0) - int(s.get("startMs") or 0))
        for s in segments
        if float(s.get("score") or 0.0) >= min_highlight_score
    )
    hl_ratio = round(min(100.0, (hl_dur / eff_dur) * 100.0), 1)

    # Top-30% weighted score so long calm intros don't sink intense videos
    if segments:
        sorted_segs = sorted(
            segments,
            key=lambda s: float(s.get("score") or 0.0),
            reverse=True,
        )
        top_slice = sorted_segs[: max(1, math.ceil(len(sorted_segs) * 0.35))]
        w_sum = 0.0
        d_sum = 0
        for s in top_slice:
            d = max(1000, int(s.get("endMs") or 0) - int(s.get("startMs") or 0))
            w_sum += float(s.get("score") or 0.0) * d
            d_sum += d
        overall_score = round(w_sum / max(1, d_sum), 1)
        peak_seg = sorted_segs[0]
        peak_moment = {
            "timeMs": int(peak_seg.get("thumbnailTimeMs") or peak_seg.get("startMs") or 0),
            "score": float(peak_seg.get("peakScore") or peak_seg.get("score") or 0.0),
            "category": str(peak_seg.get("category") or "talk_intro"),
        }
    else:
        overall_score = 0.0
        peak_moment = None

    tag_weights: dict[str, float] = {}
    for s in segments:
        if s.get("category") in ("static_outro",):
            continue
        dur_w = max(1.0, (int(s.get("endMs") or 0) - int(s.get("startMs") or 0)) / 1000.0)
        sc_w = max(0.3, float(s.get("score") or 1.0) / 5.0)
        for t in (s.get("tags") or []):
            tag_weights[t] = tag_weights.get(t, 0.0) + dur_w * sc_w
    top_tags = [k for k, _ in sorted(tag_weights.items(), key=lambda kv: kv[1], reverse=True)[:7]]

    summary_meta = {
        "overallScore": overall_score,
        "highlightRatio": hl_ratio,
        "topTags": top_tags,
        "peakMoment": peak_moment,
    }
    return video_meta, summary_meta


def _adaptive_keyframe_count(duration_ms: int) -> int:
    dur_s = max(0.0, float(duration_ms or 0) / 1000.0)
    if dur_s >= 15 * 60:
        return 16
    if dur_s >= 3 * 60:
        return 12
    return 8


def _select_diverse_keyframe_candidates(
    *,
    frame_records: list[dict[str, Any]],
    frame_aux: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    duration_ms: int,
    max_frames: int = 12,
) -> list[dict[str, Any]]:
    if not frame_records:
        return []
    seg_lookup = []
    for s in segments:
        seg_lookup.append((int(s.get("startMs") or 0), int(s.get("endMs") or 0), str(s.get("category") or "talk_intro"), list(s.get("tags") or [])))

    def _find_seg_meta(t_ms: int) -> tuple[str, list[str]]:
        for s_ms, e_ms, cat, tags in seg_lookup:
            if s_ms <= t_ms <= e_ms:
                return cat, tags
        return "talk_intro", []

    cands: list[dict[str, Any]] = []
    for rec, aux in zip(frame_records, frame_aux):
        if rec.get("isDarkOrBlur") or rec.get("category") == "static_outro":
            continue
        t_ms = int(rec.get("timeMs") or 0)
        sc = float(rec.get("score") or 0.0)
        lap = float(aux.get("lap_var") or 0.0)
        cat, seg_tags = _find_seg_meta(t_ms)
        if cat == "static_outro":
            continue
        rank_score = sc * 1.4 + min(1.5, lap / 140.0) + (0.4 if cat in ("action_climax", "action_main") else 0.0)
        cands.append({
            "timeMs": t_ms,
            "score": round(sc, 1),
            "category": cat if cat != "talk_intro" else str(rec.get("category") or cat),
            "tags": seg_tags[:4] or list(rec.get("tags") or [])[:4],
            "rankScore": rank_score,
            "gray": aux.get("small_gray"),
        })

    if not cands:
        return []
    cands.sort(key=lambda x: x["rankScore"], reverse=True)
    min_gap_ms = max(2000, int(max(duration_ms, 1000) / max(12, max_frames + 6)))

    picked: list[dict[str, Any]] = []
    picked_times: set[int] = set()
    # Pass 1: strict time separation + visual diversity (avoids duplicate camera angles)
    for c in cands:
        if len(picked) >= max_frames:
            break
        if any(abs(c["timeMs"] - p["timeMs"]) < min_gap_ms for p in picked):
            continue
        c_gray = c.get("gray")
        if c_gray is not None and any(
            p.get("gray") is not None and float(np.mean(np.abs(c_gray.astype(np.int16) - p["gray"].astype(np.int16)))) < 6.0
            for p in picked
        ):
            continue
        picked.append(c)
        picked_times.add(c["timeMs"])

    # Pass 2: relax visual similarity if needed to fill desired count cleanly
    target_fill = min(max_frames, len(cands))
    if len(picked) < target_fill:
        relaxed_gap = max(1400, min_gap_ms // 2)
        for c in cands:
            if len(picked) >= target_fill:
                break
            if c["timeMs"] in picked_times:
                continue
            if any(abs(c["timeMs"] - p["timeMs"]) < relaxed_gap for p in picked):
                continue
            picked.append(c)
            picked_times.add(c["timeMs"])

    picked.sort(key=lambda x: x["timeMs"])
    return picked


def _letterbox_bgr_to_pil(bgr: np.ndarray, cell_w: int, cell_h: int) -> Image.Image:
    try:
        import cv2  # type: ignore

        h, w = bgr.shape[:2]
        scale = min(cell_w / max(1, w), cell_h / max(1, h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw != w or nh != h) else bgr
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        if nw == cell_w and nh == cell_h:
            return Image.fromarray(rgb)
        top = (cell_h - nh) // 2
        bottom = cell_h - nh - top
        left = (cell_w - nw) // 2
        right = cell_w - nw - left
        padded = cv2.copyMakeBorder(rgb, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(11, 15, 25))
        return Image.fromarray(padded)
    except Exception:
        im = Image.fromarray(bgr[:, :, ::-1]).convert("RGB")
        im.thumbnail((cell_w, cell_h), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (cell_w, cell_h), (11, 15, 25))
        canvas.paste(im, ((cell_w - im.width) // 2, (cell_h - im.height) // 2))
        return canvas


def _extract_sheet_cells_fast(
    video_path: str,
    picked: list[dict[str, Any]],
    cell_w: int,
    cell_h: int,
    ffmpeg_bin: str,
) -> list[tuple[dict[str, Any], Image.Image]]:
    cells_by_idx: dict[int, tuple[dict[str, Any], Image.Image]] = {}
    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            try:
                for i, item in enumerate(picked):
                    t_ms = max(0.0, float(item["timeMs"]))
                    cap.set(cv2.CAP_PROP_POS_MSEC, t_ms)
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        cells_by_idx[i] = (item, _letterbox_bgr_to_pil(frame, cell_w, cell_h))
            finally:
                cap.release()
    except Exception:
        pass

    # Fallback via single-frame ffmpeg only for timestamps OpenCV seek could not read
    for i, item in enumerate(picked):
        if i in cells_by_idx:
            continue
        t_sec = max(0.0, float(item["timeMs"]) / 1000.0)
        cmd = [
            ffmpeg_bin, "-v", "error", "-nostdin",
            "-err_detect", "ignore_err",
            "-ss", f"{t_sec:.3f}",
            "-i", video_path,
            "-frames:v", "1",
            "-vf", f"scale={cell_w}:{cell_h}:force_original_aspect_ratio=decrease,pad={cell_w}:{cell_h}:(ow-iw)/2:(oh-ih)/2:color=#0b0f19",
            "-f", "image2pipe", "-vcodec", "png", "pipe:1",
        ]
        try:
            png_bytes = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=12)
            if not png_bytes:
                continue
            im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
            if im.size != (cell_w, cell_h):
                im = im.resize((cell_w, cell_h), Image.Resampling.BILINEAR)
            cells_by_idx[i] = (item, im)
        except Exception:
            continue

    return [cells_by_idx[i] for i in range(len(picked)) if i in cells_by_idx]


def _build_representative_sheet(
    *,
    video_path: str,
    meta: dict[str, Any],
    frame_records: list[dict[str, Any]],
    frame_aux: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    duration_ms: int,
    max_frames: int | None = None,
) -> tuple[dict[str, Any] | None, str]:
    if not video_path or not Path(video_path).is_file():
        return None, ""

    eff_max_frames = int(max_frames) if max_frames is not None else _adaptive_keyframe_count(duration_ms)
    picked = _select_diverse_keyframe_candidates(
        frame_records=frame_records,
        frame_aux=frame_aux,
        segments=segments,
        duration_ms=duration_ms,
        max_frames=eff_max_frames,
    )
    if not picked:
        return None, ""

    ffmpeg = _find_ffmpeg_bin("ffmpeg")
    src_w = max(16, int(meta.get("width") or 640))
    src_h = max(16, int(meta.get("height") or 360))
    cell_w = 640 if src_w >= src_h else 480
    max_cell_h = 640 if src_w >= src_h else 720
    cell_h = max(240, min(max_cell_h, int(round(cell_w * (src_h / src_w)))))
    cell_w -= cell_w % 2
    cell_h -= cell_h % 2

    extracted_cells = _extract_sheet_cells_fast(video_path, picked, cell_w, cell_h, ffmpeg)

    if not extracted_cells:
        return None, ""

    n = len(extracted_cells)
    cols = 4 if n >= 7 else (3 if n >= 5 else min(n, 4))
    rows = int(math.ceil(n / cols))
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (11, 15, 25))
    frames_meta: list[dict[str, Any]] = []
    for i, (item, im) in enumerate(extracted_cells):
        c_idx = i % cols
        r_idx = i // cols
        sheet.paste(im, (c_idx * cell_w, r_idx * cell_h))
        frames_meta.append({
            "idx": i,
            "col": c_idx,
            "row": r_idx,
            "timeMs": int(item["timeMs"]),
            "score": float(item["score"]),
            "category": str(item["category"]),
            "tags": list(item.get("tags") or []),
        })

    buf = io.BytesIO()
    sheet.save(buf, format="WEBP", quality=85, method=1)
    masked_bytes = encode_vbsheet_bytes(buf.getvalue())
    b64_sheet = base64.b64encode(masked_bytes).decode("ascii")
    best_frame_idx = 0
    if frames_meta:
        best_frame_idx = max(range(len(frames_meta)), key=lambda i: float(frames_meta[i].get("score") or 0.0))
    return {
        "slot": AUTOTAG_SHEET_SLOT,
        "cols": cols,
        "rows": rows,
        "cellWidth": cell_w,
        "cellHeight": cell_h,
        "count": len(frames_meta),
        "bestFrameIdx": best_frame_idx,
        "frames": frames_meta,
    }, b64_sheet


def cut_highlights_ffmpeg_sync(
    video_path: str,
    segments: list[dict[str, Any]],
    output_path: str,
    *,
    padding_ms: int = 800,
    fast_copy: bool = True,
) -> str:
    """Cut and concatenate selected segments into a single highlight MP4 using FFmpeg."""
    if not segments:
        raise ValueError("No segments selected for highlight cut")
    ffmpeg = _find_ffmpeg_bin("ffmpeg")
    meta = _probe_video_meta(video_path)
    dur_ms = int(round(float(meta["durationSec"]) * 1000.0))

    # Normalize, pad, sort, and merge overlapping intervals
    intervals: list[tuple[int, int]] = []
    for seg in segments:
        s = max(0, int(seg.get("startMs") or 0) - int(padding_ms))
        e = int(seg.get("endMs") or 0) + int(padding_ms)
        if dur_ms > 0:
            e = min(dur_ms, e)
        if e > s + 200:
            intervals.append((s, e))
    intervals.sort()
    merged: list[list[int]] = []
    for s, e in intervals:
        if merged and s <= merged[-1][1] + 500:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    if not merged:
        raise ValueError("Selected intervals are empty after normalization")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vb_cut_") as tmp:
        tmp_dir = Path(tmp)
        part_files: list[Path] = []
        for idx, (s_ms, e_ms) in enumerate(merged):
            part = tmp_dir / f"part_{idx:03d}.mp4"
            s_sec = f"{s_ms / 1000.0:.3f}"
            d_sec = f"{(e_ms - s_ms) / 1000.0:.3f}"
            if fast_copy:
                cmd = [
                    ffmpeg, "-y", "-v", "error",
                    "-ss", s_sec, "-i", video_path, "-t", d_sec,
                    "-c", "copy", "-avoid_negative_ts", "make_zero",
                    str(part),
                ]
            else:
                cmd = [
                    ffmpeg, "-y", "-v", "error",
                    "-ss", s_sec, "-i", video_path, "-t", d_sec,
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-c:a", "aac", "-b:a", "160k",
                    "-movflags", "+faststart",
                    str(part),
                ]
            subprocess.check_call(cmd, timeout=600)
            part_files.append(part)

        concat_txt = tmp_dir / "concat.txt"
        concat_txt.write_text(
            "\n".join(f"file '{p.as_posix()}'" for p in part_files),
            encoding="utf-8",
        )
        concat_cmd = [
            ffmpeg, "-y", "-v", "error",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_txt),
            "-c", "copy",
            "-movflags", "+faststart",
            output_path,
        ]
        subprocess.check_call(concat_cmd, timeout=600)
    return output_path


class AutoTagSetupRequest(BaseModel):
    preload_weights: bool = True
    use_clip: bool = True


class AutoTagAnalyzeRequest(BaseModel):
    media_url: str
    headers: dict[str, str] = Field(default_factory=dict)
    filename: str = "video.mp4"
    preset: str = "balanced"
    min_highlight_score: float = 7.0
    include_rating: bool = True
    include_tags: bool = True
    include_preview: bool = True
    include_storyboard: bool = True
    include_preview_clip: bool = False
    existing_segments: list[dict[str, Any]] = Field(default_factory=list)
    request_id: str = ""


class AutoTagCutRequest(BaseModel):
    media_url: str
    headers: dict[str, str] = Field(default_factory=dict)
    filename: str = "video.mp4"
    segments: list[dict[str, Any]] = Field(default_factory=list)
    padding_ms: int = 800
    fast_copy: bool = True


async def _download_stream_to_temp(media_url: str, headers: dict[str, str], dest_path: Path) -> None:
    async with httpx.AsyncClient(timeout=None, follow_redirects=True) as client:
        async with client.stream("GET", media_url, headers=headers or {}) as resp:
            resp.raise_for_status()
            with dest_path.open("wb") as f:
                async for chunk in resp.aiter_bytes(1024 * 512):
                    if chunk:
                        f.write(chunk)


async def run_autotag_analyze_json(
    req: AutoTagAnalyzeRequest,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    ext = Path(req.filename or "video.mp4").suffix or ".mp4"
    with tempfile.TemporaryDirectory(prefix="vb_autotag_") as tmp:
        vid_path = Path(tmp) / f"input{ext}"
        if progress_cb:
            progress_cb({"stage": "downloading", "percent": 1.0, "message": "Đang tải video về Colab CPU Worker..."})
        await _download_stream_to_temp(req.media_url, req.headers, vid_path)
        result = await asyncio.to_thread(
            analyze_video_autotag_sync,
            str(vid_path),
            preset=req.preset,
            min_highlight_score=req.min_highlight_score,
            include_rating=bool(req.include_rating),
            include_tags=bool(req.include_tags),
            include_preview=bool(req.include_preview),
            include_storyboard=bool(req.include_storyboard),
            include_preview_clip=bool(req.include_preview_clip),
            existing_segments=list(req.existing_segments or []),
            progress_cb=progress_cb,
        )
    return result


async def run_autotag_cut_bytes(req: AutoTagCutRequest) -> tuple[bytes, str]:
    ext = Path(req.filename or "video.mp4").suffix or ".mp4"
    stem = Path(req.filename or "video.mp4").stem or "video"
    out_name = f"{stem}_highlights.mp4"
    with tempfile.TemporaryDirectory(prefix="vb_autocut_") as tmp:
        in_path = Path(tmp) / f"input{ext}"
        out_path = Path(tmp) / out_name
        await _download_stream_to_temp(req.media_url, req.headers, in_path)
        await asyncio.to_thread(
            cut_highlights_ffmpeg_sync,
            str(in_path),
            req.segments,
            str(out_path),
            padding_ms=req.padding_ms,
            fast_copy=req.fast_copy,
        )
        return out_path.read_bytes(), out_name


@router.get("/status")
async def autotag_status_endpoint() -> dict[str, Any]:
    return {"ok": True, **get_autotag_status()}


@router.post("/setup")
async def autotag_setup_endpoint(body: AutoTagSetupRequest) -> dict[str, Any]:
    st = await asyncio.to_thread(ensure_autotag_installed, body.preload_weights, body.use_clip)
    return {"ok": True, **st}


@router.post("/analyze")
async def autotag_analyze_endpoint(body: AutoTagAnalyzeRequest) -> StreamingResponse:
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def _cb(ev: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, {"type": "progress", **ev})

    async def _worker() -> None:
        try:
            res = await run_autotag_analyze_json(body, progress_cb=_cb)
            await queue.put({"type": "result", "data": res})
        except Exception as exc:
            await queue.put({"type": "error", "message": str(exc)})
        finally:
            await queue.put(None)

    asyncio.create_task(_worker())

    async def _gen():
        while True:
            item = await queue.get()
            if item is None:
                break
            yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

    return StreamingResponse(_gen(), media_type="text/event-stream")


@router.post("/cut")
async def autotag_cut_endpoint(body: AutoTagCutRequest) -> Any:
    try:
        blob, out_name = await run_autotag_cut_bytes(body)
        from fastapi import Response
        return Response(
            content=blob,
            media_type="video/mp4",
            headers={"Content-Disposition": f'attachment; filename="{out_name}"'},
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
