from __future__ import annotations

import asyncio
import base64
import gc
import importlib.util
import io
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Response
from PIL import Image
from pydantic import BaseModel, Field

from .security import require_token

logger = logging.getLogger("vaultbox.colab.change_view")

router = APIRouter(
    prefix="/ai/change-view",
    tags=["colab-change-view"],
    dependencies=[Depends(require_token)],
)

DEFAULT_HF_SPACE_URL = "https://raubatz-qwen-image-multiple-angles-3d-camera.hf.space"
MODEL_BF16_REPO = "Qwen/Qwen-Image-Edit-2511"
MODEL_4BIT_REPO = "ovedrive/Qwen-Image-Edit-2511-4bit"
LORA_LIGHTNING_REPO = "lightx2v/Qwen-Image-Edit-2511-Lightning"
LORA_LIGHTNING_WEIGHT = "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
LORA_ANGLES_REPO = "fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA"
LORA_ANGLES_WEIGHT = "qwen-image-edit-2511-multiple-angles-lora.safetensors"

MAX_SEED = 2147483647
_IDLE_VRAM_TIMEOUT_SEC = 90.0

AZIMUTH_MAP: dict[int, str] = {
    0: "front view",
    45: "front-right quarter view",
    90: "right side view",
    135: "back-right quarter view",
    180: "back view",
    225: "back-left quarter view",
    270: "left side view",
    315: "front-left quarter view",
}

ELEVATION_MAP: dict[int, str] = {
    -30: "low-angle shot",
    0: "eye-level shot",
    30: "elevated shot",
    60: "high-angle shot",
}

DISTANCE_MAP: dict[float, str] = {
    0.6: "close-up",
    1.0: "medium shot",
    1.8: "wide shot",
}

_INSTALL_LOCK = threading.Lock()
_MODEL_LOCK = threading.Lock()
_INFER_ASYNC_LOCK = asyncio.Lock()
_PIPELINE: Any = None
_PIPELINE_VARIANT: str = ""
_LAST_USED_AT: float = 0.0
_IDLE_TIMER: threading.Timer | None = None


def snap_to_nearest(value: float, options: list[int] | list[float]) -> int | float:
    return min(options, key=lambda x: abs(float(x) - float(value)))


def normalize_distance_bucket(distance: float) -> float:
    d = float(distance)
    if d <= 0.8:
        return 0.6
    if d >= 1.25:
        return 1.8
    return 1.0


def build_camera_prompt(azimuth: float, elevation: float, distance: float) -> str:
    az_norm = float(azimuth) % 360.0
    if az_norm >= 337.5:
        az_norm = 0.0
    az_key = int(snap_to_nearest(az_norm, list(AZIMUTH_MAP.keys())))
    el_key = int(snap_to_nearest(float(elevation), list(ELEVATION_MAP.keys())))
    dist_key = normalize_distance_bucket(float(distance))
    return f"<sks> {AZIMUTH_MAP[az_key]} {ELEVATION_MAP[el_key]} {DISTANCE_MAP[dist_key]}"


def compute_target_dimensions(width: int, height: int, max_edge: int = 1024) -> tuple[int, int]:
    orig_w = max(64, int(width or 1024))
    orig_h = max(64, int(height or 1024))
    cap = max(256, min(2048, int(max_edge or 1024)))
    if orig_w >= orig_h:
        new_w = cap
        new_h = int(round(new_w * (orig_h / orig_w)))
    else:
        new_h = cap
        new_w = int(round(new_h * (orig_w / orig_h)))
    new_w = max(256, (new_w // 8) * 8)
    new_h = max(256, (new_h // 8) * 8)
    return new_w, new_h


def _probe_gpu() -> tuple[bool, str, float]:
    has_gpu = False
    gpu_name = ""
    vram_gb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            has_gpu = True
            gpu_name = str(torch.cuda.get_device_name(0) or "")
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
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
    return has_gpu, gpu_name, vram_gb


def is_change_view_installed() -> bool:
    if importlib.util.find_spec("diffusers") is None or importlib.util.find_spec("peft") is None:
        return False
    try:
        import diffusers

        return hasattr(diffusers, "QwenImageEditPlusPipeline")
    except Exception:
        return False


def get_change_view_status() -> dict[str, Any]:
    has_gpu, gpu_name, vram_gb = _probe_gpu()
    installed = is_change_view_installed()
    recommended_variant = "bf16" if vram_gb >= 38.0 else "4bit_nf4"
    return {
        "installed": installed,
        "modelLoaded": _PIPELINE is not None,
        "loadedVariant": _PIPELINE_VARIANT,
        "recommendedVariant": recommended_variant,
        "hasGpu": has_gpu,
        "gpuName": gpu_name,
        "vramGb": vram_gb,
        "supportsSpaceRelay": True,
    }


def _offload_idle_vram() -> None:
    global _PIPELINE, _PIPELINE_VARIANT, _IDLE_TIMER
    with _MODEL_LOCK:
        if _PIPELINE is None:
            return
        if time.time() - _LAST_USED_AT < _IDLE_VRAM_TIMEOUT_SEC - 2.0:
            return
        logger.info("[Change-View] Idle timeout reached; releasing GPU VRAM...")
        _PIPELINE = None
        _PIPELINE_VARIANT = ""
        _IDLE_TIMER = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


def _schedule_idle_offload() -> None:
    global _IDLE_TIMER, _LAST_USED_AT
    _LAST_USED_AT = time.time()
    if _IDLE_TIMER is not None:
        try:
            _IDLE_TIMER.cancel()
        except Exception:
            pass
    timer = threading.Timer(_IDLE_VRAM_TIMEOUT_SEC, _offload_idle_vram)
    timer.daemon = True
    timer.start()
    _IDLE_TIMER = timer


def ensure_change_view_installed(preload_weights: bool = False) -> dict[str, Any]:
    has_gpu, _, vram_gb = _probe_gpu()
    with _INSTALL_LOCK:
        if not is_change_view_installed():
            logger.info("[Change-View] Installing Qwen Image Edit dependencies on Colab...")
            pkgs = [
                "accelerate>=0.33.0",
                "peft>=0.12.0",
                "safetensors>=0.4.4",
                "transformers>=4.49.0",
                "huggingface_hub>=0.25.0",
            ]
            if has_gpu and vram_gb < 38.0:
                pkgs.append("bitsandbytes>=0.44.0")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", *pkgs]
            )
            subprocess.check_call(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "--no-cache-dir",
                    "git+https://github.com/huggingface/diffusers.git",
                ]
            )
            importlib.invalidate_caches()
        elif has_gpu and vram_gb < 38.0 and importlib.util.find_spec("bitsandbytes") is None:
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "bitsandbytes>=0.44.0"]
            )
            importlib.invalidate_caches()

    if preload_weights and has_gpu:
        preload_change_view_cache()

    return get_change_view_status()


def preload_change_view_cache() -> dict[str, Any]:
    """Download Qwen Image Edit weights and LoRAs to HF disk cache without occupying VRAM."""
    from huggingface_hub import hf_hub_download, snapshot_download

    has_gpu, gpu_name, vram_gb = _probe_gpu()
    repo_id = MODEL_BF16_REPO if vram_gb >= 38.0 else MODEL_4BIT_REPO
    logger.info(
        "[Change-View] Pre-downloading %s + Lightning/Angles LoRAs (%s, %.1f GB VRAM)...",
        repo_id,
        gpu_name or "CPU",
        vram_gb,
    )
    snapshot_download(repo_id=repo_id)
    hf_hub_download(repo_id=LORA_LIGHTNING_REPO, filename=LORA_LIGHTNING_WEIGHT)
    hf_hub_download(repo_id=LORA_ANGLES_REPO, filename=LORA_ANGLES_WEIGHT)
    return {"ok": True, "repo": repo_id, "hasGpu": has_gpu, "vramGb": vram_gb}


def _get_or_load_pipeline() -> Any:
    global _PIPELINE, _PIPELINE_VARIANT
    with _MODEL_LOCK:
        if _PIPELINE is not None:
            _schedule_idle_offload()
            return _PIPELINE

        has_gpu, gpu_name, vram_gb = _probe_gpu()
        if not has_gpu:
            raise RuntimeError("Colab Server does not have an active CUDA GPU for local Qwen Image Edit inference.")

        ensure_change_view_installed(preload_weights=False)
        import torch
        from diffusers import QwenImageEditPlusPipeline

        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        bf16_ok = bool(hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported())
        dtype = torch.bfloat16 if bf16_ok else torch.float16

        if vram_gb >= 38.0:
            repo_id = MODEL_BF16_REPO
            variant_tag = "bf16"
        else:
            repo_id = MODEL_4BIT_REPO
            variant_tag = "4bit_nf4"

        logger.info(
            "[Change-View] Loading %s (%s) on %s (%.1f GB VRAM)...",
            repo_id,
            variant_tag,
            gpu_name or "CUDA",
            vram_gb,
        )
        pipe = QwenImageEditPlusPipeline.from_pretrained(
            repo_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )

        if hasattr(pipe, "vae") and pipe.vae is not None:
            if hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            if hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()

        pipe.load_lora_weights(
            LORA_LIGHTNING_REPO,
            weight_name=LORA_LIGHTNING_WEIGHT,
            adapter_name="lightning",
        )
        pipe.load_lora_weights(
            LORA_ANGLES_REPO,
            weight_name=LORA_ANGLES_WEIGHT,
            adapter_name="angles",
        )
        pipe.set_adapters(["lightning", "angles"], adapter_weights=[1.0, 1.0])

        if vram_gb >= 38.0:
            pipe.to("cuda")
        elif vram_gb >= 21.0:
            pipe.enable_model_cpu_offload()
        else:
            # Colab Free T4 (15 GB VRAM / 12.7 GB RAM): sequential/module offload avoids CPU & GPU OOM
            if hasattr(pipe, "enable_sequential_cpu_offload"):
                pipe.enable_sequential_cpu_offload()
            else:
                pipe.enable_model_cpu_offload()

        _PIPELINE = pipe
        _PIPELINE_VARIANT = variant_tag
        _schedule_idle_offload()
        return _PIPELINE


class ChangeViewSetupRequest(BaseModel):
    preload_weights: bool = False


class ChangeViewGenerateRequest(BaseModel):
    image_url: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    image_b64: str = ""
    filename: str = "image.png"
    azimuth: float = 0.0
    elevation: float = 0.0
    distance: float = 1.0
    prefix_text: str = ""
    suffix_text: str = ""
    main_prompt: str = ""
    lora_prompt: str = ""
    lora_name: str = "Hyper-Realistic Portrait v20"
    lora_weight: float = 0.9
    seed: int = 0
    randomize_seed: bool = True
    guidance_scale: float = 1.0
    num_inference_steps: int = 4
    height: int = 0
    width: int = 0
    max_edge: int = 1024
    output_format: str = "png"
    execution_mode: str = "auto"  # auto | colab_gpu | space_relay
    space_url: str = DEFAULT_HF_SPACE_URL
    hf_token: str = ""


async def _load_input_bytes(req: ChangeViewGenerateRequest) -> bytes:
    if req.image_b64:
        raw_b64 = req.image_b64.split(",", 1)[-1] if "," in req.image_b64 else req.image_b64
        return base64.b64decode(raw_b64)
    if req.image_url:
        async with httpx.AsyncClient(timeout=90.0, follow_redirects=True) as client:
            resp = await client.get(req.image_url, headers=req.headers or {})
            resp.raise_for_status()
            return resp.content
    raise HTTPException(status_code=400, detail="Either image_b64 or image_url is required")


def _prepare_pil_rgb(raw_bytes: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(raw_bytes))
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (119, 119, 119))
        bg.paste(img, mask=img.split()[3])
        return bg
    return img.convert("RGB")


def _encode_pil_output(img: Image.Image, output_format: str = "png") -> tuple[bytes, str]:
    fmt = str(output_format or "png").strip().lower()
    buf = io.BytesIO()
    if fmt == "webp":
        img.convert("RGB").save(buf, format="WEBP", quality=92, method=4)
        return buf.getvalue(), "image/webp"
    img.save(buf, format="PNG")
    return buf.getvalue(), "image/png"


def _infer_local_colab_sync(raw_bytes: bytes, req: ChangeViewGenerateRequest) -> tuple[bytes, dict[str, Any]]:
    import torch

    pil_img = _prepare_pil_rgb(raw_bytes)
    target_w = int(req.width or 0)
    target_h = int(req.height or 0)
    if target_w <= 0 or target_h <= 0:
        target_w, target_h = compute_target_dimensions(pil_img.width, pil_img.height, max_edge=req.max_edge)
    else:
        target_w = max(256, (target_w // 8) * 8)
        target_h = max(256, (target_h // 8) * 8)

    cam_prompt = (req.main_prompt or "").strip() or build_camera_prompt(req.azimuth, req.elevation, req.distance)
    parts = [p.strip() for p in [req.prefix_text, cam_prompt, req.suffix_text, req.lora_prompt] if p and p.strip()]
    full_prompt = ", ".join(parts)

    used_seed = random.randint(0, MAX_SEED) if req.randomize_seed else max(0, min(MAX_SEED, int(req.seed or 0)))
    pipe = _get_or_load_pipeline()
    gen = torch.Generator(device="cpu").manual_seed(used_seed)

    with torch.inference_mode():
        out_img = pipe(
            image=[pil_img],
            prompt=full_prompt,
            height=target_h,
            width=target_w,
            num_inference_steps=max(1, min(20, int(req.num_inference_steps or 4))),
            generator=gen,
            guidance_scale=max(1.0, min(10.0, float(req.guidance_scale or 1.0))),
            num_images_per_prompt=1,
        ).images[0]

    _schedule_idle_offload()
    out_bytes, mime = _encode_pil_output(out_img, req.output_format)
    meta = {
        "seed": used_seed,
        "prompt": full_prompt,
        "cameraPrompt": cam_prompt,
        "width": out_img.width,
        "height": out_img.height,
        "mimeType": mime,
        "engine": f"colab_{_PIPELINE_VARIANT or 'gpu'}",
    }
    return out_bytes, meta


async def _infer_via_gradio_space(raw_bytes: bytes, req: ChangeViewGenerateRequest) -> tuple[bytes, dict[str, Any]]:
    base = str(req.space_url or DEFAULT_HF_SPACE_URL).strip().rstrip("/")
    pil_img = await asyncio.to_thread(_prepare_pil_rgb, raw_bytes)
    png_buf = io.BytesIO()
    await asyncio.to_thread(pil_img.save, png_buf, "PNG")
    upload_bytes = png_buf.getvalue()

    target_w = int(req.width or 0)
    target_h = int(req.height or 0)
    if target_w <= 0 or target_h <= 0:
        target_w, target_h = compute_target_dimensions(pil_img.width, pil_img.height, max_edge=req.max_edge)

    cam_prompt = (req.main_prompt or "").strip() or build_camera_prompt(req.azimuth, req.elevation, req.distance)
    auth_headers: dict[str, str] = {}
    if req.hf_token and req.hf_token.strip():
        auth_headers["Authorization"] = f"Bearer {req.hf_token.strip()}"

    async with httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=20.0), follow_redirects=True) as client:
        up_resp = await client.post(
            f"{base}/gradio_api/upload",
            headers=auth_headers,
            files={"files": ("input.png", upload_bytes, "image/png")},
        )
        up_resp.raise_for_status()
        up_list = up_resp.json()
        if not isinstance(up_list, list) or not up_list:
            raise RuntimeError("Invalid upload response from HuggingFace Space")
        remote_path = str(up_list[0])

        az_snapped = float(snap_to_nearest(float(req.azimuth) % 360.0, list(AZIMUTH_MAP.keys())))
        el_snapped = float(snap_to_nearest(float(req.elevation), list(ELEVATION_MAP.keys())))
        dist_bucket = normalize_distance_bucket(req.distance)
        slider_dist = 1.4 if dist_bucket >= 1.4 else dist_bucket

        lora_name = str(req.lora_name or "Hyper-Realistic Portrait v20")
        lora_prompt = str(req.lora_prompt or "").strip()
        if lora_name != "None" and not lora_prompt:
            try:
                lp_resp = await client.post(
                    f"{base}/gradio_api/call/on_lora_change",
                    headers={**auth_headers, "Content-Type": "application/json"},
                    json={"data": [lora_name]},
                    timeout=10.0,
                )
                if not lp_resp.is_error:
                    lp_ev = str((lp_resp.json() or {}).get("event_id") or "")
                    if lp_ev:
                        ev_type = ""
                        async with client.stream("GET", f"{base}/gradio_api/call/on_lora_change/{lp_ev}", headers=auth_headers, timeout=10.0) as lp_sse:
                            async for ln in lp_sse.aiter_lines():
                                st = ln.strip()
                                if st.startswith("event:"):
                                    ev_type = st[6:].strip()
                                elif st.startswith("data:") and ev_type == "complete":
                                    arr = json.loads(st[5:].strip())
                                    if isinstance(arr, list) and arr:
                                        lora_prompt = str(arr[0] or "")
                                    break
            except Exception:
                pass
            if not lora_prompt and lora_name.startswith("Hyper-Realistic Portrait"):
                lora_prompt = (
                    "transform the image into an ultra-realistic photorealistic photograph with strict identity "
                    "preservation, enhance pore-level skin textures, Apply cool-toned soft-box lighting with subtle "
                    "highlights and shadows, and preserve soft natural skin texture."
                )

        call_payload = {
            "data": [
                {"path": remote_path, "orig_name": "input.png", "mime_type": "image/png", "meta": {"_type": "gradio.FileData"}},
                az_snapped,
                el_snapped,
                slider_dist,
                str(req.prefix_text or ""),
                str(req.suffix_text or ""),
                cam_prompt,
                lora_prompt,
                lora_name,
                float(req.lora_weight or 0.9),
                int(req.seed or 0),
                bool(req.randomize_seed),
                float(req.guidance_scale or 1.0),
                int(req.num_inference_steps or 4),
                int(target_h),
                int(target_w),
            ]
        }
        call_resp = await client.post(
            f"{base}/gradio_api/call/infer_camera_edit",
            headers={**auth_headers, "Content-Type": "application/json"},
            json=call_payload,
        )
        call_resp.raise_for_status()
        event_id = str((call_resp.json() or {}).get("event_id") or "")
        if not event_id:
            raise RuntimeError("Missing event_id from HuggingFace Space")

        result_data: list[Any] | None = None
        current_event = ""
        async with client.stream(
            "GET",
            f"{base}/gradio_api/call/infer_camera_edit/{event_id}",
            headers=auth_headers,
        ) as sse:
            sse.raise_for_status()
            async for line in sse.aiter_lines():
                line_s = line.strip()
                if not line_s:
                    continue
                if line_s.startswith("event:"):
                    current_event = line_s[6:].strip()
                elif line_s.startswith("data:"):
                    raw_json = line_s[5:].strip()
                    if current_event == "error":
                        raise RuntimeError(f"HuggingFace Space error: {raw_json}")
                    if current_event == "complete":
                        parsed = json.loads(raw_json)
                        if isinstance(parsed, list):
                            result_data = parsed
                        break

        if not result_data:
            raise RuntimeError("HuggingFace Space stream ended without result")

        img_info = result_data[0] if isinstance(result_data[0], dict) else {}
        used_seed = int(result_data[1]) if len(result_data) > 1 and result_data[1] is not None else int(req.seed or 0)
        full_prompt = str(result_data[2]) if len(result_data) > 2 and result_data[2] else cam_prompt
        img_url = str(img_info.get("url") or "")
        if not img_url and img_info.get("path"):
            img_url = f"{base}/gradio_api/file={img_info['path']}"
        if not img_url:
            raise RuntimeError("Missing output image URL from HuggingFace Space")

        dl_resp = await client.get(img_url, headers=auth_headers)
        dl_resp.raise_for_status()
        out_img = await asyncio.to_thread(Image.open, io.BytesIO(dl_resp.content))
        out_bytes, mime = await asyncio.to_thread(_encode_pil_output, out_img, req.output_format)
        return out_bytes, {
            "seed": used_seed,
            "prompt": full_prompt,
            "cameraPrompt": cam_prompt,
            "width": out_img.width,
            "height": out_img.height,
            "mimeType": mime,
            "engine": "colab_space_relay",
        }


async def run_change_view_generate_bytes(req: ChangeViewGenerateRequest) -> tuple[bytes, dict[str, Any]]:
    raw_bytes = await _load_input_bytes(req)
    mode = str(req.execution_mode or "auto").strip().lower()
    has_gpu, _, _ = _probe_gpu()
    # Whenever this worker runs on CPU (no CUDA GPU), always route to HuggingFace Space API.
    if mode == "space_relay" or not has_gpu:
        return await _infer_via_gradio_space(raw_bytes, req)

    if mode == "auto" and not is_change_view_installed() and _PIPELINE is None:
        return await _infer_via_gradio_space(raw_bytes, req)

    async with _INFER_ASYNC_LOCK:
        return await asyncio.to_thread(_infer_local_colab_sync, raw_bytes, req)


@router.get("/status")
async def change_view_status_endpoint() -> dict[str, Any]:
    return {"ok": True, **get_change_view_status()}


@router.post("/setup")
async def change_view_setup_endpoint(payload: ChangeViewSetupRequest) -> dict[str, Any]:
    st = await asyncio.to_thread(ensure_change_view_installed, payload.preload_weights)
    return {"ok": True, **st}


@router.post("/generate")
async def change_view_generate_endpoint(payload: ChangeViewGenerateRequest) -> Response:
    try:
        blob, meta = await run_change_view_generate_bytes(payload)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("[Change-View] Generation failed")
        raise HTTPException(status_code=500, detail=str(exc))

    return Response(
        content=blob,
        media_type=str(meta.get("mimeType") or "image/png"),
        headers={
            "X-Change-View-Meta": json.dumps(meta, separators=(",", ":")),
            "Content-Length": str(len(blob)),
        },
    )
