from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_PROFILE_LOCK = threading.Lock()
_CACHED_PROFILE: RuntimeProfile | None = None


@dataclass
class GpuDeviceInfo:
    index: int
    name: str
    vram_gb: float
    arch: str  # "ada_lovelace" | "ampere" | "turing" | "volta_pascal" | "unknown"


@dataclass
class RuntimeProfile:
    tier: str  # "gpu_l4_pro" | "gpu_ampere_pro" | "gpu_dual_nvenc" | "gpu_t4" | "cpu_high_core" | "cpu_standard"
    accelerator: str  # "gpu" | "tpu" | "cpu"
    cpu_cores: int = 2
    ram_gb: float = 12.0
    free_disk_gb: float = 50.0
    has_gpu: bool = False
    gpu_count: int = 0
    gpu_name: str = ""
    vram_gb: float = 0.0
    gpus: list[GpuDeviceInfo] = field(default_factory=list)
    has_tpu: bool = False
    tpu_name: str = ""
    ffmpeg_available: bool = True
    ffprobe_available: bool = True
    cuda_hwaccel: bool = False
    scale_cuda: bool = False
    h264_nvenc: bool = False
    hevc_nvenc: bool = False
    av1_nvenc: bool = False
    libx264: bool = True
    libx265: bool = True
    libvpx_vp9: bool = True
    libsvtav1: bool = False

    @property
    def has_nvenc(self) -> bool:
        return bool(self.h264_nvenc or self.hevc_nvenc or self.av1_nvenc)

    @property
    def recommended_download_concurrency(self) -> int:
        if self.tier in ("gpu_l4_pro", "gpu_ampere_pro", "cpu_high_core"):
            return 6
        if self.tier in ("gpu_dual_nvenc", "gpu_t4"):
            return 4
        return 3

    @property
    def recommended_chunk_workers(self) -> int:
        if self.tier == "gpu_dual_nvenc" and self.gpu_count >= 2:
            return min(self.gpu_count, 4)
        if self.tier == "cpu_high_core" and not self.has_nvenc:
            return max(2, min(6, self.cpu_cores // 4))
        return 1

    @property
    def summary_label(self) -> str:
        if self.has_nvenc:
            gpu_prefix = f"{self.gpu_count}x {self.gpu_name}" if self.gpu_count > 1 else (self.gpu_name or "NVIDIA GPU")
            codecs = [c for c, ok in (("H264", self.h264_nvenc), ("HEVC", self.hevc_nvenc), ("AV1", self.av1_nvenc)) if ok]
            return f"{gpu_prefix} ({self.vram_gb:.0f}GB VRAM • NVENC {'/'.join(codecs)})"
        if self.tier == "cpu_high_core":
            tpu_tag = f" + {self.tpu_name}" if self.has_tpu and self.tpu_name else ""
            return f"High-Core CPU ({self.cpu_cores} vCPUs • {self.ram_gb:.0f}GB RAM{tpu_tag} • Parallel Chunk Mode)"
        return f"Standard CPU ({self.cpu_cores} vCPUs • {self.ram_gb:.0f}GB RAM • Fast Preset)"

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "accelerator": self.accelerator,
            "summaryLabel": self.summary_label,
            "cpuCores": self.cpu_cores,
            "ramGb": round(self.ram_gb, 1),
            "freeDiskGb": round(self.free_disk_gb, 1),
            "hasGpu": self.has_gpu,
            "gpuCount": self.gpu_count,
            "gpuName": self.gpu_name,
            "vramGb": round(self.vram_gb, 1),
            "hasTpu": self.has_tpu,
            "tpuName": self.tpu_name,
            "ffmpegAvailable": self.ffmpeg_available,
            "cudaHwaccel": self.cuda_hwaccel,
            "scaleCuda": self.scale_cuda,
            "nvenc": {
                "any": self.has_nvenc,
                "h264": self.h264_nvenc,
                "hevc": self.hevc_nvenc,
                "av1": self.av1_nvenc,
            },
            "recommendedDownloadConcurrency": self.recommended_download_concurrency,
            "recommendedChunkWorkers": self.recommended_chunk_workers,
        }


def _classify_gpu_arch(name: str) -> str:
    low = (name or "").lower()
    if any(k in low for k in ("l4", "l40", "rtx 40", "ada", "rtx 50")):
        return "ada_lovelace"
    if any(k in low for k in ("a100", "a10", "a30", "a40", "rtx 30", "h100", "h200")):
        return "ampere"
    if any(k in low for k in ("t4", "rtx 20", "quadro rtx", "gtx 16")):
        return "turing"
    if any(k in low for k in ("p100", "v100", "p4", "k80")):
        return "volta_pascal"
    return "unknown"


def _detect_ram_gb() -> float:
    if Path("/proc/meminfo").is_file():
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("MemTotal:"):
                    kb = float(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 1)
        except Exception:
            pass
    if sys.platform == "win32":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024.0 ** 3), 1)
        except Exception:
            pass
    return 12.7


def _detect_free_disk_gb(target_dir: Path | None = None) -> float:
    probe_path = target_dir or Path.cwd()
    try:
        return round(shutil.disk_usage(probe_path).free / (1024.0 ** 3), 1)
    except Exception:
        return 50.0


def _detect_gpus() -> list[GpuDeviceInfo]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return []
    if not out:
        return []
    devices: list[GpuDeviceInfo] = []
    for raw_line in out.splitlines():
        parts = [p.strip() for p in raw_line.split(",")]
        if len(parts) < 2:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            idx = len(devices)
        name = parts[1]
        try:
            vram_gb = round(float(parts[2]) / 1024.0, 1) if len(parts) > 2 else 0.0
        except ValueError:
            vram_gb = 0.0
        devices.append(GpuDeviceInfo(index=idx, name=name, vram_gb=vram_gb, arch=_classify_gpu_arch(name)))
    return devices


def _detect_tpu() -> tuple[bool, str]:
    import importlib.util

    try:
        from ..utils.ai_upscaler import detect_tpu_hardware
        info = detect_tpu_hardware()
        if info.get("hasTpu"):
            return True, str(info.get("tpuName") or "Google Cloud TPU")
    except Exception:
        pass
    for env_key in ("COLAB_TPU_ADDR", "TPU_NAME", "TPU_ACCELERATOR_TYPE", "KAGGLE_TPU_NAME"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return True, f"TPU ({val[:32]})"
    if Path("/dev").is_dir() and any(Path("/dev").glob("accel*")):
        return True, "Cloud TPU VM"
    if importlib.util.find_spec("libtpu") is not None:
        return True, "Cloud TPU VM"
    return False, ""


def _smoke_test_encoder(encoder_name: str) -> bool:
    if not shutil.which("ffmpeg"):
        return False
    try:
        res = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=128x128:d=0.05",
                "-frames:v",
                "1",
                "-c:v",
                encoder_name,
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            timeout=8,
        )
        return res.returncode == 0
    except Exception:
        return False


def _probe_ffmpeg_features(has_nvidia_gpu: bool) -> dict[str, bool]:
    ffmpeg_ok = shutil.which("ffmpeg") is not None
    ffprobe_ok = shutil.which("ffprobe") is not None
    result = {
        "ffmpeg_available": ffmpeg_ok,
        "ffprobe_available": ffprobe_ok,
        "cuda_hwaccel": False,
        "scale_cuda": False,
        "h264_nvenc": False,
        "hevc_nvenc": False,
        "av1_nvenc": False,
        "libx264": ffmpeg_ok,
        "libx265": False,
        "libvpx_vp9": False,
        "libsvtav1": False,
    }
    if not ffmpeg_ok:
        return result

    encoders_text = ""
    try:
        enc_res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=6,
        )
        encoders_text = enc_res.stdout or ""
    except Exception:
        pass

    result["libx264"] = "libx264" in encoders_text or ffmpeg_ok
    result["libx265"] = "libx265" in encoders_text
    result["libvpx_vp9"] = "libvpx-vp9" in encoders_text
    result["libsvtav1"] = "libsvtav1" in encoders_text

    if has_nvidia_gpu:
        try:
            hw_res = subprocess.run(
                ["ffmpeg", "-hide_banner", "-hwaccels"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            result["cuda_hwaccel"] = "cuda" in (hw_res.stdout or "").lower()
        except Exception:
            pass

        try:
            flt_res = subprocess.run(
                ["ffmpeg", "-hide_banner", "-filters"],
                capture_output=True,
                text=True,
                timeout=6,
            )
            result["scale_cuda"] = "scale_cuda" in (flt_res.stdout or "")
        except Exception:
            pass

        if "h264_nvenc" in encoders_text:
            result["h264_nvenc"] = _smoke_test_encoder("h264_nvenc")
        if "hevc_nvenc" in encoders_text and result["h264_nvenc"]:
            result["hevc_nvenc"] = _smoke_test_encoder("hevc_nvenc")
        elif "hevc_nvenc" in encoders_text:
            result["hevc_nvenc"] = _smoke_test_encoder("hevc_nvenc")
        if "av1_nvenc" in encoders_text:
            result["av1_nvenc"] = _smoke_test_encoder("av1_nvenc")

    return result


def compute_runtime_tier(
    *,
    cpu_cores: int,
    gpus: list[GpuDeviceInfo],
    h264_nvenc: bool,
    hevc_nvenc: bool,
    av1_nvenc: bool,
) -> str:
    has_nvenc = bool(h264_nvenc or hevc_nvenc or av1_nvenc)
    if has_nvenc and gpus:
        primary_arch = gpus[0].arch
        if len(gpus) >= 2:
            return "gpu_dual_nvenc"
        if primary_arch == "ada_lovelace" or av1_nvenc:
            return "gpu_l4_pro"
        if primary_arch == "ampere" or gpus[0].vram_gb >= 22.0:
            return "gpu_ampere_pro"
        return "gpu_t4"
    if cpu_cores >= 8:
        return "cpu_high_core"
    return "cpu_standard"


def probe_video_runtime(force_refresh: bool = False, disk_path: Path | None = None) -> RuntimeProfile:
    global _CACHED_PROFILE
    with _PROFILE_LOCK:
        if _CACHED_PROFILE is not None and not force_refresh:
            if disk_path is not None:
                _CACHED_PROFILE.free_disk_gb = _detect_free_disk_gb(disk_path)
            return _CACHED_PROFILE

        cpu_cores = max(1, int(os.cpu_count() or 2))
        ram_gb = _detect_ram_gb()
        free_disk_gb = _detect_free_disk_gb(disk_path)
        gpus = _detect_gpus()
        has_gpu = len(gpus) > 0
        has_tpu, tpu_name = (False, "") if has_gpu else _detect_tpu()
        ff = _probe_ffmpeg_features(has_gpu)

        tier = compute_runtime_tier(
            cpu_cores=cpu_cores,
            gpus=gpus,
            h264_nvenc=ff["h264_nvenc"],
            hevc_nvenc=ff["hevc_nvenc"],
            av1_nvenc=ff["av1_nvenc"],
        )
        accelerator = "gpu" if has_gpu else ("tpu" if has_tpu else "cpu")

        profile = RuntimeProfile(
            tier=tier,
            accelerator=accelerator,
            cpu_cores=cpu_cores,
            ram_gb=ram_gb,
            free_disk_gb=free_disk_gb,
            has_gpu=has_gpu,
            gpu_count=len(gpus),
            gpu_name=gpus[0].name if gpus else "",
            vram_gb=sum(g.vram_gb for g in gpus) if len(gpus) > 1 else (gpus[0].vram_gb if gpus else 0.0),
            gpus=gpus,
            has_tpu=has_tpu,
            tpu_name=tpu_name,
            ffmpeg_available=ff["ffmpeg_available"],
            ffprobe_available=ff["ffprobe_available"],
            cuda_hwaccel=ff["cuda_hwaccel"],
            scale_cuda=ff["scale_cuda"],
            h264_nvenc=ff["h264_nvenc"],
            hevc_nvenc=ff["hevc_nvenc"],
            av1_nvenc=ff["av1_nvenc"],
            libx264=ff["libx264"],
            libx265=ff["libx265"],
            libvpx_vp9=ff["libvpx_vp9"],
            libsvtav1=ff["libsvtav1"],
        )
        _CACHED_PROFILE = profile
        return profile
