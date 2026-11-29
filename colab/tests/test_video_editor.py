from __future__ import annotations

import asyncio
import base64
import shutil
import subprocess
from pathlib import Path

import pytest

from colab.src.jobs.progress import JobState
from colab.src.video_editor.ffmpeg_graph import (
    build_ffmpeg_render_args,
    build_stream_copy_plan,
    select_render_strategy,
    slice_edit_spec_window,
)
from colab.src.video_editor.job_runner import is_video_edit_payload, run_video_edit_job, validate_edited_video
from colab.src.video_editor.runtime_profiler import GpuDeviceInfo, RuntimeProfile, compute_runtime_tier


def _make_1x1_png_data_url() -> str:
    # Minimal valid 1x1 transparent PNG
    raw = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAAC0lEQVR4nGNgAAIAAAUAAXpeqz8AAAAASUVORK5CYII="
    )
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def test_runtime_tier_classification_across_colab_environments() -> None:
    # 1. Free Colab 2-core CPU
    assert compute_runtime_tier(cpu_cores=2, gpus=[], h264_nvenc=False, hevc_nvenc=False, av1_nvenc=False) == "cpu_standard"

    # 2. Colab TPU VM / High-CPU (44 vCPUs, no NVIDIA GPU)
    assert compute_runtime_tier(cpu_cores=44, gpus=[], h264_nvenc=False, hevc_nvenc=False, av1_nvenc=False) == "cpu_high_core"

    # 3. Free Colab Tesla T4 GPU
    t4 = GpuDeviceInfo(index=0, name="Tesla T4", vram_gb=15.0, arch="turing")
    assert compute_runtime_tier(cpu_cores=2, gpus=[t4], h264_nvenc=True, hevc_nvenc=True, av1_nvenc=False) == "gpu_t4"

    # 4. Kaggle 2x Tesla T4 Dual-GPU
    t4_2 = GpuDeviceInfo(index=1, name="Tesla T4", vram_gb=15.0, arch="turing")
    assert compute_runtime_tier(cpu_cores=4, gpus=[t4, t4_2], h264_nvenc=True, hevc_nvenc=True, av1_nvenc=False) == "gpu_dual_nvenc"

    # 5. Colab Pro NVIDIA L4 (Ada Lovelace with AV1 NVENC)
    l4 = GpuDeviceInfo(index=0, name="NVIDIA L4", vram_gb=22.5, arch="ada_lovelace")
    assert compute_runtime_tier(cpu_cores=12, gpus=[l4], h264_nvenc=True, hevc_nvenc=True, av1_nvenc=True) == "gpu_l4_pro"

    # 6. Colab Pro NVIDIA A100
    a100 = GpuDeviceInfo(index=0, name="NVIDIA A100-SXM4-40GB", vram_gb=40.0, arch="ampere")
    assert compute_runtime_tier(cpu_cores=12, gpus=[a100], h264_nvenc=True, hevc_nvenc=True, av1_nvenc=False) == "gpu_ampere_pro"


def test_ffmpeg_command_adaptation_for_cpu_t4_and_l4(tmp_path: Path) -> None:
    dummy_vid = tmp_path / "clip.mp4"
    dummy_vid.write_bytes(b"00")
    assets = {"a1": dummy_vid}
    spec = {
        "canvas": {"width": 1920, "height": 1080, "fps": 30, "exportDurationMs": 8000},
        "output": {"format": "mp4", "quality": 21, "videoCodec": "av1", "videoBitrate": "8M"},
        "visualClips": [
            {
                "id": "c1",
                "assetId": "a1",
                "mediaType": "video",
                "layerOrder": 1,
                "startTime": 0,
                "duration": 8000,
                "inPoint": 1000,
                "speed": 1.25,
                "hasAudio": True,
                "colorCorrection": {"brightness": 0.05, "contrast": 1.1, "saturation": 1.0},
            }
        ],
        "audioClips": [],
    }

    # Case A: Free 2-vCPU Colab -> superfast preset, bicubic scaler, filter thread cap
    cpu_2c = RuntimeProfile(tier="cpu_standard", accelerator="cpu", cpu_cores=2, ram_gb=12.7)
    cmd_cpu = build_ffmpeg_render_args(spec, assets, tmp_path / "out_cpu.mp4", cpu_2c)
    joined_cpu = " ".join(cmd_cpu)
    assert "-c:v libx264" in joined_cpu
    assert "-preset superfast" in joined_cpu
    assert "flags=bicubic" in joined_cpu
    assert "-filter_complex_threads 2" in joined_cpu

    # Case B: Tesla T4 GPU -> CUDA hwaccel + h264_nvenc (since T4 has no av1_nvenc) + p4 preset
    t4_rt = RuntimeProfile(
        tier="gpu_t4",
        accelerator="gpu",
        cpu_cores=2,
        has_gpu=True,
        gpu_count=1,
        gpu_name="Tesla T4",
        vram_gb=15.0,
        cuda_hwaccel=True,
        h264_nvenc=True,
        hevc_nvenc=True,
        av1_nvenc=False,
    )
    cmd_t4 = build_ffmpeg_render_args(spec, assets, tmp_path / "out_t4.mp4", t4_rt)
    joined_t4 = " ".join(cmd_t4)
    assert "-hwaccel cuda" in joined_t4
    assert "-c:v h264_nvenc" in joined_t4
    assert "-preset p4" in joined_t4
    assert "-spatial-aq 1" in joined_t4

    # Case C: NVIDIA L4 GPU -> unlocks hardware av1_nvenc + p5 + multipass fullres
    l4_rt = RuntimeProfile(
        tier="gpu_l4_pro",
        accelerator="gpu",
        cpu_cores=12,
        has_gpu=True,
        gpu_count=1,
        gpu_name="NVIDIA L4",
        vram_gb=24.0,
        cuda_hwaccel=True,
        h264_nvenc=True,
        hevc_nvenc=True,
        av1_nvenc=True,
    )
    cmd_l4 = build_ffmpeg_render_args(spec, assets, tmp_path / "out_l4.mp4", l4_rt)
    joined_l4 = " ".join(cmd_l4)
    assert "-c:v av1_nvenc" in joined_l4
    assert "-preset p5" in joined_l4
    assert "-multipass fullres" in joined_l4


def test_strategy_selection_and_window_slicing() -> None:
    spec = {
        "canvas": {"width": 1920, "height": 1080, "fps": 30, "exportDurationMs": 30000},
        "output": {"format": "mp4", "preset": "original", "outputScale": 100, "renderMode": "auto"},
        "visualClips": [
            {"id": "c1", "assetId": "a1", "mediaType": "video", "startTime": 0, "duration": 15000, "inPoint": 2000, "speed": 1.0, "fadeInMs": 500, "fadeOutMs": 500},
            {"id": "c2", "assetId": "a2", "mediaType": "video", "startTime": 15000, "duration": 15000, "inPoint": 0, "speed": 1.0},
        ],
        "audioClips": [],
    }
    matching_probes = {
        "a1": {"streams": [{"codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080, "pix_fmt": "yuv420p"}]},
        "a2": {"streams": [{"codec_type": "video", "codec_name": "h264", "width": 1920, "height": 1080, "pix_fmt": "yuv420p"}]},
    }
    rt_cpu = RuntimeProfile(tier="cpu_standard", accelerator="cpu", cpu_cores=2)

    # Because c1 has fadeInMs/fadeOutMs, auto strategy must NOT stream-copy
    assert select_render_strategy(spec, rt_cpu, matching_probes) == "sequential_concat"

    # Without visual modifications and matching probes, auto strategy chooses lossless stream_copy
    spec_clean = {
        **spec,
        "visualClips": [
            {"id": "c1", "assetId": "a1", "mediaType": "video", "startTime": 0, "duration": 15000, "inPoint": 2000, "speed": 1.0},
            {"id": "c2", "assetId": "a2", "mediaType": "video", "startTime": 15000, "duration": 15000, "inPoint": 0, "speed": 1.0},
        ],
    }
    assert select_render_strategy(spec_clean, rt_cpu, matching_probes) == "stream_copy"

    # On High-Core CPU VM (32 vCPUs) with fades, strategy selects parallel_chunked!
    rt_high_cpu = RuntimeProfile(tier="cpu_high_core", accelerator="tpu", cpu_cores=32, has_tpu=True)
    assert select_render_strategy(spec, rt_high_cpu, matching_probes) == "parallel_chunked"

    # Verify window slicing math for chunk [10_000, 20_000]
    sub = slice_edit_spec_window(spec, 10000, 20000)
    assert sub["exportDurationMs"] == 10000
    assert len(sub["visualClips"]) == 2
    assert sub["visualClips"][0]["startTime"] == 0
    assert sub["visualClips"][0]["duration"] == 5000
    assert sub["visualClips"][0]["inPoint"] == 12000  # 2000 + 10000*1.0
    assert sub["visualClips"][0]["fadeInMs"] == 0     # left edge was sliced
    assert sub["visualClips"][0]["fadeOutMs"] == 500  # right edge intact!


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required for end-to-end render test")
def test_end_to_end_colab_video_edit_job_execution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import colab.src.config as colab_cfg
    import colab.src.utils.temp_storage as temp_storage
    import colab.src.video_editor.job_runner as job_runner_mod

    jobs_root = tmp_path / "jobs"
    jobs_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(colab_cfg, "JOBS_DIR", jobs_root)
    monkeypatch.setattr(temp_storage, "JOBS_DIR", jobs_root)
    monkeypatch.setattr(job_runner_mod, "JOBS_DIR", jobs_root)

    # Generate 2 short synthetic MP4 clips with video + audio
    clip1 = tmp_path / "src1.mp4"
    clip2 = tmp_path / "src2.mp4"
    for idx, p in enumerate((clip1, clip2)):
        color = "red" if idx == 0 else "blue"
        freq = 440 if idx == 0 else 660
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", f"color=c={color}:s=320x180:r=24:d=2.0",
                "-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=48000:duration=2.0",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k",
                str(p),
            ],
            check=True,
        )

    inline_clip1 = "data:video/mp4;base64," + base64.b64encode(clip1.read_bytes()).decode("ascii")
    inline_clip2 = "data:video/mp4;base64," + base64.b64encode(clip2.read_bytes()).decode("ascii")
    title_png = _make_1x1_png_data_url()

    payload = {
        "mode": "video_edit",
        "outputName": "highlight_edited.mp4",
        "source": {"provider": "links", "items": []},
        "target": {"provider": "local", "folder": {"id": ""}},
        "options": {"cleanupAfterFinish": True, "download_to_pc": True},
        "editSpec": {
            "canvas": {"width": 320, "height": 180, "fps": 24, "sampleRate": 48000, "exportDurationMs": 2500},
            "output": {
                "filename": "highlight_edited.mp4",
                "format": "mp4",
                "width": 320,
                "height": 180,
                "fps": 24,
                "quality": 24,
                "renderMode": "full_render",
                "runtimePreference": "cpu_only",
            },
            "inlineAssets": [
                {"id": "v1", "name": "src1.mp4", "ext": "mp4", "dataUrl": inline_clip1},
                {"id": "v2", "name": "src2.mp4", "ext": "mp4", "dataUrl": inline_clip2},
                {"id": "t1", "name": "title.png", "ext": "png", "dataUrl": title_png},
            ],
            "visualClips": [
                {"id": "c1", "assetId": "v1", "mediaType": "video", "layerOrder": 1, "startTime": 0, "duration": 1200, "inPoint": 300, "speed": 1.0, "hasAudio": True},
                {"id": "c2", "assetId": "v2", "mediaType": "video", "layerOrder": 1, "startTime": 1200, "duration": 1300, "inPoint": 200, "speed": 1.0, "hasAudio": True},
                {"id": "c3", "assetId": "t1", "mediaType": "textPng", "layerOrder": 200, "startTime": 200, "duration": 1500, "inPoint": 0, "speed": 1.0, "fadeInMs": 200, "fadeOutMs": 200},
            ],
            "audioClips": [],
        },
    }

    assert is_video_edit_payload(payload)
    job = JobState(job_id="test_edit_job_1", payload=payload)
    asyncio.run(run_video_edit_job(job))

    assert job.status == "completed", f"Job failed: {job.error} / logs={job.logs}"
    staged_out = jobs_root / "test_edit_job_1" / "exports" / "highlight_edited.mp4"
    assert staged_out.is_file()
    ok, reason = validate_edited_video(staged_out, 2.5, "mp4")
    assert ok, reason


def test_source_fps_ceiling_clamp_allows_downsample_but_blocks_upsample(tmp_path: Path) -> None:
    dummy_vid = tmp_path / "src24.mp4"
    dummy_vid.write_bytes(b"0000")
    cpu_rt = RuntimeProfile(tier="cpu_standard", accelerator="cpu", cpu_cores=2, ram_gb=12.7)

    # 1. Requesting 60 FPS on a 24 FPS source clip must clamp down to 24 FPS
    spec_over = {
        "canvas": {"width": 1280, "height": 720, "fps": 60, "exportDurationMs": 2000},
        "output": {"format": "mp4", "width": 1280, "height": 720, "fps": 60, "quality": 23},
        "visualClips": [
            {
                "id": "c1",
                "assetId": "a1",
                "mediaType": "video",
                "startTime": 0,
                "duration": 2000,
                "inPoint": 0,
                "speed": 1.0,
                "sourceFps": 24,
            }
        ],
        "audioClips": [],
    }
    args_over = build_ffmpeg_render_args(spec_over, {"a1": dummy_vid}, tmp_path / "out1.mp4", cpu_rt)
    joined_over = " ".join(args_over)
    assert "fps=24" in joined_over
    assert "fps=60" not in joined_over

    # 2. Requesting 15 FPS (lowering below 24 FPS source) must be honored
    spec_lower = {
        **spec_over,
        "canvas": {"width": 1280, "height": 720, "fps": 15, "exportDurationMs": 2000},
        "output": {"format": "mp4", "width": 1280, "height": 720, "fps": 15, "quality": 23},
    }
    args_lower = build_ffmpeg_render_args(spec_lower, {"a1": dummy_vid}, tmp_path / "out2.mp4", cpu_rt)
    assert "fps=15" in " ".join(args_lower)
