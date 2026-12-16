from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

COLAB_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = COLAB_ROOT.parent
if str(COLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(COLAB_ROOT))


def _colab_js_paths() -> list[Path]:
    base = REPO_ROOT / "frontend" / "static" / "js"
    colab_dir = base / "features" / "colab"
    paths = [base / "colab_transfer.js"]
    if colab_dir.exists():
        paths.extend(sorted(colab_dir.glob("*.js")))
    return paths


def _read_colab_js() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in _colab_js_paths())


def _read_colab_css() -> str:
    colab_css_dir = REPO_ROOT / "frontend" / "static" / "css" / "colab"
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted(colab_css_dir.glob("*.css")))

from src.jobs.progress import JobCancelled, JobState
from src.jobs.transfer_job import run_transfer
from src.providers import PROVIDERS, drive as drive_mod
from src.providers.drive import DriveProvider
from src.providers.pikpak import PikPakProvider
from src.providers.terabox import TeraBoxProvider
from src.utils import ai_upscaler, image_optimizer, media_converter
from src.utils.image_optimizer import is_image_already_optimized, optimize_directory


class DummyJob:
    def __init__(self) -> None:
        self.logs: list[str] = []
        self.current_file: str = ""
        self.progress = SimpleNamespace(optimize=0.0)
        self.updated_at: float = 0.0

    def set(self, **kwargs) -> None:
        if "current_file" in kwargs:
            self.current_file = str(kwargs["current_file"])
        self.updated_at += 1.0

    def log(self, message: str) -> None:
        self.logs.append(str(message))


# ============================================================================
# 1. Naming, Auto-Model Heuristics, Target Dimensions, & Skip Thresholds
# ============================================================================

def test_upscaled_naming_and_suffix_detection():
    assert ai_upscaler.build_upscaled_video_name("movie.mp4") == "movie-upscaled.mp4"
    assert ai_upscaler.build_upscaled_video_name("action_clip.mkv") == "action_clip-upscaled.mp4"
    assert ai_upscaler.build_upscaled_video_name("already-upscaled.mp4") == "already-upscaled.mp4"
    assert ai_upscaler.build_upscaled_video_name("MOVIE-UPSCALED.MKV") == "MOVIE-UPSCALED.mp4"

    # Never include model name or resolution in video filename
    name = ai_upscaler.build_upscaled_video_name("episode_01.avi")
    assert name == "episode_01-upscaled.mp4"
    assert "1080p" not in name
    assert "SPAN" not in name

    assert ai_upscaler.is_upscaled_filename("movie-upscaled.mp4") is True
    assert ai_upscaler.is_upscaled_filename("/folder/CLIP-UPSCALED.mkv") is True
    assert ai_upscaler.is_upscaled_filename("movie.mp4") is False
    assert ai_upscaler.is_upscaled_filename("upscaled_intro.mp4") is False


def test_choose_auto_model_heuristics():
    # 1. Very low-res 360p -> 1080p (scale_needed = 3.0 >= 2.6) on T4 & >1500 frames -> realesr-general-x4v3
    key, dn, reason = ai_upscaler.choose_auto_model(640, 360, "1080p", 3000, 0.08, "Tesla T4", 0.4)
    assert key == "realesr-general-x4v3"
    assert dn == 0.35
    assert "4x" in reason

    # 2. Still image (est_frames=1) at >=2.6x -> 4xNomos8kSC; clean video -> realesr-general-x4v3;
    #    blurry / Fake-HD restored video -> 4xNomosUni_span_multijpg (SPAN 4x Joint Restoration, ~42 FPS, no Swin shimmer)
    key_img, _, _ = ai_upscaler.choose_auto_model(640, 360, "1080p", 1, 0.08, "Tesla T4", 0.4)
    assert key_img == "4xNomos8kSC"
    key_a100_vid, _, _ = ai_upscaler.choose_auto_model(640, 360, "1080p", 500, 0.08, "NVIDIA A100", 0.4)
    assert key_a100_vid == "realesr-general-x4v3"
    key_t4_short, _, _ = ai_upscaler.choose_auto_model(
        640, 360, "1080p", 436, 0.08, "Tesla T4", 0.4, is_restoration=True
    )
    assert key_t4_short == "4xNomosUni_span_multijpg"

    # 3. Very long video (>90000 frames on T4) -> 2xNomosUni_compact_otf_medium
    key_long, _, _ = ai_upscaler.choose_auto_model(1280, 720, "1080p", 95000, 0.09, "Tesla T4", 0.4)
    assert key_long == "2xNomosUni_compact_otf_medium"

    # 4. Heavily compressed low-BPP (<0.075) -> 2xNomosUni_span_multijpg_ldl
    key_low_bpp, _, _ = ai_upscaler.choose_auto_model(1280, 720, "1080p", 3000, 0.04, "Tesla T4", 0.4)
    assert key_low_bpp == "2xNomosUni_span_multijpg_ldl"

    # 5. Standard live action 720p -> 1080p -> 2xLiveActionV1_SPAN
    key_std, _, _ = ai_upscaler.choose_auto_model(1280, 720, "1080p", 3000, 0.09, "Tesla T4", 0.4)
    assert key_std == "2xLiveActionV1_SPAN"


def test_compute_target_dims_and_target_skip_check():
    # Landscape 16:9
    assert ai_upscaler.compute_target_dims(640, 360, 2, "720p") == (1280, 720)
    assert ai_upscaler.compute_target_dims(1280, 720, 2, "1080p") == (1920, 1080)
    assert ai_upscaler.compute_target_dims(640, 360, 4, "Native Model Scale (2x/4x)") == (2560, 1440)

    # Portrait 9:16
    assert ai_upscaler.compute_target_dims(360, 640, 2, "720p") == (720, 1280)
    assert ai_upscaler.compute_target_dims(720, 1280, 2, "1080p") == (1080, 1920)

    # Even dimensions guaranteed on odd ratios
    out_w, out_h = ai_upscaler.compute_target_dims(641, 361, 2, "1080p")
    assert out_w % 2 == 0 and out_h % 2 == 0

    # Target skip checks: skip if short side >= target_resolution
    assert ai_upscaler.is_already_at_or_above_target(1920, 1080, "1080p") is True
    assert ai_upscaler.is_already_at_or_above_target(2560, 1440, "1080p") is True
    assert ai_upscaler.is_already_at_or_above_target(1080, 1920, "1080p") is True
    assert ai_upscaler.is_already_at_or_above_target(1280, 720, "720p") is True
    assert ai_upscaler.is_already_at_or_above_target(1280, 720, "1080p") is False
    assert ai_upscaler.is_already_at_or_above_target(1920, 1080, "Native Model Scale (2x/4x)") is False


# ============================================================================
# 2. Metadata Tagging & Upscale Engine Execution (Images + Videos)
# ============================================================================

def _install_dummy_2x_spandrel_loader(monkeypatch):
    import torch

    class Dummy2xNet(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

    def fake_load_spandrel_model(model_key, device, use_fp16, denoise_strength, log_fn=None):
        net = Dummy2xNet().to(device).eval()
        if use_fp16 and device.type == "cuda":
            net = net.half()
        return net, 2

    monkeypatch.setattr(ai_upscaler, "ensure_upscale_dependencies", lambda log_fn=None: None)
    monkeypatch.setattr(ai_upscaler, "load_spandrel_model", fake_load_spandrel_model)


def test_image_upscale_rgb_rgba_tag_and_target_skip(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    _install_dummy_2x_spandrel_loader(monkeypatch)

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()

    # 1. Small RGB JPEG (320x180 -> 1280x720 for 720p target)
    rgb_path = in_dir / "photo_small.jpg"
    Image.new("RGB", (320, 180), color=(40, 120, 200)).save(rgb_path, "JPEG", quality=90)

    # 2. Small RGBA PNG with transparency (200x200 -> 720x720 for 720p target)
    rgba_path = in_dir / "badge_alpha.png"
    Image.new("RGBA", (200, 200), color=(255, 80, 40, 128)).save(rgba_path, "PNG")

    # 3. Already >= 720p image (1600x900) -> MUST be skipped!
    big_path = in_dir / "already_hd.jpg"
    Image.new("RGB", (1600, 900), color=(10, 20, 30)).save(big_path, "JPEG", quality=90)

    job = DummyJob()
    opts = {
        "optimize_image": True,
        "upscale": True,
        "target_resolution": "720p",
        "model_preset": "auto (Tự động chọn tối ưu)",
        "allow_cpu_upscale": True,
        "clean_temp_and_cache": False,
    }
    results = optimize_directory(in_dir, out_dir, opts, job)
    by_src = {r["source_name"]: r for r in results}

    assert by_src["photo_small.jpg"]["status"] == "Success (Upscaled)"
    assert by_src["badge_alpha.png"]["status"] == "Success (Upscaled)"
    assert by_src["already_hd.jpg"]["status"].startswith("Skipped")
    assert not (out_dir / "already_hd.jpg").exists()

    out_rgb = out_dir / "photo_small.jpg"
    out_rgba = out_dir / "badge_alpha.png"
    assert out_rgb.is_file()
    assert out_rgba.is_file()

    with Image.open(out_rgb) as im_rgb:
        assert im_rgb.size == (1280, 720)
    with Image.open(out_rgba) as im_rgba:
        assert im_rgba.size == (720, 720)
        assert im_rgba.mode == "RGBA"

    # Both outputs carry VaultBox_Optimized metadata tag
    assert is_image_already_optimized(out_rgb) is True
    assert is_image_already_optimized(out_rgba) is True

    # Re-running upscale on the tagged output skips it automatically even if renamed!
    rerun_in = tmp_path / "rerun_in"
    rerun_out = tmp_path / "rerun_out"
    rerun_in.mkdir()
    rerun_out.mkdir()
    renamed_tagged = rerun_in / "renamed_plain_photo.jpg"
    shutil.copy2(out_rgb, renamed_tagged)
    # Resize header? No, keep metadata intact on smaller 320x180 tagged image to test metadata skip specifically:
    tiny_tagged = rerun_in / "tiny_tagged.png"
    Image.new("RGB", (160, 120), color=(1, 2, 3)).save(tiny_tagged, "PNG")
    image_optimizer.embed_optimization_metadata(tiny_tagged)

    rerun_results = optimize_directory(rerun_in, rerun_out, opts, DummyJob())
    for r in rerun_results:
        assert r["status"].startswith("Skipped")
    assert not any(rerun_out.rglob("*"))


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="ffmpeg and ffprobe required for synthetic video upscale test",
)
def test_video_upscale_suffix_metadata_tag_skip_and_cancel(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    _install_dummy_2x_spandrel_loader(monkeypatch)

    in_dir = tmp_path / "vid_in"
    out_dir = tmp_path / "vid_out"
    in_dir.mkdir()
    out_dir.mkdir()

    # Create tiny 320x180 6-frame MP4 with AAC audio
    low_vid = in_dir / "clip.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=320x180:rate=12:duration=0.5",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(low_vid),
        ],
        check=True,
    )

    # Create already-720p video -> MUST be skipped when target_resolution == "720p"
    hd_vid = in_dir / "already720.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=blue:size=1280x720:rate=10:duration=0.3",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(hd_vid),
        ],
        check=True,
    )

    job = DummyJob()
    opts = {
        "optimize_image": True,
        "upscale": True,
        "target_resolution": "720p",
        "encoder_choice": "libx264 (CPU)",
        "size_profile": "Tiết kiệm dung lượng (Nhẹ nhất)",
        "torch_compile_mode": "off (Tắt)",
        "batch_size": 2,
        "allow_cpu_upscale": True,
        "clean_temp_and_cache": False,
    }
    results = optimize_directory(in_dir, out_dir, opts, job)
    by_src = {r["source_name"]: r for r in results}

    # 1. Output filename uses ONLY -upscaled.mp4
    assert by_src["clip.mp4"]["status"] == "Success (Upscaled)"
    assert by_src["clip.mp4"]["name"] == "clip-upscaled.mp4"
    upscaled_mp4 = out_dir / "clip-upscaled.mp4"
    assert upscaled_mp4.is_file()
    assert job.progress.optimize == 100

    # 2. Verify output dimensions == 1280x720 & audio preserved & VaultBox_Optimized:true tag embedded
    meta = ai_upscaler.probe_video(upscaled_mp4)
    assert (meta["width"], meta["height"]) == (1280, 720)
    assert meta["has_audio"] is True
    assert ai_upscaler.is_video_already_optimized(upscaled_mp4) is True

    # 3. Already >= 720p video was skipped without producing output
    assert by_src["already720.mp4"]["status"].startswith("Skipped")
    assert not (out_dir / "already720-upscaled.mp4").exists()

    # 4. Even if clip-upscaled.mp4 is renamed to plain.mp4 (and target set to 1080p),
    # VaultBox_Optimized:true tag causes automatic skip on next run!
    rerun_in = tmp_path / "vid_rerun_in"
    rerun_out = tmp_path / "vid_rerun_out"
    rerun_in.mkdir()
    rerun_out.mkdir()
    renamed_vid = rerun_in / "plain_without_suffix.mp4"
    shutil.copy2(upscaled_mp4, renamed_vid)

    opts_1080 = {**opts, "target_resolution": "1080p"}
    rerun_res = optimize_directory(rerun_in, rerun_out, opts_1080, DummyJob())
    assert len(rerun_res) == 1
    assert rerun_res[0]["status"] == "Skipped (Already optimized)"
    assert not any(rerun_out.rglob("*"))

    # 5. Downscale mode ALWAYS skips both -upscaled filename AND VaultBox_Optimized tagged video
    down_in = tmp_path / "down_in"
    down_out = tmp_path / "down_out"
    down_in.mkdir()
    down_out.mkdir()
    shutil.copy2(upscaled_mp4, down_in / "plain_tagged.mp4")
    shutil.copy2(low_vid, down_in / "untouched-upscaled.mp4")
    down_res = optimize_directory(down_in, down_out, {"optimize_image": True, "upscale": False}, DummyJob())
    assert all(r["status"] == "Skipped (Upscaled video)" for r in down_res)
    assert not any(down_out.rglob("*"))

    # 6. Instant cancellation cleans up temporary files
    cancel_in = tmp_path / "cancel_in"
    cancel_out = tmp_path / "cancel_out"
    cancel_in.mkdir()
    cancel_out.mkdir()
    shutil.copy2(low_vid, cancel_in / "cancel_me.mp4")
    calls = {"n": 0}

    def cancel_soon():
        calls["n"] += 1
        if calls["n"] >= 3:
            raise JobCancelled()

    with pytest.raises(JobCancelled):
        optimize_directory(cancel_in, cancel_out, opts, DummyJob(), cancel_check=cancel_soon)
    assert not list(cancel_out.rglob("*.tmp.mp4"))


# ============================================================================
# 3. Cloud Provider Overwrite (with -upscaled suffix) & Upload As New & Skip
# ============================================================================

def test_terabox_replace_file_renames_to_upscaled_and_deletes_old(tmp_path, monkeypatch):
    provider = TeraBoxProvider()
    local_upscaled = tmp_path / "movie-upscaled.mp4"
    local_upscaled.write_bytes(b"upscaled-video-bytes")

    uploaded_calls = []
    deleted_calls = []

    async def fake_upload_file(credentials, local_path, target_folder, progress):
        uploaded_calls.append((local_path.name, dict(target_folder), progress.payload.get("options", {}).get("replace")))
        return {"ok": True}

    async def fake_delete_file(credentials, file_ref):
        deleted_calls.append(dict(file_ref))
        return {"ok": True}

    monkeypatch.setattr(provider, "upload_file", fake_upload_file)
    monkeypatch.setattr(provider, "delete_file", fake_delete_file)

    job = JobState("tb-up-replace", {"options": {}})
    res = asyncio.run(
        provider.replace_file(
            {"ndus": "tok"},
            local_upscaled,
            {"path": "/movies/movie.mkv", "name": "movie-upscaled.mp4"},
            job,
        )
    )

    assert res["ok"] is True
    assert res["new_name"] == "movie-upscaled.mp4"
    assert res["renamed"] is True
    assert uploaded_calls == [("movie-upscaled.mp4", {"id": "/movies", "relative_path": "movie-upscaled.mp4"}, True)]
    assert deleted_calls == [{"path": "/movies/movie.mkv"}]


def test_drive_mount_replace_file_writes_upscaled_suffix_and_removes_original(tmp_path, monkeypatch):
    mount_root = tmp_path / "MyDrive"
    videos_dir = mount_root / "Videos"
    videos_dir.mkdir(parents=True)
    orig_file = videos_dir / "sample.mkv"
    orig_file.write_bytes(b"old-mkv")

    local_upscaled = tmp_path / "sample-upscaled.mp4"
    local_upscaled.write_bytes(b"new-upscaled-mp4")

    monkeypatch.setattr(drive_mod, "DRIVE_MOUNT", mount_root)
    provider = DriveProvider()
    job = JobState("drv-mount-replace", {"options": {"replace": True}})

    res = asyncio.run(
        provider.replace_file(
            {"mount": True},
            local_upscaled,
            {"id": "Videos/sample.mkv", "path": "Videos/sample.mkv", "name": "sample-upscaled.mp4"},
            job,
        )
    )

    assert not orig_file.exists()
    assert (videos_dir / "sample-upscaled.mp4").read_bytes() == b"new-upscaled-mp4"
    assert res["name"] == "sample-upscaled.mp4"
    assert res["path"] == "Videos/sample-upscaled.mp4"


def test_run_transfer_upscale_overwrite_and_upload_new_and_all_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("TEMP_DIR", str(tmp_path / "work"))

    class FakeCloudProvider:
        def __init__(self) -> None:
            self.replaced: list[tuple[str, dict]] = []
            self.uploaded: list[tuple[str, dict]] = []
            self.downloaded: list[str] = []

        async def download_file(self, credentials, file_ref, dest_dir, progress):
            name = file_ref["name"]
            self.downloaded.append(name)
            p = dest_dir / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"raw-video")
            progress.add_bytes(9, 9, "download", name)
            return p

        async def upload_file(self, credentials, local_path, target_folder, progress):
            self.uploaded.append((local_path.name, dict(target_folder)))
            progress.add_bytes(local_path.stat().st_size, local_path.stat().st_size, "upload", local_path.name)
            return {"id": f"new-{local_path.name}", "name": local_path.name}

        async def replace_file(self, credentials, local_path, source_ref, progress):
            self.replaced.append((local_path.name, dict(source_ref)))
            progress.add_bytes(local_path.stat().st_size, local_path.stat().st_size, "upload", local_path.name)
            return {"id": source_ref.get("id"), "name": source_ref.get("name")}

    fake_prov = FakeCloudProvider()
    monkeypatch.setitem(PROVIDERS, "fakecloud", fake_prov)

    def fake_upscale_directory(input_dir, output_dir, options, job_state, cancel_check=None):
        results = []
        for p in sorted(input_dir.rglob("*")):
            if not p.is_file():
                continue
            if "already1080" in p.stem:
                results.append({
                    "name": p.name,
                    "source_name": p.name,
                    "original_size": p.stat().st_size,
                    "optimized_size": p.stat().st_size,
                    "status": "Skipped (Already >= 1080p)",
                    "quality": "1920x1080",
                })
                continue
            out_name = ai_upscaler.build_upscaled_video_name(p.name)
            out_p = output_dir / out_name
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_bytes(b"upscaled-mp4-data")
            results.append({
                "name": out_name,
                "source_name": p.name,
                "original_size": p.stat().st_size,
                "optimized_size": out_p.stat().st_size,
                "status": "Success (Upscaled)",
                "quality": "1080p · 2xLiveActionV1_SPAN",
            })
        return results

    monkeypatch.setattr(ai_upscaler, "upscale_directory", fake_upscale_directory)

    # Case A: Overwrite (confirm_action="replace") -> replaces original clip.mkv with clip-upscaled.mp4
    payload_replace = {
        "mode": "optimize",
        "is_optimize_page": True,
        "source": {
            "provider": "fakecloud",
            "credentials": {"ok": True},
            "items": [{"id": "vid-1", "path": "/folder/clip.mkv", "name": "clip.mkv", "type": "file", "size": 9}],
        },
        "target": {
            "provider": "fakecloud",
            "credentials": {"ok": True},
            "folder": {"id": "/folder", "path": "/folder"},
        },
        "options": {
            "is_optimize_page": True,
            "optimize_image": True,
            "upscale": True,
            "target_resolution": "1080p",
            "confirm_action": "replace",
            "replace": True,
            "cleanupAfterFinish": False,
        },
    }
    job_a = JobState("job-up-replace", payload_replace)
    asyncio.run(run_transfer(job_a))
    assert job_a.status == "completed"
    assert len(fake_prov.replaced) == 1
    assert fake_prov.replaced[0][0] == "clip-upscaled.mp4"
    assert fake_prov.replaced[0][1]["id"] == "vid-1"
    assert fake_prov.replaced[0][1]["name"] == "clip-upscaled.mp4"

    # Case B: Upload As New (confirm_action="upload_new") -> uploads results/clip-upscaled.mp4
    fake_prov.uploaded.clear()
    payload_new = {
        **payload_replace,
        "options": {
            **payload_replace["options"],
            "confirm_action": "upload_new",
            "replace": False,
            "_auto_confirm_upload_new": True,
        },
    }
    job_b = JobState("job-up-new", payload_new)
    asyncio.run(run_transfer(job_b))
    assert job_b.status == "completed"
    assert len(fake_prov.uploaded) == 1
    assert fake_prov.uploaded[0][0] == "clip-upscaled.mp4"
    assert fake_prov.uploaded[0][1]["relative_path"] == "results/clip-upscaled.mp4"

    # Case C: Video already >= 1080p -> skipped cleanly without UPLOAD_FAILED
    fake_prov.uploaded.clear()
    fake_prov.replaced.clear()
    payload_skip_res = {
        **payload_replace,
        "source": {
            "provider": "fakecloud",
            "credentials": {"ok": True},
            "items": [{"id": "vid-hd", "path": "/folder/already1080.mp4", "name": "already1080.mp4", "type": "file", "size": 9}],
        },
    }
    job_c = JobState("job-up-skip-hd", payload_skip_res)
    asyncio.run(run_transfer(job_c))
    assert job_c.status == "completed"
    assert job_c.files_skipped >= 1
    assert fake_prov.uploaded == []
    assert fake_prov.replaced == []

    # Case D: Downscale mode ALWAYS skips -upscaled videos even when Auto Convert Video is enabled!
    fake_prov.downloaded.clear()
    payload_downscale_skip = {
        "mode": "optimize",
        "is_optimize_page": True,
        "source": {
            "provider": "fakecloud",
            "credentials": {"ok": True},
            "items": [
                {"id": "v-up-1", "path": "/folder/movie-upscaled.avi", "name": "movie-upscaled.avi", "type": "file", "size": 5000000},
                {"id": "v-up-2", "path": "/folder/show-upscaled.mkv", "name": "show-upscaled.mkv", "type": "file", "size": 5000000},
            ],
        },
        "target": {
            "provider": "fakecloud",
            "credentials": {"ok": True},
            "folder": {"id": "/folder", "path": "/folder"},
        },
        "options": {
            "is_optimize_page": True,
            "optimize_image": True,
            "upscale": False,
            "auto_convert": {
                "enabled": True,
                "video": {"enabled": True, "input_mode": "all", "output_formats": ["mp4"], "target_format": "mp4"},
                "image": {"enabled": False},
            },
            "confirm_action": "replace",
            "cleanupAfterFinish": False,
        },
    }
    job_d = JobState("job-downscale-skip-upscaled", payload_downscale_skip)
    asyncio.run(run_transfer(job_d))
    assert job_d.status == "completed"
    assert fake_prov.downloaded == []
    assert job_d.files_skipped == 2


# ============================================================================
# 4. Notebook Launcher & Frontend JS Integration Verification
# ============================================================================

@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="ffmpeg and ffprobe required for MP4 metadata tagging test",
)
def test_video_optimization_metadata_tag_persists_across_rename(tmp_path):
    tagged_mp4 = tmp_path / "sample-upscaled.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=green:size=320x180:rate=10:duration=0.3",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            *ai_upscaler.embed_video_optimization_metadata_args(),
            str(tagged_mp4),
        ],
        check=True,
    )
    assert ai_upscaler.is_video_already_optimized(tagged_mp4) is True

    # Rename removing -upscaled suffix -> still detected as already optimized via metadata!
    renamed = tmp_path / "renamed_without_suffix.mp4"
    shutil.copy2(tagged_mp4, renamed)
    assert ai_upscaler.is_upscaled_filename(renamed.name) is False
    assert ai_upscaler.is_video_already_optimized(renamed) is True

    # Downscale mode skips renamed video via metadata tag too!
    down_out = tmp_path / "down_out"
    down_out.mkdir()
    down_res = optimize_directory(tmp_path, down_out, {"optimize_image": True, "upscale": False}, DummyJob())
    assert all(r["status"] == "Skipped (Upscaled video)" for r in down_res)
    assert not any(down_out.rglob("*"))


def test_server_launcher_notebook_has_ai_subtitles_and_ai_upscale_options():
    nb_path = COLAB_ROOT / "server_launcher.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    all_code = "\n".join("".join(c.get("source", [])) for c in nb["cells"] if c.get("cell_type") == "code")
    cell3_src = "".join(nb["cells"][3]["source"])
    cell4_src = "".join(nb["cells"][4]["source"])

    assert "install_ai_models" not in all_code
    assert 'install_ai_subtitles = False #@param {type:"boolean"}' in cell3_src
    assert 'install_ai_upscale = False #@param {type:"boolean"}' in cell3_src
    assert "spandrel" in cell3_src
    assert "safetensors" in cell3_src
    assert "einops" in cell3_src
    assert "/usr/lib64-nvidia" in cell3_src
    assert "/usr/lib64-nvidia" in cell4_src


def test_frontend_upscale_options_and_candidate_rules_via_node():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")

    # 1. Syntax check colab_transfer.js and all features/colab/*.js submodules
    for p in _colab_js_paths():
        subprocess.run([node, "--check", "--input-type=module"], input=p.read_text(encoding="utf-8"), text=True, check=True)

    js = _read_colab_js()
    # 2. Verify all 1:1 notebook option controls exist in Optimize UI
    for dom_id in (
        "modeDownscaleBtn",
        "modeUpscaleBtn",
        "downscaleSettingsGroup",
        "upscaleSettingsGroup",
        "optUpscaleModelPreset",
        "optUpscaleTargetRes",
        "optUpscalePreDownscale",
        "optUpscaleResourcePct",
        "optUpscaleSizeProfile",
        "optUpscaleEncoder",
        "optUpscaleTorchCompile",
        "optUpscaleBatchSize",
        "optUpscaleDenoise",
        "optUpscaleStartTime",
        "optUpscalePreviewSec",
        "optUpscaleUseFp16",
        "optUpscaleCleanTemp",
        "optUpscaleDeleteSource",
        "optUpscaleOverwriteOutput",
    ):
        assert f'id="{dom_id}"' in js, f"Missing control {dom_id} in Colab JS modules"

    # 3. Execute candidate + multi-category filter functions from colab_options.js in Node
    options_uri = json.dumps((REPO_ROOT / "frontend/static/js/features/colab/colab_options.js").as_uri())

    test_script = f"""
    import {{ getDefaultOptimizeFileFilter, createColabOptions }} from {options_uri};
    function escapeHtml(s) {{ return String(s ?? ""); }}
    function $(id) {{ return null; }}
    globalThis.document = {{ querySelectorAll: () => [] }};
    function isVideoFile(item) {{
      const n = String(item?.name || item?.path || "").toLowerCase();
      return /\\.(mp4|mkv|avi|mov|webm|m4v|ts)$/.test(n);
    }}
    function isImageFile(item) {{
      const n = String(item?.name || item?.path || "").toLowerCase();
      return /\\.(jpg|jpeg|png|webp|bmp|tiff|tif|avif)$/.test(n);
    }}
    function isArchiveFile(item) {{
      const n = String(item?.name || item?.path || "").toLowerCase();
      return /\\.(zip|rar|7z|tar|gz)$/.test(n);
    }}
    const {{ passesFileFilter, isOptimizeCandidate, isOptimizeInput }} = createColabOptions({{
      $, escapeHtml, isArchiveFile, isImageFile, isVideoFile
    }});

    const vidPlain = {{ name: "movie.mp4", size: 50 * 1024 * 1024 }};
    const vidUpscaled = {{ name: "movie-upscaled.mp4", size: 80 * 1024 * 1024 }};
    const vidUpscaledAvi = {{ name: "clip-upscaled.avi", size: 20 * 1024 * 1024 }};
    const imgLarge = {{ name: "photo.jpg", size: 6 * 1024 * 1024 }};
    const imgSmall = {{ name: "icon.png", size: 200 * 1024 }};
    const docTxt = {{ name: "notes.txt", size: 1024 }};

    // Check mode defaults: Downscale -> ["image"], Upscale -> ["video"]
    const defDown = getDefaultOptimizeFileFilter("downscale");
    const defUp = getDefaultOptimizeFileFilter("upscale");
    if (!defDown.enabled || defDown.mode !== "include" || JSON.stringify(defDown.categories) !== '["image"]') {{
      throw new Error("Downscale default filter must be include [image]");
    }}
    if (!defUp.enabled || defUp.mode !== "include" || JSON.stringify(defUp.categories) !== '["video"]') {{
      throw new Error("Upscale default filter must be include [video]");
    }}

    // Default Upscale filter accepts video, skips image & txt
    if (!passesFileFilter(vidPlain, defUp)) throw new Error("defUp must accept video");
    if (passesFileFilter(imgLarge, defUp)) throw new Error("defUp must skip image by default");
    if (passesFileFilter(docTxt, defUp)) throw new Error("defUp must skip txt");

    // Default Downscale filter accepts image, skips video & txt
    if (!passesFileFilter(imgLarge, defDown)) throw new Error("defDown must accept image");
    if (passesFileFilter(vidPlain, defDown)) throw new Error("defDown must skip video by default");

    // Multi-category tick ["image", "video"] accepts BOTH image & video, skips txt
    const multiCat = {{ enabled: true, mode: "include", categories: ["image", "video"], formats: [] }};
    if (!passesFileFilter(vidPlain, multiCat) || !passesFileFilter(imgSmall, multiCat)) {{
      throw new Error("Multi-category [image, video] must accept both image and video");
    }}
    if (passesFileFilter(docTxt, multiCat)) throw new Error("Multi-category [image, video] must skip txt");

    // Upscale mode with [image, video]: accepts plain video + any image regardless of size, skips -upscaled
    const upOpts = {{ upscale: true, optimize_mode: "upscale", min_target_mb: 1, max_target_mb: 9999, fileFilter: multiCat }};
    if (!isOptimizeCandidate(vidPlain, upOpts)) throw new Error("Upscale should accept plain video");
    if (!isOptimizeCandidate(imgLarge, upOpts)) throw new Error("Upscale should accept image > 1MB");
    if (!isOptimizeCandidate(imgSmall, upOpts)) throw new Error("Upscale should accept small image");
    if (isOptimizeInput(vidUpscaled, upOpts)) throw new Error("Upscale must skip -upscaled video");

    // Downscale mode: ALWAYS skips -upscaled video even when Auto Convert Video is enabled!
    const downOpts = {{
      upscale: false,
      optimize_mode: "downscale",
      min_target_mb: 1,
      max_target_mb: 3,
      autoConvert: {{ enabled: true, video: {{ enabled: true, input_mode: "all", output_formats: ["mp4"] }} }}
    }};
    if (isOptimizeInput(vidUpscaled, downOpts)) throw new Error("Downscale must skip movie-upscaled.mp4");
    if (isOptimizeInput(vidUpscaledAvi, downOpts)) throw new Error("Downscale must skip clip-upscaled.avi even with autoConvert");
    if (!isOptimizeCandidate(imgLarge, downOpts)) throw new Error("Downscale should accept image > max_target_mb");
    if (isOptimizeCandidate(imgSmall, downOpts)) throw new Error("Downscale should not compress small image");

    // Turning OFF fileFilter (enabled: false) allows ALL files (video, image, txt, etc.), except -upscaled!
    const ffOff = {{ enabled: false, mode: "include", categories: ["video"], formats: [], _optFilterVersion: 2 }};
    const upOffOpts = {{ upscale: true, optimize_mode: "upscale", fileFilter: ffOff }};
    const downOffOpts = {{ upscale: false, optimize_mode: "downscale", fileFilter: ffOff }};
    if (!isOptimizeCandidate(vidPlain, upOffOpts) || !isOptimizeCandidate(imgSmall, upOffOpts) || !isOptimizeCandidate(docTxt, upOffOpts)) {{
      throw new Error("Turning filter OFF in Upscale must allow all files");
    }}
    if (!isOptimizeCandidate(vidPlain, downOffOpts) || !isOptimizeCandidate(docTxt, downOffOpts)) {{
      throw new Error("Turning filter OFF in Downscale must allow non-upscaled video and txt");
    }}
    if (isOptimizeInput(vidUpscaled, downOffOpts)) {{
      throw new Error("Even with filter OFF, Downscale must still skip -upscaled video");
    }}
    """
    subprocess.run([node, "--input-type=module"], input=test_script, text=True, check=True)


def test_folder_download_upscale_and_multi_category_file_filter(tmp_path):
    from src.providers.base import BaseProvider

    class DummyFolderProvider(BaseProvider):
        name = "dummy_folder_prov"

        async def validate_credentials(self, credentials):
            return {"ok": True}

        async def list_files(self, credentials, path_or_id):
            return {
                "items": [
                    {"id": "v1", "name": "01_talking_suit_360p_audio.mp4", "size": 5_000_000},
                    {"id": "v2", "name": "02_talking_glasses_360p.mp4", "size": 4_000_000},
                    {"id": "v_done", "name": "03_done-upscaled.mp4", "size": 9_000_000},
                    {"id": "i1", "name": "poster.jpg", "size": 5_000_000},
                    {"id": "d1", "name": "notes.txt", "size": 1200},
                ]
            }

        async def download_file(self, credentials, file_ref, local_path, progress):
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes(b"media-bytes")
            return local_path

        async def upload_file(self, credentials, local_path, target_folder, progress):
            return {"ok": True}

    prov = DummyFolderProvider()

    # 1. Upscale default filter (categories=["video"]) -> downloads ONLY non-upscaled videos!
    job_up_vid = JobState(
        "folder-up-vid",
        {
            "options": {
                "optimize_image": True,
                "upscale": True,
                "file_filter": {"enabled": True, "mode": "include", "categories": ["video"], "formats": []},
            }
        },
    )
    dl_vid = asyncio.run(prov.download_folder({}, {"id": "testUpscale", "name": "testUpscale"}, tmp_path / "dl1", job_up_vid))
    assert sorted(p.name for p in dl_vid) == [
        "01_talking_suit_360p_audio.mp4",
        "02_talking_glasses_360p.mp4",
    ]

    # 2. Upscale with BOTH ["video", "image"] ticked -> downloads videos + poster.jpg, skips -upscaled & notes.txt!
    job_up_both = JobState(
        "folder-up-both",
        {
            "options": {
                "optimize_image": True,
                "upscale": True,
                "file_filter": {"enabled": True, "mode": "include", "categories": ["video", "image"], "formats": []},
            }
        },
    )
    dl_both = asyncio.run(prov.download_folder({}, {"id": "testUpscale", "name": "testUpscale"}, tmp_path / "dl2", job_up_both))
    assert sorted(p.name for p in dl_both) == [
        "01_talking_suit_360p_audio.mp4",
        "02_talking_glasses_360p.mp4",
        "poster.jpg",
    ]

    # 3. Downscale default filter (categories=["image"]) -> downloads ONLY poster.jpg (>3MB), skips all videos & txt!
    job_down = JobState(
        "folder-down-img",
        {
            "options": {
                "optimize_image": True,
                "upscale": False,
                "max_target_mb": 3.0,
                "file_filter": {"enabled": True, "mode": "include", "categories": ["image"], "formats": []},
            }
        },
    )
    dl_down = asyncio.run(prov.download_folder({}, {"id": "testUpscale", "name": "testUpscale"}, tmp_path / "dl3", job_down))
    assert [p.name for p in dl_down] == ["poster.jpg"]

    # 4. Filter turned OFF (enabled=False) -> allows ALL files (videos, poster.jpg, notes.txt), only skipping -upscaled!
    job_ff_off = JobState(
        "folder-ff-off",
        {
            "options": {
                "is_optimize_page": True,
                "optimize_image": True,
                "upscale": True,
                "file_filter": {"enabled": False, "mode": "include", "categories": ["video"], "formats": []},
            }
        },
    )
    dl_all = asyncio.run(prov.download_folder({}, {"id": "testUpscale", "name": "testUpscale"}, tmp_path / "dl4", job_ff_off))
    assert sorted(p.name for p in dl_all) == [
        "01_talking_suit_360p_audio.mp4",
        "02_talking_glasses_360p.mp4",
        "notes.txt",
        "poster.jpg",
    ]

    # 5. Multi-category exclude mode in media_converter
    ex_opts = {"file_filter": {"enabled": True, "mode": "except", "categories": ["video", "audio"], "formats": []}}
    assert media_converter.should_download_file_item("clip.mp4", ex_opts) is False
    assert media_converter.should_download_file_item("song.mp3", ex_opts) is False
    assert media_converter.should_download_file_item("photo.png", ex_opts) is True
    assert media_converter.should_download_file_item("doc.pdf", ex_opts) is True


def test_upscale_live_telemetry_emoji_free_logs_and_server_capability_badges():
    import re
    from src.relay_client import _JobProgressDelta
    from src.server import get_server_features
    from backend.app.colab.client import ColabJob, ColabManager

    # 1. Verify ai_upscaler.py has ZERO emojis anywhere
    upscaler_src = (COLAB_ROOT / "src" / "utils" / "ai_upscaler.py").read_text(encoding="utf-8")
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    assert emoji_re.search(upscaler_src) is None, "ai_upscaler.py must not contain any emojis"

    # 2. Verify JobState.set_upscale_progress -> _JobProgressDelta -> ColabManager._apply_transfer_remote
    js_state = JobState("up-tel-1", {"options": {"optimize_image": True, "upscale": True}})
    initial_view = js_state.view()
    delta = _JobProgressDelta()
    delta.seed(initial_view)

    js_state.set_upscale_progress({
        "active": True,
        "phase": "upscaling_video",
        "totalItems": 5,
        "completedItems": 1,
        "currentIndex": 2,
        "currentFile": "02_clip.mp4",
        "inRes": "360x360",
        "outRes": "1080x1080",
        "model": "4xNomos8kSC",
        "framesDone": 64,
        "framesTotal": 122,
        "filePercent": 52.5,
        "overallPercent": 30.5,
        "fps": 1.72,
        "etaSeconds": 34,
        "files": [{"index": 1, "name": "01_clip.mp4", "status": "done", "percent": 100}],
    })
    prog_payload = delta.build_progress_payload(js_state.view())
    assert prog_payload["upscaleProgress"]["framesDone"] == 64
    assert prog_payload["upscaleProgress"]["fps"] == 1.72

    mgr = ColabManager()
    local_job = ColabJob(
        id="up-tel-1",
        mode="optimize",
        file_id="f1",
        name="optimize: testUpscale",
        status="running",
        progress=0.5,
        downloaded=0,
        total=0,
        speed=0,
        message="optimizing",
        output_path=None,
        remote_job_id="server:up-tel-1",
        relative_dir=None,
        drive_output_dir=None,
        account_id=None,
        created_at=1000.0,
        updated_at=1000.0,
    )
    mgr._apply_transfer_remote(local_job, prog_payload)
    view_out = local_job.view()
    assert view_out["upscaleProgress"]["currentFile"] == "02_clip.mp4"
    assert view_out["upscaleProgress"]["filePercent"] == 52.5

    # 3. Verify server features extraction & worker get_server_features structure
    worker_feat = get_server_features()
    assert {"driveMounted", "aiSubtitles", "aiUpscale", "hasGpu", "gpuName", "vramGb"}.issubset(worker_feat.keys())

    extracted = ColabManager._extract_server_features({
        "features": {
            "driveMounted": True,
            "aiSubtitles": True,
            "aiUpscale": True,
            "hasGpu": True,
            "gpuName": "Tesla T4",
            "vramGb": 15.0,
        }
    })
    assert extracted is not None
    assert extracted["aiSubtitles"] is True
    assert extracted["aiUpscale"] is True
    assert extracted["driveMounted"] is True
    assert extracted["gpuName"] == "Tesla T4"

    # 4. Verify Frontend JS: server capability badges (only when online!) + emoji-free log formatter
    node = shutil.which("node")
    if node:
        colab_js = _read_colab_js()
        assert 'id="optUpscaleLiveCard"' in colab_js
        assert 'id="optServerCapsBar"' in colab_js
        assert 'id="colabTransferServerCapsBar"' in colab_js

        # Check ES module syntax for modified JS files
        for js_path in [
            *_colab_js_paths(),
            REPO_ROOT / "frontend/static/js/colab_clipboard.js",
            REPO_ROOT / "frontend/static/js/features/cloud_tasks/cloud_tasks.js",
            REPO_ROOT / "frontend/static/js/features/theater/theater_subtitles.js",
        ]:
            subprocess.run(
                [node, "--check", "--input-type=module"],
                input=js_path.read_text(encoding="utf-8"),
                text=True,
                check=True,
            )

        servers_uri = json.dumps((REPO_ROOT / "frontend/static/js/features/colab/colab_servers.js").as_uri())
        logs_uri = json.dumps((REPO_ROOT / "frontend/static/js/features/colab/colab_logs.js").as_uri())

        node_script = f"""
import {{ parseColabConnectClipboard }} from {json.dumps((REPO_ROOT / "frontend/static/js/colab_clipboard.js").as_uri())};
import {{ createColabServers }} from {servers_uri};
import {{ createColabLogs }} from {logs_uri};
const escapeHtml = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const dummyCtx = {{
  $: () => null, api: async () => ({{}}), state: {{}}, escapeHtml, fmtSize: String, fmtSpeed: String,
  toast: () => {{}}, openAdvancedModal: () => {{}}, closeAdvancedModal: () => {{}}, readClipboardText: async () => "",
  transferPercent: () => 0, loadJobs: () => {{}},
  cs: {{ cachedColabActiveJobs: [], cachedColabServers: [] }},
  st: {{ isJobDismissed: () => false }},
  options: {{ colabErrorText: String }},
  evaluateJobRuntimeAlert: () => ({{ isRuntimeDisconnected: false }}),
}};
const {{ renderServerCapabilityBadgesHtml, formatServerSelectLabel }} = createColabServers(dummyCtx);
const {{ formatColabLogLineHtml }} = createColabLogs(dummyCtx);

const parsed = parseColabConnectClipboard('VAULTBOX_COLAB_CONNECT: {{"mode":"server","serverUrl":"https://relay.example.com","roomId":"vb-123","serverToken":"tok","features":{{"aiSubtitles":true,"aiUpscale":true,"hasGpu":true,"gpuName":"Tesla T4"}}}}');
const onlineSrv = {{ id: "s1", name: "Server 2", status: "idle", colabReady: true, features: parsed.features }};
const offlineSrv = {{ id: "s2", name: "Server 3", status: "offline", colabReady: false, features: parsed.features }};

const onlineBadges = renderServerCapabilityBadgesHtml(onlineSrv);
const offlineBadges = renderServerCapabilityBadgesHtml(offlineSrv);
const selectLbl = formatServerSelectLabel(onlineSrv);

const logStartHtml = formatColabLogLineHtml("[1/5] START  01_clip.mp4 (360x360 -> 1080x1080) | 4xNomos8kSC | NVDEC -> h264_nvenc");
const logWallHtml = formatColabLogLineHtml("============================================================");
const logLegacyEmojiHtml = formatColabLogLineHtml("🎉 Hoàn tất [1/5]! Đã xử lý 136 frames");

console.log(JSON.stringify({{
  hasParsedFeatures: Boolean(parsed?.features?.aiSubtitles && parsed?.features?.aiUpscale),
  onlineHasSub: onlineBadges.includes("AI Subtitles"),
  onlineHasUpscale: onlineBadges.includes("AI Upscale"),
  onlineHasGpu: onlineBadges.includes("GPU T4"),
  offlineEmpty: offlineBadges === "",
  selectHasCaps: selectLbl.includes("AI Sub") && selectLbl.includes("AI Upscale"),
  logStartTagged: logStartHtml.includes("tag-start") && logStartHtml.includes("START"),
  logWallFiltered: logWallHtml === "",
  legacyEmojiStripped: !logLegacyEmojiHtml.includes("🎉") && logLegacyEmojiHtml.includes("Hoàn tất"),
}}));
"""
    proc = subprocess.run([node, "--input-type=module"], input=node_script, text=True, capture_output=True, check=True)
    out = json.loads(proc.stdout.strip())
    assert all(out.values()), f"Frontend JS assertions failed: {out}"


def test_tpu_v5e_detection_analytical_batch_notebook_syntax_and_ui_badges(monkeypatch):
    from src.server import get_server_features
    from backend.app.colab.client import ColabManager

    # 1. Validate colab/server_launcher.ipynb JSON + Python syntax across every code cell
    nb_path = COLAB_ROOT / "server_launcher.ipynb"
    nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb_data.get("cells", []) if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4
    full_nb_src = []
    for idx, cell in enumerate(code_cells):
        src = "".join(cell.get("source", []))
        full_nb_src.append(src)
        clean_lines = [
            ("pass" if ln.lstrip().startswith("!") else ln)
            for ln in src.splitlines()
        ]
        compile("\n".join(clean_lines), f"server_launcher_cell_{idx}", "exec")
    joined_nb = "\n".join(full_nb_src)
    assert "torch_xla[tpu]" in joined_nb
    assert "PJRT_DEVICE" in joined_nb
    assert "XLA_PERSISTENT_CACHE_PATH" in joined_nb
    assert "'hasTpu'" in joined_nb

    # 2. Passive TPU v5e-1 detection (zero PJRT / VFIO lock) + server feature propagation
    orig_which = shutil.which
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "v5litepod-1")
    monkeypatch.setattr(ai_upscaler.shutil, "which", lambda cmd: None if cmd == "nvidia-smi" else orig_which(cmd))
    monkeypatch.setattr(ai_upscaler, "_GPU_PROBE_CACHE", None)

    tpu_hw = ai_upscaler.detect_tpu_hardware()
    assert tpu_hw["hasTpu"] is True
    assert tpu_hw["tpuName"] == "TPU v5e-1"
    assert tpu_hw["tpuHbmGb"] == 16.0

    up_status = ai_upscaler.get_ai_upscale_status()
    assert up_status["hasGpu"] is False
    assert up_status["hasTpu"] is True
    assert up_status["tpuName"] == "TPU v5e-1"
    assert up_status["tpuHbmGb"] == 16.0
    assert up_status["accelerator"] == "tpu"

    srv_feat = get_server_features()
    assert srv_feat["hasTpu"] is True
    assert srv_feat["tpuName"] == "TPU v5e-1"
    assert srv_feat["accelerator"] == "tpu"

    extracted_tpu = ColabManager._extract_server_features({"features": srv_feat})
    assert extracted_tpu is not None
    assert extracted_tpu["hasTpu"] is True
    assert extracted_tpu["tpuName"] == "TPU v5e-1"
    assert extracted_tpu["tpuHbmGb"] == 16.0
    assert extracted_tpu["accelerator"] == "tpu"

    # Also verify TPU v6e-1 HBM detection (32 GB)
    monkeypatch.setenv("TPU_ACCELERATOR_TYPE", "v6e-1")
    tpu_v6 = ai_upscaler.detect_tpu_hardware()
    assert tpu_v6["hasTpu"] is True
    assert tpu_v6["tpuName"] == "TPU v6e-1"
    assert tpu_v6["tpuHbmGb"] == 32.0

    # 3. Analytical TPU HBM batch calibration & auto model selection on TPU v5e-1
    hbm_16gb = 16 * (1024 ** 3)
    b_360p_heavy = ai_upscaler._calibrate_tpu_batch(360, 360, 4, "4xNomos8kSC", 80, 0, hbm_16gb)
    b_360p_span = ai_upscaler._calibrate_tpu_batch(640, 360, 2, "2xLiveActionV1_SPAN", 80, 0, hbm_16gb)
    b_720p_heavy = ai_upscaler._calibrate_tpu_batch(1280, 720, 4, "4xNomos8kSC", 80, 0, hbm_16gb)
    b_manual = ai_upscaler._calibrate_tpu_batch(640, 360, 2, "2xLiveActionV1_SPAN", 80, 12, hbm_16gb)
    assert b_360p_heavy == 8
    assert b_360p_span == 16
    assert 1 <= b_720p_heavy <= 8
    assert b_manual == 12

    chosen_tpu_low_bpp, _, _ = ai_upscaler.choose_auto_model(640, 360, "1080p", 2400, 0.05, "TPU v5e-1", 0.4)
    chosen_tpu_clean, _, _ = ai_upscaler.choose_auto_model(640, 360, "1080p", 2400, 0.08, "TPU v5e-1", 0.4)
    assert chosen_tpu_low_bpp == "4xNomosUni_span_multijpg"
    assert chosen_tpu_clean == "realesr-general-x4v3"

    # 4. Verify Frontend TPU server badges & live XLA telemetry rendering
    colab_js = _read_colab_js()
    colab_css = _read_colab_css()
    assert ".vb-srv-cap-badge.cap-tpu" in colab_css
    assert "Compiling TPU XLA" in colab_js
    assert "compiling_tpu" in colab_js

    node = shutil.which("node")
    if node:
        servers_uri = json.dumps((REPO_ROOT / "frontend/static/js/features/colab/colab_servers.js").as_uri())
        node_script = f"""
import {{ parseColabConnectClipboard }} from {json.dumps((REPO_ROOT / "frontend/static/js/colab_clipboard.js").as_uri())};
import {{ createColabServers }} from {servers_uri};
const escapeHtml = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const {{ renderServerCapabilityBadgesHtml, formatServerSelectLabel }} = createColabServers({{
  $: () => null, api: async () => ({{}}), state: {{}}, escapeHtml,
  toast: () => {{}}, openAdvancedModal: () => {{}}, closeAdvancedModal: () => {{}}, readClipboardText: async () => "",
  cs: {{ cachedColabActiveJobs: [], cachedColabServers: [] }},
  st: {{ isJobDismissed: () => false }},
  evaluateJobRuntimeAlert: () => ({{ isRuntimeDisconnected: false }}),
}});

const parsed = parseColabConnectClipboard('VAULTBOX_COLAB_CONNECT: {{"mode":"server","serverUrl":"https://relay.example.com","roomId":"vb-tpu","serverToken":"tok","features":{{"aiSubtitles":true,"aiUpscale":true,"hasGpu":false,"hasTpu":true,"tpuName":"TPU v5e-1","tpuHbmGb":16,"accelerator":"tpu"}}}}');
const tpuSrv = {{ id: "s_tpu", name: "Colab TPU", status: "idle", colabReady: true, features: parsed.features }};
const fullBadges = renderServerCapabilityBadgesHtml(tpuSrv);
const compactBadges = renderServerCapabilityBadgesHtml(tpuSrv, {{ compact: true }});
const selectLbl = formatServerSelectLabel(tpuSrv);

console.log(JSON.stringify({{
  hasTpuBadgeClass: fullBadges.includes("cap-tpu"),
  hasTpuFullLabel: fullBadges.includes("TPU v5e-1") && fullBadges.includes("16 GB HBM"),
  hasCompactV5e: compactBadges.includes("v5e-1"),
  noGpuBadgeOnTpu: !fullBadges.includes("cap-gpu"),
  selectShowsTpu: selectLbl.includes("TPU v5e-1") && selectLbl.includes("AI Upscale") && selectLbl.includes("AI Sub"),
}}));
"""
        proc = subprocess.run([node, "--input-type=module"], input=node_script, text=True, capture_output=True, check=True)
        out = json.loads(proc.stdout.strip())
        assert all(out.values()), f"TPU Frontend JS assertions failed: {out}"


def test_span_conv3xc_reparam_freeze_nhwc_guard_and_log_copy_spacing():
    import re

    # 1. Simulate SPAN Conv3XC re-parameterizable block whose update_params() mutates eval_conv weight
    class FakeConv3XC:
        def __init__(self) -> None:
            self.update_calls = 0
            self.eval_conv = object()
            self.weight_concat = "tmp_w"
            self.bias_concat = "tmp_b"
            self._modules = {"conv": object(), "sk": object(), "eval_conv": self.eval_conv}

        def update_params(self) -> None:
            self.update_calls += 1

    class FakeSpanNet:
        def __init__(self) -> None:
            self.c1 = FakeConv3XC()
            self.c2 = FakeConv3XC()

        def modules(self):
            return [self, self.c1, self.c2]

    span_net = FakeSpanNet()
    ai_upscaler._freeze_reparam_modules(span_net)
    assert span_net.c1.update_calls == 1
    assert span_net.c2.update_calls == 1
    assert "conv" not in span_net.c1._modules and "sk" not in span_net.c1._modules
    assert "eval_conv" in span_net.c1._modules
    assert span_net.c1.weight_concat is None
    # Subsequent forward passes calling mod.update_params() must be a no-op (0 extra mutations -> keeps NHWC strides!)
    span_net.c1.update_params()
    span_net.c2.update_params()
    assert span_net.c1.update_calls == 1
    assert span_net.c2.update_calls == 1

    # 2. Verify formatColabLogLineHtml preserves copyable whitespace between badge tags and message body
    node = shutil.which("node")
    if node:
        logs_uri = json.dumps((REPO_ROOT / "frontend/static/js/features/colab/colab_logs.js").as_uri())
        node_script = f"""
import {{ createColabLogs }} from {logs_uri};
const escapeHtml = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const {{ formatColabLogLineHtml }} = createColabLogs({{
  $: () => null, api: async () => ({{}}), state: {{}}, escapeHtml, fmtSize: String, fmtSpeed: String,
  transferPercent: () => 0, loadJobs: () => {{}}, cs: {{}}, options: {{ colabErrorText: String }},
}});
const stripTags = (h) => h.replace(/<[^>]+>/g, "");
const t1 = stripTags(formatColabLogLineHtml("[UPSCALE] Hàng đợi: 1 video | Target: 1080p"));
const t2 = stripTags(formatColabLogLineHtml("[1/1] START  cut.mp4 (854x480 -> 1920x1080)"));
const t3 = stripTags(formatColabLogLineHtml("[XLA] Biên dịch đồ thị TPU (BF16+XLA)..."));
console.log(JSON.stringify({{ t1, t2, t3 }}));
"""
        proc = subprocess.run([node, "--input-type=module"], input=node_script, text=True, capture_output=True, check=True)
        res = json.loads(proc.stdout.strip())
        assert res["t1"].startswith("UPSCALE Hàng đợi:"), res
        assert res["t2"].startswith("[1/1] START cut.mp4"), res
        assert res["t3"].startswith("XLA Biên dịch"), res
        assert re.search(r"UPSCALEHàng|STARTcut", res["t1"] + res["t2"]) is None


def test_h2d_pinned_ring_buffer_sync_and_vfr_audio_video_sync_guards(monkeypatch, tmp_path):
    # 1. Verify VFR metadata with 30/1 r_frame_rate + irregular avg_frame_rate (cut.mp4: 10305500/354633)
    # snaps cleanly to 30/1 instead of 29.0596 FPS, while 24000/1001 film inside 30/1 preserves 24000/1001.
    vfr_30_json = json.dumps({
        "streams": [{
            "width": 854,
            "height": 480,
            "r_frame_rate": "30/1",
            "avg_frame_rate": "10305500/354633",
            "nb_frames": "20611",
            "duration": "709.266000",
            "bit_rate": "1100000",
        }],
        "format": {"duration": "709.266000", "bit_rate": "1217558"},
    }).encode("utf-8")

    monkeypatch.setattr(ai_upscaler.subprocess, "check_output", lambda *a, **kw: vfr_30_json)
    w, h, fps_str, fps_val, dur, nb_f, _ = ai_upscaler.get_video_metadata(tmp_path / "cut.mp4")
    assert (w, h) == (854, 480)
    assert fps_str == "30/1"
    assert fps_val == 30.0
    assert dur == 709.266
    assert nb_f == 20611

    ntsc_24_json = json.dumps({
        "streams": [{
            "width": 1280,
            "height": 720,
            "r_frame_rate": "30/1",
            "avg_frame_rate": "24000/1001",
            "nb_frames": "2400",
            "duration": "100.100000",
        }],
        "format": {"duration": "100.100000"},
    }).encode("utf-8")
    monkeypatch.setattr(ai_upscaler.subprocess, "check_output", lambda *a, **kw: ntsc_24_json)
    _, _, fps_str_24, fps_val_24, _, _, _ = ai_upscaler.get_video_metadata(tmp_path / "film.mkv")
    assert fps_str_24 == "24000/1001"
    assert abs(fps_val_24 - 23.976) < 0.01

    # 2. Verify H2D CUDA Event synchronization guards pinned input ring-pool buffers from premature overwrite
    src = (COLAB_ROOT / "src" / "utils" / "ai_upscaler.py").read_text(encoding="utf-8")
    reader_slice = src[src.index("def _reader_worker()"):src.index("def _writer_worker()")]
    assert "in_ev.synchronize()" in reader_slice
    assert reader_slice.index("in_ev.synchronize()") < reader_slice.index("_read_exact_into(")

    cuda_h2d_idx = src.index("u8_gpu = t_buf[:cur_b].to(")
    cuda_h2d_slice = src[cuda_h2d_idx:cuda_h2d_idx + 320]
    assert "in_ev.record(compute_stream)" in cuda_h2d_slice
    assert cuda_h2d_slice.index("in_ev.record(compute_stream)") < cuda_h2d_slice.index("in_free_q.put((t_buf, in_ev))")
    assert "start_time=0" in src
    assert "aresample=async=1:first_pts=0" in src


def test_fake_hd_optical_detection_pre_downscale_modes_and_model_key_normalization(tmp_path):
    np = pytest.importorskip("numpy")
    from backend.app.colab.client import ColabJob, ColabManager

    # 1. Every UI model preset option maps cleanly to "auto" or an existing MODEL_ZOO key
    colab_js = _read_colab_js()
    assert "AI_UPSCALE_PRE_DOWNSCALE_OPTIONS" in colab_js
    assert "pre_downscale_mode: upPreDownscale" in colab_js

    for ui_label in (
        "auto (Tự động chọn tối ưu)",
        "2xLiveActionV1_SPAN (Nhanh - Phim người đóng, tự khử nhiễu)",
        "2xNomosUni_compact_otf_medium (Siêu tốc - Cứu video dài)",
        "2xNomosUni_span_multijpg_ldl (Chuyên trị video nén nát/mờ)",
        "2xNomosUni_esrgan_multijpg (ESRGAN 2x sắc nét cao - Trị video mờ/nén)",
        "4xNomosUni_span_multijpg (SPAN 4x Khử mờ & HD giả - Sắc nét cao cho 240p/360p)",
        "4xNomos8kSC (Siêu nhẹ 4x - Video rất thấp 240p/360p)",
        "realesr-general-x4v3 (Đa dụng 4x + Chỉnh khử nhiễu)",
        "RealESRGAN_x2plus (Chuẩn 2x truyền thống - Rất nặng)",
        "RealESRGAN_x4plus (Chuẩn 4x truyền thống - Rất nặng)",
    ):
        norm = ai_upscaler.normalize_model_preset_key(ui_label)
        assert norm == "auto" or norm in ai_upscaler.MODEL_ZOO, f"Unmapped UI model preset: {ui_label} -> {norm}"

    # 2. Optical sharpness detector distinguishes True 720p, Solid Blank 720p, and Fake 720p / Fake 1080p
    rng = np.random.default_rng(42)
    # Crisp 720p frame with genuine 1-pixel edges & high-frequency texture
    sharp_720 = rng.integers(20, 235, size=(720, 1280), dtype=np.uint8)
    hf_sharp, dr_sharp, gm_sharp = ai_upscaler.measure_frame_sharpness_metrics(sharp_720)
    assert gm_sharp >= 10.0 and dr_sharp >= 0.62 and hf_sharp >= 0.85

    ew_s, eh_s, did_s, _ = ai_upscaler.resolve_pre_downscale_dims(
        1280, 720, "auto (Tự phát hiện HD giả / video mờ)", lambda: (hf_sharp, dr_sharp, gm_sharp)
    )
    assert (ew_s, eh_s, did_s) == (1280, 720, False)

    # Solid flat 720p frame -> g_mean == 0 -> NEVER treated as Fake-HD
    flat_720 = np.full((720, 1280), 64, dtype=np.uint8)
    hf_flat, dr_flat, gm_flat = ai_upscaler.measure_frame_sharpness_metrics(flat_720)
    assert gm_flat < 1.5
    _, _, did_flat, _ = ai_upscaler.resolve_pre_downscale_dims(
        1280, 720, "auto (Tự phát hiện HD giả / video mờ)", lambda: (hf_flat, dr_flat, gm_flat)
    )
    assert did_flat is False

    # Fake 720p created by stretching a 360p image 2x with bilinear interpolation
    base_360 = Image.fromarray(rng.integers(20, 235, size=(180, 320), dtype=np.uint8)).resize((640, 360), Image.BICUBIC)
    fake_720 = np.asarray(base_360.resize((1280, 720), Image.BILINEAR), dtype=np.uint8)
    hf_f720, dr_f720, gm_f720 = ai_upscaler.measure_frame_sharpness_metrics(fake_720)
    assert gm_f720 >= 2.0 and dr_f720 < 0.585

    ew_f720, eh_f720, did_f720, reason_f720 = ai_upscaler.resolve_pre_downscale_dims(
        1280, 720, "auto (Tự phát hiện HD giả / video mờ)", lambda: (hf_f720, dr_f720, gm_f720)
    )
    assert (ew_f720, eh_f720, did_f720) == (640, 360, True)
    assert "HD giả" in reason_f720

    # Fake 1080p created by stretching 360p -> 1080p -> pre-downscales to 640x360
    fake_1080_from_360 = np.asarray(base_360.resize((1920, 1080), Image.BICUBIC), dtype=np.uint8)
    m_1080 = ai_upscaler.measure_frame_sharpness_metrics(fake_1080_from_360)
    ew_1080, eh_1080, did_1080, _ = ai_upscaler.resolve_pre_downscale_dims(
        1920, 1080, "auto (Tự phát hiện HD giả / video mờ)", lambda: m_1080
    )
    assert (ew_1080, eh_1080, did_1080) == (640, 360, True)

    # 3. Manual modes ("360p", "480p", "0.5x", "off") & small-input guard
    assert ai_upscaler.resolve_pre_downscale_dims(1280, 720, "off (Tắt)", lambda: (0.4, 0.3, 15.0))[:3] == (1280, 720, False)
    assert ai_upscaler.resolve_pre_downscale_dims(1920, 1080, "360p (Ép về 360p)")[:3] == (640, 360, True)
    assert ai_upscaler.resolve_pre_downscale_dims(1920, 1080, "480p (Ép về 480p)")[:3] == (854, 480, True)
    assert ai_upscaler.resolve_pre_downscale_dims(1920, 1080, "0.5x (Thu nhỏ 50%)")[:3] == (960, 540, True)
    # Never upscale a tiny 480x270 clip during pre-downscale
    assert ai_upscaler.resolve_pre_downscale_dims(480, 270, "360p (Ép về 360p)")[:3] == (480, 270, False)

    # 4. Auto-model restoration selection: picks LDL/4x restoration models instead of gentle 2xLiveActionV1_SPAN
    mod_720_restore, _, _ = ai_upscaler.choose_auto_model(
        640, 360, "720p", 3000, 0.10, "Tesla T4", 0.4, is_restoration=True
    )
    assert mod_720_restore == "2xNomosUni_span_multijpg_ldl"

    mod_1080_restore, _, _ = ai_upscaler.choose_auto_model(
        640, 360, "1080p", 3000, 0.10, "Tesla T4", 0.4, is_restoration=True
    )
    assert mod_1080_restore == "4xNomosUni_span_multijpg"

    # 5. Live options alias synchronization (`pre_downscale_mode` <-> `preDownscaleMode`) in JobState & ColabManager
    parsed_opts = ai_upscaler.parse_upscale_options({"preDownscaleMode": "360p (Ép về 360p)"})
    assert parsed_opts["pre_downscale_mode"].startswith("360p")

    js_state = JobState("job-pre-ds", {"options": {"upscale": True}})
    js_state.update_options({"preDownscaleMode": "480p (Ép về 480p)"})
    assert js_state.payload["options"]["pre_downscale_mode"] == "480p (Ép về 480p)"

    # 6. Verify [RESTORE] log tag formatting in Colab logs module
    node = shutil.which("node")
    if node:
        logs_uri = json.dumps((REPO_ROOT / "frontend/static/js/features/colab/colab_logs.js").as_uri())
        node_script = f"""
import {{ createColabLogs }} from {logs_uri};
const escapeHtml = (s) => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const {{ formatColabLogLineHtml }} = createColabLogs({{
  $: () => null, api: async () => ({{}}), state: {{}}, escapeHtml, fmtSize: String, fmtSpeed: String,
  transferPercent: () => 0, loadJobs: () => {{}}, cs: {{}}, options: {{ colabErrorText: String }},
}});
const html = formatColabLogLineHtml("[RESTORE] video.mp4 | Phát hiện HD giả (1280x720 -> 640x360)");
console.log(JSON.stringify({{ hasUpscaleTag: html.includes("tag-upscale") && html.includes("RESTORE") }}));
"""
        proc = subprocess.run([node, "--input-type=module"], input=node_script, text=True, capture_output=True, check=True)
        assert json.loads(proc.stdout.strip())["hasUpscaleTag"] is True


def test_2k_4k_target_resolution_ultrawide_caps_and_auto_model_scaling():
    # 1. Options & target_short_pixels for 2K (1440p) and 4K (2160p)
    assert "1440p (2K)" in ai_upscaler.TARGET_RESOLUTION_OPTIONS
    assert "2160p (4K)" in ai_upscaler.TARGET_RESOLUTION_OPTIONS
    assert ai_upscaler.target_short_pixels("1440p (2K)") == 1440
    assert ai_upscaler.target_short_pixels("2160p (4K)") == 2160

    colab_js = _read_colab_js()
    assert '"1440p (2K)"' in colab_js
    assert '"2160p (4K)"' in colab_js

    # 2. compute_target_dims across 16:9, 9:16 portrait, 4:3 classic, and 21:9 ultrawide cinema
    assert ai_upscaler.compute_target_dims(1280, 720, 2, "1440p (2K)") == (2560, 1440)
    assert ai_upscaler.compute_target_dims(1920, 1080, 2, "2160p (4K)") == (3840, 2160)
    assert ai_upscaler.compute_target_dims(720, 1280, 2, "1440p (2K)") == (1440, 2560)
    assert ai_upscaler.compute_target_dims(1080, 1920, 2, "2160p (4K)") == (2160, 3840)
    assert ai_upscaler.compute_target_dims(640, 480, 4, "2160p (4K)") == (2880, 2160)

    # Ultrawide 2.40:1 cinema (1920x800) must fit inside standard 2560 / 3840 envelopes (<= 4096 h264_nvenc ceiling!)
    uw_2k = ai_upscaler.compute_target_dims(1920, 800, 2, "1440p (2K)")
    uw_4k = ai_upscaler.compute_target_dims(1920, 800, 2, "2160p (4K)")
    assert uw_2k == (2560, 1066)
    assert uw_4k == (3840, 1600)
    assert max(uw_4k) <= 4096

    # 3. Skip thresholds for 2K & 4K (including ultrawide 3840x1606 4K cinema)
    assert ai_upscaler.is_already_at_or_above_target(1920, 1080, "1440p (2K)") is False
    assert ai_upscaler.is_already_at_or_above_target(1920, 1080, "2160p (4K)") is False
    assert ai_upscaler.is_already_at_or_above_target(2560, 1440, "1440p (2K)") is True
    assert ai_upscaler.is_already_at_or_above_target(2560, 1440, "2160p (4K)") is False
    assert ai_upscaler.is_already_at_or_above_target(3840, 2160, "2160p (4K)") is True
    assert ai_upscaler.is_already_at_or_above_target(3840, 1606, "2160p (4K)") is True
    assert ai_upscaler.is_already_at_or_above_target(1920, 800, "2160p (4K)") is False

    # 4. Auto model selection for 2K & 4K
    m_1080_to_4k, _, _ = ai_upscaler.choose_auto_model(1920, 1080, "2160p (4K)", 1800, 0.10, "Tesla T4", 0.4)
    assert m_1080_to_4k == "2xLiveActionV1_SPAN"

    m_720_to_2k, _, _ = ai_upscaler.choose_auto_model(1280, 720, "1440p (2K)", 1800, 0.10, "Tesla T4", 0.4)
    assert m_720_to_2k == "2xLiveActionV1_SPAN"

    # 720p -> 4K (3.0x): picks fast compact 4x on video for both T4 and A100, and 4xNomos8kSC on single photo (est_frames=1)
    m_720_to_4k_t4, _, _ = ai_upscaler.choose_auto_model(1280, 720, "2160p (4K)", 600, 0.10, "Tesla T4", 0.4)
    m_720_to_4k_photo, _, _ = ai_upscaler.choose_auto_model(1280, 720, "2160p (4K)", 1, 0.10, "Tesla T4", 0.4)
    assert m_720_to_4k_t4 == "realesr-general-x4v3"
    assert m_720_to_4k_photo == "4xNomos8kSC"

    # 5. Proportional Fake-2K and Fake-4K pre-downscale
    assert ai_upscaler.resolve_pre_downscale_dims(2560, 1440, "auto", lambda: (0.65, 0.52, 10.0))[:3] == (1280, 720, True)
    assert ai_upscaler.resolve_pre_downscale_dims(3840, 2160, "auto", lambda: (0.65, 0.52, 10.0))[:3] == (1920, 1080, True)
    assert ai_upscaler.resolve_pre_downscale_dims(3840, 2160, "auto", lambda: (0.48, 0.41, 10.0))[:3] == (1280, 720, True)

    # 6. TPU batch calibration caps safely at 4K output sizes
    hbm_16gb = 16 * (1024 ** 3)
    b_tpu_4k_span = ai_upscaler._calibrate_tpu_batch(1920, 1080, 2, "2xLiveActionV1_SPAN", 80, 0, hbm_16gb)
    b_tpu_5k_compact = ai_upscaler._calibrate_tpu_batch(1280, 720, 4, "realesr-general-x4v3", 80, 0, hbm_16gb)
    assert 1 <= b_tpu_4k_span <= 4
    assert 1 <= b_tpu_5k_compact <= 2

    # 7. Ultrawide 21:9 1920x800 -> 2160p (4K = 3840x1600, true scale 2.0x) MUST pick 2x SPAN, NOT 4x!
    m_uw_4k, _, _ = ai_upscaler.choose_auto_model(1920, 800, "2160p (4K)", 2000, 0.10, "Tesla T4", 0.4)
    assert m_uw_4k == "2xLiveActionV1_SPAN"

    # 8. Long Full-HD 1080p -> 4K (>18000 frames on slow T4) picks fast Compact 2x to prevent Colab timeout
    m_fhd_long, _, _ = ai_upscaler.choose_auto_model(1920, 1080, "2160p (4K)", 25000, 0.10, "Tesla T4", 0.4)
    assert m_fhd_long == "2xNomosUni_compact_otf_medium"

    # 9. Codec efficiency factor & optical softness model selection + Fake-480p pre-downscale
    assert ai_upscaler.codec_bpp_efficiency_factor("av1") > 1.5
    assert ai_upscaler.codec_bpp_efficiency_factor("hevc") > 1.3
    assert ai_upscaler.codec_bpp_efficiency_factor("mpeg4") < 0.75
    assert ai_upscaler.codec_bpp_efficiency_factor("h264") == 1.0

    # Optically soft 720p (HF=0.81 < 0.86, even with high BPP=0.12) selects 2xNomosUni_span_multijpg_ldl
    m_soft_2x, _, _ = ai_upscaler.choose_auto_model(
        1280, 720, "1080p", 2000, 0.12, "Tesla T4", 0.4, sharpness_metrics=(0.81, 0.62, 10.0)
    )
    assert m_soft_2x == "2xNomosUni_span_multijpg_ldl"

    # Fake-480p (240p stretched to 854x480: descale=0.50 < 0.55, HF=0.68 < 0.76) shrinks to 480x270
    assert ai_upscaler.resolve_pre_downscale_dims(854, 480, "auto", lambda: (0.68, 0.50, 10.0))[:3] == (480, 270, True)
    # True 480p (descale=0.72, HF=1.10) stays 854x480
    assert ai_upscaler.resolve_pre_downscale_dims(854, 480, "auto", lambda: (1.10, 0.72, 12.0))[:3] == (854, 480, False)


# ============================================================================
# 5. Resumable Video Part Strategy, Cloud Manifest & Image Full-File Tests
# ============================================================================

def test_video_upscale_part_plan_and_options_parsing():
    import re
    from backend.app.colab.client import ColabJob, ColabManager

    # 1. Verify upscale_resume_pipeline.py is strictly emoji-free
    resume_src = (COLAB_ROOT / "src" / "jobs" / "upscale_resume_pipeline.py").read_text(encoding="utf-8")
    emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
    assert emoji_re.search(resume_src) is None, "upscale_resume_pipeline.py must not contain any emojis"

    # 2. Options parsing & strategy normalization (default is full_video / file-by-file)
    def_cfg = ai_upscaler.parse_upscale_options({})
    assert def_cfg["upscale_strategy"] == "full_video"
    assert def_cfg["upscale_part_minutes"] == 3.0
    assert def_cfg["upscale_resume_check"] is True
    assert def_cfg["upscale_auto_clean_parts"] is True

    custom_cfg = ai_upscaler.parse_upscale_options({
        "upscaleStrategy": "part_resume",
        "upscalePartMinutes": 4.5,
        "upscaleResumeCheck": False,
        "upscaleAutoCleanParts": False,
    })
    assert custom_cfg["upscale_strategy"] == "part_resume"
    assert custom_cfg["upscale_part_minutes"] == 4.5
    assert custom_cfg["upscale_resume_check"] is False
    assert custom_cfg["upscale_auto_clean_parts"] is False

    assert ai_upscaler.normalize_upscale_strategy("") == "full_video"
    assert ai_upscaler.normalize_upscale_strategy("Chia Part để Resume") == "part_resume"
    assert ai_upscaler.normalize_upscale_strategy("Toàn bộ Video (Full 1 File)") == "full_video"
    assert ai_upscaler.parse_start_time_seconds("00:02:30") == 150.0

    # 3. JobState pre_completed_items hydration & live option alias sync
    seeded_job = JobState(
        "job-seed-1",
        {
            "pre_completed_items": [{"id": "done-1", "name": "ep1.mp4"}],
            "pre_optimized_files": [{"name": "ep1-upscaled.mp4", "status": "Success (Upscaled)"}],
            "options": {"upscale": True},
        },
    )
    assert len(seeded_job.completed_items) == 1
    assert seeded_job.completed_items[0]["id"] == "done-1"
    assert len(seeded_job.optimized_files) == 1
    seeded_job.update_options({"upscaleStrategy": "full_video", "upscalePartMinutes": 5})
    assert seeded_job.payload["options"]["upscale_strategy"] == "full_video"
    assert seeded_job.payload["options"]["upscale_part_minutes"] == 5

    mgr = ColabManager()
    monkeypatch_save = lambda: None
    mgr._save_jobs = monkeypatch_save
    cjob = ColabJob(
        id="cj-1",
        mode="optimize",
        file_id="f1",
        name="opt",
        status="running",
        progress=0.1,
        downloaded=0,
        total=0,
        speed=0,
        message="running",
        output_path=None,
        remote_job_id="server:cj-1",
        relative_dir=None,
        drive_output_dir=None,
        account_id=None,
        created_at=1000.0,
        updated_at=1000.0,
        payload={"options": {"upscale": True}},
    )
    mgr.jobs["cj-1"] = cjob
    asyncio.run(mgr.update_job_options("cj-1", {"upscaleStrategy": "part_resume", "upscalePartMinutes": 2.5}))
    assert cjob.options["upscale_strategy"] == "part_resume"
    assert cjob.options["upscale_part_minutes"] == 2.5

    # 4. Frame-exact part plan & <20% tail coalescing
    # 602 seconds @ 30fps (18060 frames), 3.0-min (180s) parts:
    # 602s = 180 + 180 + 180 + 62s (62/180 = 34.4% >= 20% -> 4 parts)
    plan_4 = ai_upscaler.build_upscale_part_plan(18060, 30.0, 3.0, total_dur_sec=602.0)
    assert len(plan_4) == 4
    assert [p["part_index"] for p in plan_4] == [1, 2, 3, 4]
    assert plan_4[0]["start_frame"] == 0 and plan_4[0]["end_frame"] == 5400
    assert plan_4[1]["start_frame"] == 5400 and plan_4[1]["end_frame"] == 10800
    assert plan_4[2]["start_frame"] == 10800 and plan_4[2]["end_frame"] == 16200
    assert plan_4[3]["start_frame"] == 16200 and plan_4[3]["end_frame"] == 18060
    assert sum(p["frame_count"] for p in plan_4) == 18060

    # 370 seconds @ 30fps (11100 frames), 3.0-min (180s) parts:
    # 370s = 180 + 180 + 10s (10/180 = 5.5% < 20% -> coalesced into 2 parts!)
    plan_coalesced = ai_upscaler.build_upscale_part_plan(11100, 30.0, 3.0, total_dur_sec=370.0)
    assert len(plan_coalesced) == 2
    assert plan_coalesced[0]["frame_count"] == 5400
    assert plan_coalesced[1]["start_frame"] == 5400 and plan_coalesced[1]["end_frame"] == 11100

    # 5. Frontend DOM & __upscale_resume candidate checks
    js = _read_colab_js()
    for dom_id in (
        "upscaleStrategyCardWrap",
        "optUpscalePartConfigBar",
        "optUpscalePartMinutes",
        "optUpscalePartPresets",
        "optUpscaleResumeCheck",
        "optUpscaleAutoCleanParts",
        "optResumeJobBtn",
    ):
        assert f'id="{dom_id}"' in js, f"Missing UI element {dom_id} in colab_transfer.js"


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="ffmpeg and ffprobe required for lossless part concat verification",
)
def test_lossless_concat_upscaled_video_parts_exact_frames_and_audio(tmp_path):
    src_video = tmp_path / "source_3s_audio.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=320x180:rate=30:duration=3",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=3",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "30",
            "-c:a", "aac", "-b:a", "128k",
            str(src_video),
        ],
        check=True,
    )

    # Encode 3 standalone 1.0s (30-frame) parts WITH per-part AAC audio (which pads 1024-sample AAC frames)
    part_paths = []
    for idx in range(3):
        p_out = tmp_path / f"part_{idx + 1:04d}.mp4"
        subprocess.run(
            [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{idx:.3f}", "-i", str(src_video),
                "-frames:v", "30",
                "-vf", "scale=640:360",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-video_track_timescale", "90000",
                "-c:a", "aac", "-b:a", "128k", "-shortest",
                str(p_out),
            ],
            check=True,
        )
        part_paths.append(p_out)

    merged_out = tmp_path / "merged-upscaled.mp4"
    ai_upscaler.concat_upscaled_video_parts(part_paths, merged_out, audio_source=src_video)
    assert merged_out.is_file()
    assert ai_upscaler.is_video_already_optimized(merged_out) is True

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames",
            "-show_entries", "stream=codec_type,width,height,nb_read_frames:format=duration",
            "-of", "json", str(merged_out),
        ],
        capture_output=True, text=True, check=True,
    )
    info = json.loads(probe.stdout)
    streams = info.get("streams") or []
    v_stream = next(s for s in streams if s.get("codec_type") == "video")
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    assert a_stream is not None, "Merged video must retain original continuous audio track"
    assert (int(v_stream["width"]), int(v_stream["height"])) == (640, 360)
    assert int(v_stream["nb_read_frames"]) == 90
    assert abs(float(info["format"]["duration"]) - 3.0) < 0.08


@pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="ffmpeg and ffprobe required for end-to-end resumable upscale test",
)
def test_end_to_end_resumable_part_upscale_cloud_manifest_and_image_full_file(tmp_path, monkeypatch):
    from PIL import Image
    from src.jobs.transfer_job import PROVIDERS, run_transfer
    from src.providers.base import BaseProvider
    import src.jobs.upscale_resume_pipeline as urp_mod

    monkeypatch.setenv("TEMP_DIR", str(tmp_path / "colab_jobs"))
    cloud_root = tmp_path / "cloud_drive"
    (cloud_root / "media").mkdir(parents=True, exist_ok=True)

    # Create real 36s @ 5fps (180 frames) 160x90 video with audio + 1 PNG image on Cloud
    ep1_cloud = cloud_root / "media" / "episode01.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=160x90:rate=5:duration=36",
            "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=44100:duration=36",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-g", "5",
            "-c:a", "aac", "-b:a", "96k",
            str(ep1_cloud),
        ],
        check=True,
    )
    ep3_cloud = cloud_root / "media" / "episode03.mp4"
    shutil.copy2(ep1_cloud, ep3_cloud)

    img_cloud = cloud_root / "media" / "poster.png"
    Image.new("RGB", (120, 120), color=(40, 90, 180)).save(img_cloud)

    class StatefulCloudProvider(BaseProvider):
        name = "statefulcloud"

        def _resolve(self, ref_or_id) -> Path:
            if isinstance(ref_or_id, dict):
                raw = str(ref_or_id.get("path") or ref_or_id.get("id") or "/")
            else:
                raw = str(ref_or_id or "/")
            rel = raw.strip().lstrip("/\\")
            return (cloud_root / rel) if rel else cloud_root

        async def validate_credentials(self, credentials):
            return {"ok": True}

        async def list_files(self, credentials, path_or_id):
            d = self._resolve(path_or_id)
            if not d.exists() or not d.is_dir():
                return {"items": []}
            out = []
            for child in sorted(d.iterdir()):
                rel_p = "/" + child.relative_to(cloud_root).as_posix()
                out.append({
                    "id": rel_p,
                    "path": rel_p,
                    "name": child.name,
                    "type": "folder" if child.is_dir() else "file",
                    "is_folder": child.is_dir(),
                    "size": child.stat().st_size if child.is_file() else 0,
                })
            return {"items": out}

        async def download_file(self, credentials, file_ref, local_path, progress):
            src_p = self._resolve(file_ref)
            if not src_p.is_file():
                raise FileNotFoundError(f"Cloud file missing: {src_p}")
            dest = (local_path / (file_ref.get("name") or src_p.name)) if (local_path.is_dir() or not local_path.suffix) else local_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_p, dest)
            progress.add_bytes(dest.stat().st_size, dest.stat().st_size, "download", dest.name)
            return dest

        async def upload_file(self, credentials, local_path, target_folder, progress):
            base_d = self._resolve(target_folder)
            rel = str(target_folder.get("relative_path") or local_path.name).replace("\\", "/").lstrip("/")
            dest = base_d / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local_path, dest)
            progress.add_bytes(dest.stat().st_size, dest.stat().st_size, "upload", dest.name)
            rel_id = "/" + dest.relative_to(cloud_root).as_posix()
            return {"id": rel_id, "path": rel_id, "name": dest.name, "size": dest.stat().st_size}

        async def replace_file(self, credentials, local_path, source_ref, progress):
            old_p = self._resolve(source_ref)
            new_name = str(source_ref.get("name") or local_path.name)
            dest = old_p.parent / new_name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if old_p.exists() and old_p != dest:
                old_p.unlink()
            shutil.copy2(local_path, dest)
            progress.add_bytes(dest.stat().st_size, dest.stat().st_size, "upload", dest.name)
            rel_id = "/" + dest.relative_to(cloud_root).as_posix()
            return {"id": rel_id, "path": rel_id, "name": dest.name}

        async def delete_item(self, credentials, item_ref):
            p = self._resolve(item_ref)
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif p.exists():
                p.unlink()
            return {"ok": True}

        delete_file = delete_item

    cloud_prov = StatefulCloudProvider()
    monkeypatch.setitem(PROVIDERS, "statefulcloud", cloud_prov)
    monkeypatch.setitem(urp_mod.PROVIDERS, "statefulcloud", cloud_prov)

    rendered_video_parts: list[tuple[str, int]] = []
    rendered_full_videos: list[str] = []
    rendered_images: list[str] = []
    interrupt_on_part2 = {"active": True}

    # Lightweight CPU stand-in for GPU neural loop that exercises the exact UpscalePartResumeController hooks + FFmpeg slicing & lossless concat
    def cpu_test_process_single_video(
        in_path,
        dest_dir,
        cfg,
        v_idx=1,
        total_videos=1,
        *,
        job_state=None,
        work_dir=None,
        cancel_check=None,
        on_frame_progress=None,
        file_entry=None,
        batch_files=None,
        part_resume_hooks=None,
    ):
        w, h, fps_str, fps_val, dur, est_frames, _ = ai_upscaler.get_video_metadata(in_path)
        out_w, out_h = 320, 180
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        out_filename = ai_upscaler.build_upscaled_video_name(in_path.name)
        final_output = dest_dir / out_filename
        use_parts = bool(part_resume_hooks is not None and cfg.get("upscale_strategy") == "part_resume")
        if not use_parts:
            rendered_full_videos.append(in_path.name)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(in_path), "-vf", f"scale={out_w}:{out_h}",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                    "-c:a", "copy",
                    *ai_upscaler.embed_video_optimization_metadata_args(),
                    str(final_output),
                ],
                check=True,
            )
            return final_output, "Success (Upscaled)", "1080p · 2xLiveActionV1_SPAN"

        plan_state = part_resume_hooks.prepare_plan(
            cur_input=in_path,
            out_filename=out_filename,
            orig_in_w=w,
            orig_in_h=h,
            in_w=w,
            in_h=h,
            did_pre_downscale=False,
            selected_model="2xLiveActionV1_SPAN",
            eff_denoise=0.4,
            target_resolution=cfg["target_resolution"],
            fps_str=fps_str,
            fps_val=fps_val,
            base_start_sec=0.0,
            eff_dur=dur,
            est_frames=est_frames or 0,
            cfg=cfg,
        )
        parts_plan = plan_state["parts_plan"]
        remaining = plan_state["remaining_parts"]
        parts_dir = Path(plan_state["parts_local_dir"])
        parts_dir.mkdir(parents=True, exist_ok=True)

        for p_spec in remaining:
            p_idx = int(p_spec["part_index"])
            if interrupt_on_part2["active"] and p_idx == 2:
                # Wait for Part 1 async Cloud upload + manifest write to finish before simulating disconnect
                for fut in list(part_resume_hooks._upload_futures):
                    fut.result()
                raise RuntimeError("Simulated Colab runtime disconnect during Part 2")
            rendered_video_parts.append((in_path.name, p_idx))
            p_file = parts_dir / f"part_{p_idx:04d}.mp4"
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{p_spec['start_sec']:.6f}",
                "-i", str(in_path),
            ]
            if not p_spec.get("is_last"):
                cmd += ["-frames:v", str(p_spec["frame_count"])]
            cmd += [
                "-vf", f"scale={out_w}:{out_h}",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-video_track_timescale", "90000",
                "-c:a", "aac", "-b:a", "96k", "-shortest",
                str(p_file),
            ]
            subprocess.run(cmd, check=True)
            part_resume_hooks.on_part_completed(p_file, p_spec, int(p_spec["frame_count"]))

        final_parts, _ = part_resume_hooks.finalize_parts()
        ai_upscaler.concat_upscaled_video_parts(final_parts, final_output, audio_source=in_path, work_dir=work_dir or dest_dir)
        part_resume_hooks.cleanup_local_workspace()
        return final_output, "Success (Upscaled)", f"1080p · 2xLiveActionV1_SPAN · {len(parts_plan)} parts"

    def cpu_test_process_single_image(in_path, dest_dir, cfg, i_idx=1, total_images=1, *, model_cache=None, job_state=None, cancel_check=None):
        rendered_images.append(in_path.name)
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        out_p = dest_dir / in_path.name
        with Image.open(in_path) as im:
            im.resize((240, 240)).save(out_p)
        return out_p, "Success (Upscaled)", "1080p · 2xLiveActionV1_SPAN"

    monkeypatch.setattr(ai_upscaler, "process_single_video", cpu_test_process_single_video)
    monkeypatch.setattr(ai_upscaler, "process_single_image", cpu_test_process_single_image)

    base_items = [
        {"id": "/media/poster.png", "path": "/media/poster.png", "name": "poster.png", "type": "file", "size": img_cloud.stat().st_size},
        {"id": "/media/episode01.mp4", "path": "/media/episode01.mp4", "name": "episode01.mp4", "type": "file", "size": ep1_cloud.stat().st_size},
    ]
    base_options = {
        "is_optimize_page": True,
        "optimize_image": True,
        "upscale": True,
        "target_resolution": "1080p",
        "upscale_strategy": "part_resume",
        "upscale_part_minutes": 0.25,  # 15s per part -> 3 parts for 36s video (75f + 75f + 30f)
        "upscale_resume_check": True,
        "upscale_auto_clean_parts": True,
        "confirm_action": "upload_new",
        "_auto_confirm_upload_new": True,
        "file_filter": {"enabled": True, "mode": "include", "categories": ["video", "image"], "formats": []},
        "cleanupAfterFinish": False,
    }

    # --- RUN 1: poster.png finishes full-file & uploads immediately; episode01.mp4 finishes Part 1 -> disconnects on Part 2 ---
    job_run1 = JobState(
        "job-part-resume-1",
        {
            "mode": "optimize",
            "is_optimize_page": True,
            "source": {"provider": "statefulcloud", "credentials": {"ok": True}, "items": list(base_items)},
            "target": {"provider": "statefulcloud", "credentials": {"ok": True}, "folder": {"id": "/media", "path": "/media"}},
            "options": dict(base_options),
        },
    )
    asyncio.run(run_transfer(job_run1))
    assert job_run1.status == "failed"
    assert rendered_images == ["poster.png"]
    assert (cloud_root / "media" / "results" / "poster.png").is_file(), "Completed image must be uploaded file-by-file before video fails"
    assert not (cloud_root / "media" / "poster__upscale_resume").exists(), "Images must NEVER create __upscale_resume folders"

    resume_dir = cloud_root / "media" / "episode01__upscale_resume"
    assert resume_dir.is_dir(), "Video part_resume must create <stem>__upscale_resume on Cloud"
    assert (resume_dir / "part_0001.mp4").is_file()
    assert (resume_dir / "_resume_manifest.json").is_file()
    manifest_run1 = json.loads((resume_dir / "_resume_manifest.json").read_text(encoding="utf-8"))
    assert manifest_run1["total_parts"] == 3
    assert [cp["part_index"] for cp in manifest_run1["completed_parts"]] == [1]
    assert rendered_video_parts == [("episode01.mp4", 1)]

    # --- RUN 2 (RESUME): Skips poster.png (pre_completed_items) AND skips Part 1 (from Cloud manifest), renders ONLY Parts 2 & 3 ---
    interrupt_on_part2["active"] = False
    rendered_video_parts.clear()
    rendered_images.clear()

    job_run2 = JobState(
        "job-part-resume-2",
        {
            "mode": "optimize",
            "is_optimize_page": True,
            "pre_completed_items": list(job_run1.completed_items),
            "pre_optimized_files": list(job_run1.optimized_files),
            "source": {"provider": "statefulcloud", "credentials": {"ok": True}, "items": list(base_items)},
            "target": {"provider": "statefulcloud", "credentials": {"ok": True}, "folder": {"id": "/media", "path": "/media"}},
            "options": dict(base_options),
        },
    )
    asyncio.run(run_transfer(job_run2))
    assert job_run2.status == "completed"
    assert rendered_images == [], "Already-completed poster.png must not be re-processed on job resume"
    assert rendered_video_parts == [("episode01.mp4", 2), ("episode01.mp4", 3)], "Part 1 must be reused from Cloud without re-upscaling!"

    final_ep1 = cloud_root / "media" / "results" / "episode01-upscaled.mp4"
    assert final_ep1.is_file()
    assert not resume_dir.exists(), "Temporary episode01__upscale_resume folder must be auto-cleaned after final upload"

    # Verify assembled episode01-upscaled.mp4 has exact 180 frames + audio + VaultBox_Optimized tag
    probe_ep1 = subprocess.run(
        [
            "ffprobe", "-v", "error", "-count_frames",
            "-show_entries", "stream=codec_type,nb_read_frames",
            "-of", "json", str(final_ep1),
        ],
        capture_output=True, text=True, check=True,
    )
    ep1_streams = json.loads(probe_ep1.stdout)["streams"]
    v_ep1 = next(s for s in ep1_streams if s["codec_type"] == "video")
    assert int(v_ep1["nb_read_frames"]) == 180
    assert any(s["codec_type"] == "audio" for s in ep1_streams)
    assert ai_upscaler.is_video_already_optimized(final_ep1) is True

    # --- RUN 3: Strategy "full_video" processes video in 1 full pass with zero __upscale_resume folder ---
    job_full = JobState(
        "job-full-video-3",
        {
            "mode": "optimize",
            "is_optimize_page": True,
            "source": {
                "provider": "statefulcloud",
                "credentials": {"ok": True},
                "items": [{"id": "/media/episode03.mp4", "path": "/media/episode03.mp4", "name": "episode03.mp4", "type": "file", "size": ep3_cloud.stat().st_size}],
            },
            "target": {"provider": "statefulcloud", "credentials": {"ok": True}, "folder": {"id": "/media", "path": "/media"}},
            "options": {**base_options, "upscale_strategy": "full_video"},
        },
    )
    asyncio.run(run_transfer(job_full))
    assert job_full.status == "completed"
    assert rendered_full_videos == ["episode03.mp4"]
    assert (cloud_root / "media" / "results" / "episode03-upscaled.mp4").is_file()
    assert not (cloud_root / "media" / "episode03__upscale_resume").exists()


def test_visual_model_picker_specs_bars_and_smart_preview_dom_contracts():
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")

    js = _read_colab_js()

    # 1. Verify Smart Sample Preview & Studio DOM controls exist (including Fullscreen, Hold-to-Compare & 60fps Stage)
    for dom_id in (
        "upscalePreviewCardWrap",
        "optUpscalePreviewCard",
        "optUpscalePreviewBeforeFull",
        "optUpscalePreviewCount",
        "optUpscalePreviewClipSec",
        "optUpscalePreviewTimestamps",
        "optUpscalePreviewSideBySide",
        "optUpscalePreviewPauseConfirm",
        "optUpscalePreviewStudioCard",
        "optPvStage",
        "optPvFsTopbar",
        "optPvFsSegTabs",
        "optPvFsViewModes",
        "optPvFsExitBtn",
        "optPvHoldBanner",
        "optPvHoldCompareBtn",
        "optPvFloatHoldBtn",
        "optPvFullscreenBtn",
        "optPvFloatFsBtn",
    ):
        assert f'id="{dom_id}"' in js, f"Missing Smart Preview control {dom_id} in Colab JS modules"

    # 2. Import AI_UPSCALE_MODEL_PRESET_OPTIONS / renderVisualModelPickerHtml / formatColabLogLineHtml and test in Node
    pickers_uri = json.dumps((REPO_ROOT / "frontend/static/js/features/colab/colab_pickers.js").as_uri())
    logs_uri = json.dumps((REPO_ROOT / "frontend/static/js/features/colab/colab_logs.js").as_uri())

    script = f"""
    import {{
      AI_UPSCALE_MODEL_PRESET_OPTIONS,
      AI_UPSCALE_MODEL_SPECS,
      getUpscaleModelSpec,
      renderVisualModelPickerHtml,
    }} from {pickers_uri};
    import {{ createColabLogs }} from {logs_uri};
    function escapeHtml(s) {{
      return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    }}
    const {{ formatColabLogLineHtml }} = createColabLogs({{
      $: () => null, api: async () => ({{}}), state: {{}}, escapeHtml, fmtSize: String, fmtSpeed: String,
      transferPercent: () => 0, loadJobs: () => {{}}, cs: {{}}, options: {{ colabErrorText: String }},
    }});

    if (AI_UPSCALE_MODEL_SPECS.length !== AI_UPSCALE_MODEL_PRESET_OPTIONS.length) {{
      throw new Error("Spec count mismatch with preset options");
    }}
    for (const opt of AI_UPSCALE_MODEL_PRESET_OPTIONS) {{
      const spec = getUpscaleModelSpec(opt);
      if (!spec || spec.value !== opt) {{
        throw new Error("Failed to map option: " + opt);
      }}
      if (!(spec.qualityPct >= 50 && spec.qualityPct <= 100)) {{
        throw new Error("Invalid qualityPct for " + spec.key);
      }}
      if (!(spec.timePct >= 5 && spec.timePct <= 100)) {{
        throw new Error("Invalid timePct for " + spec.key);
      }}
      if (!["fast", "medium", "heavy"].includes(spec.timeTier)) {{
        throw new Error("Invalid timeTier for " + spec.key);
      }}
    }}

    const htmlAuto = renderVisualModelPickerHtml("optUpscaleModelPreset", AI_UPSCALE_MODEL_PRESET_OPTIONS[0], {{ showInsightBar: true, includeSelect: false }});
    if (!htmlAuto.includes("vb-meter-fill quality") || !htmlAuto.includes("vb-meter-fill time-fast")) {{
      throw new Error("Missing visual quality/time bars in rendered model picker HTML");
    }}
    const htmlHeavy = renderVisualModelPickerHtml("optUpscaleModelPreset", "4xNomos8kSC", {{ showInsightBar: true, includeSelect: true }});
    if (!htmlHeavy.includes("is-heavy") || !htmlHeavy.includes("time-heavy")) {{
      throw new Error("Heavy model must render heavy warning insight bar and time-heavy bar");
    }}

    const pvLog = formatColabLogLineHtml("[PREVIEW] Hoàn tất 3 đoạn mẫu (4.20 MB trong 3.1s)");
    if (!pvLog.includes("tag-upscale") || !pvLog.includes("PREVIEW")) {{
      throw new Error("[PREVIEW] log line must render with tag-upscale badge");
    }}
    """
    subprocess.run([node, "--input-type=module"], input=script, text=True, check=True)


def test_preview_segment_planner_and_ffmpeg_clip_builders(tmp_path):
    # 1. Auto-spread 3 segments on a 120s video
    segs_3 = ai_upscaler.plan_preview_segments(120.0, count=3, clip_seconds=3.0, mode="auto_spread", fps_val=30.0)
    assert len(segs_3) == 3
    assert [s["index"] for s in segs_3] == [1, 2, 3]
    assert all(s["durationSec"] == 3.0 and s["frameCount"] == 90 for s in segs_3)
    assert segs_3[0]["startSec"] > 5.0 and segs_3[-1]["endSec"] < 115.0
    assert segs_3[0]["endSec"] < segs_3[1]["startSec"] < segs_3[2]["startSec"]

    # 2. Short 3.5s video requested with 4x5s segments -> clamps cleanly to 1 segment of 3.5s
    segs_short = ai_upscaler.plan_preview_segments(3.5, count=4, clip_seconds=5.0, mode="auto_spread", fps_val=24.0)
    assert len(segs_short) == 1
    assert segs_short[0]["startSec"] == 0.0
    assert segs_short[0]["durationSec"] == 3.5

    # 3. Custom timestamps parsing & clamping
    segs_custom = ai_upscaler.plan_preview_segments(
        60.0,
        count=3,
        clip_seconds=4.0,
        mode="custom_timestamps",
        custom_timestamps="00:00:05, 00:00:25, 00:02:00",
        fps_val=25.0,
    )
    assert len(segs_custom) == 3
    assert segs_custom[0]["startSec"] == 5.0
    assert segs_custom[1]["startSec"] == 25.0
    assert segs_custom[2]["startSec"] == 56.0  # clamped to 60 - 4

    # 4. Real FFmpeg extraction + Side-by-Side builder
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg/ffprobe not installed")

    src_vid = tmp_path / "src_360p.mp4"
    up_vid = tmp_path / "up_720p.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=size=640x360:rate=24:duration=6",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(src_vid),
        ],
        check=True,
    )
    orig_seg = tmp_path / "seg01_orig.mp4"
    ai_upscaler._extract_original_preview_segment(
        src_vid,
        orig_seg,
        start_sec=1.0,
        duration_sec=2.0,
        frame_count=48,
        fps_str="24",
        orig_w=640,
        orig_h=360,
        use_nvenc=False,
    )
    assert orig_seg.is_file() and orig_seg.stat().st_size > 1024

    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=24:duration=2",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            str(up_vid),
        ],
        check=True,
    )
    cmp_seg = tmp_path / "seg01_compare.mp4"
    ok_cmp = ai_upscaler._build_side_by_side_preview_clip(
        orig_seg, up_vid, cmp_seg, out_w=1280, out_h=720, use_nvenc=False
    )
    assert ok_cmp is True
    assert cmp_seg.is_file() and cmp_seg.stat().st_size > 1024


def test_preview_approval_workflow_ws_streaming_and_pc_auto_download(tmp_path, monkeypatch):
    import base64
    import zipfile
    import src.config as colab_cfg
    from src.server import resolve_safe_preview_file, transfer_confirm, manager as colab_srv_mgr
    from backend.app.colab.client import ColabJob, ColabManager
    import backend.app.core.config as app_cfg

    fake_jobs_dir = tmp_path / "colab_jobs"
    fake_dl_dir = tmp_path / "pc_downloads"
    fake_jobs_dir.mkdir(parents=True, exist_ok=True)
    fake_dl_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(colab_cfg, "JOBS_DIR", fake_jobs_dir)
    monkeypatch.setattr(app_cfg, "DOWNLOAD_DIR", fake_dl_dir)

    # 1. Option parsing & live alias sync on both Colab JobState and Backend ColabManager
    parsed = ai_upscaler.parse_upscale_options({
        "previewBeforeFull": True,
        "previewCount": 4,
        "previewClipSeconds": 5,
        "previewMode": "custom_timestamps",
        "previewTimestamps": "00:01:00, 00:02:30",
        "previewSideBySide": False,
        "previewPauseConfirm": True,
    })
    assert parsed["preview_before_full"] is True
    assert parsed["preview_count"] == 4
    assert parsed["preview_clip_seconds"] == 5.0
    assert parsed["preview_mode"] == "custom_timestamps"
    assert parsed["preview_timestamps"] == "00:01:00, 00:02:30"
    assert parsed["preview_side_by_side"] is False
    assert parsed["preview_pause_confirm"] is True

    # 2. Safe preview path resolution & traversal guard + confirm actions on Colab server
    pv_dir = fake_jobs_dir / "job_pv_1" / "previews" / "pack_01"
    pv_dir.mkdir(parents=True, exist_ok=True)
    orig_bytes = b"FAKE_MP4_ORIGINAL_" * 100
    up_bytes = b"FAKE_MP4_UPSCALED_" * 150
    (pv_dir / "clip_seg01_ORIGINAL.mp4").write_bytes(orig_bytes)
    (pv_dir / "clip_seg01_UPSCALED.mp4").write_bytes(up_bytes)

    resolved = resolve_safe_preview_file("job_pv_1", "pack_01", "clip_seg01_ORIGINAL.mp4")
    assert resolved.read_bytes() == orig_bytes
    with pytest.raises(FileNotFoundError):
        resolve_safe_preview_file("job_pv_1", "../pack_01", "clip_seg01_ORIGINAL.mp4")

    st_job = JobState("job_pv_1", {"options": {"upscale": True, "preview_before_full": True}})
    colab_srv_mgr.jobs["job_pv_1"] = st_job
    try:
        resp_regen = asyncio.run(transfer_confirm("job_pv_1", {
            "action": "preview_regenerate",
            "options": {"model_preset": "realesr-general-x4v3", "target_resolution": "2160p (4K)"},
        }))
        assert resp_regen["ok"] is True
        assert st_job.preview_action == "preview_regenerate"
        assert st_job.preview_event.is_set()
        assert st_job.payload["options"]["model_preset"] == "realesr-general-x4v3"
        assert st_job.payload["options"]["targetResolution"] == "2160p (4K)"
    finally:
        colab_srv_mgr.jobs.pop("job_pv_1", None)

    # 3. Backend ColabManager auto-downloads preview pack over Relay WebSocket chunks into PC Downloads folder & builds ZIP
    mgr = ColabManager()
    loc_job = ColabJob(
        id="job_pv_1",
        mode="optimize",
        file_id="f1",
        name="optimize: sample_movie.mp4",
        status="waiting_confirmation",
        progress=0.4,
        downloaded=0,
        total=0,
        speed=0,
        message="Waiting preview",
        output_path=None,
        remote_job_id="server:job_pv_1",
        relative_dir=None,
        drive_output_dir=None,
        account_id="acc1",
        created_at=1000.0,
        updated_at=1000.0,
        server_id="srv_test",
        options={"upscale": True, "preview_before_full": True},
    )
    mgr.jobs["job_pv_1"] = loc_job

    async def fake_server_send(message: dict, server_id: str, server: dict | None = None) -> None:
        assert message["action"] == "preview_download"
        req_id = message["requestId"]
        fn = message["payload"]["filename"]
        raw = (pv_dir / fn).read_bytes()
        q = mgr._pending_stream_waiters[req_id]
        # Send in 2 chunks to exercise multi-chunk base64 reassembly
        mid = len(raw) // 2
        await q.put({"type": "ai_stream_chunk", "requestId": req_id, "index": 0, "b64": base64.b64encode(raw[:mid]).decode("ascii")})
        await q.put({"type": "ai_stream_chunk", "requestId": req_id, "index": 1, "b64": base64.b64encode(raw[mid:]).decode("ascii")})
        await q.put({"type": "ai_stream_done", "requestId": req_id, "size": len(raw), "chunks": 2})

    monkeypatch.setattr(mgr, "_server_send", fake_server_send)

    incoming_up = {
        "active": True,
        "phase": "waiting_preview_approval",
        "previewPack": {
            "packId": "pack_01",
            "sourceName": "sample_movie.mp4",
            "origRes": "640x360",
            "inRes": "640x360",
            "outRes": "1920x1080",
            "targetResolution": "1080p",
            "model": "2xLiveActionV1_SPAN",
            "segments": [
                {
                    "index": 1,
                    "startSec": 10.0,
                    "endSec": 13.0,
                    "durationSec": 3.0,
                    "timeLabel": "00:10 - 00:13",
                    "originalFile": "clip_seg01_ORIGINAL.mp4",
                    "originalBytes": len(orig_bytes),
                    "upscaledFile": "clip_seg01_UPSCALED.mp4",
                    "upscaledBytes": len(up_bytes),
                    "compareFile": None,
                    "compareBytes": 0,
                }
            ],
        },
    }

    async def run_sync_and_verify() -> None:
        mgr._merge_upscale_progress(loc_job, incoming_up)
        sync_res = await mgr.sync_preview_pack("job_pv_1", "pack_01")
        assert sync_res["status"] == "synced"
        assert sync_res["filesDone"] == 2

        # Subsequent telemetry ticks without localSync MUST preserve synced localSync metadata!
        mgr._merge_upscale_progress(loc_job, incoming_up)
        preserved = loc_job.upscale_progress["previewPack"]["localSync"]
        assert preserved["status"] == "synced"
        assert Path(preserved["localDir"]).is_dir()

        f_orig = mgr.resolve_local_preview_file("job_pv_1", "pack_01", "clip_seg01_ORIGINAL.mp4")
        f_up = mgr.resolve_local_preview_file("job_pv_1", "pack_01", "clip_seg01_UPSCALED.mp4")
        assert f_orig is not None and f_orig.read_bytes() == orig_bytes
        assert f_up is not None and f_up.read_bytes() == up_bytes
        assert (Path(preserved["localDir"]) / "README_Preview_Info.txt").is_file()

        zip_p = await mgr.build_local_preview_zip("job_pv_1", "pack_01")
        assert zip_p.is_file()
        with zipfile.ZipFile(zip_p, "r") as zf:
            names = set(zf.namelist())
            assert "clip_seg01_ORIGINAL.mp4" in names
            assert "clip_seg01_UPSCALED.mp4" in names
            assert "README_Preview_Info.txt" in names

    asyncio.run(run_sync_and_verify())


def test_source_parent_folder_resolution_for_rating_tab_multi_subfolder_and_custom_dest(tmp_path, monkeypatch):
    """
    Verify that `results/` and `<stem>__upscale_resume/` are ALWAYS placed inside each source
    video's true parent folder on Drive/PikPak/TeraBox when `destination_mode == "source"`,
    even when queued from the Rating tab without `parent_id` or across multiple subfolders.
    """
    from unittest.mock import AsyncMock
    from backend.app import main as app_main
    from colab.src.jobs import transfer_job
    from colab.src.jobs.upscale_resume_pipeline import UpscalePartResumeController
    from colab.src.providers.drive import DriveProvider
    from colab.src.utils import image_optimizer

    # 1. Frontend JS: extractItemParentId + colabFileRef preserve parent_id & avoid stale currentFolderId()
    js = _read_colab_js()
    assert "function extractItemParentId(file)" in js
    assert 'targetFolder = currentFolderId() || "/"' not in js

    pickers_uri = json.dumps((REPO_ROOT / "frontend/static/js/features/colab/colab_pickers.js").as_uri())
    node_script = f"""
import {{ createColabPickers }} from {pickers_uri};
const {{ colabFileRef }} = createColabPickers({{
  $: () => null, api: async () => ({{}}), state: {{}}, escapeHtml: String, fmtSize: String, deps: {{}}, cs: {{}},
  currentProvider: () => "drive",
  activeAccountIdForProvider: () => "acc_1",
  accountProviderName: String,
  isAccountExpired: () => false,
  mergeAccountsById: () => {{}},
  teraboxRemotePath: (f) => f.path || f.id,
  currentFolderId: () => "",
  st: {{ normalizeOptimizePoolMode: (m) => m || "" }},
}});
const r1 = colabFileRef({{ id: "vid_1", name: "a.mp4", provider: "drive", parent_id: "id:sub_folder_A" }});
const r2 = colabFileRef({{ id: "vid_2", name: "b.mp4", provider: "drive", real_parent_id: "vault_real_parent_B" }});
const r3 = colabFileRef({{ id: "vid_3", name: "c.mp4", provider: "drive", parents: [{{ id: "parents_arr_C" }}] }});
const r4 = colabFileRef({{ id: "vid_4", name: "d.mp4", provider: "pikpak", parent_id: "*" }});
console.log(JSON.stringify({{ r1, r2, r3, r4 }}));
"""
    proc = subprocess.run(["node", "--input-type=module"], input=node_script, capture_output=True, text=True, check=True)
    parsed_refs = json.loads(proc.stdout.strip())
    assert parsed_refs["r1"]["parent_id"] == "sub_folder_A"
    assert parsed_refs["r1"]["meta"]["parent_id"] == "sub_folder_A"
    assert parsed_refs["r2"]["parent_id"] == "vault_real_parent_B"
    assert parsed_refs["r3"]["parent_id"] == "parents_arr_C"
    assert "parent_id" not in parsed_refs["r4"]

    # 2. Backend _with_colab_credentials enriches missing parent_id for Rating-tab Drive items
    fake_drive_svc = type("FakeDriveSvc", (), {"get_file": AsyncMock(return_value={"id": "drv_rated_1", "parent_id": "drv_parent_from_rating"})})()
    monkeypatch.setattr(app_main, "drive_provider", lambda: fake_drive_svc)
    monkeypatch.setattr(app_main, "_fresh_colab_credentials", AsyncMock(return_value={"access_token": "tok_drv"}))

    raw_payload = {
        "mode": "optimize",
        "source": {
            "provider": "drive",
            "accountId": "acc_drv",
            "items": [{"id": "drv_rated_1", "name": "rated_clip.mp4", "type": "file", "provider": "drive", "accountId": "acc_drv"}],
        },
        "target": {
            "provider": "drive",
            "accountId": "acc_drv",
            "folder": {"id": "/", "path": "/"},
        },
        "options": {
            "optimize_image": True,
            "upscale": True,
            "destination_mode": "source",
        },
    }
    enriched_payload = asyncio.run(app_main._with_colab_credentials(raw_payload))
    assert enriched_payload["source"]["items"][0]["parent_id"] == "drv_parent_from_rating"
    assert enriched_payload["target"]["folder"]["id"] == "drv_parent_from_rating"

    # 3. Colab DriveProvider.resolve_item_parent_id supports OAuth v3, Web Session, and per-account cache
    drv = DriveProvider()
    api_calls: list[str] = []

    async def fake_oauth_req(creds, method, url, **kw):
        api_calls.append(url)
        return type("Resp", (), {"json": lambda self: {"parents": ["oauth_parent_xyz"]}})()

    monkeypatch.setattr(drv, "_request", fake_oauth_req)
    creds_oauth = {"account_id": "acc_oauth_test", "access_token": "ya29.test"}

    async def verify_drive_lookup():
        p_first = await drv.resolve_item_parent_id(creds_oauth, {"id": "file_no_parent_1"})
        p_cached = await drv.resolve_item_parent_id(creds_oauth, {"id": "file_no_parent_1"})
        assert p_first == "oauth_parent_xyz"
        assert p_cached == "oauth_parent_xyz"
        assert len(api_calls) == 1

    asyncio.run(verify_drive_lookup())

    # 4. End-to-End Colab run_transfer:
    #    - Rating-tab items with NO parent_id dynamically resolve to their Drive subfolders (`folder_A` & `folder_B`)
    #    - Both `<stem>__upscale_resume` parts/manifest AND `results/<stem>-upscaled.mp4` land in `folder_A` / `folder_B` (NEVER `/`)
    #    - `destination_mode == "custom"` overrides and routes everything to `custom_dest_999`
    parent_map = {
        "vid_id_A": "drive_folder_A",
        "vid_id_B": "drive_folder_B",
    }

    class FakeDriveCloud:
        def __init__(self):
            self.uploads: list[tuple[str, str]] = []
            self.deletes: list[dict] = []

        async def resolve_item_parent_id(self, credentials, item):
            return parent_map.get(str(item.get("id") or ""))

        async def list_files(self, credentials, path_or_id):
            return {"items": []}

        async def download_file(self, credentials, file_ref, local_dir: Path, progress):
            dest = local_dir / str(file_ref.get("name") or "video.mp4")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"0" * 4096)
            return dest

        async def upload_file(self, credentials, local_path: Path, target_ref: dict, progress):
            folder_id = str(target_ref.get("id") or target_ref.get("path") or "")
            rel_p = str(target_ref.get("relative_path") or local_path.name)
            self.uploads.append((folder_id, rel_p))
            return {"id": f"up_{len(self.uploads)}", "name": local_path.name}

        async def delete_item(self, credentials, file_ref: dict):
            self.deletes.append(dict(file_ref))
            return {"ok": True}

    def fake_optimize_with_part_resume(input_dir: Path, output_dir: Path, options: dict, job_state, cancel_check=None, part_resume_factory=None):
        results = []
        for vid in sorted(input_dir.rglob("*.mp4")):
            rel = vid.relative_to(input_dir)
            assert part_resume_factory is not None
            ctrl: UpscalePartResumeController = part_resume_factory(vid, rel)
            plan = ctrl.prepare_plan(
                cur_input=vid,
                out_filename=f"{vid.stem}-upscaled.mp4",
                orig_in_w=640,
                orig_in_h=360,
                in_w=640,
                in_h=360,
                did_pre_downscale=False,
                selected_model="2xLiveActionV1_SPAN",
                eff_denoise=0.3,
                target_resolution="1080p",
                fps_str="30/1",
                fps_val=30.0,
                base_start_sec=0.0,
                eff_dur=420.0,
                est_frames=12600,
                cfg=ai_upscaler.parse_upscale_options(options),
            )
            assert plan["enabled"] is True
            for p_spec in plan["remaining_parts"]:
                p_file = plan["parts_local_dir"] / p_spec["file_name"]
                p_file.write_bytes(b"P" * 2048)
                ctrl.on_part_completed(p_file, p_spec, int(p_spec["frame_count"]))
            ordered_parts, space_saved = ctrl.finalize_parts()
            assert not space_saved and len(ordered_parts) >= 2
            out_f = output_dir / f"{vid.stem}-upscaled.mp4"
            out_f.parent.mkdir(parents=True, exist_ok=True)
            out_f.write_bytes(b"FINAL_MP4_DATA")
            ctrl.cleanup_local_workspace()
            results.append({
                "name": out_f.name,
                "source_name": vid.name,
                "original_size": 4096,
                "optimized_size": out_f.stat().st_size,
                "status": "Success (Upscaled)",
                "quality": "2xLiveActionV1_SPAN",
                "mode": "upscale",
            })
        return results

    fake_cloud_source = FakeDriveCloud()
    monkeypatch.setitem(transfer_job.PROVIDERS, "drive", fake_cloud_source)
    monkeypatch.setattr(image_optimizer, "optimize_directory", fake_optimize_with_part_resume)

    job_source_mode = JobState(
        "test-rating-subfolder-source",
        {
            "source": {
                "provider": "drive",
                "accountId": "acc_1",
                "credentials": {"access_token": "tok"},
                # Simulated Rating-tab queue items: NO parent_id and NO path, job target folder is "/"
                "items": [
                    {"id": "vid_id_A", "name": "alpha.mp4", "type": "file", "provider": "drive", "accountId": "acc_1"},
                    {"id": "vid_id_B", "name": "beta.mp4", "type": "file", "provider": "drive", "accountId": "acc_1"},
                ],
            },
            "target": {
                "provider": "drive",
                "accountId": "acc_1",
                "credentials": {"access_token": "tok"},
                "folder": {"id": "/", "path": "/"},
            },
            "options": {
                "optimize_image": True,
                "upscale": True,
                "upscale_strategy": "part_resume",
                "upscale_part_minutes": 3.0,
                "upscale_auto_clean_parts": False,
                "destination_mode": "source",
                "confirm_action": "upload_new",
                "cleanupAfterFinish": True,
            },
        },
    )
    asyncio.run(transfer_job.run_transfer(job_source_mode))
    assert job_source_mode.status == "completed", job_source_mode.error

    # Check every single upload: NO upload may target "/" or "root"!
    assert all(fid not in {"", "/", "root"} for fid, _ in fake_cloud_source.uploads), fake_cloud_source.uploads
    alpha_uploads = [(fid, rel) for fid, rel in fake_cloud_source.uploads if "alpha" in rel]
    beta_uploads = [(fid, rel) for fid, rel in fake_cloud_source.uploads if "beta" in rel]
    assert any(rel.startswith("alpha__upscale_resume/part_0001.mp4") for _, rel in alpha_uploads)
    assert ("drive_folder_A", "results/alpha-upscaled.mp4") in alpha_uploads
    assert all(fid == "drive_folder_A" for fid, _ in alpha_uploads)

    assert any(rel.startswith("beta__upscale_resume/part_0001.mp4") for _, rel in beta_uploads)
    assert ("drive_folder_B", "results/beta-upscaled.mp4") in beta_uploads
    assert all(fid == "drive_folder_B" for fid, _ in beta_uploads)

    # Now verify `destination_mode == "custom"` routes everything to custom folder
    fake_cloud_custom = FakeDriveCloud()
    monkeypatch.setitem(transfer_job.PROVIDERS, "drive", fake_cloud_custom)
    job_custom_mode = JobState(
        "test-rating-subfolder-custom",
        {
            "source": {
                "provider": "drive",
                "accountId": "acc_1",
                "credentials": {"access_token": "tok"},
                "items": [
                    {"id": "vid_id_A", "name": "alpha.mp4", "type": "file", "provider": "drive", "accountId": "acc_1"},
                ],
            },
            "target": {
                "provider": "drive",
                "accountId": "acc_1",
                "credentials": {"access_token": "tok"},
                "folder": {"id": "custom_dest_999", "path": "custom_dest_999"},
            },
            "options": {
                "optimize_image": True,
                "upscale": True,
                "upscale_strategy": "part_resume",
                "upscale_part_minutes": 3.0,
                "upscale_auto_clean_parts": False,
                "destination_mode": "custom",
                "custom_destination_path": "custom_dest_999",
                "confirm_action": "upload_new",
                "cleanupAfterFinish": True,
            },
        },
    )
    asyncio.run(transfer_job.run_transfer(job_custom_mode))
    assert job_custom_mode.status == "completed", job_custom_mode.error
    assert ("custom_dest_999", "results/alpha-upscaled.mp4") in fake_cloud_custom.uploads
    assert all(fid == "custom_dest_999" for fid, _ in fake_cloud_custom.uploads)


def test_joint_restoration_hardsub_letterbox_immunity_and_4x_span_selection():
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(2026)

    # 1. Build a blurry Fake-1080p 2.39:1 letterboxed frame WITH:
    #    - Top & bottom black cinema bars (138px each -> razor-sharp horizontal black/content seams)
    #    - Razor-sharp white/black stroked hardsub in the bottom 15% of the active image
    #    - Razor-sharp TV logo in the top-right corner
    #    - Floating crisp watermark text right in the center
    low_scene = Image.fromarray(rng.integers(35, 210, size=(150, 320), dtype=np.uint8)).resize((1920, 804), Image.BICUBIC)
    frame_1080 = np.zeros((1080, 1920), dtype=np.uint8)
    frame_1080[138:942, :] = np.asarray(low_scene, dtype=np.uint8)

    # Burn crisp top-right corner logo inside active picture
    frame_1080[160:220, 1740:1890:2] = 250
    frame_1080[160:220, 1741:1890:2] = 15

    # Burn crisp bottom hardsub inside active picture
    frame_1080[840:910, 460:1460:2] = 255
    frame_1080[840:910, 461:1460:2] = 10

    # Burn floating crisp watermark in the center (covering ~5% of central ROI)
    frame_1080[510:550, 880:1040:2] = 245
    frame_1080[510:550, 881:1040:2] = 20

    hf_sub, dr_sub, gm_sub = ai_upscaler.measure_frame_sharpness_metrics(frame_1080)
    assert gm_sub >= 2.0
    assert dr_sub < 0.585, f"Hardsubs/letterbox/watermark must not mask blurry Fake-1080p: dr={dr_sub:.3f}, hf={hf_sub:.3f}"

    ew_sub, eh_sub, did_sub, _ = ai_upscaler.resolve_pre_downscale_dims(
        1920, 1080, "auto (Tự phát hiện HD giả / video mờ)", lambda: (hf_sub, dr_sub, gm_sub)
    )
    assert did_sub is True
    assert (ew_sub, eh_sub) in ((640, 360), (854, 480))

    # 2. Blurry Fake-360p (240p stretched to 640x360) is also caught and condensed to 480x270
    fake_360 = np.asarray(
        Image.fromarray(rng.integers(30, 220, size=(120, 214), dtype=np.uint8)).resize((640, 360), Image.BILINEAR),
        dtype=np.uint8,
    )
    m_f360 = ai_upscaler.measure_frame_sharpness_metrics(fake_360)
    ew_360, eh_360, did_360, _ = ai_upscaler.resolve_pre_downscale_dims(640, 360, "auto", lambda: m_f360)
    assert (ew_360, eh_360, did_360) == (480, 270, True)

    # Genuine crisp 360p stays untouched at 640x360
    sharp_360 = rng.integers(20, 235, size=(360, 640), dtype=np.uint8)
    m_s360 = ai_upscaler.measure_frame_sharpness_metrics(sharp_360)
    assert ai_upscaler.resolve_pre_downscale_dims(640, 360, "auto", lambda: m_s360)[:3] == (640, 360, False)

    # 3. 4x SPAN Joint Restoration model selection on optically soft & restored videos + adaptive deblur strength
    m_soft_4x, _, _ = ai_upscaler.choose_auto_model(
        640, 360, "1080p", 1800, 0.09, "Tesla T4", 0.4, sharpness_metrics=(0.74, 0.60, 8.0)
    )
    assert m_soft_4x == "4xNomosUni_span_multijpg"

    assert ai_upscaler.compute_deblur_assist_strength(did_pre_downscale=False, sharpness_metrics=(0.95, 0.72, 12.0)) == 0.0
    s_soft = ai_upscaler.compute_deblur_assist_strength(did_pre_downscale=False, sharpness_metrics=(0.68, 0.61, 10.0))
    s_rest = ai_upscaler.compute_deblur_assist_strength(did_pre_downscale=True, sharpness_metrics=(0.52, 0.44, 10.0))
    assert 0.25 <= s_soft <= 0.48
    assert s_rest == 0.48


def test_halo_free_gpu_joint_deblur_conditioning_invariants():
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    # Construct a blurry 4-pixel horizontal ramp [0.10 .. 0.90] with tiny mosquito noise (+/- 0.004) in flat areas
    ramp_1d = torch.tensor([0.10] * 16 + [0.22, 0.42, 0.62, 0.80] + [0.90] * 16, dtype=torch.float32)
    x_blur = ramp_1d.view(1, 1, 1, -1).expand(1, 3, 64, 36).clone()
    # Add sub-threshold mosquito noise (0.004 < noise_gate=0.010) in the flat left plateau
    x_blur[:, :, ::2, 2:10] += 0.004
    x_cond = ai_upscaler.apply_joint_deblur_conditioning(x_blur, strength=0.45, noise_gate=0.010)

    # Invariant A: Zero overshoot / undershoot beyond local 3x3 neighborhood [min, max]
    y_in = x_blur[:, 0:1] * 0.2126 + x_blur[:, 1:2] * 0.7152 + x_blur[:, 2:3] * 0.0722
    y_out = x_cond[:, 0:1] * 0.2126 + x_cond[:, 1:2] * 0.7152 + x_cond[:, 2:3] * 0.0722
    y_max = F.max_pool2d(y_in, 3, 1, 1) + 1e-5
    y_min = -F.max_pool2d(-y_in, 3, 1, 1) - 1e-5
    assert bool((y_out <= y_max).all() and (y_out >= y_min).all()), "Deblur conditioning must never produce ringing halos!"

    # Invariant B: Sub-threshold mosquito noise in flat regions is NOT amplified
    assert torch.allclose(x_cond[:, :, :, 3:9], x_blur[:, :, :, 3:9], atol=1e-5)

    # Invariant C: Transition ramp steepens measurably (shoulder rises & foot drops)
    assert float(y_out[0, 0, 32, 16]) < float(y_in[0, 0, 32, 16]) - 0.015
    assert float(y_out[0, 0, 32, 19]) > float(y_in[0, 0, 32, 19]) + 0.015


def test_high_end_gpu_tiers_sota_models_and_quality_options():
    # 1. Verify all new SOTA models exist in MODEL_ZOO and map cleanly
    expected_sota = (
        "4xNomosWebPhoto_RealPLKSR",
        "4xRealWebPhoto_v4_dat2",
        "4xNomosUniDAT2_multijpg_ldl_sharp",
        "4xNomos8kHAT-L_otf",
    )
    for k in expected_sota:
        assert k in ai_upscaler.MODEL_ZOO
        assert k in ai_upscaler.MODEL_PRESET_OPTIONS
        assert ai_upscaler.normalize_model_preset_key(f"{k} (Description)") == k

    for k in ("4xRealWebPhoto_v4_dat2", "4xNomosUniDAT2_multijpg_ldl_sharp", "4xNomos8kHAT-L_otf"):
        assert k in ai_upscaler.TRANSFORMER_MODELS
        assert k in ai_upscaler.HEAVY_MODELS
    assert "4xNomosWebPhoto_RealPLKSR" not in ai_upscaler.TRANSFORMER_MODELS
    assert "4xNomosWebPhoto_RealPLKSR" not in ai_upscaler.HEAVY_MODELS

    # 2. CUDA GPU tier profiling: T4 (standard) vs L4 (pro) vs A100 40GB / H100 80GB (ultra)
    t4 = ai_upscaler.detect_cuda_tier_profile("Tesla T4", 15 * 1024**3, cc_major=7, cc_minor=5)
    assert t4["tier"] == "standard"
    assert t4["supportsBf16"] is False
    assert t4["supportsTf32"] is False
    assert t4["batchCaps"] == {"heavy": 8, "x4": 16, "x2": 20}
    assert t4["imageNoTileMaxPx"] == 1280 * 1280

    l4 = ai_upscaler.detect_cuda_tier_profile("NVIDIA L4", 24 * 1024**3, cc_major=8, cc_minor=9)
    assert l4["tier"] == "pro"
    assert l4["isFastGpu"] is True
    assert l4["supportsBf16"] is True
    assert l4["supportsTf32"] is True
    assert l4["isAdaOrHopper"] is True
    assert l4["batchCaps"] == {"heavy": 12, "x4": 24, "x2": 32}
    assert l4["imageNoTileMaxPx"] == 2560 * 1440

    a100 = ai_upscaler.detect_cuda_tier_profile("NVIDIA A100-SXM4-40GB", 40 * 1024**3, cc_major=8, cc_minor=0)
    assert a100["tier"] == "ultra"
    assert a100["supportsBf16"] is True
    assert a100["batchCaps"] == {"heavy": 20, "x4": 36, "x2": 48}
    assert a100["pinnedInGb"] == 4.5

    h100 = ai_upscaler.detect_cuda_tier_profile("NVIDIA H100 80GB HBM3", 80 * 1024**3, cc_major=9, cc_minor=0)
    assert h100["tier"] == "ultra"
    assert h100["isAdaOrHopper"] is True
    assert h100["batchCaps"] == {"heavy": 28, "x4": 48, "x2": 64}
    assert h100["imageNoTileMaxPx"] == 3840 * 2160

    g4 = ai_upscaler.detect_cuda_tier_profile("NVIDIA RTX PRO 6000 Blackwell Server Edition", 96 * 1024**3, cc_major=12, cc_minor=0)
    assert g4["tier"] == "ultra"
    assert g4["supportsBf16"] is True
    assert g4["supportsTf32"] is True
    assert g4["isAdaOrHopper"] is True
    assert g4["batchCaps"] == {"heavy": 32, "x4": 56, "x2": 72}
    assert g4["pinnedInGb"] == 6.0
    assert g4["imageNoTileMaxPx"] == 4096 * 2160
    assert ai_upscaler.detect_cuda_tier_profile("NVIDIA RTX PRO 6000 Blackwell Server Edition", 0)["tier"] == "ultra"

    # 3. Quality-tier auto model scaling for higher-end GPUs while preserving T4 defaults
    m_t4, _, _ = ai_upscaler.choose_auto_model(
        640, 360, "1080p", 1800, 0.08, "Tesla T4", 0.4, quality_tier="auto"
    )
    assert m_t4 == "realesr-general-x4v3"

    m_l4, _, _ = ai_upscaler.choose_auto_model(
        640, 360, "1080p", 1800, 0.08, "NVIDIA L4", 0.4, quality_tier="auto"
    )
    assert m_l4 == "4xNomosWebPhoto_RealPLKSR"

    m_a100_short_restore, _, _ = ai_upscaler.choose_auto_model(
        640, 360, "1080p", 2400, 0.05, "NVIDIA A100", 0.4, is_restoration=True, quality_tier="auto"
    )
    assert m_a100_short_restore == "4xRealWebPhoto_v4_dat2"

    m_h100_photo, _, _ = ai_upscaler.choose_auto_model(
        640, 360, "2160p (4K)", 1, 0.12, "NVIDIA H100", 0.4, quality_tier="auto"
    )
    assert m_h100_photo == "4xNomos8kHAT-L_otf"

    m_h100_2x_restore, _, _ = ai_upscaler.choose_auto_model(
        1280, 720, "1440p (2K)", 3600, 0.06, "NVIDIA H100", 0.4, quality_tier="auto"
    )
    assert m_h100_2x_restore == "2xNomosUni_esrgan_multijpg"

    # Explicit quality_tier="ultra" works regardless of GPU
    m_forced_ultra, _, _ = ai_upscaler.choose_auto_model(
        640, 360, "1080p", 1, 0.12, "Tesla T4", 0.4, quality_tier="ultra"
    )
    assert m_forced_ultra == "4xNomos8kHAT-L_otf"

    # 4. Option parsing & UI wiring checks
    parsed_def = ai_upscaler.parse_upscale_options({})
    assert parsed_def["quality_tier"] == "auto"
    parsed_ultra = ai_upscaler.parse_upscale_options({
        "quality_tier": "ultra (Cực đại — Transformer DAT2 / HAT-L)",
    })
    assert parsed_ultra["quality_tier"] == "ultra"

    colab_js = _read_colab_js()
    assert "AI_UPSCALE_QUALITY_TIER_OPTIONS" in colab_js
    assert "optUpscaleQualityTier" in colab_js
    assert "quality_tier: upQualityTier" in colab_js
    assert "4xNomosWebPhoto_RealPLKSR" in colab_js
    assert "4xNomos8kHAT-L_otf" in colab_js












