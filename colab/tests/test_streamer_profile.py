from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
COLAB_ROOT = REPO_ROOT / "colab"
for p in (str(REPO_ROOT), str(COLAB_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.utils import ai_upscaler, streamer_profile


def _make_sample_image(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (128, 128)) -> None:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = color
    # Add high-frequency pattern so Laplacian sharpness > 0
    arr[20:100:4, 20:100:4] = (240, 220, 210)
    Image.fromarray(arr, mode="RGB").save(path, format="PNG")


def test_streamer_profile_crud_and_build(tmp_path: Path):
    profiles_dir = tmp_path / "profiles"
    ref1 = tmp_path / "clip_ref_1.png"
    ref2 = tmp_path / "clip_ref_2.png"
    _make_sample_image(ref1, (120, 95, 85))
    _make_sample_image(ref2, (130, 105, 95))

    manifest = streamer_profile.build_streamer_profile_from_videos(
        "Streamer Alpha 2026",
        [ref1, ref2],
        profiles_dir=profiles_dir,
        max_samples_per_video=4,
    )
    pid = manifest["profile_id"]
    assert pid == "streamer_alpha_2026"
    assert manifest["has_color_profile"] is True
    assert manifest["kept_sharp_frames"] >= 2

    listed = streamer_profile.list_streamer_profiles(profiles_dir=profiles_dir)
    assert len(listed) == 1
    assert listed[0]["profile_id"] == pid

    loaded_meta = streamer_profile.get_streamer_profile(pid, profiles_dir=profiles_dir)
    assert loaded_meta is not None
    assert "color_profile" in loaded_meta
    assert len(loaded_meta["color_profile"]["rgb_mean"]) == 3

    rt = streamer_profile.load_streamer_profile_runtime(pid, profiles_dir=profiles_dir)
    assert rt is not None
    assert rt["profile_id"] == pid

    assert streamer_profile.delete_streamer_profile(pid, profiles_dir=profiles_dir) is True
    assert streamer_profile.list_streamer_profiles(profiles_dir=profiles_dir) == []


def test_empty_profile_creation_and_incremental_append(tmp_path: Path):
    profiles_dir = tmp_path / "profiles"
    empty = streamer_profile.create_empty_streamer_profile(
        "Streamer Incremental",
        note="Cam 1080p",
        profiles_dir=profiles_dir,
    )
    pid = empty["profile_id"]
    assert pid == "streamer_incremental"
    assert empty["face_bank_count"] == 0
    assert empty["has_color_profile"] is False

    ref1 = tmp_path / "part1.png"
    ref2 = tmp_path / "part2.png"
    _make_sample_image(ref1, (100, 80, 70))
    _make_sample_image(ref2, (160, 140, 130))

    m1 = streamer_profile.build_streamer_profile_from_videos(
        "Streamer Incremental", [ref1], profile_id=pid, profiles_dir=profiles_dir, append=True
    )
    assert m1["source_videos"] == ["part1.png"]
    m2 = streamer_profile.build_streamer_profile_from_videos(
        "Streamer Incremental", [ref2], profile_id=pid, profiles_dir=profiles_dir, append=True
    )
    assert m2["source_videos"] == ["part1.png", "part2.png"]
    assert m2["kept_sharp_frames"] >= m1["kept_sharp_frames"]


def test_angle_balanced_face_bank_and_presampled_frames(tmp_path: Path):
    # 10 center (high sharp), 2 left, 2 right -> quota=2 per bucket for max_face_bank=6
    candidates = [
        *[{"sharpness": 100.0 - i, "bucket": "center", "id": f"c{i}"} for i in range(10)],
        *[{"sharpness": 40.0 - i, "bucket": "left", "id": f"l{i}"} for i in range(2)],
        *[{"sharpness": 35.0 - i, "bucket": "right", "id": f"r{i}"} for i in range(2)],
    ]
    picked = streamer_profile.select_angle_balanced_faces(candidates, max_face_bank=6)
    assert len(picked) == 6
    buckets = [x["bucket"] for x in picked]
    assert buckets.count("center") == 2
    assert buckets.count("left") == 2
    assert buckets.count("right") == 2

    # Pre-sampled remote frames can build a profile with 0 local video files
    profiles_dir = tmp_path / "profiles"
    fake_frame = np.full((64, 64, 3), 120, dtype=np.uint8)
    fake_frame[10:50:3, 10:50:3] = (230, 210, 200)
    manifest = streamer_profile.build_streamer_profile_from_videos(
        "Streamer Remote",
        [],
        profiles_dir=profiles_dir,
        pre_sampled_items=[("vod_3h.mp4", [fake_frame, fake_frame, fake_frame])],
    )
    assert manifest["source_videos"] == ["vod_3h.mp4"]
    assert manifest["kept_sharp_frames"] == 3


def test_streamer_profile_zip_pack_unpack_and_vaultdata_pool_injection(tmp_path: Path):
    profiles_dir = tmp_path / "profiles"
    ref1 = tmp_path / "clip_ref.png"
    _make_sample_image(ref1, (140, 110, 95))
    manifest = streamer_profile.build_streamer_profile_from_videos(
        "Streamer VaultData",
        [ref1],
        profiles_dir=profiles_dir,
        max_samples_per_video=2,
    )
    pid = manifest["profile_id"]
    updated = streamer_profile.update_streamer_profile_manifest(
        pid,
        {"storage_location": "vaultdata", "vaultdata_bundle": f"{pid}__streamer_profile.zip"},
        profiles_dir=profiles_dir,
    )
    assert updated is not None and updated["storage_location"] == "vaultdata"

    bundle_zip = tmp_path / f"{pid}__streamer_profile.zip"
    streamer_profile.pack_streamer_profile_zip(pid, bundle_zip, profiles_dir=profiles_dir)
    assert bundle_zip.is_file() and bundle_zip.stat().st_size > 0

    restored_dir = tmp_path / "restored_profiles"
    restored = streamer_profile.unpack_streamer_profile_zip(bundle_zip, profiles_dir=restored_dir)
    assert restored["profile_id"] == pid
    assert (restored_dir / pid / "color_profile.json").is_file()
    assert (restored_dir / pid / "manifest.json").is_file()

    # Verify backend _inject_vaultdata_pool_for_spatial recognizes build_streamer_profile
    client_py = (REPO_ROOT / "backend" / "app" / "colab" / "client.py").read_text(encoding="utf-8")
    assert "build_streamer_profile" in client_py


def test_temporal_blend_and_color_alignment():
    torch = pytest.importorskip("torch")

    prev = torch.full((1, 3, 32, 32), 0.2, dtype=torch.float32)
    cur = torch.full((1, 3, 32, 32), 0.24, dtype=torch.float32)
    # Fast-moving block in top-left corner (diff = 0.6 >> threshold 0.08)
    cur[:, :, :8, :8] = 0.8

    blended, next_prev = streamer_profile.apply_temporal_frame_blend(cur, prev, strength=0.5, motion_threshold=0.08)
    # Static region should be smoothed toward prev
    assert float(blended[0, 0, 20, 20]) < 0.235
    # Fast-moving region should stay sharp at ~0.8 (no ghosting)
    assert float(blended[0, 0, 2, 2]) == pytest.approx(0.8, abs=1e-4)
    assert next_prev is not None

    # Color alignment shifts dark frame toward brighter reference mean
    dark = torch.full((1, 3, 32, 32), 0.2, dtype=torch.float32)
    dark[:, :, :16, :16] = 0.3
    color_prof = {"rgb_mean": [0.6, 0.55, 0.5], "rgb_std": [0.1, 0.1, 0.1]}
    aligned = streamer_profile.apply_color_profile_alignment(dark, color_prof, strength=0.5)
    assert float(aligned.mean()) > float(dark.mean()) + 0.1


def test_identity_guard_skips_non_matching_faces(monkeypatch):
    torch = pytest.importorskip("torch")

    # Profile embedding points along axis 0
    ref_emb = np.zeros((1, 128), dtype=np.float32)
    ref_emb[0, 0] = 1.0
    profile_rt = {"face_embeddings": ref_emb}

    # Orthogonal face embedding (sim = 0.0 < threshold 0.42) -> must NOT be modified
    guest_emb = np.zeros(128, dtype=np.float32)
    guest_emb[1] = 1.0

    monkeypatch.setattr(
        streamer_profile,
        "_detect_faces_and_embeddings",
        lambda frame_u8, insight_app=None: [
            {"bbox": (4, 4, 28, 28), "embedding": guest_emb, "bucket": "center", "yaw": 0.0}
        ],
    )

    inp = torch.rand((1, 3, 32, 32), dtype=torch.float32)
    out = streamer_profile.restore_faces_with_profile_identity(
        inp, profile_rt, reference_strength=0.8, sim_threshold=0.42
    )
    assert torch.allclose(inp, out)


def test_parse_upscale_options_streamer_profile_fields():
    parsed = ai_upscaler.parse_upscale_options(
        {
            "streamerProfileId": "streamer_a_2026",
            "referenceStrength": 0.8,
            "colorMatchStrength": 0.45,
            "temporalSmooth": 0.3,
            "extremeLoraRecovery": True,
        }
    )
    assert parsed["streamer_profile_id"] == "streamer_a_2026"
    assert parsed["reference_strength"] == pytest.approx(0.8)
    assert parsed["color_match_strength"] == pytest.approx(0.45)
    assert parsed["temporal_smooth"] == pytest.approx(0.3)
    assert parsed["extreme_lora_recovery"] is True

    parsed_none = ai_upscaler.parse_upscale_options({"streamer_profile_id": "none"})
    assert parsed_none["streamer_profile_id"] == ""


def test_frontend_and_api_wiring_present():
    creator_js = (REPO_ROOT / "frontend" / "static" / "js" / "features" / "colab" / "colab_optimize_creator.js").read_text(encoding="utf-8")
    assert "optUpscaleStreamerProfile" in creator_js
    assert "btnCreateStreamerProfileFromJob" in creator_js
    assert "/api/colab/streamer-profiles" in creator_js
    assert "build_streamer_profile" in creator_js

    backend_main = (REPO_ROOT / "backend" / "app" / "main.py").read_text(encoding="utf-8")
    assert "/api/colab/streamer-profiles" in backend_main
    assert "/api/colab/streamer-profiles/build" in backend_main
    assert "/api/colab/streamer-profiles/{profile_id}" in backend_main
