from __future__ import annotations

import asyncio
import gzip
import json
import struct
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from PIL import Image

from colab.src.ai_spatial_sharp import VBSPLAT_MAGIC, pack_vbsplat_bytes
from colab.src.jobs.progress import JobState
from colab.src.jobs.spatial_3d_pipeline import _format_duration_s, make_spatial_companion_name, run_spatial_3d_batch_job
from colab.src.providers.base import ProviderFailure


def _make_synthetic_gaussians(n: int = 5000) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    xyz = np.column_stack([
        rng.uniform(-0.8, 0.8, size=n),
        rng.uniform(-0.6, 0.6, size=n),
        rng.uniform(1.2, 5.5, size=n),
    ]).astype(np.float32)
    scales = rng.uniform(0.002, 0.03, size=(n, 3)).astype(np.float32)
    quats = rng.normal(size=(n, 4)).astype(np.float32)
    colors = rng.uniform(0.05, 0.95, size=(n, 3)).astype(np.float32)
    opacities = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
    return {
        "xyz": xyz,
        "scales": scales,
        "quats": quats,
        "colors_linear": colors,
        "opacities": opacities,
    }


def test_pack_vbsplat_roundtrip_structure() -> None:
    g = _make_synthetic_gaussians(6000)
    blob, meta = pack_vbsplat_bytes(
        **g,
        width=2048,
        height=1536,
        f_px=1750.0,
        f_35mm=30.0,
        quality="balanced",
    )
    assert blob[:4] == VBSPLAT_MAGIC
    hdr_len = struct.unpack("<I", blob[4:8])[0]
    parsed_meta = json.loads(blob[8 : 8 + hdr_len].decode("utf-8"))
    assert parsed_meta["version"] == 1
    assert 0 < parsed_meta["numSplats"] <= 6000
    assert parsed_meta["width"] == 2048
    assert parsed_meta["height"] == 1536

    raw_soa = gzip.decompress(blob[8 + hdr_len :])
    # 17 bytes per splat in SoA layout: 3*u16 (6B) + 3*u8 (3B) + 4*u8 (4B) + 4*u8 (4B) = 17B
    assert len(raw_soa) == parsed_meta["numSplats"] * 17
    assert meta["compressedBytes"] == len(blob)


class _FakeCloudProvider:
    def __init__(self, root: Path) -> None:
        self.root = root

    async def list_files(self, credentials: dict[str, Any], path_or_id: str) -> dict[str, Any]:
        rel = str(path_or_id or "").strip("/")
        folder = (self.root / rel) if rel else self.root
        if not folder.is_dir():
            return {"files": []}
        out = []
        for child in sorted(folder.iterdir()):
            c_rel = "/" + child.relative_to(self.root).as_posix()
            out.append({
                "id": c_rel,
                "path": c_rel,
                "name": child.name,
                "type": "folder" if child.is_dir() else "file",
                "is_folder": child.is_dir(),
                "size": 0 if child.is_dir() else child.stat().st_size,
            })
        return {"files": out}

    async def download_file(self, credentials: dict[str, Any], file_ref: dict[str, Any], local_path: Path, progress: JobState) -> None:
        rel = str(file_ref.get("path") or file_ref.get("id") or "").strip("/")
        src_file = self.root / rel
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(src_file.read_bytes())

    async def upload_file(self, credentials: dict[str, Any], local_path: Path, target_ref: dict[str, Any], progress: JobState) -> dict[str, Any]:
        base = str(target_ref.get("path") or target_ref.get("id") or "").strip("/")
        rel = str(target_ref.get("relative_path") or local_path.name).strip("/")
        dest = self.root / base / rel if base else self.root / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(local_path.read_bytes())
        return {"id": "/" + dest.relative_to(self.root).as_posix(), "name": dest.name}


def test_spatial_3d_batch_saves_into_hidden_vaultdata_and_skips_existing(tmp_path: Path) -> None:
    cloud_root = tmp_path / "cloud"
    album_dir = cloud_root / "Albums" / "SetA"
    album_dir.mkdir(parents=True)
    # Also create an existing VAULTDATA item to ensure folder expansion never processes VAULTDATA files
    (album_dir / "VAULTDATA").mkdir()
    (album_dir / "VAULTDATA" / "old.jpg__spatial3d.vbsplat").write_bytes(b"VBS1dummy")

    for name in ("01.jpg", "02.png"):
        im = Image.new("RGB", (64, 48), color=(120, 160, 200))
        im.save(album_dir / name)
    (album_dir / "03.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)

    fake_prov = _FakeCloudProvider(cloud_root)
    g = _make_synthetic_gaussians(500)
    fake_raw_pred = {
        "xyz": g["xyz"],
        "scales": g["scales"],
        "quats": g["quats"],
        "colors": g["colors_linear"],
        "opacities": g["opacities"],
        "width": 64,
        "height": 48,
        "f_px": 55.0,
        "f_35mm": 30.0,
        "device": "cuda",
        "infer_ms": 12.5,
    }
    expected_blob, _ = pack_vbsplat_bytes(**g, width=64, height=48, f_px=55.0, f_35mm=30.0, quality="balanced")

    work_dirs = {
        "input": tmp_path / "job" / "in",
        "work": tmp_path / "job" / "work",
        "output": tmp_path / "job" / "out",
    }
    for d in work_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    payload = {
        "mode": "optimize",
        "is_optimize_page": True,
        "source": {
            "provider": "terabox",
            "accountId": "tb_1",
            "credentials": {},
            "items": [{"id": "/Albums/SetA", "path": "/Albums/SetA", "name": "SetA", "type": "folder"}],
        },
        "target": {
            "provider": "terabox",
            "accountId": "tb_1",
            "credentials": {},
            "folder": {"id": "/Albums/SetA", "path": "/Albums/SetA"},
        },
        "options": {
            "optimize_mode": "spatial3d",
            "spatial_3d": True,
            "spatial_quality": "balanced",
            "spatial_skip_existing": True,
        },
    }

    offload_calls = 0

    def _track_offload() -> None:
        nonlocal offload_calls
        offload_calls += 1

    fake_depth_bytes = b"\x00\x00\x00\x18ftypmp42_depth_stream" + b"\x55" * 128

    def _fake_gen_vid_depth(in_vid: Path, out_mp4: Path, **kw: Any) -> dict[str, Any]:
        out_mp4.write_bytes(fake_depth_bytes)
        return {"format": "vbdepth-h264", "frames": 24, "inferMs": 35.0, "device": "cuda"}

    job1 = JobState("job_sp_1", payload)
    with (
        patch("colab.src.jobs.spatial_3d_pipeline.is_sharp_installed", return_value=True),
        patch("colab.src.jobs.spatial_3d_pipeline.predict_raw_splats_from_rgb", side_effect=lambda *a, **kw: dict(fake_raw_pred)),
        patch("colab.src.jobs.spatial_3d_pipeline.generate_video_depth_mp4_from_path", side_effect=_fake_gen_vid_depth),
        patch("colab.src.jobs.spatial_3d_pipeline.offload_sharp_from_vram", side_effect=_track_offload),
        patch("colab.src.jobs.spatial_3d_pipeline.offload_video_depth_from_vram"),
        patch.dict("colab.src.jobs.spatial_3d_pipeline.PROVIDERS", {"terabox": fake_prov}),
        patch.dict("colab.src.jobs.transfer_job.PROVIDERS", {"terabox": fake_prov}),
    ):
        asyncio.run(run_spatial_3d_batch_job(job1, work_dirs, payload["source"], payload["target"], payload["options"], fake_prov, fake_prov))

    vd_01 = album_dir / "VAULTDATA" / make_spatial_companion_name("01.jpg")
    vd_02 = album_dir / "VAULTDATA" / make_spatial_companion_name("02.png")
    vd_03 = album_dir / "VAULTDATA" / make_spatial_companion_name("03.mp4")
    assert vd_01.is_file() and vd_01.read_bytes() == expected_blob
    assert vd_02.is_file() and vd_02.read_bytes() == expected_blob
    assert vd_03.is_file() and vd_03.read_bytes() == fake_depth_bytes
    assert job1.files_uploaded == 3
    assert offload_calls == 1
    # Verify temp work directory was cleaned up completely!
    assert list(work_dirs["work"].iterdir()) == []

    # Second run with spatial_skip_existing=True should skip all 3 in 0ms without re-uploading!
    job2 = JobState("job_sp_2", payload)
    with (
        patch("colab.src.jobs.spatial_3d_pipeline.is_sharp_installed", return_value=True),
        patch("colab.src.jobs.spatial_3d_pipeline.predict_raw_splats_from_rgb", side_effect=AssertionError("Should have skipped!")),
        patch("colab.src.jobs.spatial_3d_pipeline.generate_video_depth_mp4_from_path", side_effect=AssertionError("Should have skipped video!")),
        patch.dict("colab.src.jobs.spatial_3d_pipeline.PROVIDERS", {"terabox": fake_prov}),
        patch.dict("colab.src.jobs.transfer_job.PROVIDERS", {"terabox": fake_prov}),
    ):
        asyncio.run(run_spatial_3d_batch_job(job2, work_dirs, payload["source"], payload["target"], payload["options"], fake_prov, fake_prov))

    assert job2.files_uploaded == 0
    assert job2.files_skipped == 3
    assert any("DONE  01.jpg |" in line and "splats |" in line and "-> VAULTDATA/" not in line for line in job1.logs), job1.logs
    assert not any("ms)" in line for line in job1.logs), job1.logs
    assert any("SKIP  01.jpg | Đã có sẵn trong VAULTDATA" in line for line in job2.logs), job2.logs


def test_spatial_3d_multi_folder_and_multi_account_routes_each_file_to_its_own_vaultdata(tmp_path: Path) -> None:
    acc1_root = tmp_path / "cloud_acc1"
    acc2_root = tmp_path / "cloud_acc2"
    (acc1_root / "Folder1").mkdir(parents=True)
    (acc1_root / "Folder2").mkdir(parents=True)
    (acc2_root / "PhotosAcc2").mkdir(parents=True)

    Image.new("RGB", (48, 48), color=(180, 90, 60)).save(acc1_root / "Folder1" / "a.jpg")
    Image.new("RGB", (48, 48), color=(60, 180, 90)).save(acc1_root / "Folder2" / "b.jpg")
    Image.new("RGB", (48, 48), color=(90, 60, 180)).save(acc1_root / "root_photo.jpg")
    Image.new("RGB", (48, 48), color=(200, 200, 80)).save(acc2_root / "PhotosAcc2" / "c.jpg")

    class _MultiAccCloudProvider:
        def __init__(self, roots: dict[str, Path]) -> None:
            self.roots = roots

        def _root_for(self, credentials: dict[str, Any]) -> Path:
            acc = str(credentials.get("acc") or "")
            if acc not in self.roots:
                raise AssertionError(f"Unexpected credentials: {credentials}")
            return self.roots[acc]

        async def list_files(self, credentials: dict[str, Any], path_or_id: str) -> dict[str, Any]:
            r = self._root_for(credentials)
            rel = str(path_or_id or "").strip("/")
            folder = (r / rel) if rel else r
            if not folder.is_dir():
                return {"files": []}
            return {
                "files": [
                    {
                        "id": "/" + child.relative_to(r).as_posix(),
                        "path": "/" + child.relative_to(r).as_posix(),
                        "name": child.name,
                        "type": "folder" if child.is_dir() else "file",
                        "is_folder": child.is_dir(),
                        "size": 0 if child.is_dir() else child.stat().st_size,
                    }
                    for child in sorted(folder.iterdir())
                ]
            }

        async def download_file(self, credentials: dict[str, Any], file_ref: dict[str, Any], local_path: Path, progress: JobState) -> None:
            r = self._root_for(credentials)
            rel = str(file_ref.get("path") or file_ref.get("id") or "").strip("/")
            local_path.parent.mkdir(parents=True, exist_ok=True)
            local_path.write_bytes((r / rel).read_bytes())

        async def upload_file(self, credentials: dict[str, Any], local_path: Path, target_ref: dict[str, Any], progress: JobState) -> dict[str, Any]:
            r = self._root_for(credentials)
            base = str(target_ref.get("path") or target_ref.get("id") or "").strip("/")
            rel = str(target_ref.get("relative_path") or local_path.name).strip("/")
            dest = (r / base / rel) if base else (r / rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(local_path.read_bytes())
            return {"id": "/" + dest.relative_to(r).as_posix(), "name": dest.name}

    multi_prov = _MultiAccCloudProvider({"tb_1": acc1_root, "tb_2": acc2_root})
    g = _make_synthetic_gaussians(300)
    fake_raw_pred = {
        "xyz": g["xyz"],
        "scales": g["scales"],
        "quats": g["quats"],
        "colors": g["colors_linear"],
        "opacities": g["opacities"],
        "width": 48,
        "height": 48,
        "f_px": 50.0,
        "f_35mm": 30.0,
        "device": "cuda",
        "infer_ms": 8.0,
    }

    work_dirs = {
        "input": tmp_path / "job_multi" / "in",
        "work": tmp_path / "job_multi" / "work",
        "output": tmp_path / "job_multi" / "out",
    }
    for d in work_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    payload = {
        "mode": "optimize",
        "is_optimize_page": True,
        "source": {
            "provider": "terabox",
            "accountId": "tb_1",
            "credentials": {"acc": "tb_1"},
            "items": [
                {"id": "/Folder1/a.jpg", "path": "/Folder1/a.jpg", "name": "a.jpg", "type": "file", "provider": "terabox", "accountId": "tb_1", "credentials": {"acc": "tb_1"}},
                {"id": "/Folder2/b.jpg", "path": "/Folder2/b.jpg", "name": "b.jpg", "type": "file", "provider": "terabox", "accountId": "tb_1", "credentials": {"acc": "tb_1"}},
                {"id": "/root_photo.jpg", "path": "/root_photo.jpg", "name": "root_photo.jpg", "type": "file", "provider": "terabox", "accountId": "tb_1", "credentials": {"acc": "tb_1"}},
                {"id": "/PhotosAcc2/c.jpg", "path": "/PhotosAcc2/c.jpg", "name": "c.jpg", "type": "file", "provider": "terabox", "accountId": "tb_2", "credentials": {"acc": "tb_2"}, "target_credentials": {"acc": "tb_2"}},
            ],
        },
        "target": {
            "provider": "terabox",
            "accountId": "tb_1",
            "credentials": {"acc": "tb_1"},
            # Even with target.folder pointing to /Folder1, b.jpg, root_photo.jpg, and c.jpg must NOT upload into /Folder1!
            "folder": {"id": "/Folder1", "path": "/Folder1"},
        },
        "options": {
            "is_optimize_page": True,
            "optimize_mode": "spatial3d",
            "spatial_3d": True,
            "destination_mode": "source",
            "spatial_quality": "balanced",
            "spatial_skip_existing": True,
        },
    }

    job = JobState("job_sp_multi", payload)
    with (
        patch("colab.src.jobs.spatial_3d_pipeline.is_sharp_installed", return_value=True),
        patch("colab.src.jobs.spatial_3d_pipeline.predict_raw_splats_from_rgb", side_effect=lambda *a, **kw: dict(fake_raw_pred)),
        patch("colab.src.jobs.spatial_3d_pipeline.offload_sharp_from_vram"),
        patch("colab.src.jobs.spatial_3d_pipeline.offload_video_depth_from_vram"),
        patch.dict("colab.src.jobs.spatial_3d_pipeline.PROVIDERS", {"terabox": multi_prov}),
        patch.dict("colab.src.jobs.transfer_job.PROVIDERS", {"terabox": multi_prov}),
    ):
        asyncio.run(run_spatial_3d_batch_job(job, work_dirs, payload["source"], payload["target"], payload["options"], multi_prov, multi_prov))

    assert job.files_uploaded == 4
    assert (acc1_root / "Folder1" / "VAULTDATA" / make_spatial_companion_name("a.jpg")).is_file()
    assert (acc1_root / "Folder2" / "VAULTDATA" / make_spatial_companion_name("b.jpg")).is_file()
    assert (acc1_root / "VAULTDATA" / make_spatial_companion_name("root_photo.jpg")).is_file()
    assert not (acc1_root / "Folder1" / "VAULTDATA" / make_spatial_companion_name("b.jpg")).exists()
    assert not (acc1_root / "Folder1" / "VAULTDATA" / make_spatial_companion_name("root_photo.jpg")).exists()
    assert (acc2_root / "PhotosAcc2" / "VAULTDATA" / make_spatial_companion_name("c.jpg")).is_file()
    assert not (acc1_root / "Folder1" / "VAULTDATA" / make_spatial_companion_name("c.jpg")).exists()


def test_spatial_3d_formats_seconds_and_retries_transient_upload_error(tmp_path: Path) -> None:
    assert _format_duration_s(12826) == "12.8s"
    assert _format_duration_s(12697) == "12.7s"
    assert _format_duration_s(450) == "0.45s"
    assert _format_duration_s(0) == ""

    cloud_root = tmp_path / "cloud"
    album_dir = cloud_root / "SetRetry"
    album_dir.mkdir(parents=True)
    Image.new("RGB", (48, 48), color=(90, 140, 210)).save(album_dir / "photo_long_name_001.jpg")

    class _FlakyUploadProvider(_FakeCloudProvider):
        def __init__(self, root: Path) -> None:
            super().__init__(root)
            self.upload_calls = 0

        async def upload_file(self, credentials: dict[str, Any], local_path: Path, target_ref: dict[str, Any], progress: JobState) -> dict[str, Any]:
            self.upload_calls += 1
            if self.upload_calls == 1:
                raise ProviderFailure("UPLOAD_FAILED", "TeraBox API error (create folder /SetRetry/VAULTDATA: errno=5, server busy)")
            return await super().upload_file(credentials, local_path, target_ref, progress)

    prov = _FlakyUploadProvider(cloud_root)
    g = _make_synthetic_gaussians(200)
    fake_raw_pred = {
        "xyz": g["xyz"],
        "scales": g["scales"],
        "quats": g["quats"],
        "colors": g["colors_linear"],
        "opacities": g["opacities"],
        "width": 48,
        "height": 48,
        "f_px": 50.0,
        "f_35mm": 30.0,
        "device": "cuda",
        "infer_ms": 12826.0,
    }
    work_dirs = {
        "input": tmp_path / "job" / "in",
        "work": tmp_path / "job" / "work",
        "output": tmp_path / "job" / "out",
    }
    for d in work_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    payload = {
        "mode": "optimize",
        "is_optimize_page": True,
        "source": {
            "provider": "terabox",
            "accountId": "tb_1",
            "credentials": {},
            "items": [{"id": "/SetRetry", "path": "/SetRetry", "name": "SetRetry", "type": "folder"}],
        },
        "target": {
            "provider": "terabox",
            "accountId": "tb_1",
            "credentials": {},
            "folder": {"id": "/SetRetry", "path": "/SetRetry"},
        },
        "options": {
            "optimize_mode": "spatial3d",
            "spatial_3d": True,
            "spatial_quality": "balanced",
            "spatial_skip_existing": True,
        },
    }

    async def _fast_sleep(_seconds: float, _job: JobState) -> None:
        return None

    job = JobState("job_sp_retry", payload)
    with (
        patch("colab.src.jobs.spatial_3d_pipeline.is_sharp_installed", return_value=True),
        patch("colab.src.jobs.spatial_3d_pipeline.predict_raw_splats_from_rgb", side_effect=lambda *a, **kw: dict(fake_raw_pred)),
        patch("colab.src.jobs.spatial_3d_pipeline.offload_sharp_from_vram"),
        patch("colab.src.jobs.spatial_3d_pipeline.offload_video_depth_from_vram"),
        patch("colab.src.jobs.spatial_3d_pipeline.sleep_cancellable", side_effect=_fast_sleep),
        patch.dict("colab.src.jobs.spatial_3d_pipeline.PROVIDERS", {"terabox": prov}),
        patch.dict("colab.src.jobs.transfer_job.PROVIDERS", {"terabox": prov}),
    ):
        asyncio.run(run_spatial_3d_batch_job(job, work_dirs, payload["source"], payload["target"], payload["options"], prov, prov))

    assert prov.upload_calls == 2
    assert job.files_uploaded == 1
    assert job.files_failed == 0
    done_lines = [line for line in job.logs if "DONE  photo_long_name_001.jpg" in line]
    assert len(done_lines) == 1, job.logs
    assert "12.8s" in done_lines[0]
    assert "ms" not in done_lines[0]
    assert "-> VAULTDATA/" not in done_lines[0]


def test_depth_pro_hd_preserves_sloped_surfaces_and_fills_border_touching_subjects() -> None:
    from types import SimpleNamespace
    from colab.src.ai_spatial_sharp import (
        _numpy_depth_smooth_and_occlusion_pull,
        generate_depth_lama_vbsplat_from_rgb,
    )

    w, h = 160, 120
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :] = (40, 120, 210)  # Blue background visible only on right strip
    # Wide foreground subject touching TOP, BOTTOM, and LEFT borders (0:120, 0:115)
    rgb[:, :115] = (220, 95, 70)

    # Steep continuous sloped disparity on right half + foreground plateau touching 3 borders on left
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    sloped_bg = np.broadcast_to(0.10 + 0.35 * (1.0 - xx), (h, w)).copy()
    disp = sloped_bg.copy()
    disp[:, :115] = 0.88  # Sharp foreground plateau touching 3 borders

    d_smooth, bg_d, seeded_rgb, l2_mask, mid_air_bridge, _, _, _ = _numpy_depth_smooth_and_occlusion_pull(
        rgb, disp, radius_px=48
    )
    # 1. Global 4x pyramid pull MUST resolve 100% of pixels (`bg_d < 1.01` everywhere, zero `99.0` voids!)
    assert float(np.max(bg_d)) <= 1.0
    assert int(np.sum(l2_mask)) > 500
    # Seeded background inside foreground zone must pull blue background color (B > R), not foreground red!
    assert float(seeded_rgb[60, 90, 2]) > float(seeded_rgb[60, 90, 0])
    # Continuous sloped background region (x: 125..155) must have ZERO mid-air bridge deletions!
    assert int(np.sum(mid_air_bridge[:, 125:155])) == 0

    def _fake_metric_predict(pil_im: Image.Image, **kwargs: Any):
        pw, ph = pil_im.size
        d_resized = np.asarray(
            Image.fromarray((disp * 255.0).astype(np.uint8), mode="L").resize((pw, ph), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        return d_resized[None, None, :, :], 0.92, 9.40, float(pw) * 1.15, "apple/DepthPro-hf", SimpleNamespace(type="cuda")

    with (
        patch("colab.src.ai_spatial_sharp._predict_metric_depth_and_disparity", side_effect=_fake_metric_predict),
        patch("colab.src.ai_spatial_sharp._get_or_load_lama_inpainter", return_value=None),
    ):
        blob, meta = generate_depth_lama_vbsplat_from_rgb(rgb, f_px=140.0, f_35mm=30.0, quality="compact")

    assert blob[:4] == VBSPLAT_MAGIC
    assert meta["engine"] == "depth_lama"
    assert meta["depthModel"] == "apple/DepthPro-hf"
    assert meta["layered"] == "v7_depthpro_fullbg"
    assert meta["outpaintFovScale"] >= 1.32
    assert meta["depthRange"]["min"] < 1.05
    assert meta["depthRange"]["max"] > 4.50
    # Proportional ML-SHARP camera offset calibration (no hardcoded 0.16m floor)
    assert 0.02 < meta["maxOffset"][0] < 0.14
    # Auto-focal calibrated from DepthPro `pred_focal_px` (differs from default 30.0mm)
    assert meta["f35mm"] > 35.0

    hdr_len = struct.unpack("<I", blob[4:8])[0]
    raw_soa = gzip.decompress(blob[8 + hdr_len :])
    n = meta["numSplats"]
    # Verify surface-tangent anisotropic quaternions are non-trivial (tilted onto slopes)
    qx = np.frombuffer(raw_soa, dtype=np.uint8, offset=n * 10, count=n)
    qy = np.frombuffer(raw_soa, dtype=np.uint8, offset=n * 11, count=n)
    assert np.any(qx != 128) or np.any(qy != 128)
    # Verify Layer-2 splats (`alpha == 246`) exist and almost zero splats are deleted (`alpha == 0` < 1%)!
    alphas = np.frombuffer(raw_soa, dtype=np.uint8, offset=n * 16, count=n)
    assert np.any(alphas == 246)
    assert float(np.mean(alphas == 0)) < 0.01
    assert float(np.mean(alphas >= 165)) > 0.99


def test_generative_world_3d_outpainting_and_sharp_core_fusion() -> None:
    from types import SimpleNamespace
    from colab.src.ai_spatial_sharp import (
        SDXL_FP16_VAE_ID,
        WORLD_DIFFUSION_CANDIDATES,
        generate_generative_world_vbsplat_from_rgb,
    )

    assert WORLD_DIFFUSION_CANDIDATES[0] == "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"
    assert SDXL_FP16_VAE_ID == "madebyollin/sdxl-vae-fp16-fix"

    w, h = 128, 96
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :] = (65, 130, 195)
    rgb[20:76, 40:88] = (235, 180, 120)

    def _fake_world_metric_predict(pil_im: Image.Image, **kwargs: Any):
        pw, ph = pil_im.size
        yy, xx = np.mgrid[0:ph, 0:pw]
        cx, cy = pw // 2, ph // 2
        fg = (np.abs(xx - cx) < pw * 0.16) & (np.abs(yy - cy) < ph * 0.22)
        d = np.where(fg, 0.85, 0.20).astype(np.float32)
        return d[None, None, :, :], 1.10, 11.50, float(pw) * 0.85, "apple/DepthPro-hf", SimpleNamespace(type="cuda")

    g = _make_synthetic_gaussians(12_000)
    fake_sharp_core = {
        "xyz": g["xyz"],
        "scales": g["scales"],
        "quats": g["quats"],
        "colors": g["colors_linear"],
        "opacities": np.full(12_000, 0.95, dtype=np.float32),
        "width": w,
        "height": h,
        "f_px": 110.0,
        "f_35mm": 30.0,
        "device": "cuda",
        "infer_ms": 15.0,
    }

    with (
        patch("colab.src.ai_spatial_sharp._predict_metric_depth_and_disparity", side_effect=_fake_world_metric_predict),
        patch("colab.src.ai_spatial_sharp._get_or_load_world_diffusion_inpainter", return_value=None),
        patch("colab.src.ai_spatial_sharp._get_or_load_lama_inpainter", return_value=None),
        patch("colab.src.ai_spatial_sharp.is_sharp_installed", return_value=True),
        patch("colab.src.ai_spatial_sharp.predict_raw_splats_from_rgb", return_value=dict(fake_sharp_core)),
        patch("colab.src.ai_spatial_sharp.offload_sharp_from_vram"),
    ):
        blob, meta = generate_generative_world_vbsplat_from_rgb(rgb, f_px=110.0, f_35mm=30.0, quality="compact")

    assert blob[:4] == VBSPLAT_MAGIC
    assert meta["engine"] == "world_3d"
    assert meta["layered"] == "world_v1"
    assert meta["sharpCoreFused"] is True
    assert meta["outpaintFovScale"] > 1.35
    assert meta["width"] == w and meta["height"] == h
    # Wide fly-through camera bounds must exceed standard single-view limits
    assert meta["maxOffset"][0] >= 0.36
    assert meta["maxOffset"][2] >= 0.55
    assert meta["numSplats"] > (w * h) + 12_000


def test_ldv_2x2_16bit_atlas_roundtrip_and_temporal_background_harvesting() -> None:
    from colab.src.ai_spatial_sharp import (
        _align_overlap_disparity,
        _numpy_synthesize_temporal_background_subvideo,
        pack_ldv_2x2_atlas_frame,
        unpack_ldv_2x2_atlas_frame,
    )

    # 1. Verify 16-bit Luma-Linear 2x2 Atlas sub-step precision & self-identifying corner stamp
    dh, dw = 96, 128
    yy, xx = np.mgrid[0:dh, 0:dw]
    # Smooth fractional gradient with fine steps much smaller than 1/255 (~0.00392)
    disp_l1_true = ((xx / float(dw - 1)) * 0.75 + (yy / float(dh - 1)) * 0.22).astype(np.float32)
    disp_l2_true = np.full((dh, dw), 0.15, dtype=np.float32)
    rgb_l2_true = np.full((dh, dw, 3), (48, 172, 96), dtype=np.uint8)

    atlas = pack_ldv_2x2_atlas_frame(disp_l1_true, disp_l2_true, rgb_l2_true)
    assert atlas.shape == (dh * 2, dw * 2, 3)

    d1_dec, d2_dec, r2_dec, is_ldv = unpack_ldv_2x2_atlas_frame(atlas)
    assert is_ldv is True
    # Outside the tiny 12x12 bottom-right barcode, 16-bit precision error is < 2e-4 (~20x finer than 8-bit!)
    interior_err = np.max(np.abs(d1_dec[: dh - 14, : dw - 14] - disp_l1_true[: dh - 14, : dw - 14]))
    assert float(interior_err) < 2.0e-4
    assert np.allclose(d2_dec, disp_l2_true, atol=1.0 / 255.0)
    assert np.array_equal(r2_dec, rgb_l2_true)

    # Legacy uniform gray frame must NOT false-trigger `is_ldv`
    legacy_gray = np.full((dh * 2, dw * 2, 3), 120, dtype=np.uint8)
    _, _, _, is_legacy_ldv = unpack_ldv_2x2_atlas_frame(legacy_gray)
    assert is_legacy_ldv is False

    # 2. Verify Bidirectional Real-Pixel Temporal Background Harvesting across moving actor frames
    th, tw = 64, 96
    bg_pattern = np.zeros((th, tw, 3), dtype=np.uint8)
    bg_pattern[:, :] = (30, 210, 90)  # Distinct bright emerald background

    rgb_seq: list[np.ndarray] = []
    disp_seq: list[np.ndarray] = []
    for t in range(12):
        fr = bg_pattern.copy()
        dp = np.full((th, tw), 0.12, dtype=np.float32)
        # Actor walks rightward from x=10..34 (t=0) to x=60..84 (t=10), revealing x=10..34!
        x0 = 10 + t * 5
        x1 = min(tw, x0 + 24)
        fr[14:52, x0:x1] = (230, 40, 40)  # Red actor occluding emerald wall
        dp[14:52, x0:x1] = 0.88
        rgb_seq.append(fr)
        disp_seq.append(dp)

    _, l2_rgbs = _numpy_synthesize_temporal_background_subvideo(rgb_seq, disp_seq, [False] * 12)
    # At t=0, pixel (32, 20) was occluded by red actor (230, 40, 40), but harvested from t=5,10 -> emerald green!
    recovered_px = l2_rgbs[0][32, 20]
    assert int(recovered_px[1]) > 180 and int(recovered_px[0]) < 70, f"Expected emerald bg, got {recovered_px}"

    # 3. Verify Sliding-Window Overlap Alignment & Scene-Cut Reset
    prev_tail = np.linspace(0.2, 0.8, 4 * 16 * 16, dtype=np.float32).reshape(4, 16, 16)
    cur_shifted = prev_tail * 0.5 + 1.2  # Simulated unaligned chunk scale/offset
    cur_full = np.concatenate([cur_shifted, cur_shifted], axis=0)
    aligned = _align_overlap_disparity(prev_tail, cur_full, overlap=4, has_cut_in_overlap=False)
    assert float(np.max(np.abs(aligned[4:] - prev_tail))) < 1e-3
    unaligned_on_cut = _align_overlap_disparity(prev_tail, cur_full, overlap=4, has_cut_in_overlap=True)
    assert np.allclose(unaligned_on_cut, cur_full)


def test_spatial_3d_per_file_granular_progress_and_concurrent_active_priority(tmp_path: Path) -> None:
    """
    Verify:
      1. Video & image Spatial 3D inference emit fine-grained per-file progress (`spatialPercent`,
         `framesDone`, `framesTotal`, `fps`, `subStage`, `mediaKind`).
      2. A concurrent upload finishing for another file never overwrites the top Active Box
         away from the file currently running Spatial 3D inference (`4.mp4`).
      3. Backend `_upscale_progress_sig` treats per-file `spatialPercent`/`subStage` updates as real progress.
    """
    from types import SimpleNamespace
    from backend.app.colab.client import ColabJob, ColabManager

    cloud_root = tmp_path / "cloud_prog"
    album_dir = cloud_root / "MixSet"
    album_dir.mkdir(parents=True)
    Image.new("RGB", (48, 48), color=(80, 120, 200)).save(album_dir / "1.jpg")
    (album_dir / "4.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)

    import threading as _th
    img_uploaded_ev = _th.Event()

    class _SlowImageUploadProvider(_FakeCloudProvider):
        def __init__(self, root: Path) -> None:
            super().__init__(root)
            self.vid_started_infer = False

        async def download_file(self, credentials: dict[str, Any], file_ref: dict[str, Any], local_path: Path, progress: JobState) -> None:
            if "4.mp4" in str(file_ref.get("name") or ""):
                # Ensure 1.jpg finishes decode & inference first and sits in upload_file while 4.mp4 runs inference
                await asyncio.sleep(0.06)
            return await super().download_file(credentials, file_ref, local_path, progress)

        async def upload_file(self, credentials: dict[str, Any], local_path: Path, target_ref: dict[str, Any], progress: JobState) -> dict[str, Any]:
            if "1.jpg" in local_path.name:
                for _ in range(100):
                    if self.vid_started_infer:
                        break
                    await asyncio.sleep(0.01)
            res = await super().upload_file(credentials, local_path, target_ref, progress)
            if "1.jpg" in local_path.name:
                img_uploaded_ev.set()
            return res

    prov = _SlowImageUploadProvider(cloud_root)
    g = _make_synthetic_gaussians(160)
    fake_raw_pred = {
        "xyz": g["xyz"],
        "scales": g["scales"],
        "quats": g["quats"],
        "colors": g["colors_linear"],
        "opacities": g["opacities"],
        "width": 48,
        "height": 48,
        "f_px": 50.0,
        "f_35mm": 30.0,
        "device": "cuda",
        "infer_ms": 18.0,
    }
    work_dirs = {
        "input": tmp_path / "job_p" / "in",
        "work": tmp_path / "job_p" / "work",
        "output": tmp_path / "job_p" / "out",
    }
    for d in work_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    payload = {
        "mode": "optimize",
        "is_optimize_page": True,
        "source": {
            "provider": "terabox",
            "accountId": "tb_1",
            "credentials": {},
            "items": [{"id": "/MixSet", "path": "/MixSet", "name": "MixSet", "type": "folder"}],
        },
        "target": {
            "provider": "terabox",
            "accountId": "tb_1",
            "credentials": {},
            "folder": {"id": "/MixSet", "path": "/MixSet"},
        },
        "options": {
            "optimize_mode": "spatial3d",
            "spatial_3d": True,
            "spatial_quality": "balanced",
            "spatial_skip_existing": True,
        },
    }

    job = JobState("job_sp_prog", payload)
    snapshots: list[dict[str, Any]] = []
    orig_set_up = job.set_upscale_progress

    def _capture_set_up(data: dict[str, Any] | None = None, *, merge: bool = True) -> None:
        orig_set_up(data, merge=merge)
        snapshots.append(json.loads(json.dumps(job.upscale_progress)))

    job.set_upscale_progress = _capture_set_up  # type: ignore[method-assign]

    import time as _t

    def _fake_vid_with_progress(in_vid: Path, out_mp4: Path, **kw: Any) -> dict[str, Any]:
        prov.vid_started_infer = True
        cb = kw.get("progress_cb")
        if cb:
            cb({"subStage": "depth_inference", "stage": "Đang ước lượng chiều sâu Video (36/120f)...", "framesDone": 36, "framesTotal": 120, "fps": 12.0, "etaSeconds": 7.0, "inferRatio": 0.30, "modelName": "DA3-Large"})
            img_uploaded_ev.wait(timeout=1.5)
            _t.sleep(0.05)
            cb({"subStage": "bg_synthesis", "stage": "Đang tách nền & nội suy hậu cảnh 3D (72/120f)...", "framesDone": 72, "framesTotal": 120, "fps": 14.4, "etaSeconds": 3.3, "inferRatio": 0.65, "modelName": "DA3-Large"})
            _t.sleep(0.03)
            cb({"subStage": "encoding_atlas", "stage": "Đang mã hóa Video 3D LDV 2-Lớp (120/120f)...", "framesDone": 120, "framesTotal": 120, "fps": 16.0, "etaSeconds": 0.0, "inferRatio": 0.94, "modelName": "DA3-Large"})
        out_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42_depth" + b"\x11" * 64)
        return {"format": "vbldv-2x2", "frames": 120, "inferMs": 160.0, "device": "cuda"}

    with (
        patch("colab.src.jobs.spatial_3d_pipeline.is_sharp_installed", return_value=True),
        patch("colab.src.jobs.spatial_3d_pipeline.predict_raw_splats_from_rgb", side_effect=lambda *a, **kw: dict(fake_raw_pred)),
        patch("colab.src.jobs.spatial_3d_pipeline.generate_video_depth_mp4_from_path", side_effect=_fake_vid_with_progress),
        patch("colab.src.jobs.spatial_3d_pipeline.offload_sharp_from_vram"),
        patch("colab.src.jobs.spatial_3d_pipeline.offload_video_depth_from_vram"),
        patch.dict("colab.src.jobs.spatial_3d_pipeline.PROVIDERS", {"terabox": prov}),
        patch.dict("colab.src.jobs.transfer_job.PROVIDERS", {"terabox": prov}),
    ):
        asyncio.run(run_spatial_3d_batch_job(job, work_dirs, payload["source"], payload["target"], payload["options"], prov, prov))

    assert prov.vid_started_infer is True
    # Every snapshot taken while 4.mp4 is actively in Stage 2 Spatial 3D must keep currentFile == "4.mp4"
    # even when 1.jpg finishes its concurrent upload in Stage 3!
    snaps_during_vid_infer = [
        s for s in snapshots
        if any(f.get("name") == "4.mp4" and f.get("activePhase") == "spatial3d" and f.get("status") == "active" for f in s.get("files", []))
    ]
    assert snaps_during_vid_infer
    assert all(s.get("currentFile") == "4.mp4" and s.get("phase") == "predicting_3d" for s in snaps_during_vid_infer), snaps_during_vid_infer
    # Confirm 1.jpg transitioned to done while 4.mp4 was still active in spatial3d
    assert any(
        any(f.get("name") == "1.jpg" and f.get("status") == "done" for f in s.get("files", []))
        for s in snaps_during_vid_infer
    )
    vid_snaps = [s for s in snapshots if s.get("currentFile") == "4.mp4" and s.get("phase") == "predicting_3d"]
    assert any(s.get("framesDone") == 36 and s.get("framesTotal") == 120 and s.get("mediaKind") == "video" for s in vid_snaps), vid_snaps
    assert any(s.get("subStage") == "bg_synthesis" and float(s.get("spatialPercent") or 0) >= 60.0 for s in vid_snaps), vid_snaps
    # Verify final done entry for 4.mp4 records frames
    final_files = {f["name"]: f for f in job.upscale_progress.get("files", [])}
    assert final_files["4.mp4"]["frames"] == 120
    assert final_files["4.mp4"]["mediaKind"] == "video"
    assert final_files["1.jpg"]["mediaKind"] == "image"

    # Verify backend stall detection recognizes per-file subStage / spatialPercent changes as real progress
    mgr = ColabManager.__new__(ColabManager)
    mgr._persist_jobs_throttled = lambda force=False: None  # type: ignore[method-assign]
    mgr._emit_job_update = lambda _j: None  # type: ignore[method-assign]
    c_job = ColabJob(
        id="c1",
        mode="optimize",
        file_id="f1",
        name="optimize: MixSet",
        status="running",
        progress=0.5,
        downloaded=0,
        total=0,
        speed=0.0,
        message="",
        output_path=None,
        remote_job_id=None,
        relative_dir=None,
        drive_output_dir=None,
        account_id=None,
        created_at=100.0,
        updated_at=100.0,
        last_progress_at=100.0,
        upscale_progress={"phase": "predicting_3d", "currentFile": "4.mp4", "spatialPercent": 30.0, "subStage": "depth_inference"},
    )
    mgr._apply_transfer_remote(
        c_job,
        {
            "status": "running",
            "upscaleProgress": {"phase": "predicting_3d", "currentFile": "4.mp4", "spatialPercent": 65.0, "subStage": "bg_synthesis", "framesDone": 72},
        },
    )
    assert c_job.last_progress_at > 100.0
    assert c_job.view()["isStalled"] is False

    # Verify Depth Pro HD engine emits granular image sub-stage callbacks
    from colab.src.ai_spatial_sharp import generate_depth_lama_vbsplat_from_rgb
    img_events: list[dict[str, Any]] = []
    rgb_sm = np.full((64, 80, 3), 128, dtype=np.uint8)

    def _fake_dp(pil_im: Image.Image, **kwargs: Any):
        pw, ph = pil_im.size
        d = np.linspace(0.2, 0.8, ph * pw, dtype=np.float32).reshape(1, 1, ph, pw)
        return d, 1.0, 8.0, float(pw), "apple/DepthPro-hf", SimpleNamespace(type="cuda")

    with (
        patch("colab.src.ai_spatial_sharp._predict_metric_depth_and_disparity", side_effect=_fake_dp),
        patch("colab.src.ai_spatial_sharp._get_or_load_lama_inpainter", return_value=None),
    ):
        generate_depth_lama_vbsplat_from_rgb(rgb_sm, f_px=80.0, quality="compact", progress_cb=img_events.append)

    sub_stages = [e.get("subStage") for e in img_events]
    assert "depth_pro" in sub_stages
    assert "occlusion_pull" in sub_stages
    assert "surface_splats" in sub_stages
    assert "packing_vbsplat" in sub_stages
    assert "packed_vbsplat" in sub_stages
    assert img_events[-1]["inferRatio"] == 1.0



