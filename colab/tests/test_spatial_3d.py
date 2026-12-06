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

