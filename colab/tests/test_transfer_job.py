from __future__ import annotations

import asyncio
import json
import shutil
import threading
import time
from pathlib import Path
from unittest import TestCase

from src.jobs.progress import JobState
from src.extract import extractor as extractor_mod
from src.extract.extractor import archives, is_archive_name
from src.jobs import transfer_job as transfer_job_mod
from src.jobs.transfer_job import run_transfer
from src.providers import PROVIDERS
from src.providers import base as base_mod
from src.utils import image_optimizer
from src.providers.base import ProviderFailure
from src.providers.pikpak import PikPakProvider
from src.providers import pikpak as pikpak_mod
from src.providers.terabox import TeraBoxProvider, TeraBoxSession
from src.providers import terabox as terabox_mod
from src.providers import drive as drive_mod
from src.providers.drive import DriveProvider
from src.providers.links import LinksProvider

def test_colab_download_concurrency_default_is_cdn_friendly():
    from src.config import FOLDER_DOWNLOAD_CONCURRENCY

    assert FOLDER_DOWNLOAD_CONCURRENCY == 12

def test_links_provider_downloads_inside_directory_path(tmp_path, monkeypatch):
    provider = LinksProvider()

    async def no_deps():
        return None

    async def fake_download(url, dest_dir, name, progress):
        out = dest_dir / (name or "file.bin")
        out.write_text("ok")
        return [out]

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr(provider, "_download_aria2", fake_download)

    out = asyncio.run(provider.download_file({}, {"id": "https://example.com/a.bin", "name": "a.bin"}, tmp_path, JobState("links-dir", {})))

    assert out == tmp_path / "a.bin"
    assert out.read_text() == "ok"

def test_links_provider_resolves_mediafire_before_aria2(tmp_path, monkeypatch):
    provider = LinksProvider()
    seen = {}

    class Response:
        text = '<a href="https://download1.mediafire.com/key/fileid/real%20file.rar" id="downloadButton">Download</a>'

        def raise_for_status(self):
            return None

    class Client:
        def __init__(self, *args, **kwargs):
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url):
            seen["page"] = url
            return Response()

    async def no_deps():
        return None

    async def fake_aria2(url, dest_dir, name, progress):
        seen.update({"url": url, "name": name})
        out = dest_dir / name
        out.write_text("ok")
        return [out]

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr("src.providers.links.httpx.AsyncClient", Client)
    monkeypatch.setattr(provider, "_download_aria2", fake_aria2)

    out = asyncio.run(provider.download_file({}, {"id": "https://www.mediafire.com/file/id/name.rar/file", "name": "file"}, tmp_path, JobState("mediafire", {})))

    assert seen["url"].startswith("https://download1.mediafire.com/")
    assert seen["name"] == "real file.rar"
    assert out.name == "real file.rar"

def test_links_provider_treats_gofile_direct_download_as_direct(tmp_path, monkeypatch):
    provider = LinksProvider()
    seen = {}

    async def no_deps():
        return None

    async def fake_aria2(url, dest_dir, name, progress):
        seen["url"] = url
        out = dest_dir / (name or "file.rar")
        out.write_text("ok")
        return [out]

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr(provider, "_download_aria2", fake_aria2)

    url = "https://store-na-phx-5.gofile.io/download/web/39d1667c/file.rar"
    out = asyncio.run(provider.download_file({}, {"id": url, "name": "file.rar"}, tmp_path, JobState("gofile-direct", {})))

    assert seen["url"] == [url]
    assert out.name == "file.rar"

def test_links_provider_resolves_and_downloads_sorafolder(tmp_path, monkeypatch):
    provider = LinksProvider()
    seen = {}

    class ResponsePage:
        text = '<html><script>const keyEncrypte = "test_key_123"; const fileName = "Cosplay_Album.rar";</script></html>'

        def raise_for_status(self):
            return None

    class ResponseApi:
        def raise_for_status(self):
            return None

        def json(self):
            return {"url": "U2FsdGVkX1/7wF5AgAaHSFtFpkXETZBiYwNpnc9iD6vDc1qRGzo1k9ew/tovyYmDU0ZahcOkhVdBSmwBPgMCfgviBJxpOWqCcyA/uqXAVvnCh8K/qF1qbxtSHWpJyUO6jZnmqTFZH30ZWaaU5HZvOAe339i9nKADJFVZMEdQz+ln+hZbftwzEO8TNRkwXUmW"}

    class Client:
        def __init__(self, *args, **kwargs):
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, url):
            seen["get_url"] = url
            return ResponsePage()

        async def post(self, url, json=None, headers=None):
            seen["post_url"] = url
            seen["post_json"] = json
            seen["post_headers"] = headers
            return ResponseApi()

    async def no_deps():
        return None

    async def fake_aria2(url, dest_dir, name, progress, headers=None):
        seen["aria2_url"] = url
        seen["aria2_name"] = name
        seen["aria2_headers"] = headers
        out = dest_dir / name
        out.write_text("ok")
        return [out]

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr("src.providers.links.httpx.AsyncClient", Client)
    monkeypatch.setattr(provider, "_download_aria2", fake_aria2)

    sora_url = "https://sorafolder.com/d/rhqhCS3pTdXwJiD5HkyphQ"
    out = asyncio.run(provider.download_file({}, {"id": sora_url, "name": "rhqhCS3pTdXwJiD5HkyphQ"}, tmp_path, JobState("sorafolder", {})))

    assert seen["get_url"] == sora_url
    assert seen["post_url"] == "https://sorafolder.com/file-down"
    assert seen["post_json"] == {"keyEncrypte": "test_key_123"}
    assert seen["aria2_url"].startswith("https://cdn.sorafolder.com/")
    assert seen["aria2_name"] == "Cosplay_Album.rar"
    assert seen["aria2_headers"]["Referer"] == "https://sorafolder.com/"
    assert out.name == "Cosplay_Album.rar"

def test_links_provider_passes_multiple_urls_to_aria2(tmp_path, monkeypatch):
    provider = LinksProvider()
    cmd_seen = []
    input_seen = ""

    class Process:
        returncode = 0
        stdout = None

        async def wait(self):
            (tmp_path / "file.bin").write_text("ok")

    async def fake_exec(*cmd, stdout=None, stderr=None):
        nonlocal input_seen
        cmd_seen.extend(cmd)
        input_arg = next(arg for arg in cmd if str(arg).startswith("--input-file="))
        input_seen = Path(str(input_arg).split("=", 1)[1]).read_text(encoding="utf-8")
        return Process()

    async def no_deps():
        return None

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr("src.providers.links.asyncio.create_subprocess_exec", fake_exec)

    urls = ["https://cdn1.example/file.bin", "https://cdn2.example/file.bin"]
    out = asyncio.run(provider.download_file({}, {"id": urls[0], "urls": urls, "name": "file.bin"}, tmp_path, JobState("links-mirror", {})))

    assert out.name == "file.bin"
    assert "--uri-selector=adaptive" in cmd_seen
    assert input_seen == "\t".join(urls) + "\n  out=file.bin\n"

def test_links_provider_filters_small_preview_urls_before_aria2(tmp_path, monkeypatch):
    provider = LinksProvider()
    seen = {}

    async def fake_download(url, dest_dir, name, progress):
        seen["url"] = url
        out = dest_dir / (name or "file.bin")
        out.write_bytes(b"x" * 100)
        return [out]

    async def fake_probe(url, headers=None):
        return (url, 10 if "preview" in url else 100, 1.0)

    async def no_deps():
        return None

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr(provider, "_download_aria2", fake_download)
    monkeypatch.setattr(provider, "_probe_url", fake_probe)

    urls = ["https://preview.example/file.bin", "https://cdn.example/file.bin"]
    out = asyncio.run(provider.download_file({}, {"id": urls[0], "urls": urls, "name": "file.bin", "size": 100}, tmp_path, JobState("links-filter", {})))

    assert out.name == "file.bin"
    assert seen["url"] == ["https://cdn.example/file.bin"]

def test_links_provider_ranks_full_size_urls_by_probe_speed(tmp_path, monkeypatch):
    provider = LinksProvider()
    seen = {}

    async def fake_download(url, dest_dir, name, progress):
        seen["url"] = url
        out = dest_dir / (name or "file.bin")
        out.write_bytes(b"x" * 100)
        return [out]

    async def fake_probe(url, headers=None):
        return (url, 100, 10.0 if "fast" in url else 1.0)

    async def no_deps():
        return None

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr(provider, "_download_aria2", fake_download)
    monkeypatch.setattr(provider, "_probe_url", fake_probe)

    urls = ["https://slow.example/file.bin", "https://fast.example/file.bin"]
    asyncio.run(provider.download_file({}, {"id": urls[0], "urls": urls, "name": "file.bin", "size": 100}, tmp_path, JobState("links-rank", {})))

    assert seen["url"] == ["https://fast.example/file.bin", "https://slow.example/file.bin"]

def test_links_provider_rejects_incomplete_download(tmp_path, monkeypatch):
    provider = LinksProvider()

    async def fake_download(url, dest_dir, name, progress):
        out = dest_dir / (name or "file.bin")
        out.write_bytes(b"x" * 10)
        return [out]

    async def no_deps():
        return None

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr(provider, "_download_aria2", fake_download)

    try:
        asyncio.run(provider.download_file({}, {"id": "https://example.com/file.bin", "name": "file.bin", "size": 100}, tmp_path, JobState("links-short", {})))
    except ProviderFailure as exc:
        assert exc.code == "DOWNLOAD_INCOMPLETE"
    else:
        raise AssertionError("expected incomplete download failure")

def test_links_provider_rejects_gofile_page_with_direct_link_hint(tmp_path, monkeypatch):
    provider = LinksProvider()

    async def no_deps():
        return None

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)

    try:
        asyncio.run(provider.download_file({}, {"id": "https://gofile.io/d/abc123", "name": "abc123"}, tmp_path, JobState("gofile-page", {})))
    except ProviderFailure as exc:
        assert exc.code == "SOURCE_FILE_NOT_FOUND"
        assert "store-*.gofile.io/download/web/" in exc.message
    else:
        raise AssertionError("expected ProviderFailure")

def test_links_provider_routes_magnet_and_torrent_to_aria2_torrent(tmp_path, monkeypatch):
    provider = LinksProvider()
    seen = []

    async def no_deps():
        return None

    async def fake_torrent(url, dest_dir, progress):
        seen.append(url)
        out = dest_dir / f"file{len(seen)}.bin"
        out.write_text("ok")
        return [out]

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr(provider, "_download_torrent", fake_torrent)

    asyncio.run(provider.download_file({}, {"id": "magnet:?xt=urn:btih:abc", "name": "magnet"}, tmp_path, JobState("magnet", {})))
    asyncio.run(provider.download_file({}, {"id": "https://example.com/archive.torrent", "name": "archive.torrent"}, tmp_path, JobState("torrent", {})))

    assert seen == ["magnet:?xt=urn:btih:abc", "https://example.com/archive.torrent"]

def test_links_provider_ytdlp_passes_custom_headers(tmp_path, monkeypatch):
    provider = LinksProvider()
    seen = {}

    async def no_deps():
        return None

    async def fake_ytdlp(url, dest_dir, name, progress, headers=None):
        seen["url"] = url
        seen["name"] = name
        seen["headers"] = headers
        out = dest_dir / (name or "video.mp4")
        out.write_text("video-ok")
        return [out]

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr(provider, "_download_ytdlp", fake_ytdlp)

    payload = {
        "id": "https://example.com/live/master.m3u8",
        "name": "stream.mp4",
        "headers": {
            "Referer": "https://example.com/watch/123",
            "User-Agent": "VaultBoxSniffer/1.0",
            "Origin": "https://example.com"
        }
    }
    out = asyncio.run(provider.download_file({}, payload, tmp_path, JobState("links-ytdlp", {})))

    assert out.name == "stream.mp4"
    assert seen["url"] == "https://example.com/live/master.m3u8"
    assert seen["headers"]["Referer"] == "https://example.com/watch/123"
    assert seen["headers"]["User-Agent"] == "VaultBoxSniffer/1.0"

def test_links_provider_aria2_passes_custom_headers(tmp_path, monkeypatch):
    provider = LinksProvider()
    seen = {}

    async def no_deps():
        return None

    async def fake_aria2(url, dest_dir, name, progress, headers=None):
        seen["url"] = url
        seen["name"] = name
        seen["headers"] = headers
        out = dest_dir / (name or "file.bin")
        out.write_text("file-ok")
        return [out]

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr(provider, "_download_aria2", fake_aria2)

    payload = {
        "id": "https://example.com/download.zip",
        "name": "download.zip",
        "meta": {
            "headers": {
                "Cookie": "session=abc123xyz"
            }
        }
    }
    out = asyncio.run(provider.download_file({}, payload, tmp_path, JobState("links-aria2", {})))

    assert out.name == "download.zip"
    assert seen["headers"]["Cookie"] == "session=abc123xyz"

def test_links_provider_sniffer_mp4_uses_stream_download(tmp_path, monkeypatch):
    provider = LinksProvider()
    seen = {}

    async def no_deps():
        return None

    async def fail_aria2(*args, **kwargs):
        raise AssertionError("aria2 should not be used for browser-bound media")

    async def fake_stream(url, dest, progress, *, headers=None, phase="download", on_verify=None, **kwargs):
        seen.update({"url": url, "dest": dest, "headers": headers})
        dest.write_text("video-ok")
        return dest

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr(provider, "_download_aria2", fail_aria2)
    monkeypatch.setattr("src.providers.links.stream_download", fake_stream)

    payload = {
        "id": "https://cdn.example/video.mp4?sig=1",
        "name": "video.mp4",
        "type": "mp4",
        "headers": {
            "Origin": "https://miixdrop.top",
            "Referer": "https://miixdrop.top/",
            "User-Agent": "VaultBoxSniffer/1.0",
        },
    }
    out = asyncio.run(provider.download_file({}, payload, tmp_path, JobState("links-sniffer-mp4", {})))

    assert out.name == "video.mp4"
    assert seen["url"] == payload["id"]
    assert seen["headers"]["Referer"] == "https://miixdrop.top/"
    assert seen["headers"]["Accept-Encoding"] == "identity"

def test_links_provider_aria2_code_22_falls_back_to_stream_download(tmp_path, monkeypatch):
    provider = LinksProvider()
    seen = {}

    async def no_deps():
        return None

    async def fake_aria2(*args, **kwargs):
        raise ProviderFailure("DOWNLOAD_FAILED", "aria2c exited with code 22")

    async def fake_stream(url, dest, progress, *, headers=None, phase="download", on_verify=None, **kwargs):
        seen["headers"] = headers
        dest.write_text("ok")
        return dest

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr(provider, "_download_aria2", fake_aria2)
    monkeypatch.setattr("src.providers.links.stream_download", fake_stream)

    out = asyncio.run(provider.download_file({}, {"id": "https://example.com/file.zip", "name": "file.zip"}, tmp_path, JobState("links-aria2-fallback", {})))

    assert out.name == "file.zip"
    assert seen["headers"]["Accept-Encoding"] == "identity"

def test_links_provider_direct_403_is_download_failed(tmp_path, monkeypatch):
    provider = LinksProvider()

    class Stream:
        status_code = 403
        headers = {}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class Client:
        def __init__(self, *args, **kwargs):
            return None

        def stream(self, method, url, headers):
            return Stream()

    async def no_deps():
        return None

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr("src.providers.base.httpx.AsyncClient", Client)

    try:
        asyncio.run(provider.download_file({}, {"id": "https://cdn.example/video.mp4", "name": "video.mp4", "type": "mp4", "headers": {"Referer": "https://site.test/"}}, tmp_path, JobState("links-403", {})))
    except ProviderFailure as exc:
        assert exc.code == "DOWNLOAD_FAILED"
        assert "original browser/IP" in exc.message
        assert exc.details["status"] == 403
    else:
        raise AssertionError("expected direct 403 failure")

def test_links_provider_size_probe_passes_headers(tmp_path, monkeypatch):
    provider = LinksProvider()
    seen = []

    async def fake_probe(url, headers=None):
        seen.append((url, headers))
        return (url, 100, 1.0)

    monkeypatch.setattr(provider, "_probe_url", fake_probe)

    urls = ["https://slow.example/file.bin", "https://fast.example/file.bin"]
    asyncio.run(provider._filter_urls_by_size(urls, 100, {"Referer": "https://site.test/"}))

    assert seen == [(urls[0], {"Referer": "https://site.test/"}), (urls[1], {"Referer": "https://site.test/"})]

def test_links_provider_reads_aria2_carriage_return_progress(tmp_path, monkeypatch):
    provider = LinksProvider()
    out = tmp_path / "done.bin"
    out.write_text("ok")

    class Stdout:
        def __init__(self):
            self.chunks = [
                b"[#abc 1MiB/4MiB(25%) CN:1 DL:1MiB]\r",
                b"[#abc 3MiB/4MiB(75%) CN:1 DL:2MiB]\r",
                b"",
            ]

        async def read(self, _size):
            return self.chunks.pop(0)

    class Proc:
        stdout = Stdout()
        returncode = 0

        async def wait(self):
            return None

    async def fake_exec(*args, **kwargs):
        return Proc()

    monkeypatch.setattr("src.providers.links.asyncio.create_subprocess_exec", fake_exec)
    job = JobState("aria2-cr", {})

    asyncio.run(provider._run_aria2_cmd(["aria2c", "magnet:?xt=urn:btih:abc"], tmp_path, job))

    assert job.progress.download == 75
    assert job.bytes_done == 3 * 1024 * 1024
    assert job.bytes_total == 4 * 1024 * 1024

def test_links_source_uploads_all_landed_files(tmp_path, monkeypatch):
    dirs = {"input": tmp_path / "input", "output": tmp_path / "output"}
    dirs["input"].mkdir()
    dirs["output"].mkdir()
    uploaded = []

    class LinkSource:
        async def download_file(self, credentials, item, local_path, progress):
            (local_path / "one.txt").write_text("1")
            (local_path / "nested").mkdir(exist_ok=True)
            (local_path / "nested" / "two.txt").write_text("2")
            progress.files_downloaded += 1
            return local_path / "one.txt"

    class Target:
        async def upload_folder(self, credentials, local_dir, target_ref, progress):
            uploaded.extend(p.relative_to(local_dir).as_posix() for p in local_dir.rglob("*") if p.is_file())
            progress.files_to_upload = len(uploaded)
            progress.files_uploaded = len(uploaded)
            return {"ok": True}

    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "links", LinkSource())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", Target())

    payload = {
        "source": {"provider": "links", "items": [{"id": "https://example.com/archive.torrent", "type": "file"}]},
        "target": {"provider": "drive", "credentials": {}, "folder": {}},
        "options": {"cleanupAfterFinish": False},
    }
    job = JobState("links-all", payload)

    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    assert set(uploaded) == {"nested/two.txt", "one.txt"}

def test_archive_detection_supports_common_and_split_formats(tmp_path):
    names = [
        "a.zip", "b.7z", "c.rar", "d.tar.gz", "e.iso",
        "movie.7z.001", "movie.7z.002",
        "book.zip.001", "book.zip.002",
        "rarset.part01.rar", "rarset.part02.rar",
        "manual.part.rar", "notapart1.rar", "chapter part1.rar",
        "old.rar", "old.r00",
    ]
    for name in names:
        (tmp_path / name).write_text("x")

    picked = {p.name for p in archives(tmp_path)}

    assert {"a.zip", "b.7z", "c.rar", "d.tar.gz", "e.iso", "movie.7z.001", "book.zip.001", "rarset.part01.rar", "manual.part.rar", "notapart1.rar", "chapter part1.rar", "old.rar"} <= picked
    assert {"movie.7z.002", "book.zip.002", "rarset.part02.rar", "old.r00"}.isdisjoint(picked)
    assert is_archive_name("anything.001")
    assert not is_archive_name("anything.002")

def test_multipart_rar_with_glob_chars_does_not_fail_precheck(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    archive = input_dir / "[XR Unc3ns0red] name.part1.rar"
    archive.write_text("x")

    class Proc:
        returncode = 0

        async def communicate(self):
            return b"", None

    async def fake_exec(*args, **kwargs):
        target = Path(args[-1]) if args[0] == "unrar" else Path(next(arg for arg in args if str(arg).startswith("-o"))[2:])
        target.mkdir(parents=True, exist_ok=True)
        (target / "ok.jpg").write_text("ok")
        return Proc()

    monkeypatch.setattr(extractor_mod.shutil, "which", lambda name: name)
    monkeypatch.setattr(extractor_mod.asyncio, "create_subprocess_exec", fake_exec)

    out = asyncio.run(extractor_mod.extract_archives(input_dir, output_dir, JobState("globchars", {}), None))

    assert [p.relative_to(output_dir).as_posix() for p in out] == ["[XR Unc3ns0red] name/ok.jpg"]

def test_extract_failure_falls_back_to_original_archive_files(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    (input_dir / "broken.part01.rar").write_text("x")
    (input_dir / "broken.part02.rar").write_text("x")
    (input_dir / "note.txt").write_text("ok")

    class Proc:
        returncode = 2

        async def communicate(self):
            return b"Wrong password", None

    async def fake_exec(*args, **kwargs):
        return Proc()

    monkeypatch.setattr(extractor_mod.shutil, "which", lambda name: "7z")
    monkeypatch.setattr(extractor_mod.asyncio, "create_subprocess_exec", fake_exec)

    out = asyncio.run(extractor_mod.extract_archives(input_dir, output_dir, JobState("extract-fail", {}), ["bad"]))

    assert {p.name for p in out} == {"broken.part01.rar", "broken.part02.rar", "note.txt"}
    assert all(p.is_relative_to(output_dir) for p in out)

def test_extract_missing_7z_falls_back_to_original_files(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    (input_dir / "a.zip").write_text("zip")

    monkeypatch.setattr(extractor_mod, "_find_7z", lambda: "7z_missing_bin")
    monkeypatch.setattr(extractor_mod.shutil, "which", lambda name: None)
    out = asyncio.run(extractor_mod.extract_archives(input_dir, output_dir, JobState("no-7z", {}), ["pw"]))

    assert [p.relative_to(output_dir).as_posix() for p in out] == ["a.zip"]

def test_rar_extract_prefers_unrar(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    (input_dir / "ok.rar").write_text("x")
    calls = []

    class Proc:
        returncode = 0

        async def communicate(self):
            return b"", None

    async def fake_exec(*args, **kwargs):
        calls.append(args)
        return Proc()

    monkeypatch.setattr(extractor_mod.shutil, "which", lambda name: name)
    monkeypatch.setattr(extractor_mod.asyncio, "create_subprocess_exec", fake_exec)

    asyncio.run(extractor_mod.extract_archives(input_dir, output_dir, JobState("rar-unrar", {}), ["ok"]))

    assert calls[0][0] == "unrar"
    assert "-p-" in calls[0]

def test_extract_tries_no_password_before_password_candidates(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    (input_dir / "locked.zip").write_text("x")
    calls = []

    class Proc:
        def __init__(self, returncode):
            self.returncode = returncode

        async def communicate(self):
            return (b"" if self.returncode == 0 else b"Wrong password"), None

    async def fake_exec(*args, **kwargs):
        calls.append(args)
        out_arg = next(arg for arg in args if str(arg).startswith("-o"))
        if "-ppw1" not in args:
            return Proc(2)
        Path(str(out_arg)[2:]).mkdir(parents=True, exist_ok=True)
        (Path(str(out_arg)[2:]) / "ok.jpg").write_text("ok")
        return Proc(0)

    monkeypatch.setattr(extractor_mod.shutil, "which", lambda name: "7z")
    monkeypatch.setattr(extractor_mod.asyncio, "create_subprocess_exec", fake_exec)

    job = JobState("pw-order", {})
    asyncio.run(extractor_mod.extract_archives(input_dir, output_dir, job, ["pw1", "pw2"]))

    assert not any(str(arg).startswith("-p") for arg in calls[0])
    assert "-ppw1" in calls[1]
    assert "Archive password candidates: 2; trying no-password first, then password candidates" in job.logs
    assert "Trying 7z without password" in job.logs
    assert "Trying 7z with password #1" in job.logs

def test_extract_mixed_success_and_fallback_are_staged_together(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    (input_dir / "good.zip").write_text("x")
    (input_dir / "bad.part01.rar").write_text("x")
    (input_dir / "bad.part02.rar").write_text("x")
    (input_dir / "note.txt").write_text("ok")

    class Proc:
        def __init__(self, returncode):
            self.returncode = returncode

        async def communicate(self):
            return (b"" if self.returncode == 0 else b"Wrong password"), None

    async def fake_exec(*args, **kwargs):
        archive = Path(args[-1])
        if archive.name == "good.zip":
            out_arg = next(arg for arg in args if str(arg).startswith("-o"))
            (Path(str(out_arg)[2:]) / "good.jpg").write_text("ok")
            return Proc(0)
        return Proc(2)

    monkeypatch.setattr(extractor_mod.shutil, "which", lambda name: "7z" if name == "7z" else None)
    monkeypatch.setattr(extractor_mod.asyncio, "create_subprocess_exec", fake_exec)

    out = asyncio.run(extractor_mod.extract_archives(input_dir, output_dir, JobState("mixed", {}), ["bad"]))

    assert {p.relative_to(output_dir).as_posix() for p in out} == {"good/good.jpg", "bad.part01.rar", "bad.part02.rar", "note.txt"}

def test_archive_extract_keeps_parent_folder_and_archive_folder(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    (input_dir / "testA").mkdir(parents=True)
    (input_dir / "testA" / "testZip.rar").write_text("x")
    (input_dir / "testA" / "img1.png").write_text("ok")

    class Proc:
        returncode = 0

        async def communicate(self):
            return b"", None

    async def fake_exec(*args, **kwargs):
        target = Path(args[-1]) if args[0] == "unrar" else Path(next(arg for arg in args if str(arg).startswith("-o"))[2:])
        target.mkdir(parents=True, exist_ok=True)
        (target / "unzipped.png").write_text("ok")
        return Proc()

    monkeypatch.setattr(extractor_mod.shutil, "which", lambda name: name)
    monkeypatch.setattr(extractor_mod.asyncio, "create_subprocess_exec", fake_exec)

    out = asyncio.run(extractor_mod.extract_archives(input_dir, output_dir, JobState("paths", {}), ["ok"]))

    assert {p.relative_to(output_dir).as_posix() for p in out} == {"testA/testZip/unzipped.png", "testA/img1.png"}

def test_archive_extract_flattens_same_name_root_folder(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    (input_dir / "folderA.rar").write_text("x")

    class Proc:
        returncode = 0

        async def communicate(self):
            return b"", None

    async def fake_exec(*args, **kwargs):
        target = Path(args[-1]) if args[0] == "unrar" else Path(next(arg for arg in args if str(arg).startswith("-o"))[2:])
        (target / "folderA").mkdir(parents=True, exist_ok=True)
        (target / "folderA" / "file.txt").write_text("ok")
        return Proc()

    monkeypatch.setattr(extractor_mod.shutil, "which", lambda name: name)
    monkeypatch.setattr(extractor_mod.asyncio, "create_subprocess_exec", fake_exec)

    out = asyncio.run(extractor_mod.extract_archives(input_dir, output_dir, JobState("flatten", {}), None))

    assert [p.relative_to(output_dir).as_posix() for p in out] == ["folderA/file.txt"]

def test_extract_without_archives_stages_input_files(tmp_path, monkeypatch):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    (input_dir / "folder").mkdir()
    (input_dir / "folder" / "note.txt").write_text("ok")

    monkeypatch.setattr(extractor_mod.shutil, "which", lambda name: "7z")

    out = asyncio.run(extractor_mod.extract_archives(input_dir, output_dir, JobState("plain", {}), None))

    assert [p.relative_to(output_dir).as_posix() for p in out] == ["folder/note.txt"]

def test_optimize_extract_folder_download_keeps_archive_parts(tmp_path):
    class Provider(base_mod.BaseProvider):
        async def validate_credentials(self, credentials):
            return {"ok": True}

        async def list_files(self, credentials, path_or_id):
            return {"items": [
                {"type": "file", "id": "a1", "name": "set.part1.rar"},
                {"type": "file", "id": "a2", "name": "set.part2.rar"},
                {"type": "file", "id": "note", "name": "note.txt"},
            ]}

        async def download_file(self, credentials, file_ref, local_path: Path, progress: JobState):
            local_path.write_text("x")
            return local_path

        async def upload_file(self, credentials, local_path, target_ref, progress):
            return {"ok": True}

    job = JobState("archive-parts", {"options": {"optimize_image": True, "extract": True}})

    out = asyncio.run(Provider().download_folder({}, {"id": "/", "name": "root"}, tmp_path, job))

    assert {p.name for p in out} == {"set.part1.rar", "set.part2.rar"}
    assert any("note.txt" in line and "ignored by image optimizer" in line for line in job.logs)
    assert not any("set.part" in line and "ignored by image optimizer" in line for line in job.logs)

def test_optimize_queue_unzip_fallback_uploads_archive_and_passwords(monkeypatch):
    class Source:
        async def download_file(self, credentials, file_ref, local_dir: Path, progress: JobState):
            path = local_dir / file_ref["name"]
            path.write_text("zip")
            return path

    dst = UploadRecorder()
    old = dict(PROVIDERS)
    seen_passwords = []

    async def fake_extract(input_dir, output_dir, progress, password=None, delete_archive=False):
        seen_passwords.append(password)
        output_dir.mkdir(parents=True, exist_ok=True)
        out = []
        for archive in sorted(input_dir.glob("*.zip")):
            target = output_dir / archive.name
            target.write_text("zip")
            out.append(target)
        return out

    def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
        for path in input_dir.rglob("*"):
            if path.is_file():
                target = output_dir / path.relative_to(input_dir)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        return []

    PROVIDERS.update({"fake-source": Source(), "fake-dst": dst})
    monkeypatch.setattr(transfer_job_mod, "extract_archives", fake_extract)
    monkeypatch.setattr(image_optimizer, "optimize_directory", fake_optimize)
    try:
        job = JobState("opt-unzip-fallback", {
            "source": {"provider": "fake-source", "items": [
                {"type": "file", "id": "a", "name": "a.zip"},
                {"type": "file", "id": "b", "name": "b.zip"},
            ]},
            "target": {"provider": "fake-dst", "folder": {"id": "/", "path": "/"}},
            "options": {"cleanupAfterFinish": False, "optimize_image": True, "extract": True, "archive_passwords": ["pw1", "pw2"], "replace": True},
        })
        asyncio.run(run_transfer(job))
    finally:
        PROVIDERS.clear()
        PROVIDERS.update(old)
        __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-unzip-fallback")

    assert job.status == "completed", job.error
    # A multi-file queue is one optimize pass, so extraction runs once for the whole batch.
    assert seen_passwords == [["pw1", "pw2"]]
    assert [call[1].name for call in dst.calls] == ["a.zip", "b.zip"]

def test_upload_new_after_batch_unzip_keeps_selected_target_folder(monkeypatch):
    class Source:
        async def download_file(self, credentials, file_ref, local_dir: Path, progress: JobState):
            path = local_dir / str(file_ref["path"]).strip("/")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("zip")
            return path

    dst = UploadRecorder()
    old = dict(PROVIDERS)

    async def fake_extract(input_dir, output_dir, progress, password=None, delete_archive=False):
        output_dir.mkdir(parents=True, exist_ok=True)
        out = []
        for archive in sorted(input_dir.rglob("*.zip")):
            target = output_dir / archive.parent.relative_to(input_dir) / archive.stem / "img.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("img")
            out.append(target)
        return out

    def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
        results = []
        for path in sorted(input_dir.rglob("*.jpg")):
            rel = path.relative_to(input_dir)
            target = output_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            results.append({"name": rel.as_posix(), "source_name": rel.as_posix(), "original_size": 1, "optimized_size": 1, "status": "ok", "quality": 95})
        return results

    PROVIDERS.update({"fake-source": Source(), "fake-dst": dst})
    monkeypatch.setattr(transfer_job_mod, "extract_archives", fake_extract)
    monkeypatch.setattr(image_optimizer, "optimize_directory", fake_optimize)
    try:
        job = JobState("opt-unzip-upload-new-target", {
            "source": {"provider": "fake-source", "items": [
                {"type": "file", "id": "/A/a.zip", "path": "/A/a.zip", "name": "a.zip"},
                {"type": "file", "id": "/B/b.zip", "path": "/B/b.zip", "name": "b.zip"},
            ]},
            "target": {"provider": "fake-dst", "folder": {"id": "/selected", "path": "/selected"}},
            "options": {"cleanupAfterFinish": False, "optimize_image": True, "extract": True, "confirm_action": "upload_new"},
        })
        asyncio.run(run_transfer(job))
    finally:
        PROVIDERS.clear()
        PROVIDERS.update(old)
        __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-unzip-upload-new-target")

    assert job.status == "completed", job.error
    assert [ref["id"] for ref in dst.target_refs] == ["/selected", "/selected"]
    assert [ref["relative_path"] for ref in dst.target_refs] == ["results/A/a/img.jpg", "results/B/b/img.jpg"]

def test_optimize_archive_without_extract_skips_download_and_upload():
    class Source:
        async def download_file(self, credentials, file_ref, local_dir: Path, progress: JobState):
            raise AssertionError("archive should not download")

    class Dst:
        async def upload_file(self, credentials, local_path, target_ref, progress):
            raise AssertionError("archive should not upload")

    old = dict(PROVIDERS)
    PROVIDERS.update({"fake-source": Source(), "fake-dst": Dst()})
    try:
        job = JobState("opt-archive-no-extract", {
            "source": {"provider": "fake-source", "items": [{"type": "file", "id": "a", "name": "a.zip"}]},
            "target": {"provider": "fake-dst", "folder": {"id": "/", "path": "/"}},
            "options": {"cleanupAfterFinish": False, "optimize_image": True, "extract": False},
        })
        asyncio.run(run_transfer(job))
    finally:
        PROVIDERS.clear()
        PROVIDERS.update(old)
        __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-archive-no-extract")

    assert job.status == "completed", job.error
    assert job.files_downloaded == 0
    assert job.files_uploaded == 0
    assert job.files_skipped == 1
    assert job.optimized_files == [{
        "name": "a.zip",
        "source_name": "a.zip",
        "original_size": 0,
        "optimized_size": 0,
        "status": "Skipped",
        "quality": "-",
    }]
    assert any("Archive ignored by image optimizer" in line for line in job.logs)

def test_drive_mount_download_and_upload(tmp_path, monkeypatch):
    mount = tmp_path / "MyDrive"
    mount.mkdir()
    source = mount / "in.txt"
    source.write_text("ok")
    monkeypatch.setattr(drive_mod, "DRIVE_MOUNT", mount)
    provider = DriveProvider()
    job = JobState("drive-mount", {})

    downloaded = asyncio.run(provider.download_file({"mount": True}, {"path": "/in.txt"}, tmp_path / "input", job))
    assert downloaded.read_text() == "ok"

    uploaded = asyncio.run(provider.upload_file({"mount": True}, downloaded, {"path": "/out", "relative_path": "copy.txt"}, job))
    assert uploaded["path"] == "out/copy.txt"
    assert (mount / "out" / "copy.txt").read_text() == "ok"

def test_drive_mount_required(tmp_path, monkeypatch):
    monkeypatch.setattr(drive_mod, "DRIVE_MOUNT", tmp_path / "missing")
    provider = DriveProvider()

    try:
        asyncio.run(provider.download_file({"mount": True}, {"path": "/x.txt"}, tmp_path, JobState("drive-missing", {})))
    except ProviderFailure as exc:
        assert exc.code == "DRIVE_NOT_MOUNTED"
    else:
        raise AssertionError("expected DRIVE_NOT_MOUNTED")

def test_drive_mount_source_id_without_token_fails_with_path_hint(tmp_path, monkeypatch):
    mount = tmp_path / "MyDrive"
    mount.mkdir()
    monkeypatch.setattr(drive_mod, "DRIVE_MOUNT", mount)
    provider = DriveProvider()

    try:
        asyncio.run(provider.download_file({"mount": True}, {"id": "drive-file-id", "path": "id:drive-file-id"}, tmp_path, JobState("drive-id", {})))
    except ProviderFailure as exc:
        assert exc.code == "SOURCE_FILE_NOT_FOUND"
        assert "MyDrive path" in exc.message
    else:
        raise AssertionError("expected SOURCE_FILE_NOT_FOUND")

def test_provider_folder_locks_are_loop_local():
    async def lock(provider):
        return base_mod.dict_lock(provider._folder_locks(provider), ("root", "a"))

    for provider in (DriveProvider(), TeraBoxProvider()):
        first = asyncio.run(lock(provider))
        second = asyncio.run(lock(provider))
        assert first is not second

def test_provider_folder_locks_are_per_key():
    async def locks(provider):
        store = provider._folder_locks(provider)
        return base_mod.dict_lock(store, ("root", "a")), base_mod.dict_lock(store, ("root", "b")), base_mod.dict_lock(store, ("root", "a"))

    for provider in (DriveProvider(), TeraBoxProvider()):
        first, other, again = asyncio.run(locks(provider))
        assert first is not other
        assert first is again

def test_drive_api_mode_validate_does_not_require_mount(monkeypatch, tmp_path):
    monkeypatch.setattr(drive_mod, "DRIVE_MOUNT", tmp_path / "missing")

    class Response:
        status_code = 200

        def json(self):
            return {"user": {"emailAddress": "a@example.com"}}

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def request(self, method, url, **kwargs):
            return Response()

    monkeypatch.setattr(drive_mod.httpx, "AsyncClient", Client)

    out = asyncio.run(DriveProvider().validate_credentials({"access_token": "A", "mount": False}))

    assert out["ok"] is True

def test_drive_api_download_uses_media_endpoint(monkeypatch, tmp_path):
    calls = []

    class Response:
        status_code = 200

        def json(self):
            return {"id": "file1", "name": "a.txt", "mimeType": "text/plain"}

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def request(self, method, url, **kwargs):
            return Response()

    async def fake_stream_download(url, dest, progress, *, headers=None, phase="download"):
        calls.append((url, headers))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("ok")
        return dest

    monkeypatch.setattr(drive_mod.httpx, "AsyncClient", Client)
    monkeypatch.setattr(drive_mod, "stream_download", fake_stream_download)

    out = asyncio.run(DriveProvider().download_file({"access_token": "A", "mount": False}, {"id": "file1"}, tmp_path, JobState("drive-api-download", {})))

    assert out.read_text() == "ok"
    assert calls == [(f"{drive_mod.DRIVE_API}/files/file1?alt=media&supportsAllDrives=true", {"Authorization": "Bearer A"})]

def test_drive_api_upload_uses_resumable_endpoint(monkeypatch, tmp_path):
    calls = []

    class InitResponse:
        status_code = 200
        headers = {"Location": "https://upload.test/session"}

    class DoneResponse:
        status_code = 200
        headers = {}

        def json(self):
            return {"id": "file1", "name": "a.txt"}

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def request(self, method, url, **kwargs):
            calls.append((method, url))
            return InitResponse()

        async def put(self, url, **kwargs):
            calls.append(("PUT", url))
            return DoneResponse()

    monkeypatch.setattr(drive_mod.httpx, "AsyncClient", Client)
    monkeypatch.setattr(drive_mod, "API_MULTIPART_MAX", 1)
    path = tmp_path / "a.txt"
    path.write_text("ok")

    out = asyncio.run(DriveProvider().upload_file({"access_token": "A", "mount": False}, path, {"id": "root"}, JobState("drive-api-upload", {})))

    assert out["id"] == "file1"
    assert calls == [("POST", f"{drive_mod.DRIVE_UPLOAD_API}/files"), ("PUT", "https://upload.test/session")]

def test_drive_api_upload_uses_multipart_for_small_files(monkeypatch, tmp_path):
    calls = []
    seen = {}

    class Response:
        status_code = 200
        headers = {}
        text = ""

        def json(self):
            return {"id": "file1", "name": "a.txt"}

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def request(self, method, url, **kwargs):
            calls.append((method, url, (kwargs.get("params") or {}).get("uploadType")))
            seen["body"] = kwargs["content"]
            seen["type"] = (kwargs.get("headers") or {}).get("Content-Type", "")
            return Response()

        async def put(self, url, **kwargs):
            calls.append(("PUT", url, None))
            return Response()

    monkeypatch.setattr(drive_mod.httpx, "AsyncClient", Client)
    path = tmp_path / "a.txt"
    path.write_text("ok")

    out = asyncio.run(DriveProvider().upload_file({"access_token": "A", "mount": False}, path, {"id": "root"}, JobState("drive-api-small", {})))

    assert out["id"] == "file1"
    assert calls == [("POST", f"{drive_mod.DRIVE_UPLOAD_API}/files", "multipart")]
    assert seen["type"].startswith("multipart/related; boundary=")
    assert isinstance(seen["body"], bytes)
    assert b'"parents": ["root"]' in seen["body"]
    assert seen["body"].endswith(b"\r\n\r\nok\r\n--" + seen["type"].split("boundary=")[1].encode() + b"--\r\n")

def test_drive_api_upload_preserves_relative_parent(monkeypatch, tmp_path):
    seen = {}

    class Response:
        status_code = 200
        headers = {"Location": "https://upload.test/session"}
        text = ""

        def __init__(self, payload=None):
            self._payload = payload or {}

        def json(self):
            return self._payload

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def request(self, method, url, **kwargs):
            if method == "GET":
                return Response({"files": []})
            if url == f"{drive_mod.DRIVE_API}/files":
                seen["created"] = kwargs["json"]
                return Response({"id": "folderA-id", "name": "folderA"})
            seen["uploaded"] = json.loads(kwargs["content"])
            return Response()

        async def put(self, url, **kwargs):
            return Response({"id": "file1", "name": "image1.jpg"})

    monkeypatch.setattr(drive_mod.httpx, "AsyncClient", Client)
    monkeypatch.setattr(drive_mod, "API_MULTIPART_MAX", 1)
    path = tmp_path / "image1.jpg"
    path.write_text("ok")

    out = asyncio.run(DriveProvider().upload_file({"access_token": "A", "mount": False}, path, {"id": "root", "relative_path": "folderA/image1.jpg"}, JobState("drive-api-folder", {})))

    assert out["id"] == "file1"
    assert seen["created"]["name"] == "folderA"
    assert seen["created"]["parents"] == ["root"]
    assert seen["uploaded"]["name"] == "image1.jpg"
    assert seen["uploaded"]["parents"] == ["folderA-id"]

def test_drive_api_upload_folder_reuses_concurrent_parent(monkeypatch, tmp_path):
    state = {"folder_id": "", "creates": 0}

    class Response:
        status_code = 200
        headers = {"Location": "https://upload.test/session"}
        text = ""

        def __init__(self, payload=None):
            self._payload = payload or {}

        def json(self):
            return self._payload

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def request(self, method, url, **kwargs):
            if method == "GET":
                await asyncio.sleep(0.01)
                files = [{"id": state["folder_id"], "name": "folderA"}] if state["folder_id"] else []
                return Response({"files": files})
            if url == f"{drive_mod.DRIVE_API}/files":
                state["creates"] += 1
                state["folder_id"] = "folderA-id"
                return Response({"id": "folderA-id", "name": "folderA"})
            return Response()

        async def put(self, url, **kwargs):
            return Response({"id": "file1", "name": "image.jpg"})

    monkeypatch.setattr(drive_mod.httpx, "AsyncClient", Client)
    root = tmp_path / "root"
    folder = root / "folderA"
    folder.mkdir(parents=True)
    for idx in range(3):
        (folder / f"{idx}.jpg").write_text("ok")

    out = asyncio.run(DriveProvider().upload_folder({"access_token": "A", "mount": False}, root, {"id": "root"}, JobState("drive-api-race", {})))

    assert out["uploaded"] == 3
    assert state["creates"] == 1

def test_drive_web_session_validate_does_not_call_api(tmp_path):
    out = asyncio.run(DriveProvider().validate_credentials({
        "access_token": "SAPISIDHASH old",
        "cookies": {"SAPISID": "s"},
    }))

    assert out == {"ok": True, "authMode": "web_session"}

def test_drive_web_session_large_upload_uses_resumable(monkeypatch, tmp_path):
    calls = []

    class Init:
        status_code = 200
        headers = {"Location": "https://upload.test/session"}

    class Done:
        status_code = 200
        headers = {}

        def json(self):
            return {"id": "file1", "title": "big.bin"}

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, **kwargs):
            calls.append(("POST", url, kwargs.get("params")))
            return Init()

        async def put(self, url, **kwargs):
            calls.append(("PUT", url, kwargs["headers"].get("content-range")))
            return Done()

    monkeypatch.setattr(drive_mod.httpx, "AsyncClient", Client)
    path = tmp_path / "big.bin"
    path.write_bytes(b"x" * (drive_mod.WEB_MULTIPART_MAX + 1))

    out = asyncio.run(DriveProvider().upload_file({
        "access_token": "SAPISIDHASH old",
        "cookies": {"SAPISID": "s"},
    }, path, {"id": "root"}, JobState("drive-web-big", {})))

    assert out["id"] == "file1"
    assert calls[0][0] == "POST"
    assert calls[0][2]["uploadType"] == "resumable"
    assert "fields" not in calls[0][2]
    assert calls[1] == ("PUT", "https://upload.test/session", f"bytes 0-{path.stat().st_size - 1}/{path.stat().st_size}")


def test_drive_web_session_large_upload_reopens_session_after_403(monkeypatch, tmp_path):
    calls = []

    class Response:
        headers = {}
        text = ""

        def __init__(self, status_code=200, data=None, headers=None, text=""):
            self.status_code = status_code
            self._data = data or {}
            self.headers = headers or {}
            self.text = text

        def json(self):
            return self._data

    class Client:
        async def post(self, url, **kwargs):
            idx = sum(1 for c in calls if c[0] == "POST") + 1
            calls.append(("POST", idx, kwargs["headers"].get("cookie", "")))
            return Response(200, headers={"Location": f"https://upload.test/session-{idx}"})

        async def put(self, url, **kwargs):
            calls.append(("PUT", url, kwargs["headers"].get("cookie", "")))
            if "session-1" in url:
                return Response(403, text="expired")
            return Response(200, {"id": "file1", "title": "big.bin"})

    async def refresh(self, credentials):
        credentials["cookies"]["SAPISID"] = "new"
        return True

    monkeypatch.setattr(DriveProvider, "_client", lambda self: Client())
    monkeypatch.setattr(DriveProvider, "_refresh_web_session", refresh)
    path = tmp_path / "big.bin"
    path.write_bytes(b"x" * (drive_mod.WEB_MULTIPART_MAX + 1))

    out = asyncio.run(DriveProvider().upload_file({
        "access_token": "SAPISIDHASH old",
        "cookies": {"SAPISID": "old"},
    }, path, {"id": "root"}, JobState("drive-web-reopen", {})))

    assert out["id"] == "file1"
    assert calls == [
        ("POST", 1, "SAPISID=old"),
        ("PUT", "https://upload.test/session-1", "SAPISID=old"),
        ("PUT", "https://upload.test/session-1", "SAPISID=new"),
        ("POST", 2, "SAPISID=new"),
        ("PUT", "https://upload.test/session-2", "SAPISID=new"),
    ]

def test_drive_web_session_upload_maps_slash_to_root(monkeypatch, tmp_path):
    seen = {}

    class Response:
        status_code = 200

        def json(self):
            return {"id": "file1", "title": "a.txt"}

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, **kwargs):
            seen["body"] = kwargs["content"]
            return Response()

    monkeypatch.setattr(drive_mod.httpx, "AsyncClient", Client)
    path = tmp_path / "a.txt"
    path.write_text("ok")

    out = asyncio.run(DriveProvider().upload_file({
        "access_token": "SAPISIDHASH old",
        "cookies": {"SAPISID": "s"},
    }, path, {"id": "/", "path": "/"}, JobState("drive-web-root", {})))

    assert out["id"] == "file1"
    assert b'"parents": [{"id": "root"}]' in seen["body"]

def test_drive_web_session_upload_preserves_relative_parent(monkeypatch, tmp_path):
    seen = {}

    class Response:
        status_code = 200
        headers = {}
        text = ""

        def __init__(self, payload=None):
            self._payload = payload or {}

        def json(self):
            return self._payload

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, **kwargs):
            return Response({"items": []})

        async def post(self, url, **kwargs):
            if url == f"{drive_mod.DRIVE_WEB_FILES_API}/files":
                seen["created"] = kwargs["json"]
                return Response({"id": "folderA-id", "title": "folderA"})
            seen["body"] = kwargs["content"]
            return Response({"id": "file1", "title": "image1.jpg"})

    monkeypatch.setattr(drive_mod.httpx, "AsyncClient", Client)
    path = tmp_path / "image1.jpg"
    path.write_text("ok")

    out = asyncio.run(DriveProvider().upload_file({
        "access_token": "SAPISIDHASH old",
        "cookies": {"SAPISID": "s"},
    }, path, {"id": "root", "relative_path": "folderA/image1.jpg"}, JobState("drive-web-folder", {})))

    assert out["id"] == "file1"
    assert seen["created"]["title"] == "folderA"
    assert seen["created"]["parents"] == [{"id": "root"}]
    assert b'"parents": [{"id": "folderA-id"}]' in seen["body"]

def test_drive_web_session_upload_folder_reuses_concurrent_parent(monkeypatch, tmp_path):
    state = {"folder_id": "", "creates": 0}

    class Response:
        status_code = 200
        headers = {}
        text = ""

        def __init__(self, payload=None):
            self._payload = payload or {}

        def json(self):
            return self._payload

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, **kwargs):
            await asyncio.sleep(0.01)
            items = [{"id": state["folder_id"], "title": "folderA"}] if state["folder_id"] else []
            return Response({"items": items})

        async def post(self, url, **kwargs):
            if url == f"{drive_mod.DRIVE_WEB_FILES_API}/files":
                state["creates"] += 1
                state["folder_id"] = "folderA-id"
                return Response({"id": "folderA-id", "title": "folderA"})
            return Response({"id": "file1", "title": "image.jpg"})

    monkeypatch.setattr(drive_mod.httpx, "AsyncClient", Client)
    root = tmp_path / "root"
    folder = root / "folderA"
    folder.mkdir(parents=True)
    for idx in range(3):
        (folder / f"{idx}.jpg").write_text("ok")

    out = asyncio.run(DriveProvider().upload_folder({
        "access_token": "SAPISIDHASH old",
        "cookies": {"SAPISID": "s"},
    }, root, {"id": "root"}, JobState("drive-web-race", {})))

    assert out["uploaded"] == 3
    assert state["creates"] == 1

class OneFileFolderSource:
    async def download_folder(self, credentials, folder_ref, local_dir: Path, progress: JobState):
        path = local_dir / "only.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("ok")
        return [path]


class UploadRecorder:
    def __init__(self):
        self.calls = []
        self.target_refs = []

    async def upload_file(self, credentials, local_path, target_ref, progress):
        self.calls.append(("file", local_path))
        self.target_refs.append(target_ref)
        return {"ok": True}

    async def upload_folder(self, credentials, local_dir, target_ref, progress):
        self.calls.append(("folder", local_dir))
        self.target_refs.append(target_ref)
        return {"ok": True}


class TransferJobTests(TestCase):
    def test_optimize_multiple_files_uses_one_optimize_pass(self):
        class Source:
            def __init__(self):
                self.downloaded = []

            async def download_file(self, credentials, file_ref, local_dir: Path, progress: JobState):
                self.downloaded.append(file_ref["name"])
                path = local_dir / file_ref["name"]
                path.write_bytes(b"x")
                return path

        src = Source()
        dst = UploadRecorder()
        optimize_calls = []
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            optimize_calls.append(sorted(p.name for p in input_dir.glob("*.jpg")))
            output_dir.mkdir(parents=True, exist_ok=True)
            for name in optimize_calls[-1]:
                (output_dir / name).write_bytes(b"x")
            return [{"name": name, "original_size": 1, "optimized_size": 1, "status": "ok", "quality": 95} for name in optimize_calls[-1]]
        PROVIDERS.update({"fake-source": src, "fake-dst": dst})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-many-files-one-pass", {
                "source": {"provider": "fake-source", "items": [
                    {"type": "file", "id": "a", "name": "a.jpg"},
                    {"type": "file", "id": "b", "name": "b.jpg"},
                    {"type": "file", "id": "c", "name": "c.jpg"},
                ]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True, "confirm_action": "upload_new"},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-many-files-one-pass")

        self.assertEqual(src.downloaded, ["a.jpg", "b.jpg", "c.jpg"])
        self.assertEqual(optimize_calls, [["a.jpg", "b.jpg", "c.jpg"]])
        self.assertEqual(job.status, "completed", job.error)

    def test_optimize_batches_by_safe_disk_budget(self):
        gb = 1024 ** 3
        events = []
        case = self

        class Source:
            async def download_file(self, credentials, file_ref, local_dir: Path, progress: JobState):
                events.append(f"download:{file_ref['name']}")
                if file_ref["name"] == "b.jpg":
                    case.assertFalse((local_dir.parent / "batch-0").exists())
                path = local_dir / file_ref["name"]
                path.write_bytes(b"x")
                return path

        class Dst(UploadRecorder):
            async def upload_file(self, credentials, local_path, target_ref, progress):
                events.append(f"upload:{local_path.name}")
                return await super().upload_file(credentials, local_path, target_ref, progress)

            async def upload_folder(self, credentials, local_dir, target_ref, progress):
                events.append(f"upload:{','.join(sorted(p.name for p in local_dir.glob('*.jpg')))}")
                return await super().upload_folder(credentials, local_dir, target_ref, progress)

        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        old_disk = transfer_job_mod.shutil.disk_usage
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            names = sorted(p.name for p in input_dir.glob("*.jpg"))
            events.append(f"opt:{','.join(names)}")
            for name in names:
                (output_dir / name).write_bytes(b"x")
            return [{"name": name, "original_size": 1, "optimized_size": 1, "status": "ok", "quality": 95} for name in names]
        PROVIDERS.update({"fake-source": Source(), "fake-dst": Dst()})
        image_optimizer.optimize_directory = fake_optimize
        transfer_job_mod.shutil.disk_usage = lambda path: type("DU", (), {"free": 200 * gb})()
        try:
            job = JobState("opt-budget", {
                "source": {"provider": "fake-source", "items": [
                    {"type": "file", "id": "a", "name": "a.jpg", "size": 30 * gb},
                    {"type": "file", "id": "b", "name": "b.jpg", "size": 20 * gb},
                    {"type": "file", "id": "c", "name": "c.jpg", "size": 10 * gb},
                ]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True, "confirm_action": "upload_new"},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            transfer_job_mod.shutil.disk_usage = old_disk
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-budget")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(events, ["download:a.jpg", "opt:a.jpg", "upload:a.jpg", "download:b.jpg", "download:c.jpg", "opt:b.jpg,c.jpg", "upload:b.jpg", "upload:c.jpg"])
        self.assertIn("safe batch 40.0GB", "\n".join(job.logs))

    def test_extract_batches_by_third_disk_budget(self):
        gb = 1024 ** 3
        events = []

        class Source:
            async def download_file(self, credentials, file_ref, local_dir: Path, progress: JobState):
                events.append(f"download:{file_ref['name']}")
                path = local_dir / file_ref["name"]
                path.write_bytes(b"x")
                return path

        class Dst(UploadRecorder):
            async def upload_file(self, credentials, local_path, target_ref, progress):
                events.append(f"upload:{local_path.name}")
                return await super().upload_file(credentials, local_path, target_ref, progress)

        old = dict(PROVIDERS)
        old_extract = transfer_job_mod.extract_archives
        old_disk = transfer_job_mod.shutil.disk_usage
        async def fake_extract(input_dir, output_dir, progress, password=None, delete_archive=False):
            names = sorted(p.name for p in input_dir.glob("*"))
            events.append(f"extract:{','.join(names)}")
            output_dir.mkdir(parents=True, exist_ok=True)
            out = output_dir / f"{names[0]}.out"
            out.write_bytes(b"x")
            return [out]
        PROVIDERS.update({"fake-source": Source(), "fake-dst": Dst()})
        transfer_job_mod.extract_archives = fake_extract
        transfer_job_mod.shutil.disk_usage = lambda path: type("DU", (), {"free": 200 * gb})()
        try:
            job = JobState("extract-budget", {
                "source": {"provider": "fake-source", "items": [
                    {"type": "file", "id": "a", "name": "a.zip", "size": 20 * gb},
                    {"type": "file", "id": "b", "name": "b.zip", "size": 15 * gb},
                ]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False, "extract": True},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            transfer_job_mod.extract_archives = old_extract
            transfer_job_mod.shutil.disk_usage = old_disk
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("extract-budget")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(events, ["download:a.zip", "extract:a.zip", "upload:a.zip.out", "download:b.zip", "extract:b.zip", "upload:b.zip.out"])
        self.assertIn("safe batch 26.7GB", "\n".join(job.logs))

    def test_oversized_single_file_warns_but_runs_when_disk_has_room(self):
        gb = 1024 ** 3

        class Source:
            async def download_file(self, credentials, file_ref, local_dir: Path, progress: JobState):
                path = local_dir / file_ref["name"]
                path.write_bytes(b"x")
                return path

        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        old_disk = transfer_job_mod.shutil.disk_usage
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            out = output_dir / "huge.jpg"
            out.write_bytes(b"x")
            return [{"name": "huge.jpg", "original_size": 1, "optimized_size": 1, "status": "ok", "quality": 95}]
        PROVIDERS.update({"fake-source": Source(), "fake-dst": UploadRecorder()})
        image_optimizer.optimize_directory = fake_optimize
        transfer_job_mod.shutil.disk_usage = lambda path: type("DU", (), {"free": 200 * gb})()
        try:
            job = JobState("oversized-budget", {
                "source": {"provider": "fake-source", "items": [
                    {"type": "file", "id": "huge", "name": "huge.jpg", "size": 70 * gb},
                    {"type": "file", "id": "small", "name": "small.jpg", "size": 1 * gb},
                ]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True, "confirm_action": "upload_new"},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            transfer_job_mod.shutil.disk_usage = old_disk
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("oversized-budget")

        self.assertEqual(job.status, "completed", job.error)
        self.assertIn("above safe batch 40.0GB; allowing", "\n".join(job.logs))

    def test_folder_source_uploads_tree_even_when_one_file(self):
        dst = UploadRecorder()
        old = dict(PROVIDERS)
        PROVIDERS.update({"fake-source": OneFileFolderSource(), "fake-dst": dst})
        try:
            job = JobState("folder-one-file", {
                "source": {"provider": "fake-source", "items": [{"type": "folder", "name": "root"}]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": True},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)

        self.assertEqual(job.status, "completed")
        self.assertEqual(dst.calls[0][0], "folder")
        self.assertEqual(dst.calls[0][1].name, "input")

    def test_optimized_upload_new_goes_to_results_folder(self):
        class Source:
            async def download_file(self, credentials, file_ref, local_dir: Path, progress: JobState):
                path = local_dir / "a.jpg"
                path.write_bytes(b"x")
                return path

        dst = UploadRecorder()
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            out = output_dir / "a.jpg"
            out.write_bytes(b"x")
            return [{"name": "a.jpg", "original_size": 1, "optimized_size": 1, "status": "ok", "quality": 95}]
        PROVIDERS.update({"fake-source": Source(), "fake-dst": dst})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-results", {
                "source": {"provider": "fake-source", "items": [{"type": "file", "name": "a.jpg"}]},
                "target": {"provider": "fake-dst", "folder": {"id": "/photos", "path": "/photos"}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True},
            })
            def confirm():
                for _ in range(1000):
                    if job.status == "waiting_confirmation":
                        job.confirm_action = "upload_new"
                        job.confirm_event.set()
                        return
                    time.sleep(0.01)
            thread = threading.Thread(target=confirm)
            thread.start()
            asyncio.run(run_transfer(job))
            thread.join(timeout=1)
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-results")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(dst.target_refs[0]["relative_path"], "results/a.jpg")

    def test_optimized_confirmation_timeout_uploads_new(self):
        class Source:
            async def download_file(self, credentials, file_ref, local_dir: Path, progress: JobState):
                path = local_dir / "a.jpg"
                path.write_bytes(b"x")
                return path

        dst = UploadRecorder()
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        old_timeout = transfer_job_mod.CONFIRM_TIMEOUT_SECONDS
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            out = output_dir / "a.jpg"
            out.write_bytes(b"x")
            return [{"name": "a.jpg", "original_size": 1, "optimized_size": 1, "status": "ok", "quality": 95}]
        PROVIDERS.update({"fake-source": Source(), "fake-dst": dst})
        image_optimizer.optimize_directory = fake_optimize
        transfer_job_mod.CONFIRM_TIMEOUT_SECONDS = 0.01
        try:
            job = JobState("opt-timeout", {
                "source": {"provider": "fake-source", "items": [{"type": "file", "name": "a.jpg"}]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True, "replace": True},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            transfer_job_mod.CONFIRM_TIMEOUT_SECONDS = old_timeout
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-timeout")

        self.assertEqual(job.status, "completed", job.error)
        self.assertIn("Confirmation timeout", "\n".join(job.logs))
        self.assertEqual(dst.target_refs[0]["relative_path"], "results/a.jpg")

    def test_optimized_confirmation_timeout_falls_back_to_replace(self):
        class Source:
            async def download_file(self, credentials, file_ref, local_dir: Path, progress: JobState):
                path = local_dir / "a.jpg"
                path.write_bytes(b"x")
                return path

        class Dst(UploadRecorder):
            async def upload_file(self, credentials, local_path, target_ref, progress):
                if not (progress.payload.get("options") or {}).get("replace"):
                    raise ProviderFailure("UPLOAD_FAILED", "results folder unavailable")
                return await super().upload_file(credentials, local_path, target_ref, progress)

        dst = Dst()
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        old_timeout = transfer_job_mod.CONFIRM_TIMEOUT_SECONDS
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            out = output_dir / "a.jpg"
            out.write_bytes(b"x")
            return [{"name": "a.jpg", "original_size": 1, "optimized_size": 1, "status": "ok", "quality": 95}]
        PROVIDERS.update({"fake-source": Source(), "fake-dst": dst})
        image_optimizer.optimize_directory = fake_optimize
        transfer_job_mod.CONFIRM_TIMEOUT_SECONDS = 0.01
        try:
            job = JobState("opt-timeout-replace", {
                "source": {"provider": "fake-source", "items": [{"type": "file", "name": "a.jpg"}]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            transfer_job_mod.CONFIRM_TIMEOUT_SECONDS = old_timeout
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-timeout-replace")

        self.assertEqual(job.status, "completed", job.error)
        self.assertIn("retrying with replace", "\n".join(job.logs))
        self.assertTrue(job.payload["options"]["replace"])
        self.assertEqual(dst.target_refs[0]["relative_path"], "a.jpg")

    def test_optimized_folder_upload_new_goes_inside_selected_folder_results(self):
        class Source:
            async def download_folder(self, credentials, folder_ref, local_dir: Path, progress: JobState):
                path = local_dir / "a.jpg"
                path.write_bytes(b"x")
                return [path]

        dst = UploadRecorder()
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            out = output_dir / "testC" / "a.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"x")
            return [{"name": "testC/a.jpg", "original_size": 1, "optimized_size": 1, "status": "ok", "quality": 95}]
        PROVIDERS.update({"fake-source": Source(), "fake-dst": dst})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-folder-results", {
                "source": {"provider": "fake-source", "items": [{"type": "folder", "name": "testC", "id": "/testA/testC"}]},
                "target": {"provider": "fake-dst", "folder": {"id": "/testA/testC", "path": "/testA/testC"}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True},
            })
            def confirm():
                for _ in range(1000):
                    if job.status == "waiting_confirmation":
                        job.confirm_action = "upload_new"
                        job.confirm_event.set()
                        return
                    time.sleep(0.01)
            thread = threading.Thread(target=confirm)
            thread.start()
            asyncio.run(run_transfer(job))
            thread.join(timeout=1)
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-folder-results")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(dst.calls[0][1].name, "a.jpg")
        self.assertEqual(dst.target_refs[0]["relative_path"], "results/testC (optimized)/a.jpg")

    def test_optimized_folder_replace_uploads_into_selected_folder_without_nested_folder(self):
        class Source:
            async def download_folder(self, credentials, folder_ref, local_dir: Path, progress: JobState):
                path = local_dir / "a.jpg"
                path.write_bytes(b"x")
                return [path]

        dst = UploadRecorder()
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            out = output_dir / "testC" / "a.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"x")
            return [{"name": "testC/a.jpg", "original_size": 1, "optimized_size": 1, "status": "ok", "quality": 95}]
        PROVIDERS.update({"fake-source": Source(), "fake-dst": dst})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-folder-replace", {
                "source": {"provider": "fake-source", "items": [{"type": "folder", "name": "testC", "id": "/testA/testC"}]},
                "target": {"provider": "fake-dst", "folder": {"id": "/testA/testC", "path": "/testA/testC"}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True},
            })
            def confirm():
                for _ in range(1000):
                    if job.status == "waiting_confirmation":
                        job.confirm_action = "replace"
                        job.confirm_event.set()
                        return
                    time.sleep(0.01)
            thread = threading.Thread(target=confirm)
            thread.start()
            asyncio.run(run_transfer(job))
            thread.join(timeout=1)
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-folder-replace")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(dst.calls[0][1].name, "a.jpg")
        self.assertEqual(dst.target_refs[0]["relative_path"], "a.jpg")

    def test_optimized_folder_skips_non_candidates_before_download(self):
        class Source(base_mod.BaseProvider):
            def __init__(self):
                self.downloaded = []

            async def validate_credentials(self, credentials):
                return {"ok": True}

            async def list_files(self, credentials, path_or_id):
                return {"items": [
                    {"type": "file", "name": "large.jpg", "id": "a", "size": 4 * 1024 * 1024},
                    {"type": "file", "name": "small.jpg", "id": "s", "size": 1024},
                    {"type": "file", "name": "clip.mp4", "id": "v"},
                ]}

            async def download_file(self, credentials, file_ref, local_path: Path, progress: JobState):
                self.downloaded.append(file_ref["name"])
                path = local_path if local_path.suffix else local_path / file_ref["name"]
                path.write_bytes(b"x")
                return path

            async def upload_file(self, credentials, local_path, target_ref, progress):
                return {"ok": True}

        src = Source()
        dst = UploadRecorder()
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            out = output_dir / "root" / "large.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"x")
            return [{"name": "root/large.jpg", "original_size": 1, "optimized_size": 1, "status": "ok", "quality": 95}]
        PROVIDERS.update({"fake-source": src, "fake-dst": dst})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-folder-skip-video", {
                "source": {"provider": "fake-source", "items": [{"type": "folder", "name": "root", "id": "/root"}]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True},
            })
            def confirm():
                for _ in range(1000):
                    if job.status == "waiting_confirmation":
                        job.confirm_action = "replace"
                        job.confirm_event.set()
                        return
                    time.sleep(0.01)
            thread = threading.Thread(target=confirm)
            thread.start()
            asyncio.run(run_transfer(job))
            thread.join(timeout=1)
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-folder-skip-video")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(src.downloaded, ["large.jpg"])
        self.assertIn("[1/1] Uploaded: large.jpg", job.logs)

    def test_optimize_queue_processes_folders_one_at_a_time(self):
        events = []

        class Source:
            async def download_folder(self, credentials, folder_ref, local_dir: Path, progress: JobState):
                events.append(f"download:{folder_ref['name']}")
                path = local_dir / "a.jpg"
                path.write_bytes(b"x")
                return [path]

        class Dst(UploadRecorder):
            async def upload_file(self, credentials, local_path, target_ref, progress):
                events.append(f"upload:{local_path.parent.name}")
                return await super().upload_file(credentials, local_path, target_ref, progress)

            async def upload_folder(self, credentials, local_dir, target_ref, progress):
                events.append(f"upload:{local_dir.name}")
                return await super().upload_folder(credentials, local_dir, target_ref, progress)

        dst = Dst()
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            name = next(p.name for p in input_dir.iterdir() if p.is_dir())
            events.append(f"opt:{name}")
            out = output_dir / name / "a.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"x")
            return [{"name": f"{name}/a.jpg", "original_size": 1, "optimized_size": 1, "status": "ok", "quality": 95}]
        PROVIDERS.update({"fake-source": Source(), "fake-dst": dst})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-queue-batches", {
                "source": {"provider": "fake-source", "items": [
                    {"type": "folder", "name": "A", "id": "/A"},
                    {"type": "folder", "name": "B", "id": "/B"},
                ]},
                "target": {"provider": "fake-dst", "folder": {"id": "/", "path": "/"}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True},
            })
            def confirm():
                for _ in range(1000):
                    if job.status == "waiting_confirmation":
                        job.confirm_action = "upload_new"
                        job.confirm_event.set()
                        return
                    time.sleep(0.01)
            thread = threading.Thread(target=confirm)
            thread.start()
            asyncio.run(run_transfer(job))
            thread.join(timeout=1)
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-queue-batches")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(events, ["download:A", "opt:A", "upload:A", "download:B", "opt:B", "upload:B"])
        self.assertEqual([r["relative_path"] for r in dst.target_refs], ["results/A (optimized)/a.jpg", "results/B (optimized)/a.jpg"])
        self.assertEqual(len([line for line in job.logs if "Waiting for confirmation" in line]), 1)

    def test_optimize_queue_processes_mixed_provider_accounts_in_one_job(self):
        class Provider:
            def __init__(self):
                self.downloads = []
                self.uploads = []

            async def download_file(self, credentials, file_ref, local_dir: Path, progress: JobState):
                self.downloads.append((credentials.get("account"), file_ref["name"]))
                path = local_dir / file_ref["name"]
                path.write_bytes(b"x")
                return path

            async def upload_file(self, credentials, local_path, target_ref, progress):
                self.uploads.append((credentials.get("account"), local_path.name, target_ref))
                return {"ok": True}

        p1 = Provider()
        p2 = Provider()
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            src = next(input_dir.rglob("*.jpg"))
            out = output_dir / src.name
            out.write_bytes(b"x")
            return [{"name": src.name, "original_size": 1, "optimized_size": 1, "status": "ok", "quality": 95}]
        PROVIDERS.update({"p1": p1, "p2": p2})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-mixed-scope", {
                "source": {"provider": "p1", "accountId": "a", "items": [
                    {"type": "file", "name": "a.jpg", "id": "/a/a.jpg", "path": "/a/a.jpg", "provider": "p1", "accountId": "a", "credentials": {"account": "a"}},
                    {"type": "file", "name": "b.jpg", "id": "/b/b.jpg", "path": "/b/b.jpg", "provider": "p2", "accountId": "b", "credentials": {"account": "b"}},
                ]},
                "target": {"provider": "p1", "accountId": "a", "folder": {"id": "/", "path": "/"}, "credentials": {"account": "a"}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True, "confirm_action": "upload_new"},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-mixed-scope")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(p1.downloads, [("a", "a.jpg")])
        self.assertEqual(p2.downloads, [("b", "b.jpg")])
        self.assertEqual([u[0] for u in p1.uploads], ["a"])
        self.assertEqual([u[0] for u in p2.uploads], ["b"])
        self.assertEqual([u[2]["id"] for u in [*p1.uploads, *p2.uploads]], ["/a", "/b"])

    def test_optimized_upload_failure_waits_for_retry_account(self):
        class Source:
            async def download_file(self, credentials, file_ref, local_dir: Path, progress: JobState):
                path = local_dir / "a.jpg"
                path.write_bytes(b"x")
                return path

        class Dst(UploadRecorder):
            async def upload_file(self, credentials, local_path, target_ref, progress):
                if credentials.get("account") != "b":
                    raise ProviderFailure("UPLOAD_FAILED", "insufficient storage")
                return await super().upload_file(credentials, local_path, target_ref, progress)

        dst = Dst()
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            out = output_dir / "a.jpg"
            out.write_bytes(b"x")
            return [{"name": "a.jpg", "original_size": 1, "optimized_size": 1, "status": "ok", "quality": 95}]
        PROVIDERS.update({"fake-source": Source(), "fake-dst": dst})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-upload-retry", {
                "source": {"provider": "fake-source", "items": [{"type": "file", "name": "a.jpg"}]},
                "target": {"provider": "fake-dst", "folder": {}, "credentials": {"account": "a"}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True},
            })
            def confirm():
                for _ in range(1000):
                    if job.status == "waiting_confirmation":
                        job.confirm_action = "upload_new"
                        job.confirm_event.set()
                        break
                    time.sleep(0.01)
                for _ in range(1000):
                    if job.status == "waiting_target_account":
                        job.payload["target"]["credentials"] = {"account": "b"}
                        job.confirm_action = "retry_upload"
                        job.confirm_event.set()
                        return
                    time.sleep(0.01)
            thread = threading.Thread(target=confirm)
            thread.start()
            asyncio.run(run_transfer(job))
            thread.join(timeout=1)
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-upload-retry")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(len(dst.calls), 1)

    def test_optimized_folder_upload_retries_only_failed_file(self):
        events = []

        class Source:
            async def download_folder(self, credentials, folder_ref, local_dir: Path, progress: JobState):
                for name in ("a.jpg", "b.jpg"):
                    path = local_dir / name
                    path.write_bytes(b"x")
                return list(local_dir.glob("*.jpg"))

        class Dst:
            async def upload_file(self, credentials, local_path, target_ref, progress):
                events.append((credentials.get("account"), local_path.name))
                if local_path.name == "b.jpg" and credentials.get("account") != "b":
                    raise ProviderFailure("UPLOAD_FAILED", "part 0 failed HTTP 403")
                return {"ok": True}

        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            results = []
            for src in sorted(input_dir.rglob("*.jpg")):
                out = output_dir / src.relative_to(input_dir)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"x")
                results.append({"name": out.name, "original_size": 1, "optimized_size": 1, "status": "ok", "quality": 95})
            return results
        PROVIDERS.update({"fake-source": Source(), "fake-dst": Dst()})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-folder-file-retry", {
                "source": {"provider": "fake-source", "items": [{"type": "folder", "name": "root", "id": "/root"}]},
                "target": {"provider": "fake-dst", "folder": {}, "credentials": {"account": "a"}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True},
            })
            def confirm():
                for _ in range(1000):
                    if job.status == "waiting_confirmation":
                        job.confirm_action = "replace"
                        job.confirm_event.set()
                        break
                    time.sleep(0.01)
                for _ in range(1000):
                    if job.status == "waiting_target_account":
                        job.payload["target"]["credentials"] = {"account": "b"}
                        job.confirm_action = "retry_upload"
                        job.confirm_event.set()
                        return
                    time.sleep(0.01)
            thread = threading.Thread(target=confirm)
            thread.start()
            asyncio.run(run_transfer(job))
            thread.join(timeout=1)
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-folder-file-retry")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(events, [("a", "a.jpg"), ("a", "b.jpg"), ("b", "b.jpg")])

    def test_optimized_rename_failure_skips_item_and_continues_queue(self):
        events = []

        class Source:
            async def download_file(self, credentials, file_ref, local_dir: Path, progress: JobState):
                path = local_dir / file_ref["name"]
                path.write_bytes(b"x")
                return path

        class Dst:
            async def replace_file(self, credentials, local_path, source_ref, progress):
                events.append(local_path.name)
                if local_path.name == "b.jpg":
                    raise ProviderFailure("UPLOAD_FAILED", "TeraBox API error (rename /root/b.jpg)")
                return {"ok": True}

            async def upload_file(self, credentials, local_path, target_ref, progress):
                raise AssertionError("replace expected")

        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            src = next(input_dir.rglob("*.jpg"))
            out = output_dir / src.name
            out.write_bytes(b"x")
            return [{"name": src.name, "source_name": src.name, "original_size": 1, "optimized_size": 1, "status": "ok", "quality": 95}]
        PROVIDERS.update({"fake-source": Source(), "fake-dst": Dst()})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-rename-skip", {
                "source": {"provider": "fake-source", "items": [
                    {"type": "file", "id": "/root/a.jpg", "path": "/root/a.jpg", "name": "a.jpg", "accountId": "a"},
                    {"type": "file", "id": "/root/b.jpg", "path": "/root/b.jpg", "name": "b.jpg", "accountId": "b"},
                    {"type": "file", "id": "/root/c.jpg", "path": "/root/c.jpg", "name": "c.jpg", "accountId": "c"},
                ]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True, "confirm_action": "replace"},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-rename-skip")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(events, ["a.jpg", "b.jpg", "c.jpg"])
        self.assertEqual([entry["id"] for entry in job.failed_items], ["/root/b.jpg"])
        self.assertEqual([entry["id"] for entry in job.completed_items], ["/root/a.jpg", "/root/c.jpg"])
        self.assertNotEqual(job.status, "waiting_target_account")
        self.assertTrue(any("Skipped (rename failed): b.jpg" in line for line in job.logs), job.logs)

    def test_optimized_batches_cleanup_only_uploaded_item_on_failure(self):
        from src.utils.temp_storage import cleanup_job, job_dirs

        class Source:
            async def download_folder(self, credentials, folder_ref, local_dir: Path, progress: JobState):
                path = local_dir / f"{folder_ref['id']}.jpg"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x")
                return [path]

        class Dst(UploadRecorder):
            async def upload_file(self, credentials, local_path, target_ref, progress):
                if local_path.name == "b.jpg":
                    raise ProviderFailure("OTHER", "boom")
                return await super().upload_file(credentials, local_path, target_ref, progress)

        dst = Dst()
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            src = next(input_dir.rglob("*.jpg"))
            out = output_dir / src.name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"x")
            return [{"name": src.name, "original_size": 1, "optimized_size": 1, "status": "ok", "quality": 95}]
        PROVIDERS.update({"fake-source": Source(), "fake-dst": dst})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-cleanup-fail", {
                "source": {"provider": "fake-source", "items": [
                    {"type": "folder", "id": "a", "name": "a"},
                    {"type": "folder", "id": "b", "name": "b"},
                ]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": True, "optimize_image": True},
            })
            def confirm():
                for _ in range(1000):
                    if job.status == "waiting_confirmation":
                        job.confirm_action = "upload_new"
                        job.confirm_event.set()
                        return
                    time.sleep(0.01)
            thread = threading.Thread(target=confirm)
            thread.start()
            dirs = job_dirs("opt-cleanup-fail")
            asyncio.run(run_transfer(job))
            thread.join(timeout=1)
            self.assertEqual(job.status, "failed")
            self.assertFalse((dirs["input"] / "batch-0").exists())
            self.assertFalse((dirs["output"] / "batch-0").exists())
            self.assertTrue((dirs["input"] / "batch-1").exists())
            self.assertTrue((dirs["output"] / "batch-1").exists())
            self.assertEqual([{"provider": it.get("provider"), "id": it.get("id"), "path": it.get("path")} for it in job.completed_items], [{"provider": "fake-source", "id": "a", "path": "a"}])
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            cleanup_job("opt-cleanup-fail")

    def test_folder_source_uses_path_basename(self):
        from src.utils.temp_storage import job_dirs

        src = PathCapturingFolderSource()
        dst = UploadRecorder()
        old = dict(PROVIDERS)
        PROVIDERS.update({"fake-source": src, "fake-dst": dst})
        try:
            job = JobState("terabox-folder-path", {
                "source": {"provider": "fake-source", "items": [{"type": "folder", "name": "/ZIP HOME/九言 zip/Coser@九言 - 2026年02月月票2 卡芙卡自拍", "id": "/ZIP HOME/九言 zip/Coser@九言 - 2026年02月月票2 卡芙卡自拍"}]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False},
            })
            dirs = job_dirs("terabox-folder-path")
            asyncio.run(run_transfer(job))
            self.assertEqual(job.status, "completed", job.error)
            self.assertEqual(src.dirs[0], dirs["input"] / "Coser@九言 - 2026年02月月票2 卡芙卡自拍")
            self.assertEqual(dst.calls[0], ("folder", dirs["input"]))
            self.assertEqual(dst.target_refs[0], {})
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("terabox-folder-path")

    def test_progress_phases_skip_extract_when_disabled(self):
        job = JobState("no-extract", {"options": {"extract": False}})
        self.assertEqual(job.view()["phases"], ["download", "upload"])

    def test_progress_totals_are_cumulative_for_folder_files(self):
        job = JobState("folder-progress", {})
        job._tick_at -= 2
        job.add_bytes(5, 5, "download", "a.bin")
        job._tick_at -= 2
        job.add_bytes(7, 7, "download", "b.bin")

        view = job.view()
        self.assertEqual(view["bytesDone"], 12)
        self.assertEqual(view["bytesTotal"], 12)
        self.assertEqual(view["bytesOverallDone"], 12)
        self.assertEqual(view["bytesOverallTotal"], 12)
        self.assertEqual(job.progress.download, 100)
        self.assertGreater(job.speed, 0)

    def test_progress_overall_counts_download_and_upload(self):
        job = JobState("overall-progress", {})
        job.add_bytes(5, 10, "download", "a.bin")
        job.add_bytes(5, 10, "upload", "a.bin")

        view = job.view()
        self.assertEqual(view["bytesDone"], 5)
        self.assertEqual(view["bytesTotal"], 10)
        self.assertEqual(view["bytesOverallDone"], 10)
        self.assertEqual(view["bytesOverallTotal"], 20)

    def test_stream_download_resumes_after_incomplete_body(self):
        class Stream:
            def __init__(self, calls):
                self.calls = calls
                self.status_code = 206 if len(calls) == 2 else 200
                self.headers = {"content-length": "3" if self.status_code == 206 else "6"}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def raise_for_status(self):
                return None

            async def aiter_bytes(self, size):
                if self.status_code == 200:
                    yield b"abc"
                    raise base_mod.httpx.RemoteProtocolError("peer closed connection without sending complete message body")
                yield b"def"

        class Client:
            def __init__(self, *args, **kwargs):
                return None

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def stream(self, method, url, headers):
                calls.append(headers)
                return Stream(calls)

        async def no_sleep(delay):
            sleeps.append(delay)
            return None

        calls = []
        sleeps = []
        old_client = base_mod.httpx.AsyncClient
        old_sleep = base_mod.asyncio.sleep
        base_mod.httpx.AsyncClient = Client
        base_mod.asyncio.sleep = no_sleep
        try:
            with __import__("tempfile").TemporaryDirectory() as tmp:
                dest = Path(tmp) / "file.bin"
                asyncio.run(base_mod.stream_download("https://example.test/file", dest, JobState("resume", {})))
                self.assertEqual(dest.read_bytes(), b"abcdef")
        finally:
            base_mod.httpx.AsyncClient = old_client
            base_mod.asyncio.sleep = old_sleep

        self.assertEqual(calls[1]["Range"], "bytes=3-")
        self.assertEqual(sleeps, [])

    def test_stream_download_rejects_provider_json_error_as_image(self):
        body = b'{"errmsg":"need verify","request_id":9143768342077911970,"errno":400141}'

        class Stream:
            status_code = 200
            headers = {"content-length": str(len(body))}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def raise_for_status(self):
                return None

            async def aiter_bytes(self, size):
                yield body

        class Client:
            def __init__(self, *args, **kwargs):
                return None

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def stream(self, method, url, headers):
                return Stream()

        old_client = base_mod.httpx.AsyncClient
        base_mod.httpx.AsyncClient = Client
        try:
            with __import__("tempfile").TemporaryDirectory() as tmp:
                dest = Path(tmp) / "bad.jpg"
                with self.assertRaises(ProviderFailure) as ctx:
                    asyncio.run(base_mod.stream_download("https://example.test/file", dest, JobState("json-error", {})))
                self.assertEqual(ctx.exception.code, "PROVIDER_NEEDS_VERIFY")
                self.assertEqual(ctx.exception.details["errno"], 400141)
                self.assertFalse(dest.exists())
                self.assertFalse((Path(tmp) / "bad.jpg.part").exists())
        finally:
            base_mod.httpx.AsyncClient = old_client

    def test_stream_download_times_out_as_download_failed(self):
        class Stream:
            status_code = 200
            headers = {"content-length": "10"}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def raise_for_status(self):
                return None

            async def aiter_bytes(self, size):
                if False:
                    yield b""
                raise base_mod.httpx.ReadTimeout("stalled")

        class Client:
            def __init__(self, *args, **kwargs):
                return None

            def stream(self, method, url, headers):
                return Stream()

        async def no_sleep(delay):
            return None

        old_client = base_mod.httpx.AsyncClient
        old_sleep = base_mod.asyncio.sleep
        base_mod.httpx.AsyncClient = Client
        base_mod.asyncio.sleep = no_sleep
        try:
            with __import__("tempfile").TemporaryDirectory() as tmp:
                dest = Path(tmp) / "file.bin"
                with self.assertRaises(ProviderFailure) as ctx:
                    asyncio.run(base_mod.stream_download("https://example.test/file", dest, JobState("timeout", {})))
                self.assertEqual(ctx.exception.code, "DOWNLOAD_FAILED")
                self.assertIn("Download stalled", ctx.exception.message)
        finally:
            base_mod.httpx.AsyncClient = old_client
            base_mod.asyncio.sleep = old_sleep

    def test_stream_download_verifies_and_retries_on_need_verify(self):
        error_body = b'{"errmsg":"need verify","errno":400141}'
        urls: list[str] = []

        class Stream:
            def __init__(self, url):
                self.url = url
                self.body = error_body if url.endswith("/first") else b"realbytes"
                self.status_code = 200
                self.headers = {"content-length": str(len(self.body))}

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def raise_for_status(self):
                return None

            async def aiter_bytes(self, size):
                yield self.body

        class Client:
            def __init__(self, *args, **kwargs):
                return None

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def stream(self, method, url, headers):
                urls.append(url)
                return Stream(url)

        verified: list[int] = []

        async def on_verify(round_index):
            verified.append(round_index)
            return {"url": "https://example.test/second", "headers": {"Cookie": "fresh=1"}}

        old_client = base_mod.httpx.AsyncClient
        base_mod.httpx.AsyncClient = Client
        try:
            with __import__("tempfile").TemporaryDirectory() as tmp:
                dest = Path(tmp) / "photo.jpg"
                job = JobState("verify-recovers", {})
                asyncio.run(base_mod.stream_download("https://example.test/first", dest, job, on_verify=on_verify))
                self.assertEqual(dest.read_bytes(), b"realbytes")
        finally:
            base_mod.httpx.AsyncClient = old_client

        self.assertEqual(verified, [0])
        self.assertEqual(urls, ["https://example.test/first", "https://example.test/second"])
        self.assertTrue(any("[VERIFY 1/2]" in line for line in job.logs), job.logs)

    def test_download_with_retry_waits_10s_for_verify_then_raises(self):
        sleeps: list[float] = []
        attempts: list[int] = []

        async def no_sleep(delay):
            sleeps.append(delay)
            return None

        async def always_needs_verify():
            attempts.append(1)
            raise ProviderFailure("PROVIDER_NEEDS_VERIFY", "need verify")

        job = JobState("retry-then-skip", {})
        old_sleep = base_mod.asyncio.sleep
        base_mod.asyncio.sleep = no_sleep
        try:
            with self.assertRaises(ProviderFailure) as ctx:
                asyncio.run(base_mod.download_with_retry(always_needs_verify, progress=job, label="a.jpg"))
        finally:
            base_mod.asyncio.sleep = old_sleep

        self.assertEqual(ctx.exception.code, "PROVIDER_NEEDS_VERIFY")
        self.assertEqual(len(attempts), 4)  # first try + 3 retries
        self.assertEqual(sum(sleeps), 30.0)  # 3 x 10s, sliced for cancel checks
        self.assertEqual(len([line for line in job.logs if "[RETRY" in line]), 3)

    def test_download_with_retry_retries_plain_failures_immediately(self):
        sleeps: list[float] = []
        attempts: list[int] = []

        async def no_sleep(delay):
            sleeps.append(delay)
            return None

        async def always_fails():
            attempts.append(1)
            raise ProviderFailure("DOWNLOAD_FAILED", "temporary failure")

        job = JobState("retry-now", {})
        old_sleep = base_mod.asyncio.sleep
        base_mod.asyncio.sleep = no_sleep
        try:
            with self.assertRaises(ProviderFailure) as ctx:
                asyncio.run(base_mod.download_with_retry(always_fails, progress=job, label="a.jpg"))
        finally:
            base_mod.asyncio.sleep = old_sleep

        self.assertEqual(ctx.exception.code, "DOWNLOAD_FAILED")
        self.assertEqual(len(attempts), 4)
        self.assertEqual(sleeps, [])
        self.assertEqual(len([line for line in job.logs if "retrying a.jpg now" in line]), 3)

    def test_download_with_retry_does_not_retry_dead_credentials(self):
        attempts: list[int] = []

        async def dead_session():
            attempts.append(1)
            raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "cookie died")

        job = JobState("no-retry", {})
        with self.assertRaises(ProviderFailure) as ctx:
            asyncio.run(base_mod.download_with_retry(dead_session, progress=job, label="a.jpg"))
        self.assertEqual(ctx.exception.code, "INVALID_PROVIDER_CREDENTIALS")
        self.assertEqual(len(attempts), 1)

    def test_folder_download_skips_file_that_keeps_needing_verify(self):
        class Provider(base_mod.BaseProvider):
            name = "verify-folder"

            async def validate_credentials(self, credentials):
                return {"ok": True}

            async def list_files(self, credentials, path_or_id):
                return {"items": [{"id": "ok.jpg", "name": "ok.jpg", "type": "file"}, {"id": "bad.jpg", "name": "bad.jpg", "type": "file"}]}

            async def download_file(self, credentials, file_ref, local_path, progress):
                if file_ref["id"] == "bad.jpg":
                    raise ProviderFailure("PROVIDER_NEEDS_VERIFY", "need verify")
                local_path.parent.mkdir(parents=True, exist_ok=True)
                local_path.write_text("ok")
                return local_path

            async def upload_file(self, credentials, local_path, target_ref, progress):
                return {"ok": True}

        async def no_sleep(delay):
            return None

        old_sleep = base_mod.asyncio.sleep
        base_mod.asyncio.sleep = no_sleep
        try:
            with __import__("tempfile").TemporaryDirectory() as tmp:
                job = JobState("folder-skip", {})
                saved = asyncio.run(Provider().download_folder({}, {"id": "/"}, Path(tmp), job))
        finally:
            base_mod.asyncio.sleep = old_sleep

        self.assertEqual([p.name for p in saved], ["ok.jpg"])
        self.assertEqual(job.files_failed, 1)
        self.assertEqual([f["name"] for f in job.failed_files], ["bad.jpg"])
        self.assertTrue(any("[SKIP] Download failed after retries" in line for line in job.logs), job.logs)

    def test_failing_item_is_skipped_and_kept_in_queue(self):
        class Source:
            async def download_file(self, credentials, file_ref, local_dir: Path, progress: JobState):
                if file_ref["id"] == "bad":
                    raise ProviderFailure("PROVIDER_NEEDS_VERIFY", "need verify")
                path = local_dir / file_ref["name"]
                path.write_bytes(b"x")
                return path

        async def no_sleep(delay):
            return None

        dst = UploadRecorder()
        old = dict(PROVIDERS)
        old_sleep = base_mod.asyncio.sleep
        PROVIDERS.update({"fake-source": Source(), "fake-dst": dst})
        base_mod.asyncio.sleep = no_sleep
        try:
            job = JobState("skip-keeps-queue", {
                "source": {"provider": "fake-source", "items": [
                    {"type": "file", "id": "bad", "name": "bad.jpg"},
                    {"type": "file", "id": "good", "name": "good.jpg"},
                ]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            base_mod.asyncio.sleep = old_sleep
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("skip-keeps-queue")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual([call[1].name for call in dst.calls], ["good.jpg"])
        self.assertEqual([entry["id"] for entry in job.failed_items], ["bad"])
        self.assertEqual([entry["id"] for entry in job.completed_items], ["good"])
        view = job.view()
        self.assertEqual([entry["id"] for entry in view["failedItems"]], ["bad"])
        self.assertTrue(any("Kept in queue" in line for line in job.logs), job.logs)

    def test_every_item_failing_fails_the_job_without_clearing_queue(self):
        class Source:
            async def download_file(self, credentials, file_ref, local_dir: Path, progress: JobState):
                raise ProviderFailure("PROVIDER_NEEDS_VERIFY", "need verify")

        async def no_sleep(delay):
            return None

        old = dict(PROVIDERS)
        old_sleep = base_mod.asyncio.sleep
        PROVIDERS.update({"fake-source": Source(), "fake-dst": UploadRecorder()})
        base_mod.asyncio.sleep = no_sleep
        try:
            job = JobState("skip-all", {
                "source": {"provider": "fake-source", "items": [
                    {"type": "file", "id": "a", "name": "a.jpg"},
                    {"type": "file", "id": "b", "name": "b.jpg"},
                ]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            base_mod.asyncio.sleep = old_sleep
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("skip-all")

        self.assertEqual(job.status, "failed")
        self.assertEqual(job.error["code"], "DOWNLOAD_FAILED")
        self.assertEqual(job.completed_items, [])
        self.assertEqual(sorted(entry["id"] for entry in job.failed_items), ["a", "b"])


        class Provider(base_mod.BaseProvider):
            name = "parallel"

            def __init__(self):
                self.active = 0
                self.max_active = 0

            async def validate_credentials(self, credentials):
                return {"ok": True}

            async def list_files(self, credentials, path_or_id):
                return {"items": [{"id": str(i), "name": f"{i}.txt", "type": "file"} for i in range(4)]}

            async def download_file(self, credentials, file_ref, local_path, progress):
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                await asyncio.sleep(0.01)
                self.active -= 1
                local_path.parent.mkdir(parents=True, exist_ok=True)
                local_path.write_text(str(file_ref["id"]))
                return local_path

            async def upload_file(self, credentials, local_path, target_ref, progress):
                return {"ok": True}

        old = base_mod.FOLDER_DOWNLOAD_CONCURRENCY
        base_mod.FOLDER_DOWNLOAD_CONCURRENCY = 2
        try:
            with __import__("tempfile").TemporaryDirectory() as tmp:
                provider = Provider()
                saved = asyncio.run(provider.download_folder({}, {"id": "/"}, Path(tmp), JobState("download-parallel", {})))
        finally:
            base_mod.FOLDER_DOWNLOAD_CONCURRENCY = old

        self.assertEqual(provider.max_active, 2)
        self.assertEqual([p.name for p in saved], ["0.txt", "1.txt", "2.txt", "3.txt"])

    def test_selected_files_downloads_are_concurrent_and_bounded(self):
        class Source(base_mod.BaseProvider):
            name = "selected-parallel"

            def __init__(self):
                self.active = 0
                self.max_active = 0

            async def validate_credentials(self, credentials):
                return {"ok": True}

            async def download_file(self, credentials, file_ref, local_path, progress):
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                await asyncio.sleep(0.01)
                self.active -= 1
                out = local_path / f"{file_ref['id']}.txt"
                out.write_text(str(file_ref["id"]))
                return out

            async def upload_file(self, credentials, local_path, target_ref, progress):
                return {"ok": True}

        src = Source()
        dst = UploadRecorder()
        old_providers = dict(PROVIDERS)
        old_concurrency = __import__("src.jobs.transfer_job", fromlist=["FOLDER_DOWNLOAD_CONCURRENCY"])
        old_value = old_concurrency.FOLDER_DOWNLOAD_CONCURRENCY
        old_concurrency.FOLDER_DOWNLOAD_CONCURRENCY = 2
        PROVIDERS.update({"selected-parallel": src, "fake-dst": dst})
        try:
            job = JobState("selected-download-parallel", {
                "source": {"provider": "selected-parallel", "items": [{"type": "file", "id": str(i), "name": f"{i}.txt"} for i in range(4)]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": True},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old_providers)
            old_concurrency.FOLDER_DOWNLOAD_CONCURRENCY = old_value

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(src.max_active, 2)
        self.assertEqual(len(dst.calls), 1)

    def test_links_downloads_are_concurrent_with_custom_concurrency(self):
        class Source(base_mod.BaseProvider):
            name = "links"

            def __init__(self):
                self.active = 0
                self.max_active = 0

            async def validate_credentials(self, credentials):
                return {"ok": True}

            async def download_file(self, credentials, file_ref, local_path, progress):
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                await asyncio.sleep(0.02)
                self.active -= 1
                out = local_path / f"{file_ref['id']}.txt"
                out.write_text(str(file_ref["id"]))
                return out

            async def upload_file(self, credentials, local_path, target_ref, progress):
                return {"ok": True}

        src = Source()
        dst = UploadRecorder()
        old_providers = dict(PROVIDERS)
        PROVIDERS.update({"links": src, "fake-dst": dst})
        try:
            job = JobState("links-download-parallel", {
                "source": {"provider": "links", "items": [{"type": "file", "id": str(i), "name": f"{i}.txt"} for i in range(6)]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"download_concurrency": 3, "cleanupAfterFinish": True},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old_providers)

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(src.max_active, 3)
    def test_folder_uploads_are_concurrent_and_bounded(self):
        class Provider(base_mod.BaseProvider):
            name = "parallel"

            def __init__(self):
                self.active = 0
                self.max_active = 0

            async def validate_credentials(self, credentials):
                return {"ok": True}

            async def download_file(self, credentials, file_ref, local_path, progress):
                return local_path

            async def upload_file(self, credentials, local_path, target_ref, progress):
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                await asyncio.sleep(0.01)
                self.active -= 1
                if local_path.name == "2.txt":
                    raise ProviderFailure("UPLOAD_FAILED", "duplicated")
                return {"name": local_path.name}

        old = base_mod.FOLDER_UPLOAD_CONCURRENCY
        base_mod.FOLDER_UPLOAD_CONCURRENCY = 2
        try:
            with __import__("tempfile").TemporaryDirectory() as tmp:
                root = Path(tmp)
                for i in range(4):
                    (root / f"{i}.txt").write_text(str(i))
                provider = Provider()
                out = asyncio.run(provider.upload_folder({}, root, {}, JobState("upload-parallel", {})))
        finally:
            base_mod.FOLDER_UPLOAD_CONCURRENCY = old

        self.assertEqual(provider.max_active, 2)
        self.assertEqual(out["uploaded"], 3)
        self.assertEqual(out["skipped"], 1)

    def test_optimized_output_uploads_are_concurrent_and_recover_once(self):
        events = []
        waits = []

        class Provider:
            active = 0
            max_active = 0

            async def upload_file(self, credentials, local_path, target_ref, progress):
                self.active += 1
                self.max_active = max(self.max_active, self.active)
                try:
                    events.append((credentials.get("account"), local_path.name))
                    await asyncio.sleep(0.01)
                    if credentials.get("account") != "b":
                        raise ProviderFailure("UPLOAD_FAILED", "quota")
                    return {"ok": True}
                finally:
                    self.active -= 1

        async def fake_wait(job, target, exc):
            waits.append(exc.message)
            await asyncio.sleep(0.01)
            target.clear()
            target.update({"credentials": {"account": "b"}, "folder": {}})

        old_wait = transfer_job_mod._wait_for_retry_account
        old_concurrency = transfer_job_mod.UPLOAD_FILE_CONCURRENCY
        transfer_job_mod._wait_for_retry_account = fake_wait
        transfer_job_mod.UPLOAD_FILE_CONCURRENCY = 2
        try:
            with __import__("tempfile").TemporaryDirectory() as tmp:
                root = Path(tmp)
                for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
                    (root / name).write_bytes(b"x")
                provider = Provider()
                job = JobState("optimized-parallel-retry", {})
                asyncio.run(transfer_job_mod._upload_outputs(job, {"credentials": {"account": "a"}, "folder": {}}, {}, provider, root, {"type": "folder"}))
        finally:
            transfer_job_mod._wait_for_retry_account = old_wait
            transfer_job_mod.UPLOAD_FILE_CONCURRENCY = old_concurrency

        self.assertEqual(provider.max_active, 2)
        self.assertEqual(waits, ["quota"])
        self.assertEqual(job.files_uploaded, 4)
        self.assertEqual([event for event in events if event[0] == "a"], [("a", "a.jpg"), ("a", "b.jpg")])

    def test_terabox_upload_falls_back_to_lower_concurrency(self):
        class Provider(TeraBoxProvider):
            def __init__(self):
                self.concurrency = []

            async def _ensure_relative_parent(self, s, parent, relative_path):
                return "/"

            async def _precreate_upload(self, s, remote_path, parent, size, hashes, **kwargs):
                return {"uploadid": "up1"}

            async def _locate_upload_hosts(self, s):
                return ["https://upload.test"]

            async def _upload_parts(self, s, host, local_path, remote_path, upload_id, size, mime, progress, concurrency):
                self.concurrency.append(concurrency)
                if concurrency == 32:
                    raise Exception("too many")
                progress.add_bytes(size, size, "upload")

        async def ready(self):
            return None

        async def request_json(self, *args, **kwargs):
            return {"ok": True}

        old_ready = TeraBoxSession.ready
        old_request_json = TeraBoxSession.request_json
        TeraBoxSession.ready = ready
        TeraBoxSession.request_json = request_json
        try:
            with __import__("tempfile").TemporaryDirectory() as tmp:
                path = Path(tmp) / "a.bin"
                path.write_bytes(b"x" * (terabox_mod.PART * 2 + 1))
                provider = Provider()
                job = JobState("upload", {})
                asyncio.run(provider.upload_file({"cookies": {"ndus": "x"}}, path, {"id": "/"}, job))
                single = Provider()
                single_path = Path(tmp) / "b.bin"
                single_path.write_bytes(b"x" * 9)
                with self.assertRaises(ProviderFailure):
                    asyncio.run(single.upload_file({"cookies": {"ndus": "x"}}, single_path, {"id": "/"}, JobState("upload-single", {})))
        finally:
            TeraBoxSession.ready = old_ready
            TeraBoxSession.request_json = old_request_json

        self.assertEqual(provider.concurrency[:2], [32, 16])
        self.assertEqual(job.progress.upload, 100)
        # One part cannot be split further: retrying at lower concurrency would repeat the same request.
        self.assertEqual(single.concurrency, [32])

    def test_terabox_precreate_rate_limit_raises_rate_limited(self):
        class Response:
            status_code = 200
            text = ""
            cookies = {}

            def json(self):
                return {"errno": 31034}

        class Session:
            base = "https://www.terabox.com"
            jstoken = "j"
            cookies = {}

            def params(self, **extra):
                return extra

            def headers(self):
                return {}

            def client(self):
                return self

            async def post(self, *args, **kwargs):
                return Response()

        with self.assertRaises(ProviderFailure) as ctx:
            asyncio.run(TeraBoxProvider()._precreate_upload(Session(), "/a.bin", "/", 1, {"chunks": ["x"], "file": "f", "slice": "s", "crc32": 1}))

        self.assertEqual(ctx.exception.code, "PROVIDER_RATE_LIMITED")

    def test_terabox_one_off_sessions_are_not_tracked(self):
        tracked = []
        closed = []

        class Response:
            status_code = 200
            text = ""
            cookies = {}

            def json(self):
                return {"data": {}, "list": []}

        class Client:
            is_closed = False

            def __init__(self, *args, **kwargs):
                pass

            async def request(self, method, url, **kwargs):
                return Response()

            async def aclose(self):
                self.is_closed = True
                closed.append(True)

        old_client = terabox_mod.httpx.AsyncClient
        old_track = terabox_mod.track_client
        terabox_mod.httpx.AsyncClient = Client
        terabox_mod.track_client = lambda client: tracked.append(client) or client
        try:
            out = asyncio.run(TeraBoxProvider().list_files({"cookies": {"ndus": "x"}, "jstoken": "j", "bdstoken": "b"}, "/"))
        finally:
            terabox_mod.httpx.AsyncClient = old_client
            terabox_mod.track_client = old_track

        self.assertEqual(out["items"], [])
        self.assertEqual(tracked, [])
        self.assertEqual(closed, [True])

    def test_terabox_reuses_existing_results_folder(self):
        class Session:
            base = "https://www.terabox.com"

            def params(self, **extra):
                return extra

            def headers(self):
                return {}

            async def request_json(self, method, url, *, context, **kwargs):
                self.calls.append((method, context, kwargs.get("data") or {}))
                if context == "list /photos":
                    return {"list": [{"isdir": 1, "server_filename": "results", "path": "/photos/results"}]}
                if context == "list /photos/results":
                    return {"list": []}
                return {}

        s = Session()
        s.calls = []
        parent = asyncio.run(TeraBoxProvider()._ensure_relative_parent(s, "/photos", "results/a.jpg"))

        self.assertEqual(parent, "/photos/results")
        self.assertFalse(any(call[1].startswith("create folder /photos/results") for call in s.calls))

    def test_terabox_replace_uploads_old_name_without_rename_for_converted_jpg(self):
        with __import__("tempfile").TemporaryDirectory() as tmp:
            provider = TeraBoxProvider()
            local = Path(tmp) / "photo.jpg"
            local.write_bytes(b"jpg")
            events = []

            async def upload_file(credentials, local_path, target_ref, progress):
                events.append(("upload", target_ref))
                return {"ok": True}

            class Session:
                base = "https://www.terabox.com"

                def params(self, **extra):
                    return extra

                def headers(self):
                    return {}

                async def request_json(self, method, url, **kwargs):
                    events.append(("rename", kwargs["data"]))
                    raise AssertionError("replace must not call rename")

            async def session(credentials):
                return Session()

            provider.upload_file = upload_file
            provider._session = session

            out = asyncio.run(provider.replace_file({}, local, {"path": "/root/photo.png", "name": "photo.jpg"}, JobState("tb-replace", {})))

        self.assertTrue(out["ok"])
        self.assertEqual(out["new_name"], "photo.png")
        self.assertFalse(out["renamed"])
        self.assertEqual(events[0], ("upload", {"id": "/root", "relative_path": "photo.png"}))
        self.assertEqual(len(events), 1)

    def test_terabox_rename_api_error_is_upload_failed(self):
        class Response:
            status_code = 200
            cookies = {}

            def json(self):
                return {"errno": 12, "errmsg": "rename failed"}

        class Client:
            async def request(self, method, url, **kwargs):
                return Response()

        s = TeraBoxSession({"cookies": {"ndus": "x"}, "jstoken": "j", "bdstoken": "b"})
        s._api_client = Client()

        with self.assertRaises(ProviderFailure) as ctx:
            asyncio.run(s.request_json("POST", "https://www.terabox.com/api/filemanager", context="rename /root/photo.png"))
        self.assertEqual(ctx.exception.code, "UPLOAD_FAILED")

    def test_terabox_replace_does_not_rename_when_output_name_differs(self):
        with __import__("tempfile").TemporaryDirectory() as tmp:
            provider = TeraBoxProvider()
            local = Path(tmp) / "photo.jpg"
            local.write_bytes(b"jpg")
            events = []

            async def upload_file(credentials, local_path, target_ref, progress):
                events.append(("upload", target_ref))
                return {"ok": True}

            class Session:
                base = "https://www.terabox.com"

                def params(self, **extra):
                    return extra

                def headers(self):
                    return {}

                async def request_json(self, method, url, **kwargs):
                    events.append(("rename", kwargs["data"]))
                    raise AssertionError("replace must not call rename")

            async def session(credentials):
                return Session()

            provider.upload_file = upload_file
            provider._session = session
            out = asyncio.run(provider.replace_file({}, local, {"path": "/root/photo.png", "name": "photo.jpg"}, JobState("tb-no-rename", {})))

        self.assertTrue(out["ok"])
        self.assertEqual(len([event for event in events if event[0] == "upload"]), 1)
        self.assertEqual(len([event for event in events if event[0] == "rename"]), 0)

    def test_terabox_replace_accepts_relay_source_path(self):
        with __import__("tempfile").TemporaryDirectory() as tmp:
            provider = TeraBoxProvider()
            local = Path(tmp) / "2.jpg"
            local.write_bytes(b"jpg")
            events = []

            async def upload_file(credentials, local_path, target_ref, progress):
                events.append(target_ref)
                return {"ok": True}

            async def session(credentials):
                class Session:
                    base = "https://www.terabox.com"
                return Session()

            provider.upload_file = upload_file
            provider._session = session

            out = asyncio.run(provider.replace_file({}, local, {"relay": {"sourcePath": "/root/2.png"}, "name": "2.png"}, JobState("tb-relay-replace", {})))

        self.assertTrue(out["ok"])
        self.assertEqual(events[0], {"id": "/root", "relative_path": "2.png"})

    def test_terabox_download_canonicalizes_source_path_for_replace(self):
        class Provider(TeraBoxProvider):
            async def _session(self, credentials):
                return session

            async def _resolve_file_paths(self, credentials, ref):
                return ["/root/2.png"]

            async def _dlink(self, s, path):
                return {"dlink": "https://dm-d.terabox.com/file/2", "server_filename": "2.png"}

        class Session:
            base = "https://www.terabox.com"
            cookies = {}

        async def fake_stream(url, dest, progress, **kwargs):
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"png")
            return dest

        session = Session()
        old_stream = terabox_mod.stream_download
        terabox_mod.stream_download = fake_stream
        try:
            with __import__("tempfile").TemporaryDirectory() as tmp:
                ref = {"id": "https://www.terabox.com/s/old-domain", "name": "2.png"}
                asyncio.run(Provider().download_file({}, ref, Path(tmp), JobState("tb-canon", {})))
        finally:
            terabox_mod.stream_download = old_stream

        self.assertEqual(ref["path"], "/root/2.png")

    def test_bad_png_within_optimize_range_is_skipped(self):
        with __import__("tempfile").TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "2.png"
            out = root / "out"
            src.write_bytes(b"x" * 1024)

            path, _, status = image_optimizer.optimize_image_file(src, out, {"min_target_mb": 0, "max_target_mb": 1}, 95)

        self.assertIsNone(path)
        self.assertEqual(status, "Skipped (Convert failed)")

    def test_terabox_refreshes_token_and_retries_on_need_verify_errno(self):
        bodies = [{"errno": 4000023, "errmsg": "need verify"}, {"errno": 0, "list": []}]
        sent: list[dict] = []

        class Response:
            status_code = 200
            cookies = {}

            def __init__(self, payload):
                self.payload = payload

            def json(self):
                return self.payload

        class Client:
            is_closed = False

            async def request(self, method, url, **kwargs):
                sent.append(dict(kwargs.get("params") or {}))
                return Response(bodies[len(sent) - 1])

        s = TeraBoxSession({"cookies": {"ndus": "x"}, "jstoken": "stale", "bdstoken": "b"})
        s._api_client = Client()
        refreshed: list[bool] = []

        async def bootstrap(*, force=False):
            refreshed.append(force)
            s.jstoken = "fresh"

        s.bootstrap_tokens = bootstrap
        out = asyncio.run(s.request_json("GET", "https://www.terabox.com/api/list", context="list /", params=s.params()))

        self.assertEqual(out["list"], [])
        self.assertEqual(refreshed, [True])
        self.assertEqual([p.get("jsToken") for p in sent], ["stale", "fresh"])

    def test_terabox_persistent_verify_surfaces_needs_verify_code(self):
        class Response:
            status_code = 200
            cookies = {}

            def json(self):
                return {"errno": 400141, "errmsg": "need verify"}

        class Client:
            is_closed = False

            async def request(self, method, url, **kwargs):
                return Response()

        s = TeraBoxSession({"cookies": {"ndus": "x"}, "jstoken": "j", "bdstoken": "b"})
        s._api_client = Client()

        async def bootstrap(*, force=False):
            return None

        s.bootstrap_tokens = bootstrap
        with self.assertRaises(ProviderFailure) as ctx:
            asyncio.run(s.request_json("GET", "https://www.terabox.com/api/filemetas", context="filemetas /a.jpg", params=s.params()))
        self.assertEqual(ctx.exception.code, "PROVIDER_NEEDS_VERIFY")

    def test_terabox_download_sends_referer_and_verify_refetches_dlink(self):
        captured: dict = {}
        dlink_calls: list[str] = []

        class Provider(TeraBoxProvider):
            async def _session(self, credentials):
                return session

            async def _dlink(self, s, path):
                dlink_calls.append(path)
                return {"dlink": f"https://dm-d.terabox.com/file/{len(dlink_calls)}", "server_filename": "a.jpg", "src_location": "kul"}

        class Session:
            base = "https://www.terabox.com"
            cookies = {"ndus": "abc"}

            async def bootstrap_tokens(self, *, force=False):
                captured["forced"] = force

        session = Session()

        async def fake_stream(url, dest, progress, *, headers=None, phase="download", on_verify=None):
            captured["url"] = url
            captured["headers"] = dict(headers or {})
            captured["fresh"] = await on_verify(0)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b"x")
            return dest

        old_stream = terabox_mod.stream_download
        terabox_mod.stream_download = fake_stream
        try:
            with __import__("tempfile").TemporaryDirectory() as tmp:
                asyncio.run(Provider().download_file({}, {"path": "/a.jpg", "name": "a.jpg"}, Path(tmp), JobState("tb-dl", {})))
        finally:
            terabox_mod.stream_download = old_stream

        self.assertEqual(captured["headers"]["Referer"], "https://www.terabox.com/")
        self.assertEqual(captured["headers"]["Cookie"], "ndus=abc")
        self.assertTrue(captured["forced"])
        self.assertEqual(dlink_calls, ["/a.jpg", "/a.jpg"])
        # Round 0 retries a freshly issued dlink rather than replaying the stale one.
        self.assertNotEqual(captured["fresh"]["url"], captured["url"])
        self.assertIn("terabox.com", captured["fresh"]["url"])
        self.assertEqual(captured["fresh"]["headers"]["Referer"], "https://www.terabox.com/")

    def test_dlink_candidates_mirror_known_edges(self):
        urls = terabox_mod._dlink_candidates("https://dm-d.terabox.com/file/abc?x=1", {"src_location": "kul"})
        self.assertEqual(urls[0], "https://dm-d.terabox.com/file/abc?x=1")
        self.assertGreater(len(urls), 1)
        self.assertTrue(all(url.endswith("/file/abc?x=1") for url in urls))
        self.assertIn("https://kul-d.terabox.com/file/abc?x=1", urls)

    def test_terabox_results_folder_creation_is_serialized(self):
        class Session:
            base = "https://www.terabox.com"

            def __init__(self):
                self.created = False
                self.creates = 0

            def params(self, **extra):
                return extra

            def headers(self):
                return {}

            async def request_json(self, method, url, *, context, **kwargs):
                await asyncio.sleep(0.01)
                if context == "list /photos" and self.created:
                    return {"list": [{"isdir": 1, "server_filename": "results", "path": "/photos/results"}]}
                if context == "create folder /photos/results":
                    self.created = True
                    self.creates += 1
                    return {}
                return {"list": []}

        async def run():
            s = Session()
            p = TeraBoxProvider()
            parents = await asyncio.gather(*(p._ensure_relative_parent(s, "/photos", "results/a.jpg") for _ in range(3)))
            return s.creates, parents

        creates, parents = asyncio.run(run())

        self.assertEqual(creates, 1)
        self.assertEqual(parents, ["/photos/results", "/photos/results", "/photos/results"])

    def test_pikpak_upload_waits_for_task_when_oss_params_missing(self):
        class Session:
            calls = 0

            async def req(self, method, url, **kwargs):
                self.calls += 1
                return {"id": "task1", "phase": "PHASE_TYPE_COMPLETE"}

        job = JobState("pikpak-task", {})
        out = asyncio.run(PikPakProvider()._wait_upload_task(Session(), "task1", job, timeout=1, poll=0))

        self.assertEqual(out["phase"], "PHASE_TYPE_COMPLETE")
        self.assertEqual(job.progress.upload, 100)

    def test_pikpak_upload_no_oss_params_waits_before_success(self):
        class Session:
            def __init__(self, credentials):
                self.credentials = credentials
                self.requests = []
                seen.append(self)

            async def req(self, method, url, **kwargs):
                self.requests.append((method, url))
                if method == "POST":
                    return {"file": {"params": {"task_id": "task1"}}, "task": {"id": "task1"}}
                return {"id": "task1", "phase": "PHASE_TYPE_COMPLETE"}

        class Provider(PikPakProvider):
            async def _ensure_relative_parent(self, s, parent_id, relative_path):
                return ""

        seen = []
        old = pikpak_mod.PikPakSession
        pikpak_mod.PikPakSession = Session
        try:
            with __import__("tempfile").TemporaryDirectory() as tmp:
                path = Path(tmp) / "a.txt"
                path.write_text("ok")
                job = JobState("pikpak-upload", {})
                out = asyncio.run(Provider().upload_file({"access_token": "t"}, path, {}, job))
        finally:
            pikpak_mod.PikPakSession = old

        self.assertEqual(out["task"]["phase"], "PHASE_TYPE_COMPLETE")
        self.assertEqual(job.status, "pending")
        self.assertEqual(job.progress.upload, 100)
        self.assertEqual([req[0] for req in seen[0].requests], ["POST", "GET"])

    def test_pikpak_upload_task_error_fails(self):
        class Session:
            async def req(self, method, url, **kwargs):
                return {"id": "task1", "phase": "PHASE_TYPE_ERROR"}

        with self.assertRaises(ProviderFailure) as ctx:
            asyncio.run(PikPakProvider()._wait_upload_task(Session(), "task1", JobState("pikpak-task-error", {}), timeout=1, poll=0))

        self.assertEqual(ctx.exception.code, "UPLOAD_FAILED")


class PathCapturingFolderSource:
    def __init__(self):
        self.dirs = []

    async def download_folder(self, credentials, folder_ref, local_dir: Path, progress: JobState):
        self.dirs.append(local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        path = local_dir / "clip.mp4"
        path.write_text("ok")
        return [path]


class TransferJobPathSafetyTests(TestCase):
    def test_absolute_folder_name_stays_inside_job_input(self):
        from src.utils.temp_storage import job_dirs

        src = PathCapturingFolderSource()
        dst = UploadRecorder()
        old = dict(PROVIDERS)
        PROVIDERS.update({"fake-source": src, "fake-dst": dst})
        try:
            job = JobState("abs-folder-name", {
                "source": {"provider": "fake-source", "items": [{"type": "folder", "name": "/Shiroi", "id": "/Shiroi"}]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False},
            })
            dirs = job_dirs("abs-folder-name")
            asyncio.run(run_transfer(job))
            self.assertEqual(job.status, "completed", job.error)
            self.assertEqual(src.dirs[0], dirs["input"] / "Shiroi")
            self.assertTrue(src.dirs[0].is_relative_to(dirs["input"]))
            self.assertEqual(dst.calls[0], ("folder", dirs["input"]))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("abs-folder-name")

    def test_empty_upload_root_fails_instead_of_reporting_success(self):
        class EmptySource:
            async def download_folder(self, credentials, folder_ref, local_dir: Path, progress: JobState):
                local_dir.mkdir(parents=True, exist_ok=True)
                ghost = local_dir / "gone.mp4"
                return [ghost]

        dst = UploadRecorder()
        old = dict(PROVIDERS)
        PROVIDERS.update({"fake-source": EmptySource(), "fake-dst": dst})
        try:
            job = JobState("empty-upload-root", {
                "source": {"provider": "fake-source", "items": [{"type": "folder", "name": "root"}]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": True},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)

        self.assertEqual(job.status, "failed")
        self.assertEqual(job.error["code"], "DOWNLOAD_FAILED")
        self.assertEqual(dst.calls, [])

    def test_confirmation_strategy_replace_directly(self):
        class OneFileSource:
            async def download_file(self, credentials, file_ref, local_path: Path, progress: JobState):
                path = local_path / file_ref["name"]
                path.write_bytes(b"image data")
                return path

        dst = UploadRecorder()
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            out = output_dir / "pic.jpg"
            out.write_bytes(b"opt data")
            return [{"name": "pic.jpg", "original_size": 10, "optimized_size": 8, "status": "ok"}]

        PROVIDERS.update({"fake-source": OneFileSource(), "fake-dst": dst})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-strategy-replace", {
                "source": {"provider": "fake-source", "items": [{"type": "file", "name": "pic.jpg", "id": "f1"}]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True, "confirm_action": "replace"},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-strategy-replace")

        self.assertEqual(job.status, "completed", job.error)
        self.assertTrue(job.payload["options"].get("replace"))

    def test_optimized_single_file_replace_uses_output_name(self):
        class Source:
            async def download_file(self, credentials, file_ref, local_path: Path, progress: JobState):
                path = local_path / file_ref["name"]
                path.write_bytes(b"image data")
                return path

        class Dst:
            def __init__(self):
                self.replaced = []

            async def replace_file(self, credentials, local_path, source_ref, progress):
                self.replaced.append((local_path.name, source_ref))
                return {"ok": True}

            async def upload_file(self, credentials, local_path, target_ref, progress):
                raise AssertionError("replace expected")

        dst = Dst()
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            out = output_dir / "pic.jpg"
            out.write_bytes(b"opt data")
            return [{"name": "pic.jpg", "source_name": "pic.png", "original_size": 10, "optimized_size": 8, "status": "ok"}]

        PROVIDERS.update({"fake-source": Source(), "fake-dst": dst})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-single-png-replace", {
                "source": {"provider": "fake-source", "items": [{"type": "file", "name": "pic.png", "id": "f1"}]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True, "confirm_action": "replace"},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-single-png-replace")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(dst.replaced[0][0], "pic.jpg")
        self.assertEqual(dst.replaced[0][1]["id"], "f1")
        self.assertEqual(dst.replaced[0][1]["name"], "pic.jpg")

    def test_optimized_single_file_replace_uses_relay_source_path(self):
        class Source:
            async def download_file(self, credentials, file_ref, local_path: Path, progress: JobState):
                path = local_path / file_ref["name"]
                path.write_bytes(b"image data")
                return path

        class Dst:
            def __init__(self):
                self.replaced = []

            async def replace_file(self, credentials, local_path, source_ref, progress):
                self.replaced.append((local_path.name, source_ref))
                return {"ok": True}

            async def upload_file(self, credentials, local_path, target_ref, progress):
                raise AssertionError("replace expected")

        dst = Dst()
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            out = output_dir / "2.jpg"
            out.write_bytes(b"opt data")
            return [{"name": "2.jpg", "source_name": "2.png", "original_size": 10, "optimized_size": 8, "status": "ok"}]

        PROVIDERS.update({"fake-source": Source(), "fake-dst": dst})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-relay-path-replace", {
                "source": {"provider": "fake-source", "items": [{"type": "file", "name": "2.png", "relay": {"sourcePath": "/root/2.png"}}]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True, "confirm_action": "replace"},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-relay-path-replace")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(dst.replaced[0][0], "2.jpg")
        self.assertEqual(dst.replaced[0][1]["relay"]["sourcePath"], "/root/2.png")
        self.assertEqual(dst.replaced[0][1]["name"], "2.jpg")

    def test_optimized_multi_file_replace_maps_jpg_outputs_by_stem(self):
        class Source:
            async def download_file(self, credentials, file_ref, local_path: Path, progress: JobState):
                path = local_path / file_ref["name"]
                path.write_bytes(b"image data")
                return path

        class Dst:
            def __init__(self):
                self.replaced = []

            async def replace_file(self, credentials, local_path, source_ref, progress):
                self.replaced.append((local_path.name, source_ref))
                return {"ok": True}

            async def upload_file(self, credentials, local_path, target_ref, progress):
                raise AssertionError("replace expected")

        dst = Dst()
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            output_dir.mkdir(parents=True, exist_ok=True)
            for name in ("1.jpg", "2.jpg"):
                (output_dir / name).write_bytes(b"opt data")
            return [
                {"name": "1.jpg", "original_size": 10, "optimized_size": 8, "status": "ok"},
                {"name": "2.jpg", "original_size": 10, "optimized_size": 8, "status": "ok"},
            ]

        PROVIDERS.update({"fake-source": Source(), "fake-dst": dst})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-multi-stem-replace", {
                "source": {"provider": "fake-source", "items": [
                    {"type": "file", "name": "1.png", "path": "/root/1.png"},
                    {"type": "file", "name": "2.png", "path": "/root/2.png"},
                ]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True, "confirm_action": "replace"},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-multi-stem-replace")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual([name for name, _ in dst.replaced], ["1.jpg", "2.jpg"])
        self.assertEqual([ref["path"] for _, ref in dst.replaced], ["/root/1.png", "/root/2.png"])

    def test_optimized_folder_replace_maps_converted_jpg_to_original_png(self):
        class Source(base_mod.BaseProvider):
            async def validate_credentials(self, credentials):
                return {"ok": True}

            async def list_files(self, credentials, path_or_id):
                return {"items": [{"type": "file", "name": "photo.png", "id": "/root/photo.png", "path": "/root/photo.png", "size": 1024}]}

            async def download_file(self, credentials, file_ref, local_path: Path, progress: JobState):
                local_path.write_bytes(b"image data")
                return local_path

            async def upload_file(self, credentials, local_path, target_ref, progress):
                raise AssertionError("source only")

        class Dst:
            def __init__(self):
                self.replaced = []

            async def replace_file(self, credentials, local_path, source_ref, progress):
                self.replaced.append((local_path.name, source_ref))
                return {"ok": True}

            async def upload_file(self, credentials, local_path, target_ref, progress):
                raise AssertionError("replace expected")

        dst = Dst()
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            out = output_dir / "root" / "photo.jpg"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"opt data")
            return [{"name": "root/photo.jpg", "source_name": "root/photo.png", "original_size": 10, "optimized_size": 8, "status": "ok"}]

        PROVIDERS.update({"fake-source": Source(), "fake-dst": dst})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-folder-png-replace", {
                "source": {"provider": "fake-source", "items": [{"type": "folder", "name": "root", "id": "/root"}]},
                "target": {"provider": "fake-dst", "folder": {"id": "/root", "path": "/root"}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True, "confirm_action": "replace"},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-folder-png-replace")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(dst.replaced[0][0], "photo.jpg")
        self.assertEqual(dst.replaced[0][1]["path"], "/root/photo.png")
        self.assertEqual(dst.replaced[0][1]["name"], "photo.jpg")

    def test_confirmation_strategy_auto_upload_new(self):
        class OneFileSource:
            async def download_file(self, credentials, file_ref, local_path: Path, progress: JobState):
                path = local_path / file_ref["name"]
                path.write_bytes(b"image data")
                return path

        dst = UploadRecorder()
        old = dict(PROVIDERS)
        old_optimize = image_optimizer.optimize_directory
        def fake_optimize(input_dir, output_dir, options, job_state, cancel_check=None):
            out = output_dir / "pic.jpg"
            out.write_bytes(b"opt data")
            return [{"name": "pic.jpg", "original_size": 10, "optimized_size": 8, "status": "ok"}]

        PROVIDERS.update({"fake-source": OneFileSource(), "fake-dst": dst})
        image_optimizer.optimize_directory = fake_optimize
        try:
            job = JobState("opt-strategy-upload-new", {
                "source": {"provider": "fake-source", "items": [{"type": "file", "name": "pic.jpg", "id": "f1"}]},
                "target": {"provider": "fake-dst", "folder": {}},
                "options": {"cleanupAfterFinish": False, "optimize_image": True, "confirm_action": "upload_new"},
            })
            asyncio.run(run_transfer(job))
        finally:
            PROVIDERS.clear()
            PROVIDERS.update(old)
            image_optimizer.optimize_directory = old_optimize
            __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("opt-strategy-upload-new")

        self.assertEqual(job.status, "completed", job.error)
        self.assertEqual(job.payload["options"].get("upload_prefix"), "results")


    def test_upload_new_extract_never_falls_back_to_replace(self):
        job = JobState("opt-archive-upload-new-fallback", {})
        options = {"_auto_confirm_upload_new": True, "extract": True, "upload_prefix": "results"}
        exc = ProviderFailure("UPLOAD_FAILED", "quota full")

        self.assertFalse(transfer_job_mod._fallback_auto_upload_new_to_replace(job, options, exc))
        self.assertFalse(options.get("replace"))
        self.assertEqual(options.get("upload_prefix"), "results")
        self.assertTrue(any("keeping upload_new" in line for line in job.logs))

def test_relay_monitor_swallows_dead_socket_and_stop_cancels_tasks():
    """A dropped relay socket must not surface as an unretrieved task exception."""
    from src import relay_client

    class DeadSocket:
        async def send(self, _raw):
            raise ConnectionResetError("no close frame received or sent")

    class Manager:
        def __init__(self, job):
            self.jobs = {job.job_id: job}

        def get(self, job_id):
            return self.jobs.get(job_id)

    job = JobState("relay-monitor", {})
    job.status = "running"

    async def scenario():
        # The monitor returns quietly instead of raising into an unawaited task.
        await relay_client._monitor(DeadSocket(), Manager(job), job.job_id)

        monitors = {"a": asyncio.create_task(asyncio.sleep(30)), "b": asyncio.create_task(asyncio.sleep(30))}
        relay_client._stop_monitors(monitors)
        await asyncio.sleep(0)
        return monitors

    tasks = asyncio.run(scenario())
    assert tasks == {}


class ActiveFilesTrackingTests(TestCase):
    def test_active_files_and_sizes_lifecycle(self):
        job = JobState("test-active-files", {"options": {}})
        self.assertEqual(job.active_files, {})
        self.assertEqual(job.file_sizes, {})
        self.assertEqual(job.downloaded_files, set())
        self.assertEqual(job.uploaded_files, set())

        # Start downloading 2 files in parallel
        job.start_file("vid1.mp4", phase="download", size=1000)
        job.start_file("vid2.mp4", phase="download", size=2000)

        self.assertIn("vid1.mp4", job.active_files)
        self.assertIn("vid2.mp4", job.active_files)
        self.assertEqual(job.active_files["vid1.mp4"]["phase"], "download")
        self.assertEqual(job.file_sizes["vid1.mp4"], 1000)
        self.assertEqual(job.file_sizes["vid2.mp4"], 2000)

        # Stream bytes for vid1.mp4
        job.add_bytes(500, total_key="vid1.mp4")
        self.assertEqual(job.active_files["vid1.mp4"]["bytes_done"], 500)

        # Finish vid1.mp4 download
        job.finish_file("vid1.mp4", phase="download", size=1050)
        self.assertNotIn("vid1.mp4", job.active_files)
        self.assertIn("vid2.mp4", job.active_files)
        self.assertIn("vid1.mp4", job.downloaded_files)
        self.assertEqual(job.file_sizes["vid1.mp4"], 1050)

        # Start uploading vid1.mp4 while vid2.mp4 finishes downloading
        job.start_file("vid1.mp4", phase="upload", size=1050)
        self.assertEqual(job.active_files["vid1.mp4"]["phase"], "upload")

        job.finish_file("vid2.mp4", phase="download", size=2000)
        job.finish_file("vid1.mp4", phase="upload", size=1050)

        self.assertEqual(job.active_files, {})
        self.assertIn("vid1.mp4", job.uploaded_files)
        self.assertIn("vid2.mp4", job.downloaded_files)

        # Check view()
        v = job.view()
        self.assertEqual(v["activeFiles"], {})
        self.assertEqual(v["fileSizes"]["vid1.mp4"], 1050)
        self.assertEqual(v["fileSizes"]["vid2.mp4"], 2000)
        self.assertIn("vid1.mp4", v["uploadedFiles"])
        self.assertIn("vid1.mp4", v["downloadedFiles"])
        self.assertEqual(v["options"], {})

    def test_active_files_with_keys_and_options_view(self):
        opts = {"download_concurrency": 4, "upload_concurrency": 8}
        job = JobState("test-job-keys", {"options": opts})
        job.start_file("clip.mp4", phase="download", size=5000, key="links::clip.mp4")

        self.assertIn("clip.mp4", job.active_files)
        self.assertIn("links::clip.mp4", job.active_files)
        self.assertEqual(job.file_sizes["links::clip.mp4"], 5000)

        v = job.view()
        self.assertEqual(v["options"]["download_concurrency"], 4)
        self.assertIn("links::clip.mp4", v["activeFiles"])

        job.finish_file("clip.mp4", phase="download", size=5120, key="links::clip.mp4")
        self.assertNotIn("links::clip.mp4", job.active_files)
        self.assertIn("links::clip.mp4", job.downloaded_files)
        self.assertEqual(job.file_sizes["links::clip.mp4"], 5120)

    def test_links_provider_does_not_double_count_files_downloaded(self):
        from src.providers.links import LinksProvider
        provider = LinksProvider()
        job = JobState("test-no-double", {"options": {}})
        self.assertEqual(job.files_downloaded, 0)

        # Mock dependencies
        async def fake_ensure_deps():
            return None
        async def fake_aria2(*args, **kwargs):
            import tempfile
            p = Path(tempfile.gettempdir()) / "test_fake.mp4"
            p.write_bytes(b"data123")
            return [p]

        provider._ensure_deps = fake_ensure_deps
        provider._download_aria2 = fake_aria2

        out = asyncio.run(provider.download_file({}, {"id": "https://example.com/test_fake.mp4", "name": "test_fake.mp4"}, Path("."), job))
        self.assertEqual(out.name, "test_fake.mp4")
        # LinksProvider itself must NOT increment files_downloaded (transfer_job owns the counter)
        self.assertEqual(job.files_downloaded, 0)


def test_doodstream_classification_and_14b_error_rejection(tmp_path):
    from src.providers.links import LinksProvider
    from src.providers.base import _download_error_payload, ProviderFailure

    provider = LinksProvider()
    assert provider._classify_link("https://aa390s.cloudatacdn.com/u5kj/abc?token=123&expiry=456") == "doodstream"
    assert provider._classify_link("https://playmogo.com/e/xyz123") == "doodstream"
    assert provider._classify_link("https://archivebate.com/watch/16505586") == "doodstream"
    assert provider._classify_link("https://doods.pro/e/xyz123") == "doodstream"

    # 14-byte "File not found" response should be caught by both _download_error_payload and _validate_downloaded_files
    err_file = tmp_path / "video.mp4"
    err_file.write_bytes(b"File not found")
    err_info = _download_error_payload(err_file, "text/plain", False)
    assert err_info is not None
    assert err_info["code"] == "DOWNLOAD_FAILED"
    assert "File not found" in err_info["message"]

    # Verify ProviderFailure accepts extra kwargs gracefully
    pf = ProviderFailure(err_info["code"], err_info["message"], status=403, details=err_info)
    assert pf.code == "DOWNLOAD_FAILED"
    assert pf.details.get("status") == 403

    try:
        provider._validate_downloaded_files([err_file])
        assert False, "Expected ProviderFailure for 14B 'File not found' file"
    except ProviderFailure as exc:
        assert exc.code == "DOWNLOAD_FAILED"
        assert "File not found" in exc.message
        assert not err_file.exists()


def test_doodstream_download_flow(tmp_path, monkeypatch):
    from src.providers.links import LinksProvider
    provider = LinksProvider()
    seen = {}

    async def no_deps():
        return None

    async def fake_resolve(url, file_ref, progress, proxy=None):
        seen["resolved_from"] = url
        seen["page_url"] = file_ref.get("page_url")
        return (
            "https://aa390s.cloudatacdn.com/u5kj/fresh_token_1234567890?token=abc&expiry=999",
            "resolved_video.mp4",
            {"User-Agent": "Chrome", "Referer": "https://playmogo.com/"},
        )

    async def fake_aria2(url, dest_dir, name, progress, headers=None, proxy=None, cookies=None):
        seen["dl_url"] = url
        seen["dl_headers"] = headers
        out = dest_dir / (name or "video.mp4")
        out.write_bytes(b"0" * 1024)
        return [out]

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr(provider, "_resolve_doodstream", fake_resolve)
    monkeypatch.setattr(provider, "_download_aria2", fake_aria2)

    payload = {
        "url": "https://aa390s.cloudatacdn.com/u5kj/old_browser_token?token=old&expiry=111",
        "name": "bejeni-sweet.mp4",
        "size": 1024,
        "page_url": "https://archivebate.com/watch/16505586",
        "headers": {"Referer": "https://playmogo.com/"},
    }
    out = asyncio.run(provider.download_file({}, payload, tmp_path, JobState("dood-test", {})))
    assert out.name == "bejeni-sweet.mp4"
    assert out.stat().st_size == 1024
    assert seen["page_url"] == "https://archivebate.com/watch/16505586"
    assert "fresh_token_1234567890" in seen["dl_url"]
    assert seen["dl_headers"]["Referer"] == "https://playmogo.com/"


def test_livecamsrip_livewire_doodstream_resolution(monkeypatch):
    from src.providers.links import LinksProvider
    provider = LinksProvider()

    assert provider._classify_link("https://myvidplay.com/e/v0ga42gila2e") == "doodstream"
    assert provider._classify_link("https://livecamsrip.com/watch/MTcxODIzODM=") == "doodstream"

    calls = []

    async def fake_fetch(target_url, req_headers, progress, proxy=None, auto_proxy=True, session_cookies=None, post_data=None):
        calls.append({"url": target_url, "post_data": post_data, "headers": req_headers})
        if "livecamsrip.com/watch/" in target_url:
            html_page = """
            <html>
            <head><meta name="csrf-token" content="csrf_test_token_123"></head>
            <body>
                <section wire:snapshot="{&quot;data&quot;:{&quot;uuid&quot;:17182383,&quot;video&quot;:null},&quot;memo&quot;:{&quot;id&quot;:&quot;snap1&quot;}}"></section>
            </body>
            </html>
            """
            return 200, html_page, target_url, proxy
        elif "/livewire/update" in target_url:
            lw_resp = {
                "components": [
                    {
                        "snapshot": json.dumps({"data": {"uuid": 17182383, "video": "https://myvidplay.com/e/v0ga42gila2e"}}),
                        "effects": {
                            "html": '<iframe src="https://myvidplay.com/e/v0ga42gila2e"></iframe>'
                        }
                    }
                ]
            }
            return 200, json.dumps(lw_resp), target_url, proxy
        elif "myvidplay.com/e/" in target_url:
            embed_page = """
            <html>
            <head><title>feel_me_00 - DoodStream</title></head>
            <body>
                <script>$.get('/pass_md5/281133911-104-28-1790932875/test_token_abc');</script>
            </body>
            </html>
            """
            return 200, embed_page, target_url, proxy
        elif "/pass_md5/" in target_url:
            return 200, "https://dw120l.cloudatacdn.com/u5kj/test_base~", target_url, proxy
        return 404, "", target_url, proxy

    monkeypatch.setattr(provider, "_fetch_webpage", fake_fetch)

    file_ref = {
        "url": "https://dw120l.cloudatacdn.com/u5kj/old_hash~old_token?token=old&expiry=111",
        "name": "0yhjp4rlae~KbL4B3AadD.mp4",
        "page_url": "https://livecamsrip.com/watch/MTcxODIzODM=",
        "headers": {"Referer": "https://playmogo.com/"},
    }

    resolved_url, resolved_name, resolved_headers = asyncio.run(
        provider._resolve_doodstream(file_ref["url"], file_ref, JobState("test", {}))
    )

    assert "cloudatacdn.com" in resolved_url
    assert "token=test_token_abc" in resolved_url
    assert resolved_headers["Referer"] == "https://myvidplay.com/"
    assert len(calls) == 4
    assert any("/livewire/update" in c["url"] for c in calls)



def test_stream_download_14b_error_wrong_ip_does_not_pollute_progress_bytes(tmp_path, monkeypatch):
    from src.providers.base import stream_download, ProviderFailure

    class Stream:
        status_code = 200
        headers = {"content-length": "14", "content-type": "text/plain"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        async def aiter_bytes(self, size):
            yield b"error_wrong_ip"

    class Client:
        def __init__(self, *args, **kwargs):
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method, url, headers):
            return Stream()

    monkeypatch.setattr(base_mod.httpx, "AsyncClient", Client)
    job = JobState("wrong-ip-14b", {})
    job.start_file("video.mp4", phase="download", size=40 * 1024 * 1024)
    dest = tmp_path / "video.mp4"
    try:
        asyncio.run(stream_download("https://cdn.example.test/video.mp4", dest, job))
        raise AssertionError("Expected ProviderFailure on 14B error_wrong_ip")
    except ProviderFailure as exc:
        assert exc.code == "DOWNLOAD_FAILED"
        assert "error_wrong_ip" in exc.message
    assert job.bytes_done == 0
    assert job.active_files["video.mp4"]["bytes_done"] == 0


def test_fail_fast_stops_redundant_retries_on_ip_bound_token(tmp_path, monkeypatch):
    from src.providers.links import LinksProvider
    provider = LinksProvider()
    calls = {"aria2": 0, "http_stream": 0, "proxy": 0}

    async def no_deps():
        return None

    async def fail_aria2(*args, **kwargs):
        calls["aria2"] += 1
        raise ProviderFailure("DOWNLOAD_FAILED", "Server returned error response instead of file (14B): error_wrong_ip")

    async def fail_http(*args, **kwargs):
        calls["http_stream"] += 1
        raise AssertionError("Should not fall back to HTTP stream on IP-bound token error")

    async def fake_tor(*args, **kwargs):
        calls["proxy"] += 1
        return "socks5://127.0.0.1:9050"

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr(provider, "_download_aria2", fail_aria2)
    monkeypatch.setattr(provider, "_download_http_stream", fail_http)
    monkeypatch.setattr(provider, "_ensure_tor_proxy", fake_tor)

    try:
        asyncio.run(provider.download_file(
            {},
            {"url": "https://cdn.anyhost.test/raw/clip.mp4?token=bound_to_home_ip", "name": "clip.mp4"},
            tmp_path,
            JobState("fail-fast-ip", {}),
        ))
        raise AssertionError("Expected ProviderFailure")
    except ProviderFailure as exc:
        assert "error_wrong_ip" in exc.message

    assert calls["aria2"] == 1
    assert calls["http_stream"] == 0
    assert calls["proxy"] == 0


def test_universal_page_resolver_and_circuit_isolated_proxy_for_any_website(tmp_path, monkeypatch):
    from src.providers.links import LinksProvider
    provider = LinksProvider()
    seen = {}

    async def no_deps():
        return None

    async def fake_fetch_webpage(target_url, req_headers, progress, proxy=None, auto_proxy=True):
        circuit_px = proxy or "socks5://vb_test1234:pass@127.0.0.1:9050"
        if "watch-site.example" in target_url:
            return 200, '<iframe src="https://embed-host.example/e/vid999"></iframe>', target_url, circuit_px
        return 200, '<script>var player = {file: "https://cdn-edge.example/stream/fresh_colab_token.mp4?token=ok"};</script>', target_url, circuit_px

    async def fake_aria2(url, dest_dir, name, progress, headers=None, proxy=None, cookies=None):
        if "old_browser_token" in str(url):
            raise ProviderFailure("DOWNLOAD_FAILED", "Server returned error response instead of file (14B): error_wrong_ip")
        seen["resolved_url"] = url
        seen["proxy"] = proxy
        seen["referer"] = (headers or {}).get("Referer")
        out = dest_dir / (name or "video.mp4")
        out.write_bytes(b"V" * 2048)
        return [out]

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr(provider, "_fetch_webpage", fake_fetch_webpage)
    monkeypatch.setattr(provider, "_download_aria2", fake_aria2)

    payload = {
        "url": "https://cdn-edge.example/stream/old_browser_token.mp4?token=expired",
        "name": "universal-video.mp4",
        "size": 2048,
        "page_url": "https://watch-site.example/videos/999",
    }
    out = asyncio.run(provider.download_file({}, payload, tmp_path, JobState("universal-resolve", {})))
    assert out.name == "universal-video.mp4"
    assert out.stat().st_size == 2048
    assert seen["resolved_url"] == "https://cdn-edge.example/stream/fresh_colab_token.mp4?token=ok"
    assert seen["proxy"] == "socks5://vb_test1234:pass@127.0.0.1:9050"
    assert seen["referer"] == "https://embed-host.example/"


def test_download_parallel_ranges_multiplexes_streams_over_same_proxy(tmp_path, monkeypatch):
    from src.providers.links import LinksProvider
    provider = LinksProvider()
    full_data = bytes((i % 251 for i in range(1500 * 1024)))  # 1.5 MB payload
    seen_ranges = []
    seen_proxies = []

    class FakeRangeStream:
        def __init__(self, range_hdr: str):
            seen_ranges.append(range_hdr)
            m = __import__("re").search(r"bytes=(\d+)-(\d+)", range_hdr)
            self.start = int(m.group(1))
            self.end = min(len(full_data) - 1, int(m.group(2)))
            self.status_code = 206
            self.headers = {
                "content-type": "video/mp4",
                "content-range": f"bytes {self.start}-{self.end}/{len(full_data)}",
            }

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def raise_for_status(self):
            return None

        async def aiter_bytes(self, size):
            yield full_data[self.start : self.end + 1]

    class FakeClient:
        def __init__(self, *args, **kwargs):
            seen_proxies.append(kwargs.get("proxy"))

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def stream(self, method, url, headers):
            return FakeRangeStream(headers["Range"])

    monkeypatch.setattr(base_mod.httpx, "AsyncClient", FakeClient)
    job = JobState("parallel-ranges", {})
    dest = tmp_path / "fast.mp4"
    out = asyncio.run(provider._download_parallel_ranges(
        "https://cdn.example/fast.mp4",
        dest,
        job,
        headers={"Referer": "https://dooood.com/"},
        proxy="socks5://vb_fast99:pass@127.0.0.1:9050",
        num_connections=8,
    ))
    assert out.read_bytes() == full_data
    assert seen_proxies == ["socks5://vb_fast99:pass@127.0.0.1:9050"]
    assert len(seen_ranges) >= 3
    assert job.bytes_done == len(full_data)


def test_transfer_strategy_batch_all(tmp_path, monkeypatch):
    dirs = {"input": tmp_path / "input", "output": tmp_path / "output"}
    dirs["input"].mkdir()
    dirs["output"].mkdir()
    download_calls = []
    uploaded = []

    class MockSource:
        async def download_file(self, credentials, item, local_path, progress):
            download_calls.append(item["name"])
            out = local_path / item["name"]
            out.write_text("content")
            return out

    class MockTarget:
        async def upload_folder(self, credentials, local_dir, target_ref, progress):
            for p in sorted(local_dir.rglob("*")):
                if p.is_file():
                    uploaded.append(p.name)
            return {"ok": True}

        async def upload_file(self, credentials, local_path, target_ref, progress):
            uploaded.append(local_path.name)
            return {"ok": True}

    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "links", MockSource())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", MockTarget())

    payload = {
        "source": {
            "provider": "links",
            "items": [
                {"id": "http://example.com/file1.txt", "name": "file1.txt", "type": "file"},
                {"id": "http://example.com/file2.txt", "name": "file2.txt", "type": "file"},
            ],
        },
        "target": {"provider": "drive", "credentials": {}, "folder": {}},
        "options": {"transfer_strategy": "batch_all", "cleanupAfterFinish": False},
    }
    job = JobState("test-strat-batch-all", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    assert download_calls == ["file1.txt", "file2.txt"]
    assert set(uploaded) == {"file1.txt", "file2.txt"}


def test_transfer_strategy_file_by_file(tmp_path, monkeypatch):
    dirs = {"input": tmp_path / "input", "output": tmp_path / "output"}
    dirs["input"].mkdir()
    dirs["output"].mkdir()
    events = []

    class MockSource:
        async def download_file(self, credentials, item, local_path, progress):
            events.append(f"dl_start_{item['name']}")
            out = local_path / item["name"]
            out.write_text("data")
            events.append(f"dl_end_{item['name']}")
            return out

    class MockTarget:
        async def upload_file(self, credentials, local_path, target_ref, progress):
            events.append(f"up_{local_path.name}")
            return {"ok": True}

    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "links", MockSource())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", MockTarget())

    payload = {
        "source": {
            "provider": "links",
            "items": [
                {"id": "http://example.com/a.txt", "name": "a.txt", "type": "file"},
                {"id": "http://example.com/b.txt", "name": "b.txt", "type": "file"},
            ],
        },
        "target": {"provider": "drive", "credentials": {}, "folder": {}},
        "options": {"transfer_strategy": "file_by_file", "download_concurrency": 1, "cleanupAfterFinish": True},
    }
    job = JobState("test-strat-file-pipe", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    assert "up_a.txt" in events
    assert "up_b.txt" in events
    assert job.files_uploaded == 2
    assert any("[1/2] Uploaded: a.txt" in line for line in job.logs)
    assert any("[2/2] Uploaded: b.txt" in line for line in job.logs)


def test_transfer_strategy_file_by_file_upload_count_monotonic(tmp_path, monkeypatch):
    dirs = {"input": tmp_path / "input", "output": tmp_path / "output"}
    dirs["input"].mkdir()
    dirs["output"].mkdir()

    class MockSource:
        async def download_file(self, credentials, item, local_path, progress):
            out = local_path / item["name"]
            out.write_text("data")
            return out

    class MockTarget:
        async def upload_file(self, credentials, local_path, target_ref, progress):
            return {"ok": True}

    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "links", MockSource())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", MockTarget())

    items = [{"id": f"http://example.com/file{i}.mp4", "name": f"file{i}.mp4", "type": "file"} for i in range(1, 6)]
    payload = {
        "source": {"provider": "links", "items": items},
        "target": {"provider": "drive", "credentials": {}, "folder": {}},
        "options": {"transfer_strategy": "file_by_file", "download_concurrency": 1, "upload_concurrency": 1, "cleanupAfterFinish": True},
    }
    job = JobState("test-strat-pipe-monotonic", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    assert job.files_uploaded == 5
    assert job.files_to_upload == 5
    for i in range(1, 6):
        assert any(f"[{i}/5] Uploaded: file{i}.mp4" in line for line in job.logs)


def test_transfer_strategy_smart_folder(tmp_path, monkeypatch):
    dirs = {"input": tmp_path / "input", "output": tmp_path / "output"}
    dirs["input"].mkdir()
    dirs["output"].mkdir()
    events = []

    class MockSource:
        async def download_folder(self, credentials, item, local_dir, progress):
            f_name = item["name"]
            events.append(f"dl_folder_{f_name}")
            (local_dir / f"{f_name}_1.txt").write_text("1")
            (local_dir / f"{f_name}_2.txt").write_text("2")
            progress.files_downloaded += 2
            return [local_dir / f"{f_name}_1.txt", local_dir / f"{f_name}_2.txt"]

    class MockTarget:
        async def upload_file(self, credentials, local_path, target_ref, progress):
            events.append(f"up_file_{local_path.name}")
            return {"ok": True}

    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", MockSource())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "pikpak", MockTarget())

    payload = {
        "source": {
            "provider": "drive",
            "items": [
                {"id": "f1", "name": "FolderOne", "type": "folder", "is_folder": True},
                {"id": "f2", "name": "FolderTwo", "type": "folder", "is_folder": True},
            ],
        },
        "target": {"provider": "pikpak", "credentials": {}, "folder": {}},
        "options": {"transfer_strategy": "smart_folder", "cleanupAfterFinish": True},
    }
    job = JobState("test-strat-smart-folder", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    # FolderOne must be downloaded and uploaded before FolderTwo is downloaded!
    f1_dl_idx = events.index("dl_folder_FolderOne")
    f1_up_idx = max(events.index("up_file_FolderOne_1.txt"), events.index("up_file_FolderOne_2.txt"))
    f2_dl_idx = events.index("dl_folder_FolderTwo")
    f2_up_idx = max(events.index("up_file_FolderTwo_1.txt"), events.index("up_file_FolderTwo_2.txt"))

    assert f1_dl_idx < f1_up_idx < f2_dl_idx < f2_up_idx
    assert job.files_uploaded == 4


def test_transfer_strategy_backup_resume_parallel(tmp_path, monkeypatch):
    dirs = {"input": tmp_path / "input", "work": tmp_path / "work", "output": tmp_path / "output"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    max_concurrent = 0
    current_concurrent = 0
    lock = asyncio.Lock()

    async def mock_run_resumable_pipeline(job, item_dirs, source, target, options, src, dst, item):
        nonlocal max_concurrent, current_concurrent
        async with lock:
            current_concurrent += 1
            if current_concurrent > max_concurrent:
                max_concurrent = current_concurrent
        await asyncio.sleep(0.05)
        async with lock:
            current_concurrent -= 1
        return tmp_path / "done.mp4"

    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    import src.jobs.hls_backup_pipeline as hls_mod
    monkeypatch.setattr(hls_mod, "run_resumable_backup_pipeline", mock_run_resumable_pipeline)

    class DummyProv:
        pass

    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "links", DummyProv())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "pikpak", DummyProv())

    payload = {
        "source": {
            "provider": "links",
            "items": [
                {"id": f"link_{i}", "name": f"video_{i}.mp4", "url": f"https://example.com/stream_{i}.m3u8"}
                for i in range(4)
            ],
        },
        "target": {"provider": "pikpak", "credentials": {}, "folder": {}},
        "options": {
            "transfer_strategy": "backup_resume",
            "parallelDownload": True,
            "download_concurrency": 3,
        },
    }
    job = JobState("test-strat-backup-resume-parallel", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    assert job.files_downloaded == 4
    assert job.files_uploaded == 4
    assert max_concurrent == 3

def test_drive_web_request_refreshes_cookie_and_retries(monkeypatch):
    provider = DriveProvider()
    creds = {"auth_mode": "web_session", "access_token": "SAPISIDHASH old", "cookies": {"SAPISID": "old"}}
    calls = []

    class Response:
        headers = {}

        def __init__(self, status_code, text=""):
            self.status_code = status_code
            self.text = text

        def json(self):
            return {"ok": True}

    class Client:
        async def get(self, url, **kwargs):
            calls.append((url, kwargs["headers"].get("cookie", "")))
            return Response(200 if "new" in calls[-1][1] else 401)

    async def refresh(credentials):
        credentials["cookies"]["SAPISID"] = "new"
        return True

    monkeypatch.setattr(provider, "_client", lambda: Client())
    monkeypatch.setattr(provider, "_refresh_web_session", refresh)

    resp = asyncio.run(provider._web_request(creds, "GET", drive_mod.DRIVE_WEB_FILES_API + "/about"))

    assert resp.status_code == 200
    assert [c[1] for c in calls] == ["SAPISID=old", "SAPISID=new"]

def test_drive_web_download_info_refreshes_usercontent_cookie(monkeypatch):
    provider = DriveProvider()
    creds = {"auth_mode": "web_session", "access_token": "SAPISIDHASH", "cookies": {"SAPISID": "old"}}
    posts = []

    class Response:
        headers = {}

        def __init__(self, status_code, text="{}"):
            self.status_code = status_code
            self.text = text

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url, **kwargs):
            return Response(200)

        async def post(self, url, **kwargs):
            posts.append(kwargs["headers"].get("cookie", ""))
            if len(posts) == 1:
                return Response(403, "expired")
            return Response(200, '{"downloadUrl":"https://drive.usercontent.google.com/download?id=f1","fileName":"f.bin"}')

    async def refresh(credentials):
        credentials["cookies"]["SAPISID"] = "new"
        return True

    monkeypatch.setattr(drive_mod.httpx, "AsyncClient", Client)
    monkeypatch.setattr(provider, "_refresh_web_session", refresh)

    info = asyncio.run(provider._web_download_info(creds, "f1"))

    assert info["name"] == "f.bin"
    assert posts == ["SAPISID=old", "SAPISID=new"]

def test_drive_web_download_retries_stream_after_refresh(monkeypatch, tmp_path):
    provider = DriveProvider()
    creds = {"auth_mode": "web_session", "access_token": "SAPISIDHASH", "cookies": {"SAPISID": "old"}}
    downloads = []

    async def download_info(credentials, file_id):
        return {"url": f"https://drive.usercontent.google.com/download?id={file_id}&cookie={credentials['cookies']['SAPISID']}", "name": "f.bin"}

    async def refresh(credentials):
        credentials["cookies"]["SAPISID"] = "new"
        return True

    async def fake_stream(url, dest, progress, *, headers=None, cookies=None, **kwargs):
        downloads.append(url)
        if len(downloads) == 1:
            raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "expired", {"status": 403})
        dest.write_text("ok")
        return dest

    monkeypatch.setattr(provider, "_web_download_info", download_info)
    monkeypatch.setattr(provider, "_refresh_web_session", refresh)
    monkeypatch.setattr(drive_mod, "stream_download", fake_stream)

    dest = tmp_path / "f.bin"
    out = asyncio.run(provider.download_file(creds, {"id": "f1"}, dest, JobState("drive-download-refresh", {})))

    assert out == dest
    assert downloads == [
        "https://drive.usercontent.google.com/download?id=f1&cookie=old",
        "https://drive.usercontent.google.com/download?id=f1&cookie=new",
    ]


def test_transfer_strategy_file_by_file_with_subfolders(tmp_path, monkeypatch):
    dirs = {"input": tmp_path / "input", "output": tmp_path / "output"}
    dirs["input"].mkdir()
    dirs["output"].mkdir()
    events = []
    uploaded_targets = []

    class MockFolderSource:
        async def list_files(self, credentials, folder_id):
            if folder_id == "mod1":
                return {
                    "items": [
                        {"id": "v1", "name": "vid1.mp4", "type": "file", "size": 100},
                        {"id": "v2", "name": "vid2.mp4", "type": "file", "size": 200},
                    ]
                }
            return {"items": []}

        async def download_file(self, credentials, item, local_path, progress):
            events.append(f"dl_{item['name']}")
            dest = local_path / item["name"] if local_path.is_dir() else local_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text("dummy video")
            return dest

    class MockTarget:
        async def upload_file(self, credentials, local_path, target_ref, progress):
            events.append(f"up_{local_path.name}")
            uploaded_targets.append(target_ref.get("relative_path"))
            return {"ok": True}

    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", MockFolderSource())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "pikpak", MockTarget())

    payload = {
        "source": {
            "provider": "drive",
            "items": [
                {"id": "mod1", "name": "Module 1", "type": "folder", "is_folder": True},
            ],
        },
        "target": {"provider": "pikpak", "credentials": {}, "folder": {}},
        "options": {"transfer_strategy": "file_by_file", "download_concurrency": 1, "upload_concurrency": 1, "cleanupAfterFinish": True},
    }
    job = JobState("test-strat-file-subfolders", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    assert job.files_uploaded == 2
    assert job.files_to_upload == 2
    assert any("[1/2] Uploaded: vid1.mp4" in line for line in job.logs)
    assert any("[2/2] Uploaded: vid2.mp4" in line for line in job.logs)
    assert "Module 1/vid1.mp4" in uploaded_targets
    assert "Module 1/vid2.mp4" in uploaded_targets


def test_transfer_strategy_smart_folder_subfolder_expansion(tmp_path, monkeypatch):
    dirs = {"input": tmp_path / "input", "output": tmp_path / "output"}
    dirs["input"].mkdir()
    dirs["output"].mkdir()
    events = []
    uploaded_targets = []

    class MockTreeSource:
        async def list_files(self, credentials, folder_id):
            if folder_id == "main_root":
                return {
                    "items": [
                        {"id": "sub1", "name": "Module 1", "type": "folder", "is_folder": True},
                        {"id": "sub2", "name": "Module 2", "type": "folder", "is_folder": True},
                    ]
                }
            elif folder_id == "sub1":
                return {
                    "items": [
                        {"id": "m1_f1", "name": "m1_lesson.mp4", "type": "file", "size": 100},
                    ]
                }
            elif folder_id == "sub2":
                return {
                    "items": [
                        {"id": "m2_f1", "name": "m2_lesson.mp4", "type": "file", "size": 100},
                    ]
                }
            return {"items": []}

        async def download_file(self, credentials, item, local_path, progress):
            events.append(f"dl_{item['name']}")
            dest = local_path / item["name"] if local_path.is_dir() else local_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text("data")
            return dest

    class MockTarget:
        async def upload_file(self, credentials, local_path, target_ref, progress):
            events.append(f"up_{local_path.name}")
            uploaded_targets.append(target_ref.get("relative_path"))
            return {"ok": True}

    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", MockTreeSource())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "pikpak", MockTarget())

    payload = {
        "source": {
            "provider": "drive",
            "items": [
                {"id": "main_root", "name": "MainCourse", "type": "folder", "is_folder": True},
            ],
        },
        "target": {"provider": "pikpak", "credentials": {}, "folder": {}},
        "options": {"transfer_strategy": "smart_folder", "cleanupAfterFinish": True},
    }
    job = JobState("test-strat-smart-subfolder-expansion", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    assert "dl_m1_lesson.mp4" in events
    assert "up_m1_lesson.mp4" in events
    assert "dl_m2_lesson.mp4" in events
    assert "up_m2_lesson.mp4" in events
    m1_up_idx = events.index("up_m1_lesson.mp4")
    m2_dl_idx = events.index("dl_m2_lesson.mp4")
    assert m1_up_idx < m2_dl_idx
    assert "MainCourse/Module 1/m1_lesson.mp4" in uploaded_targets
    assert "MainCourse/Module 2/m2_lesson.mp4" in uploaded_targets


def test_transfer_strategy_smart_folder_disk_guard_batching(tmp_path, monkeypatch):
    dirs = {"input": tmp_path / "input", "output": tmp_path / "output"}
    dirs["input"].mkdir()
    dirs["output"].mkdir()
    events = []

    class MockLargeFolderSource:
        async def list_files(self, credentials, folder_id):
            return {
                "items": [
                    {"id": f"f{i}", "name": f"vid_{i}.mp4", "type": "file", "size": 1000}
                    for i in range(1, 5)
                ]
            }

        async def download_file(self, credentials, item, local_path, progress):
            events.append(f"dl_{item['name']}")
            dest = local_path / item["name"] if local_path.is_dir() else local_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text("data")
            return dest

    class MockTarget:
        async def upload_file(self, credentials, local_path, target_ref, progress):
            events.append(f"up_{local_path.name}")
            return {"ok": True}

    monkeypatch.setattr(transfer_job_mod, "_download_budget", lambda root, options: 2500)
    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", MockLargeFolderSource())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "pikpak", MockTarget())

    payload = {
        "source": {
            "provider": "drive",
            "items": [
                {"id": "big_folder", "name": "BigFolder", "type": "folder", "is_folder": True},
            ],
        },
        "target": {"provider": "pikpak", "credentials": {}, "folder": {}},
        "options": {"transfer_strategy": "smart_folder", "cleanupAfterFinish": True},
    }
    job = JobState("test-strat-disk-guard-batching", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    assert job.files_uploaded == 4
    b1_up_idx = max(events.index("up_vid_1.mp4"), events.index("up_vid_2.mp4"))
    b2_dl_idx = events.index("dl_vid_3.mp4")
    assert b1_up_idx < b2_dl_idx
    assert any("[Disk Guard]" in line for line in job.logs)







def test_drive_provider_list_files_pagination(monkeypatch):
    from src.providers.drive import DriveProvider
    import asyncio

    provider = DriveProvider()
    pages_called = []

    async def fake_request(credentials, method, url, params=None, json=None, headers=None):
        class FakeResponse:
            def json(self):
                token = (params or {}).get("pageToken") or ""
                pages_called.append(token)
                if not token:
                    return {
                        "files": [{"id": f"id_{i}", "name": f"file_{i}.jpg", "mimeType": "image/jpeg", "size": 100} for i in range(1000)],
                        "nextPageToken": "page_2_token",
                    }
                else:
                    return {
                        "files": [{"id": f"id_{i}", "name": f"file_{i}.jpg", "mimeType": "image/jpeg", "size": 100} for i in range(1000, 1500)],
                        "nextPageToken": "",
                    }

        return FakeResponse()

    monkeypatch.setattr(provider, "_web_session", lambda creds: False)
    monkeypatch.setattr(provider, "_use_mount", lambda creds: False)
    monkeypatch.setattr(provider, "_request", fake_request)

    res = asyncio.run(provider.list_files({}, "root"))
    assert len(res["items"]) == 1500
    assert pages_called == ["", "page_2_token"]


def test_terabox_provider_list_files_pagination(monkeypatch):
    from src.providers.terabox import TeraBoxProvider
    import asyncio

    provider = TeraBoxProvider()
    pages_requested = []

    class MockSession:
        base = "https://www.terabox.com"
        async def ready(self): pass
        async def aclose(self): pass
        def params(self, **kwargs): return kwargs
        def headers(self): return {}
        async def request_json(self, method, url, context="", params=None, headers=None):
            page = (params or {}).get("page", 1)
            pages_requested.append(page)
            if page == 1:
                return {"list": [{"path": f"/dir/f_{i}.txt", "server_filename": f"f_{i}.txt", "isdir": 0, "size": 10} for i in range(1000)]}
            elif page == 2:
                return {"list": [{"path": f"/dir/f_{i}.txt", "server_filename": f"f_{i}.txt", "isdir": 0, "size": 10} for i in range(1000, 1250)]}
            return {"list": []}

    monkeypatch.setattr("src.providers.terabox.TeraBoxSession", lambda creds: MockSession())

    res = asyncio.run(provider.list_files({}, "/dir"))
    assert len(res["items"]) == 1250
    assert pages_requested == [1, 2]


def test_pikpak_provider_list_files_pagination(monkeypatch):
    from src.providers.pikpak import PikPakProvider
    import asyncio

    provider = PikPakProvider()
    pages_requested = []

    class MockSession:
        captcha = ""
        async def req(self, method, url, params=None):
            token = (params or {}).get("page_token") or ""
            pages_requested.append(token)
            if not token:
                return {
                    "files": [{"id": f"p_{i}", "name": f"pik_{i}.bin", "kind": "drive#file", "size": 50} for i in range(1000)],
                    "next_page_token": "next_tok_1",
                }
            else:
                return {
                    "files": [{"id": f"p_{i}", "name": f"pik_{i}.bin", "kind": "drive#file", "size": 50} for i in range(1000, 1050)],
                    "next_page_token": "",
                }

    monkeypatch.setattr("src.providers.pikpak.PikPakSession", lambda creds: MockSession())

    res = asyncio.run(provider.list_files({}, "folder_id"))
    assert len(res["items"]) == 1050
    assert pages_requested == ["", "next_tok_1"]


def test_ensure_socks_support_recovers_httpcore_stubs():
    from src.utils.http import ensure_socks_support
    import sys, httpcore, httpx

    # Simulate httpcore being imported without socksio
    sys.modules['httpcore._async.socks_proxy'] = None
    sys.modules['httpcore._sync.socks_proxy'] = None

    # Call ensure_socks_support to test self-healing
    assert ensure_socks_support() is True

    # Test that httpx can initialize both sync and async clients with socks5 proxy
    c_sync = httpx.Client(proxy='socks5://127.0.0.1:9050')
    c_async = httpx.AsyncClient(proxy='socks5://127.0.0.1:9050')
    assert c_sync is not None
    assert c_async is not None



def test_retry_upload_same_account_with_refreshed_credentials(tmp_path, monkeypatch):
    dirs = {"input": tmp_path / "input", "output": tmp_path / "output"}
    dirs["input"].mkdir()
    dirs["output"].mkdir()
    attempts = []

    class Source:
        async def download_file(self, credentials, item, local_dir, progress):
            dest = local_dir / item["name"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text("payload")
            return dest

    class Dst:
        async def upload_file(self, credentials, local_path, target_ref, progress):
            attempts.append((credentials.get("account_id"), credentials.get("cookies", {}).get("SAPISID"), target_ref.get("id")))
            if credentials.get("cookies", {}).get("SAPISID") != "fresh_sapisid":
                raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "Drive web session expired or revoked")
            return {"ok": True}

    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", Dst())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "pikpak", Source())

    payload = {
        "source": {"provider": "pikpak", "items": [{"id": "s1", "name": "video.mp4", "type": "file", "size": 7}]},
        "target": {
            "provider": "drive",
            "accountId": "acc_1",
            "account_id": "acc_1",
            "folder": {"id": "folder_on_acc_1", "path": "/MyFolder"},
            "credentials": {"account_id": "acc_1", "auth_mode": "web_session", "cookies": {"SAPISID": "expired_sapisid"}},
        },
        "options": {"transfer_strategy": "file_by_file", "cleanupAfterFinish": True},
    }
    job = JobState("test-same-acc-retry", payload)

    def confirm():
        for _ in range(1000):
            if job.status == "waiting_target_account":
                job.payload.setdefault("target", {}).update({
                    "provider": "drive",
                    "accountId": "acc_1",
                    "account_id": "acc_1",
                    "credentials": {"account_id": "acc_1", "auth_mode": "web_session", "cookies": {"SAPISID": "fresh_sapisid"}},
                })
                job.confirm_action = "retry_upload"
                job.confirm_event.set()
                return
            time.sleep(0.01)

    thread = threading.Thread(target=confirm)
    thread.start()
    asyncio.run(run_transfer(job))
    thread.join(timeout=2)

    assert job.status == "completed"
    assert job.error is None
    assert job.files_uploaded == 1
    assert attempts == [
        ("acc_1", "expired_sapisid", "folder_on_acc_1"),
        ("acc_1", "fresh_sapisid", "folder_on_acc_1"),
    ]


def test_links_provider_classifies_mega_and_popular_cloud_file_and_folder_links():
    provider = LinksProvider()
    assert provider._classify_link("https://mega.nz/folder/niBCEa5Q#imRPN1pOpqGumFo1IfuAmg") == "mega_folder"
    assert provider._classify_link("https://mega.nz/#F!niBCEa5Q!imRPN1pOpqGumFo1IfuAmg") == "mega_folder"
    assert provider._classify_link("https://mega.nz/file/abc12345#key12345") == "mega_file"
    assert provider._classify_link("https://mega.nz/#!abc12345!key12345") == "mega_file"
    assert provider._classify_link("https://mega.nz/folder/niBCEa5Q#imRPN1pOpqGumFo1IfuAmg/file/xyz987") == "mega_file"
    assert provider._classify_link("https://drive.google.com/drive/folders/1a2b3c4d5e") == "gdrive_folder"
    assert provider._classify_link("https://drive.google.com/file/d/1a2b3c4d5e/view") == "gdrive"
    assert provider._classify_link("https://pixeldrain.com/u/abc123") == "pixeldrain"
    assert provider._classify_link("https://pixeldrain.com/l/list123") == "pixeldrain_list"
    assert provider._classify_link("https://www.mediafire.com/folder/mf_folder_123/MyFolder") == "mediafire_folder"
    assert provider._classify_link("https://www.mediafire.com/file/mf_file_123/test.zip/file") == "mediafire"
    assert provider._classify_link("https://www.dropbox.com/scl/fo/abc123/folder?rlkey=xyz&dl=0") == "dropbox_folder"
    assert provider._classify_link("https://www.dropbox.com/scl/fi/abc123/video.mp4?rlkey=xyz&dl=0") == "dropbox"
    assert provider._classify_link("https://1drv.ms/u/s!Am123456") == "onedrive"
    assert provider._classify_link("https://gofile.io/d/abc123") == "gofile_page"

    assert provider.is_folder_link("https://mega.nz/folder/niBCEa5Q#imRPN1pOpqGumFo1IfuAmg") is True
    assert provider.is_folder_link("https://drive.google.com/drive/folders/1a2b3c4d5e") is True
    assert provider.is_folder_link("https://pixeldrain.com/l/list123") is True
    assert provider.is_folder_link("https://www.mediafire.com/folder/mf_folder_123") is True
    assert provider.is_folder_link("https://www.dropbox.com/scl/fo/abc123/folder") is True
    assert provider.is_folder_link("https://mega.nz/file/abc12345#key12345") is False


def test_links_provider_mega_folder_transfer_preserves_subfolders(tmp_path, monkeypatch):
    dirs = {"input": tmp_path / "input", "output": tmp_path / "output"}
    dirs["input"].mkdir()
    dirs["output"].mkdir()

    provider = LinksProvider()

    async def no_deps():
        return None

    async def fake_list_mega(url, proxy=None):
        assert "niBCEa5Q" in url
        return [
            {
                "id": "https://mega.nz/folder/niBCEa5Q#imRPN1pOpqGumFo1IfuAmg/file/node1",
                "path": "https://mega.nz/folder/niBCEa5Q#imRPN1pOpqGumFo1IfuAmg/file/node1",
                "url": "https://mega.nz/folder/niBCEa5Q#imRPN1pOpqGumFo1IfuAmg/file/node1",
                "name": "photo1.jpg",
                "type": "file",
                "size": 5,
                "provider": "links",
                "_relative_path": "Album.2026/photo1.jpg",
                "meta": {
                    "provider": "links",
                    "mega_folder_id": "niBCEa5Q",
                    "mega_node_id": "node1",
                    "mega_key_hex": "00" * 16,
                    "mega_iv_hex": "00" * 16,
                    "size": 5,
                },
            },
            {
                "id": "https://mega.nz/folder/niBCEa5Q#imRPN1pOpqGumFo1IfuAmg/file/node2",
                "path": "https://mega.nz/folder/niBCEa5Q#imRPN1pOpqGumFo1IfuAmg/file/node2",
                "url": "https://mega.nz/folder/niBCEa5Q#imRPN1pOpqGumFo1IfuAmg/file/node2",
                "name": "clip.mp4",
                "type": "file",
                "size": 6,
                "provider": "links",
                "_relative_path": "Album.2026/Videos/clip.mp4",
                "meta": {
                    "provider": "links",
                    "mega_folder_id": "niBCEa5Q",
                    "mega_node_id": "node2",
                    "mega_key_hex": "00" * 16,
                    "mega_iv_hex": "00" * 16,
                    "size": 6,
                },
            },
        ]

    async def fake_dl_mega_file(url, dest_dir, name, progress, file_ref=None, proxy=None):
        dest_dir.mkdir(parents=True, exist_ok=True)
        out = dest_dir / (name or "file.bin")
        out.write_bytes(b"hello" if "photo1" in out.name else b"world!")
        return [out]

    uploaded_rel_paths = []

    class FakeTarget:
        async def upload_folder(self, credentials, local_dir, target_ref, progress):
            for p in sorted(local_dir.rglob("*")):
                if p.is_file():
                    uploaded_rel_paths.append(p.relative_to(local_dir).as_posix())
                    progress.files_uploaded += 1
            return {"ok": True}

        async def upload_file(self, credentials, local_path, target_ref, progress):
            uploaded_rel_paths.append(target_ref.get("relative_path") or local_path.name)
            return {"ok": True}

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr(provider, "_list_mega_folder_nodes", fake_list_mega)
    monkeypatch.setattr(provider, "_download_mega_file", fake_dl_mega_file)
    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "links", provider)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", FakeTarget())

    # Even if passed with type="file", run_transfer auto-upgrades MEGA folder URLs to type="folder"
    payload = {
        "source": {
            "provider": "links",
            "items": [
                {
                    "id": "https://mega.nz/folder/niBCEa5Q#imRPN1pOpqGumFo1IfuAmg",
                    "name": "MEGA_Share",
                    "type": "file",
                }
            ],
        },
        "target": {"provider": "drive", "folder": {"id": "root", "path": "/"}},
        "options": {"transfer_strategy": "smart_folder", "cleanupAfterFinish": True},
    }
    job = JobState("test-mega-folder-smart", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    assert job.files_downloaded == 2
    assert job.files_uploaded == 2
    assert sorted(uploaded_rel_paths) == [
        "MEGA_Share/Album.2026/Videos/clip.mp4",
        "MEGA_Share/Album.2026/photo1.jpg",
    ]


def test_auto_skip_folder_transfer_checks_individual_child_files_and_downloads_only_missing(tmp_path, monkeypatch):
    dirs = {"input": tmp_path / "input", "output": tmp_path / "output"}
    dirs["input"].mkdir()
    dirs["output"].mkdir()

    downloaded_ids = []
    uploaded_rel_paths = []

    class FakeSource:
        async def list_files(self, credentials, path_or_id):
            if path_or_id == "/CourseFolder":
                return {
                    "items": [
                        {"id": "f1", "name": "lesson1.mp4", "type": "file", "size": 100},
                        {"id": "f2", "name": "lesson2.mp4", "type": "file", "size": 200},
                        {"id": "sub1", "name": "Bonus", "type": "folder", "is_folder": True},
                    ]
                }
            if path_or_id == "sub1":
                return {
                    "items": [
                        {"id": "f3", "name": "bonus1.mp4", "type": "file", "size": 150},
                        {"id": "f4", "name": "bonus2.mp4", "type": "file", "size": 250},
                    ]
                }
            return {"items": []}

        async def download_file(self, credentials, file_ref, dest_dir: Path, progress: JobState):
            downloaded_ids.append(file_ref["id"])
            dest_dir.mkdir(parents=True, exist_ok=True)
            out = dest_dir / file_ref["name"]
            out.write_bytes(b"video-bytes")
            return out

    class FakeTarget:
        async def list_files(self, credentials, path_or_id):
            # Target root already has CourseFolder, which already has lesson1.mp4 and Bonus/bonus1.mp4
            if path_or_id in ("/", "root"):
                return {
                    "items": [
                        {"id": "tgt_course", "name": "CourseFolder", "type": "folder", "is_folder": True},
                    ]
                }
            if path_or_id == "tgt_course":
                return {
                    "items": [
                        {"id": "t_f1", "name": "lesson1.mp4", "type": "file", "size": 100},
                        {"id": "tgt_bonus", "name": "Bonus", "type": "folder", "is_folder": True},
                    ]
                }
            if path_or_id == "tgt_bonus":
                return {
                    "items": [
                        {"id": "t_f3", "name": "bonus1.mp4", "type": "file", "size": 150},
                    ]
                }
            return {"items": []}

        async def upload_file(self, credentials, local_path: Path, target_ref, progress: JobState):
            uploaded_rel_paths.append(target_ref.get("relative_path") or local_path.name)
            return {"ok": True}

    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "terabox", FakeSource())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", FakeTarget())

    payload = {
        "source": {
            "provider": "terabox",
            "items": [
                {"id": "/CourseFolder", "path": "/CourseFolder", "name": "CourseFolder", "type": "folder", "is_folder": True}
            ],
        },
        "target": {"provider": "drive", "folder": {"id": "root", "path": "/"}},
        "options": {"transfer_strategy": "smart_folder", "auto_skip": True, "cleanupAfterFinish": True},
    }
    job = JobState("test-auto-skip-folder-partial", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    # lesson1.mp4 and bonus1.mp4 already exist at target -> skipped!
    # Only lesson2.mp4 (f2) and bonus2.mp4 (f4) are downloaded and uploaded!
    assert sorted(downloaded_ids) == ["f2", "f4"]
    assert job.files_skipped == 2
    assert job.files_downloaded == 2
    assert job.files_uploaded == 2
    assert sorted(uploaded_rel_paths) == [
        "CourseFolder/Bonus/bonus2.mp4",
        "CourseFolder/lesson2.mp4",
    ]


def test_auto_skip_folder_when_all_files_exist_completes_without_downloading(tmp_path, monkeypatch):
    dirs = {"input": tmp_path / "input", "output": tmp_path / "output"}
    dirs["input"].mkdir()
    dirs["output"].mkdir()

    downloaded_ids = []

    class FakeSource:
        async def list_files(self, credentials, path_or_id):
            return {
                "items": [
                    {"id": "f1", "name": "ep1.mp4", "type": "file", "size": 100},
                    {"id": "f2", "name": "ep2.mp4", "type": "file", "size": 200},
                ]
            }

        async def download_file(self, credentials, file_ref, dest_dir: Path, progress: JobState):
            downloaded_ids.append(file_ref["id"])
            raise AssertionError("Should not download when all files exist at target")

    class FakeTarget:
        async def list_files(self, credentials, path_or_id):
            if path_or_id in ("/", "target_dir_id"):
                return {
                    "items": [
                        {"id": "t1", "name": "ep1.mp4", "type": "file", "size": 100},
                        {"id": "t2", "name": "ep2.mp4", "type": "file", "size": 200},
                    ]
                }
            return {"items": []}

        async def upload_file(self, credentials, local_path: Path, target_ref, progress: JobState):
            raise AssertionError("Should not upload when all files exist at target")

    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "pikpak", FakeSource())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", FakeTarget())

    payload = {
        "source": {
            "provider": "pikpak",
            "items": [
                {"id": "src_folder_1", "name": "MySeries", "type": "folder", "is_folder": True}
            ],
        },
        "target": {"provider": "drive", "folder": {"id": "target_dir_id", "path": "/MySeries"}},
        "options": {"transfer_strategy": "file_by_file", "autoSkip": True, "cleanupAfterFinish": True},
    }
    job = JobState("test-auto-skip-all-exist", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    assert downloaded_ids == []
    assert job.files_downloaded == 0
    assert job.files_uploaded == 0
    assert job.files_skipped == 2
    assert len(job.completed_items) == 1


def test_duplicate_filenames_partial_skip_records_completed_and_failed_distinctly(monkeypatch, tmp_path):
    """When 3 items share the same name (e.g. index-v1-a1.mp4) and 1 succeeds while 2 fail,
    completed_items must have only the 1 succeeded item and failed_items must have the 2 failed items."""
    dirs = {
        "root": tmp_path / "job",
        "input": tmp_path / "job" / "input",
        "work": tmp_path / "job" / "work",
        "output": tmp_path / "job" / "output",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    class FakeSource:
        async def download_file(self, credentials, file_ref, local_dir: Path, progress: JobState):
            fid = file_ref.get("id")
            if fid in ("url_fail_1", "url_fail_2"):
                raise ProviderFailure("LINK_EXPIRED", "Link token expired")
            out = local_dir / "index-v1-a1.mp4"
            out.write_bytes(b"ok-stream-data")
            return out

    class FakeTarget:
        async def upload_file(self, credentials, local_path: Path, target_ref, progress: JobState):
            progress.files_uploaded += 1
            return {"ok": True}

        async def upload_folder(self, credentials, local_dir: Path, target_ref, progress: JobState):
            files = [p for p in local_dir.rglob("*") if p.is_file()]
            progress.files_uploaded += len(files)
            return {"ok": True, "uploaded": len(files)}

    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "links", FakeSource())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", FakeTarget())

    items = [
        {"id": "url_ok_1", "name": "index-v1-a1.mp4", "type": "file"},
        {"id": "url_fail_1", "name": "index-v1-a1.mp4", "type": "file"},
        {"id": "url_fail_2", "name": "index-v1-a1.mp4", "type": "file"},
    ]
    payload = {
        "source": {"provider": "links", "items": items},
        "target": {"provider": "drive", "folder": {"id": "root", "path": "/"}},
        "options": {"transfer_strategy": "file_by_file", "cleanupAfterFinish": False},
    }
    job = JobState("test-dup-names-skip", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    assert [e["id"] for e in job.completed_items] == ["url_ok_1"]
    assert sorted(e["id"] for e in job.failed_items) == ["url_fail_1", "url_fail_2"]
    assert transfer_job_mod._is_item_already_completed(job, payload["source"], items[0]) is True
    assert transfer_job_mod._is_item_already_completed(job, payload["source"], items[1]) is False
    assert transfer_job_mod._is_item_already_completed(job, payload["source"], items[2]) is False


def test_drive_web_resumable_upload_final_partial_chunk_reset_to_zero_recalculates_range(tmp_path, monkeypatch):
    """Regression test for Scotty HTTP 400 body/Content-Range mismatch when the final
    partial chunk (< CHUNK) hits 401/403 and _query_resumable_offset resets offset to 0."""
    from unittest.mock import MagicMock
    import pytest
    from src.providers import drive as drive_mod

    chunk_sz = drive_mod.CHUNK
    tail_sz = 524_288
    total_sz = chunk_sz + tail_sz

    part_file = tmp_path / "part_0008.ts"
    payload_bytes = (b"A" * chunk_sz) + (b"B" * tail_sz)
    part_file.write_bytes(payload_bytes)

    provider = drive_mod.DriveProvider()
    creds = {
        "account_id": "acc_1",
        "auth_mode": "web_session",
        "cookies": {"SID": "sid_1", "SAPISID": "sapisid_old"},
    }

    session_counter = 0
    put_calls = []

    async def fake_sleep(_delay):
        return None

    async def fake_web_request(c, method, url, **kwargs):
        nonlocal session_counter
        session_counter += 1
        resp = MagicMock()
        resp.status_code = 200
        resp.headers = {"Location": f"https://upload.example.com/session/{session_counter}"}
        return resp

    async def fake_refresh(c):
        c["cookies"]["SAPISID"] = "sapisid_refreshed"
        return True

    async def fake_query_offset(client, c, session_uri, size):
        # Resumable upload session expired/invalidated -> restart from byte 0
        return 0

    async def fake_send_request(client, method, url, *, headers=None, content=b"", **kwargs):
        hdrs = {k.lower(): v for k, v in (headers or {}).items()}
        c_range = hdrs.get("content-range", "")
        c_len = int(hdrs.get("content-length", "0"))
        put_calls.append((url, c_range, c_len, len(content), content[:1]))

        # Enforce Google Scotty's exact Content-Range validation!
        assert c_len == len(content)
        byte_spec, total_spec = c_range.replace("bytes ", "").split("/")
        start_b, end_b = (int(x) for x in byte_spec.split("-"))
        assert int(total_spec) == total_sz
        assert end_b - start_b + 1 == len(content), (
            f"Body length {len(content)} != Content-Range {c_range} ({end_b - start_b + 1})"
        )

        resp = MagicMock()
        resp.headers = {}
        resp.cookies = {}
        if url.endswith("/session/1") and start_b == 0:
            resp.status_code = 308
            resp.headers = {"Range": f"bytes=0-{chunk_sz - 1}"}
            return resp
        if url.endswith("/session/1") and start_b == chunk_sz:
            # Final partial chunk fails with 403 -> triggers refresh + reset to offset 0 on session/2
            resp.status_code = 403
            resp.text = "Forbidden"
            return resp
        if url.endswith("/session/2") and start_b == 0:
            resp.status_code = 308
            resp.headers = {"Range": f"bytes=0-{chunk_sz - 1}"}
            return resp
        if url.endswith("/session/2") and start_b == chunk_sz:
            resp.status_code = 200
            resp.json = lambda: {"id": "uploaded_part_id", "title": "part_0008.ts"}
            return resp
        raise AssertionError(f"Unexpected PUT call: {url} {c_range}")

    monkeypatch.setattr(drive_mod.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(provider, "_web_request", fake_web_request)
    monkeypatch.setattr(provider, "_refresh_web_session", fake_refresh)
    monkeypatch.setattr(provider, "_query_resumable_offset", fake_query_offset)
    monkeypatch.setattr(provider, "_send_request", fake_send_request)

    job = JobState("test-scotty-partial-chunk-reset", {})
    res = asyncio.run(provider._web_upload_resumable(creds, part_file, "parent_dir", "part_0008.ts", "video/mp2t", job))

    assert res == {"id": "uploaded_part_id", "name": "part_0008.ts"}
    assert put_calls == [
        ("https://upload.example.com/session/1", f"bytes 0-{chunk_sz - 1}/{total_sz}", chunk_sz, chunk_sz, b"A"),
        ("https://upload.example.com/session/1", f"bytes {chunk_sz}-{total_sz - 1}/{total_sz}", tail_sz, tail_sz, b"B"),
        ("https://upload.example.com/session/2", f"bytes 0-{chunk_sz - 1}/{total_sz}", chunk_sz, chunk_sz, b"A"),
        ("https://upload.example.com/session/2", f"bytes {chunk_sz}-{total_sz - 1}/{total_sz}", tail_sz, tail_sz, b"B"),
    ]


def test_drive_refresh_web_session_single_flight_coalesces_concurrent_workers(monkeypatch):
    from unittest.mock import MagicMock
    import pytest
    from src.providers import drive as drive_mod

    provider = drive_mod.DriveProvider()
    shared_creds = {
        "account_id": "acc_1",
        "auth_mode": "web_session",
        "cookies": {"SID": "sid_1", "SAPISID": "old_sapisid"},
    }
    network_calls = 0

    async def fake_send_request(client, method, url, **kwargs):
        nonlocal network_calls
        network_calls += 1
        await asyncio.sleep(0.03)
        resp = MagicMock()
        resp.status_code = 200
        resp.headers = {"set-cookie": "SAPISID=rotated_sapisid; Path=/; Secure"}
        resp.cookies = {"SAPISID": "rotated_sapisid"}
        return resp

    monkeypatch.setattr(provider, "_send_request", fake_send_request)

    async def run_all():
        return await asyncio.gather(*(provider._refresh_web_session(shared_creds) for _ in range(4)))

    results = asyncio.run(run_all())
    assert results == [True, True, True, True]
    # 1 single-flight refresh sequence issues 3 warmup/about requests total (instead of 4 * 3 = 12)
    assert network_calls == 3
    assert shared_creds["cookies"]["SAPISID"] == "rotated_sapisid"


def test_concurrent_multi_hls_backup_resume_web_session_expiry_recovers_once(tmp_path, monkeypatch):
    """When multiple HLS streams run in parallel under backup_resume and the Drive web_session
    expires mid-transfer (with staggered worker failures before and after retry_lock release),
    resending the web session once must recover ALL concurrent streams without re-entering
    waiting_target_account or losing in-place credentials references."""
    from unittest.mock import MagicMock
    import pytest
    from src.jobs import hls_backup_pipeline as hls_mod

    dirs = {
        "root": tmp_path / "job",
        "input": tmp_path / "job" / "input",
        "work": tmp_path / "job" / "work",
        "output": tmp_path / "job" / "output",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    shared_creds = {
        "account_id": "acc_1",
        "auth_mode": "web_session",
        "cookies": {"SID": "sid_1", "SAPISID": "expired_sapisid"},
    }
    orig_creds_id = id(shared_creds)

    async def fake_resolve_media_segments(client, url, headers=None):
        segs = [{"index": i, "duration": 2.0, "url": f"{url}/seg_{i}.ts"} for i in range(4)]
        return url, segs

    async def fake_download_single_segment(client, seg, dest_path, headers, sem, progress=None, max_retries=10, proxy=None):
        async with sem:
            await asyncio.sleep(0.01)
            # Simulate active downloaders updating job status concurrently while another worker waits for retry_upload
            if progress is not None:
                progress.set(status="running", step="downloading")
            dest_path.write_bytes(b"T" * 1024)
            return 1024

    async def fake_proc(*cmd, **kwargs):
        out_path = Path(cmd[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"MP4_FINAL_DATA")
        mock = MagicMock()
        mock.returncode = 0

        async def fake_comm():
            return b"", b""

        mock.communicate = fake_comm
        return mock

    class FakeLinksSource:
        pass

    stagger_gate = asyncio.Event()

    class FakeDriveTarget:
        def __init__(self):
            self.uploaded_final = []
            self.uploaded_parts = []
            self.expired_call_idx = 0

        async def list_files(self, credentials, folder_id):
            return {"items": []}

        async def upload_file(self, credentials, local_path: Path, target_ref, progress: JobState):
            assert id(credentials) == orig_creds_id
            rel = str(target_ref.get("relative_path") or local_path.name)
            sapisid = (credentials.get("cookies") or {}).get("SAPISID")
            if sapisid != "fresh_sapisid":
                self.expired_call_idx += 1
                idx = self.expired_call_idx
                if idx == 3:
                    # Staggered in-flight failure that finishes AFTER user already confirmed retry_upload!
                    # Simulates a concurrent worker finishing slow HTTP retries on the old session attempt.
                    await stagger_gate.wait()
                    await asyncio.sleep(0.05)
                raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "Drive web session expired or revoked")

            await asyncio.sleep(0.01)
            if rel.endswith(".ts"):
                self.uploaded_parts.append((rel, target_ref.get("id")))
            elif rel.endswith(".mp4"):
                self.uploaded_final.append((rel, target_ref.get("id")))
            return {"id": f"id_{local_path.name}", "name": local_path.name}

        async def delete_item(self, credentials, ref):
            return None

    fake_dst = FakeDriveTarget()
    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setattr(hls_mod, "resolve_media_segments", fake_resolve_media_segments)
    monkeypatch.setattr(hls_mod, "download_single_segment", fake_download_single_segment)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_proc)
    monkeypatch.setattr("shutil.which", lambda cmd: "/usr/bin/ffmpeg")
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "links", FakeLinksSource())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", fake_dst)

    items = [
        {"id": "https://cdn.example.com/v1/index.m3u8", "path": "https://cdn.example.com/v1/index.m3u8", "name": "stream_1.mp4", "type": "file"},
        {"id": "https://cdn.example.com/v2/index.m3u8", "path": "https://cdn.example.com/v2/index.m3u8", "name": "stream_2.mp4", "type": "file"},
        {"id": "https://cdn.example.com/v3/index.m3u8", "path": "https://cdn.example.com/v3/index.m3u8", "name": "stream_3.mp4", "type": "file"},
    ]
    payload = {
        "source": {"provider": "links", "items": items},
        "target": {
            "provider": "drive",
            "accountId": "acc_1",
            "account_id": "acc_1",
            "folder": {"id": "folder_target_1", "path": "/TargetFolder"},
            "credentials": shared_creds,
        },
        "options": {
            "transfer_strategy": "backup_resume",
            "download_concurrency": 3,
            "backup_chunk_segments": 2,
            "cleanupAfterFinish": True,
        },
    }
    job = JobState("test-multi-hls-web-session-retry", payload)
    confirm_count = 0
    saw_status_clobber = False

    async def monitor_and_confirm():
        nonlocal confirm_count, saw_status_clobber
        for _ in range(400):
            if getattr(job, "_waiting_for_account", False) and job.status != "waiting_target_account":
                saw_status_clobber = True
            if job.status == "waiting_target_account":
                # Hold briefly while concurrent downloaders call job.set(status="running")
                await asyncio.sleep(0.05)
                if job.status != "waiting_target_account":
                    saw_status_clobber = True
                confirm_count += 1
                transfer_job_mod.apply_retry_target_update(
                    job,
                    {
                        "provider": "drive",
                        "accountId": "acc_1",
                        "account_id": "acc_1",
                        "credentials": {
                            "account_id": "acc_1",
                            "auth_mode": "web_session",
                            "cookies": {"SID": "sid_1", "SAPISID": "fresh_sapisid"},
                        },
                    },
                )
                assert id(job.payload["target"]["credentials"]) == orig_creds_id
                job.confirm_action = "retry_upload"
                job.confirm_event.set()
                stagger_gate.set()
            if job.status in ("completed", "failed", "cancelled"):
                break
            await asyncio.sleep(0.01)

    async def run_both():
        await asyncio.gather(run_transfer(job), monitor_and_confirm())

    asyncio.run(run_both())

    assert saw_status_clobber is False
    assert confirm_count == 1
    assert shared_creds["cookies"]["SAPISID"] == "fresh_sapisid"
    assert job.status == "completed", job.error
    assert job.error is None
    assert job.files_uploaded == 3
    assert job.failed_items == []
    assert len(job.completed_items) == 3
    assert sorted(name for name, _ in fake_dst.uploaded_final) == ["stream_1.mp4", "stream_2.mp4", "stream_3.mp4"]
    assert all(fid == "folder_target_1" for _, fid in fake_dst.uploaded_final)


def test_drive_web_request_prevents_signin_cookie_poisoning_and_distinguishes_rate_limit_403(monkeypatch):
    """Verify DriveProvider:
    1) Never overwrites valid cookies from accounts.google.com/v3/signin redirects or Max-Age=0 headers.
    2) Attaches public DRIVE_WEB_API_KEY on clients6.google.com requests so SAPISIDHASH calls succeed.
    3) Raises UPLOAD_FAILED (retryable) instead of INVALID_PROVIDER_CREDENTIALS when a 403 occurs while
       _refresh_web_session confirms the Drive session is still alive.
    """
    from unittest.mock import MagicMock
    import pytest

    provider = DriveProvider()
    creds = {
        "auth_mode": "web_session",
        "access_token": "SAPISIDHASH",
        "cookies": {"SID": "live_sid", "SAPISID": "live_sapisid", "__Secure-1PSIDTS": "live_psidts"},
        "api_keys": {"clients6.google.com": "BOGUS_CAPTURED_V2BETA_KEY"},
    }

    # 1) Redirect to accounts.google.com/v3/signin/ and Max-Age=0 deletion must NOT poison cookies
    signin_resp = MagicMock()
    signin_resp.status_code = 302
    signin_resp.url = "https://drive.google.com/drive/my-drive"
    signin_resp.headers = {
        "location": "https://accounts.google.com/v3/signin/identifier",
        "set-cookie": "SID=poisoned; Path=/; Secure",
    }
    provider._update_cookies_from_response(creds, signin_resp)
    assert creds["cookies"]["SID"] == "live_sid"

    delete_resp = MagicMock()
    delete_resp.status_code = 200
    delete_resp.url = "https://drive.google.com/drive/my-drive"
    delete_resp.headers = {
        "set-cookie": "__Secure-1PSIDTS=deleted; Max-Age=0; Expires=Thu, 01 Jan 1970 00:00:00 GMT; Path=/",
    }
    provider._update_cookies_from_response(creds, delete_resp)
    assert creds["cookies"]["__Secure-1PSIDTS"] == "live_psidts"

    # 2) clients6.google.com receives DRIVE_WEB_API_KEY and transient 403 with healthy session -> UPLOAD_FAILED
    seen_params = []

    class FakeClient:
        async def post(self, url, **kwargs):
            seen_params.append(dict(kwargs.get("params") or {}))
            resp = MagicMock()
            resp.status_code = 403
            resp.url = url
            resp.headers = {}
            resp.text = '{"error":{"code":403,"message":"User rate limit exceeded","errors":[{"reason":"userRateLimitExceeded"}]}}'
            return resp

    async def healthy_refresh(_c):
        return True

    async def no_sleep(_d):
        return None

    monkeypatch.setattr(provider, "_client", lambda: FakeClient())
    monkeypatch.setattr(provider, "_refresh_web_session", healthy_refresh)
    monkeypatch.setattr(drive_mod.asyncio, "sleep", no_sleep)

    with pytest.raises(ProviderFailure) as exc_info:
        asyncio.run(provider._web_request(creds, "POST", f"{drive_mod.DRIVE_WEB_UPLOAD_API}/files", params={"uploadType": "resumable"}))

    assert exc_info.value.code == "UPLOAD_FAILED"
    assert seen_params[0].get("key") == drive_mod.DRIVE_WEB_API_KEY


def test_multi_hls_drive_web_caps_concurrent_uploads_and_recovers_transient_403(tmp_path, monkeypatch):
    """4 parallel HLS streams targeting Drive web_session must cap concurrent cloud uploads to <= 2
    and cleanly recover from transient UPLOAD_FAILED bursts without false credential prompts."""
    from unittest.mock import MagicMock
    import pytest
    from src.jobs import hls_backup_pipeline as hls_mod

    dirs = {
        "root": tmp_path / "job",
        "input": tmp_path / "job" / "input",
        "work": tmp_path / "job" / "work",
        "output": tmp_path / "job" / "output",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    async def fake_resolve_media_segments(client, url, headers=None):
        segs = [{"index": i, "duration": 2.0, "url": f"{url}/seg_{i}.ts"} for i in range(6)]
        return url, segs

    async def fake_download_single_segment(client, seg, dest_path, headers, sem, progress=None, max_retries=10, proxy=None):
        async with sem:
            await asyncio.sleep(0.004)
            dest_path.write_bytes(b"S" * 512)
            return 512

    async def fake_proc(*cmd, **kwargs):
        out_path = Path(cmd[-1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"MP4_OK")
        mock = MagicMock()
        mock.returncode = 0

        async def fake_comm():
            return b"", b""

        mock.communicate = fake_comm
        return mock

    class FakeLinksSource:
        pass

    class FakeDriveWebTarget:
        def __init__(self):
            self.active_part_uploads = 0
            self.max_active_part_uploads = 0
            self.transient_failures = 0
            self.uploaded_final = []

        async def list_files(self, credentials, folder_id):
            return {"items": []}

        async def upload_file(self, credentials, local_path: Path, target_ref, progress: JobState):
            rel = str(target_ref.get("relative_path") or local_path.name)
            is_manifest = rel.endswith("_resume_manifest.json")
            if not is_manifest:
                self.active_part_uploads += 1
                self.max_active_part_uploads = max(self.max_active_part_uploads, self.active_part_uploads)
            try:
                await asyncio.sleep(0.02)
                if rel.endswith(".ts") and self.transient_failures < 2:
                    self.transient_failures += 1
                    raise ProviderFailure("UPLOAD_FAILED", "Drive web request rejected (403): rateLimitExceeded", {"status": 403})
                if rel.endswith(".mp4"):
                    self.uploaded_final.append(rel)
                return {"id": f"id_{local_path.name}", "name": local_path.name}
            finally:
                if not is_manifest:
                    self.active_part_uploads -= 1

        async def delete_item(self, credentials, ref):
            return None

    fake_dst = FakeDriveWebTarget()
    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setattr(hls_mod, "resolve_media_segments", fake_resolve_media_segments)
    monkeypatch.setattr(hls_mod, "download_single_segment", fake_download_single_segment)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_proc)
    monkeypatch.setattr("shutil.which", lambda cmd: "/usr/bin/ffmpeg")
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "links", FakeLinksSource())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", fake_dst)

    items = [
        {"id": f"https://cdn.example.com/s{k}/index.m3u8", "path": f"https://cdn.example.com/s{k}/index.m3u8", "name": f"v{k}.mp4", "type": "file"}
        for k in range(1, 5)
    ]
    payload = {
        "source": {"provider": "links", "items": items},
        "target": {
            "provider": "drive",
            "accountId": "gd_web",
            "folder": {"id": "folder_1"},
            "credentials": {"account_id": "gd_web", "auth_mode": "web_session", "cookies": {"SAPISID": "ok"}},
        },
        "options": {
            "transfer_strategy": "backup_resume",
            "download_concurrency": 4,
            "backup_chunk_segments": 2,
            "cleanupAfterFinish": True,
        },
    }
    job = JobState("test-4stream-drive-web-cap", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed", job.error
    assert job.files_uploaded == 4
    assert sorted(fake_dst.uploaded_final) == ["v1.mp4", "v2.mp4", "v3.mp4", "v4.mp4"]
    assert 1 <= fake_dst.max_active_part_uploads <= 2


def test_mega_parallel_chunk_decrypt_rotates_multiple_509_and_disconnected_tor_circuits(tmp_path, monkeypatch):
    """Verify MEGA parallel chunk downloader slices /{start}-{end}, rotates across multiple 509/dropped Tor circuits,
    resumes mid-chunk on 16-byte AES-CTR boundaries without data corruption, and reuses fast circuits across files."""
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    from cryptography.hazmat.backends import default_backend
    import httpx
    import os
    import re as _re

    provider = LinksProvider()
    monkeypatch.setattr(LinksProvider, "_mega_direct_cooldown_until", 0.0)
    monkeypatch.setattr(LinksProvider, "_mega_direct_notice_ts", 0.0)

    # 5 MB + 37 tail bytes -> forces 3 parallel chunks (2MB, 2MB, ~1MB+37B) with unaligned final block
    plain_original = os.urandom(5 * 1024 * 1024 + 37)
    file_key = os.urandom(16)
    file_iv = os.urandom(8) + (b"\x00" * 8)

    enc = Cipher(algorithms.AES(file_key), modes.CTR(file_iv), backend=default_backend()).encryptor()
    ciphertext = enc.update(plain_original) + enc.finalize()

    daemons = [
        "socks5://127.0.0.1:9050",
        "socks5://127.0.0.1:9051",
        "socks5://127.0.0.1:9052",
        "socks5://127.0.0.1:9053",
    ]

    async def fake_tor_pool(progress=None):
        return daemons

    monkeypatch.setattr(provider, "_ensure_mega_tor_pool", fake_tor_pool)

    seen_requests: list[tuple[str | None, str]] = []
    circuit_counter = {"n": 0}
    bad_509_circuits: set[str] = set()
    drop_mid_circuits: set[str] = set()

    orig_acquire = provider._acquire_mega_circuit

    def tracking_acquire(d_list):
        px, _cli = orig_acquire(d_list)
        # First 2 newly minted circuits fail: #1 gets HTTP 509 (exhausted Tor exit), #2 drops stream mid-chunk!
        if px not in seen_circuits_minted:
            seen_circuits_minted.add(px)
            circuit_counter["n"] += 1
            if circuit_counter["n"] == 1:
                bad_509_circuits.add(px)
            elif circuit_counter["n"] == 2:
                drop_mid_circuits.add(px)
        return px, FakeClient(proxy=px)

    seen_circuits_minted: set[str] = set()

    class FakeStreamResp:
        def __init__(self, status_code: int, body: bytes = b"", drop_after: int | None = None):
            self.status_code = status_code
            self._body = body
            self._drop_after = drop_after
            self.headers = {"content-length": str(len(body)), "content-type": "application/octet-stream"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        async def aiter_bytes(self, chunk_size: int = 131072):
            pos = 0
            while pos < len(self._body):
                if self._drop_after is not None and pos >= self._drop_after:
                    raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
                # Yield odd-sized network reads (e.g. 50,003 bytes) to stress-test 16-byte block alignment!
                step = min(50003, len(self._body) - pos)
                yield self._body[pos : pos + step]
                pos += step

    class FakeClient:
        def __init__(self, proxy: str | None = None, **kwargs):
            self.proxy = proxy
            self.is_closed = False

        def stream(self, method: str, url: str, headers=None):
            seen_requests.append((self.proxy, url))
            # Direct IP (proxy=None) hits MEGA 509 bandwidth limit!
            if self.proxy is None:
                return FakeStreamResp(509)
            # First Tor exit IP ALSO hits 509 -> must rotate to a new Tor circuit instead of failing!
            if self.proxy in bad_509_circuits:
                return FakeStreamResp(509)
            m = _re.search(r"/(\d+)-(\d+)$", url)
            if m:
                s_idx, e_idx = int(m.group(1)), int(m.group(2))
                body_slice = ciphertext[s_idx : e_idx + 1]
            else:
                body_slice = ciphertext
            if self.proxy in drop_mid_circuits:
                drop_mid_circuits.discard(self.proxy)
                return FakeStreamResp(200, body_slice, drop_after=150009)
            return FakeStreamResp(200, body_slice)

        async def aclose(self):
            self.is_closed = True

    monkeypatch.setattr(provider, "_acquire_mega_circuit", tracking_acquire)
    monkeypatch.setattr("src.providers.base.shared_client", lambda key, **kw: FakeClient(proxy=None))

    async def _run():
        job = JobState("test-mega-turbo", {})
        out1 = tmp_path / "video_1.mp4"
        res1 = await provider._download_mega_stream_decrypt(
            "https://gfs270n123.userstorage.mega.co.nz/dl/ticket_abc",
            out1,
            file_key,
            file_iv,
            len(plain_original),
            job,
        )
        assert res1 == out1
        assert out1.read_bytes() == plain_original

        # Second file should remember Direct IP cooldown (zero new proxy=None 509 hits) and reuse fast circuits!
        direct_hits_before = sum(1 for px, _ in seen_requests if px is None)
        out2 = tmp_path / "video_2.mp4"
        res2 = await provider._download_mega_stream_decrypt(
            "https://gfs270n123.userstorage.mega.co.nz/dl/ticket_def",
            out2,
            file_key,
            file_iv,
            len(plain_original),
            job,
        )
        direct_hits_after = sum(1 for px, _ in seen_requests if px is None)
        assert res2 == out2
        assert out2.read_bytes() == plain_original
        assert direct_hits_after == direct_hits_before
        assert job.bytes_done == len(plain_original) * 2

    asyncio.run(_run())

    # Verify multi-port Tor daemon distribution (ports 9050..9053 used)
    used_ports = {
        _re.search(r":(905\d)$", px).group(1)
        for px, _ in seen_requests
        if px and _re.search(r":(905\d)$", px)
    }
    assert len(used_ports) >= 2


def test_mega_stream_decrypt_refreshes_expired_dl_url_on_repeated_403(tmp_path, monkeypatch):
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
    from cryptography.hazmat.backends import default_backend
    import os

    provider = LinksProvider()
    monkeypatch.setattr(LinksProvider, "_mega_direct_cooldown_until", 0.0)

    plain = os.urandom(256 * 1024 + 11)
    key = os.urandom(16)
    iv = os.urandom(8) + (b"\x00" * 8)
    enc = Cipher(algorithms.AES(key), modes.CTR(iv), backend=default_backend()).encryptor()
    ciphertext = enc.update(plain) + enc.finalize()

    async def fake_tor_pool(progress=None):
        return ["socks5://127.0.0.1:9050"]

    monkeypatch.setattr(provider, "_ensure_mega_tor_pool", fake_tor_pool)

    class FakeResp:
        def __init__(self, code: int, data: bytes = b""):
            self.status_code = code
            self._data = data
            self.headers = {"content-length": str(len(data)), "content-type": "application/octet-stream"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

        async def aiter_bytes(self, sz=131072):
            yield self._data

    class FakeCli:
        is_closed = False

        def stream(self, method, url, headers=None):
            if "expired_ticket" in url:
                return FakeResp(403)
            return FakeResp(200, ciphertext)

        async def aclose(self):
            self.is_closed = True

    monkeypatch.setattr(provider, "_acquire_mega_circuit", lambda d: ("socks5://vb_ok:pass@127.0.0.1:9050", FakeCli()))
    monkeypatch.setattr("src.providers.base.shared_client", lambda k, **kw: FakeCli())

    refreshes = []

    async def fake_refresh(px_hint=None):
        refreshes.append(px_hint)
        return "https://gfs270n123.userstorage.mega.co.nz/dl/fresh_ticket"

    async def _run():
        job = JobState("test-mega-403-refresh", {})
        out = tmp_path / "renewed.mp4"
        res = await provider._download_mega_stream_decrypt(
            "https://gfs270n123.userstorage.mega.co.nz/dl/expired_ticket",
            out,
            key,
            iv,
            len(plain),
            job,
            refresh_url=fake_refresh,
        )
        assert res == out
        assert out.read_bytes() == plain
        assert len(refreshes) == 1

    asyncio.run(_run())


def test_gdrive_folder_link_file_by_file_resolves_real_folder_name_and_auto_skips_existing(tmp_path, monkeypatch):
    """Verify Google Drive folder links in file_by_file mode:
    1) Resolve real folder name ('CNNs') instead of 'GDrive_Folder_1ytmMWpxqqrE',
    2) Expand nested subfolders via LinksProvider.list_files instead of blocking on gdown.download_folder,
    3) Retry transient target list_files errors without caching empty sets, and check all duplicate-named target folders.
    """
    import unicodedata
    from src.providers.links import LinksProvider

    dirs = {"input": tmp_path / "input", "work": tmp_path / "work", "output": tmp_path / "output"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    links_prov = LinksProvider()
    monkeypatch.setattr(LinksProvider, "_ensure_deps", classmethod(lambda cls: asyncio.sleep(0)))

    root_url = "https://drive.google.com/drive/folders/1ytmMWpxqqrE6RNZU2yihH3eP6oEltdgR"
    part1_url = "https://drive.google.com/drive/folders/1nAJiIxEdv72pdgyuxVuYWjQTgvqGT54u"
    part2_url = "https://drive.google.com/drive/folders/1wneH517mOVnUbBqqnA0ziIcdQygVLe4m"

    async def fake_resolve_title(folder_id: str, resourcekey: str = "") -> str:
        if folder_id == "1ytmMWpxqqrE6RNZU2yihH3eP6oEltdgR":
            return "CNNs"
        return ""

    async def fake_list_gdrive(url: str, credentials=None):
        if "1ytmMWpxqqrE6RNZU2yihH3eP6oEltdgR" in url:
            return "CNNs", [
                {"id": part1_url, "path": part1_url, "url": part1_url, "name": "part1", "type": "folder", "is_folder": True, "provider": "links"},
                {"id": part2_url, "path": part2_url, "url": part2_url, "name": "part2", "type": "folder", "is_folder": True, "provider": "links"},
            ]
        if "1nAJiIxEdv72pdgyuxVuYWjQTgvqGT54u" in url:
            return "part1", [
                {
                    "id": "https://drive.google.com/uc?id=file_slide_1&export=download",
                    "path": "https://drive.google.com/uc?id=file_slide_1&export=download",
                    "url": "https://drive.google.com/uc?id=file_slide_1&export=download",
                    "name": "1.[Slide_v3]-From_MLP_to_CNN.pdf",
                    "type": "file",
                    "size": 10_201_005,
                    "provider": "links",
                },
                {
                    "id": "https://drive.google.com/uc?id=file_rec_1&export=download",
                    "path": "https://drive.google.com/uc?id=file_rec_1&export=download",
                    "url": "https://drive.google.com/uc?id=file_rec_1&export=download",
                    "name": "GMT20251210_Recording.mp4",
                    "type": "file",
                    "size": 21,
                    "provider": "links",
                },
            ]
        if "1wneH517mOVnUbBqqnA0ziIcdQygVLe4m" in url:
            return "part2", [
                {
                    "id": "https://drive.google.com/uc?id=file_vn_doc&export=download",
                    "path": "https://drive.google.com/uc?id=file_vn_doc&export=download",
                    "url": "https://drive.google.com/uc?id=file_vn_doc&export=download",
                    "name": unicodedata.normalize("NFC", "Bài giảng 02.pdf"),
                    "type": "file",
                    "size": 4_194_304,
                    "provider": "links",
                },
                {
                    "id": "https://drive.google.com/uc?id=file_new_2&export=download",
                    "path": "https://drive.google.com/uc?id=file_new_2&export=download",
                    "url": "https://drive.google.com/uc?id=file_new_2&export=download",
                    "name": "Lab02_Solution.ipynb",
                    "type": "file",
                    "size": 21,
                    "provider": "links",
                },
            ]
        return "", []

    downloaded_urls = []

    async def fake_dl_gdrive(url: str, dest_dir: Path, name: str | None, progress: JobState):
        downloaded_urls.append(url)
        dest_dir.mkdir(parents=True, exist_ok=True)
        out = dest_dir / (name or "file.bin")
        out.write_bytes(b"gdrive-stream-content")
        progress.add_bytes(21, 21, "download", out.name)
        return [out]

    async def fail_if_gdown_folder(*args, **kwargs):
        raise AssertionError("Should use file_by_file pipeline instead of gdown.download_folder")

    monkeypatch.setattr(links_prov, "_resolve_gdrive_folder_title", fake_resolve_title)
    monkeypatch.setattr(links_prov, "_list_gdrive_folder_items", fake_list_gdrive)
    monkeypatch.setattr(links_prov, "_download_gdrive", fake_dl_gdrive)
    monkeypatch.setattr(links_prov, "_download_gdrive_folder", fail_if_gdown_folder)

    uploaded_rel_paths = []
    list_attempts_root = 0

    class FakeDriveTarget:
        async def list_files(self, credentials, path_or_id):
            nonlocal list_attempts_root
            if path_or_id in ("/", "root", "dest_root_id"):
                list_attempts_root += 1
                if list_attempts_root == 1:
                    # Simulate transient glitch on first check: must retry instead of caching empty!
                    raise RuntimeError("Transient 503 backendError")
                # Simulate two duplicate 'CNNs' folders on Drive where existing files live in the first one
                return {
                    "items": [
                        {"id": "cnns_dup_full", "name": "CNNs", "type": "folder", "is_folder": True},
                        {"id": "cnns_dup_empty", "name": "CNNs", "type": "folder", "is_folder": True},
                    ]
                }
            if path_or_id == "cnns_dup_empty":
                return {"items": []}
            if path_or_id == "cnns_dup_full":
                return {
                    "items": [
                        {"id": "p1_id", "name": "part1", "type": "folder", "is_folder": True},
                        {"id": "p2_id", "name": "part2", "type": "folder", "is_folder": True},
                    ]
                }
            if path_or_id == "p1_id":
                return {
                    "items": [
                        {"id": "existing_1", "name": "1.[Slide_v3]-From_MLP_to_CNN.pdf", "type": "file", "size": 10_201_005},
                    ]
                }
            if path_or_id == "p2_id":
                # Simulate NFD decomposed Vietnamese filename on target Drive
                return {
                    "items": [
                        {"id": "existing_vn", "name": unicodedata.normalize("NFD", "Bài giảng 02.pdf"), "type": "file", "size": 4_194_304},
                    ]
                }
            return {"items": []}

        async def upload_file(self, credentials, local_path: Path, target_ref, progress: JobState):
            uploaded_rel_paths.append(target_ref.get("relative_path") or local_path.name)
            return {"ok": True}

    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "links", links_prov)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", FakeDriveTarget())

    payload = {
        "source": {
            "provider": "links",
            "items": [
                {
                    "id": root_url,
                    "path": root_url,
                    "name": "GDrive_Folder_1ytmMWpxqqrE",
                    "type": "folder",
                    "is_folder": True,
                    "provider": "links",
                }
            ],
        },
        "target": {"provider": "drive", "accountId": "gd_1c7267ccb27018f8", "folder": {"id": "dest_root_id", "path": "/Courses"}},
        "options": {"transfer_strategy": "file_by_file", "auto_skip": True, "cleanupAfterFinish": True},
    }
    job = JobState("test-gdrive-folder-cnns", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    assert payload["source"]["items"][0]["name"] == "CNNs"
    assert job.files_skipped == 2
    assert job.files_downloaded == 2
    assert job.files_uploaded == 2
    assert sorted(uploaded_rel_paths) == [
        "CNNs/part1/GMT20251210_Recording.mp4",
        "CNNs/part2/Lab02_Solution.ipynb",
    ]
    assert any("CNNs" in line for line in job.logs)
    assert any("File-by-File" in line for line in job.logs)


def test_auto_skip_pre_upload_prevents_duplicates_on_resolved_names_and_duplicate_links(tmp_path, monkeypatch):
    """When single links only reveal their real filename during download (e.g. MediaFire_abc -> slide1.pdf)
    or when two links download to the same filename, pre-upload Auto-Skip + record_uploaded must prevent duplicates."""
    dirs = {"input": tmp_path / "input", "work": tmp_path / "work", "output": tmp_path / "output"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    class FakeLinksSource:
        async def download_file(self, credentials, file_ref, dest_dir: Path, progress: JobState):
            dest_dir.mkdir(parents=True, exist_ok=True)
            uid = file_ref["id"]
            real_name = "already_there.pdf" if uid == "u_existing" else "brand_new.mp4"
            file_ref["name"] = real_name
            out = dest_dir / real_name
            out.write_bytes(b"payload")
            return out

    uploaded_files = []

    class FakeDriveTarget:
        async def list_files(self, credentials, path_or_id):
            return {
                "items": [
                    {"id": "drv_1", "name": "already_there.pdf", "type": "file", "size": 7},
                ]
            }

        async def upload_file(self, credentials, local_path: Path, target_ref, progress: JobState):
            uploaded_files.append(target_ref.get("relative_path") or local_path.name)
            return {"ok": True}

    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "links", FakeLinksSource())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", FakeDriveTarget())

    payload = {
        "source": {
            "provider": "links",
            "items": [
                {"id": "u_existing", "name": "MediaFire_111", "type": "file"},
                {"id": "u_new_1", "name": "MediaFire_222", "type": "file"},
                {"id": "u_new_2_dup", "name": "MediaFire_333", "type": "file"},
            ],
        },
        "target": {"provider": "drive", "folder": {"id": "dest_id", "path": "/Dest"}},
        "options": {"transfer_strategy": "file_by_file", "auto_skip": True, "download_concurrency": 1, "upload_concurrency": 1},
    }
    job = JobState("test-pre-upload-autoskip", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    # 'already_there.pdf' skipped pre-upload; 'brand_new.mp4' uploaded once, second duplicate skipped pre-upload!
    assert uploaded_files == ["brand_new.mp4"]
    assert job.files_uploaded == 1
    assert job.files_skipped >= 2


def test_links_provider_telegram_download_writes_temp_kv_and_cleans_up(tmp_path, monkeypatch):
    from src.providers.links import LinksProvider
    from src.security import redact

    provider = LinksProvider()
    assert provider._classify_link("https://t.me/c/3105153632/102") == "telegram"
    assert provider._classify_link("https://telegra.ph/Sample-01-01") == "direct"

    seen_cmd = []
    seen_kv = {}

    async def fake_ensure_tdl(progress=None):
        return "/usr/local/bin/tdl"

    async def no_deps():
        return None

    class FakeProc:
        def __init__(self, args):
            self.args = args
            self.returncode = 0
            self.stdout = self._FakeStdout()
            # Inspect storage KV file while running
            storage_arg = args[args.index("--storage") + 1]
            kv_file = Path(storage_arg.split("path=", 1)[1])
            seen_kv["exists_during_run"] = kv_file.exists()
            seen_kv["content"] = json.loads(kv_file.read_text(encoding="utf-8"))
            seen_kv["kv_path"] = kv_file
            # Create downloaded file in stage dir
            dl_dir = Path(args[args.index("-d") + 1])
            (dl_dir / "demo_clip.mp4").write_bytes(b"telegram-video-bytes")

        class _FakeStdout:
            def __init__(self):
                self._chunks = [
                    b"All files will be downloaded to '/tmp/dl' dir\n",
                    b"sweetrabbit(3287969807):2 -> ~ ...  50.0% [####....] [10.00 MB in 2.0s; ~ETA: 2s; 5.00 MB/s]\r",
                    b"sweetrabbit(3287969807):2 -> ~ ... done!\n",
                    b"",
                ]

            async def read(self, n=-1):
                return self._chunks.pop(0) if self._chunks else b""

        async def wait(self):
            return 0

    async def fake_exec(*args, **kwargs):
        seen_cmd.extend(args)
        return FakeProc(list(args))

    monkeypatch.setattr(provider, "_ensure_deps", no_deps)
    monkeypatch.setattr(provider, "_ensure_tdl_binary", fake_ensure_tdl)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    creds = {
        "provider": "telegram",
        "namespace": "colab",
        "kv_file": {
            "colab": {"app": "YnVpbHRpbg==", "session": "eyJhdXRoX2tleSI6InNlY3JldCJ9"}
        },
    }
    file_ref = {
        "id": "https://t.me/c/3287969807/2",
        "name": "tg_3287969807_2",
        "type": "telegram",
        "size": 0,
    }
    job = JobState("tg-dl", {})
    out = asyncio.run(provider.download_file(creds, file_ref, tmp_path, job))

    assert out.exists() and out.name == "demo_clip.mp4"
    assert file_ref["name"] == "demo_clip.mp4"
    assert out.read_bytes() == b"telegram-video-bytes"
    assert not any("[tdl] 50.0% - 10.00 MB" in line for line in job.logs)
    assert job.progress.download >= 50.0
    assert job.speed > 0
    assert "-n" in seen_cmd and seen_cmd[seen_cmd.index("-n") + 1] == "colab"
    # Single large/unknown file auto-selects threads=3, pool=8
    assert seen_cmd[seen_cmd.index("--threads") + 1] == "3"
    assert seen_cmd[seen_cmd.index("--pool") + 1] == "8"

    # Multi-item batch with parallel_download auto-selects threads=1, pool=4 even when UI default download_threads=32
    seen_cmd.clear()
    batch_payload = {
        "source": {"provider": "links", "items": [file_ref, {**file_ref, "id": "https://t.me/c/3287969807/3"}]},
        "options": {"parallel_download": True, "download_concurrency": 4, "download_threads": 32},
    }
    batch_job = JobState("tg-dl-batch", batch_payload)
    batch_job.files_to_download = 2
    out_batch = asyncio.run(provider.download_file(creds, dict(file_ref), tmp_path / "batch", batch_job))
    assert out_batch.exists()
    assert seen_cmd[seen_cmd.index("--threads") + 1] == "1"
    assert seen_cmd[seen_cmd.index("--pool") + 1] == "4"
    assert seen_kv["exists_during_run"] is True
    assert seen_kv["content"]["colab"]["session"] == "eyJhdXRoX2tleSI6InNlY3JldCJ9"
    # Temp KV storage directory must be deleted immediately after download
    assert not seen_kv["kv_path"].exists()
    assert not seen_kv["kv_path"].parent.exists()

    # Security redaction masks Telegram session keys
    redacted = redact({"kv_file": {"colab": {"session": "secret"}}, "auth_key": "deadbeef"})
    assert redacted["kv_file"] == "***"
    assert redacted["auth_key"] == "***"


def test_telegram_gotd_session_parse_and_url_formats():
    import base64
    import json
    from src.providers.links import LinksProvider

    assert LinksProvider._parse_telegram_url("https://t.me/c/3287969807/2") == ("channel_id", 3287969807, 2)
    assert LinksProvider._parse_telegram_url("https://t.me/c/3287969807/12/45?single") == ("channel_id", 3287969807, 45)
    assert LinksProvider._parse_telegram_url("https://t.me/publicchan/99") == ("username", "publicchan", 99)

    fake_key = bytes(range(256))
    gotd_payload = {
        "Version": 1,
        "Data": {
            "DC": 5,
            "Addr": "",
            "AuthKey": base64.b64encode(fake_key).decode("ascii"),
            "Config": {
                "DCOptions": [
                    {"ID": 5, "IPAddress": "2001:b28:f23f:f005::a", "Port": 443, "Ipv6": True, "MediaOnly": False},
                    {"ID": 5, "IPAddress": "91.108.56.199", "Port": 443, "Ipv6": False, "MediaOnly": True},
                    {"ID": 5, "IPAddress": "91.108.56.166", "Port": 443, "Ipv6": False, "MediaOnly": False},
                ]
            },
        },
    }
    kv_ns = {
        "app": base64.b64encode(b"desktop").decode("ascii"),
        "session": base64.b64encode(json.dumps(gotd_payload).encode("utf-8")).decode("ascii"),
    }
    parsed = LinksProvider._parse_tdl_gotd_session(kv_ns)
    assert parsed["app_id"] == 2040
    assert parsed["dc_id"] == 5
    assert parsed["dc_ip"] == "91.108.56.166"
    assert parsed["dc_port"] == 443
    assert parsed["auth_key"] == fake_key


def test_telegram_tdl_failure_falls_back_to_telethon_part_resume(monkeypatch, tmp_path):
    import base64
    import hashlib
    import json
    import sys
    import types
    from src.providers.links import LinksProvider
    from src.providers.base import ProviderFailure
    from src.jobs.progress import JobState

    provider = LinksProvider()
    monkeypatch.setattr(provider, "_ensure_deps", lambda: asyncio.sleep(0))

    async def fake_ensure_tdl(progress=None):
        return "/usr/local/bin/tdl"

    async def fake_ensure_telethon(progress=None):
        return None

    class FailingProc:
        returncode = 1
        stdout = None

        async def wait(self):
            return 1

    async def fail_tdl_exec(*args, **kwargs):
        return FailingProc()

    monkeypatch.setattr(provider, "_ensure_tdl_binary", fake_ensure_tdl)
    monkeypatch.setattr(provider, "_ensure_telethon", fake_ensure_telethon)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fail_tdl_exec)
    monkeypatch.setattr(shutil, "which", lambda cmd: None if cmd == "ffprobe" else shutil.which(cmd))

    full_payload = (b"A" * 4096) + (b"B" * 4096) + (b"C" * 1024)
    total_len = len(full_payload)

    # Pre-seed an unaligned 4500-byte .part file to verify 4096-byte resume alignment & zero wasted bytes
    url = "https://t.me/c/3287969807/2"
    target_name = "sweetrabbit.mp4"
    dest_dir = tmp_path / "dl"
    dest_dir.mkdir(parents=True, exist_ok=True)
    part_hash = hashlib.sha1(f"{url}:{target_name}".encode("utf-8")).hexdigest()[:12]
    part_file = dest_dir / f".tg_part_{part_hash}.part"
    part_file.write_bytes(full_payload[:4096] + b"GARBAGE_TAIL")

    seen_offsets = []

    class FakeFloodWaitError(Exception):
        def __init__(self, seconds):
            self.seconds = seconds

    class FakeAuthKey:
        def __init__(self, data):
            self.key = data

    class FakeMemorySession:
        def __init__(self):
            self.dc = None
            self.auth_key = None

        def set_dc(self, dc_id, ip, port):
            self.dc = (dc_id, ip, port)

    class FakePeerChannel:
        def __init__(self, cid):
            self.channel_id = cid

    class FakeTelegramClient:
        def __init__(self, session, api_id, api_hash, **kwargs):
            self.session = session
            self.api_id = api_id
            self.flood_raises_left = 1

        async def connect(self):
            return None

        async def disconnect(self):
            return None

        async def is_user_authorized(self):
            return True

        async def get_input_entity(self, target):
            return target

        async def get_messages(self, entity, ids=None):
            return types.SimpleNamespace(
                id=ids,
                media=object(),
                file=types.SimpleNamespace(name=target_name, size=total_len, ext=".mp4"),
            )

        async def iter_download(self, media, offset=0, request_size=524288):
            seen_offsets.append(offset)
            if self.flood_raises_left > 0 and offset == 4096:
                self.flood_raises_left -= 1
                yield full_payload[4096:8192]
                raise FakeFloodWaitError(0)
            yield full_payload[offset:]

    fake_telethon = types.ModuleType("telethon")
    fake_telethon.TelegramClient = FakeTelegramClient
    fake_errors = types.ModuleType("telethon.errors")
    fake_errors.FloodWaitError = FakeFloodWaitError
    fake_errors.AuthKeyUnregisteredError = type("AuthKeyUnregisteredError", (Exception,), {})
    fake_errors.SessionRevokedError = type("SessionRevokedError", (Exception,), {})
    fake_errors.UnauthorizedError = type("UnauthorizedError", (Exception,), {})
    fake_errors.TimeoutError = type("TimeoutError", (Exception,), {})
    fake_crypto = types.ModuleType("telethon.crypto")
    fake_crypto.AuthKey = FakeAuthKey
    fake_sessions = types.ModuleType("telethon.sessions")
    fake_sessions.MemorySession = FakeMemorySession
    fake_tl = types.ModuleType("telethon.tl")
    fake_tl_types = types.ModuleType("telethon.tl.types")
    fake_tl_types.PeerChannel = FakePeerChannel
    fake_telethon.errors = fake_errors

    monkeypatch.setitem(sys.modules, "telethon", fake_telethon)
    monkeypatch.setitem(sys.modules, "telethon.errors", fake_errors)
    monkeypatch.setitem(sys.modules, "telethon.crypto", fake_crypto)
    monkeypatch.setitem(sys.modules, "telethon.sessions", fake_sessions)
    monkeypatch.setitem(sys.modules, "telethon.tl", fake_tl)
    monkeypatch.setitem(sys.modules, "telethon.tl.types", fake_tl_types)

    fake_key = b"K" * 256
    gotd_payload = {"Version": 1, "Data": {"DC": 5, "AuthKey": base64.b64encode(fake_key).decode("ascii")}}
    creds = {
        "provider": "telegram",
        "namespace": "colab",
        "kv_file": {
            "colab": {
                "app": base64.b64encode(b"desktop").decode("ascii"),
                "session": base64.b64encode(json.dumps(gotd_payload).encode("utf-8")).decode("ascii"),
            }
        },
    }
    file_ref = {"id": url, "name": "tg_3287969807_2", "type": "telegram", "size": total_len}
    job = JobState("tg-fallback", {"options": {"telegram_engine": "tdl"}})

    out = asyncio.run(provider.download_file(creds, file_ref, dest_dir, job))
    assert out.exists() and out.name == target_name
    assert out.read_bytes() == full_payload
    assert not part_file.exists()
    assert seen_offsets == [4096, 8192]
    assert any("Switching to Telethon byte-resume engine" in line for line in job.logs)
    assert any("FloodWait" in line for line in job.logs)

    # Integrity guard rejects size mismatch
    bad_file = tmp_path / "bad.mp4"
    bad_file.write_bytes(b"123")
    err_raised = False
    try:
        asyncio.run(provider._verify_downloaded_media_integrity(bad_file, expected_size=10))
    except ProviderFailure:
        err_raised = True
    assert err_raised


def test_telegram_telethon_rpc_timeout_recovery_and_tail_probe(monkeypatch, tmp_path):
    import base64
    import json
    import sys
    import types
    from src.providers.links import LinksProvider
    from src.providers.base import ProviderFailure
    from src.jobs.progress import JobState

    provider = LinksProvider()
    monkeypatch.setattr(provider, "_ensure_telethon", lambda progress=None: asyncio.sleep(0))

    async def fast_sleep(_sec):
        return None

    monkeypatch.setattr(asyncio, "sleep", fast_sleep)

    full_payload = (b"X" * 8192) + (b"Y" * 1024)
    seen_calls = []
    mode_state = {"fail_mode": "transient"}

    class FakeAuthKey:
        def __init__(self, data):
            self.key = data

    class FakeMemorySession:
        def set_dc(self, dc_id, ip, port):
            pass

    class FakePeerChannel:
        def __init__(self, cid):
            self.channel_id = cid

    class FakeClient:
        def __init__(self, *args, **kwargs):
            self.fail_left = 2

        async def connect(self):
            return None

        async def disconnect(self):
            return None

        async def is_user_authorized(self):
            return True

        async def get_input_entity(self, target):
            return target

        async def get_messages(self, entity, ids=None):
            sz = (2 * 1024 * 1024) if mode_state["fail_mode"] == "dead_tail" else len(full_payload)
            return types.SimpleNamespace(
                id=ids,
                media=object(),
                file=types.SimpleNamespace(name="clip.mp4", size=sz, ext=".mp4"),
            )

        async def iter_download(self, media, offset=0, limit=None, request_size=524288):
            seen_calls.append((offset, request_size))
            if mode_state["fail_mode"] == "dead_tail":
                raise ValueError("Request was unsuccessful 6 time(s)")
            if self.fail_left > 0 and offset == 4096:
                self.fail_left -= 1
                raise ValueError("Request was unsuccessful 6 time(s)")
            if offset == 0:
                yield full_payload[:4096]
                return
            yield full_payload[offset:]

    fake_telethon = types.ModuleType("telethon")
    fake_telethon.TelegramClient = FakeClient
    fake_errors = types.ModuleType("telethon.errors")
    fake_errors.FloodWaitError = type("FloodWaitError", (Exception,), {})
    fake_errors.AuthKeyUnregisteredError = type("AuthKeyUnregisteredError", (Exception,), {})
    fake_errors.SessionRevokedError = type("SessionRevokedError", (Exception,), {})
    fake_errors.UnauthorizedError = type("UnauthorizedError", (Exception,), {})
    fake_errors.TimeoutError = type("TimeoutError", (Exception,), {})
    fake_crypto = types.ModuleType("telethon.crypto")
    fake_crypto.AuthKey = FakeAuthKey
    fake_sessions = types.ModuleType("telethon.sessions")
    fake_sessions.MemorySession = FakeMemorySession
    fake_tl = types.ModuleType("telethon.tl")
    fake_tl_types = types.ModuleType("telethon.tl.types")
    fake_tl_types.PeerChannel = FakePeerChannel
    fake_telethon.errors = fake_errors

    monkeypatch.setitem(sys.modules, "telethon", fake_telethon)
    monkeypatch.setitem(sys.modules, "telethon.errors", fake_errors)
    monkeypatch.setitem(sys.modules, "telethon.crypto", fake_crypto)
    monkeypatch.setitem(sys.modules, "telethon.sessions", fake_sessions)
    monkeypatch.setitem(sys.modules, "telethon.tl", fake_tl)
    monkeypatch.setitem(sys.modules, "telethon.tl.types", fake_tl_types)

    fake_key = b"K" * 256
    gotd_payload = {"Version": 1, "Data": {"DC": 5, "AuthKey": base64.b64encode(fake_key).decode("ascii")}}
    creds = {
        "provider": "telegram",
        "namespace": "colab",
        "kv_file": {"colab": {"app": base64.b64encode(b"desktop").decode("ascii"), "session": base64.b64encode(json.dumps(gotd_payload).encode("utf-8")).decode("ascii")}},
    }

    job1 = JobState("tg-rpc-recover", {})
    out = asyncio.run(
        provider._download_telegram_telethon(
            "https://t.me/c/3287969807/2",
            tmp_path / "rec",
            None,
            job1,
            credentials=creds,
            file_ref={"size": len(full_payload)},
        )
    )
    assert out[0].read_bytes() == full_payload
    assert (4096, 65536) in seen_calls

    seen_calls.clear()
    mode_state["fail_mode"] = "dead_tail"
    job2 = JobState("tg-dead-tail", {})
    err_msg = ""
    try:
        asyncio.run(
            provider._download_telegram_telethon(
                "https://t.me/c/3287969807/2",
                tmp_path / "dead",
                None,
                job2,
                credentials=creds,
                file_ref={"size": 2 * 1024 * 1024},
                probe_hint_offset=1024 * 1024,
            )
        )
    except ProviderFailure as exc:
        err_msg = str(exc.message)
    assert "-503 Timeout" in err_msg
    # Fast probe failed at probe_hint_offset without attempting chunk 0 download
    assert seen_calls == [(1024 * 1024, 65536)]


def test_telegram_telethon_primary_multi_connection_ordered_writer(monkeypatch, tmp_path):
    import base64
    import json
    import sys
    import types
    from src.providers.links import LinksProvider
    from src.jobs.progress import JobState

    provider = LinksProvider()
    monkeypatch.setattr(provider, "_ensure_deps", lambda: asyncio.sleep(0))
    monkeypatch.setattr(provider, "_ensure_telethon", lambda progress=None: asyncio.sleep(0))
    monkeypatch.setattr(shutil, "which", lambda cmd: None if cmd == "ffprobe" else shutil.which(cmd))

    async def fail_if_tdl_called(*args, **kwargs):
        raise AssertionError("tdl should not be called when Telethon primary succeeds")

    monkeypatch.setattr(provider, "_ensure_tdl_binary", fail_if_tdl_called)

    # 2.5 MB -> 5 chunks of 512 KB (tests multi-worker out-of-order completion + ordered sliding-window disk write)
    chunk_sz = 512 * 1024
    full_payload = b"".join(bytes([65 + i]) * chunk_sz for i in range(4)) + (b"Z" * 100_000)
    total_len = len(full_payload)
    seen_req_offsets = []
    client_count = {"n": 0}

    class FakeAuthKey:
        def __init__(self, data):
            self.key = data

    class FakeMemorySession:
        def set_dc(self, dc_id, ip, port):
            self.dc = (dc_id, ip, port)

    class FakePeerChannel:
        def __init__(self, cid):
            self.channel_id = cid

    class FakeGetFileRequest:
        def __init__(self, location=None, offset=0, limit=524288):
            self.location = location
            self.offset = offset
            self.limit = limit

    class FakeClient:
        def __init__(self, *args, **kwargs):
            client_count["n"] += 1

        async def connect(self):
            return None

        async def disconnect(self):
            return None

        async def is_user_authorized(self):
            return True

        async def get_input_entity(self, target):
            return target

        async def get_messages(self, entity, ids=None):
            return types.SimpleNamespace(
                id=ids,
                media=types.SimpleNamespace(dc_id=5),
                file=types.SimpleNamespace(name="multi_fast.mp4", size=total_len, ext=".mp4"),
            )

        async def __call__(self, req):
            off = req.offset
            seen_req_offsets.append(off)
            # Invert latency so later chunks finish BEFORE offset 0 -> proves ordered .part assembly
            delay_map = {0: 0.06, chunk_sz: 0.04, 2 * chunk_sz: 0.02, 3 * chunk_sz: 0.005, 4 * chunk_sz: 0.01}
            await asyncio.sleep(delay_map.get(off, 0.01))
            return types.SimpleNamespace(bytes=full_payload[off:off + req.limit])

        async def iter_download(self, media, offset=0, limit=None, request_size=524288):
            yield full_payload[offset:]

    fake_telethon = types.ModuleType("telethon")
    fake_telethon.TelegramClient = FakeClient
    fake_errors = types.ModuleType("telethon.errors")
    fake_errors.FloodWaitError = type("FloodWaitError", (Exception,), {})
    fake_errors.AuthKeyUnregisteredError = type("AuthKeyUnregisteredError", (Exception,), {})
    fake_errors.SessionRevokedError = type("SessionRevokedError", (Exception,), {})
    fake_errors.UnauthorizedError = type("UnauthorizedError", (Exception,), {})
    fake_errors.TimeoutError = type("TimeoutError", (Exception,), {})
    fake_crypto = types.ModuleType("telethon.crypto")
    fake_crypto.AuthKey = FakeAuthKey
    fake_sessions = types.ModuleType("telethon.sessions")
    fake_sessions.MemorySession = FakeMemorySession
    fake_tl = types.ModuleType("telethon.tl")
    fake_tl_types = types.ModuleType("telethon.tl.types")
    fake_tl_types.PeerChannel = FakePeerChannel
    fake_upload_ns = types.SimpleNamespace(FileCdnRedirect=type("FileCdnRedirect", (Exception,), {}))
    fake_tl_types.upload = fake_upload_ns
    fake_functions = types.SimpleNamespace(upload=types.SimpleNamespace(GetFileRequest=FakeGetFileRequest))
    fake_utils = types.ModuleType("telethon.utils")
    fake_utils.get_input_location = lambda media: (5, object())
    fake_telethon.errors = fake_errors
    fake_telethon.functions = fake_functions
    fake_telethon.types = fake_tl_types
    fake_telethon.utils = fake_utils

    monkeypatch.setitem(sys.modules, "telethon", fake_telethon)
    monkeypatch.setitem(sys.modules, "telethon.errors", fake_errors)
    monkeypatch.setitem(sys.modules, "telethon.crypto", fake_crypto)
    monkeypatch.setitem(sys.modules, "telethon.sessions", fake_sessions)
    monkeypatch.setitem(sys.modules, "telethon.tl", fake_tl)
    monkeypatch.setitem(sys.modules, "telethon.tl.types", fake_tl_types)
    monkeypatch.setitem(sys.modules, "telethon.functions", fake_functions)
    monkeypatch.setitem(sys.modules, "telethon.types", fake_tl_types)
    monkeypatch.setitem(sys.modules, "telethon.utils", fake_utils)

    fake_key = b"K" * 256
    gotd_payload = {"Version": 1, "Data": {"DC": 5, "AuthKey": base64.b64encode(fake_key).decode("ascii")}}
    creds = {
        "provider": "telegram",
        "namespace": "colab",
        "kv_file": {"colab": {"app": base64.b64encode(b"desktop").decode("ascii"), "session": base64.b64encode(json.dumps(gotd_payload).encode("utf-8")).decode("ascii")}},
    }

    # Single file (size=0 unknown or >25MB) uses 4 parallel connections via Telethon primary (auto mode)
    file_ref = {"id": "https://t.me/c/3287969807/2", "name": "tg_3287969807_2", "type": "telegram", "size": 0}
    job = JobState("tg-multi-single", {})
    out = asyncio.run(provider.download_file(creds, dict(file_ref), tmp_path / "single", job))
    assert out.exists() and out.name == "multi_fast.mp4"
    assert out.read_bytes() == full_payload
    assert sorted(seen_req_offsets) == [0, chunk_sz, 2 * chunk_sz, 3 * chunk_sz, 4 * chunk_sz]
    assert client_count["n"] == 4
    assert any("workers=4" in line for line in job.logs)

    # Batch parallel mode: unknown/large (>20MB) item scales down to 2 workers; <=20MB item uses 1 worker
    client_count["n"] = 0
    seen_req_offsets.clear()
    batch_job = JobState("tg-multi-batch", {
        "source": {"provider": "links", "items": [file_ref, {**file_ref, "id": "https://t.me/c/3175144270/3"}]},
        "options": {"parallel_download": True, "download_concurrency": 4},
    })
    batch_job.files_to_download = 2
    out_b = asyncio.run(provider.download_file(creds, dict(file_ref), tmp_path / "batch_unknown", batch_job))
    assert out_b.read_bytes() == full_payload
    assert client_count["n"] == 2
    assert any("workers=2" in line for line in batch_job.logs)

    client_count["n"] = 0
    file_ref_small_batch = {**file_ref, "size": total_len}
    batch_small = JobState("tg-multi-batch-small", {
        "source": {"provider": "links", "items": [file_ref_small_batch, {**file_ref_small_batch, "id": "https://t.me/c/3175144270/4"}]},
        "options": {"parallel_download": True, "download_concurrency": 4},
    })
    batch_small.files_to_download = 2
    out_bs = asyncio.run(provider.download_file(creds, dict(file_ref_small_batch), tmp_path / "batch_small", batch_small))
    assert out_bs.read_bytes() == full_payload
    assert client_count["n"] == 1
    assert any("workers=1" in line for line in batch_small.logs)


def test_telegram_tail_salvage_remuxes_95pct_video_or_rejects_broken_moov(monkeypatch, tmp_path):
    import json
    import subprocess
    from src.providers.links import LinksProvider
    from src.jobs.progress import JobState

    provider = LinksProvider()
    monkeypatch.setattr(shutil, "which", lambda cmd: f"/usr/bin/{cmd}" if cmd in ("ffmpeg", "ffprobe") else None)

    total_size = 100_000
    part_path = tmp_path / ".tg_part_abc.part"
    dest_file = tmp_path / "salvaged.mp4"

    # 1) < 95% downloaded -> refuse salvage
    part_path.write_bytes(b"V" * 90_000)
    job_low = JobState("salvage-low", {})
    assert asyncio.run(provider._salvage_truncated_video(part_path, dest_file, total_size, job_low)) is None

    # 2) >= 95% downloaded + ffmpeg remux fails (missing moov atom) -> refuse salvage cleanly
    part_path.write_bytes(b"V" * 98_000)
    mode = {"ffmpeg_ok": False}

    def fake_run(cmd, **kwargs):
        exe = str(cmd[0])
        if exe.endswith("ffmpeg"):
            if mode["ffmpeg_ok"]:
                Path(cmd[-1]).write_bytes(b"VALID_MP4_" * 9_500)
                return subprocess.CompletedProcess(cmd, 0, "", "")
            return subprocess.CompletedProcess(cmd, 1, "", "moov atom not found")
        if exe.endswith("ffprobe"):
            return subprocess.CompletedProcess(
                cmd, 0, json.dumps({"streams": [{"codec_type": "video"}], "format": {"duration": "12.5"}}), ""
            )
        raise AssertionError(f"Unexpected cmd: {cmd}")

    monkeypatch.setattr(subprocess, "run", fake_run)
    job_fail = JobState("salvage-no-moov", {})
    assert asyncio.run(provider._salvage_truncated_video(part_path, dest_file, total_size, job_fail)) is None
    assert not dest_file.exists()
    assert any("Không thể cứu video" in line for line in job_fail.logs)

    # 3) >= 95% downloaded + ffmpeg remux succeeds & ffprobe validates -> returns clean file & avoids DOWNLOAD_INCOMPLETE
    mode["ffmpeg_ok"] = True
    file_ref = {"id": "https://t.me/c/3287969807/2", "name": "salvaged.mp4", "type": "telegram", "size": total_size}
    job_ok = JobState("salvage-ok", {})
    salvaged = asyncio.run(provider._salvage_truncated_video(part_path, dest_file, total_size, job_ok, file_ref=file_ref))
    assert salvaged == dest_file
    assert dest_file.exists() and not part_path.exists()
    assert file_ref.get("_salvaged") is True
    assert file_ref["size"] == dest_file.stat().st_size
    assert any("cứu toàn vẹn" in line for line in job_ok.logs)

    # Verify download_file wrapper does not throw DOWNLOAD_INCOMPLETE on a salvaged file
    async def fake_dispatch(*args, **kwargs):
        return [dest_file]

    monkeypatch.setattr(provider, "_ensure_deps", lambda: asyncio.sleep(0))
    monkeypatch.setattr(provider, "_dispatch_download", fake_dispatch)
    final = asyncio.run(provider.download_file({}, file_ref, tmp_path, job_ok))
    assert final == dest_file


def test_relay_progress_delta_emits_only_changed_heavy_fields():
    from src import relay_client

    job = JobState(
        "relay-delta-1",
        {
            "source": {"items": [{"id": f"f{i}", "name": f"file_{i}.mp4"} for i in range(100)]},
            "options": {"download_concurrency": 8, "download_threads": 32},
        },
    )
    job.status = "running"
    job.step = "downloading"
    for i in range(10):
        job.log(f"line-{i}")
    job.downloaded_files.add("file_0.mp4")
    job.file_sizes["file_0.mp4"] = 1000
    job.start_item("mega::f0", name="file_0.mp4")

    delta = relay_client._JobProgressDelta()
    snap = job.view()
    delta.seed(snap)

    # Pure byte/speed progress update should omit heavy unchanged collections
    job.add_bytes(4096, 100000, "download", "file_1.mp4")
    p1 = delta.build_progress_payload(job.view())
    assert p1["bytesDone"] == 4096
    assert "items" not in p1
    assert "options" not in p1
    assert "logs" not in p1
    assert "downloadedFiles" not in p1
    assert "fileSizes" not in p1
    assert "itemTimings" not in p1

    # New log lines, file size, and downloaded file should emit only deltas (+ overlap tail)
    job.log("line-10")
    job.log("line-11")
    job.downloaded_files.add("file_1.mp4")
    job.file_sizes["file_1.mp4"] = 2000
    p2 = delta.build_progress_payload(job.view())
    assert p2["downloadedFiles"] == ["file_1.mp4"]
    assert p2["fileSizes"] == {"file_1.mp4": 2000}
    assert p2["logs"] == ["line-5", "line-6", "line-7", "line-8", "line-9", "line-10", "line-11"]
    assert "items" not in p2


def test_relay_monitor_throttles_high_frequency_logs_and_bytes(monkeypatch):
    from src import relay_client

    sent_msgs = []

    class CaptureSocket:
        async def send(self, raw):
            sent_msgs.append(json.loads(raw))

    class Manager:
        def __init__(self, job):
            self.jobs = {job.job_id: job}

        def get(self, job_id):
            return self.jobs.get(job_id)

    job = JobState("relay-throttle-1", {"source": {"items": [{"id": "1", "name": "a.mp4"}]}})
    job.status = "running"
    job.step = "downloading"
    init_view = job.view()

    monkeypatch.setattr(relay_client, "PROGRESS_POLL_INTERVAL", 0.01)
    monkeypatch.setattr(relay_client, "PROGRESS_MIN_SEND_INTERVAL", 0.15)

    async def scenario():
        task = asyncio.create_task(relay_client._monitor(CaptureSocket(), Manager(job), job.job_id, initial_view=init_view))
        # Burst 10 byte + log mutations rapidly within < 0.08s
        for i in range(10):
            job.add_bytes(1024, 100000, "download", "a.mp4")
            job.log(f"burst-{i}")
            await asyncio.sleep(0.005)
        count_during_burst = len(sent_msgs)
        await asyncio.sleep(0.18)
        count_after_window = len(sent_msgs)
        job.status = "completed"
        job.step = "completed"
        await task
        return count_during_burst, count_after_window

    during_burst, after_window = asyncio.run(scenario())
    assert during_burst <= 1
    assert after_window >= 1
    assert sent_msgs[-1]["type"] == "done"
    assert sent_msgs[-1]["job"]["status"] == "completed"


def test_pikpak_rolling_relay_downloads_and_cleans_up(tmp_path, monkeypatch):
    from src.providers.pikpak import PikPakProvider

    prov = PikPakProvider()
    actions = []

    async def fake_create_share(self, s, file_id):
        actions.append(("share", s.access_token, file_id))
        return "share_1", ""

    async def fake_acquire(self, relay_cfg, file_id, file_size, share_id, pass_code, attempt_idx=0):
        from src.providers.pikpak import PikPakSession
        actions.append(("acquire", relay_cfg["mode"], file_id, share_id))
        return PikPakSession({"access_token": "RELAY_TOK", "device_id": "dev_relay"}), "Relay-1"

    async def fake_restore(self, relay_s, share_id, pass_code, file_id, progress, timeout=90.0):
        actions.append(("restore", relay_s.access_token, share_id, file_id))
        return "relay_fid_1"

    async def fake_captcha_init(self, action):
        return "cap_tok"

    async def fake_req(self, method, url, **kw):
        actions.append(("req", method, url, self.access_token))
        if "/drive/v1/files/relay_fid_1" in url:
            return {"name": "clip.mp4", "web_content_link": "https://cdn.relay/clip.mp4", "medias": []}
        return {}

    async def fake_batch(self, s, op, ids, body=None):
        actions.append(("batch", op, ids, s.access_token))
        return {}

    async def fake_download_urls(self, urls, dest, progress, file_ref):
        actions.append(("download", urls, dest.name))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"video-data")
        return dest

    from src.providers.pikpak import PikPakSession
    monkeypatch.setattr(PikPakProvider, "_create_share", fake_create_share)
    monkeypatch.setattr(PikPakProvider, "_acquire_relay_session", fake_acquire)
    monkeypatch.setattr(PikPakProvider, "_restore_to_relay", fake_restore)
    monkeypatch.setattr(PikPakProvider, "_batch", fake_batch)
    monkeypatch.setattr(PikPakProvider, "_download_urls", fake_download_urls)
    monkeypatch.setattr(PikPakSession, "captcha_init", fake_captcha_init)
    monkeypatch.setattr(PikPakSession, "req", fake_req)

    job = JobState("pp-relay-1", {
        "source": {
            "provider": "pikpak",
            "relayConfig": {"enabled": True, "mode": "vaultbox_server", "cleanup_after_download": True},
        }
    })
    out = asyncio.run(prov.download_file({"access_token": "SRC_TOK"}, {"id": "src_fid_1", "name": "clip.mp4", "size": 10}, tmp_path, job))

    assert out.is_file()
    assert out.read_bytes() == b"video-data"
    assert ("share", "SRC_TOK", "src_fid_1") in actions
    assert ("acquire", "vaultbox_server", "src_fid_1", "share_1") in actions
    assert ("restore", "RELAY_TOK", "share_1", "src_fid_1") in actions
    assert ("download", ["https://cdn.relay/clip.mp4"], "clip.mp4") in actions
    assert ("batch", "batchDelete", ["relay_fid_1"], "RELAY_TOK") in actions


def test_pikpak_rolling_relay_falls_back_to_direct_on_error(tmp_path, monkeypatch):
    from src.providers.pikpak import PikPakProvider, PikPakSession

    prov = PikPakProvider()

    async def broken_relay(*args, **kwargs):
        raise RuntimeError("relay_unavailable")

    async def fake_captcha_init(self, action):
        return "cap_tok"

    async def fake_req(self, method, url, **kw):
        return {"name": "clip.mp4", "web_content_link": "https://cdn.src/clip.mp4", "medias": []}

    async def fake_download_urls(self, urls, dest, progress, file_ref):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"direct-data")
        return dest

    monkeypatch.setattr(PikPakProvider, "_download_via_relay", broken_relay)
    monkeypatch.setattr(PikPakProvider, "_download_urls", fake_download_urls)
    monkeypatch.setattr(PikPakSession, "captcha_init", fake_captcha_init)
    monkeypatch.setattr(PikPakSession, "req", fake_req)

    job = JobState("pp-relay-fallback", {
        "source": {
            "provider": "pikpak",
            "relayConfig": {"enabled": True, "mode": "vaultbox_server"},
        }
    })
    out = asyncio.run(prov.download_file({"access_token": "SRC_TOK"}, {"id": "src_fid_1", "name": "clip.mp4"}, tmp_path, job))

    assert out.read_bytes() == b"direct-data"
    assert any("Fallback to direct source" in line for line in job.logs)


def test_smart_folder_preserves_prefetched_listing_with_links_children(tmp_path, monkeypatch):
    dst = UploadRecorder()
    old = dict(PROVIDERS)
    downloaded_urls = []

    class FakeLinks:
        async def download_file(self, credentials, file_ref, local_path: Path, progress: JobState):
            downloaded_urls.append(file_ref.get("id"))
            local_path.mkdir(parents=True, exist_ok=True)
            out = local_path / file_ref["name"]
            out.write_bytes(b"ok")
            return out

    class FakePikPak:
        async def list_files(self, credentials, path_or_id):
            raise AssertionError("list_files should not be called when _prefetched_listing is provided")

    PROVIDERS.update({"pikpak": FakePikPak(), "links": FakeLinks(), "fake-dst": dst})
    try:
        job = JobState("smart-prefetch", {
            "source": {
                "provider": "pikpak",
                "items": [{
                    "id": "folder_1",
                    "name": "FortuneCutie",
                    "type": "folder",
                    "_prefetched_listing": {
                        "items": [
                            {"id": "https://cdn.example/1.mp4", "path": "https://cdn.example/1.mp4", "name": "a.mp4", "type": "file", "provider": "links", "credentials": {}, "_relative_path": "a.mp4"},
                            {"id": "https://cdn.example/2.mp4", "path": "https://cdn.example/2.mp4", "name": "b.mp4", "type": "file", "provider": "links", "credentials": {}, "_relative_path": "Sub/b.mp4"},
                        ]
                    },
                }],
            },
            "target": {"provider": "fake-dst", "folder": {"id": "/", "path": "/"}},
            "options": {"transfer_strategy": "smart_folder", "cleanupAfterFinish": False},
        })
        asyncio.run(run_transfer(job))
    finally:
        PROVIDERS.clear()
        PROVIDERS.update(old)
        __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("smart-prefetch")

    assert job.status == "completed", job.error
    assert downloaded_urls == ["https://cdn.example/1.mp4", "https://cdn.example/2.mp4"]
    assert sorted(ref["relative_path"] for ref in dst.target_refs) == ["FortuneCutie/Sub/b.mp4", "FortuneCutie/a.mp4"]


def test_file_by_file_uses_prefetched_listing_with_links_children(tmp_path, monkeypatch):
    dst = UploadRecorder()
    old = dict(PROVIDERS)
    downloaded_urls = []

    class FakeLinks:
        async def download_file(self, credentials, file_ref, local_path: Path, progress: JobState):
            downloaded_urls.append(file_ref.get("id"))
            local_path.mkdir(parents=True, exist_ok=True)
            out = local_path / file_ref["name"]
            out.write_bytes(b"ok")
            return out

    class FakePikPak:
        async def list_files(self, credentials, path_or_id):
            raise AssertionError("list_files should not be called when _prefetched_listing is provided")

    PROVIDERS.update({"pikpak": FakePikPak(), "links": FakeLinks(), "fake-dst": dst})
    try:
        job = JobState("pipeline-prefetch", {
            "source": {
                "provider": "pikpak",
                "items": [{
                    "id": "folder_1",
                    "name": "FortuneCutie",
                    "type": "folder",
                    "_prefetched_listing": {
                        "items": [
                            {"id": "https://cdn.example/1.mp4", "path": "https://cdn.example/1.mp4", "name": "a.mp4", "type": "file", "provider": "links", "credentials": {}, "_relative_path": "a.mp4"},
                            {"id": "https://cdn.example/2.mp4", "path": "https://cdn.example/2.mp4", "name": "b.mp4", "type": "file", "provider": "links", "credentials": {}, "_relative_path": "Sub/b.mp4"},
                        ]
                    },
                }],
            },
            "target": {"provider": "fake-dst", "folder": {"id": "/", "path": "/"}},
            "options": {"transfer_strategy": "file_by_file", "cleanupAfterFinish": False},
        })
        asyncio.run(run_transfer(job))
    finally:
        PROVIDERS.clear()
        PROVIDERS.update(old)
        __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("pipeline-prefetch")

    assert job.status == "completed", job.error
    assert sorted(downloaded_urls) == ["https://cdn.example/1.mp4", "https://cdn.example/2.mp4"]
    assert sorted(ref["relative_path"] for ref in dst.target_refs) == ["FortuneCutie/Sub/b.mp4", "FortuneCutie/a.mp4"]


def test_yandex_disk_classification_url_parsing_and_placeholders():
    from src.providers.links import LinksProvider, is_placeholder_link_name

    provider = LinksProvider()
    assert provider._classify_link("https://disk.yandex.ru/d/AbCdEf123") == "yandex_disk"
    assert provider._classify_link("https://disk.yandex.com/i/XyZ987") == "yandex_disk"
    assert provider._classify_link("https://yadi.sk/d/ShortKey42") == "yandex_disk"
    assert provider._classify_link("https://disk.360.yandex.com/d/WorkKey99/Sub/ep01.mkv") == "yandex_disk"
    assert provider._classify_link("https://disk.yandex.ru/public?hash=abc%2Bdef%3D") == "yandex_disk"
    assert provider._classify_link("https://downloader.disk.yandex.ru/disk/abc/123/hash?filename=Archive.zip") == "direct"
    assert provider._classify_link("https://yandex.ru/video/preview/1234567890") == "ytdlp"
    assert provider._classify_link("https://dzen.ru/video/watch/65a1b2c3d4e5") == "ytdlp"

    p_sub = provider._parse_yandex_disk_url("https://disk.360.yandex.com/d/RootKey/Season%201/Ep%20%231.mkv")
    assert p_sub["kind"] == "d"
    assert p_sub["public_key"] == "https://disk.yandex.com/d/RootKey"
    assert p_sub["fallback_public_key"] == "https://disk.yandex.ru/d/RootKey"
    assert p_sub["path"] == "/Season 1/Ep #1.mkv"

    rebuilt = provider._build_yandex_subitem_url(p_sub["public_key"], p_sub["path"])
    roundtrip = provider._parse_yandex_disk_url(rebuilt)
    assert roundtrip["public_key"] == p_sub["public_key"]
    assert roundtrip["path"] == p_sub["path"]

    p_hash = provider._parse_yandex_disk_url("https://disk.yandex.ru/public?hash=abc%2Bdef%3D%3D")
    assert p_hash["kind"] == "hash"
    assert p_hash["public_key"] == "abc+def=="
    rebuilt_hash = provider._build_yandex_subitem_url(p_hash["public_key"], "/Docs/report 1.pdf")
    rt_hash = provider._parse_yandex_disk_url(rebuilt_hash)
    assert rt_hash["public_key"] == "abc+def=="
    assert rt_hash["path"] == "/Docs/report 1.pdf"

    p_priv = provider._parse_yandex_disk_url("https://disk.yandex.ru/client/disk/MyPrivateFolder")
    assert p_priv["kind"] == "private"

    assert is_placeholder_link_name("Yandex_AbCdEf123", "https://disk.yandex.ru/d/AbCdEf123") is True
    assert is_placeholder_link_name("AbCdEf123", "https://disk.yandex.ru/d/AbCdEf123") is True
    assert is_placeholder_link_name("Episode01.mkv", "https://disk.yandex.ru/d/AbCdEf123/Episode01.mkv") is False


def test_yandex_disk_single_file_and_expired_cached_url_refresh(tmp_path, monkeypatch):
    from src.providers.links import LinksProvider

    provider = LinksProvider()
    monkeypatch.setattr(LinksProvider, "_ensure_deps", classmethod(lambda cls: asyncio.sleep(0)))
    api_calls = []
    aria2_calls = []

    async def fake_yandex_api_get(self, endpoint, params, *, fallback_public_key="", progress=None, proxy=None):
        api_calls.append((endpoint, dict(params)))
        if endpoint.endswith("/public/resources"):
            return {
                "type": "file",
                "name": "Real_Archive_2026.7z",
                "size": 12,
                "mime_type": "application/x-7z-compressed",
            }, proxy
        if endpoint.endswith("/public/resources/download"):
            return {
                "href": "https://downloader.disk.yandex.ru/disk/fresh/token?filename=Real_Archive_2026.7z",
                "method": "GET",
            }, proxy
        raise AssertionError(f"Unexpected endpoint {endpoint}")

    async def fake_aria2(self, url, dest_dir, name, progress, headers=None, proxy=None, cookies=None):
        aria2_calls.append((url, name, proxy))
        if "stale" in str(url):
            raise ProviderFailure("DOWNLOAD_FAILED", "HTTP 410 Gone")
        out = dest_dir / (name or "file.bin")
        out.write_bytes(b"7z-data-test")
        return [out]

    monkeypatch.setattr(LinksProvider, "_yandex_api_get", fake_yandex_api_get)
    monkeypatch.setattr(LinksProvider, "_download_aria2", fake_aria2)

    # 1. Single /i/ file link with placeholder name resolves real name + href
    item = {"id": "https://yadi.sk/i/FileKey77", "name": "Yandex_FileKey77", "type": "file"}
    out = asyncio.run(provider.download_file({}, item, tmp_path, JobState("yd-single", {})))
    assert out.name == "Real_Archive_2026.7z"
    assert item["name"] == "Real_Archive_2026.7z"
    assert item["size"] == 12
    assert aria2_calls[-1][0].startswith("https://downloader.disk.yandex.ru/disk/fresh/")

    # 2. Cached direct URL rejected -> automatically mints fresh href via /download
    cached_item = {
        "id": "https://disk.yandex.ru/d/RootKey/Sub/Real_Archive_2026.7z",
        "name": "Real_Archive_2026.7z",
        "raw_name": "Real_Archive_2026.7z",
        "type": "file",
        "size": 12,
        "meta": {
            "provider": "links",
            "cloud_host": "Yandex Disk",
            "type": "file",
            "yandex_public_key": "https://disk.yandex.ru/d/RootKey",
            "yandex_path": "/Sub/Real_Archive_2026.7z",
            "yandex_direct_url": "https://downloader.disk.yandex.ru/disk/stale/token",
            "yandex_direct_ts": __import__("time").time(),
        },
    }
    sub_tmp = tmp_path / "cached_retry"
    sub_tmp.mkdir()
    out2 = asyncio.run(provider.download_file({}, cached_item, sub_tmp, JobState("yd-cached", {})))
    assert out2.name == "Real_Archive_2026.7z"
    assert any("stale" in c[0] for c in aria2_calls)
    assert aria2_calls[-1][0].startswith("https://downloader.disk.yandex.ru/disk/fresh/")


def test_yandex_disk_folder_paginated_end_to_end_transfer_with_nested_subfolders(tmp_path, monkeypatch):
    from src.providers.links import LinksProvider

    links_prov = LinksProvider()
    monkeypatch.setattr(LinksProvider, "_ensure_deps", classmethod(lambda cls: asyncio.sleep(0)))

    api_queries = []

    async def fake_yandex_api_get(self, endpoint, params, *, fallback_public_key="", progress=None, proxy=None):
        api_queries.append((endpoint, dict(params)))
        sub_p = params.get("path") or ""
        offset = int(params.get("offset") or 0)
        if endpoint.endswith("/public/resources"):
            if not sub_p:
                if offset == 0:
                    return {
                        "type": "dir",
                        "name": "Yandex Master Course",
                        "path": "/",
                        "_embedded": {
                            "total": 3,
                            "limit": 2,
                            "offset": 0,
                            "items": [
                                {
                                    "name": "intro.mp4",
                                    "type": "file",
                                    "size": 5,
                                    "path": "/intro.mp4",
                                    "file": "https://downloader.disk.yandex.ru/disk/f1?filename=intro.mp4",
                                },
                                {
                                    "name": "Module 1",
                                    "type": "dir",
                                    "path": "/Module 1",
                                },
                            ],
                        },
                    }, proxy
                else:
                    return {
                        "type": "dir",
                        "name": "Yandex Master Course",
                        "path": "/",
                        "_embedded": {
                            "total": 3,
                            "limit": 2,
                            "offset": 2,
                            "items": [
                                {
                                    "name": "readme.pdf",
                                    "type": "file",
                                    "size": 4,
                                    "path": "/readme.pdf",
                                    "file": "https://downloader.disk.yandex.ru/disk/f2?filename=readme.pdf",
                                },
                            ],
                        },
                    }, proxy
            elif sub_p == "/Module 1":
                return {
                    "type": "dir",
                    "name": "Module 1",
                    "path": "/Module 1",
                    "_embedded": {
                        "total": 1,
                        "limit": 1000,
                        "offset": 0,
                        "items": [
                            {
                                "name": "lesson_01.mkv",
                                "type": "file",
                                "size": 6,
                                "path": "/Module 1/lesson_01.mkv",
                                "file": "https://downloader.disk.yandex.ru/disk/f3?filename=lesson_01.mkv",
                            },
                        ],
                    },
                }, proxy
        raise AssertionError(f"Unexpected query: {endpoint} {params}")

    async def fake_aria2(self, url, dest_dir, name, progress, headers=None, proxy=None, cookies=None):
        payloads = {
            "intro.mp4": b"12345",
            "readme.pdf": b"1234",
            "lesson_01.mkv": b"123456",
        }
        out = dest_dir / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(payloads[name])
        return [out]

    monkeypatch.setattr(LinksProvider, "_yandex_api_get", fake_yandex_api_get)
    monkeypatch.setattr(LinksProvider, "_download_aria2", fake_aria2)

    dst = UploadRecorder()
    old = dict(PROVIDERS)
    PROVIDERS.update({"links": links_prov, "fake-dst": dst})
    try:
        job = JobState("yd-folder-e2e", {
            "source": {
                "provider": "links",
                "items": [{
                    "id": "https://disk.yandex.ru/d/CourseHash99",
                    "path": "https://disk.yandex.ru/d/CourseHash99",
                    "name": "Yandex_CourseHash99",
                    "type": "file",
                    "is_folder": False,
                    "provider": "links",
                    "meta": {"provider": "links", "cloud_host": "Yandex Disk", "type": "file"},
                }],
            },
            "target": {"provider": "fake-dst", "folder": {"id": "/", "path": "/"}},
            "options": {"transfer_strategy": "file_by_file", "cleanupAfterFinish": False},
        })
        asyncio.run(run_transfer(job))
    finally:
        PROVIDERS.clear()
        PROVIDERS.update(old)
        __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("yd-folder-e2e")

    assert job.status == "completed", job.error
    src_item = job.payload["source"]["items"][0]
    assert src_item["type"] == "folder"
    assert src_item["is_folder"] is True
    assert src_item["name"] == "Yandex Master Course"
    assert sorted(ref["relative_path"] for ref in dst.target_refs) == [
        "Yandex Master Course/Module 1/lesson_01.mkv",
        "Yandex Master Course/intro.mp4",
        "Yandex Master Course/readme.pdf",
    ]
    # Root listing was prefetched once (page 0 + page 1) and reused without re-fetching root!
    root_zero_calls = [q for _, q in api_queries if not q.get("path") and int(q.get("offset") or 0) == 0]
    assert len(root_zero_calls) == 1


def test_yandex_disk_429_activates_tor_proxy_and_view_only_falls_back_to_ytdlp(tmp_path, monkeypatch):
    from src.providers.links import LinksProvider

    provider = LinksProvider()
    async def _fake_tor(cls, progress=None):
        return "socks5://127.0.0.1:9050"

    async def _fast_sleep(*_a, **_k):
        return None

    monkeypatch.setattr(LinksProvider, "_ensure_deps", classmethod(lambda cls: _fast_sleep()))
    monkeypatch.setattr(LinksProvider, "_ensure_tor_proxy", classmethod(_fake_tor))
    monkeypatch.setattr(asyncio, "sleep", _fast_sleep)

    seen_proxies = []

    class FakeResp:
        def __init__(self, status_code, body):
            self.status_code = status_code
            self._body = body
            self.text = __import__("json").dumps(body)

        def json(self):
            return self._body

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            self.proxy = kwargs.get("proxy")

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, endpoint, params=None):
            seen_proxies.append(self.proxy)
            pk = (params or {}).get("public_key", "")
            if "ViewOnlyKey" in pk:
                return FakeResp(403, {"error": "DiskResourceDownloadDisabledError", "description": "Download disabled"})
            if self.proxy is None:
                return FakeResp(429, {"error": "TooManyRequestsError", "description": "Rate limit"})
            if endpoint.endswith("/public/resources"):
                return FakeResp(200, {"type": "file", "name": "proxied_video.mp4", "size": 4, "file": "https://downloader.disk.yandex.ru/disk/px"})
            return FakeResp(200, {"href": "https://downloader.disk.yandex.ru/disk/px"})

    import src.providers.links as links_mod
    monkeypatch.setattr(links_mod.httpx, "AsyncClient", FakeAsyncClient)

    aria2_px = []

    async def fake_aria2(self, url, dest_dir, name, progress, headers=None, proxy=None, cookies=None):
        aria2_px.append(proxy)
        out = dest_dir / name
        out.write_bytes(b"data")
        return [out]

    ytdlp_calls = []

    async def fake_ytdlp(self, url, dest_dir, name, progress, **kwargs):
        ytdlp_calls.append(url)
        out = dest_dir / (name or "streamed.mp4")
        out.write_bytes(b"vid!")
        return [out]

    monkeypatch.setattr(LinksProvider, "_download_aria2", fake_aria2)
    monkeypatch.setattr(LinksProvider, "_download_ytdlp", fake_ytdlp)

    # 1. HTTP 429 on direct -> switches to isolated Tor SOCKS5 circuit and passes same circuit to downloader
    out_px = asyncio.run(provider.download_file({}, {"id": "https://disk.yandex.ru/i/RateLimitedKey", "name": "Yandex_RateLimitedKey"}, tmp_path, JobState("yd-429", {})))
    assert out_px.name == "proxied_video.mp4"
    assert any(px and "vb_" in px for px in seen_proxies)
    assert aria2_px and "vb_" in str(aria2_px[-1])

    # 2. View-only link (DiskResourceDownloadDisabledError) -> falls back to yt-dlp stream extraction
    vo_dir = tmp_path / "vo"
    vo_dir.mkdir()
    out_vo = asyncio.run(provider.download_file({}, {"id": "https://disk.yandex.ru/i/ViewOnlyKey", "name": "Yandex_ViewOnlyKey"}, vo_dir, JobState("yd-vo", {})))
    assert out_vo.name == "streamed.mp4"
    assert ytdlp_calls == ["https://disk.yandex.ru/i/ViewOnlyKey"]


def test_pikpak_large_file_count_rolling_micro_batch_relay(tmp_path, monkeypatch):
    from src.providers.pikpak import PikPakProvider

    uploaded_names: list[str] = []

    class CapturingUploadRecorder(UploadRecorder):
        async def upload_file(self, creds, local_path, target_ref, progress):
            uploaded_names.append(local_path.name)
            return await super().upload_file(creds, local_path, target_ref, progress)

        async def upload_folder(self, creds, local_dir, target_ref, progress):
            uploaded_names.extend(p.name for p in local_dir.rglob("*") if p.is_file())
            return await super().upload_folder(creds, local_dir, target_ref, progress)

    dst = CapturingUploadRecorder()
    prov = PikPakProvider()
    old = dict(PROVIDERS)

    share_batches: list[list[str]] = []
    plan_batches: list[list[str]] = []
    restore_batches: list[list[str]] = []
    delete_batches: list[list[str]] = []
    released_tasks: list[tuple[list[str], list[str]]] = []

    async def fake_share_batch(self, s, file_ids):
        share_batches.append(list(file_ids))
        return f"share_{len(share_batches)}", ""

    async def fake_plan(self, relay_cfg, items, *, round_idx=0):
        plan_batches.append([it["id"] for it in items])
        b_num = len(plan_batches)
        return {
            "ok": True,
            "batches": [{
                "task_id": f"srv_task_{b_num}",
                "reservation_id": f"srv_res_{b_num}",
                "client_relay": {
                    "relay_account_id": "relay_cf_1",
                    "label": "VaultBox Server Relay #1",
                    "session": {"access_token": "RELAY_TOK", "refresh_token": "RELAY_RTOK", "device_id": "dev_cf"},
                },
                "items": [{"file_id": it["id"], "size": it["size"]} for it in items],
            }],
            "unassigned_items": [],
        }

    async def fake_restore_batch(self, relay_s, share_id, pass_code, file_ids, progress, *, timeout=120.0):
        restore_batches.append(list(file_ids))
        return {fid: f"rf_{fid}" for fid in file_ids}

    async def fake_file_info(self, s, file_id):
        return {"id": file_id, "name": f"{file_id}.mp4", "size": 1024, "web_content_link": f"https://cdn.relay/{file_id}.mp4", "medias": []}

    async def fake_download_urls(self, urls, dest, progress, file_ref):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"ok-bytes")
        return dest

    async def fake_batch_op(self, s, op, ids, body=None):
        if op == "batchDelete":
            delete_batches.append(list(ids))
        return {}

    async def fake_release_quota(self, relay_cfg, *, task_ids=None, reservation_ids=None):
        released_tasks.append((list(task_ids or []), list(reservation_ids or [])))

    monkeypatch.setattr(PikPakProvider, "_create_share_batch", fake_share_batch)
    monkeypatch.setattr(PikPakProvider, "_plan_relay_micro_batch", fake_plan)
    monkeypatch.setattr(PikPakProvider, "_restore_batch_to_relay", fake_restore_batch)
    monkeypatch.setattr(PikPakProvider, "_file_info", fake_file_info)
    monkeypatch.setattr(PikPakProvider, "_download_urls", fake_download_urls)
    monkeypatch.setattr(PikPakProvider, "_batch", fake_batch_op)
    monkeypatch.setattr(PikPakProvider, "_release_server_quota", fake_release_quota)

    total_files = 75
    items = [{"id": f"src_{i:03d}", "name": f"vid_{i:03d}.mp4", "size": 10_000_000} for i in range(total_files)]
    PROVIDERS.update({"pikpak": prov, "fake-dst": dst})
    try:
        job = JobState("pp-rolling-75", {
            "source": {
                "provider": "pikpak",
                "accountId": "src_acc",
                "credentials": {"access_token": "SRC_TOK", "refresh_token": "SRC_RTOK"},
                "relayConfig": {
                    "enabled": True,
                    "mode": "vaultbox_server",
                    "api_base_url": "https://relay.example",
                    "cleanup_after_download": True,
                    "credentials": {"access_token": "LIC", "device_id": "dev1"},
                },
                "items": items,
            },
            "target": {"provider": "fake-dst", "folder": {"id": "/", "path": "/"}},
            "options": {"download_concurrency": 6, "upload_concurrency": 6, "cleanupAfterFinish": True},
        })
        asyncio.run(run_transfer(job))
    finally:
        PROVIDERS.clear()
        PROVIDERS.update(old)
        __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("pp-rolling-75")

    assert job.status == "completed", job.error
    assert job.files_downloaded == total_files
    assert sorted(uploaded_names) == sorted(f"vid_{i:03d}.mp4" for i in range(total_files))
    # 75 files coalesced into 3 micro-batches (32 + 32 + 11) instead of 75 per-file calls!
    assert len(plan_batches) == 3
    assert len(share_batches) == 3
    assert len(restore_batches) == 3
    assert sum(len(b) for b in restore_batches) == total_files
    # All 75 relay files deleted in batched calls (< 15 calls instead of 75) and all 3 reservations released
    assert len(delete_batches) <= 12
    assert sorted(fid for b in delete_batches for fid in b) == sorted(f"rf_src_{i:03d}" for i in range(total_files))
    assert len(released_tasks) == 3


def test_pikpak_large_folder_rolling_micro_batch_relay(tmp_path, monkeypatch):
    from src.providers.pikpak import PikPakProvider

    dst = UploadRecorder()
    prov = PikPakProvider()
    old = dict(PROVIDERS)
    share_batches: list[list[str]] = []
    plan_batches: list[list[str]] = []

    async def fake_list_files(self, credentials, path_or_id):
        return {
            "items": [
                {"id": f"fchild_{i:03d}", "name": f"ep_{i:03d}.mp4", "type": "file", "size": 5_000_000}
                for i in range(50)
            ]
        }

    async def fake_share_batch(self, s, file_ids):
        share_batches.append(list(file_ids))
        return f"fshare_{len(share_batches)}", ""

    async def fake_plan(self, relay_cfg, items, *, round_idx=0):
        plan_batches.append([it["id"] for it in items])
        idx = len(plan_batches)
        return {
            "ok": True,
            "batches": [{
                "task_id": f"ftask_{idx}",
                "reservation_id": f"fres_{idx}",
                "client_relay": {
                    "relay_account_id": "relay_cf_1",
                    "label": "VaultBox Server Relay",
                    "session": {"access_token": "RELAY_TOK", "refresh_token": "RELAY_RTOK"},
                },
                "items": [{"file_id": it["id"], "size": it["size"]} for it in items],
            }],
        }

    async def fake_restore_batch(self, relay_s, share_id, pass_code, file_ids, progress, *, timeout=120.0):
        return {fid: f"rf_{fid}" for fid in file_ids}

    async def fake_file_info(self, s, file_id):
        return {"id": file_id, "name": f"{file_id}.mp4", "size": 1024, "web_content_link": f"https://cdn.relay/{file_id}.mp4", "medias": []}

    async def fake_download_urls(self, urls, dest, progress, file_ref):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"folder-bytes")
        return dest

    async def fake_batch_op(self, s, op, ids, body=None):
        return {}

    async def fake_release_quota(self, relay_cfg, *, task_ids=None, reservation_ids=None):
        return None

    monkeypatch.setattr(PikPakProvider, "list_files", fake_list_files)
    monkeypatch.setattr(PikPakProvider, "_create_share_batch", fake_share_batch)
    monkeypatch.setattr(PikPakProvider, "_plan_relay_micro_batch", fake_plan)
    monkeypatch.setattr(PikPakProvider, "_restore_batch_to_relay", fake_restore_batch)
    monkeypatch.setattr(PikPakProvider, "_file_info", fake_file_info)
    monkeypatch.setattr(PikPakProvider, "_download_urls", fake_download_urls)
    monkeypatch.setattr(PikPakProvider, "_batch", fake_batch_op)
    monkeypatch.setattr(PikPakProvider, "_release_server_quota", fake_release_quota)

    PROVIDERS.update({"pikpak": prov, "fake-dst": dst})
    try:
        job = JobState("pp-folder-rolling-50", {
            "source": {
                "provider": "pikpak",
                "accountId": "src_acc",
                "credentials": {"access_token": "SRC_TOK", "refresh_token": "SRC_RTOK"},
                "relayConfig": {
                    "enabled": True,
                    "mode": "vaultbox_server",
                    "api_base_url": "https://relay.example",
                    "cleanup_after_download": True,
                    "credentials": {"access_token": "LIC", "device_id": "dev1"},
                },
                "items": [{"id": "big_folder_1", "name": "Season1", "type": "folder"}],
            },
            "target": {"provider": "fake-dst", "folder": {"id": "/", "path": "/"}},
            "options": {"transfer_strategy": "smart_folder", "download_concurrency": 6, "cleanupAfterFinish": True},
        })
        asyncio.run(run_transfer(job))
    finally:
        PROVIDERS.clear()
        PROVIDERS.update(old)
        __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("pp-folder-rolling-50")

    assert job.status == "completed", job.error
    assert len(dst.target_refs) == 50
    # 50 files in folder coalesced into 2 micro-batches (32 + 18) instead of 50 individual calls!
    assert len(plan_batches) == 2
    assert len(share_batches) == 2


def test_pikpak_session_refresh_persists_token_to_shared_credentials(monkeypatch):
    from src.providers.pikpak import PikPakSession

    refresh_calls = []

    class FakeResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    class FakeApiClient:
        async def post(self, url, **kwargs):
            refresh_calls.append(url)
            return FakeResp(200, {"access_token": "FRESH_AT", "refresh_token": "FRESH_RT", "sub": "u_1"})

        async def request(self, method, url, headers=None, **kwargs):
            if "OLD_AT" in str((headers or {}).get("Authorization") or ""):
                return FakeResp(401, {"error": "unauthenticated"})
            return FakeResp(200, {"ok": True})

    monkeypatch.setattr(PikPakSession, "_api_client", staticmethod(lambda: FakeApiClient()))

    shared_creds = {"access_token": "OLD_AT", "refresh_token": "OLD_RT"}

    async def _scenario():
        s1 = PikPakSession(shared_creds)
        res1 = await s1.req("GET", "https://api-drive.mypikpak.com/drive/v1/about")
        assert res1 == {"ok": True}
        assert shared_creds["access_token"] == "FRESH_AT"
        # Next file's session sees FRESH_AT immediately without another 401 or /v1/auth/token call
        s2 = PikPakSession(shared_creds)
        res2 = await s2.req("GET", "https://api-drive.mypikpak.com/drive/v1/about")
        assert res2 == {"ok": True}

    asyncio.run(_scenario())
    assert len(refresh_calls) == 1


def test_pikpak_multi_folder_same_plan_preserves_paths_and_isolates_same_filenames(tmp_path, monkeypatch):
    from src.providers.pikpak import PikPakProvider

    uploaded_by_rel_path: dict[str, bytes] = {}

    class VerifyingTargetProvider(UploadRecorder):
        async def upload_file(self, creds, local_path, target_ref, progress):
            rel = str(target_ref.get("relative_path") or local_path.name)
            uploaded_by_rel_path[rel] = local_path.read_bytes()
            return await super().upload_file(creds, local_path, target_ref, progress)

        async def upload_folder(self, creds, local_dir, target_ref, progress):
            prefix = str(target_ref.get("relative_path") or "").strip("/")
            for p in sorted(local_dir.rglob("*")):
                if p.is_file():
                    sub = p.relative_to(local_dir).as_posix()
                    rel = f"{prefix}/{sub}".strip("/") if prefix else sub
                    uploaded_by_rel_path[rel] = p.read_bytes()
            return await super().upload_folder(creds, local_dir, target_ref, progress)

    dst = VerifyingTargetProvider()
    prov = PikPakProvider()
    old = dict(PROVIDERS)

    plan_batches: list[list[str]] = []
    share_batches: list[list[str]] = []
    pack_from_shared_active_names: set[str] = set()
    relay_fid_to_src: dict[str, tuple[str, str]] = {}

    file_catalog = {
        "fa_1": ("FolderA", "ep01.mp4", b"BYTES_FOLDER_A_EP01"),
        "fa_2": ("FolderA", "ep02.mp4", b"BYTES_FOLDER_A_EP02"),
        "fb_1": ("FolderB", "ep01.mp4", b"BYTES_FOLDER_B_EP01"),
        "fb_2": ("FolderB", "ep03.mp4", b"BYTES_FOLDER_B_EP03"),
    }

    async def fake_list_files(self, credentials, path_or_id):
        if path_or_id == "dir_A":
            return {"items": [
                {"id": "fa_1", "name": "ep01.mp4", "type": "file", "size": 1024, "parent_id": "dir_A"},
                {"id": "fa_2", "name": "ep02.mp4", "type": "file", "size": 1024, "parent_id": "dir_A"},
            ]}
        if path_or_id == "dir_B":
            return {"items": [
                {"id": "fb_1", "name": "ep01.mp4", "type": "file", "size": 2048, "parent_id": "dir_B"},
                {"id": "fb_2", "name": "ep03.mp4", "type": "file", "size": 2048, "parent_id": "dir_B"},
            ]}
        return {"items": []}

    async def fake_plan(self, relay_cfg, items, *, round_idx=0):
        plan_batches.append([it["id"] for it in items])
        return {
            "ok": True,
            "batches": [{
                "task_id": f"task_{round_idx}",
                "reservation_id": f"res_{round_idx}",
                "client_relay": {
                    "relay_account_id": "relay_1",
                    "label": "Server Relay #1",
                    "session": {"access_token": "RT", "refresh_token": "RRT"},
                },
                "items": [{"file_id": it["id"], "size": it["size"]} for it in items],
            }],
            "unassigned_items": [],
        }

    async def fake_share_batch(self, s, file_ids):
        # Verify cross-folder files are never mixed into a single PikPak /drive/v1/share call
        parents = {file_catalog[fid][0] for fid in file_ids}
        assert len(parents) == 1, f"Mixed parent folders in one share call: {file_ids}"
        share_batches.append(list(file_ids))
        return f"sh_{len(share_batches)}", ""

    async def fake_restore_batch(self, relay_s, share_id, pass_code, file_ids, progress, *, timeout=120.0):
        out = {}
        for fid in file_ids:
            _, fname, _ = file_catalog[fid]
            # Verify two identically named files (ep01.mp4) never collide in "Pack From Shared"
            assert fname.lower() not in pack_from_shared_active_names, f"Duplicate filename collision in Pack From Shared: {fname}"
            pack_from_shared_active_names.add(fname.lower())
            rfid = f"rf_{fid}"
            relay_fid_to_src[rfid] = (fid, fname.lower())
            out[fid] = rfid
        return out

    async def fake_file_info(self, s, file_id):
        orig_fid = file_id.removeprefix("rf_")
        _, fname, payload_bytes = file_catalog[orig_fid]
        return {"id": file_id, "name": fname, "size": len(payload_bytes), "web_content_link": f"https://cdn.relay/{orig_fid}", "medias": []}

    async def fake_download_urls(self, urls, dest, progress, file_ref):
        orig_fid = str(urls[0]).rsplit("/", 1)[-1]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(file_catalog[orig_fid][2])
        return dest

    async def fake_batch_op(self, s, op, ids, body=None):
        if op == "batchDelete":
            for rfid in ids:
                if rfid in relay_fid_to_src:
                    pack_from_shared_active_names.discard(relay_fid_to_src[rfid][1])
        return {}

    async def fake_release_quota(self, relay_cfg, *, task_ids=None, reservation_ids=None):
        return None

    monkeypatch.setattr(PikPakProvider, "list_files", fake_list_files)
    monkeypatch.setattr(PikPakProvider, "_plan_relay_micro_batch", fake_plan)
    monkeypatch.setattr(PikPakProvider, "_create_share_batch", fake_share_batch)
    monkeypatch.setattr(PikPakProvider, "_restore_batch_to_relay", fake_restore_batch)
    monkeypatch.setattr(PikPakProvider, "_file_info", fake_file_info)
    monkeypatch.setattr(PikPakProvider, "_download_urls", fake_download_urls)
    monkeypatch.setattr(PikPakProvider, "_batch", fake_batch_op)
    monkeypatch.setattr(PikPakProvider, "_release_server_quota", fake_release_quota)

    PROVIDERS.update({"pikpak": prov, "fake-dst": dst})
    try:
        job = JobState("pp-two-folders-same-plan", {
            "source": {
                "provider": "pikpak",
                "accountId": "src_acc",
                "credentials": {"access_token": "SRC_TOK", "refresh_token": "SRC_RTOK"},
                "relayConfig": {
                    "enabled": True,
                    "mode": "vaultbox_server",
                    "api_base_url": "https://relay.example",
                    "cleanup_after_download": True,
                    "credentials": {"access_token": "LIC", "device_id": "dev1"},
                },
                "items": [
                    {"id": "dir_A", "name": "FolderA", "type": "folder"},
                    {"id": "dir_B", "name": "FolderB", "type": "folder"},
                ],
            },
            "target": {"provider": "fake-dst", "folder": {"id": "/TargetRoot", "path": "/TargetRoot"}},
            "options": {"transfer_strategy": "file_by_file", "download_concurrency": 4, "upload_concurrency": 4, "cleanupAfterFinish": True},
        })
        asyncio.run(run_transfer(job))
    finally:
        PROVIDERS.clear()
        PROVIDERS.update(old)
        __import__("src.utils.temp_storage", fromlist=["cleanup_job"]).cleanup_job("pp-two-folders-same-plan")

    assert job.status == "completed", job.error
    # First batch-plan coalesced FolderA (fa_1, fa_2) + FolderB's non-colliding fb_2 into ONE plan,
    # while holding back FolderB's duplicate-named fb_1 (ep01.mp4) for Wave 2!
    assert "fa_1" in plan_batches[0] and "fb_2" in plan_batches[0]
    # Uploaded files preserve their exact respective folders AND exact content bytes (zero path mixup!)
    assert uploaded_by_rel_path == {
        "FolderA/ep01.mp4": b"BYTES_FOLDER_A_EP01",
        "FolderA/ep02.mp4": b"BYTES_FOLDER_A_EP02",
        "FolderB/ep01.mp4": b"BYTES_FOLDER_B_EP01",
        "FolderB/ep03.mp4": b"BYTES_FOLDER_B_EP03",
    }


def test_pikpak_ensure_relative_parent_concurrent_singleflight_and_root_norm(monkeypatch):
    from src.providers.pikpak import PikPakProvider, PikPakSession

    prov = PikPakProvider()
    created_folders: list[tuple[str, str, str]] = []
    list_calls: list[str] = []

    async def fake_list_files(self, credentials, path_or_id):
        list_calls.append(path_or_id)
        await asyncio.sleep(0.01)
        return {"items": [
            {"id": fid, "name": fname, "type": "folder"}
            for pid, fname, fid in created_folders
            if pid == (path_or_id or "")
        ]}

    async def fake_create_folder(self, s, parent_id, name):
        await asyncio.sleep(0.01)
        fid = f"id_{parent_id or 'root'}_{name}"
        created_folders.append((parent_id, name, fid))
        return fid

    monkeypatch.setattr(PikPakProvider, "list_files", fake_list_files)
    monkeypatch.setattr(PikPakProvider, "_create_folder", fake_create_folder)

    creds = {"access_token": "TOK_TARGET", "refresh_token": "RTOK_TARGET"}

    async def _run():
        s = PikPakSession(creds)
        results = await asyncio.gather(
            prov._ensure_relative_parent(s, "/", "FolderA/Sub1/a.mp4"),
            prov._ensure_relative_parent(s, "/", "FolderA/Sub1/b.mp4"),
            prov._ensure_relative_parent(s, "root", "FolderA/Sub1/c.mp4"),
            prov._ensure_relative_parent(s, "/", "FolderB/Sub2/d.mp4"),
            prov._ensure_relative_parent(s, "/", "FolderB/Sub2/e.mp4"),
        )
        return results

    out = asyncio.run(_run())
    assert out[0] == out[1] == out[2] == "id_root_FolderA_Sub1".replace("id_root_FolderA_Sub1", "id_id_root_FolderA_Sub1")
    assert out[3] == out[4] == "id_id_root_FolderB_Sub2"
    # Root "/" and "root" normalized to "" (PikPak root), and each folder created AT MOST ONCE!
    assert sorted((pid, name) for pid, name, _ in created_folders) == sorted([
        ("", "FolderA"),
        ("id_root_FolderA", "Sub1"),
        ("", "FolderB"),
        ("id_root_FolderB", "Sub2"),
    ])


def test_colab_relayed_multi_folder_optimize_splits_upload_targets_per_folder():
    from src.jobs.transfer_job import _item_upload_target, _should_use_source_item_folder

    source = {
        "provider": "links",
        "accountId": "",
        "relay": {"used": True, "provider": "pikpak", "mode": "batch"},
        "items": [
            {
                "id": "https://cdn.example/rf_a.jpg",
                "name": "a.jpg",
                "provider": "links",
                "parent_id": "FOLDER_A",
                "relay": {"used": True, "provider": "pikpak", "accountId": "relay_1", "sourceAccountId": "src_1", "sourceId": "f_a", "parent_id": "FOLDER_A"},
            },
            {
                "id": "https://cdn.example/rf_b.jpg",
                "name": "b.jpg",
                "provider": "links",
                "parent_id": "FOLDER_B",
                "relay": {"used": True, "provider": "pikpak", "accountId": "relay_1", "sourceAccountId": "src_1", "sourceId": "f_b", "parent_id": "FOLDER_B"},
            },
        ],
    }
    target = {"provider": "pikpak", "accountId": "src_1", "folder": {"id": "/", "path": "/"}}
    options = {"optimize_image": True}

    assert _should_use_source_item_folder(source, target, options, source["items"][0]) is True
    assert _should_use_source_item_folder(source, target, options, source["items"][1]) is True

    t0, _ = _item_upload_target(source, target, None, source["items"][0], options)
    t1, _ = _item_upload_target(source, target, None, source["items"][1], options)
    assert t0["accountId"] == "src_1" and t0["folder"]["id"] == "FOLDER_A"
    assert t1["accountId"] == "src_1" and t1["folder"]["id"] == "FOLDER_B"


def test_pikpak_extract_download_urls_prefers_unpaced_raw_links_and_rotates_on_throttle(tmp_path, monkeypatch):
    from src.providers.pikpak import PikPakProvider

    info = {
        "name": "video.480p.mp4",
        "web_content_link": "https://dl-z01a-0050.mypikpak.com/download/?fid=raw_web",
        "links": {
            "application/octet-stream": {
                "url": "https://dl-z01a-0050.mypikpak.com/download/?fid=raw_octet",
            }
        },
        "medias": [
            {"media_name": "480P", "is_origin": False, "link": {"url": "https://dl-z01a-0050.mypikpak.com/download/?fid=transcoded_480p"}},
            {"media_name": "Original", "is_origin": True, "link": {"url": "https://dl-z01a-0050.mypikpak.com/download/?fid=paced_origin&x_limited=1"}},
        ],
    }
    urls = PikPakProvider._extract_download_urls(info)
    # Must prefer octet-stream & web_content_link, drop non-origin 480P transcode, and drop x_limited=1 URLs!
    assert urls == [
        "https://dl-z01a-0050.mypikpak.com/download/?fid=raw_octet",
        "https://dl-z01a-0050.mypikpak.com/download/?fid=raw_web",
    ]

    # Verify automatic relay account failover when a pre-relayed links item stalls (<128 KB/s)
    from src.providers.links import LinksProvider

    links_prov = LinksProvider()
    excluded_seen: list[list[str]] = []

    async def fail_aria2(*args, **kwargs):
        raise ProviderFailure("DOWNLOAD_FAILED", "aria2c exited with code 23: speed was too slow")

    async def fake_download_via_relay(self, credentials, file_ref, local_path, progress, relay_cfg):
        eff = self._with_excluded_relays(progress, relay_cfg)
        excluded_seen.append(list(eff.get("_exclude_account_ids") or []))
        out_p = local_path if local_path.suffix else (local_path / file_ref["name"])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_bytes(b"FAST_RELAY_2_BYTES")
        return out_p

    monkeypatch.setattr(LinksProvider, "_ensure_deps", lambda self: asyncio.sleep(0))
    monkeypatch.setattr(LinksProvider, "_download_aria2", fail_aria2)
    monkeypatch.setattr(PikPakProvider, "_download_via_relay", fake_download_via_relay)

    job = JobState("pp-stall-rotate", {
        "source": {
            "provider": "pikpak",
            "credentials": {"access_token": "SRC_AT", "refresh_token": "SRC_RT"},
            "relayConfig": {
                "enabled": True,
                "mode": "vaultbox_server",
                "api_base_url": "https://relay.example",
                "credentials": {"access_token": "LIC", "device_id": "d1"},
            },
        },
        "target": {"provider": "drive", "folder": {"id": "root"}},
        "options": {},
    })
    stalled_item = {
        "id": "https://dl-z01a-0050.mypikpak.com/download/?fid=stalled_1",
        "path": "https://dl-z01a-0050.mypikpak.com/download/?fid=stalled_1",
        "name": "dungeonsex.480p.mp4",
        "size": 346_800_000,
        "provider": "links",
        "urls": ["https://dl-z01a-0050.mypikpak.com/download/?fid=stalled_1"],
        "relay": {
            "used": True,
            "provider": "pikpak",
            "accountId": "34e000cb6755a1c8",
            "fileId": "rf_1",
            "sourceId": "orig_f1",
        },
    }
    saved = asyncio.run(links_prov.download_file({}, stalled_item, tmp_path / "dungeonsex.480p.mp4", job))
    assert saved.read_bytes() == b"FAST_RELAY_2_BYTES"
    assert excluded_seen == [["34e000cb6755a1c8"]]


def test_pikpak_micro_batch_failure_switches_to_single_relay_before_direct_source(tmp_path, monkeypatch):
    from src.providers.pikpak import PikPakProvider, PikPakSession

    prov = PikPakProvider()
    single_relay_used = []
    direct_source_used = []

    async def fail_plan(self, relay_cfg, items, *, round_idx=0):
        raise ProviderFailure("DOWNLOAD_FAILED", "Relay batch-plan request failed (ReadTimeout)")

    async def fake_create_share(self, s, fid):
        return "sh_single", ""

    async def fake_acquire_single(self, relay_cfg, fid, fsize, sh_id, pw, attempt_idx=0):
        single_relay_used.append(fid)
        sess = PikPakSession({"access_token": "SINGLE_RELAY_AT", "refresh_token": "SINGLE_RELAY_RT"})
        setattr(sess, "relay_account_id", "relay_single_1")
        return sess, "Single Relay #1"

    async def fake_restore_single(self, relay_s, sh_id, pw, fid, progress, *, timeout=90.0):
        return f"rf_single_{fid}"

    async def fake_file_info(self, s, file_id):
        if not str(file_id).startswith("rf_"):
            direct_source_used.append(file_id)
        return {
            "id": file_id,
            "name": f"{file_id}.mp4",
            "size": 1024,
            "links": {"application/octet-stream": {"url": f"https://dl-z01a-0050.mypikpak.com/download/?fid={file_id}"}},
        }

    async def fake_download_urls(self, urls, dest, progress, file_ref):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"RELAYED_OK")
        return dest

    async def fake_batch_op(self, s, op, ids, body=None):
        return {}

    monkeypatch.setattr(PikPakProvider, "_plan_relay_micro_batch", fail_plan)
    monkeypatch.setattr(PikPakProvider, "_create_share", fake_create_share)
    monkeypatch.setattr(PikPakProvider, "_acquire_relay_session", fake_acquire_single)
    monkeypatch.setattr(PikPakProvider, "_restore_to_relay", fake_restore_single)
    monkeypatch.setattr(PikPakProvider, "_file_info", fake_file_info)
    monkeypatch.setattr(PikPakProvider, "_download_urls", fake_download_urls)
    monkeypatch.setattr(PikPakProvider, "_batch", fake_batch_op)

    job = JobState("pp-mb-to-single", {
        "source": {
            "provider": "pikpak",
            "credentials": {"access_token": "SRC_AT", "refresh_token": "SRC_RT"},
            "relayConfig": {
                "enabled": True,
                "mode": "vaultbox_server",
                "api_base_url": "https://relay.example",
                "credentials": {"access_token": "LIC", "device_id": "d1"},
            },
            "items": [
                {"id": "f1", "name": "a.mp4", "size": 500_000_000},
                {"id": "f2", "name": "b.mp4", "size": 500_000_000},
            ],
        },
        "target": {"provider": "drive", "folder": {"id": "root"}},
        "options": {},
    })
    # Reset custom hook check by ensuring _create_share/_acquire_relay_session/_restore_to_relay on class don't bypass coordinator:
    monkeypatch.setattr(PikPakProvider, "_has_custom_single_relay_hooks", lambda self: False)

    out = asyncio.run(prov.download_file(
        {"access_token": "SRC_AT", "refresh_token": "SRC_RT"},
        {"id": "f1", "name": "a.mp4", "size": 500_000_000},
        tmp_path,
        job,
    ))
    assert out.read_bytes() == b"RELAYED_OK"
    assert single_relay_used == ["f1"]
    assert direct_source_used == []


def test_pikpak_rotated_refresh_token_recovers_via_desktop_live_sync(monkeypatch):
    from src.providers.pikpak import (
        PikPakSession,
        WEB_CLIENT_ID,
        _LIVE_PIKPAK_TOKENS,
        _track_pikpak_job,
        apply_live_credentials_sync,
    )

    _LIVE_PIKPAK_TOKENS.clear()
    seen_client_ids: list[str] = []

    class FakeResp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    class FakeApiClient:
        async def post(self, url, json=None, **kwargs):
            seen_client_ids.append(str((json or {}).get("client_id") or ""))
            # Simulate PikPak rejecting stale single-use refresh_token rotated earlier by Desktop App
            return FakeResp(400, {"error": "invalid_grant", "error_description": "refresh token revoked"})

        async def request(self, method, url, headers=None, **kwargs):
            auth = str((headers or {}).get("Authorization") or "")
            if "DESKTOP_FRESH_AT" in auth:
                return FakeResp(200, {"ok": True, "files": []})
            return FakeResp(401, {"error": "unauthenticated"})

    monkeypatch.setattr(PikPakSession, "_api_client", staticmethod(lambda: FakeApiClient()))

    job = JobState("pp-live-token-sync", {
        "source": {
            "provider": "pikpak",
            "accountId": "0e54be42aaf0a2f0",
            "credentials": {
                "account_id": "0e54be42aaf0a2f0",
                "access_token": "STALE_AT_FROM_START",
                "refresh_token": "STALE_RT_ROTATED_BY_DESKTOP",
                "aud": WEB_CLIENT_ID,
                "source": "direct browser login",
            },
        },
        "target": {"provider": "drive", "folder": {"id": "root"}},
        "options": {},
    })
    _track_pikpak_job(job)

    async def _simulate_desktop_push():
        for _ in range(30):
            await asyncio.sleep(0.05)
            req = job.view().get("authRefreshRequest")
            if isinstance(req, dict) and req.get("accountId") == "0e54be42aaf0a2f0":
                apply_live_credentials_sync(job, {
                    "provider": "pikpak",
                    "accountId": "0e54be42aaf0a2f0",
                    "credentials": {
                        "account_id": "0e54be42aaf0a2f0",
                        "access_token": "DESKTOP_FRESH_AT",
                        "refresh_token": "DESKTOP_FRESH_RT",
                        "aud": WEB_CLIENT_ID,
                    },
                })
                return True
        return False

    async def _run():
        pusher = asyncio.create_task(_simulate_desktop_push())
        s = PikPakSession(job.payload["source"]["credentials"])
        res = await s.req("GET", "https://api-drive.mypikpak.com/drive/v1/about")
        pushed = await pusher
        assert pushed is True
        assert res == {"ok": True, "files": []}
        assert job.view().get("authRefreshRequest") is None
        # Web aud tried WEB_CLIENT_ID first, then fallback CLIENT_ID, before seamlessly pulling from Desktop!
        assert seen_client_ids[0] == WEB_CLIENT_ID
        assert len(seen_client_ids) == 2

    asyncio.run(_run())
    _LIVE_PIKPAK_TOKENS.clear()


def test_auto_skip_case_sensitive_and_size_aware_for_cloud_targets(tmp_path, monkeypatch):
    """Cloud targets (e.g. Drive/PikPak) must distinguish case-only filename variants like
    2(1).MP4 vs 2(1).mp4 and must not skip 0-byte or size-mismatched target files."""
    dirs = {
        "input": tmp_path / "input",
        "work": tmp_path / "work",
        "output": tmp_path / "output",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    downloaded_ids = []
    uploaded_names = []

    class FakeSource:
        async def list_files(self, credentials, path_or_id):
            return {
                "items": [
                    {"id": "f_upper", "name": "2(1).MP4", "type": "file", "size": 15},
                    {"id": "f_lower", "name": "2(1).mp4", "type": "file", "size": 58},
                    {"id": "f_zero", "name": "broken.mp4", "type": "file", "size": 30},
                    {"id": "f_mismatch", "name": "partial.mp4", "type": "file", "size": 40},
                    {"id": "f_done", "name": "exact.mp4", "type": "file", "size": 25},
                ]
            }

        async def download_file(self, credentials, file_ref, dest_dir: Path, progress: JobState):
            downloaded_ids.append(file_ref["id"])
            dest_dir.mkdir(parents=True, exist_ok=True)
            out = dest_dir / file_ref["name"]
            out.write_bytes(b"x" * int(file_ref["size"]))
            return out

    class FakeDriveTarget:
        async def list_files(self, credentials, path_or_id):
            if path_or_id in ("/", "dest_root"):
                return {
                    "items": [
                        {"id": "t_upper", "name": "2(1).MP4", "type": "file", "size": 15},
                        {"id": "t_zero", "name": "broken.mp4", "type": "file", "size": 0},
                        {"id": "t_mismatch", "name": "partial.mp4", "type": "file", "size": 12},
                        {"id": "t_done", "name": "exact.mp4", "type": "file", "size": 25},
                    ]
                }
            return {"items": []}

        async def upload_file(self, credentials, local_path: Path, target_ref, progress: JobState):
            uploaded_names.append(local_path.name)
            return {"ok": True}

    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "pikpak", FakeSource())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", FakeDriveTarget())

    payload = {
        "source": {
            "provider": "pikpak",
            "items": [{"id": "src_root", "name": "RootFolder", "type": "folder", "is_folder": True}],
        },
        "target": {"provider": "drive", "folder": {"id": "dest_root", "path": "/Dest"}},
        "options": {
            "transfer_strategy": "file_by_file",
            "auto_skip": True,
            "preserveFolderStructure": False,
            "cleanupAfterFinish": True,
            "download_concurrency": 1,
            "upload_concurrency": 1,
        },
    }
    job = JobState("test-auto-skip-case-and-size", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    # 2(1).MP4 (15B) and exact.mp4 (25B) match -> skipped.
    # 2(1).mp4 (58B), broken.mp4 (0B at target), partial.mp4 (size mismatch 12 vs 40) -> NOT skipped!
    assert sorted(downloaded_ids) == ["f_lower", "f_mismatch", "f_zero"]
    assert sorted(uploaded_names) == ["2(1).mp4", "broken.mp4", "partial.mp4"]
    assert job.files_skipped == 2
    assert job.files_uploaded == 3


def test_auto_skip_record_uploaded_does_not_skip_case_variant_in_same_run(tmp_path, monkeypatch):
    """Uploading 2(1).MP4 in file_by_file must not cause pre-upload Auto-Skip to skip 2(1).mp4."""
    dirs = {
        "input": tmp_path / "input",
        "work": tmp_path / "work",
        "output": tmp_path / "output",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    uploaded_names = []

    class FakeSource:
        async def list_files(self, credentials, path_or_id):
            return {
                "items": [
                    {"id": "f_upper", "name": "2(1).MP4", "type": "file", "size": 15},
                    {"id": "f_lower", "name": "2(1).mp4", "type": "file", "size": 58},
                ]
            }

        async def download_file(self, credentials, file_ref, dest_dir: Path, progress: JobState):
            dest_dir.mkdir(parents=True, exist_ok=True)
            out = dest_dir / file_ref["name"]
            out.write_bytes(b"y" * int(file_ref["size"]))
            return out

    class FakeDriveTarget:
        async def list_files(self, credentials, path_or_id):
            return {"items": []}

        async def upload_file(self, credentials, local_path: Path, target_ref, progress: JobState):
            uploaded_names.append(local_path.name)
            return {"ok": True}

    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda job_id: dirs)
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "pikpak", FakeSource())
    monkeypatch.setitem(transfer_job_mod.PROVIDERS, "drive", FakeDriveTarget())

    payload = {
        "source": {
            "provider": "pikpak",
            "items": [{"id": "src_root", "name": "RootFolder", "type": "folder", "is_folder": True}],
        },
        "target": {"provider": "drive", "folder": {"id": "dest_root", "path": "/Dest"}},
        "options": {
            "transfer_strategy": "file_by_file",
            "auto_skip": True,
            "preserveFolderStructure": False,
            "cleanupAfterFinish": True,
            "download_concurrency": 1,
            "upload_concurrency": 1,
        },
    }
    job = JobState("test-auto-skip-same-run-case-variant", payload)
    asyncio.run(run_transfer(job))

    assert job.status == "completed"
    assert uploaded_names == ["2(1).MP4", "2(1).mp4"]
    assert job.files_uploaded == 2
    assert job.files_skipped == 0


def test_pikpak_relay_does_not_permanently_ban_on_transient_internal_error(tmp_path, monkeypatch):
    """Transient PikPak 'Internal service error' rotates within the file without banning the relay for later files."""
    from src.providers.pikpak import PikPakProvider, PikPakSession
    from src.providers.base import ProviderFailure

    prov = PikPakProvider()
    job = JobState("pp-transient-err", {
        "source": {
            "provider": "pikpak",
            "credentials": {"access_token": "SRC_AT", "refresh_token": "SRC_RT"},
            "relayConfig": {
                "enabled": True,
                "mode": "vaultbox_server",
                "api_base_url": "https://relay.example",
                "credentials": {"access_token": "LIC", "device_id": "d1"},
            },
            "items": [{"id": "f1", "name": "f1.mp4", "size": 1000}],
        },
        "target": {"provider": "drive", "folder": {"id": "root"}},
        "options": {},
    })

    attempts = []

    async def fake_share(self, s, fid):
        return "share1", ""

    async def fake_acquire(self, relay_cfg, file_id, file_size, share_id, pass_code, attempt_idx=0):
        excluded = set(relay_cfg.get("_exclude_account_ids") or [])
        chosen = "acc_ok" if "acc_transient" in excluded else "acc_transient"
        attempts.append((attempt_idx, chosen, sorted(excluded)))
        sess = PikPakSession({"access_token": "AT", "refresh_token": "RT", "device_id": "dev"})
        sess.relay_account_id = chosen
        return sess, chosen

    async def fake_restore(self, relay_s, share_id, pass_code, fid, progress, *, timeout=90.0):
        if getattr(relay_s, "relay_account_id", "") == "acc_transient":
            raise ProviderFailure("DOWNLOAD_FAILED", "Internal service error, please try again later")
        return "rf_1"

    async def fake_file_info(self, s, fid):
        return {"id": fid, "name": "f1.mp4", "size": 1000, "links": {"application/octet-stream": {"url": "https://cdn.example/f1.mp4"}}}

    async def fake_dl(self, urls, dest, progress, file_ref):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"ok")
        return dest

    async def fake_cleanup(self, relay_s, ids):
        return True

    monkeypatch.setattr(PikPakProvider, "_create_share", fake_share)
    monkeypatch.setattr(PikPakProvider, "_acquire_relay_session", fake_acquire)
    monkeypatch.setattr(PikPakProvider, "_restore_to_relay", fake_restore)
    monkeypatch.setattr(PikPakProvider, "_file_info", fake_file_info)
    monkeypatch.setattr(PikPakProvider, "_download_urls", fake_dl)
    monkeypatch.setattr(PikPakProvider, "_cleanup_relay_files", fake_cleanup)
    monkeypatch.setattr(PikPakProvider, "_has_custom_single_relay_hooks", lambda self: False)

    out = asyncio.run(prov._download_via_relay(
        {"access_token": "SRC_AT", "refresh_token": "SRC_RT"},
        {"id": "f1", "name": "f1.mp4", "size": 1000},
        tmp_path,
        job,
        job.payload["source"]["relayConfig"],
    ))
    assert out.read_bytes() == b"ok"
    assert attempts[0][1] == "acc_transient"
    assert attempts[1][1] == "acc_ok"
    assert "acc_transient" in attempts[1][2]
    assert "acc_transient" not in (getattr(job, "_excluded_pikpak_relay_ids", None) or set())


def test_pikpak_relay_stops_loop_on_server_no_space_409(tmp_path, monkeypatch):
    """When single-file relay gets 409 relay_no_account_with_enough_space and no leases are active, do not loop 5x."""
    import pytest
    from src.providers.pikpak import PikPakProvider
    from src.providers.base import ProviderFailure

    prov = PikPakProvider()
    job = JobState("pp-no-space-409", {
        "source": {
            "provider": "pikpak",
            "credentials": {"access_token": "SRC_AT", "refresh_token": "SRC_RT"},
            "relayConfig": {
                "enabled": True,
                "mode": "vaultbox_server",
                "api_base_url": "https://relay.example",
                "credentials": {"access_token": "LIC", "device_id": "d1"},
            },
            "items": [{"id": "f1", "name": "huge.mp4", "size": 7_000_000_000}],
        },
        "target": {"provider": "drive", "folder": {"id": "root"}},
        "options": {},
    })

    calls = 0

    async def fake_share(self, s, fid):
        return "share1", ""

    async def fail_no_space(self, relay_cfg, file_id, file_size, share_id, pass_code, attempt_idx=0):
        nonlocal calls
        calls += 1
        raise ProviderFailure(
            "DOWNLOAD_FAILED",
            "No pikpak relay account has enough free space for this item.",
            {"error_code": "relay_no_account_with_enough_space", "status_code": 409},
        )

    monkeypatch.setattr(PikPakProvider, "_create_share", fake_share)
    monkeypatch.setattr(PikPakProvider, "_acquire_relay_session", fail_no_space)
    monkeypatch.setattr(PikPakProvider, "_has_custom_single_relay_hooks", lambda self: False)

    with pytest.raises(ProviderFailure, match="No pikpak relay account"):
        asyncio.run(prov._download_via_relay(
            {"access_token": "SRC_AT", "refresh_token": "SRC_RT"},
            {"id": "f1", "name": "huge.mp4", "size": 7_000_000_000},
            tmp_path,
            job,
            job.payload["source"]["relayConfig"],
        ))
    assert calls == 1


def test_pikpak_rolling_coordinator_flushes_large_delete_immediately_and_syncs_quota(monkeypatch):
    """Large downloaded files (>= 512 MB) flush batchDelete immediately and report live relay quota on bucket finish."""
    from src.providers.pikpak import PikPakProvider, _PikPakRollingRelayCoordinator, _RelayBucketLease, _StagedRelayEntry, PikPakSession

    prov = PikPakProvider()
    coord = _PikPakRollingRelayCoordinator()
    relay_cfg = {
        "enabled": True,
        "mode": "vaultbox_server",
        "api_base_url": "https://relay.example",
        "cleanup_after_download": True,
        "credentials": {"access_token": "LIC", "device_id": "d1"},
    }
    deletes = []
    quota_calls = []

    async def fake_cleanup(self, relay_s, ids):
        deletes.append(list(ids))
        return True

    async def fake_probe(self, relay_s, acc_id):
        return {"relay_account_id": acc_id, "storage_used_bytes": 123, "storage_limit_bytes": 6_442_450_944}

    async def fake_release(self, relay_cfg, *, task_ids=None, reservation_ids=None, partial_releases=None, account_reports=None):
        quota_calls.append({
            "task_ids": list(task_ids or []),
            "reservation_ids": list(reservation_ids or []),
            "partial_releases": list(partial_releases or []),
            "account_reports": list(account_reports or []),
        })

    monkeypatch.setattr(PikPakProvider, "_cleanup_relay_files", fake_cleanup)
    monkeypatch.setattr(PikPakProvider, "_probe_relay_quota", fake_probe)
    monkeypatch.setattr(PikPakProvider, "_release_server_quota", fake_release)

    sess = PikPakSession({"access_token": "R_AT", "refresh_token": "R_RT", "device_id": "d_r"})
    lease = _RelayBucketLease(
        relay_session=sess,
        relay_label="Storage 1",
        relay_account_id="acc_1",
        task_id="task_1",
        reservation_id="res_1",
        cleanup_after_download=True,
        active_source_fids={"f1", "f2"},
        source_names_by_fid={"f1": "a.mp4", "f2": "b.mp4"},
    )
    coord._leases.append(lease)
    coord._staged["f1"] = _StagedRelayEntry(source_fid="f1", relay_fid="rf1", relay_session=sess, relay_label="Storage 1", lease=lease, relay_account_id="acc_1", file_size=700_000_000)
    coord._staged["f2"] = _StagedRelayEntry(source_fid="f2", relay_fid="rf2", relay_session=sess, relay_label="Storage 1", lease=lease, relay_account_id="acc_1", file_size=700_000_000)

    async def _run():
        await coord.release_entry(prov, "f1", relay_cfg)
        await coord.release_entry(prov, "f2", relay_cfg)

    asyncio.run(_run())
    assert deletes == [["rf1"], ["rf2"]]
    assert quota_calls[0]["partial_releases"] == [{"task_id": "task_1", "reservation_id": "res_1", "released_bytes": 700_000_000}]
    assert quota_calls[1]["task_ids"] == ["task_1"]
    assert quota_calls[1]["account_reports"] == [{"relay_account_id": "acc_1", "storage_used_bytes": 123, "storage_limit_bytes": 6_442_450_944}]


def test_pikpak_relay_refresh_sends_browser_ua_and_does_not_poison_d1_on_200_heal_failure(monkeypatch):
    from src.providers.pikpak import PikPakSession
    import httpx

    seen_auth_headers = []
    quota_release_calls = []

    class FakeClient:
        async def post(self, url, *, json=None, headers=None, timeout=None):
            u = str(url)
            if "/v1/auth/token" in u:
                seen_auth_headers.append(dict(headers or {}))
                return httpx.Response(400, json={"error": "invalid_grant"})
            if "/api/pikpak-relay/session-heal" in u:
                return httpx.Response(200, json={"ok": False, "healed": False, "reason": "captcha_required"})
            if "/api/pikpak-relay/quota/release" in u:
                quota_release_calls.append(dict(json or {}))
                return httpx.Response(200, json={"ok": True})
            raise AssertionError(f"Unexpected URL: {u}")

    fake = FakeClient()
    monkeypatch.setattr(PikPakSession, "_api_client", staticmethod(lambda: fake))
    monkeypatch.setattr("src.providers.pikpak.shared_client", lambda *a, **k: fake)

    sess = PikPakSession({
        "access_token": "expired-at",
        "refresh_token": "revoked-rt",
        "device_id": "wdi10.abcdef1234567890abcdef1234567890",
        "source": "vaultbox_server_relay",
    })
    sess.relay_account_id = "acc_test"
    sess._relay_cfg = {
        "mode": "vaultbox_server",
        "api_base_url": "https://relay.example",
        "credentials": {"access_token": "LIC", "device_id": "dev1"},
    }
    ok = asyncio.run(sess.refresh())
    assert ok is False
    assert seen_auth_headers, "Expected /v1/auth/token calls"
    assert "Chrome/" in seen_auth_headers[0].get("User-Agent", "")
    assert seen_auth_headers[0].get("X-Device-Id") == "abcdef1234567890abcdef1234567890"
    assert quota_release_calls == [], "Must not overwrite D1 with auth_expired when /session-heal returned 200"


def test_pikpak_ram_refresh_syncs_new_refresh_token_to_cloudflare_with_retry(monkeypatch):
    from src.providers.pikpak import PikPakSession
    import httpx

    sync_attempts = []

    class FakeClient:
        async def post(self, url, *, json=None, headers=None, timeout=None):
            u = str(url)
            if "/v1/auth/token" in u:
                return httpx.Response(200, json={
                    "access_token": "ram-new-at",
                    "refresh_token": "ram-new-rt",
                    "sub": "u123",
                })
            if "/api/pikpak-relay/session-sync" in u:
                sync_attempts.append(dict(json or {}))
                if len(sync_attempts) == 1:
                    return httpx.Response(502, text="bad gateway")
                return httpx.Response(200, json={"ok": True, "updated_sessions": 1})
            raise AssertionError(f"Unexpected URL: {u}")

    fake = FakeClient()
    monkeypatch.setattr(PikPakSession, "_api_client", staticmethod(lambda: fake))
    monkeypatch.setattr("src.providers.pikpak.shared_client", lambda *a, **k: fake)

    sess = PikPakSession({
        "access_token": "old-at",
        "refresh_token": "old-rt",
        "device_id": "11223344556677889900aabbccddeeff",
        "source": "vaultbox_server_relay",
    })
    sess.relay_account_id = "acc_sync_1"
    sess._relay_cfg = {
        "mode": "vaultbox_server",
        "api_base_url": "https://relay.example",
        "credentials": {"access_token": "LIC", "device_id": "dev1"},
    }
    ok = asyncio.run(sess.refresh())
    assert ok is True
    assert len(sync_attempts) == 2
    assert sync_attempts[-1]["session_updates"][0]["refresh_token"] == "ram-new-rt"
    assert sess.has_unsynced_server_tokens() is False


def test_terabox_create_folder_retries_transient_error_and_checks_existing():
    class Session:
        base = "https://www.terabox.com"

        def __init__(self, *, exists_after_error=False):
            self.exists_after_error = exists_after_error
            self.create_calls = 0
            self.refreshed = 0

        def params(self, **extra):
            return extra

        def headers(self):
            return {}

        async def bootstrap_tokens(self, *, force=False):
            self.refreshed += 1

        async def request_json(self, method, url, *, context, **kwargs):
            if context.startswith("create folder"):
                self.create_calls += 1
                if self.create_calls == 1:
                    raise ProviderFailure(
                        "UPLOAD_FAILED",
                        "TeraBox API error (create folder /photos/VAULTDATA: errno=5, server busy)",
                        {"errno": 5},
                    )
                return {}
            if context == "list /photos" and self.exists_after_error and self.create_calls >= 1:
                return {"list": [{"isdir": 1, "server_filename": "VAULTDATA", "path": "/photos/VAULTDATA"}]}
            return {"list": []}

    async def run():
        p = TeraBoxProvider()
        s1 = Session(exists_after_error=False)
        await p._create_folder(s1, "/photos/VAULTDATA")
        s2 = Session(exists_after_error=True)
        await p._create_folder(s2, "/photos/VAULTDATA")
        return s1.create_calls, s2.create_calls

    calls1, calls2 = asyncio.run(run())
    assert calls1 == 2
    assert calls2 == 1


def test_terabox_precreate_retries_verify_and_transient_errno():
    bodies = [
        {"errno": 400141, "errmsg": "need verify"},
        {"errno": 5, "errmsg": "server busy"},
        {"errno": 0, "uploadid": "up_ok"},
    ]

    class Response:
        status_code = 200
        text = ""
        cookies = {}

        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

    class Session:
        base = "https://www.terabox.com"
        jstoken = "j"
        cookies = {}

        def __init__(self):
            self.posts = 0
            self.refreshed = 0

        def params(self, **extra):
            return extra

        def headers(self):
            return {}

        def client(self):
            return self

        async def bootstrap_tokens(self, *, force=False):
            self.refreshed += 1
            self.jstoken = "fresh"

        async def post(self, *args, **kwargs):
            self.posts += 1
            return Response(bodies[self.posts - 1])

    s = Session()
    out = asyncio.run(
        TeraBoxProvider()._precreate_upload(
            s,
            "/photos/VAULTDATA/a.vbsplat",
            "/photos/VAULTDATA",
            10,
            {"chunks": ["x"], "file": "f", "slice": "s", "crc32": 1},
        )
    )
    assert out["uploadid"] == "up_ok"
    assert s.posts == 3
    assert s.refreshed == 1


def test_pikpak_pre_relayed_links_falls_back_to_direct_source_when_relay_exhausted(tmp_path, monkeypatch):
    """When a pre-relayed PikPak links item fails and Colab relay rotation also fails, it must fall back to direct source download."""
    from src.providers.links import LinksProvider
    from src.providers.pikpak import PikPakProvider, PikPakSession

    links_prov = LinksProvider()
    relay_attempts = []
    direct_calls = []

    async def fail_aria2(*args, **kwargs):
        raise ProviderFailure("DOWNLOAD_FAILED", "aria2c exited with code 23: relay CDN failed")

    async def fail_relay(self, credentials, file_ref, local_path, progress, relay_cfg):
        relay_attempts.append(file_ref["id"])
        raise ProviderFailure("DOWNLOAD_FAILED", "No pikpak relay account has enough free space", {"error_code": "relay_no_account_with_enough_space"})

    async def fake_file_info(self, s, file_id):
        direct_calls.append((s.access_token, file_id))
        return {
            "id": file_id,
            "name": "movie.mp4",
            "size": 12,
            "links": {"application/octet-stream": {"url": "https://cdn-src.mypikpak.com/download/?fid=orig_src_1"}},
        }

    async def fake_download_urls(self, urls, dest, progress, file_ref):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"DIRECT_SRC_OK")
        return dest

    monkeypatch.setattr(LinksProvider, "_ensure_deps", lambda self: asyncio.sleep(0))
    monkeypatch.setattr(LinksProvider, "_download_aria2", fail_aria2)
    monkeypatch.setattr(PikPakProvider, "_download_via_relay", fail_relay)
    monkeypatch.setattr(PikPakProvider, "_file_info", fake_file_info)
    monkeypatch.setattr(PikPakProvider, "_download_urls", fake_download_urls)

    job = JobState("pp-links-direct-fallback", {
        "source": {
            "provider": "links",
            "credentials": {},
            "relayConfig": {
                "enabled": True,
                "mode": "vaultbox_server",
                "api_base_url": "https://relay.example",
                "credentials": {"access_token": "LIC", "device_id": "d1"},
                "source_credentials": {"access_token": "SRC_AT", "refresh_token": "SRC_RT"},
            },
        },
        "target": {"provider": "drive", "folder": {"id": "root"}},
        "options": {},
    })
    item = {
        "id": "https://dl-z01a-0050.mypikpak.com/download/?fid=dead_relay",
        "path": "https://dl-z01a-0050.mypikpak.com/download/?fid=dead_relay",
        "name": "movie.mp4",
        "size": 12,
        "provider": "links",
        "urls": ["https://dl-z01a-0050.mypikpak.com/download/?fid=dead_relay"],
        "relay": {
            "used": True,
            "provider": "pikpak",
            "accountId": "relay_dead_1",
            "fileId": "rf_1",
            "sourceId": "orig_src_1",
        },
    }

    saved = asyncio.run(links_prov.download_file({}, item, tmp_path / "movie.mp4", job))
    assert saved.read_bytes() == b"DIRECT_SRC_OK"
    assert relay_attempts == ["orig_src_1"]
    assert direct_calls == [("SRC_AT", "orig_src_1")]
    assert any("Fallback to direct source" in line for line in job.logs)


def test_pikpak_pre_relayed_links_falls_back_to_direct_source_without_relay_config(tmp_path, monkeypatch):
    """If relayConfig is missing/disabled on a pre-relayed links item, still fall back to direct source when source credentials exist."""
    from src.providers.links import LinksProvider
    from src.providers.pikpak import PikPakProvider

    links_prov = LinksProvider()
    direct_calls = []

    async def fail_aria2(*args, **kwargs):
        raise ProviderFailure("DOWNLOAD_FAILED", "aria2c exited with code 22: HTTP 403")

    async def fail_relay(*args, **kwargs):
        raise AssertionError("relay should not be called when relayConfig is disabled")

    async def fake_file_info(self, s, file_id):
        direct_calls.append((s.access_token, file_id))
        return {
            "id": file_id,
            "name": "clip.mp4",
            "size": 10,
            "links": {"application/octet-stream": {"url": "https://cdn-src.mypikpak.com/download/?fid=src_2"}},
        }

    async def fake_download_urls(self, urls, dest, progress, file_ref):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"DIRECT_NO_CFG")
        return dest

    monkeypatch.setattr(LinksProvider, "_ensure_deps", lambda self: asyncio.sleep(0))
    monkeypatch.setattr(LinksProvider, "_download_aria2", fail_aria2)
    monkeypatch.setattr(PikPakProvider, "_download_via_relay", fail_relay)
    monkeypatch.setattr(PikPakProvider, "_file_info", fake_file_info)
    monkeypatch.setattr(PikPakProvider, "_download_urls", fake_download_urls)

    job = JobState("pp-links-direct-nocfg", {
        "source": {
            "provider": "links",
            "credentials": {"access_token": "SRC_AT_2", "refresh_token": "SRC_RT_2"},
        },
        "target": {"provider": "drive", "folder": {"id": "root"}},
        "options": {},
    })
    item = {
        "id": "https://dl-z01a-0050.mypikpak.com/download/?fid=dead_relay_2",
        "path": "https://dl-z01a-0050.mypikpak.com/download/?fid=dead_relay_2",
        "name": "clip.mp4",
        "size": 10,
        "provider": "links",
        "urls": ["https://dl-z01a-0050.mypikpak.com/download/?fid=dead_relay_2"],
        "relay": {"used": True, "provider": "pikpak", "accountId": "relay_1", "fileId": "rf_2", "sourceId": "src_2"},
    }

    saved = asyncio.run(links_prov.download_file({}, item, tmp_path / "clip.mp4", job))
    assert saved.read_bytes() == b"DIRECT_NO_CFG"
    assert direct_calls == [("SRC_AT_2", "src_2")]


def test_pikpak_already_relayed_item_falls_back_to_direct_source_on_failure(tmp_path, monkeypatch):
    """When PikPakProvider.download_file receives an already_relayed item that fails, it rotates/falls back to sourceId + source_credentials."""
    from src.providers.pikpak import PikPakProvider

    prov = PikPakProvider()
    calls = []

    async def fake_file_info(self, s, file_id):
        calls.append((s.access_token, file_id))
        if s.access_token == "RELAY_AT":
            raise ProviderFailure("DOWNLOAD_FAILED", "Relay CDN error")
        return {
            "id": file_id,
            "name": "doc.mp4",
            "size": 8,
            "links": {"application/octet-stream": {"url": "https://cdn-src.mypikpak.com/download/?fid=orig_3"}},
        }

    async def fail_relay(self, credentials, file_ref, local_path, progress, relay_cfg):
        raise ProviderFailure("DOWNLOAD_FAILED", "All relays failed")

    async def fake_download_urls(self, urls, dest, progress, file_ref):
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"SRC_RECOVERED")
        return dest

    monkeypatch.setattr(PikPakProvider, "_file_info", fake_file_info)
    monkeypatch.setattr(PikPakProvider, "_download_via_relay", fail_relay)
    monkeypatch.setattr(PikPakProvider, "_download_urls", fake_download_urls)

    job = JobState("pp-already-relayed-fallback", {
        "source": {
            "provider": "pikpak",
            "accountId": "relay_acc_1",
            "credentials": {"access_token": "RELAY_AT"},
            "relayConfig": {
                "enabled": True,
                "mode": "vaultbox_server",
                "source_credentials": {"access_token": "SRC_AT_3", "refresh_token": "SRC_RT_3"},
            },
        },
        "target": {"provider": "drive", "folder": {"id": "root"}},
        "options": {},
    })
    item = {
        "id": "rf_3",
        "name": "doc.mp4",
        "size": 8,
        "relay": {"used": True, "provider": "pikpak", "accountId": "relay_acc_1", "sourceId": "orig_3"},
    }

    saved = asyncio.run(prov.download_file({"access_token": "RELAY_AT"}, item, tmp_path, job))
    assert saved.read_bytes() == b"SRC_RECOVERED"
    assert calls == [("RELAY_AT", "rf_3"), ("SRC_AT_3", "orig_3")]
    assert "relay_acc_1" in (getattr(job, "_excluded_pikpak_relay_ids", None) or set())


def test_pikpak_direct_source_download_does_not_trigger_relay_128kbps_throttle_kill(tmp_path, monkeypatch):
    """Direct source downloads must not enforce the 128 KB/s relay throttle abort in aria2c."""
    from src.providers.links import LinksProvider
    from src.providers.pikpak import PikPakProvider

    prov = PikPakProvider()
    seen_min_bps = []

    async def fake_file_info(self, s, file_id):
        return {
            "id": file_id,
            "name": "slow_src.mp4",
            "size": 5,
            "links": {"application/octet-stream": {"url": "https://dl-z01a-0050.mypikpak.com/download/?fid=slow_src"}},
        }

    async def fake_run_aria2(self, cmd, dest_dir, progress, *, min_total_bps=0):
        seen_min_bps.append(min_total_bps)
        out = dest_dir / "slow_src.mp4"
        out.write_bytes(b"SLOW5")
        return [out]

    monkeypatch.setattr(PikPakProvider, "_file_info", fake_file_info)
    monkeypatch.setattr(LinksProvider, "_ensure_deps", lambda self: asyncio.sleep(0))
    monkeypatch.setattr(LinksProvider, "_run_aria2_cmd", fake_run_aria2)

    job = JobState("pp-direct-no-throttle-kill", {"source": {"provider": "pikpak"}, "options": {}})
    saved = asyncio.run(prov.download_file({"access_token": "SRC_AT"}, {"id": "f_slow", "name": "slow_src.mp4"}, tmp_path, job))
    assert saved.read_bytes() == b"SLOW5"
    assert seen_min_bps == [0]


def test_pikpak_relay_rotation_preserves_aria2_checkpoint_and_resumes_without_double_counting(tmp_path, monkeypatch):
    """When Relay 1 stalls after partial progress, Relay 2 resumes from the .aria2 checkpoint without restarting from 0 or double-counting bytes."""
    from src.providers.links import LinksProvider
    from src.providers.pikpak import PikPakProvider, PikPakSession

    prov = PikPakProvider()
    dest_file = tmp_path / "resume_movie.mp4"
    ctrl_file = Path(f"{dest_file}.aria2")
    attempt_urls = []
    cmds_seen = []

    async def fake_share(self, s, fid):
        return "sh_res", ""

    async def fake_acquire(self, relay_cfg, file_id, file_size, share_id, pass_code, attempt_idx=0):
        acc = f"acc_{attempt_idx}"
        sess = PikPakSession({"access_token": f"AT_{attempt_idx}", "refresh_token": "RT"})
        sess.relay_account_id = acc
        return sess, f"Storage {attempt_idx}"

    async def fake_restore(self, relay_s, share_id, pass_code, fid, progress, *, timeout=90.0):
        return f"rf_{getattr(relay_s, 'relay_account_id', '0')}"

    async def fake_file_info(self, s, file_id):
        return {
            "id": file_id,
            "name": "resume_movie.mp4",
            "size": 20 * 1024 * 1024,
            "links": {"application/octet-stream": {"url": f"https://dl-z01a-0050.mypikpak.com/download/?fid={file_id}"}},
        }

    async def fake_cleanup(self, relay_s, ids):
        return True

    class Stdout:
        def __init__(self, chunks):
            self.chunks = list(chunks)

        async def read(self, _n):
            return self.chunks.pop(0) if self.chunks else b""

    call_no = 0

    async def fake_exec(*cmd, stdout=None, stderr=None):
        nonlocal call_no
        call_no += 1
        cmds_seen.append(list(cmd))
        url_arg = cmd[-1]
        attempt_urls.append(url_arg)

        class Proc:
            pass

        p = Proc()
        if call_no == 1:
            # Relay 1 downloads 10 MiB, creates .aria2 checkpoint, then fails
            class Relay1Stdout(Stdout):
                async def read(self, _n):
                    dest_file.write_bytes(b"A" * 1024)
                    ctrl_file.write_bytes(b"ARIA2_CKPT")
                    return await super().read(_n)

            p.stdout = Relay1Stdout([b"[#1 10MiB/20MiB(50%) CN:4 DL:5MiB]\r", b""])
            p.returncode = 23

            async def wait():
                return 23

            p.wait = wait
            return p

        # Relay 2 (after same-URL resume attempt also fails on call_no==2) must see both dest_file and ctrl_file still intact!
        assert dest_file.is_file()
        assert ctrl_file.is_file()
        if call_no == 2:
            # Same-URL resume on rf_acc_0 also fails with 0 new bytes -> rotates to rf_acc_1
            p.stdout = Stdout([b"[#1b 10MiB/20MiB(50%) CN:4 DL:0B]\r", b""])
            p.returncode = 23

            async def wait2():
                return 23

            p.wait = wait2
            return p

        ctrl_file.unlink(missing_ok=True)
        dest_file.write_bytes(b"FULL_20MB_CONTENT")
        p.stdout = Stdout([
            b"[#2 10MiB/20MiB(50%) CN:4 DL:0B]\r",
            b"[#2 20MiB/20MiB(100%) CN:4 DL:8MiB]\r",
            b"",
        ])
        p.returncode = 0

        async def wait():
            return 0

        p.wait = wait
        return p

    monkeypatch.setattr(PikPakProvider, "_create_share", fake_share)
    monkeypatch.setattr(PikPakProvider, "_acquire_relay_session", fake_acquire)
    monkeypatch.setattr(PikPakProvider, "_restore_to_relay", fake_restore)
    monkeypatch.setattr(PikPakProvider, "_file_info", fake_file_info)
    monkeypatch.setattr(PikPakProvider, "_cleanup_relay_files", fake_cleanup)
    monkeypatch.setattr(PikPakProvider, "_has_custom_single_relay_hooks", lambda self: False)
    monkeypatch.setattr(LinksProvider, "_ensure_deps", lambda self: asyncio.sleep(0))
    monkeypatch.setattr("src.providers.links.asyncio.create_subprocess_exec", fake_exec)

    job = JobState("pp-ckpt-resume", {
        "source": {
            "provider": "pikpak",
            "credentials": {"access_token": "SRC_AT"},
            "relayConfig": {"enabled": True, "mode": "vaultbox_server", "api_base_url": "https://relay.example", "credentials": {"access_token": "LIC", "device_id": "d1"}},
        }
    })

    # Pre-seed an unrelated .part file to confirm _clean_partial_dest(preserve_aria2_checkpoint=True) removes .part while keeping .aria2
    part_file = Path(f"{dest_file}.part")
    part_file.write_bytes(b"OLD_PART")

    out = asyncio.run(prov._download_via_relay({"access_token": "SRC_AT"}, {"id": "src_f", "name": "resume_movie.mp4", "size": 20 * 1024 * 1024}, tmp_path, job, job.payload["source"]["relayConfig"]))
    assert out == dest_file
    assert out.read_bytes() == b"FULL_20MB_CONTENT"
    assert not part_file.exists()
    assert "--file-allocation=none" in cmds_seen[0]
    assert "--continue=true" in cmds_seen[-1]
    assert len(attempt_urls) == 3
    assert "rf_acc_0" in attempt_urls[0]
    assert "rf_acc_0" in attempt_urls[1]
    assert "rf_acc_1" in attempt_urls[2]
    # Bytes reported: 10 MiB from attempt 1 + 10 MiB new from attempt 2 = 20 MiB (never 30 MiB!)
    assert job.bytes_done == 20 * 1024 * 1024


def test_drive_api_oauth_401_triggers_live_sync_refresh_and_retries(monkeypatch, tmp_path):
    from src.providers.pikpak import apply_live_credentials_sync
    from src.providers.drive import _LIVE_DRIVE_TOKENS, _LIVE_DRIVE_TOKEN_SEQ, _track_drive_job

    _LIVE_DRIVE_TOKENS.clear()
    _LIVE_DRIVE_TOKEN_SEQ.clear()

    seen_tokens = []

    class Response:
        def __init__(self, status_code, payload=None, headers=None, text=""):
            self.status_code = status_code
            self._payload = payload or {}
            self.headers = headers or {}
            self.text = text

        def json(self):
            return self._payload

    class Client:
        async def request(self, method, url, headers=None, **kwargs):
            auth = (headers or {}).get("Authorization", "")
            seen_tokens.append(auth)
            if auth == "Bearer EXPIRED_TOK":
                return Response(401, text="Invalid Credentials")
            if method == "POST" and "uploadType=resumable" in str((kwargs.get("params") or {}).get("uploadType", "")):
                return Response(200, headers={"Location": "https://upload.test/resumable-oauth"})
            return Response(200, headers={"Location": "https://upload.test/resumable-oauth"}, payload={"id": "up_1", "name": "big.bin"})

        async def put(self, url, headers=None, **kwargs):
            auth = (headers or {}).get("Authorization", "")
            seen_tokens.append(auth)
            if auth == "Bearer EXPIRED_TOK":
                return Response(401, text="Invalid Credentials")
            if "bytes */" in str((headers or {}).get("Content-Range", "")):
                return Response(308, headers={"Range": "bytes=0--1"})
            return Response(200, payload={"id": "up_1", "name": "big.bin", "size": str(6 * 1024 * 1024)})

    monkeypatch.setattr(drive_mod.DriveProvider, "_client", lambda self: Client())

    creds = {
        "account_id": "gd_oauth_1",
        "auth_mode": "oauth",
        "access_token": "EXPIRED_TOK",
        "refresh_token": "RT",
        "cookies": {"SAPISID": "stale_cookie_should_be_ignored"},
    }
    job = JobState("drive-oauth-refresh", {"target": {"provider": "drive", "accountId": "gd_oauth_1", "credentials": creds}})
    _track_drive_job(job)

    provider = DriveProvider()
    assert provider._web_session(creds) is False

    big_file = tmp_path / "big.bin"
    big_file.write_bytes(b"x" * (6 * 1024 * 1024))

    async def scenario():
        async def responder():
            while not job.auth_refresh_request:
                await asyncio.sleep(0.01)
            assert job.auth_refresh_request["provider"] == "drive"
            assert job.auth_refresh_request["accountId"] == "gd_oauth_1"
            apply_live_credentials_sync(job, {
                "provider": "drive",
                "accountId": "gd_oauth_1",
                "credentials": {"auth_mode": "oauth", "access_token": "FRESH_TOK"},
            })

        task = asyncio.create_task(responder())
        out = await provider.upload_file(creds, big_file, {"id": "root"}, job)
        await task
        return out

    out = asyncio.run(scenario())
    assert out["id"] == "up_1"
    assert creds["access_token"] == "FRESH_TOK"
    assert "Bearer EXPIRED_TOK" in seen_tokens
    assert "Bearer FRESH_TOK" in seen_tokens


def test_drive_api_oauth_download_401_refreshes_and_retries(monkeypatch, tmp_path):
    from src.providers.pikpak import apply_live_credentials_sync
    from src.providers.drive import _LIVE_DRIVE_TOKENS, _LIVE_DRIVE_TOKEN_SEQ, _track_drive_job

    _LIVE_DRIVE_TOKENS.clear()
    _LIVE_DRIVE_TOKEN_SEQ.clear()

    class Response:
        def __init__(self, status_code, payload=None, text=""):
            self.status_code = status_code
            self._payload = payload or {}
            self.text = text

        def json(self):
            return self._payload

    class Client:
        async def request(self, method, url, headers=None, **kwargs):
            return Response(200, {"id": "f_dl", "name": "video.mp4", "mimeType": "video/mp4", "size": "4"})

    seen_dl_auth = []

    async def fake_stream_download(url, dest, progress, headers=None, cookies=None):
        auth = (headers or {}).get("Authorization", "")
        seen_dl_auth.append(auth)
        if auth == "Bearer EXPIRED_DL":
            raise drive_mod.ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "401", {"status": 401})
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"DATA")
        return dest

    monkeypatch.setattr(drive_mod.DriveProvider, "_client", lambda self: Client())
    monkeypatch.setattr(drive_mod, "stream_download", fake_stream_download)

    creds = {"account_id": "gd_oauth_dl", "auth_mode": "oauth", "access_token": "EXPIRED_DL"}
    job = JobState("drive-oauth-dl-refresh", {"source": {"provider": "drive", "accountId": "gd_oauth_dl", "credentials": creds}})
    _track_drive_job(job)

    async def scenario():
        async def responder():
            while not job.auth_refresh_request:
                await asyncio.sleep(0.01)
            apply_live_credentials_sync(job, {
                "provider": "drive",
                "accountId": "gd_oauth_dl",
                "credentials": {"auth_mode": "oauth", "access_token": "FRESH_DL"},
            })

        task = asyncio.create_task(responder())
        out = await DriveProvider().download_file(creds, {"id": "f_dl", "name": "video.mp4"}, tmp_path, job)
        await task
        return out

    dest = asyncio.run(scenario())
    assert dest.read_bytes() == b"DATA"
    assert seen_dl_auth == ["Bearer EXPIRED_DL", "Bearer FRESH_DL"]


def test_drive_oauth_replace_strips_id_prefix_and_web_refresh_ignores_oauth(monkeypatch, tmp_path):
    from src.providers.pikpak import apply_live_credentials_sync
    from src.providers.drive import _LIVE_DRIVE_TOKENS, _LIVE_DRIVE_TOKEN_SEQ

    _LIVE_DRIVE_TOKENS.clear()
    _LIVE_DRIVE_TOKEN_SEQ.clear()

    seen_urls = []
    seen_auth = []

    class Response:
        def __init__(self, status_code, payload=None, text=""):
            self.status_code = status_code
            self._payload = payload or {}
            self.text = text
            self.headers = {}

        def json(self):
            return self._payload

    class Client:
        async def request(self, method, url, headers=None, **kwargs):
            seen_urls.append((method, url))
            seen_auth.append((headers or {}).get("Authorization", ""))
            if method == "GET":
                return Response(200, {"id": "real_fid_99", "name": "clip.mp4", "mimeType": "video/mp4", "size": "10"})
            return Response(200, {"id": "real_fid_99", "name": "clip.mp4", "mimeType": "video/mp4", "size": "5"})

    monkeypatch.setattr(drive_mod.DriveProvider, "_client", lambda self: Client())

    provider = DriveProvider()
    oauth_creds = {"account_id": "gd_oauth_rep", "auth_mode": "oauth", "access_token": "OLD_TOK"}
    # Web session refresh must be a strict no-op for OAuth accounts and never inject cookies
    assert asyncio.run(provider._refresh_web_session(oauth_creds)) is False
    assert "cookies" not in oauth_creds

    # Syncing live token updates item-level credentials, target_credentials, pool credentials, and _LIVE_DRIVE_TOKENS
    cloned_item_creds = {"account_id": "gd_oauth_rep", "auth_mode": "oauth", "access_token": "OLD_TOK"}
    pool_creds = {"account_id": "gd_oauth_rep", "auth_mode": "oauth", "access_token": "OLD_TOK"}
    job = JobState("drive-oauth-replace", {
        "source": {
            "provider": "pikpak",
            "items": [{
                "id": "id:real_fid_99",
                "provider": "drive",
                "accountId": "gd_oauth_rep",
                "credentials": cloned_item_creds,
                "target_credentials": dict(cloned_item_creds),
            }],
        },
        "target": {"provider": "pikpak"},
        "options": {"vaultdata_pool": {"pool_account_id": "gd_oauth_rep", "credentials": pool_creds}},
    })
    apply_live_credentials_sync(job, {
        "provider": "drive",
        "accountId": "gd_oauth_rep",
        "credentials": {"auth_mode": "oauth", "access_token": "SYNCED_TOK"},
    })
    assert cloned_item_creds["access_token"] == "SYNCED_TOK"
    assert pool_creds["access_token"] == "SYNCED_TOK"

    # Even an unsynced dict copy for the same account picks up SYNCED_TOK from _LIVE_DRIVE_TOKENS
    local_file = tmp_path / "clip.mp4"
    local_file.write_bytes(b"12345")
    out = asyncio.run(provider.replace_file(oauth_creds, local_file, {"id": "id:real_fid_99", "name": "clip.mp4"}, job))
    assert out["id"] == "real_fid_99"
    assert all("id:real_fid_99" not in u for _, u in seen_urls)
    assert any(u.endswith("/files/real_fid_99") for _, u in seen_urls)
    assert seen_auth == ["Bearer SYNCED_TOK", "Bearer SYNCED_TOK"]


def test_drive_oauth_autonomous_direct_refresh_when_desktop_offline(monkeypatch):
    from src.providers.drive import _ACTIVE_DRIVE_JOBS, _LIVE_DRIVE_TOKENS, _LIVE_DRIVE_TOKEN_SEQ

    _LIVE_DRIVE_TOKENS.clear()
    _LIVE_DRIVE_TOKEN_SEQ.clear()
    _ACTIVE_DRIVE_JOBS.clear()

    token_posts = []

    class Response:
        def __init__(self, status_code, payload=None, text=""):
            self.status_code = status_code
            self._payload = payload or {}
            self.text = text
            self.headers = {}

        def json(self):
            return self._payload

    class Client:
        async def post(self, url, data=None, headers=None, **kwargs):
            assert url == "https://oauth2.googleapis.com/token"
            token_posts.append(dict(data or {}))
            return Response(200, {"access_token": "AUTO_COLAB_FRESH", "expires_in": 3600})

        async def get(self, url, headers=None, **kwargs):
            auth = (headers or {}).get("Authorization", "")
            if auth == "Bearer EXPIRED_1H":
                return Response(401, text="Token expired")
            assert auth == "Bearer AUTO_COLAB_FRESH"
            return Response(200, {"files": [{"id": "f1", "name": "ok.mp4", "mimeType": "video/mp4", "size": "12"}]})

    monkeypatch.setattr(drive_mod.DriveProvider, "_client", lambda self: Client())

    creds = {
        "account_id": "gd_auto_1h",
        "auth_mode": "oauth",
        "access_token": "EXPIRED_1H",
        "refresh_token": "1//REFRESH_LONG_LIVED",
        "client_id": "cid.apps.googleusercontent.com",
        "client_secret": "GOCSPX-secret",
    }
    listing = asyncio.run(DriveProvider().list_files(creds, "root"))
    assert len(listing["items"]) == 1
    assert creds["access_token"] == "AUTO_COLAB_FRESH"
    assert len(token_posts) == 1
    assert token_posts[0]["grant_type"] == "refresh_token"
    assert token_posts[0]["refresh_token"] == "1//REFRESH_LONG_LIVED"
    assert _LIVE_DRIVE_TOKENS["gd_auto_1h"]["access_token"] == "AUTO_COLAB_FRESH"


def test_colab_transfer_records_vaultdata_companion_copy_for_files_and_folders(tmp_path, monkeypatch):
    class CrossSource(base_mod.BaseProvider):
        name = "pikpak"

        async def validate_credentials(self, credentials):
            return {"ok": True}

        async def list_files(self, credentials, path_or_id):
            if path_or_id == "dir_src":
                return {
                    "items": [
                        {"id": "f_in_dir", "name": "clip.mp4", "type": "file", "size": 4, "parent_id": "dir_src"},
                        {"id": "vd_folder", "name": "VAULTDATA", "type": "folder"},
                    ]
                }
            return {"items": []}

        async def download_file(self, credentials, file_ref, local_path, progress):
            out = local_path / file_ref["name"] if local_path.is_dir() else local_path
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"data")
            return out

        async def upload_file(self, credentials, local_path, target_ref, progress):
            return {"ok": True}

    class CrossTarget(base_mod.BaseProvider):
        name = "drive"

        async def validate_credentials(self, credentials):
            return {"ok": True}

        async def download_file(self, credentials, file_ref, local_path, progress):
            return local_path

        async def upload_file(self, credentials, local_path, target_ref, progress):
            return {
                "id": f"gd_up_{local_path.name}",
                "name": local_path.name,
                "parents": ["gd_dest_folder"],
                "size": str(local_path.stat().st_size),
            }

    monkeypatch.setitem(PROVIDERS, "pikpak", CrossSource())
    monkeypatch.setitem(PROVIDERS, "drive", CrossTarget())
    monkeypatch.setattr(transfer_job_mod, "job_dirs", lambda jid: {
        "input": tmp_path / jid / "input",
        "output": tmp_path / jid / "output",
        "work": tmp_path / jid / "work",
    })
    for sub in ("input", "output", "work"):
        (tmp_path / "cross-file-co" / sub).mkdir(parents=True, exist_ok=True)
        (tmp_path / "cross-folder-co" / sub).mkdir(parents=True, exist_ok=True)

    # 1. Single-file cross-provider transfer records `transfer_copy`
    file_job = JobState("cross-file-co", {
        "source": {
            "provider": "pikpak",
            "accountId": "pp_a",
            "items": [{"id": "f_single", "name": "hero.mp4", "type": "file", "parent_id": "p_hero", "size": 4}],
        },
        "target": {"provider": "drive", "accountId": "gd_b", "folder": {"id": "gd_dest_folder"}},
        "options": {"cleanupAfterFinish": False},
    })
    asyncio.run(run_transfer(file_job))
    assert file_job.status == "completed", file_job.error
    assert len(file_job.metadata_carryovers) == 1
    co_file = file_job.metadata_carryovers[0]
    assert co_file["transform"] == "transfer_copy"
    assert co_file["src"]["provider"] == "pikpak"
    assert co_file["src"]["account_id"] == "pp_a"
    assert co_file["src"]["parent_id"] == "p_hero"
    assert co_file["src"]["file_id"] == "f_single"
    assert co_file["dst"]["provider"] == "drive"
    assert co_file["dst"]["account_id"] == "gd_b"
    assert co_file["dst"]["file_id"] == "gd_up_hero.mp4"

    # 2. Folder cross-provider transfer skips VAULTDATA subdir itself and records `transfer_copy` for `clip.mp4`
    folder_job = JobState("cross-folder-co", {
        "source": {
            "provider": "pikpak",
            "accountId": "pp_a",
            "items": [{"id": "dir_src", "name": "Album", "type": "folder"}],
        },
        "target": {"provider": "drive", "accountId": "gd_b", "folder": {"id": "gd_root"}},
        "options": {"cleanupAfterFinish": False},
    })
    asyncio.run(run_transfer(folder_job))
    assert folder_job.status == "completed", folder_job.error
    assert len(folder_job.metadata_carryovers) == 1
    co_dir = folder_job.metadata_carryovers[0]
    assert co_dir["transform"] == "transfer_copy"
    assert co_dir["src"]["file_id"] == "f_in_dir"
    assert co_dir["src"]["parent_id"] == "dir_src"
    assert co_dir["dst"]["file_id"] == "gd_up_clip.mp4"


def test_pornhub_viewkey_filename_resolution(tmp_path, monkeypatch):
    from src.providers.links import LinksProvider, extract_pornhub_viewkey, is_placeholder_link_name

    url = "https://fr.pornhub.com/view_video.php?viewkey=6b26c7cc22228"
    assert extract_pornhub_viewkey(url) == "6b26c7cc22228"
    assert extract_pornhub_viewkey("https://www.pornhub.com/view_video.php?viewkey=ph63abc123&pkey=1") == "ph63abc123"
    assert extract_pornhub_viewkey("https://example.com/view_video.php?viewkey=123") == ""
    assert is_placeholder_link_name("view_video.php", url) is True
    assert is_placeholder_link_name("view_video.php.mp4", url) is True

    provider = LinksProvider()

    meta_item = asyncio.run(provider.resolve_item_metadata({}, {"id": url, "name": "view_video.php"}))
    assert meta_item["name"] == "6b26c7cc22228.mp4"

    monkeypatch.setattr(LinksProvider, "_ensure_deps", classmethod(lambda cls: asyncio.sleep(0)))
    captured = {}

    async def fake_ytdlp(self, dl_url, dest_dir, name, progress, headers=None, cookies=None, proxy=None, can_retry=False):
        captured["url"] = dl_url
        captured["name"] = name
        out = dest_dir / (name or "fallback.mp4")
        out.write_bytes(b"mp4data")
        return [out]

    monkeypatch.setattr(LinksProvider, "_download_ytdlp", fake_ytdlp)

    job = JobState("ph-viewkey-dl", {"options": {}})
    file_ref = {"id": url, "name": "view_video.php"}
    res = asyncio.run(provider.download_file({}, file_ref, tmp_path, job))
    assert captured["name"] == "6b26c7cc22228.mp4"
    assert res.name == "6b26c7cc22228.mp4"
    assert file_ref["name"] == "6b26c7cc22228.mp4"


def test_pornhub_redirection_detected_falls_back_to_tor_proxy(tmp_path, monkeypatch):
    from src.providers.base import ProviderFailure
    from src.providers.links import LinksProvider

    provider = LinksProvider()
    monkeypatch.setattr(LinksProvider, "_ensure_deps", classmethod(lambda cls: asyncio.sleep(0)))
    monkeypatch.setattr(LinksProvider, "_ensure_tor_proxy", classmethod(lambda cls, progress=None: asyncio.sleep(0, result="socks5://127.0.0.1:9050")))
    newnym_calls = []

    async def fake_newnym(self, progress=None, proxy_hint=None):
        newnym_calls.append(proxy_hint)
        return True

    monkeypatch.setattr(LinksProvider, "_rotate_tor_newnym", fake_newnym)

    attempts = []

    async def fake_ytdlp(self, dl_url, dest_dir, name, progress, headers=None, cookies=None, proxy=None, can_retry=False):
        attempts.append(proxy)
        if proxy is None or len(attempts) == 2:
            raise ProviderFailure("DOWNLOAD_FAILED", "yt-dlp failed (exit code 1): ERROR: [PornHub] 6b26c7cc22228: Redirection detected; the video may be deleted or require login")
        out = dest_dir / (name or "6b26c7cc22228.mp4")
        out.write_bytes(b"mp4data")
        return [out]

    monkeypatch.setattr(LinksProvider, "_download_ytdlp", fake_ytdlp)

    job = JobState("ph-tor-fallback", {"options": {}})
    file_ref = {"id": "https://fr.pornhub.com/view_video.php?viewkey=6b26c7cc22228", "name": "6b26c7cc22228.mp4"}
    res = asyncio.run(provider.download_file({}, file_ref, tmp_path, job))
    assert res.name == "6b26c7cc22228.mp4"
    assert len(attempts) == 3
    assert attempts[0] is None
    assert attempts[1] is not None and "127.0.0.1:9050" in attempts[1]
    assert attempts[2] is not None and "127.0.0.1:9050" in attempts[2]
    assert len(newnym_calls) == 1





























