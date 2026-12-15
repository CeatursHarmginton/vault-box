from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import pytest

COLAB_ROOT = Path(__file__).resolve().parents[1]
if str(COLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(COLAB_ROOT))

from src.jobs.progress import JobCancelled, JobState  # noqa: E402
from src.jobs.session_refresh import (  # noqa: E402
    apply_session_cookie_refresh,
    extract_bunny_shield_expiry,
    extract_session_cookies_from_payload,
    is_bunny_shield_challenge,
)
from src.providers.links import LinksProvider  # noqa: E402


def _make_sample_json(*, bunny_exp: int, mid: str = "new-mid-123", ua: str = "Chrome/159.0.0.0") -> str:
    return json.dumps(
        {
            "name": "2026-07-28,03-17-1080p.mp4",
            "url": "https://cb.mediastrmx.com/hl/davika_mireen/2026-07-28,03-17/index.m3u8?expires=1999999999",
            "page_url": "https://striptube.cc/video/191836843/play",
            "page_title": "davika_mireen webcam show on Striptube free",
            "type": "hls",
            "provider": "links",
            "headers": {"User-Agent": ua, "Origin": "https://striptube.cc", "Referer": "https://striptube.cc/"},
            "cookies": (
                f"Confirmed18=true; mid={mid}; "
                f"bunny_shield=hash1#hash2#{bunny_exp}#1381#sig; "
                "bunny_shield_chk=hash2#1381; bunny_shield_id_151725=id123"
            ),
        }
    )


def test_is_bunny_shield_challenge_detection():
    challenge_html = """<!DOCTYPE html><html><head>
    <title>Establishing a secure connection ...</title>
    <script src="/.bunny-shield/assets/shield-challenge.js"></script>
    </head><body></body></html>"""
    assert is_bunny_shield_challenge(challenge_html, 403) is True
    assert is_bunny_shield_challenge(challenge_html, 200) is True

    valid_page_html = """<html>
    <iframe src="https://shield-templates-prod.b-cdn.net/151725/challenge.html"></iframe>
    <button id="play_button" data-video-id="200696612" data-token="tok_abc"></button>
    </html>"""
    assert is_bunny_shield_challenge(valid_page_html, 200) is False


def test_extract_session_cookies_rejects_expired_and_accepts_fresh():
    expired_ts = int(time.time()) - 120
    expired_json = _make_sample_json(bunny_exp=expired_ts)
    with pytest.raises(ValueError, match="hết hạn"):
        extract_session_cookies_from_payload({"raw_json": expired_json}, target_domain="striptube.cc")

    future_ts = int(time.time()) + 3600
    fresh_json = _make_sample_json(bunny_exp=future_ts, ua="Mozilla/5.0 CustomUA/159")
    res = extract_session_cookies_from_payload({"raw_json": fresh_json}, target_domain="striptube.cc")
    assert res["domain"] == "striptube.cc"
    assert res["user_agent"] == "Mozilla/5.0 CustomUA/159"
    assert res["bunny_expires"] == future_ts
    assert extract_bunny_shield_expiry(res["cookies"]) == future_ts


def test_apply_session_cookie_refresh_updates_all_matching_items():
    future_ts = int(time.time()) + 3600
    job = JobState(
        "job-bunny-1",
        {
            "source": {
                "provider": "links",
                "items": [
                    {
                        "id": "https://cb.mediastrmx.com/hl/a/index.m3u8",
                        "page_url": "https://striptube.cc/video/111/play",
                        "cookies": "Confirmed18=true; bunny_shield=old#old#1700000000#1#old",
                        "headers": {"User-Agent": "OldUA"},
                        "meta": {"page_url": "https://striptube.cc/video/111/play", "cookies": "bunny_shield=old"},
                    },
                    {
                        "id": "https://cb.mediastrmx.com/hl/b/index.m3u8",
                        "page_url": "https://striptube.cc/video/222/play",
                        "cookies": "bunny_shield=old2#old2#1700000000#1#old2",
                        "headers": {"User-Agent": "OldUA"},
                    },
                    {
                        "id": "https://example.com/other.mp4",
                        "page_url": "https://example.com/watch/333",
                        "cookies": "other=keep",
                    },
                ],
            }
        },
    )
    job.session_refresh_request = {"nonce": "abc", "domain": "striptube.cc"}
    job.step = "waiting_session_cookie"

    res = apply_session_cookie_refresh(
        job,
        {"raw_json": _make_sample_json(bunny_exp=future_ts, mid="fresh-mid", ua="FreshUA/160")},
    )
    assert res["domain"] == "striptube.cc"
    assert res["updatedItems"] == 2
    assert job.session_refresh_request is None
    assert job.step == "downloading"
    assert job.session_refresh_event.is_set()

    items = job.payload["source"]["items"]
    assert f"bunny_shield=hash1#hash2#{future_ts}#1381#sig" in items[0]["cookies"]
    assert items[0]["headers"]["User-Agent"] == "FreshUA/160"
    assert f"bunny_shield=hash1#hash2#{future_ts}#1381#sig" in items[0]["meta"]["cookies"]
    assert f"bunny_shield=hash1#hash2#{future_ts}#1381#sig" in items[1]["cookies"]
    assert items[2]["cookies"] == "other=keep"


def test_concurrent_resolve_pauses_once_and_shares_refreshed_cookie(monkeypatch):
    provider = LinksProvider()
    future_ts = int(time.time()) + 3600
    old_cookie = "Confirmed18=true; bunny_shield=old#old#1700000000#1#old"
    item1 = {
        "name": "v1.mp4",
        "url": "https://cb.mediastrmx.com/hl/v1/index.m3u8?expires=1700000000",
        "page_url": "https://striptube.cc/video/101/play",
        "cookies": old_cookie,
        "headers": {"User-Agent": "OldUA"},
        "meta": {"captured_at": 1700000000000},
    }
    item2 = {
        "name": "v2.mp4",
        "url": "https://cb.mediastrmx.com/hl/v2/index.m3u8?expires=1700000000",
        "page_url": "https://striptube.cc/video/202/play",
        "cookies": old_cookie,
        "headers": {"User-Agent": "OldUA"},
        "meta": {"captured_at": 1700000000000},
    }
    job = JobState("job-concurrent-bunny", {"source": {"provider": "links", "items": [item1, item2]}})

    challenge_html = '<!DOCTYPE html><html><head><title>Establishing a secure connection ...</title><script src="/.bunny-shield/assets/shield-challenge.js"></script></head></html>'

    async def fake_fetch_webpage(url, headers, progress, proxy=None, auto_proxy=True, session_cookies=None, post_data=None):
        ck = (session_cookies or {}).get("bunny_shield") or ""
        if f"#{future_ts}#" not in ck:
            return 403, challenge_html, url, None
        if "/api/video/101" in url:
            return 200, '<video><source src="https://da.mediastrmx.com/hl/v1/index.m3u8?expires=1999999999" /></video>', url, None
        if "/api/video/202" in url:
            return 200, '<video><source src="https://da.mediastrmx.com/hl/v2/index.m3u8?expires=1999999999" /></video>', url, None
        vid = "101" if "/101/" in url else "202"
        return 200, f'<button id="play_button" data-video-id="{vid}" data-token="tok_{vid}"></button>', url, None

    monkeypatch.setattr(provider, "_fetch_webpage", fake_fetch_webpage)

    async def runner():
        t1 = asyncio.create_task(provider._resolve_universal_page(item1["url"], item1, job))
        t2 = asyncio.create_task(provider._resolve_universal_page(item2["url"], item2, job))

        for _ in range(40):
            if job.session_refresh_request is not None:
                break
            await asyncio.sleep(0.02)
        assert job.session_refresh_request is not None
        assert job.session_refresh_request["domain"] == "striptube.cc"
        assert job.step == "waiting_session_cookie"

        apply_session_cookie_refresh(
            job,
            {"raw_json": _make_sample_json(bunny_exp=future_ts, mid="new-mid", ua="FreshUA/160")},
        )
        r1, r2 = await asyncio.gather(t1, t2)
        return r1, r2

    r1, r2 = asyncio.run(runner())
    assert "https://da.mediastrmx.com/hl/v1/index.m3u8" in r1[0]
    assert "https://da.mediastrmx.com/hl/v2/index.m3u8" in r2[0]
    assert f"#{future_ts}#" in r1[2]["Cookie"]
    assert f"#{future_ts}#" in r2[2]["Cookie"]
    assert r1[2]["User-Agent"] == "FreshUA/160"
    assert job.session_refresh_request is None


def test_cancel_while_waiting_bunny_shield_raises_cancelled(monkeypatch):
    provider = LinksProvider()
    item = {
        "name": "v1.mp4",
        "url": "https://striptube.cc/video/303/play",
        "page_url": "https://striptube.cc/video/303/play",
    }
    job = JobState("job-cancel-bunny", {"source": {"provider": "links", "items": [item]}})
    challenge_html = '<script src="/.bunny-shield/assets/shield-challenge.js"></script>'

    async def fake_fetch_webpage(url, headers, progress, proxy=None, auto_proxy=True, session_cookies=None, post_data=None):
        return 403, challenge_html, url, None

    monkeypatch.setattr(provider, "_fetch_webpage", fake_fetch_webpage)

    async def runner():
        t = asyncio.create_task(provider._resolve_universal_page(item["url"], item, job))
        for _ in range(40):
            if job.session_refresh_request is not None:
                break
            await asyncio.sleep(0.02)
        assert job.session_refresh_request is not None
        job.cancel = True
        job.session_refresh_event.set()
        with pytest.raises(JobCancelled):
            await t

    asyncio.run(runner())


def test_pop_failed_items_retries_mid_job_and_run_transfer_redownloads_failed(tmp_path, monkeypatch):
    from src.jobs import transfer_job as tj
    from src.jobs.job_manager import JobManager
    from src.jobs.session_refresh import pop_failed_items_for_refreshed_domains
    from src.providers.base import ProviderFailure

    future_ts = int(time.time()) + 3600
    old_cookie = "bunny_shield=old#old#1700000000#1#old"

    item1 = {
        "id": "https://cb.mediastrmx.com/hl/v1/index.m3u8?expires=1700000000",
        "path": "https://cb.mediastrmx.com/hl/v1/index.m3u8?expires=1700000000",
        "name": "v1.mp4",
        "page_url": "https://striptube.cc/video/101/play",
        "cookies": old_cookie,
        "provider": "links",
    }
    item2 = {
        "id": "https://cb.mediastrmx.com/hl/v2/index.m3u8?expires=1700000000",
        "path": "https://cb.mediastrmx.com/hl/v2/index.m3u8?expires=1700000000",
        "name": "v2.mp4",
        "page_url": "https://striptube.cc/video/202/play",
        "cookies": old_cookie,
        "provider": "links",
    }

    # 1. Test mid-job pop_failed_items_for_refreshed_domains
    job = JobState("job-pop-retry", {"source": {"provider": "links", "items": [dict(item1), dict(item2)]}})
    job.failed_items.append({"provider": "links", "id": item1["id"], "path": item1["path"], "name": "v1.mp4", "reason": "403"})
    job.files_failed = 1
    job.item_timings[f"links::{item1['id']}"] = {"status": "failed", "name": "v1.mp4"}

    apply_session_cookie_refresh(job, {"raw_json": _make_sample_json(bunny_exp=future_ts, ua="FreshUA/160")})
    retried = pop_failed_items_for_refreshed_domains(job, job.payload["source"])
    assert len(retried) == 1
    assert retried[0]["id"] == item1["id"]
    assert f"#{future_ts}#" in retried[0]["cookies"]
    assert job.failed_items == []
    assert job.files_failed == 0
    assert f"links::{item1['id']}" not in job.item_timings
    # Second call for same generation should return empty (no infinite loop)
    assert pop_failed_items_for_refreshed_domains(job, job.payload["source"]) == []

    # 2. Test full run_transfer: all fail -> resume with fresh cookie -> redownload all;
    #    and partial fail -> resume -> redownload ONLY failed item!
    downloaded_calls: list[str] = []
    uploaded_calls: list[str] = []

    class FakeLinks:
        def is_folder_link(self, url):
            return False

        async def download_file(self, creds, ref, dest_dir, progress):
            downloaded_calls.append(ref["name"])
            if f"#{future_ts}#" not in str(ref.get("cookies") or ""):
                raise ProviderFailure("LINK_EXPIRED", "Bunny Shield expired")
            out = Path(dest_dir) / ref["name"]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"video-bytes")
            return out

    class FakeTarget:
        async def upload_file(self, creds, local_path, target_ref, progress):
            uploaded_calls.append(Path(local_path).name)
            return {"id": Path(local_path).name, "name": Path(local_path).name}

        async def upload_folder(self, creds, local_root, target_ref, progress):
            for p in Path(local_root).rglob("*"):
                if p.is_file():
                    uploaded_calls.append(p.name)
            return {"ok": True}

    monkeypatch.setitem(tj.PROVIDERS, "links", FakeLinks())
    monkeypatch.setitem(tj.PROVIDERS, "drive", FakeTarget())
    monkeypatch.setattr(tj, "job_dirs", lambda jid: {
        "input": tmp_path / jid / "in",
        "output": tmp_path / jid / "out",
        "extracted": tmp_path / jid / "ext",
        "optimized": tmp_path / jid / "opt",
    })
    monkeypatch.setattr(tj, "_needs_download_batches", lambda *a, **kw: False)

    # All fail first, then resume with new JSON
    mgr = JobManager()
    payload = {
        "jobId": "job-all-fail-then-retry",
        "source": {"provider": "links", "items": [dict(item1), dict(item2)]},
        "target": {"provider": "drive", "credentials": {}, "folder": {"id": "root"}},
        "options": {},
    }
    fail_job = JobState(payload["jobId"], payload)
    mgr.jobs[fail_job.job_id] = fail_job
    asyncio.run(tj.run_transfer(fail_job))
    assert fail_job.status == "failed"
    assert len(fail_job.failed_items) == 2

    downloaded_calls.clear()
    uploaded_calls.clear()
    apply_session_cookie_refresh(fail_job, {"raw_json": _make_sample_json(bunny_exp=future_ts)})
    resumed_job = JobState(
        fail_job.job_id,
        {
            **fail_job.payload,
            "pre_completed_items": list(fail_job.completed_items),
        },
    )
    asyncio.run(tj.run_transfer(resumed_job))
    assert resumed_job.status == "completed"
    assert sorted(downloaded_calls) == ["v1.mp4", "v2.mp4"]
    assert sorted(uploaded_calls) == ["v1.mp4", "v2.mp4"]

    # Partial completion: v1 already completed, v2 failed -> resume downloads ONLY v2
    downloaded_calls.clear()
    uploaded_calls.clear()
    partial_job = JobState(
        "job-partial-resume",
        {
            "jobId": "job-partial-resume",
            "source": {"provider": "links", "items": [dict(item1), dict(item2)]},
            "target": {"provider": "drive", "credentials": {}, "folder": {"id": "root"}},
            "options": {},
            "pre_completed_items": [{"provider": "links", "id": item1["id"], "path": item1["path"], "name": "v1.mp4"}],
        },
    )
    apply_session_cookie_refresh(partial_job, {"raw_json": _make_sample_json(bunny_exp=future_ts)})
    asyncio.run(tj.run_transfer(partial_job))
    assert partial_job.status == "completed"
    assert downloaded_calls == ["v2.mp4"]
    assert uploaded_calls == ["v2.mp4"]


def test_seed_shared_domain_sessions_shares_one_json_cookie_with_plain_striptube_links(tmp_path, monkeypatch):
    from src.jobs import transfer_job as tj
    from src.jobs.session_refresh import seed_shared_domain_sessions_from_items

    future_ts = int(time.time()) + 3600
    json_item = {
        "id": "https://cb.mediastrmx.com/hl/sample/index.m3u8?expires=1999999999",
        "path": "https://cb.mediastrmx.com/hl/sample/index.m3u8?expires=1999999999",
        "name": "sample.mp4",
        "page_url": "https://striptube.cc/video/111/play",
        "headers": {"User-Agent": "FreshUA/160"},
        "cookies": f"Confirmed18=true; bunny_shield=h1#h2#{future_ts}#1381#sig",
        "provider": "links",
        "meta": {"captured_at": int(time.time() * 1000)},
    }
    plain1 = {
        "id": "https://striptube.cc/video/222/play",
        "path": "https://striptube.cc/video/222/play",
        "name": "striptube_222.mp4",
        "page_url": "https://striptube.cc/video/222/play",
        "cookies": "",
        "headers": {},
        "provider": "links",
    }
    plain2 = {
        "id": "https://striptube.cc/video/333/play",
        "path": "https://striptube.cc/video/333/play",
        "name": "striptube_333.mp4",
        "page_url": "https://striptube.cc/video/333/play",
        "cookies": "",
        "headers": {},
        "provider": "links",
    }

    job = JobState(
        "job-seed-1",
        {
            "jobId": "job-seed-1",
            "source": {"provider": "links", "items": [json_item, plain1, plain2]},
            "target": {"provider": "drive", "credentials": {}, "folder": {"id": "root"}},
            "options": {},
        },
    )
    cnt = seed_shared_domain_sessions_from_items(job, job.payload["source"]["items"])
    assert cnt == 2
    assert "striptube.cc" in job.shared_domain_cookies
    assert f"#{future_ts}#" in plain1["cookies"]
    assert f"#{future_ts}#" in plain2["cookies"]
    assert plain1["headers"]["User-Agent"] == "FreshUA/160"

    seen_cookies: list[str] = []

    class FakeLinks:
        def is_folder_link(self, url):
            return False

        async def download_file(self, creds, ref, dest_dir, progress):
            seen_cookies.append(str(ref.get("cookies") or ""))
            out = Path(dest_dir) / ref["name"]
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"ok")
            return out

    class FakeTarget:
        async def upload_folder(self, creds, local_root, target_ref, progress):
            return {"ok": True}

    monkeypatch.setitem(tj.PROVIDERS, "links", FakeLinks())
    monkeypatch.setitem(tj.PROVIDERS, "drive", FakeTarget())
    monkeypatch.setattr(tj, "job_dirs", lambda jid: {
        "input": tmp_path / jid / "in",
        "output": tmp_path / jid / "out",
        "extracted": tmp_path / jid / "ext",
        "optimized": tmp_path / jid / "opt",
    })
    monkeypatch.setattr(tj, "_needs_download_batches", lambda *a, **kw: False)

    asyncio.run(tj.run_transfer(job))
    assert job.status == "completed"
    assert len(seen_cookies) == 3
    assert all(f"#{future_ts}#" in ck for ck in seen_cookies)


