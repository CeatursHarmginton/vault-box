from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx

from src.jobs.progress import JobState
from src.jobs.transfer_job import _try_auto_refresh_target_session
from src.providers.base import ProviderFailure
from src.providers.pikpak import apply_live_credentials_sync
from src.providers.terabox import (
    TeraBoxProvider,
    TeraBoxSession,
    _LIVE_TERABOX_SESSIONS,
    sync_terabox_live_credentials,
)


class _DummyResp:
    def __init__(self, payload: dict[str, Any], status_code: int = 200, cookies: dict[str, str] | None = None, text: str = "") -> None:
        self._payload = payload
        self.status_code = status_code
        self.cookies = cookies or {}
        self.text = text

    def json(self) -> dict[str, Any]:
        return dict(self._payload)


def test_terabox_request_json_recovers_from_460030_dragdrop_via_bootstrap(monkeypatch):
    async def run() -> None:
        sess = TeraBoxSession({"cookies": {"ndus": "old-ndus"}, "jstoken": "old-js", "bdstoken": "b" * 32})
        calls: list[dict[str, Any]] = []

        class _FakeClient:
            def __init__(self) -> None:
                self.cookies = httpx.Cookies({"ndus": "old-ndus"})

            async def request(self, method: str, url: str, **kw: Any) -> _DummyResp:
                calls.append({"method": method, "url": url, "params": dict(kw.get("params") or {})})
                if len(calls) == 1:
                    return _DummyResp({"errno": 460030, "errmsg": "dragdrop"})
                return _DummyResp({"errno": 0, "path": "/test.jpg"})

            async def get(self, url: str, **kw: Any) -> _DummyResp:
                return _DummyResp(
                    {},
                    cookies={"ndus": "new-ndus"},
                    text='<script>var jsToken = "ABCDEF123456"; var bdstoken = "' + ("a" * 32) + '";</script>',
                )

        fake_client = _FakeClient()
        monkeypatch.setattr(sess, "client", lambda: fake_client)

        res = await sess.request_json(
            "POST",
            "https://www.terabox.com/api/create",
            context="upload create /test.jpg",
            params=sess.params(a="commit"),
        )
        assert res["errno"] == 0
        assert len(calls) == 2
        assert calls[0]["params"]["jsToken"] == "old-js"
        assert calls[1]["params"]["jsToken"] == "ABCDEF123456"

    asyncio.run(run())


def test_terabox_upload_file_refreshes_session_on_460030_create(tmp_path: Path, monkeypatch):
    async def run() -> None:
        local_file = tmp_path / "photo.jpg"
        local_file.write_bytes(b"hello-terabox")
        creds: dict[str, Any] = {
            "account_id": "tb-acc-1",
            "cookies": {"ndus": "old-ndus"},
            "jstoken": "old-js",
            "bdstoken": "a" * 32,
            "region_host": "https://www.terabox.com",
        }
        provider = TeraBoxProvider()
        sess = TeraBoxSession(creds)
        sess._api_client = httpx.AsyncClient(cookies=sess.cookies)
        sess._upload_client = httpx.AsyncClient(cookies=sess.cookies)

        async def fake_session(_creds: dict[str, Any]) -> TeraBoxSession:
            return sess

        async def fake_ensure_parent(_s: TeraBoxSession, parent: str, _rel: str) -> str:
            return parent

        async def fake_precreate(_s: TeraBoxSession, _rp: str, _p: str, _sz: int, _h: dict[str, Any], rtype: str = "2") -> dict[str, Any]:
            return {"errno": 0, "uploadid": "up-123"}

        async def fake_hosts(_s: TeraBoxSession) -> list[str]:
            return ["https://dm1-cdata.terabox.com"]

        async def fake_upload_parts(*args: Any, **kwargs: Any) -> None:
            return None

        create_attempts: list[str] = []

        async def fake_request_json(method: str, url: str, *, context: str, **kw: Any) -> dict[str, Any]:
            if "/api/create" in url:
                create_attempts.append(sess.jstoken)
                if len(create_attempts) == 1:
                    raise ProviderFailure("PROVIDER_NEEDS_VERIFY", f"TeraBox wants verification ({context}: errno=460030, dragdrop)", {"errno": 460030})
                return {"errno": 0, "fs_id": 999}
            return {"errno": 0}

        refresh_calls = 0

        async def fake_refresh_web_session(c: dict[str, Any]) -> bool:
            nonlocal refresh_calls
            refresh_calls += 1
            c["cookies"] = {"ndus": "fresh-ndus"}
            c["jstoken"] = "fresh-js"
            sess.apply_credentials(c)
            return True

        monkeypatch.setattr(provider, "_session", fake_session)
        monkeypatch.setattr(provider, "_ensure_relative_parent", fake_ensure_parent)
        monkeypatch.setattr(provider, "_precreate_upload", fake_precreate)
        monkeypatch.setattr(provider, "_upload_hosts", fake_hosts)
        monkeypatch.setattr(provider, "_upload_parts", fake_upload_parts)
        monkeypatch.setattr(provider, "_refresh_web_session", fake_refresh_web_session)
        monkeypatch.setattr(sess, "request_json", fake_request_json)

        job = JobState("tb-upload-460030", {"source": {}, "target": {"provider": "terabox"}})
        result = await provider.upload_file(creds, local_file, {"id": "/ZIP HOME"}, job)
        assert result["errno"] == 0
        assert refresh_calls == 1
        assert create_attempts == ["old-js", "fresh-js"]
        assert sess._api_client.cookies.get("ndus") == "fresh-ndus"
        await sess.aclose()

    asyncio.run(run())


def test_sync_job_credentials_updates_terabox_live_session():
    _LIVE_TERABOX_SESSIONS.pop("tb-sync-1", None)
    job = JobState(
        "tb-sync-job",
        {
            "source": {"provider": "links", "items": []},
            "target": {"provider": "terabox", "accountId": "tb-sync-1", "credentials": {"account_id": "tb-sync-1", "cookies": {"ndus": "old"}}},
        },
    )
    job.auth_refresh_request = {"provider": "terabox", "accountId": "tb-sync-1", "nonce": "n1"}
    ok = apply_live_credentials_sync(
        job,
        {
            "provider": "terabox",
            "accountId": "tb-sync-1",
            "credentials": {"account_id": "tb-sync-1", "cookies": {"ndus": "new-ndus"}, "jstoken": "new-js", "bdstoken": "c" * 32},
        },
    )
    assert ok is True
    assert job.auth_refresh_request is None
    assert job.payload["target"]["credentials"]["cookies"]["ndus"] == "new-ndus"
    assert _LIVE_TERABOX_SESSIONS["tb-sync-1"]["jstoken"] == "new-js"


def test_transfer_job_auto_refreshes_terabox_before_waiting_account(monkeypatch):
    async def run() -> None:
        from src.providers import PROVIDERS

        tb = PROVIDERS["terabox"]
        refreshed_called = 0

        async def fake_refresh(creds: dict[str, Any]) -> bool:
            nonlocal refreshed_called
            refreshed_called += 1
            creds["jstoken"] = "refreshed-js"
            return True

        monkeypatch.setattr(tb, "_refresh_web_session", fake_refresh)
        job = JobState("tb-auto-refresh", {"source": {}, "target": {"provider": "terabox", "credentials": {"account_id": "tb1"}}})
        target = job.payload["target"]
        exc = ProviderFailure("UPLOAD_FAILED", "TeraBox API error (upload create /a.jpg: errno=460030, dragdrop)", {"errno": 460030})

        assert await _try_auto_refresh_target_session(job, target, exc, attempt_gen=0) is True
        assert refreshed_called == 1
        assert target["credentials"]["jstoken"] == "refreshed-js"
        # Same generation should not loop infinitely if immediate retry still fails
        assert await _try_auto_refresh_target_session(job, target, exc, attempt_gen=0) is False
        # Next generation (or after a successful upload clears _auto_refreshed_attempt_gen) can refresh again
        job._auto_refreshed_attempt_gen = None
        assert await _try_auto_refresh_target_session(job, target, exc, attempt_gen=0) is True
        assert refreshed_called == 2

    asyncio.run(run())


def test_terabox_upload_file_recovers_from_errno10_superfile_failed(tmp_path: Path, monkeypatch):
    async def run() -> None:
        local_file = tmp_path / "video.mp4"
        local_file.write_bytes(b"mp4-payload")
        creds: dict[str, Any] = {
            "account_id": "tb-acc-10",
            "cookies": {"ndus": "ok-ndus"},
            "jstoken": "ok-js",
            "bdstoken": "a" * 32,
            "region_host": "https://www.terabox.com",
        }
        provider = TeraBoxProvider()
        sess = TeraBoxSession(creds)

        async def fake_session(_creds: dict[str, Any]) -> TeraBoxSession:
            return sess

        async def fake_ensure_parent(_s: TeraBoxSession, parent: str, _rel: str) -> str:
            return parent

        pre_count = 0

        async def fake_precreate(_s: TeraBoxSession, _rp: str, _p: str, _sz: int, _h: dict[str, Any], rtype: str = "2") -> dict[str, Any]:
            nonlocal pre_count
            pre_count += 1
            return {"errno": 0, "uploadid": f"up-{pre_count}"}

        async def fake_hosts(_s: TeraBoxSession) -> list[str]:
            return ["https://dm1-cdata.terabox.com", "https://dm2-cdata.terabox.com"]

        uploaded_rounds: list[tuple[str, str]] = []

        async def fake_upload_parts(_s: TeraBoxSession, host: str, _lp: Path, _rp: str, upload_id: str, *_args: Any) -> None:
            uploaded_rounds.append((host, upload_id))

        create_calls: list[str] = []

        async def fake_request_json(method: str, url: str, *, context: str, **kw: Any) -> dict[str, Any]:
            if "/api/create" in url:
                uid = str((kw.get("data") or {}).get("uploadid") or "")
                create_calls.append(uid)
                if uid == "up-1":
                    raise ProviderFailure("UPLOAD_FAILED", f"TeraBox API error ({context}: errno=10, create super file failed)", {"errno": 10})
                return {"errno": 0, "fs_id": 777}
            return {"errno": 0}

        monkeypatch.setattr(provider, "_session", fake_session)
        monkeypatch.setattr(provider, "_ensure_relative_parent", fake_ensure_parent)
        monkeypatch.setattr(provider, "_precreate_upload", fake_precreate)
        monkeypatch.setattr(provider, "_upload_hosts", fake_hosts)
        monkeypatch.setattr(provider, "_upload_parts", fake_upload_parts)
        monkeypatch.setattr(sess, "request_json", fake_request_json)

        job = JobState("tb-upload-errno10", {"source": {}, "target": {"provider": "terabox"}})
        result = await provider.upload_file(creds, local_file, {"id": "/ZIP HOME"}, job)
        assert result["errno"] == 0
        assert pre_count == 2
        assert uploaded_rounds == [
            ("https://dm1-cdata.terabox.com", "up-1"),
            ("https://dm2-cdata.terabox.com", "up-2"),
        ]
        assert create_calls == ["up-1", "up-1", "up-2"]
        await sess.aclose()

    asyncio.run(run())


def test_terabox_session_has_finite_timeouts_and_switches_host_on_read_timeout(tmp_path: Path, monkeypatch):
    import httpx
    from src.providers.terabox import TeraBoxProvider, TeraBoxSession

    async def run():
        creds = {"cookies": {"ndus": "ndus-ok"}, "jstoken": "js-1", "bdstoken": "bds-1"}
        sess = TeraBoxSession(creds, track_clients=False)
        api_to = sess.client().timeout
        up_to = sess.upload_client().timeout
        assert api_to.connect is not None and api_to.read is not None and api_to.write is not None and api_to.pool is not None
        assert up_to.connect is not None and up_to.read is not None and up_to.write is not None and up_to.pool is not None

        provider = TeraBoxProvider()
        local_file = tmp_path / "video.mp4__autotag.json"
        local_file.write_text('{"ok":true}', encoding="utf-8")

        async def fake_session(c):
            return sess

        async def fake_ensure_parent(s, parent, rel):
            return "/VAULTDATA"

        async def fake_hosts(s):
            return ["https://dm1-cdata.terabox.com", "https://dm2-cdata.terabox.com"]

        pre_idx = 0

        async def fake_precreate(s, remote_path, parent, size, hashes, rtype="2"):
            nonlocal pre_idx
            pre_idx += 1
            return {"errno": 0, "uploadid": f"up-{pre_idx}"}

        part_hosts: list[str] = []

        # Keep retry sleep fast
        orig_sleep = asyncio.sleep

        async def fast_sleep(_sec):
            await orig_sleep(0)

        monkeypatch.setattr(asyncio, "sleep", fast_sleep)

        async def fake_request_json(method: str, url: str, *, context: str, **kw: Any) -> dict[str, Any]:
            return {"errno": 0, "fs_id": 888}

        # Wrap real _upload_part exception handling by calling original _upload_part with mocked upload_client().post
        class _FakeResp:
            status_code = 200
            cookies: dict[str, str] = {}

            def json(self):
                return {"errno": 0}

        async def fake_post(url, **kw):
            part_hosts.append(url)
            if "dm1-cdata.terabox.com" in url:
                raise httpx.ReadTimeout("timed out")
            return _FakeResp()

        monkeypatch.setattr(sess.upload_client(), "post", fake_post)
        monkeypatch.setattr(provider, "_session", fake_session)
        monkeypatch.setattr(provider, "_ensure_relative_parent", fake_ensure_parent)
        monkeypatch.setattr(provider, "_precreate_upload", fake_precreate)
        monkeypatch.setattr(provider, "_upload_hosts", fake_hosts)
        monkeypatch.setattr(sess, "request_json", fake_request_json)

        job = JobState("tb-upload-timeout-switch", {"source": {}, "target": {"provider": "terabox"}})
        result = await provider.upload_file(creds, local_file, {"id": "/VAULTDATA"}, job)
        assert result["errno"] == 0
        assert any("dm1-cdata.terabox.com" in h for h in part_hosts)
        assert any("dm2-cdata.terabox.com" in h for h in part_hosts)
        await sess.aclose()

    asyncio.run(run())


def test_terabox_upload_file_refreshes_session_on_precreate_invalid_credentials(tmp_path: Path, monkeypatch):
    from src.providers.terabox import TeraBoxProvider, TeraBoxSession

    async def run() -> None:
        local_file = tmp_path / "clip.mp4__autotag.json"
        local_file.write_text('{"ok":true}', encoding="utf-8")
        creds: dict[str, Any] = {
            "account_id": "tb-acc-pre",
            "cookies": {"ndus": "stale-ndus"},
            "jstoken": "stale-js",
            "bdstoken": "a" * 32,
            "region_host": "https://www.terabox.com",
        }
        provider = TeraBoxProvider()
        sess = TeraBoxSession(creds, track_clients=False)

        async def fake_session(_creds: dict[str, Any]) -> TeraBoxSession:
            return sess

        async def fake_ensure_parent(_s: TeraBoxSession, parent: str, _rel: str) -> str:
            return parent

        async def fake_hosts(_s: TeraBoxSession) -> list[str]:
            return ["https://dm1-cdata.terabox.com"]

        async def fake_upload_parts(*args: Any, **kwargs: Any) -> None:
            return None

        pre_tokens: list[str] = []

        async def fake_precreate(_s: TeraBoxSession, _rp: str, _p: str, _sz: int, _h: dict[str, Any], rtype: str = "2") -> dict[str, Any]:
            pre_tokens.append(sess.jstoken)
            if len(pre_tokens) == 1:
                raise ProviderFailure("INVALID_PROVIDER_CREDENTIALS", "TeraBox session invalid (precreate)", {"errno": -6})
            return {"errno": 0, "uploadid": "up-pre-ok"}

        refresh_calls = 0

        async def fake_refresh_web_session(c: dict[str, Any]) -> bool:
            nonlocal refresh_calls
            refresh_calls += 1
            c["cookies"] = {"ndus": "fresh-ndus"}
            c["jstoken"] = "fresh-js"
            sess.apply_credentials(c)
            return True

        async def fake_request_json(method: str, url: str, *, context: str, **kw: Any) -> dict[str, Any]:
            return {"errno": 0, "fs_id": 1234}

        monkeypatch.setattr(provider, "_session", fake_session)
        monkeypatch.setattr(provider, "_ensure_relative_parent", fake_ensure_parent)
        monkeypatch.setattr(provider, "_precreate_upload", fake_precreate)
        monkeypatch.setattr(provider, "_upload_hosts", fake_hosts)
        monkeypatch.setattr(provider, "_upload_parts", fake_upload_parts)
        monkeypatch.setattr(provider, "_refresh_web_session", fake_refresh_web_session)
        monkeypatch.setattr(sess, "request_json", fake_request_json)

        job = JobState("tb-precreate-refresh", {"source": {}, "target": {"provider": "terabox"}})
        result = await provider.upload_file(creds, local_file, {"id": "/VAULTDATA"}, job)
        assert result["errno"] == 0
        assert refresh_calls == 1
        assert pre_tokens == ["stale-js", "fresh-js"]
        await sess.aclose()

    asyncio.run(run())
