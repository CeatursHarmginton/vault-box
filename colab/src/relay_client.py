from __future__ import annotations

import asyncio
import json
import random
import time
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

from .config import (
    COLAB_RELAY_FALLBACK_URL,
    COLAB_RELAY_ROOM_ID,
    COLAB_RELAY_TOKEN,
    COLAB_RELAY_URL,
    ENV_NAME,
    PUBLIC_URL,
)
from .jobs.job_manager import JobManager
from .ai_subtitles import (
    ColabAISetupRequest,
    ColabAISubtitleStreamRequest,
    ColabAITranslateRequest,
    colab_ai_cancel,
    colab_ai_health,
    colab_ai_setup,
    colab_ai_subtitles_stream,
    colab_ai_translate,
)

TERMINAL = {"completed", "failed", "cancelled", "error"}
IMMEDIATE_FLUSH_STATUSES = TERMINAL | {"interrupted", "waiting_confirmation", "waiting_target_account"}
PROGRESS_POLL_INTERVAL = 0.5
PROGRESS_MIN_SEND_INTERVAL = 1.0
VIEWER_BATCH_INTERVAL_SECONDS = 2.5
NO_VIEWER_BATCH_INTERVAL_SECONDS = 40.0
VIEWER_LOG_FLUSH_THRESHOLD = 40
NO_VIEWER_LOG_FLUSH_THRESHOLD = 150
STABLE_CONNECTION_SECONDS = 15.0
ACTIVE_JOB_KEEPALIVE_SECONDS = 45.0

def _normalize_relay_url(raw_url: str | None) -> str:
    raw = (raw_url or "").strip().rstrip("/")
    if not raw:
        return ""
    if "://" not in raw:
        raw = "https://" + raw
    parsed = urlsplit(raw)
    if not parsed.netloc:
        return ""
    scheme = parsed.scheme if parsed.scheme in {"http", "https"} else "https"
    return urlunsplit((scheme, parsed.netloc, "", "", "")).rstrip("/")


def _configured_relay_urls() -> list[str]:
    urls: list[str] = []
    for raw in (COLAB_RELAY_URL, COLAB_RELAY_FALLBACK_URL):
        norm = _normalize_relay_url(raw)
        if norm and norm not in urls:
            urls.append(norm)
    return urls


def _is_relay_fallback_trigger(exc: BaseException) -> bool:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is None:
        status = getattr(exc, "status_code", None)
    if status in {500, 502, 503, 504}:
        return True
    if status is not None and 400 <= int(status) < 500:
        return False
    msg = str(exc or "").lower()
    if any(code in msg for code in ("http 500", "http 502", "http 503", "http 504")):
        return True
    if any(
        kw in msg
        for kw in (
            "exceeded allowed",
            "durable objects",
            "free tier",
            "too many requests",
            "worker exceeded",
            "overloaded",
            "timed out",
            "timeout",
            "connection refused",
            "connection reset",
        )
    ):
        return True
    return isinstance(exc, (OSError, TimeoutError, asyncio.TimeoutError))


def _ws_url(base_url: str | None = None) -> str:
    raw = _normalize_relay_url(base_url if base_url is not None else COLAB_RELAY_URL)
    if not raw:
        return ""
    parsed = urlsplit(raw)
    scheme = "wss" if parsed.scheme == "https" else "ws"
    return urlunsplit((scheme, parsed.netloc, "/api/colab-relay/ws", f"room={quote(COLAB_RELAY_ROOM_ID)}&role=colab&token={quote(COLAB_RELAY_TOKEN)}", ""))


def _ingest_url(base_url: str | None = None) -> str:
    raw = _normalize_relay_url(base_url if base_url is not None else COLAB_RELAY_URL)
    if not raw or not COLAB_RELAY_ROOM_ID or not COLAB_RELAY_TOKEN:
        return ""
    parsed = urlsplit(raw)
    scheme = parsed.scheme if parsed.scheme in {"http", "https"} else "https"
    return urlunsplit((scheme, parsed.netloc, "/api/colab-relay/ingest", f"room={quote(COLAB_RELAY_ROOM_ID)}&token={quote(COLAB_RELAY_TOKEN)}", ""))


class _RelayRuntimeState:
    """Tracks viewer presence, adaptive HTTP batch interval, and shared HTTP client."""

    def __init__(self, ws: Any, base_url: str = "", http_client: Any = None, on_commands: Any = None) -> None:
        self.ws = ws
        self.base_url = _normalize_relay_url(base_url or COLAB_RELAY_URL)
        self.http_client = http_client
        self.on_commands = on_commands
        self.viewer_active: bool = False
        self.batch_interval: float = NO_VIEWER_BATCH_INTERVAL_SECONDS
        self.ingest_supported: bool = bool(_ingest_url(self.base_url))
        self.viewer_wake_event: asyncio.Event = asyncio.Event()
        self.command_grace_until: float = 0.0
        self.last_activity_sent_at: float = time.monotonic()

    def bump_command_grace(self, seconds: float = 10.0) -> None:
        self.command_grace_until = max(self.command_grace_until, time.monotonic() + max(0.0, seconds))
        self.viewer_wake_event.set()

    def set_viewer_active(self, active: bool, *, recommended_ms: Any = None) -> None:
        prev = self.viewer_active
        self.viewer_active = bool(active)
        if recommended_ms is not None:
            try:
                sec = float(recommended_ms) / 1000.0
                if sec >= 0.5:
                    self.batch_interval = min(60.0, max(1.0, sec))
            except (TypeError, ValueError):
                pass
        else:
            self.batch_interval = VIEWER_BATCH_INTERVAL_SECONDS if self.viewer_active else NO_VIEWER_BATCH_INTERVAL_SECONDS
        if self.viewer_active and not prev:
            self.viewer_wake_event.set()

    def current_send_interval(self) -> float:
        if not self.viewer_active and time.monotonic() < self.command_grace_until:
            return VIEWER_BATCH_INTERVAL_SECONDS
        return self.batch_interval

    def current_log_threshold(self) -> int:
        return VIEWER_LOG_FLUSH_THRESHOLD if self.viewer_active else NO_VIEWER_LOG_FLUSH_THRESHOLD

    async def send_events(self, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        ingest_url = _ingest_url(self.base_url) if self.ingest_supported else ""
        if ingest_url and self.http_client is not None:
            try:
                resp = await self.http_client.post(
                    ingest_url,
                    json={
                        "room": COLAB_RELAY_ROOM_ID,
                        "token": COLAB_RELAY_TOKEN,
                        "environment": ENV_NAME,
                        "serverName": f"VaultBox {ENV_NAME} Worker",
                        "events": events,
                    },
                    timeout=8.0,
                )
                if resp.status_code in {404, 405, 501}:
                    self.ingest_supported = False
                elif resp.is_success:
                    self.last_activity_sent_at = time.monotonic()
                    data = resp.json() if resp.content else {}
                    if isinstance(data, dict):
                        if "viewerActive" in data:
                            self.set_viewer_active(
                                bool(data.get("viewerActive")),
                                recommended_ms=data.get("recommendedBatchIntervalMs"),
                            )
                        cmds = data.get("pendingCommands")
                        if isinstance(cmds, list) and cmds and callable(self.on_commands):
                            await self.on_commands(cmds)
                    return
            except Exception:
                pass
        for ev in events:
            await self.ws.send(json.dumps(ev))
        self.last_activity_sent_at = time.monotonic()

    async def send_event(self, event: dict[str, Any]) -> None:
        await self.send_events([event])


def start_colab_relay(manager: JobManager) -> asyncio.Task | None:
    if not (_configured_relay_urls() and COLAB_RELAY_ROOM_ID and COLAB_RELAY_TOKEN):
        return None
    return asyncio.create_task(_relay_loop(manager))

async def _snapshot_and_start_monitor(
    ws,
    manager: JobManager,
    monitors: dict[str, asyncio.Task],
    claiming_jobs: set[str],
    job,
    relay_state: _RelayRuntimeState | None = None,
) -> None:
    jid = str(job.job_id)
    claiming_jobs.add(jid)
    existing = monitors.pop(jid, None)
    if existing and not existing.done():
        existing.cancel()
    try:
        snap_view = job.view()
        ev = {
            "type": "snapshot",
            "jobId": jid,
            "job": snap_view,
            "environment": ENV_NAME,
        }
        if relay_state is not None:
            await relay_state.send_event(ev)
        else:
            await ws.send(json.dumps(ev))
        if str(job.status).lower() not in TERMINAL:
            monitors[jid] = asyncio.create_task(
                _monitor(ws, manager, jid, initial_view=snap_view, relay_state=relay_state)
            )
    finally:
        claiming_jobs.discard(jid)


async def _job_sync_and_heartbeat_loop(
    ws,
    manager: JobManager,
    monitors: dict[str, asyncio.Task],
    claiming_jobs: set[str] | None = None,
    relay_state: _RelayRuntimeState | None = None,
) -> None:
    """Continuously monitors manager.jobs to detect and stream all new and active jobs (no 5s heartbeat spam)."""
    synced_terminal_jobs: set[str] = set()
    claimed = claiming_jobs if claiming_jobs is not None else set()

    while True:
        try:
            await asyncio.sleep(0.5)

            # Detect newly created or resumed jobs and launch monitors
            has_active_job = False
            for job_id, job in list(manager.jobs.items()):
                st = str(job.status).lower()
                if st not in TERMINAL:
                    has_active_job = True
                    if job_id in synced_terminal_jobs:
                        synced_terminal_jobs.discard(job_id)
                    if job_id not in claimed and (job_id not in monitors or monitors[job_id].done()):
                        await _snapshot_and_start_monitor(ws, manager, monitors, claimed, job, relay_state=relay_state)
                else:
                    if job_id not in synced_terminal_jobs:
                        synced_terminal_jobs.add(job_id)
                        ev = {
                            "type": "snapshot",
                            "jobId": job.job_id,
                            "job": job.view(),
                            "environment": ENV_NAME,
                        }
                        if relay_state is not None:
                            await relay_state.send_event(ev)
                        else:
                            await ws.send(json.dumps(ev))
            if (
                has_active_job
                and relay_state is not None
                and (time.monotonic() - relay_state.last_activity_sent_at) >= ACTIVE_JOB_KEEPALIVE_SECONDS
            ):
                await asyncio.wait_for(ws.send(json.dumps({"type": "heartbeat"})), timeout=10.0)
                relay_state.last_activity_sent_at = time.monotonic()
        except asyncio.CancelledError:
            break
        except Exception as exc:
            if getattr(ws, "closed", False) or getattr(ws, "close_code", None) is not None:
                break
            # Keep the heartbeat loop alive on transient snapshot/send glitches while WS is still open.
            await asyncio.sleep(1.0)

async def _handle_colab_control_message(
    ws,
    manager: JobManager,
    monitors: dict[str, asyncio.Task],
    claiming_jobs: set[str],
    relay_state: _RelayRuntimeState,
    msg: dict[str, Any],
) -> None:
    typ = msg.get("type")
    if typ in {"viewer_state", "ready"}:
        if "active" in msg or "viewerActive" in msg:
            relay_state.set_viewer_active(
                bool(msg.get("active", msg.get("viewerActive", False))),
                recommended_ms=msg.get("recommendedBatchIntervalMs"),
            )
        return
    job_id = str(msg.get("jobId") or "")
    if typ == "start_transfer":
        relay_state.bump_command_grace(10.0)
        payload = dict(msg.get("payload") or {})
        payload["jobId"] = job_id or payload.get("jobId")
        job = manager.start(payload)
        jid_str = str(job.job_id)
        claiming_jobs.add(jid_str)
        # Never block the WebSocket control reader waiting on HTTP /ingest while multiple jobs arrive.
        asyncio.create_task(_snapshot_and_start_monitor(ws, manager, monitors, claiming_jobs, job, relay_state=relay_state))
    elif typ == "cancel":
        manager.cancel(job_id)
    elif typ == "update_options":
        if msg.get("ai_request"):
            asyncio.create_task(_handle_ws_ai_request(ws, msg))
            return
        job = manager.get(job_id)
        if job:
            raw_opts = msg.get("options") if isinstance(msg.get("options"), dict) else (msg.get("payload") or {})
            if isinstance(raw_opts, dict):
                opts = raw_opts.get("options") if isinstance(raw_opts.get("options"), dict) else raw_opts
                job.update_options(opts)
                await relay_state.send_event({
                    "type": "progress",
                    "jobId": job.job_id,
                    "job": job.view(),
                    "environment": ENV_NAME,
                })
    elif typ == "confirm":
        job = manager.get(job_id)
        if job:
            act_str = str(msg.get("action") or "")
            payload_obj = msg.get("payload") if isinstance(msg.get("payload"), dict) else {}
            if act_str == "update_options":
                opts = (
                    msg.get("options")
                    if isinstance(msg.get("options"), dict)
                    else (payload_obj.get("options") if isinstance(payload_obj.get("options"), dict) else payload_obj)
                )
                if isinstance(opts, dict):
                    job.update_options(opts)
                await relay_state.send_event({
                    "type": "progress",
                    "jobId": job.job_id,
                    "job": job.view(),
                    "environment": ENV_NAME,
                })
                return
            if act_str in {"preview_approve", "preview_approve_one", "preview_regenerate", "preview_skip"}:
                inc_opts = (
                    msg.get("options")
                    if isinstance(msg.get("options"), dict)
                    else (payload_obj.get("options") if isinstance(payload_obj.get("options"), dict) else None)
                )
                if isinstance(inc_opts, dict) and inc_opts:
                    job.update_options(inc_opts)
                job.preview_action = act_str
                job.preview_event.set()
                return
            if act_str == "sync_credentials":
                from .providers.pikpak import apply_live_credentials_sync
                sync_body = payload_obj if payload_obj else msg
                apply_live_credentials_sync(job, sync_body)
                return
            if act_str == "refresh_session_cookie":
                from .jobs.session_refresh import apply_session_cookie_refresh, record_session_refresh_error
                sync_body = payload_obj if payload_obj else msg
                try:
                    apply_session_cookie_refresh(job, sync_body if isinstance(sync_body, dict) else {})
                    is_task_active = job_id in manager.tasks and not manager.tasks[job_id].done()
                    if str(job.status or "").lower() in {"failed", "error", "completed", "interrupted", "cancelled"} and not is_task_active:
                        job = manager.resume(job_id)
                        await _snapshot_and_start_monitor(ws, manager, monitors, claiming_jobs, job, relay_state=relay_state)
                        return
                except ValueError as exc:
                    record_session_refresh_error(job, str(exc))
                if relay_state is not None:
                    await relay_state.send_event({
                        "type": "progress",
                        "jobId": job.job_id,
                        "job": job.view(),
                        "environment": ENV_NAME,
                    })
                return
            if act_str == "retry_upload":
                inc_target = (
                    msg.get("target")
                    if isinstance(msg.get("target"), dict)
                    else (payload_obj.get("target") if isinstance(payload_obj, dict) else {})
                )
                if isinstance(inc_target, dict) and inc_target.get("credentials"):
                    from .jobs.transfer_job import apply_retry_target_update
                    apply_retry_target_update(job, inc_target)
                    job.log(f"Retry upload with target account: {inc_target.get('accountId') or inc_target.get('account_id') or '-'}")
            if act_str == "cancel":
                job.preview_action = "cancel"
                job.preview_event.set()
                job.session_refresh_request = None
                job.session_refresh_event.set()
            job.confirm_action = act_str
            job.confirm_event.set()
    elif typ == "ai_request":
        asyncio.create_task(_handle_ws_ai_request(ws, msg))


async def _relay_loop(manager: JobManager) -> None:
    import httpx
    import websockets

    monitors: dict[str, asyncio.Task] = {}
    claiming_jobs: set[str] = set()
    heartbeat_task: asyncio.Task | None = None
    candidates = _configured_relay_urls()
    if not candidates:
        return
    active_idx = 0
    backoff = 2.0
    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as http_client:
        while True:
            connected_at = 0.0
            current_base = candidates[active_idx]
            try:
                async with websockets.connect(
                    _ws_url(current_base),
                    ping_interval=20,
                    ping_timeout=10,
                    close_timeout=2,
                    max_size=4 * 1024 * 1024,
                    open_timeout=10,
                ) as ws:
                    connected_at = time.monotonic()

                    async def _dispatch_pending(cmds: list[dict[str, Any]]) -> None:
                        for cmd in cmds:
                            if isinstance(cmd, dict):
                                await _handle_colab_control_message(ws, manager, monitors, claiming_jobs, relay_state, cmd)

                    relay_state = _RelayRuntimeState(ws, base_url=current_base, http_client=http_client, on_commands=_dispatch_pending)

                    from .server import get_server_features
                    srv_features = get_server_features()
                    await ws.send(json.dumps({
                        "type": "hello",
                        "role": "colab",
                        "environment": ENV_NAME,
                        "envName": ENV_NAME,
                        "serverName": f"VaultBox {ENV_NAME} Worker",
                        "publicUrl": PUBLIC_URL,
                        "features": srv_features,
                    }))
                    await ws.send(json.dumps({
                        "type": "ready",
                        "colabReady": True,
                        "environment": ENV_NAME,
                        "features": srv_features,
                    }))
                    print(f"[✓] Successfully connected to Cloudflare Relay room '{COLAB_RELAY_ROOM_ID}' as {ENV_NAME} Worker!", flush=True)

                    # Send initial snapshot of active jobs first, then recent terminal jobs (up to 30 total)
                    all_jobs = sorted(
                        list(manager.jobs.values()),
                        key=lambda j: (0 if str(j.status).lower() not in TERMINAL else 1, -(j.updated_at or j.created_at or 0)),
                    )
                    initial_events: list[dict[str, Any]] = []
                    for job in all_jobs[:30]:
                        snap_view = job.view()
                        initial_events.append({
                            "type": "snapshot",
                            "jobId": str(job.job_id),
                            "job": snap_view,
                            "environment": ENV_NAME,
                        })
                    if initial_events:
                        asyncio.create_task(relay_state.send_events(initial_events))
                    for job in all_jobs[:30]:
                        if str(job.status).lower() not in TERMINAL:
                            jid = str(job.job_id)
                            existing = monitors.pop(jid, None)
                            if existing and not existing.done():
                                existing.cancel()
                            monitors[jid] = asyncio.create_task(
                                _monitor(ws, manager, jid, initial_view=job.view(), relay_state=relay_state)
                            )

                    if heartbeat_task and not heartbeat_task.done():
                        heartbeat_task.cancel()
                    heartbeat_task = asyncio.create_task(
                        _job_sync_and_heartbeat_loop(ws, manager, monitors, claiming_jobs, relay_state=relay_state)
                    )

                    async for raw in ws:
                        if connected_at and (time.monotonic() - connected_at) >= STABLE_CONNECTION_SECONDS:
                            backoff = 2.0
                        if isinstance(raw, (bytes, bytearray)):
                            raw = raw.decode("utf-8", errors="ignore")
                        raw_s = str(raw or "").strip()
                        if not raw_s or raw_s in {"pong", "ping"}:
                            if raw_s == "ping":
                                await ws.send("pong")
                            continue
                        try:
                            msg = json.loads(raw_s)
                        except Exception:
                            continue
                        if not isinstance(msg, dict):
                            continue
                        if msg.get("type") in {"pong", "ping"}:
                            if msg.get("type") == "ping":
                                await ws.send(json.dumps({"type": "pong"}))
                            continue
                        await _handle_colab_control_message(ws, manager, monitors, claiming_jobs, relay_state, msg)
            except asyncio.CancelledError:
                if heartbeat_task and not heartbeat_task.done():
                    heartbeat_task.cancel()
                _stop_monitors(monitors)
                raise
            except Exception as exc:
                if heartbeat_task and not heartbeat_task.done():
                    heartbeat_task.cancel()
                if connected_at and (time.monotonic() - connected_at) >= STABLE_CONNECTION_SECONDS:
                    backoff = 2.0
                if len(candidates) > 1 and _is_relay_fallback_trigger(exc):
                    next_idx = (active_idx + 1) % len(candidates)
                    print(
                        f"Cloudflare relay disconnected ({exc}); switching relay -> {candidates[next_idx]}",
                        flush=True,
                    )
                    active_idx = next_idx
                    # Switch immediately on first failover from primary without long backoff
                    if not connected_at and next_idx > 0:
                        await asyncio.sleep(0.5)
                        continue
                else:
                    print(f"Cloudflare relay disconnected: {exc}", flush=True)
                jitter = random.uniform(0.0, min(1.5, backoff * 0.25))
                await asyncio.sleep(backoff + jitter)
                backoff = min(backoff * 2.0, 30.0)
            finally:
                if heartbeat_task and not heartbeat_task.done():
                    heartbeat_task.cancel()
                _stop_monitors(monitors)

def _stop_monitors(monitors: dict[str, asyncio.Task]) -> None:
    for task in list(monitors.values()):
        task.cancel()
    monitors.clear()


class _JobProgressDelta:
    """Tracks previously sent job fields so periodic progress frames only emit changed slices."""

    _LIGHTWEIGHT_KEYS = (
        "jobId",
        "status",
        "step",
        "progress",
        "phases",
        "currentFile",
        "lastActiveFile",
        "activeFiles",
        "bytesDone",
        "bytesTotal",
        "bytesOverallDone",
        "bytesOverallTotal",
        "bytesCumulative",
        "speed",
        "error",
        "createdAt",
        "updatedAt",
        "filesDownloaded",
        "filesToDownload",
        "filesUploaded",
        "filesSkipped",
        "filesFailed",
        "filesToUpload",
        "confirmAction",
        "targetProvider",
        "targetAccountId",
        "upscaleProgress",
        "authRefreshRequest",
        "sessionRefreshRequest",
    )

    def __init__(self) -> None:
        self.initialized = False
        self.sent_logs: list[str] = []
        self.sent_downloaded: set[str] = set()
        self.sent_uploaded: set[str] = set()
        self.sent_file_sizes: dict[str, Any] = {}
        self.sent_item_timings_json: dict[str, str] = {}
        self.sent_json_blobs: dict[str, str] = {}

    def _record_baseline(self, view: dict[str, Any]) -> None:
        self.initialized = True
        self.sent_logs = [str(x) for x in (view.get("logs") or [])]
        self.sent_downloaded = {str(x) for x in (view.get("downloadedFiles") or []) if x}
        self.sent_uploaded = {str(x) for x in (view.get("uploadedFiles") or []) if x}
        self.sent_file_sizes = dict(view.get("fileSizes") or {})
        self.sent_item_timings_json = {
            str(k): json.dumps(v, sort_keys=True)
            for k, v in (view.get("itemTimings") or {}).items()
        }
        for key in ("items", "options", "completedItems", "failedItems", "optimizedFiles", "failedFiles", "metadataCarryovers"):
            self.sent_json_blobs[key] = json.dumps(view.get(key), sort_keys=True)

    def seed(self, view: dict[str, Any] | None) -> None:
        if isinstance(view, dict):
            self._record_baseline(view)

    def _diff_logs(self, cur_logs: list[str]) -> list[str] | None:
        if cur_logs == self.sent_logs:
            return None
        if not self.sent_logs:
            self.sent_logs = list(cur_logs)
            return list(cur_logs)
        if len(cur_logs) > len(self.sent_logs) and cur_logs[:len(self.sent_logs)] == self.sent_logs:
            overlap_start = max(0, len(self.sent_logs) - 5)
            delta = cur_logs[overlap_start:]
            self.sent_logs = list(cur_logs)
            return delta
        anchor_len = min(5, len(self.sent_logs))
        anchor = self.sent_logs[-anchor_len:]
        for idx in range(len(cur_logs) - anchor_len, -1, -1):
            if cur_logs[idx:idx + anchor_len] == anchor:
                overlap_start = max(0, idx)
                delta = cur_logs[overlap_start:]
                self.sent_logs = list(cur_logs)
                return delta
        self.sent_logs = list(cur_logs)
        return list(cur_logs[-500:])

    def build_progress_payload(self, view: dict[str, Any]) -> dict[str, Any]:
        if not self.initialized:
            self._record_baseline(view)
            return view

        payload: dict[str, Any] = {k: view.get(k) for k in self._LIGHTWEIGHT_KEYS if k in view}

        cur_logs = [str(x) for x in (view.get("logs") or [])]
        logs_delta = self._diff_logs(cur_logs)
        if logs_delta is not None:
            payload["logs"] = logs_delta

        cur_dl = [str(x) for x in (view.get("downloadedFiles") or []) if x]
        new_dl = [x for x in cur_dl if x not in self.sent_downloaded]
        if new_dl:
            self.sent_downloaded.update(new_dl)
            payload["downloadedFiles"] = new_dl

        cur_ul = [str(x) for x in (view.get("uploadedFiles") or []) if x]
        new_ul = [x for x in cur_ul if x not in self.sent_uploaded]
        if new_ul:
            self.sent_uploaded.update(new_ul)
            payload["uploadedFiles"] = new_ul

        cur_sizes = view.get("fileSizes") or {}
        new_sizes = {k: v for k, v in cur_sizes.items() if self.sent_file_sizes.get(k) != v}
        if new_sizes:
            self.sent_file_sizes.update(new_sizes)
            payload["fileSizes"] = new_sizes

        cur_timings = view.get("itemTimings") or {}
        new_timings: dict[str, Any] = {}
        for k, v in cur_timings.items():
            ks = str(k)
            ser = json.dumps(v, sort_keys=True)
            if self.sent_item_timings_json.get(ks) != ser:
                self.sent_item_timings_json[ks] = ser
                new_timings[k] = v
        if new_timings:
            payload["itemTimings"] = new_timings

        for key in ("items", "options", "completedItems", "failedItems", "optimizedFiles", "failedFiles", "metadataCarryovers"):
            val = view.get(key)
            ser = json.dumps(val, sort_keys=True)
            if self.sent_json_blobs.get(key) != ser:
                self.sent_json_blobs[key] = ser
                payload[key] = val

        return payload


async def _monitor(
    ws,
    manager: JobManager,
    job_id: str,
    initial_view: dict[str, Any] | None = None,
    relay_state: _RelayRuntimeState | None = None,
) -> None:
    delta = _JobProgressDelta()
    if initial_view is not None:
        delta.seed(initial_view)
    last_raw = json.dumps(initial_view, sort_keys=True) if initial_view is not None else ""
    last_lifecycle = (
        (
            initial_view.get("status"),
            initial_view.get("step"),
            initial_view.get("confirmAction"),
            bool(initial_view.get("error")),
            (initial_view.get("sessionRefreshRequest") or {}).get("nonce") if isinstance(initial_view.get("sessionRefreshRequest"), dict) else None,
            (initial_view.get("sessionRefreshRequest") or {}).get("errorAt") if isinstance(initial_view.get("sessionRefreshRequest"), dict) else None,
        )
        if initial_view is not None
        else None
    )
    last_sent_at = time.monotonic() if initial_view is not None else 0.0
    try:
        while True:
            job = manager.get(job_id)
            if not job:
                return
            st_lower = str(job.status).lower()
            is_terminal = st_lower in TERMINAL
            if is_terminal:
                view = job.view()
                done_ev = {
                    "type": "done" if job.status == "completed" else "error",
                    "jobId": job_id,
                    "job": view,
                    "environment": ENV_NAME,
                }
                if relay_state is not None:
                    await relay_state.send_event(done_ev)
                else:
                    await ws.send(json.dumps(done_ev))
                return
            sess_req = getattr(job, "session_refresh_request", None)
            lifecycle = (
                getattr(job, "status", None),
                getattr(job, "step", None),
                getattr(job, "confirm_action", None),
                bool(getattr(job, "error", None)),
                sess_req.get("nonce") if isinstance(sess_req, dict) else None,
                sess_req.get("errorAt") if isinstance(sess_req, dict) else None,
            )
            now = time.monotonic()
            min_interval = relay_state.current_send_interval() if relay_state is not None else PROGRESS_MIN_SEND_INTERVAL
            log_threshold = relay_state.current_log_threshold() if relay_state is not None else 999999
            pending_new_logs = max(0, len(getattr(job, "logs", []) or []) - len(delta.sent_logs))
            immediate_status = st_lower in IMMEDIATE_FLUSH_STATUSES
            woken_for_viewer = bool(relay_state is not None and relay_state.viewer_wake_event.is_set())
            if woken_for_viewer and relay_state is not None:
                relay_state.viewer_wake_event.clear()

            if (
                lifecycle != last_lifecycle
                or immediate_status
                or woken_for_viewer
                or pending_new_logs >= log_threshold
                or (now - last_sent_at) >= min_interval
            ):
                view = job.view()
                raw = json.dumps(view, sort_keys=True)
                if raw != last_raw:
                    last_raw = raw
                    last_lifecycle = lifecycle
                    last_sent_at = now
                    progress_job = delta.build_progress_payload(view)
                    prog_ev = {
                        "type": "progress",
                        "jobId": job_id,
                        "job": progress_job,
                        "environment": ENV_NAME,
                    }
                    if relay_state is not None:
                        await relay_state.send_event(prog_ev)
                    else:
                        await ws.send(json.dumps(prog_ev))
            await asyncio.sleep(PROGRESS_POLL_INTERVAL)
    except asyncio.CancelledError:
        raise
    except Exception:
        return


async def _handle_ws_ai_request(ws, msg: dict) -> None:
    from .server import get_server_features
    req_id = str(msg.get("requestId") or "")
    action = str(msg.get("action") or "")
    payload = dict(msg.get("payload") or {})
    try:
        if action == "capabilities":
            features = get_server_features()
            await ws.send(json.dumps({
                "type": "ai_response",
                "requestId": req_id,
                "serverCapabilities": True,
                "features": features,
                "data": {"ok": True, "features": features},
            }))
        elif action == "health":
            res = await colab_ai_health()
            await ws.send(json.dumps({
                "type": "ai_response",
                "requestId": req_id,
                "features": res.get("features") or get_server_features(),
                "data": res,
            }))
        elif action == "setup":
            res = await colab_ai_setup(ColabAISetupRequest(**payload))
            await ws.send(json.dumps({
                "type": "ai_response",
                "requestId": req_id,
                "features": res.get("features") or get_server_features(),
                "data": res,
            }))
        elif action == "translate":
            res = await colab_ai_translate(ColabAITranslateRequest(**payload))
            await ws.send(json.dumps({"type": "ai_response", "requestId": req_id, "data": res}))
        elif action == "subtitles_cancel":
            res = await colab_ai_cancel(payload)
            await ws.send(json.dumps({"type": "ai_response", "requestId": req_id, "data": res}))
        elif action == "subtitles_stream":
            stream_resp = await colab_ai_subtitles_stream(ColabAISubtitleStreamRequest(**payload))
            async for chunk in stream_resp.body_iterator:
                text = chunk.decode("utf-8") if isinstance(chunk, (bytes, bytearray)) else str(chunk)
                await ws.send(json.dumps({"type": "ai_stream_chunk", "requestId": req_id, "sse": text}))
            await ws.send(json.dumps({"type": "ai_stream_done", "requestId": req_id}))
        elif action == "preview_download":
            import base64
            from .server import resolve_safe_preview_file
            fpath = resolve_safe_preview_file(
                str(payload.get("jobId") or payload.get("job_id") or ""),
                str(payload.get("packId") or payload.get("pack_id") or ""),
                str(payload.get("filename") or ""),
            )
            chunk_size = 320 * 1024  # ~427 KB base64 JSON frame (safe under 1 MiB Cloudflare WS frame cap)
            total_sent = 0
            chunk_idx = 0
            with fpath.open("rb") as fh:
                while True:
                    buf = fh.read(chunk_size)
                    if not buf:
                        break
                    b64 = base64.b64encode(buf).decode("ascii")
                    await ws.send(json.dumps({
                        "type": "ai_stream_chunk",
                        "requestId": req_id,
                        "index": chunk_idx,
                        "b64": b64,
                    }))
                    total_sent += len(buf)
                    chunk_idx += 1
                    await asyncio.sleep(0)
            await ws.send(json.dumps({
                "type": "ai_stream_done",
                "requestId": req_id,
                "size": total_sent,
                "chunks": chunk_idx,
            }))
        elif action == "spatial_status":
            from .ai_spatial_sharp import get_spatial_3d_status
            st = get_spatial_3d_status()
            features = get_server_features()
            await ws.send(json.dumps({
                "type": "ai_response",
                "requestId": req_id,
                "features": features,
                "data": {"ok": True, "features": features, **st},
            }))
        elif action == "spatial_setup":
            from .ai_spatial_sharp import ensure_sharp_installed
            preload = bool(payload.get("preload_weights", True))
            st = await asyncio.to_thread(ensure_sharp_installed, preload)
            features = get_server_features()
            await ws.send(json.dumps({
                "type": "ai_response",
                "requestId": req_id,
                "features": features,
                "data": {"ok": True, "features": features, **st},
            }))
        elif action == "spatial_generate":
            import base64
            from .ai_spatial_sharp import SpatialGenerateRequest, run_spatial_generate_bytes
            req = SpatialGenerateRequest(**payload)
            blob, meta = await run_spatial_generate_bytes(req)
            chunk_size = 320 * 1024  # Safe under 1 MiB Cloudflare WS frame cap
            total_len = len(blob)
            chunk_idx = 0
            for off in range(0, total_len, chunk_size):
                piece = blob[off : off + chunk_size]
                await ws.send(json.dumps({
                    "type": "ai_stream_chunk",
                    "requestId": req_id,
                    "index": chunk_idx,
                    "b64": base64.b64encode(piece).decode("ascii"),
                }))
                chunk_idx += 1
                await asyncio.sleep(0)
            await ws.send(json.dumps({
                "type": "ai_stream_done",
                "requestId": req_id,
                "size": total_len,
                "chunks": chunk_idx,
                "meta": meta,
            }))
        elif action == "spatial_generate_video":
            import base64
            from .ai_spatial_sharp import SpatialVideoDepthRequest, run_spatial_video_depth_bytes
            req = SpatialVideoDepthRequest(**payload)
            blob, meta = await run_spatial_video_depth_bytes(req)
            chunk_size = 320 * 1024
            total_len = len(blob)
            chunk_idx = 0
            for off in range(0, total_len, chunk_size):
                piece = blob[off : off + chunk_size]
                await ws.send(json.dumps({
                    "type": "ai_stream_chunk",
                    "requestId": req_id,
                    "index": chunk_idx,
                    "b64": base64.b64encode(piece).decode("ascii"),
                }))
                chunk_idx += 1
                await asyncio.sleep(0)
            await ws.send(json.dumps({
                "type": "ai_stream_done",
                "requestId": req_id,
                "size": total_len,
                "chunks": chunk_idx,
                "meta": meta,
            }))
        elif action == "change_view_status":
            from .ai_change_view import get_change_view_status
            st = get_change_view_status()
            features = get_server_features()
            await ws.send(json.dumps({
                "type": "ai_response",
                "requestId": req_id,
                "features": features,
                "data": {"ok": True, "features": features, **st},
            }))
        elif action == "change_view_setup":
            from .ai_change_view import ensure_change_view_installed
            preload = bool(payload.get("preload_weights", False))
            st = await asyncio.to_thread(ensure_change_view_installed, preload)
            features = get_server_features()
            await ws.send(json.dumps({
                "type": "ai_response",
                "requestId": req_id,
                "features": features,
                "data": {"ok": True, "features": features, **st},
            }))
        elif action == "change_view_generate":
            import base64
            from .ai_change_view import ChangeViewGenerateRequest, run_change_view_generate_bytes
            req = ChangeViewGenerateRequest(**payload)
            blob, meta = await run_change_view_generate_bytes(req)
            chunk_size = 320 * 1024
            total_len = len(blob)
            chunk_idx = 0
            for off in range(0, total_len, chunk_size):
                piece = blob[off : off + chunk_size]
                await ws.send(json.dumps({
                    "type": "ai_stream_chunk",
                    "requestId": req_id,
                    "index": chunk_idx,
                    "b64": base64.b64encode(piece).decode("ascii"),
                }))
                chunk_idx += 1
                await asyncio.sleep(0)
            await ws.send(json.dumps({
                "type": "ai_stream_done",
                "requestId": req_id,
                "size": total_len,
                "chunks": chunk_idx,
                "meta": meta,
            }))
        elif action == "autotag_status":
            from .ai_autotag import get_autotag_status
            st = get_autotag_status()
            features = get_server_features()
            await ws.send(json.dumps({
                "type": "ai_response",
                "requestId": req_id,
                "features": features,
                "data": {"ok": True, "features": features, **st},
            }))
        elif action == "autotag_setup":
            from .ai_autotag import ensure_autotag_installed
            preload = bool(payload.get("preload_weights", True))
            use_clip = bool(payload.get("use_clip", True))
            st = await asyncio.to_thread(ensure_autotag_installed, preload, use_clip)
            features = get_server_features()
            await ws.send(json.dumps({
                "type": "ai_response",
                "requestId": req_id,
                "features": features,
                "data": {"ok": True, "features": features, **st},
            }))
        elif action == "autotag_analyze":
            from .ai_autotag import AutoTagAnalyzeRequest, run_autotag_analyze_json
            req = AutoTagAnalyzeRequest(**payload)
            loop = asyncio.get_running_loop()

            def _emit_prog(ev: dict[str, Any]) -> None:
                async def _send_prog() -> None:
                    try:
                        await ws.send(json.dumps({
                            "type": "ai_stream_chunk",
                            "requestId": req_id,
                            "progress": ev,
                        }))
                    except Exception:
                        pass
                loop.call_soon_threadsafe(lambda: asyncio.create_task(_send_prog()))

            result = await run_autotag_analyze_json(req, progress_cb=_emit_prog)
            await ws.send(json.dumps({
                "type": "ai_response",
                "requestId": req_id,
                "data": {"ok": True, "result": result},
            }))
        elif action == "autotag_cut":
            import base64
            from .ai_autotag import AutoTagCutRequest, run_autotag_cut_bytes
            req = AutoTagCutRequest(**payload)
            blob, out_name = await run_autotag_cut_bytes(req)
            chunk_size = 320 * 1024
            total_len = len(blob)
            chunk_idx = 0
            for off in range(0, total_len, chunk_size):
                piece = blob[off : off + chunk_size]
                await ws.send(json.dumps({
                    "type": "ai_stream_chunk",
                    "requestId": req_id,
                    "index": chunk_idx,
                    "b64": base64.b64encode(piece).decode("ascii"),
                }))
                chunk_idx += 1
                await asyncio.sleep(0)
            await ws.send(json.dumps({
                "type": "ai_stream_done",
                "requestId": req_id,
                "size": total_len,
                "chunks": chunk_idx,
                "meta": {"filename": out_name},
            }))
    except Exception as exc:
        try:
            await ws.send(json.dumps({"type": "ai_error", "requestId": req_id, "message": str(exc)}))
        except Exception:
            pass
