from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import os
import time
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware

from .config import (
    PUBLIC_URL,
    SERVER_TOKEN,
    IS_KAGGLE,
    IS_COLAB,
    IS_LOCAL,
    ENV_NAME,
    AUTO_STOP_ENABLED,
    AUTO_STOP_IDLE_MINUTES,
)
from .jobs.job_manager import JobManager
from .providers import PROVIDERS
from .providers.base import ProviderFailure
from .relay_client import start_colab_relay
from .security import require_token
from .ai_subtitles import router as ai_subtitles_router
from .ai_spatial_sharp import router as ai_spatial_router, get_spatial_3d_status, is_sharp_installed
from .ai_change_view import router as ai_change_view_router, get_change_view_status, is_change_view_installed
from .ai_autotag import router as ai_autotag_router, get_autotag_status, is_autotag_installed

@asynccontextmanager
async def _lifespan(_app: FastAPI):
    global relay_task, heartbeat_task, autostop_task
    for existing_task in (relay_task, heartbeat_task, autostop_task):
        if existing_task and not existing_task.done():
            existing_task.cancel()
    try:
        relay_task = start_colab_relay(manager)
        heartbeat_task = asyncio.create_task(_keep_alive_heartbeat())
        if AUTO_STOP_ENABLED:
            autostop_task = asyncio.create_task(_autostop_watchdog())
        else:
            print(f"[*] [{ENV_NAME}] Auto-stop watchdog is DISABLED (Server will run continuously).", flush=True)
    except Exception as exc:
        import traceback
        print(f"[!] Server startup error: {exc!r}", flush=True)
        traceback.print_exc()
        raise
    try:
        yield
    finally:
        for task in (relay_task, heartbeat_task, autostop_task):
            if task and not task.done():
                task.cancel()
        relay_task = None
        heartbeat_task = None
        autostop_task = None


app = FastAPI(title="VaultBox Colab Transfer Worker", version="2.0.0", lifespan=_lifespan)
app.include_router(ai_subtitles_router)
app.include_router(ai_spatial_router)
app.include_router(ai_change_view_router)
app.include_router(ai_autotag_router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
manager = JobManager()
relay_task: asyncio.Task | None = None
heartbeat_task: asyncio.Task | None = None
autostop_task: asyncio.Task | None = None
last_active_time: float = time.time()
DRIVE_MOUNT_PATH = Path("/content/drive/MyDrive")
drive_mount_state: dict[str, Any] = {"status": "idle", "message": "", "mountPath": str(DRIVE_MOUNT_PATH)}

async def _keep_alive_heartbeat() -> None:
    """Internal pulse generator to maintain activity on container."""
    count = 0
    while True:
        try:
            await asyncio.sleep(60)
            count += 1
            # Touch a tiny calculation to register CPU usage
            _ = sum(x * x for x in range(500))
            if count % 5 == 0:
                print(f"[*] {ENV_NAME} Server Heartbeat alive (uptime={count}m, active_jobs={manager.active_job_count()})", flush=True)
        except asyncio.CancelledError:
            break
        except Exception:
            pass

async def _autostop_watchdog() -> None:
    """Auto-stop watchdog: automatically stops the server if idle without active jobs.
    Enabled by default on Kaggle (after 10 mins idle) to prevent consuming user compute quota.
    """
    global last_active_time
    last_active_time = time.time()
    idle_limit = AUTO_STOP_IDLE_MINUTES * 60
    print(f"[*] [{ENV_NAME} Auto-Stop] Watchdog activated: Server will safely shut down after {AUTO_STOP_IDLE_MINUTES}m idle (0 active jobs).", flush=True)

    while True:
        try:
            await asyncio.sleep(30)
            active_count = manager.active_job_count()
            now = time.time()
            if active_count > 0:
                last_active_time = now
            else:
                idle_sec = now - last_active_time
                remaining_sec = max(0, idle_limit - idle_sec)
                rem_min = int(remaining_sec // 60)
                rem_sec = int(remaining_sec % 60)

                if int(idle_sec) % 120 < 30 or remaining_sec <= 120:
                    print(f"[*] [{ENV_NAME} Auto-Stop] Idle time: {int(idle_sec // 60)}m. Auto-shutdown in {rem_min}m {rem_sec}s (quota saving active)...", flush=True)

                if idle_sec >= idle_limit:
                    print(f"[!] [{ENV_NAME} Auto-Stop] Inactivity timeout of {AUTO_STOP_IDLE_MINUTES} minutes reached with 0 active jobs.", flush=True)
                    print(f"[*] [{ENV_NAME} Auto-Stop] Gracefully terminating server to save {ENV_NAME} compute quota...", flush=True)
                    await asyncio.sleep(1)
                    os._exit(0)
        except asyncio.CancelledError:
            break
        except Exception as exc:
            print(f"[!] Auto-stop watchdog error: {exc}", flush=True)

# Lifespan hooks registered on FastAPI(..., lifespan=_lifespan) above.

def _drive_mounted() -> bool:
    return DRIVE_MOUNT_PATH.exists() and DRIVE_MOUNT_PATH.is_dir()

def get_server_features() -> dict[str, Any]:
    import importlib.util
    from .utils.ai_upscaler import get_ai_upscale_status
    from .video_editor.runtime_profiler import probe_video_runtime
    up_st = get_ai_upscale_status()
    ve_rt = probe_video_runtime()
    fw_ok = importlib.util.find_spec("faster_whisper") is not None
    has_gpu = bool(up_st.get("hasGpu"))
    has_tpu = bool(up_st.get("hasTpu"))
    return {
        "driveMounted": _drive_mounted(),
        "aiSubtitles": bool(fw_ok),
        "aiUpscale": bool(up_st.get("installed")),
        "aiSpatial3d": bool(is_sharp_installed()),
        "aiChangeView": bool(is_change_view_installed()),
        "aiAutoTag": bool(is_autotag_installed()),
        "aiAutoTagCapable": True,
        "streamerProfiles": True,
        "videoEditor": ve_rt.to_dict(),
        "hasGpu": has_gpu,
        "gpuName": str(up_st.get("gpuName") or ""),
        "vramGb": float(up_st.get("vramGb") or 0.0),
        "cpuCores": int(os.cpu_count() or 2),
        "hasTpu": has_tpu,
        "tpuName": str(up_st.get("tpuName") or ""),
        "tpuHbmGb": float(up_st.get("tpuHbmGb") or 0.0),
        "accelerator": "gpu" if has_gpu else ("tpu" if has_tpu else "cpu"),
        "environment": ENV_NAME.lower(),
        "envName": ENV_NAME,
    }

@app.get("/health")
async def health() -> dict[str, Any]:
    from .utils.ai_upscaler import get_ai_upscale_status
    features = get_server_features()
    return {
        "ok": True,
        "service": "vaultbox-colab-worker",
        "version": "2.0.0",
        "environment": ENV_NAME.lower(),
        "envName": ENV_NAME,
        "features": features,
        "aiUpscale": get_ai_upscale_status(),
        "aiSpatial3d": get_spatial_3d_status(),
        "aiChangeView": get_change_view_status(),
        "aiAutoTag": get_autotag_status(),
        "autoStop": {
            "enabled": AUTO_STOP_ENABLED,
            "idleMinutes": AUTO_STOP_IDLE_MINUTES,
            "activeJobs": manager.active_job_count(),
        },
        "jobs": len(manager.jobs),
    }

@app.post("/connect/verify", dependencies=[Depends(require_token)])
async def connect_verify() -> dict[str, Any]:
    from .utils.ai_upscaler import get_ai_upscale_status
    features = get_server_features()
    return {
        "ok": True,
        "providers": list(PROVIDERS),
        "publicUrl": PUBLIC_URL,
        "environment": ENV_NAME.lower(),
        "envName": ENV_NAME,
        "features": features,
        "aiUpscale": get_ai_upscale_status(),
        "aiSpatial3d": get_spatial_3d_status(),
        "aiChangeView": get_change_view_status(),
        "aiAutoTag": get_autotag_status(),
        "autoStop": {
            "enabled": AUTO_STOP_ENABLED,
            "idleMinutes": AUTO_STOP_IDLE_MINUTES,
        },
    }

@app.get("/providers", dependencies=[Depends(require_token)])
async def providers() -> dict[str, Any]:
    return {"providers": list(PROVIDERS)}

@app.get("/drive/mount/status", dependencies=[Depends(require_token)])
async def drive_mount_status() -> dict[str, Any]:
    mounted = _drive_mounted()
    if mounted:
        drive_mount_state.update({"status": "mounted", "message": "Mounted"})
    return {**drive_mount_state, "mounted": mounted}

@app.post("/drive/mount", dependencies=[Depends(require_token)])
async def drive_mount() -> dict[str, Any]:
    if _drive_mounted():
        drive_mount_state.update({"status": "mounted", "message": "Mounted"})
    else:
        drive_mount_state.update({"status": "idle", "message": "Run the Mount Google Drive cell in the Colab launcher, then check again."})
    return await drive_mount_status()

@app.get("/streamer-profiles", dependencies=[Depends(require_token)])
async def api_list_streamer_profiles() -> dict[str, Any]:
    from .utils.streamer_profile import list_streamer_profiles
    return {"profiles": list_streamer_profiles()}

@app.get("/streamer-profiles/{profile_id}", dependencies=[Depends(require_token)])
async def api_get_streamer_profile(profile_id: str) -> dict[str, Any]:
    from .utils.streamer_profile import get_streamer_profile
    prof = get_streamer_profile(profile_id)
    if not prof:
        raise HTTPException(status_code=404, detail={"code": "PROFILE_NOT_FOUND", "message": "Streamer profile not found"})
    return {"profile": prof}

@app.post("/streamer-profiles/create", dependencies=[Depends(require_token)])
async def api_create_streamer_profile(payload: dict[str, Any]) -> dict[str, Any]:
    from .utils.streamer_profile import create_empty_streamer_profile
    profile_name = str(payload.get("profile_name") or payload.get("name") or "").strip()
    if not profile_name:
        raise HTTPException(status_code=400, detail={"code": "INVALID_PROFILE_NAME", "message": "profile_name is required"})
    manifest = create_empty_streamer_profile(
        profile_name,
        note=str(payload.get("note") or ""),
        profile_id=payload.get("profile_id"),
    )
    return {"profile": manifest}


@app.post("/streamer-profiles/build", dependencies=[Depends(require_token)])
async def api_build_streamer_profile(payload: dict[str, Any]) -> dict[str, Any]:
    from .utils.streamer_profile import build_streamer_profile_from_videos
    profile_name = str(payload.get("profile_name") or payload.get("name") or "").strip()
    if not profile_name:
        raise HTTPException(status_code=400, detail={"code": "INVALID_PROFILE_NAME", "message": "profile_name is required"})
    video_paths = payload.get("video_paths") or []
    if not isinstance(video_paths, list) or not video_paths:
        raise HTTPException(status_code=400, detail={"code": "NO_REFERENCE_VIDEOS", "message": "video_paths must be a non-empty list"})
    manifest = await asyncio.to_thread(
        build_streamer_profile_from_videos,
        profile_name,
        [Path(str(p)) for p in video_paths],
        profile_id=payload.get("profile_id"),
        max_samples_per_video=int(payload.get("max_samples_per_video") or 24),
        min_sharpness=float(payload.get("min_sharpness") or 25.0),
    )
    return {"profile": manifest}

@app.delete("/streamer-profiles/{profile_id}", dependencies=[Depends(require_token)])
async def api_delete_streamer_profile(profile_id: str) -> dict[str, Any]:
    from .utils.streamer_profile import delete_streamer_profile
    deleted = delete_streamer_profile(profile_id)
    if not deleted:
        raise HTTPException(status_code=404, detail={"code": "PROFILE_NOT_FOUND", "message": "Streamer profile not found"})
    return {"deleted": True, "profile_id": profile_id}

@app.post("/providers/{provider}/validate", dependencies=[Depends(require_token)])
async def validate_provider(provider: str, payload: dict[str, Any]) -> dict[str, Any]:
    p = PROVIDERS.get(provider.lower())
    if not p:
        raise HTTPException(status_code=404, detail={"code": "UNKNOWN_PROVIDER", "message": "Unknown provider"})
    try:
        return await p.validate_credentials(payload.get("credentials") or payload)
    except ProviderFailure as exc:
        raise HTTPException(status_code=400, detail={"code": exc.code, "message": exc.message, "details": exc.details})

@app.post("/transfer/start", dependencies=[Depends(require_token)])
async def transfer_start(payload: dict[str, Any]) -> dict[str, Any]:
    from .video_editor.job_runner import is_video_edit_payload
    if is_video_edit_payload(payload):
        src_prov = str((payload.get("source") or {}).get("provider") or "").lower()
        dst_prov = str((payload.get("target") or {}).get("provider") or "local").lower()
        src_items = (payload.get("source") or {}).get("items") or []
        if src_items and src_prov and src_prov not in PROVIDERS:
            raise HTTPException(status_code=400, detail={"code": "UNKNOWN_PROVIDER", "message": "Unknown source provider"})
        if dst_prov != "local" and dst_prov not in PROVIDERS:
            raise HTTPException(status_code=400, detail={"code": "UNKNOWN_PROVIDER", "message": "Unknown target provider"})
    else:
        for side in ("source", "target"):
            if (payload.get(side) or {}).get("provider") not in PROVIDERS:
                raise HTTPException(status_code=400, detail={"code": "UNKNOWN_PROVIDER", "message": f"Unknown {side} provider"})
    return manager.start(payload).view()

@app.get("/transfer/status/{job_id}", dependencies=[Depends(require_token)])
async def transfer_status(job_id: str) -> dict[str, Any]:
    job = manager.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail={"code": "JOB_NOT_FOUND", "message": "Job not found"})
    return job.view()

@app.get("/transfer/list", dependencies=[Depends(require_token)])
async def transfer_list() -> dict[str, Any]:
    return {"jobs": manager.list()}

@app.post("/transfer/resume/{job_id}", dependencies=[Depends(require_token)])
async def transfer_resume(job_id: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    try:
        job = manager.resume(job_id, payload if isinstance(payload, dict) else None)
        return job.view()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "JOB_NOT_FOUND", "message": str(exc)})
    except Exception as exc:
        raise HTTPException(status_code=500, detail={"code": "RESUME_FAILED", "message": str(exc)})

@app.post("/transfer/cancel/{job_id}", dependencies=[Depends(require_token)])
async def transfer_cancel(job_id: str) -> dict[str, Any]:
    if not manager.cancel(job_id):
        raise HTTPException(status_code=404, detail={"code": "JOB_NOT_FOUND", "message": "Job not found"})
    return {"ok": True, "jobId": job_id}

@app.delete("/transfer/{job_id}", dependencies=[Depends(require_token)])
@app.post("/transfer/delete/{job_id}", dependencies=[Depends(require_token)])
async def transfer_delete(job_id: str) -> dict[str, Any]:
    manager.delete(job_id)
    return {"ok": True, "jobId": job_id}

PREVIEW_CONFIRM_ACTIONS = {"preview_approve", "preview_approve_one", "preview_regenerate", "preview_skip"}


def resolve_safe_preview_file(job_id: str, pack_id: str, filename: str) -> Path:
    from .config import JOBS_DIR
    raw_jid = str(job_id or "").strip()
    raw_pack = str(pack_id or "").strip()
    raw_file = str(filename or "").strip()
    for part in (raw_jid, raw_pack, raw_file):
        if not part or "/" in part or "\\" in part or ".." in part or Path(part).name != part:
            raise FileNotFoundError("Invalid preview path parameters")
    root = (JOBS_DIR / raw_jid / "previews").resolve()
    target = (root / raw_pack / raw_file).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise FileNotFoundError("Preview file not found")
    return target


@app.get("/transfer/preview/{job_id}/{pack_id}/{filename}", dependencies=[Depends(require_token)])
async def transfer_preview_file(job_id: str, pack_id: str, filename: str) -> FileResponse:
    try:
        fpath = resolve_safe_preview_file(job_id, pack_id, filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail={"code": "PREVIEW_NOT_FOUND", "message": str(exc)})
    return FileResponse(fpath, media_type="video/mp4", filename=fpath.name)


@app.get("/transfer/export/{job_id}/{filename}")
async def transfer_export_file(
    job_id: str,
    filename: str,
    request: Request,
    token: str | None = None,
) -> FileResponse:
    supplied = str(token or request.headers.get("authorization", "").removeprefix("Bearer ").strip() or "").strip()
    if SERVER_TOKEN and supplied != SERVER_TOKEN:
        raise HTTPException(status_code=401, detail={"code": "UNAUTHORIZED", "message": "Invalid Colab token"})
    from .config import JOBS_DIR
    raw_jid = str(job_id or "").strip()
    raw_file = str(filename or "").strip()
    for part in (raw_jid, raw_file):
        if not part or "/" in part or "\\" in part or ".." in part or Path(part).name != part:
            raise HTTPException(status_code=404, detail={"code": "EXPORT_NOT_FOUND", "message": "Invalid export path"})
    root = (JOBS_DIR / raw_jid / "exports").resolve()
    target = (root / raw_file).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        # Fallback to output/ if staged export wasn't created
        out_root = (JOBS_DIR / raw_jid / "output").resolve()
        out_target = (out_root / raw_file).resolve()
        if out_target.is_relative_to(out_root) and out_target.is_file():
            target = out_target
        else:
            raise HTTPException(status_code=404, detail={"code": "EXPORT_NOT_FOUND", "message": "Export file not found"})
    return FileResponse(target, filename=target.name, content_disposition_type="attachment")


@app.post("/transfer/confirm/{job_id}", dependencies=[Depends(require_token)])
async def transfer_confirm(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    job = manager.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail={"code": "JOB_NOT_FOUND", "message": "Job not found"})
    action = payload.get("action")
    if action == "update_options":
        raw_opts = payload.get("options") if isinstance(payload.get("options"), dict) else (payload.get("payload") or payload)
        if isinstance(raw_opts, dict):
            opts = raw_opts.get("options") if isinstance(raw_opts.get("options"), dict) else raw_opts
            job.update_options(opts)
        return {"ok": True, "jobId": job_id, "action": action, "options": (job.payload or {}).get("options") or {}, "job": job.view()}
    if action == "sync_credentials":
        from .providers.pikpak import apply_live_credentials_sync
        sync_body = payload.get("payload") if isinstance(payload.get("payload"), dict) else payload
        synced = apply_live_credentials_sync(job, sync_body)
        return {"ok": True, "jobId": job_id, "action": action, "synced": synced}
    if action == "refresh_session_cookie":
        from .jobs.session_refresh import apply_session_cookie_refresh, record_session_refresh_error
        sync_body = payload.get("payload") if isinstance(payload.get("payload"), dict) else payload
        try:
            refreshed = apply_session_cookie_refresh(job, sync_body if isinstance(sync_body, dict) else {})
        except ValueError as exc:
            record_session_refresh_error(job, str(exc))
            raise HTTPException(status_code=400, detail={"code": "INVALID_SESSION_COOKIE", "message": str(exc)})
        resumed = False
        is_task_active = job_id in manager.tasks and not manager.tasks[job_id].done()
        if str(job.status or "").lower() in {"failed", "error", "completed", "interrupted", "cancelled"} and not is_task_active:
            job = manager.resume(job_id)
            resumed = True
        return {"ok": True, "jobId": job_id, "action": action, "refreshed": refreshed, "resumed": resumed, "job": job.view()}
    if action in PREVIEW_CONFIRM_ACTIONS:
        inc_opts = payload.get("options") if isinstance(payload.get("options"), dict) else None
        if isinstance(inc_opts, dict) and inc_opts:
            job.update_options(inc_opts)
        job.preview_action = str(action)
        job.preview_event.set()
        return {"ok": True, "jobId": job_id, "action": action, "job": job.view()}
    if action not in {"replace", "upload_new", "retry_upload", "cancel"}:
        raise HTTPException(status_code=400, detail={"code": "INVALID_ACTION", "message": "Invalid action"})
    if action == "retry_upload":
        target = payload.get("target") or {}
        if target.get("credentials"):
            from .jobs.transfer_job import apply_retry_target_update
            apply_retry_target_update(job, target)
            job.log(f"Retry upload with target account: {target.get('accountId') or target.get('account_id') or '-'}")
    if action == "cancel":
        job.preview_action = "cancel"
        job.preview_event.set()
        job.session_refresh_request = None
        job.session_refresh_event.set()
    job.confirm_action = action
    job.confirm_event.set()
    return {"ok": True, "jobId": job_id, "action": action}

@app.post("/transfer/options/{job_id}", dependencies=[Depends(require_token)])
@app.patch("/transfer/options/{job_id}", dependencies=[Depends(require_token)])
async def transfer_update_options(job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    job = manager.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail={"code": "JOB_NOT_FOUND", "message": "Job not found"})
    opts = payload.get("options") if isinstance(payload.get("options"), dict) else payload
    if isinstance(opts, dict):
        job.update_options(opts)
    return job.view()

@app.get("/transfer/logs/{job_id}", dependencies=[Depends(require_token)])
async def transfer_logs(job_id: str) -> dict[str, Any]:
    job = manager.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail={"code": "JOB_NOT_FOUND", "message": "Job not found"})
    return {"jobId": job_id, "logs": job.logs}

@app.get("/events/{job_id}", dependencies=[Depends(require_token)])
async def events(job_id: str) -> StreamingResponse:
    async def gen():
        while True:
            job = manager.get(job_id)
            if not job:
                yield "event: error\ndata: {}\n\n"
                return
            yield f"data: {json.dumps(job.view())}\n\n"
            if job.status in {"completed", "failed", "cancelled"}:
                return
            await asyncio.sleep(1)
    return StreamingResponse(gen(), media_type="text/event-stream")

@app.get("/")
async def root() -> dict[str, Any]:
    return {"ok": True, "serverUrl": PUBLIC_URL or "http://127.0.0.1:8000", "connectionToken": SERVER_TOKEN}
