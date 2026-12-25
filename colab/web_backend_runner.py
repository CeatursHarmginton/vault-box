"""Dedicated runner for VaultBox Web Backend (FastAPI + Cloudflared + 8h/1h Rotation) on Colab.

Separate from colab/server_launcher.ipynb (which is for Colab Transfer/AI workers).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PORT = int(os.environ.get("VAULTBOX_PORT", "8765"))
_URL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def _wait_health(timeout_sec: int = 60) -> bool:
    deadline = time.time() + timeout_sec
    url = f"http://127.0.0.1:{PORT}/api/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
    return False


def _start_rotation(server_id: str, *, quiet: bool = False) -> None:
    url = f"http://127.0.0.1:{PORT}/api/colab/rotation/start"
    body = json.dumps(
        {
            "active_server_id": server_id,
            "public_url": server_id,
            "mode": "colab_cf",
            "skip_provision": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            if not quiet:
                print("[ROTATION]", resp.read().decode("utf-8", errors="ignore"))
    except Exception as exc:
        print("[ROTATION] Warning:", exc)


def main() -> None:
    os.chdir(PROJECT_ROOT)
    (PROJECT_ROOT / "frontend" / "static").mkdir(parents=True, exist_ok=True)
    os.environ["PYTHONPATH"] = str(PROJECT_ROOT)
    os.environ.setdefault("VAULTBOX_WEB_MODE", "1")
    os.environ.setdefault("VAULTBOX_REQUIRE_AUTH", "1")

    limit_concurrency = str(int(os.environ.get("VAULTBOX_LIMIT_CONCURRENCY", "256")))
    timeout_keep_alive = str(int(os.environ.get("VAULTBOX_KEEP_ALIVE_SECONDS", "30")))
    uvicorn_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.app.main:app",
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
        "--limit-concurrency",
        limit_concurrency,
        "--backlog",
        "2048",
        "--timeout-keep-alive",
        timeout_keep_alive,
        "--no-access-log",
        "--log-level",
        "warning",
    ]
    print("[WEB-BACKEND] Starting FastAPI on port", PORT)
    api_proc = subprocess.Popen(uvicorn_cmd)

    if not _wait_health(timeout_sec=90):
        api_proc.terminate()
        raise RuntimeError("VaultBox Web Backend failed healthcheck")

    tunnel_token = (os.environ.get("CLOUDFLARE_TUNNEL_TOKEN") or "").strip()
    if tunnel_token:
        cf_cmd = ["cloudflared", "tunnel", "--no-autoupdate", "run", "--token", tunnel_token]
    else:
        cf_cmd = ["cloudflared", "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{PORT}"]

    print("[TUNNEL] Starting cloudflared...")
    cf_proc = subprocess.Popen(cf_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

    public_url = (os.environ.get("VAULTBOX_PUBLIC_BACKEND_URL") or "").strip()
    web_app_url = (os.environ.get("VAULTBOX_WEB_APP_URL") or "").strip().rstrip("/")
    announced = False

    try:
        assert cf_proc.stdout is not None
        last_heartbeat = 0.0
        for line in cf_proc.stdout:
            if not public_url:
                m = _URL_RE.search(line)
                if m:
                    public_url = m.group(0)
            if public_url and not announced:
                announced = True
                _start_rotation(public_url)
                last_heartbeat = time.time()
                print("=" * 64)
                print("VaultBox Web Backend READY (Direct Streaming):", public_url)
                if web_app_url:
                    print(f"Open Vercel Web App: {web_app_url}/?api={public_url}")
                print("=" * 64)
            elif public_url and announced and (time.time() - last_heartbeat) >= 120.0:
                last_heartbeat = time.time()
                _start_rotation(public_url, quiet=True)
            if api_proc.poll() is not None:
                raise RuntimeError("FastAPI process exited unexpectedly")
    finally:
        for proc in (cf_proc, api_proc):
            if proc and proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    main()
