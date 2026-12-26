r"""Single-command launcher for Auralix (FastAPI backend + Vite frontend in one terminal).

Usage:
    .\.venv\Scripts\python.exe scripts/start.py
    .\.venv\Scripts\python.exe scripts/start.py --no-browser
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

API_URL = "http://127.0.0.1:8000"
WEB_URL = "http://127.0.0.1:5173"


def _stream_output(proc: subprocess.Popen[str], prefix: str) -> None:
    if proc.stdout is None:
        return
    for line in proc.stdout:
        print(f"[{prefix}] {line}", end="", flush=True)


def _wait_for_url(url: str, timeout_s: float = 25.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.5) as resp:
                if resp.status < 500:
                    return True
        except Exception:
            time.sleep(0.4)
    return False


def _kill_tree(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        proc.terminate()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    venv_python = repo_root / ".venv" / "Scripts" / "python.exe"
    python_exe = str(venv_python if venv_python.is_file() else Path(sys.executable))
    npm_exe = shutil.which("npm.cmd") or shutil.which("npm")
    web_dir = repo_root / "web"

    if not npm_exe:
        print("[ERROR] npm was not found on PATH. Install Node.js to run the frontend.", file=sys.stderr)
        return 1
    if not (web_dir / "node_modules").is_dir():
        print("[ERROR] web/node_modules missing. Run scripts/setup.ps1 first.", file=sys.stderr)
        return 1

    print("=" * 60)
    print("  AURALIX — Starting Backend + Frontend in one terminal")
    print(f"  API: {API_URL}  |  Web UI: {WEB_URL}")
    print("  Press Ctrl+C to stop both servers.")
    print("=" * 60, flush=True)

    api_proc = subprocess.Popen(
        [python_exe, "-m", "uvicorn", "auralix.api.app:app", "--host", "127.0.0.1", "--port", "8000"],
        cwd=str(repo_root),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    web_proc = subprocess.Popen(
        [npm_exe, "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173"],
        cwd=str(web_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    threading.Thread(target=_stream_output, args=(api_proc, "API"), daemon=True).start()
    threading.Thread(target=_stream_output, args=(web_proc, "WEB"), daemon=True).start()

    no_browser = "--no-browser" in sys.argv
    if not no_browser:
        def open_when_ready() -> None:
            api_ok = _wait_for_url(f"{API_URL}/api/health", timeout_s=30.0)
            web_ok = _wait_for_url(WEB_URL, timeout_s=30.0)
            if api_ok and web_ok:
                print(f"\n[AURALIX] Ready! Opening {WEB_URL} ...\n", flush=True)
                webbrowser.open(WEB_URL)
        threading.Thread(target=open_when_ready, daemon=True).start()

    try:
        while True:
            if api_proc.poll() is not None:
                print(f"\n[AURALIX] Backend exited (code {api_proc.returncode}). Stopping frontend...", flush=True)
                break
            if web_proc.poll() is not None:
                print(f"\n[AURALIX] Frontend exited (code {web_proc.returncode}). Stopping backend...", flush=True)
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[AURALIX] Shutting down backend and frontend...", flush=True)
    finally:
        _kill_tree(web_proc)
        _kill_tree(api_proc)
        print("[AURALIX] Both servers stopped cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
