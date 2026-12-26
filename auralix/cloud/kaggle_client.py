"""Official Kaggle API client wrapper (v1.8+ auth compatible, zero secrets logged).

Supports:
  - Modern personal access token: ``~/.kaggle/access_token`` (``KGAT_...``) or
    ``KAGGLE_API_TOKEN`` environment variable.
  - Legacy credentials: ``~/.kaggle/kaggle.json`` or ``KAGGLE_USERNAME`` + ``KAGGLE_KEY``.
Never logs, prints, returns, or copies any token or API key.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

KernelStatus = Literal["queued", "running", "complete", "error", "unknown"]


class CloudError(RuntimeError):
    """Raised when a Kaggle API call fails or times out."""


@dataclass(frozen=True)
class KaggleAuthStatus:
    """Safe, secret-free credential readiness report."""

    kaggle_installed: bool
    configured: bool
    auth_method: Literal["oauth", "access_token", "kaggle_json", "env", "none"]
    username: str | None
    hint: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_kaggle_auth(home_dir: Path | None = None) -> KaggleAuthStatus:
    """Inspect presence of Kaggle CLI and user credentials WITHOUT reading/logging secrets."""
    installed = importlib.util.find_spec("kaggle") is not None
    home = Path(home_dir) if home_dir is not None else Path.home()
    kaggle_dir = home / ".kaggle"
    access_token_file = kaggle_dir / "access_token"
    kaggle_json_file = kaggle_dir / "kaggle.json"

    env_username = os.environ.get("KAGGLE_USERNAME") or None
    if os.environ.get("KAGGLE_API_TOKEN") or (env_username and os.environ.get("KAGGLE_KEY")):
        return KaggleAuthStatus(
            kaggle_installed=installed,
            configured=installed,
            auth_method="env",
            username=env_username,
            hint="Ready via environment credentials." if installed else "Install optional extra: pip install -e '.[cloud]'.",
        )

    if access_token_file.is_file():
        return KaggleAuthStatus(
            kaggle_installed=installed,
            configured=installed,
            auth_method="access_token",
            username=env_username,
            hint="Ready via ~/.kaggle/access_token." if installed else "Install optional extra: pip install -e '.[cloud]'.",
        )

    if kaggle_json_file.is_file():
        username: str | None = None
        try:
            raw = json.loads(kaggle_json_file.read_text(encoding="utf-8"))
            u = raw.get("username")
            if isinstance(u, str) and u.strip():
                username = u.strip()
        except Exception:
            username = None
        return KaggleAuthStatus(
            kaggle_installed=installed,
            configured=installed and username is not None,
            auth_method="kaggle_json",
            username=username,
            hint=(
                "Ready via ~/.kaggle/kaggle.json."
                if installed and username
                else "Install optional extra: pip install -e '.[cloud]'."
            ),
        )

    # Kaggle CLI v2+ OAuth login (`kaggle auth login`): inspect safe `kaggle config view` output
    if installed and home_dir is None:
        try:
            proc = subprocess.run(
                [sys.executable, "-m", "kaggle", "config", "view"],
                capture_output=True,
                text=True,
                timeout=15.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                parsed_user: str | None = None
                parsed_method: str | None = None
                for raw_line in proc.stdout.splitlines():
                    line = raw_line.strip()
                    if line.lower().startswith("- username:"):
                        val = line.split(":", 1)[1].strip()
                        if val and val.lower() != "none":
                            parsed_user = val
                    elif line.lower().startswith("- auth_method:"):
                        parsed_method = line.split(":", 1)[1].strip().upper()
                if parsed_user and parsed_method in ("OAUTH", "ACCESS_TOKEN", "LEGACY_API_KEY"):
                    return KaggleAuthStatus(
                        kaggle_installed=True,
                        configured=True,
                        auth_method="oauth" if parsed_method == "OAUTH" else (
                            "access_token" if parsed_method == "ACCESS_TOKEN" else "kaggle_json"
                        ),
                        username=parsed_user,
                        hint=f"Ready via Kaggle CLI ({parsed_method}).",
                    )
        except Exception:
            pass

    return KaggleAuthStatus(
        kaggle_installed=installed,
        configured=False,
        auth_method="none",
        username=None,
        hint=(
            "Place access_token or kaggle.json in ~/.kaggle/ (or run `kaggle auth login`)."
            if installed
            else "Install `pip install -e '.[cloud]'` and place access_token or kaggle.json in ~/.kaggle/."
        ),
    )


class CloudClient(Protocol):
    """Abstract Kaggle backend protocol (allows deterministic offline testing)."""

    def check_auth(self) -> KaggleAuthStatus: ...

    def ensure_dataset_uploaded(self, slug: str, dir_path: Path, message: str) -> None: ...

    def wait_dataset_ready(
        self,
        slug: str,
        timeout_seconds: float,
        poll_interval_seconds: float,
        cancel_check: Any = None,
    ) -> None: ...

    def push_kernel(self, kernel_dir: Path) -> str: ...

    def get_kernel_status(self, slug: str) -> KernelStatus: ...

    def download_kernel_output(self, slug: str, dest_dir: Path) -> None: ...

    def delete_dataset(self, slug: str) -> None: ...


class OfficialKaggleClient:
    """Executes official ``kaggle`` CLI subcommands without touching/logging credential values."""

    def _run(self, args: list[str], timeout_s: float = 300.0) -> str:
        cmd = [sys.executable, "-m", "kaggle", *args]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
        except FileNotFoundError as exc:
            raise CloudError("Kaggle CLI is not installed. Run: pip install -e '.[cloud]'.") from exc
        except subprocess.TimeoutExpired as exc:
            raise CloudError(f"Kaggle CLI command timed out: {' '.join(args[:3])}") from exc

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "Unknown Kaggle CLI error").strip()
            # Keep error concise and never accidentally dump huge payloads
            raise CloudError(err[:400])
        return (proc.stdout or "").strip()

    def check_auth(self) -> KaggleAuthStatus:
        return detect_kaggle_auth()

    def _dataset_exists(self, slug: str) -> bool:
        try:
            out = self._run(["datasets", "status", slug], timeout_s=30.0).lower()
            return "404" not in out and "not found" not in out
        except CloudError:
            return False

    def ensure_dataset_uploaded(self, slug: str, dir_path: Path, message: str) -> None:
        if self._dataset_exists(slug):
            self._run(
                ["datasets", "version", "-p", str(dir_path), "-m", message, "--dir-mode", "zip"],
                timeout_s=600.0,
            )
        else:
            # Private by default (never pass --public)
            self._run(
                ["datasets", "create", "-p", str(dir_path), "--dir-mode", "zip"],
                timeout_s=600.0,
            )

    def wait_dataset_ready(
        self,
        slug: str,
        timeout_seconds: float,
        poll_interval_seconds: float,
        cancel_check: Any = None,
    ) -> None:
        deadline = time.monotonic() + max(5.0, float(timeout_seconds))
        step = max(0.5, min(float(poll_interval_seconds), 15.0))
        while time.monotonic() < deadline:
            if cancel_check is not None and cancel_check():
                return
            out = self._run(["datasets", "status", slug], timeout_s=30.0).lower()
            if "ready" in out:
                return
            if "error" in out or "failed" in out:
                raise CloudError(f"Kaggle dataset '{slug}' entered error state: {out}")
            time.sleep(step)
        raise CloudError(
            f"Timed out waiting for Kaggle dataset '{slug}' to become ready ({timeout_seconds:.0f}s)."
        )

    def push_kernel(self, kernel_dir: Path) -> str:
        meta = json.loads((Path(kernel_dir) / "kernel-metadata.json").read_text(encoding="utf-8"))
        slug = str(meta["id"])
        out = self._run(["kernels", "push", "-p", str(kernel_dir)], timeout_s=120.0)
        # Prefer the real URL echoed by Kaggle CLI if present
        import re
        match = re.search(r"https://www\.kaggle\.com/code/[^\s]+", out)
        return match.group(0).rstrip(".,)") if match else f"https://www.kaggle.com/code/{slug}"

    def get_kernel_status(self, slug: str) -> KernelStatus:
        out = self._run(["kernels", "status", slug], timeout_s=30.0).lower()
        if "complete" in out:
            return "complete"
        if "error" in out or "cancel" in out:
            return "error"
        if "running" in out:
            return "running"
        if "queued" in out or "pending" in out:
            return "queued"
        return "unknown"

    def download_kernel_output(self, slug: str, dest_dir: Path) -> None:
        Path(dest_dir).mkdir(parents=True, exist_ok=True)
        self._run(["kernels", "output", slug, "-p", str(dest_dir)], timeout_s=600.0)

    def delete_dataset(self, slug: str) -> None:
        # Called ONLY on explicit user confirmation from DELETE /api/cloud/datasets/{slug}
        self._run(["datasets", "delete", slug, "--yes"], timeout_s=60.0)
