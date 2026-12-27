"""Cloud Mode (Kaggle) batch job manager with deduplication, cancel, and safe fallback."""

from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable

from auralix.cloud.kaggle_client import CloudClient, CloudError, OfficialKaggleClient
from auralix.cloud.packaging import (
    compute_engine_version,
    compute_split_job_key,
    sha256_file,
    stage_engine_dataset,
    stage_job_dataset,
    verify_result_manifest,
)
from auralix.cloud.runner_script import stage_kernel_bundle
from auralix.config import CloudConfig

CloudStageCallback = Callable[[str, float, str, str | None, str | None], None]
# Args: (stage, percent, message, kernel_url, warning)


class CloudCancelled(Exception):
    """Internal control-flow signal: MUST NEVER trigger local fallback."""


def _dir_size_bytes(path: Path) -> int:
    if not path.is_dir():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


class CloudJobManager:
    """Manages private Kaggle dataset staging, notebook execution, checksums, and registry."""

    def __init__(
        self,
        *,
        repo_root: Path,
        hrtf_path: Path,
        config: CloudConfig,
        client: CloudClient | None = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.hrtf_path = Path(hrtf_path)
        self.config = config
        self.client: CloudClient = client or OfficialKaggleClient()
        self.staging_root = Path(config.staging_dir)
        self.staging_root.mkdir(parents=True, exist_ok=True)
        self._registry_path = self.staging_root / "registry.json"
        self._lock = threading.RLock()
        self._cancel_events: dict[str, threading.Event] = {}

    def _load_registry(self) -> dict[str, Any]:
        with self._lock:
            if not self._registry_path.is_file():
                return {"engine_datasets": {}, "jobs": {}, "job_datasets": []}
            try:
                return json.loads(self._registry_path.read_text(encoding="utf-8"))
            except Exception:
                return {"engine_datasets": {}, "jobs": {}, "job_datasets": []}

    def _save_registry(self, data: dict[str, Any]) -> None:
        with self._lock:
            self.staging_root.mkdir(parents=True, exist_ok=True)
            self._registry_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def register_cancel_token(self, job_id: str) -> threading.Event:
        with self._lock:
            ev = threading.Event()
            self._cancel_events[job_id] = ev
            return ev

    def cancel_job(self, job_id: str) -> bool:
        """Signal local polling/downloading to stop immediately (never triggers fallback)."""
        with self._lock:
            ev = self._cancel_events.get(job_id)
            if ev is not None:
                ev.set()
                return True
            return False

    def clear_cancel_token(self, job_id: str) -> None:
        with self._lock:
            self._cancel_events.pop(job_id, None)

    def status_summary(self) -> dict[str, Any]:
        auth = self.client.check_auth()
        manifest = compute_engine_version(self.repo_root, self.hrtf_path)
        return {
            "enabled_default": self.config.enabled,
            "auto_fallback_local": self.config.auto_fallback_local,
            "machine_shape": self.config.machine_shape,
            "queue_timeout_seconds": self.config.queue_timeout_seconds,
            "processing_timeout_seconds": self.config.processing_timeout_seconds,
            "engine_version": manifest.engine_version,
            "auth": auth.to_dict(),
            "job_dataset_count": len(self._load_registry().get("job_datasets", [])),
        }

    def list_job_datasets(self) -> list[dict[str, Any]]:
        reg = self._load_registry()
        return list(reg.get("job_datasets", []))

    def delete_job_dataset(self, slug: str) -> dict[str, Any]:
        """Explicit user-confirmed deletion of one tracked Kaggle job dataset."""
        reg = self._load_registry()
        entries = list(reg.get("job_datasets", []))
        target = next((e for e in entries if e.get("slug") == slug), None)
        if target is None:
            raise CloudError(f"Job dataset '{slug}' was not found in the local registry.")

        self.client.delete_dataset(slug)

        local_dir = target.get("local_dir")
        if local_dir:
            p = Path(local_dir)
            if p.exists() and self.staging_root.resolve() in p.resolve().parents:
                shutil.rmtree(p, ignore_errors=True)

        reg["job_datasets"] = [e for e in entries if e.get("slug") != slug]
        self._save_registry(reg)
        return {"deleted": True, "slug": slug}

    def run_cloud_separation(
        self,
        *,
        job_id: str,
        audio_path: Path,
        preview: bool,
        preview_seconds: int,
        model_name: str,
        segment_seconds: int,
        overlap: float = 0.1,
        shifts: int = 0,
        residual_groups: int = 3,
        cache_dest_root: Path,
        stage_cb: CloudStageCallback,
        cancel_event: threading.Event,
    ) -> dict[str, Any]:
        """Execute Phase 1 cloud stem separation.

        Raises:
            CloudCancelled: when cancelled by user (caller MUST NOT fall back locally!).
            CloudError: when Kaggle fails, times out, or verification fails.
        """
        def _check_cancel() -> None:
            if cancel_event.is_set():
                raise CloudCancelled("Cloud job cancelled by user.")

        auth = self.client.check_auth()
        if not auth.configured or not auth.username:
            raise CloudError(f"Kaggle Cloud Mode is not configured: {auth.hint}")

        engine_manifest = compute_engine_version(self.repo_root, self.hrtf_path)
        audio_sha = sha256_file(audio_path)
        job_key = compute_split_job_key(
            audio_sha256=audio_sha,
            preview=preview,
            model_name=model_name,
            segment_seconds=segment_seconds,
            overlap=overlap,
            shifts=shifts,
            residual_groups=residual_groups,
            engine_version=engine_manifest.engine_version,
        )

        # Deduplication: never repeat a job for the same song, settings, and engine_version
        reg = self._load_registry()
        prev = reg.get("jobs", {}).get(job_key)
        if prev and prev.get("status") == "done":
            prev_out = Path(prev.get("output_dir", ""))
            if (prev_out / "result_manifest.json").is_file():
                verify_result_manifest(
                    prev_out,
                    expected_engine_version=engine_manifest.engine_version,
                    expected_job_key=job_key,
                )
                stage_cb("done", 100.0, "Reused verified cloud stems from cache.", prev.get("kernel_url"), None)
                return {**prev, "reused": True}

        _check_cancel()

        username = auth.username
        engine_slug = f"{username}/auralix-engine-{engine_manifest.engine_version}"
        job_slug = f"{username}/auralix-job-{job_key}"
        kernel_slug = f"{username}/auralix-run-{job_key}"
        kernel_url = f"https://www.kaggle.com/code/{kernel_slug}"

        job_root = self.staging_root / job_key
        engine_dir = self.staging_root / f"engine_{engine_manifest.engine_version}"
        job_data_dir = job_root / "dataset"
        kernel_dir = job_root / "kernel"
        download_dir = job_root / "output"

        # Stage 1: Uploading (engine dataset once per engine_version + job dataset)
        stage_cb("uploading", 8.0, "Packaging engine code and audio for private Kaggle datasets...", None, None)

        if engine_manifest.engine_version not in reg.get("engine_datasets", {}):
            stage_engine_dataset(
                engine_dir, self.repo_root, self.hrtf_path, engine_manifest, engine_slug
            )
            _check_cancel()
            self.client.ensure_dataset_uploaded(
                engine_slug, engine_dir, f"Auralix engine {engine_manifest.engine_version}"
            )
            stage_cb("uploading", 18.0, "Waiting for Kaggle engine dataset to become ready...", None, None)
            self.client.wait_dataset_ready(
                engine_slug,
                self.config.dataset_ready_timeout_seconds,
                self.config.poll_interval_seconds,
                cancel_check=cancel_event.is_set,
            )
            _check_cancel()
            reg = self._load_registry()
            reg.setdefault("engine_datasets", {})[engine_manifest.engine_version] = {
                "slug": engine_slug,
                "uploaded_at": time.time(),
            }
            self._save_registry(reg)

        job_spec = {
            "kind": "separate",
            "preview": preview,
            "preview_seconds": preview_seconds,
            "model_name": model_name,
            "segment_seconds": int(segment_seconds),
            "overlap": float(overlap),
            "shifts": int(shifts),
            "residual_groups": int(residual_groups),
            "engine_version": engine_manifest.engine_version,
        }
        stage_job_dataset(
            job_data_dir,
            audio_path=audio_path,
            job_spec=job_spec,
            dataset_slug=job_slug,
            job_key=job_key,
        )
        _check_cancel()
        self.client.ensure_dataset_uploaded(
            job_slug, job_data_dir, f"Auralix split job {job_key}"
        )

        # Record job dataset for manual user-confirmed cleanup (NEVER auto-delete)
        reg = self._load_registry()
        ds_list = [e for e in reg.get("job_datasets", []) if e.get("slug") != job_slug]
        ds_list.append(
            {
                "slug": job_slug,
                "job_key": job_key,
                "engine_version": engine_manifest.engine_version,
                "local_dir": str(job_data_dir),
                "size_bytes": _dir_size_bytes(job_data_dir),
                "created_at": time.time(),
            }
        )
        reg["job_datasets"] = ds_list
        self._save_registry(reg)

        stage_cb("uploading", 28.0, "Waiting for Kaggle job dataset to become ready...", None, None)
        self.client.wait_dataset_ready(
            job_slug,
            self.config.dataset_ready_timeout_seconds,
            self.config.poll_interval_seconds,
            cancel_check=cancel_event.is_set,
        )
        _check_cancel()

        # Stage 2: Push private GPU notebook ONLY after both datasets report ready.
        # Note: Kaggle CLI v2 derives the final slug from `title`, so keep them identical.
        stage_kernel_bundle(
            kernel_dir,
            kernel_slug=kernel_slug,
            title=f"auralix-run-{job_key}",
            engine_dataset_slug=engine_slug,
            job_dataset_slug=job_slug,
            machine_shape=self.config.machine_shape,
        )
        kernel_url = self.client.push_kernel(kernel_dir)
        stage_cb("queued", 35.0, "Kaggle GPU notebook queued...", kernel_url, None)

        # Stage 3: Poll with SEPARATE queue and processing timeouts
        poll_step = max(0.05, float(self.config.poll_interval_seconds))
        queue_start = time.monotonic()
        processing_start: float | None = None

        while True:
            _check_cancel()
            status = self.client.get_kernel_status(kernel_slug)

            if status == "complete":
                break
            if status == "error":
                raise CloudError(
                    f"Remote Kaggle job failed. Check notebook logs at {kernel_url}"
                )

            if status == "running":
                if processing_start is None:
                    processing_start = time.monotonic()
                elapsed_proc = time.monotonic() - processing_start
                if elapsed_proc > self.config.processing_timeout_seconds:
                    raise CloudError(
                        f"Processing timeout after {self.config.processing_timeout_seconds:.0f}s. "
                        f"WARNING: the remote Kaggle job may still be running and using GPU quota ({kernel_url})."
                    )
                pct = min(82.0, 42.0 + (elapsed_proc / max(1.0, self.config.processing_timeout_seconds)) * 38.0)
                stage_cb("processing", pct, "Processing stems on Kaggle GPU...", kernel_url, None)
            else:
                elapsed_q = time.monotonic() - queue_start
                if elapsed_q > self.config.queue_timeout_seconds:
                    raise CloudError(
                        f"Queue timeout after {self.config.queue_timeout_seconds:.0f}s. "
                        f"WARNING: the remote Kaggle job may still be queued/running and using GPU quota ({kernel_url})."
                    )
                stage_cb("queued", 36.0, "Waiting in Kaggle GPU queue...", kernel_url, None)

            if cancel_event.wait(poll_step):
                raise CloudCancelled("Cloud job cancelled by user.")

        # Stage 4: Download & SHA-256 verify before touching local cache
        _check_cancel()
        stage_cb("downloading", 86.0, "Downloading separated stems from Kaggle...", kernel_url, None)
        if download_dir.exists():
            shutil.rmtree(download_dir)
        self.client.download_kernel_output(kernel_slug, download_dir)
        _check_cancel()

        stage_cb("downloading", 92.0, "Verifying SHA-256 checksums and engine version...", kernel_url, None)
        verified = verify_result_manifest(
            download_dir,
            expected_engine_version=engine_manifest.engine_version,
            expected_job_key=job_key,
        )

        # Copy verified stems into the standard local cache directory
        outputs_dir = download_dir / "outputs"
        final_cache_dir = Path(cache_dest_root) / f"cloud_{job_key}"
        if final_cache_dir.exists():
            shutil.rmtree(final_cache_dir)
        final_cache_dir.mkdir(parents=True, exist_ok=True)

        stems_map: dict[str, str] = {}
        for rel_name, info in verified["files"].items():
            src = download_dir / rel_name
            dst = final_cache_dir / src.name
            shutil.copy2(src, dst)
            if "stem_id" in info:
                stems_map[str(info["stem_id"])] = str(dst)

        meta_path = final_cache_dir / "metadata.json"
        object_meta: dict[str, dict[str, Any]] = {}
        if meta_path.is_file():
            try:
                raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                object_meta = dict(raw_meta.get("object_metadata", {}))
            except Exception:
                object_meta = {}

        record = {
            "status": "done",
            "job_key": job_key,
            "engine_version": engine_manifest.engine_version,
            "kernel_slug": kernel_slug,
            "kernel_url": kernel_url,
            "output_dir": str(download_dir),
            "cache_dir": str(final_cache_dir),
            "stems": stems_map,
            "object_metadata": object_meta,
            "sample_rate": int(verified.get("sample_rate", 44100)),
            "duration_s": float(verified.get("duration_s", 0.0)),
            "device_used": str(verified.get("device_used", "kaggle-gpu")),
            "segment_seconds": int(verified.get("segment_seconds", segment_seconds)),
            "overlap": float(verified.get("overlap", overlap)),
            "shifts": int(verified.get("shifts", shifts)),
            "residual_groups": int(verified.get("residual_groups", residual_groups)),
            "reconstruction_snr_db": float(verified.get("reconstruction_snr_db", 0.0)),
            "runtime_versions": verified.get("runtime_versions", {}),
            "completed_at": time.time(),
            "reused": False,
        }
        reg = self._load_registry()
        reg.setdefault("jobs", {})[job_key] = record
        self._save_registry(reg)
        return record
