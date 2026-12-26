"""Song registry and background job state manager for the Auralix API.

Persists uploaded song metadata and saved scenes under ``data/projects/<song_id>/``
so projects remain accessible across server restarts.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from auralix.engine.scene import AuralixScene

JobStatus = Literal["queued", "running", "done", "error", "cancelled"]
JobKind = Literal["separate", "render"]

SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")


def validate_safe_id(value: str, label: str = "id") -> str:
    """Reject empty or unsafe IDs to prevent path traversal attacks."""
    if not SAFE_ID_RE.match(value):
        raise ValueError(f"Invalid {label}: '{value}'. Use only letters, digits, '-' or '_'.")
    return value


@dataclass
class SongRecord:
    song_id: str
    filename: str
    audio_path: str
    sample_rate: int
    duration_s: float
    channels: int
    was_mono: bool
    created_at: float
    separated: bool = False
    preview: bool = False
    cache_dir: str | None = None
    stems: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    device_used: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "song_id": self.song_id,
            "filename": self.filename,
            "sample_rate": self.sample_rate,
            "duration_s": round(self.duration_s, 3),
            "channels": self.channels,
            "was_mono": self.was_mono,
            "created_at": self.created_at,
            "separated": self.separated,
            "preview": self.preview,
            "stem_names": list(self.stems.keys()),
            "device_used": self.device_used,
            "audio_url": f"/api/songs/{self.song_id}/audio",
        }


@dataclass
class JobRecord:
    job_id: str
    song_id: str
    kind: JobKind
    status: JobStatus = "queued"
    percent: float = 0.0
    message: str = "Queued..."
    result: dict[str, Any] | None = None
    error: str | None = None
    output_path: str | None = None
    cloud_stage: str | None = None
    kernel_url: str | None = None
    fallback_local: bool = False
    warning: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_public_dict(self) -> dict[str, Any]:
        data = {
            "job_id": self.job_id,
            "song_id": self.song_id,
            "kind": self.kind,
            "status": self.status,
            "percent": round(self.percent, 1),
            "message": self.message,
            "result": self.result,
            "error": self.error,
            "cloud_stage": self.cloud_stage,
            "kernel_url": self.kernel_url,
            "fallback_local": self.fallback_local,
            "warning": self.warning,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        if self.output_path:
            data["download_url"] = f"/api/jobs/{self.job_id}/download"
        return data


class ProjectStore:
    """Thread-safe store for songs, scenes, and background jobs."""

    def __init__(self, projects_dir: Path) -> None:
        self.projects_dir = Path(projects_dir)
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._songs: dict[str, SongRecord] = {}
        self._jobs: dict[str, JobRecord] = {}
        self._load_existing_songs()

    def _load_existing_songs(self) -> None:
        for meta_file in self.projects_dir.glob("*/meta.json"):
            try:
                raw = json.loads(meta_file.read_text(encoding="utf-8"))
                rec = SongRecord(**raw)
                if Path(rec.audio_path).is_file():
                    self._songs[rec.song_id] = rec
            except Exception:
                continue

    def song_dir(self, song_id: str) -> Path:
        validate_safe_id(song_id, "song_id")
        return self.projects_dir / song_id

    def new_song_id(self) -> str:
        return uuid.uuid4().hex[:12]

    def save_song(self, record: SongRecord) -> SongRecord:
        with self._lock:
            self._songs[record.song_id] = record
            folder = self.song_dir(record.song_id)
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "meta.json").write_text(json.dumps(asdict(record), indent=2), encoding="utf-8")
            return record

    def get_song(self, song_id: str) -> SongRecord | None:
        with self._lock:
            return self._songs.get(song_id)

    def list_songs(self) -> list[SongRecord]:
        with self._lock:
            return sorted(self._songs.values(), key=lambda s: s.created_at, reverse=True)

    def get_scene_path(self, song_id: str) -> Path:
        return self.song_dir(song_id) / "scene.json"

    def save_scene(self, song_id: str, scene: AuralixScene) -> AuralixScene:
        with self._lock:
            scene_path = self.get_scene_path(song_id)
            scene.to_json(scene_path)
            return scene

    def load_scene(self, song_id: str) -> AuralixScene | None:
        with self._lock:
            scene_path = self.get_scene_path(song_id)
            if not scene_path.is_file():
                return None
            return AuralixScene.from_json(scene_path)

    def create_job(self, song_id: str, kind: JobKind, message: str = "Queued...") -> JobRecord:
        with self._lock:
            job = JobRecord(
                job_id=uuid.uuid4().hex[:12],
                song_id=song_id,
                kind=kind,
                message=message,
            )
            self._jobs[job.job_id] = job
            return job

    def update_job(
        self,
        job_id: str,
        *,
        status: JobStatus | None = None,
        percent: float | None = None,
        message: str | None = None,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        output_path: str | None = None,
        cloud_stage: str | None = None,
        kernel_url: str | None = None,
        fallback_local: bool | None = None,
        warning: str | None = None,
    ) -> JobRecord:
        with self._lock:
            job = self._jobs[job_id]
            if status is not None:
                job.status = status
            if percent is not None:
                job.percent = max(0.0, min(100.0, float(percent)))
            if message is not None:
                job.message = message
            if result is not None:
                job.result = result
            if error is not None:
                job.error = error
            if output_path is not None:
                job.output_path = output_path
            if cloud_stage is not None:
                job.cloud_stage = cloud_stage
            if kernel_url is not None:
                job.kernel_url = kernel_url
            if fallback_local is not None:
                job.fallback_local = fallback_local
            if warning is not None:
                job.warning = warning
            job.updated_at = time.time()
            return job

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)
