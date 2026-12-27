"""REST and WebSocket routes for the Auralix backend API."""

from __future__ import annotations

import csv
import json
import threading
import time
from datetime import datetime, timezone
from math import gcd
from pathlib import Path
from typing import Any, Literal

import soundfile as sf
from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, ValidationError
from scipy.signal import resample_poly

from auralix.ai.modes import apply_mode_profile, detect_content_mode
from auralix.ai.placement import generate_initial_scene
from auralix.ai.separator import (
    MIN_DURATION_SECONDS,
    SUPPORTED_EXTENSIONS,
    AudioValidationError,
    load_audio_for_separation,
    separate_song,
)
from auralix.api.jobs import JobRecord, ProjectStore, SongRecord, validate_safe_id
from auralix.api.ws import ConnectionHub
from auralix.cloud.kaggle_client import CloudError
from auralix.cloud.manager import CloudCancelled, CloudJobManager
from auralix.engine.adm_export import scene_to_adm_xml
from auralix.engine.clarity import measure_lufs
from auralix.engine.hrtf import load_hrtf
from auralix.engine.output_tuning import render_scene_for_output
from auralix.engine.renderer import RendererConfig
from auralix.engine.scene import AuralixScene, Vec3
from auralix.system import resolve_compute_profile

MAX_UPLOAD_BYTES = 150 * 1024 * 1024  # 150 MB safeguard

router = APIRouter()


class SeparateRequest(BaseModel):
    preview: bool = False
    force: bool = False


class ObjectUpdateMessage(BaseModel):
    type: str = "object_update"
    id: str = Field(..., min_length=1, max_length=64)
    position: Vec3 | None = None
    gain: float | None = Field(default=None, ge=0.0, le=4.0)
    size: float | None = Field(default=None, ge=0.0, le=1.0)
    mute: bool | None = None
    solo: bool | None = None


class HeadPoseMessage(BaseModel):
    type: str = "head_pose"
    yaw: float = Field(..., ge=-360.0, le=360.0)
    pitch: float = Field(..., ge=-180.0, le=180.0)
    roll: float = Field(..., ge=-180.0, le=180.0)
    source: str = Field(default="webcam", max_length=32)


class EvalResultCreate(BaseModel):
    listener_id: str = Field(default="anonymous", min_length=1, max_length=64)
    song_name: str = Field(default="Unknown Track", min_length=1, max_length=120)
    auralix_clip: Literal["X", "Y"]
    preferred: Literal["original", "auralix", "tie"]
    immersion: int = Field(..., ge=1, le=5)
    clarity: int = Field(..., ge=1, le=5)
    naturalness: int = Field(..., ge=1, le=5)
    notes: str = Field(default="", max_length=240)
    spatial_amount: float | None = Field(default=None, ge=0.0, le=1.0)
    detail_enabled: bool | None = Field(default=None)
    detail_amount: float | None = Field(default=None, ge=0.0, le=100.0)
    preset: Literal["headphones", "earbuds", "speakers"] | None = Field(default=None)
    lufs_match_ab: bool | None = Field(default=None)


EVAL_CSV_FIELDS = [
    "timestamp",
    "listener_id",
    "song_name",
    "auralix_clip",
    "preferred",
    "immersion",
    "clarity",
    "naturalness",
    "notes",
    "spatial_amount",
    "detail_enabled",
    "detail_amount",
    "preset",
    "lufs_match_ab",
]
_eval_lock = threading.Lock()


def _eval_csv_path(request: Request) -> Path:
    eval_dir: Path = request.app.state.eval_dir
    eval_dir.mkdir(parents=True, exist_ok=True)
    return eval_dir / "results.csv"


def _summarize_eval_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    if count == 0:
        return {
            "count": 0,
            "preferred_counts": {"auralix": 0, "original": 0, "tie": 0},
            "mean_immersion": 0.0,
            "mean_clarity": 0.0,
            "mean_naturalness": 0.0,
        }
    pref_counts = {"auralix": 0, "original": 0, "tie": 0}
    for r in rows:
        p = str(r.get("preferred", "tie"))
        if p in pref_counts:
            pref_counts[p] += 1
    return {
        "count": count,
        "preferred_counts": pref_counts,
        "mean_immersion": round(sum(float(r["immersion"]) for r in rows) / count, 2),
        "mean_clarity": round(sum(float(r["clarity"]) for r in rows) / count, 2),
        "mean_naturalness": round(sum(float(r["naturalness"]) for r in rows) / count, 2),
    }


def _store(request: Request) -> ProjectStore:
    return request.app.state.store


def _hub(request: Request) -> ConnectionHub:
    return request.app.state.hub


def _cloud(request: Request) -> CloudJobManager:
    return request.app.state.cloud_manager


def _require_song(store: ProjectStore, song_id: str) -> SongRecord:
    try:
        validate_safe_id(song_id, "song_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    song = store.get_song(song_id)
    if song is None:
        raise HTTPException(status_code=404, detail=f"Song '{song_id}' was not found.")
    return song


def _hrtf_label(path: Path) -> str:
    stem = path.stem.lower()
    if "kemar" in stem:
        return "MIT KEMAR"
    if "ku100" in stem or "l2702" in stem:
        return "KU100"
    return path.stem


@router.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    """Return engine readiness, power/GPU profile, and configured HRTF details."""
    cfg = request.app.state.config
    hrtf_path: Path = request.app.state.hrtf_path
    profile = resolve_compute_profile(
        cfg.ai.device,
        default_segment_seconds=cfg.ai.segment_seconds,
        default_fp16=cfg.ai.fp16,
        default_shifts=cfg.ai.shifts,
        default_overlap=cfg.ai.overlap,
        default_residual_groups=cfg.ai.residual_groups,
    )

    return {
        "status": "ok",
        "version": "0.1.0",
        "cuda_available": profile.cuda_available,
        "gpu_name": profile.gpu_name,
        "power_source": profile.power_source,
        "recommended_device": profile.device,
        "cpu_threads": profile.cpu_threads,
        "compute_reason": profile.reason,
        "hrtf_available": hrtf_path.is_file(),
        "hrtf_file": hrtf_path.name,
        "hrtf_label": _hrtf_label(hrtf_path),
        "live_hrtf_label": "Browser HRTF",
        "sample_rate": cfg.audio.sample_rate,
        "block_size": cfg.audio.block_size,
        "demucs_model": cfg.ai.model_name,
        "demucs_segment_seconds": profile.segment_seconds,
        "preview_seconds": cfg.ai.preview_seconds,
    }


@router.get("/api/songs")
def list_songs(request: Request) -> dict[str, Any]:
    songs = _store(request).list_songs()
    return {"songs": [s.to_public_dict() for s in songs]}


@router.post("/api/songs/upload", status_code=201)
async def upload_song(request: Request, file: UploadFile = File(...)) -> dict[str, Any]:
    """Upload, validate, and register a stereo or mono audio file."""
    filename = Path(file.filename or "upload.wav").name
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format '{ext or '(none)'}'. Supported formats: {supported}.",
        )

    store = _store(request)
    song_id = store.new_song_id()
    song_dir = store.song_dir(song_id)
    song_dir.mkdir(parents=True, exist_ok=True)
    dest_path = song_dir / f"source{ext}"

    total_bytes = 0
    try:
        with dest_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB).",
                    )
                out.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        # Validate duration, readability, and channel count using the Phase 2 loader
        try:
            stereo, sr, orig_dur_s, was_mono = load_audio_for_separation(
                dest_path, preview=False, min_duration_s=MIN_DURATION_SECONDS
            )
        except AudioValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        channels = 1 if was_mono else stereo.shape[1]
        record = SongRecord(
            song_id=song_id,
            filename=filename,
            audio_path=str(dest_path),
            sample_rate=sr,
            duration_s=orig_dur_s,
            channels=channels,
            was_mono=was_mono,
            created_at=time.time(),
        )
        store.save_song(record)
        return record.to_public_dict()
    except HTTPException:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        try:
            if song_dir.exists() and not any(song_dir.iterdir()):
                song_dir.rmdir()
        except OSError:
            pass
        raise
    except Exception as exc:
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Failed to store upload: {exc}") from exc


@router.get("/api/songs/{song_id}")
def get_song(request: Request, song_id: str) -> dict[str, Any]:
    song = _require_song(_store(request), song_id)
    return song.to_public_dict()


@router.get("/api/songs/{song_id}/audio")
def get_original_audio(request: Request, song_id: str) -> FileResponse:
    song = _require_song(_store(request), song_id)
    path = Path(song.audio_path)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Original audio file is missing on disk.")
    return FileResponse(path, filename=song.filename)


@router.get("/api/cloud/status")
def get_cloud_status(request: Request) -> dict[str, Any]:
    """Return safe Kaggle Cloud Mode readiness & engine version (never secrets)."""
    return _cloud(request).status_summary()


@router.get("/api/cloud/datasets")
def list_cloud_job_datasets(request: Request) -> dict[str, Any]:
    """List tracked private Kaggle job datasets available for manual removal."""
    return {"datasets": _cloud(request).list_job_datasets()}


@router.delete("/api/cloud/datasets")
def delete_cloud_job_dataset(
    request: Request,
    slug: str = Query(..., description="Exact Kaggle dataset slug (<username>/auralix-job-<key>)."),
) -> dict[str, Any]:
    """Explicitly delete one Kaggle job dataset (never invoked automatically)."""
    try:
        return _cloud(request).delete_job_dataset(slug)
    except CloudError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/jobs/{job_id}/cancel")
def cancel_job(request: Request, job_id: str) -> dict[str, Any]:
    """Cancel a running cloud job locally (never triggers local fallback)."""
    store = _store(request)
    cloud = _cloud(request)
    try:
        validate_safe_id(job_id, "job_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    job = store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' was not found.")
    signalled = cloud.cancel_job(job_id)
    updated = store.update_job(
        job_id,
        status="cancelled",
        cloud_stage="cancelled",
        fallback_local=False,
        message="Cancelled locally (remote Kaggle session may still run — stop it in Active Events if needed).",
    )
    return {
        "cancelled": True,
        "signalled": signalled,
        "kernel_url": updated.kernel_url,
        "job": updated.to_public_dict(),
    }


@router.post("/api/songs/{song_id}/separate", status_code=202)
def start_separation(
    request: Request,
    song_id: str,
    preview: bool = Query(default=False, description="Process only the first 30 seconds."),
    force: bool = Query(default=False, description="Bypass disk cache and re-separate."),
    cloud: bool = Query(default=False, description="Run separation on Kaggle GPU Cloud Mode."),
) -> dict[str, Any]:
    """Start stem separation locally or on private Kaggle GPU Cloud Mode."""
    store = _store(request)
    hub = _hub(request)
    cloud_mgr = _cloud(request)
    cfg = request.app.state.config
    cache_dir: Path = request.app.state.cache_dir
    separator_backend = request.app.state.separator_backend
    tagger_fn = request.app.state.tagger_fn
    song = _require_song(store, song_id)

    job = store.create_job(
        song_id,
        "separate",
        message="Preparing Kaggle Cloud Mode..." if cloud else "Starting stem separation...",
    )
    cancel_ev = cloud_mgr.register_cancel_token(job.job_id) if cloud else None

    def _emit_job(updated: JobRecord, result_payload: dict[str, Any] | None = None) -> None:
        payload: dict[str, Any] = {
            "type": "progress",
            "job_id": updated.job_id,
            "task": "separate",
            "status": updated.status,
            "percent": round(updated.percent, 1),
            "message": updated.message,
            "cloud_stage": updated.cloud_stage,
            "kernel_url": updated.kernel_url,
            "fallback_local": updated.fallback_local,
            "warning": updated.warning,
        }
        if result_payload is not None:
            payload["result"] = result_payload
        if updated.error is not None:
            payload["error"] = updated.error
        hub.broadcast_threadsafe(song_id, payload)

    def _finalize_stems(
        stems_map: dict[str, Path],
        object_metadata: dict[str, dict[str, Any]],
        *,
        sample_rate: int,
        duration_s: float,
        device_used: str,
        cache_path: Path,
        snr_db: float,
        peak_temp: float | None,
        cached_flag: bool,
        fallback_local: bool,
        warning_msg: str | None,
        extra_result: dict[str, Any] | None = None,
    ) -> None:
        scene, metrics = generate_initial_scene(
            stems_map,
            scene_name=f"AI Upmix — {song.filename}",
            sample_rate=sample_rate,
            object_metadata=object_metadata,
        )
        detected_mode = detect_content_mode(metrics, object_metadata)
        scene = apply_mode_profile(scene, detected_mode)
        store.save_scene(song_id, scene)

        song.separated = True
        song.preview = preview
        song.cache_dir = str(cache_path)
        song.stems = {k: str(v) for k, v in stems_map.items()}
        song.metrics = {k: m.to_dict() for k, m in metrics.items()}
        song.device_used = device_used
        store.save_song(song)

        result_payload: dict[str, Any] = {
            "cached": cached_flag,
            "device_used": device_used,
            "duration_s": round(duration_s, 3),
            "preview": preview,
            "reconstruction_snr_db": snr_db,
            "peak_gpu_temp_c": peak_temp,
            "stems": list(stems_map.keys()),
            "object_metadata": object_metadata,
            "metrics": song.metrics,
            "scene": scene.model_dump(),
            "fallback_local": fallback_local,
        }
        if extra_result:
            result_payload.update(extra_result)

        msg = "Loaded stems from cache." if cached_flag else "Separation complete."
        if fallback_local:
            msg = "Cloud failed — completed locally."
        updated = store.update_job(
            job.job_id,
            status="done",
            percent=100.0,
            cloud_stage="done",
            fallback_local=fallback_local,
            warning=warning_msg,
            message=msg,
            result=result_payload,
        )
        _emit_job(updated, result_payload=result_payload)

    def worker() -> None:
        def on_progress(percent: float, message: str) -> None:
            updated = store.update_job(job.job_id, status="running", percent=percent, message=message)
            _emit_job(updated)

        fallback_used = False
        warning_msg: str | None = None
        last_kernel_url: str | None = None

        try:
            if cloud and cancel_ev is not None:
                def on_cloud_stage(
                    stage: str, pct: float, msg: str, k_url: str | None, warn: str | None
                ) -> None:
                    nonlocal last_kernel_url
                    if k_url:
                        last_kernel_url = k_url
                    updated = store.update_job(
                        job.job_id,
                        status="running",
                        percent=pct,
                        message=msg,
                        cloud_stage=stage,
                        kernel_url=k_url or last_kernel_url,
                        warning=warn,
                    )
                    _emit_job(updated)

                try:
                    cloud_res = cloud_mgr.run_cloud_separation(
                        job_id=job.job_id,
                        audio_path=Path(song.audio_path),
                        preview=preview,
                        preview_seconds=cfg.ai.preview_seconds,
                        model_name=cfg.ai.model_name,
                        segment_seconds=cfg.ai.segment_seconds,
                        overlap=cfg.ai.overlap,
                        shifts=cfg.ai.shifts,
                        residual_groups=cfg.ai.residual_groups,
                        cache_dest_root=cache_dir,
                        stage_cb=on_cloud_stage,
                        cancel_event=cancel_ev,
                    )
                    stems_paths = {k: Path(v) for k, v in cloud_res["stems"].items()}
                    _finalize_stems(
                        stems_paths,
                        cloud_res.get("object_metadata", {}),
                        sample_rate=int(cloud_res.get("sample_rate", 44100)),
                        duration_s=float(cloud_res.get("duration_s", song.duration_s)),
                        device_used=str(cloud_res.get("device_used", "kaggle-gpu")),
                        cache_path=Path(cloud_res["cache_dir"]),
                        snr_db=float(cloud_res.get("reconstruction_snr_db", 0.0)),
                        peak_temp=None,
                        cached_flag=bool(cloud_res.get("reused", False)),
                        fallback_local=False,
                        warning_msg=None,
                        extra_result={
                            "cloud": True,
                            "engine_version": cloud_res.get("engine_version"),
                            "runtime_versions": cloud_res.get("runtime_versions", {}),
                            "kernel_url": cloud_res.get("kernel_url"),
                        },
                    )
                    return
                except CloudCancelled:
                    # STRICT RULE: Cancel NEVER triggers local fallback!
                    updated = store.update_job(
                        job.job_id,
                        status="cancelled",
                        cloud_stage="cancelled",
                        fallback_local=False,
                        kernel_url=last_kernel_url,
                        message="Cancelled locally. Remote Kaggle session (if started) must be stopped in Active Events.",
                    )
                    _emit_job(updated)
                    return
                except Exception as cloud_exc:
                    if cancel_ev.is_set():
                        updated = store.update_job(
                            job.job_id,
                            status="cancelled",
                            cloud_stage="cancelled",
                            fallback_local=False,
                            kernel_url=last_kernel_url,
                            message="Cancelled locally.",
                        )
                        _emit_job(updated)
                        return

                    warning_msg = (
                        f"Cloud Mode failed: {cloud_exc}. "
                        "WARNING: If a Kaggle notebook started, it may still be using GPU quota."
                    )
                    if not cloud_mgr.config.auto_fallback_local:
                        updated = store.update_job(
                            job.job_id,
                            status="error",
                            cloud_stage="failed",
                            fallback_local=False,
                            kernel_url=last_kernel_url,
                            warning=warning_msg,
                            message=warning_msg,
                            error=str(cloud_exc),
                        )
                        _emit_job(updated)
                        return

                    fallback_used = True
                    updated = store.update_job(
                        job.job_id,
                        status="running",
                        cloud_stage="fallback_local",
                        fallback_local=True,
                        kernel_url=last_kernel_url,
                        warning=warning_msg,
                        message=f"{warning_msg} Falling back to local processing...",
                    )
                    _emit_job(updated)

            # Local processing (default path OR explicit fallback on cloud failure)
            res = separate_song(
                Path(song.audio_path),
                cache_root=cache_dir,
                preview=preview,
                preview_seconds=cfg.ai.preview_seconds,
                model_name=cfg.ai.model_name,
                segment_seconds=cfg.ai.segment_seconds,
                overlap=cfg.ai.overlap,
                shifts=cfg.ai.shifts,
                residual_groups=cfg.ai.residual_groups,
                device=cfg.ai.device,
                force=force,
                progress_cb=on_progress,
                backend_fn=separator_backend,
                tagger_fn=tagger_fn,
            )

            on_progress(95.0, "Analyzing objects and computing initial 3D placement...")
            _finalize_stems(
                res.stems,
                res.object_metadata,
                sample_rate=res.sample_rate,
                duration_s=res.duration_s,
                device_used=res.device_used,
                cache_path=res.cache_dir,
                snr_db=res.reconstruction_snr_db,
                peak_temp=res.peak_gpu_temp_c,
                cached_flag=res.cached,
                fallback_local=fallback_used,
                warning_msg=warning_msg,
            )
        except Exception as exc:
            updated = store.update_job(
                job.job_id,
                status="error",
                cloud_stage="failed" if cloud else None,
                fallback_local=fallback_used,
                warning=warning_msg,
                message=str(exc),
                error=str(exc),
            )
            _emit_job(updated)
        finally:
            if cloud:
                cloud_mgr.clear_cancel_token(job.job_id)

    threading.Thread(target=worker, daemon=True).start()
    return job.to_public_dict()


@router.get("/api/songs/{song_id}/stems")
def get_stems(request: Request, song_id: str) -> dict[str, Any]:
    song = _require_song(_store(request), song_id)
    if not song.separated or not song.stems:
        raise HTTPException(
            status_code=404,
            detail="Stems are not ready yet. Run POST /api/songs/{song_id}/separate first.",
        )

    items = []
    for name in song.stems.keys():
        items.append(
            {
                "id": name,
                "name": name.replace("_", " ").title(),
                "url": f"/api/songs/{song_id}/stems/{name}.wav",
                "metrics": song.metrics.get(name),
            }
        )
    return {
        "song_id": song_id,
        "preview": song.preview,
        "device_used": song.device_used,
        "stems": items,
    }


@router.get("/api/songs/{song_id}/stems/{stem_name}.wav")
def download_stem(request: Request, song_id: str, stem_name: str) -> FileResponse:
    song = _require_song(_store(request), song_id)
    try:
        validate_safe_id(stem_name, "stem_name")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    raw_path = song.stems.get(stem_name)
    if not raw_path or not Path(raw_path).is_file():
        raise HTTPException(status_code=404, detail=f"Audio object '{stem_name}' was not found.")
    return FileResponse(Path(raw_path), media_type="audio/wav", filename=f"{song_id}_{stem_name}.wav")


@router.get("/api/songs/{song_id}/scene")
def get_scene(request: Request, song_id: str) -> dict[str, Any]:
    store = _store(request)
    song = _require_song(store, song_id)
    scene = store.load_scene(song_id)
    if scene is None:
        raise HTTPException(
            status_code=404,
            detail="No scene exists yet for this song. Run stem separation or save a scene with PUT.",
        )
    return scene.model_dump()


@router.get("/api/songs/{song_id}/scene/adm.xml")
def export_scene_adm_xml(request: Request, song_id: str) -> Response:
    """Export the song's scene metadata as open ITU-R BS.2076 ADM XML."""
    store = _store(request)
    song = _require_song(store, song_id)
    scene = store.load_scene(song_id)
    if scene is None:
        raise HTTPException(
            status_code=404,
            detail="No scene exists yet for this song. Run stem separation or save a scene first.",
        )
    xml_text = scene_to_adm_xml(scene, duration_s=song.duration_s)
    return Response(
        content=xml_text,
        media_type="application/xml",
        headers={"Content-Disposition": f'attachment; filename="auralix_{song_id}_adm.xml"'},
    )


@router.put("/api/songs/{song_id}/scene")
async def save_scene(request: Request, song_id: str, scene: AuralixScene) -> dict[str, Any]:
    store = _store(request)
    hub = _hub(request)
    _require_song(store, song_id)
    store.save_scene(song_id, scene)
    payload = scene.model_dump()
    await hub.broadcast(song_id, {"type": "scene_updated", "scene": payload})
    return payload


@router.get("/api/songs/{song_id}/loudness")
def get_song_loudness(request: Request, song_id: str) -> dict[str, Any]:
    """Return ITU-R BS.1770-4 integrated LUFS of the original uploaded audio."""
    song = _require_song(_store(request), song_id)
    orig_path = Path(song.audio_path)
    if not orig_path.is_file():
        raise HTTPException(status_code=404, detail="Original audio file is missing on disk.")
    data, sr = sf.read(str(orig_path), dtype="float64", always_2d=True)
    return {
        "song_id": song_id,
        "original_lufs": round(measure_lufs(data, int(sr)), 2),
        "sample_rate": int(sr),
    }


@router.post("/api/songs/{song_id}/render", status_code=202)
def start_render(
    request: Request,
    song_id: str,
    include_eq: bool | None = Query(
        default=None,
        description="Override whether the selected output EQ is baked into the exported WAV.",
    ),
) -> dict[str, Any]:
    """Render the current scene offline using the selected output path (HRTF or stereo pan)."""
    store = _store(request)
    hub = _hub(request)
    cfg = request.app.state.config
    hrtf_path: Path = request.app.state.hrtf_path
    song = _require_song(store, song_id)

    if not song.separated or not song.stems:
        raise HTTPException(
            status_code=400,
            detail="Cannot render before stem separation completes.",
        )
    scene = store.load_scene(song_id)
    if scene is None:
        raise HTTPException(
            status_code=400,
            detail="No scene found for this song. Separate stems or save a scene first.",
        )
    is_speakers = scene.output_tuning.preset == "speakers"
    if not is_speakers and not hrtf_path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"HRTF SOFA file missing at '{hrtf_path.name}'. Run scripts/download_hrtf.py.",
        )

    use_eq = scene.output_tuning.include_eq_in_export if include_eq is None else bool(include_eq)
    output_path_kind = "stereo_pan" if is_speakers else "hrtf"

    job = store.create_job(song_id, "render", message="Preparing offline spatial render...")
    out_wav = store.song_dir(song_id) / f"render_{job.job_id}.wav"

    def worker() -> None:
        def report(pct: float, msg: str) -> None:
            updated = store.update_job(job.job_id, status="running", percent=pct, message=msg)
            hub.broadcast_threadsafe(
                song_id,
                {
                    "type": "progress",
                    "job_id": updated.job_id,
                    "task": "render",
                    "status": updated.status,
                    "percent": round(updated.percent, 1),
                    "message": updated.message,
                },
            )

        try:
            t0 = time.perf_counter()
            sources: dict[str, Any] = {}
            target_sr = cfg.audio.sample_rate
            for obj in scene.active_objects():
                stem_path = song.stems.get(obj.id)
                if stem_path and Path(stem_path).is_file():
                    data, sr = sf.read(stem_path, dtype="float64", always_2d=True)
                    target_sr = int(sr)
                    sources[obj.id] = data

            if not sources:
                raise ValueError("No active stems matched the current scene objects.")

            hrtf = None
            if not is_speakers:
                report(10.0, f"Loading HRTF ({_hrtf_label(hrtf_path)})...")
                hrtf = load_hrtf(
                    hrtf_path,
                    target_sr=target_sr,
                    diffuse_field_eq=cfg.hrtf.diffuse_field_eq,
                    high_shelf_db=cfg.hrtf.high_shelf_db,
                )
            else:
                report(10.0, "Preparing Speakers stereo-pan render (no HRTF)...")

            # Load original stereo audio for spatial_amount blend + post-EQ LUFS matching.
            # Resample to target_sr when needed (e.g. 48 kHz source vs 44.1 kHz Demucs stems);
            # never drop reference_stereo silently.
            reference_stereo = None
            orig_path = Path(song.audio_path)
            if orig_path.is_file():
                ref_data, ref_sr = sf.read(str(orig_path), dtype="float64", always_2d=True)
                if int(ref_sr) != target_sr:
                    factor = gcd(int(ref_sr), int(target_sr))
                    ref_data = resample_poly(
                        ref_data, int(target_sr) // factor, int(ref_sr) // factor, axis=0
                    )
                reference_stereo = ref_data[: max(len(v) for v in sources.values())]

            path_msg = (
                "Speakers stereo pan (no HRTF)"
                if is_speakers
                else "DF-EQ KEMAR + LR4 LF bypass + stereo width"
            )
            eq_msg = " + output EQ" if (use_eq and not scene.output_tuning.eq_bypass) else " (EQ excluded)"
            report(35.0, f"Rendering ({path_msg}){eq_msg}...")

            ren_cfg = RendererConfig(
                sample_rate=target_sr,
                block_size=cfg.audio.block_size,
                interpolation=cfg.hrtf.interpolation,
                idw_neighbors=cfg.hrtf.idw_neighbors,
                reference_distance_m=cfg.audio.reference_distance_m,
                min_distance_m=cfg.audio.min_distance_m,
                lf_bypass_enabled=True,
                lf_crossover_hz=cfg.audio.lf_crossover_hz,
                preserve_stereo=True,
                air_absorption_enabled=cfg.audio.air_absorption_enabled,
                air_absorption_start_m=cfg.audio.air_absorption_start_m,
                air_absorption_cutoff_near_hz=cfg.audio.air_absorption_cutoff_near_hz,
                air_absorption_cutoff_far_hz=cfg.audio.air_absorption_cutoff_far_hz,
                air_absorption_max_distance_m=cfg.audio.air_absorption_max_distance_m,
                target_peak=cfg.audio.target_peak,
                true_peak_limit_dbtp=cfg.audio.true_peak_limit_dbtp,
                headroom_lufs=cfg.audio.headroom_lufs,
                normalize_output=True,
                loudness_match=(scene.loudness_mode == "match") and (reference_stereo is not None),
            )
            mix = render_scene_for_output(
                scene=scene,
                sources=sources,
                hrtf=hrtf,
                config=ren_cfg,
                reference_stereo=reference_stereo,
                include_eq=use_eq,
            )

            report(85.0, "Writing 24-bit WAV export...")
            sf.write(str(out_wav), mix, target_sr, subtype="PCM_24")
            elapsed = time.perf_counter() - t0
            duration_s = len(mix) / float(target_sr)

            result_payload = {
                "download_url": f"/api/jobs/{job.job_id}/download",
                "duration_s": round(duration_s, 3),
                "sample_rate": target_sr,
                "hrtf_label": "None (Stereo Pan)" if is_speakers else _hrtf_label(hrtf_path),
                "output_preset": scene.output_tuning.preset,
                "output_path": output_path_kind,
                "eq_included": bool(use_eq and not scene.output_tuning.eq_bypass),
                "elapsed_s": round(elapsed, 3),
            }
            updated = store.update_job(
                job.job_id,
                status="done",
                percent=100.0,
                message=f"Rendered {duration_s:.1f}s binaural WAV ({elapsed:.2f}s).",
                result=result_payload,
                output_path=str(out_wav),
            )
            hub.broadcast_threadsafe(
                song_id,
                {
                    "type": "progress",
                    "job_id": updated.job_id,
                    "task": "render",
                    "status": "done",
                    "percent": 100.0,
                    "message": updated.message,
                    "result": result_payload,
                },
            )
        except Exception as exc:
            updated = store.update_job(job.job_id, status="error", message=str(exc), error=str(exc))
            hub.broadcast_threadsafe(
                song_id,
                {
                    "type": "progress",
                    "job_id": updated.job_id,
                    "task": "render",
                    "status": "error",
                    "percent": round(updated.percent, 1),
                    "message": str(exc),
                    "error": str(exc),
                },
            )

    threading.Thread(target=worker, daemon=True).start()
    return job.to_public_dict()


@router.get("/api/jobs/{job_id}")
def get_job(request: Request, job_id: str) -> dict[str, Any]:
    try:
        validate_safe_id(job_id, "job_id")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    job = _store(request).get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' was not found.")
    return job.to_public_dict()


@router.get("/api/jobs/{job_id}/download")
def download_render(request: Request, job_id: str) -> FileResponse:
    job = _store(request).get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' was not found.")
    if job.status != "done" or not job.output_path or not Path(job.output_path).is_file():
        raise HTTPException(status_code=409, detail="Rendered file is not ready yet.")
    return FileResponse(
        Path(job.output_path),
        media_type="audio/wav",
        filename=f"auralix_{job.song_id}.wav",
    )


@router.post("/api/eval/results", status_code=201)
def add_eval_result(request: Request, entry: EvalResultCreate) -> dict[str, Any]:
    """Append one blind A/B listening-test trial to ``data/eval/results.csv``."""
    csv_path = _eval_csv_path(request)
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "listener_id": entry.listener_id.strip(),
        "song_name": entry.song_name.strip(),
        "auralix_clip": entry.auralix_clip,
        "preferred": entry.preferred,
        "immersion": entry.immersion,
        "clarity": entry.clarity,
        "naturalness": entry.naturalness,
        "notes": entry.notes.strip(),
        "spatial_amount": "" if entry.spatial_amount is None else round(float(entry.spatial_amount), 3),
        "detail_enabled": "" if entry.detail_enabled is None else str(bool(entry.detail_enabled)).lower(),
        "detail_amount": "" if entry.detail_amount is None else round(float(entry.detail_amount), 1),
        "preset": "" if entry.preset is None else entry.preset,
        "lufs_match_ab": "" if entry.lufs_match_ab is None else str(bool(entry.lufs_match_ab)).lower(),
    }
    with _eval_lock:
        if csv_path.is_file() and csv_path.stat().st_size > 0:
            # Upgrade header in place if an older CSV lacks the new setting columns
            with csv_path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                existing_fields = list(reader.fieldnames or [])
                existing_rows = list(reader)
            if existing_fields != EVAL_CSV_FIELDS:
                with csv_path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=EVAL_CSV_FIELDS)
                    writer.writeheader()
                    for old in existing_rows:
                        writer.writerow({k: old.get(k, "") for k in EVAL_CSV_FIELDS})
            write_header = False
        else:
            write_header = True
        with csv_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=EVAL_CSV_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
    return {"saved": True, "row": row}


@router.get("/api/eval/results")
def list_eval_results(request: Request) -> dict[str, Any]:
    """Return all recorded blind A/B trials plus aggregated summary statistics."""
    csv_path = _eval_csv_path(request)
    rows: list[dict[str, Any]] = []
    if csv_path.is_file():
        with _eval_lock:
            with csv_path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                for raw in reader:
                    try:
                        rows.append(
                            {
                                "timestamp": raw.get("timestamp", ""),
                                "listener_id": raw.get("listener_id", ""),
                                "song_name": raw.get("song_name", ""),
                                "auralix_clip": raw.get("auralix_clip", ""),
                                "preferred": raw.get("preferred", "tie"),
                                "immersion": int(raw.get("immersion", 0)),
                                "clarity": int(raw.get("clarity", 0)),
                                "naturalness": int(raw.get("naturalness", 0)),
                                "notes": raw.get("notes", ""),
                                "spatial_amount": float(raw["spatial_amount"]) if raw.get("spatial_amount") not in (None, "") else None,
                                "detail_enabled": raw["detail_enabled"].lower() == "true" if raw.get("detail_enabled") not in (None, "") else None,
                                "detail_amount": float(raw["detail_amount"]) if raw.get("detail_amount") not in (None, "") else None,
                                "preset": raw.get("preset") or None,
                                "lufs_match_ab": raw["lufs_match_ab"].lower() == "true" if raw.get("lufs_match_ab") not in (None, "") else None,
                            }
                        )
                    except (ValueError, TypeError):
                        continue
    return {"results": rows, "summary": _summarize_eval_rows(rows)}


@router.get("/api/eval/results.csv")
def download_eval_csv(request: Request) -> FileResponse:
    csv_path = _eval_csv_path(request)
    if not csv_path.is_file():
        with _eval_lock:
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=EVAL_CSV_FIELDS)
                writer.writeheader()
    return FileResponse(csv_path, media_type="text/csv", filename="auralix_listening_test_results.csv")


@router.websocket("/ws/{song_id}")
async def song_websocket(websocket: WebSocket, song_id: str) -> None:
    """Real-time WebSocket for separation progress, live object drag, and head tracking."""
    try:
        validate_safe_id(song_id, "song_id")
    except ValueError as exc:
        await websocket.close(code=1008, reason=str(exc))
        return

    store: ProjectStore = websocket.app.state.store
    hub: ConnectionHub = websocket.app.state.hub
    await hub.connect(song_id, websocket)

    try:
        while True:
            raw_text = await websocket.receive_text()
            try:
                data = json.loads(raw_text)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "message": "Invalid JSON payload."})
                continue

            if not isinstance(data, dict):
                await websocket.send_json({"type": "error", "message": "WebSocket payload must be a JSON object."})
                continue

            msg_type = data.get("type")
            if msg_type == "ping":
                await websocket.send_json({"type": "pong", "ts": time.time()})
                continue

            if msg_type == "object_update":
                try:
                    update = ObjectUpdateMessage.model_validate(data)
                except ValidationError as exc:
                    await websocket.send_json(
                        {"type": "error", "message": f"Invalid object_update: {exc.errors()[0]['msg']}"}
                    )
                    continue

                scene = store.load_scene(song_id)
                if scene is not None:
                    obj = scene.get_object(update.id)
                    if obj is not None:
                        changes: dict[str, Any] = {}
                        if update.position is not None:
                            changes["position"] = update.position
                        if update.gain is not None:
                            changes["gain"] = update.gain
                        if update.size is not None:
                            changes["size"] = update.size
                        if update.mute is not None:
                            changes["mute"] = update.mute
                        if update.solo is not None:
                            changes["solo"] = update.solo
                        if changes:
                            updated_obj = obj.model_copy(update=changes)
                            new_objs = [updated_obj if o.id == obj.id else o for o in scene.objects]
                            store.save_scene(song_id, scene.model_copy(update={"objects": new_objs}))

                broadcast_msg = update.model_dump(exclude_none=True)
                await hub.broadcast(song_id, broadcast_msg, exclude=websocket)
                continue

            if msg_type == "head_pose":
                try:
                    pose = HeadPoseMessage.model_validate(data)
                except ValidationError as exc:
                    await websocket.send_json(
                        {"type": "error", "message": f"Invalid head_pose: {exc.errors()[0]['msg']}"}
                    )
                    continue
                await hub.broadcast(song_id, pose.model_dump(), exclude=websocket)
                continue

            await websocket.send_json(
                {
                    "type": "error",
                    "message": f"Unsupported message type '{msg_type}'. Expected: object_update, head_pose, ping.",
                }
            )
    except WebSocketDisconnect:
        hub.disconnect(song_id, websocket)
    except Exception:
        hub.disconnect(song_id, websocket)
