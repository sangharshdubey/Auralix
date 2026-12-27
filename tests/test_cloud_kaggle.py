"""Offline Phase 1 tests for Cloud Mode (Kaggle) using a deterministic fake client."""

from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from auralix.ai.separator import STAGE1_STEM_NAMES
from auralix.api.app import create_app
from auralix.cloud.kaggle_client import CloudError, KaggleAuthStatus, detect_kaggle_auth
from auralix.cloud.manager import CloudCancelled, CloudJobManager
from auralix.cloud.packaging import (
    assert_safe_to_package,
    compute_engine_version,
    compute_split_job_key,
    sha256_file,
    stage_engine_dataset,
    verify_result_manifest,
)
from auralix.cloud.runner_script import build_runner_script_source
from auralix.config import CloudConfig, load_config


def _make_wav(path: Path, duration_s: float = 1.5, sr: int = 44100) -> Path:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    data = np.stack([0.3 * np.sin(2 * np.pi * 440 * t), 0.3 * np.sin(2 * np.pi * 660 * t)], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), data, sr)
    return path


def _make_wav_bytes(duration_s: float = 1.5, sr: int = 44100) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    data = np.stack([0.3 * np.sin(2 * np.pi * 440 * t), 0.3 * np.sin(2 * np.pi * 660 * t)], axis=1)
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV")
    return buf.getvalue()


class FakeKaggleClient:
    """Deterministic in-memory fake implementing the CloudClient protocol."""

    def __init__(
        self,
        *,
        status_sequence: list[str] | None = None,
        fail_push: str | None = None,
        corrupt_checksum: bool = False,
        wrong_engine_version: bool = False,
        status_delay_s: float = 0.0,
    ) -> None:
        self.events: list[str] = []
        self.uploaded_datasets: dict[str, Path] = {}
        self.deleted_datasets: list[str] = []
        self.push_count = 0
        self.status_sequence = list(status_sequence or ["queued", "running", "complete"])
        self._status_idx = 0
        self.fail_push = fail_push
        self.corrupt_checksum = corrupt_checksum
        self.wrong_engine_version = wrong_engine_version
        self.status_delay_s = status_delay_s
        self._last_job_key = ""
        self._last_engine_ver = ""

    def check_auth(self) -> KaggleAuthStatus:
        return KaggleAuthStatus(
            kaggle_installed=True,
            configured=True,
            auth_method="access_token",
            username="testuser",
            hint="Ready (fake client).",
        )

    def ensure_dataset_uploaded(self, slug: str, dir_path: Path, message: str) -> None:
        self.events.append(f"upload:{slug}")
        self.uploaded_datasets[slug] = Path(dir_path)
        job_json = Path(dir_path) / "job.json"
        if job_json.is_file():
            spec = json.loads(job_json.read_text(encoding="utf-8"))
            self._last_job_key = spec["job_key"]
            self._last_engine_ver = spec["engine_version"]

    def wait_dataset_ready(
        self,
        slug: str,
        timeout_seconds: float,
        poll_interval_seconds: float,
        cancel_check: Any = None,
    ) -> None:
        self.events.append(f"ready:{slug}")

    def push_kernel(self, kernel_dir: Path) -> str:
        self.events.append("push_kernel")
        self.push_count += 1
        if self.fail_push:
            raise CloudError(self.fail_push)
        meta = json.loads((Path(kernel_dir) / "kernel-metadata.json").read_text(encoding="utf-8"))
        assert meta["is_private"] is True
        assert meta["enable_gpu"] is True
        return f"https://www.kaggle.com/code/{meta['id']}"

    def get_kernel_status(self, slug: str) -> str:
        if self.status_delay_s > 0:
            time.sleep(self.status_delay_s)
        idx = min(self._status_idx, len(self.status_sequence) - 1)
        self._status_idx += 1
        return self.status_sequence[idx]

    def download_kernel_output(self, slug: str, dest_dir: Path) -> None:
        self.events.append("download_output")
        out = Path(dest_dir) / "outputs"
        out.mkdir(parents=True, exist_ok=True)
        files_meta: dict[str, Any] = {}
        for stem_id in ("vocals", "drums", "bass"):
            p = out / f"{stem_id}.wav"
            _make_wav(p, duration_s=1.2)
            files_meta[f"outputs/{stem_id}.wav"] = {
                "sha256": "deadbeef" if self.corrupt_checksum else sha256_file(p),
                "size_bytes": p.stat().st_size,
                "stem_id": stem_id,
            }
        meta_file = out / "metadata.json"
        meta_file.write_text(json.dumps({"object_metadata": {}}), encoding="utf-8")
        files_meta["outputs/metadata.json"] = {
            "sha256": sha256_file(meta_file),
            "size_bytes": meta_file.stat().st_size,
        }
        manifest = {
            "engine_version": "000000000000" if self.wrong_engine_version else self._last_engine_ver,
            "job_key": self._last_job_key,
            "kind": "separate",
            "device_used": "kaggle-t4",
            "duration_s": 1.2,
            "sample_rate": 44100,
            "reconstruction_snr_db": 145.0,
            "runtime_versions": {"torch": "2.5.1+cu121", "demucs": "4.0.1"},
            "files": files_meta,
        }
        (Path(dest_dir) / "result_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def delete_dataset(self, slug: str) -> None:
        self.deleted_datasets.append(slug)


def test_cloud_mode_is_off_by_default_and_never_forces_local_torch(tmp_path: Path) -> None:
    cfg = load_config()
    assert cfg.cloud.enabled is False
    assert cfg.cloud.queue_timeout_seconds > 0
    assert cfg.cloud.processing_timeout_seconds > 0

    manifest = compute_engine_version(cfg.repo_root, cfg.default_hrtf_path)
    assert len(manifest.engine_version) == 12
    assert "torch" not in manifest.pinned_packages
    assert "torchaudio" not in manifest.pinned_packages

    staged = stage_engine_dataset(
        tmp_path / "eng", cfg.repo_root, cfg.default_hrtf_path, manifest, "testuser/auralix-eng"
    )
    req_text = (staged / "requirements-kaggle.txt").read_text(encoding="utf-8").lower()
    assert "torch==" not in req_text
    assert "torchaudio==" not in req_text
    assert "demucs==" in req_text

    # Runner script must NOT force torch/torchaudio and must record actual runtime versions
    runner_src = build_runner_script_source()
    assert "--no-deps" in runner_src
    assert "runtime_versions" in runner_src


def test_secret_guard_and_credential_detection_never_leak_tokens(tmp_path: Path) -> None:
    for bad in ("kaggle.json", "access_token", ".env", "private.key", "cert.pem"):
        with pytest.raises(ValueError, match="Refusing to package"):
            assert_safe_to_package(tmp_path / bad)
    with pytest.raises(ValueError, match="Refusing to package"):
        assert_safe_to_package(tmp_path / ".kaggle" / "anything.txt")

    fake_home = tmp_path / "home"
    kdir = fake_home / ".kaggle"
    kdir.mkdir(parents=True)
    secret_key = "SUPER_SECRET_DO_NOT_LEAK_12345"
    (kdir / "kaggle.json").write_text(
        json.dumps({"username": "myuser", "key": secret_key}), encoding="utf-8"
    )
    status = detect_kaggle_auth(home_dir=fake_home)
    assert status.auth_method == "kaggle_json"
    assert status.username == "myuser"
    assert secret_key not in json.dumps(status.to_dict())

    # Modern KGAT_ access_token takes precedence without exposing value
    (kdir / "access_token").write_text("KGAT_SECRET_TOKEN_XYZ", encoding="utf-8")
    status2 = detect_kaggle_auth(home_dir=fake_home)
    assert status2.auth_method == "access_token"
    assert "KGAT_SECRET_TOKEN_XYZ" not in json.dumps(status2.to_dict())


def test_cloud_lifecycle_waits_for_datasets_deduplicates_and_verifies_checksums(tmp_path: Path) -> None:
    cfg = load_config()
    fake = FakeKaggleClient()
    cloud_cfg = CloudConfig(
        staging_dir=tmp_path / "cloud",
        poll_interval_seconds=0.01,
        dataset_ready_timeout_seconds=10.0,
        queue_timeout_seconds=10.0,
        processing_timeout_seconds=10.0,
    )
    mgr = CloudJobManager(repo_root=cfg.repo_root, hrtf_path=cfg.default_hrtf_path, config=cloud_cfg, client=fake)
    audio = _make_wav(tmp_path / "song.wav")
    stages: list[str] = []

    res1 = mgr.run_cloud_separation(
        job_id="job1",
        audio_path=audio,
        preview=True,
        preview_seconds=30,
        model_name="htdemucs_6s",
        segment_seconds=5,
        cache_dest_root=tmp_path / "cache",
        stage_cb=lambda s, *_: stages.append(s),
        cancel_event=threading.Event(),
    )
    assert res1["reused"] is False
    assert "uploading" in stages and "queued" in stages and "processing" in stages and "downloading" in stages
    assert res1["runtime_versions"]["torch"] == "2.5.1+cu121"

    # Verify BOTH datasets reported ready strictly BEFORE push_kernel
    push_idx = fake.events.index("push_kernel")
    ready_events = [i for i, e in enumerate(fake.events) if e.startswith("ready:")]
    assert len(ready_events) == 2
    assert all(i < push_idx for i in ready_events)

    # Deduplication: second run with identical song + settings + engine_version skips upload/push
    res2 = mgr.run_cloud_separation(
        job_id="job2",
        audio_path=audio,
        preview=True,
        preview_seconds=30,
        model_name="htdemucs_6s",
        segment_seconds=5,
        cache_dest_root=tmp_path / "cache",
        stage_cb=lambda s, *_: None,
        cancel_event=threading.Event(),
    )
    assert res2["reused"] is True
    assert fake.push_count == 1

    # Manual delete ONLY happens when explicitly called
    ds_list = mgr.list_job_datasets()
    assert len(ds_list) == 1
    assert fake.deleted_datasets == []
    mgr.delete_job_dataset(ds_list[0]["slug"])
    assert fake.deleted_datasets == [ds_list[0]["slug"]]
    assert mgr.list_job_datasets() == []


def test_checksum_and_engine_version_mismatch_are_rejected(tmp_path: Path) -> None:
    cfg = load_config()
    cloud_cfg = CloudConfig(staging_dir=tmp_path / "c1", poll_interval_seconds=0.01)
    audio = _make_wav(tmp_path / "s.wav")

    mgr_bad_sha = CloudJobManager(
        repo_root=cfg.repo_root,
        hrtf_path=cfg.default_hrtf_path,
        config=cloud_cfg,
        client=FakeKaggleClient(corrupt_checksum=True),
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        mgr_bad_sha.run_cloud_separation(
            job_id="j1", audio_path=audio, preview=True, preview_seconds=30,
            model_name="htdemucs_6s", segment_seconds=5, cache_dest_root=tmp_path / "cache1",
            stage_cb=lambda *_: None, cancel_event=threading.Event(),
        )

    mgr_bad_ver = CloudJobManager(
        repo_root=cfg.repo_root,
        hrtf_path=cfg.default_hrtf_path,
        config=CloudConfig(staging_dir=tmp_path / "c2", poll_interval_seconds=0.01),
        client=FakeKaggleClient(wrong_engine_version=True),
    )
    with pytest.raises(ValueError, match="Engine version mismatch"):
        mgr_bad_ver.run_cloud_separation(
            job_id="j2", audio_path=audio, preview=True, preview_seconds=30,
            model_name="htdemucs_6s", segment_seconds=5, cache_dest_root=tmp_path / "cache2",
            stage_cb=lambda *_: None, cancel_event=threading.Event(),
        )


def test_separate_queue_timeout_warns_about_remote_gpu_quota(tmp_path: Path) -> None:
    cfg = load_config()
    cloud_cfg = CloudConfig(
        staging_dir=tmp_path / "cloud",
        poll_interval_seconds=0.02,
        queue_timeout_seconds=0.05,
        processing_timeout_seconds=10.0,
    )
    mgr = CloudJobManager(
        repo_root=cfg.repo_root,
        hrtf_path=cfg.default_hrtf_path,
        config=cloud_cfg,
        client=FakeKaggleClient(status_sequence=["queued"]),
    )
    audio = _make_wav(tmp_path / "q.wav")
    with pytest.raises(CloudError, match=r"Queue timeout.*GPU quota"):
        mgr.run_cloud_separation(
            job_id="jq", audio_path=audio, preview=True, preview_seconds=30,
            model_name="htdemucs_6s", segment_seconds=5, cache_dest_root=tmp_path / "cache",
            stage_cb=lambda *_: None, cancel_event=threading.Event(),
        )


def test_api_cloud_fallback_and_cancel_never_triggers_fallback(tmp_path: Path) -> None:
    local_calls = 0

    def _local_sep(stereo_audio, sample_rate, model_name, segment_seconds, requested_device, progress_cb):
        nonlocal local_calls
        local_calls += 1
        return {name: (stereo_audio * 0.16).astype(np.float32) for name in STAGE1_STEM_NAMES}, "cpu"

    def _tagger(audio, sr):
        return [("Synthesizer", 0.6)]

    # Case 1: Cloud failure -> auto fallback to local with explicit GPU quota warning
    app_fb = create_app(
        projects_dir=tmp_path / "p1",
        cache_dir=tmp_path / "c1",
        eval_dir=tmp_path / "e1",
        separator_backend=_local_sep,
        tagger_fn=_tagger,
        cloud_client=FakeKaggleClient(fail_push="Simulated Kaggle outage"),
        cloud_staging_dir=tmp_path / "st1",
    )
    client_fb = TestClient(app_fb)
    assert client_fb.get("/api/cloud/status").json()["enabled_default"] is False

    up = client_fb.post("/api/songs/upload", files={"file": ("fb.wav", _make_wav_bytes(), "audio/wav")})
    song_id = up.json()["song_id"]
    sep = client_fb.post(f"/api/songs/{song_id}/separate?preview=true&cloud=true")
    assert sep.status_code == 202
    jid = sep.json()["job_id"]
    deadline = time.time() + 10.0
    while time.time() < deadline:
        st = client_fb.get(f"/api/jobs/{jid}").json()
        if st["status"] in ("done", "error", "cancelled"):
            assert st["status"] == "done"
            assert st["fallback_local"] is True
            assert "GPU quota" in (st["warning"] or "")
            assert local_calls == 1
            break
        time.sleep(0.05)

    # Case 2: Cancel -> MUST NEVER start local fallback
    local_calls = 0
    app_cx = create_app(
        projects_dir=tmp_path / "p2",
        cache_dir=tmp_path / "c2",
        eval_dir=tmp_path / "e2",
        separator_backend=_local_sep,
        tagger_fn=_tagger,
        cloud_client=FakeKaggleClient(status_sequence=["queued", "queued", "queued"], status_delay_s=0.15),
        cloud_staging_dir=tmp_path / "st2",
    )
    client_cx = TestClient(app_cx)
    up2 = client_cx.post("/api/songs/upload", files={"file": ("cx.wav", _make_wav_bytes(), "audio/wav")})
    sid2 = up2.json()["song_id"]
    sep2 = client_cx.post(f"/api/songs/{sid2}/separate?preview=true&cloud=true")
    jid2 = sep2.json()["job_id"]
    time.sleep(0.05)
    cx_resp = client_cx.post(f"/api/jobs/{jid2}/cancel")
    assert cx_resp.status_code == 200
    assert cx_resp.json()["cancelled"] is True
    time.sleep(0.35)
    final_st = client_cx.get(f"/api/jobs/{jid2}").json()
    assert final_st["status"] == "cancelled"
    assert final_st["fallback_local"] is False
    assert local_calls == 0


def test_cloud_job_key_and_job_json_include_all_parity_settings(tmp_path: Path) -> None:
    base = compute_split_job_key(
        audio_sha256="abc", preview=True, model_name="htdemucs_6s",
        segment_seconds=5, overlap=0.1, shifts=0, residual_groups=3, engine_version="v1",
    )
    k_seg = compute_split_job_key(
        audio_sha256="abc", preview=True, model_name="htdemucs_6s",
        segment_seconds=4, overlap=0.1, shifts=0, residual_groups=3, engine_version="v1",
    )
    k_ov = compute_split_job_key(
        audio_sha256="abc", preview=True, model_name="htdemucs_6s",
        segment_seconds=5, overlap=0.25, shifts=0, residual_groups=3, engine_version="v1",
    )
    k_sh = compute_split_job_key(
        audio_sha256="abc", preview=True, model_name="htdemucs_6s",
        segment_seconds=5, overlap=0.1, shifts=1, residual_groups=3, engine_version="v1",
    )
    k_rg = compute_split_job_key(
        audio_sha256="abc", preview=True, model_name="htdemucs_6s",
        segment_seconds=5, overlap=0.1, shifts=0, residual_groups=2, engine_version="v1",
    )
    assert len({base, k_seg, k_ov, k_sh, k_rg}) == 5

    cfg = load_config()
    fake = FakeKaggleClient()
    mgr = CloudJobManager(
        repo_root=cfg.repo_root,
        hrtf_path=cfg.default_hrtf_path,
        config=CloudConfig(staging_dir=tmp_path / "cloud", poll_interval_seconds=0.01),
        client=fake,
    )
    audio = _make_wav(tmp_path / "s.wav")
    mgr.run_cloud_separation(
        job_id="jp",
        audio_path=audio,
        preview=True,
        preview_seconds=30,
        model_name="htdemucs_6s",
        segment_seconds=5,
        overlap=0.1,
        shifts=0,
        residual_groups=3,
        cache_dest_root=tmp_path / "cache",
        stage_cb=lambda *_: None,
        cancel_event=threading.Event(),
    )
    job_slug = next(s for s in fake.uploaded_datasets if "auralix-job-" in s)
    job_spec = json.loads((fake.uploaded_datasets[job_slug] / "job.json").read_text(encoding="utf-8"))
    assert job_spec["segment_seconds"] == 5
    assert job_spec["overlap"] == pytest.approx(0.1)
    assert job_spec["shifts"] == 0
    assert job_spec["residual_groups"] == 3

    runner_src = build_runner_script_source()
    for field in ("segment_seconds", "overlap", "shifts", "residual_groups"):
        assert f'"{field}": res.{field}' in runner_src
        assert f"{field}=" in runner_src
