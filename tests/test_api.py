"""Phase 3 pytest suite: FastAPI REST validation, background jobs, and WebSocket hub."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from auralix.ai.separator import STAGE1_STEM_NAMES
from auralix.api.app import create_app


def _fake_separator(stereo_audio, sample_rate, model_name, segment_seconds, requested_device, progress_cb):
    progress_cb(50.0, "Stage 1/3: Separating test stems...")
    return {name: (stereo_audio * 0.16).astype(np.float32) for name in STAGE1_STEM_NAMES}, "cpu"


def _make_wav_bytes(duration_s: float = 1.5, sr: int = 44100, channels: int = 2) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    if channels == 1:
        data = 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    else:
        data = np.stack(
            [0.3 * np.sin(2.0 * np.pi * 440.0 * t), 0.3 * np.sin(2.0 * np.pi * 660.0 * t)],
            axis=1,
        )
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV")
    return buf.getvalue()


def _wait_for_job(client: TestClient, job_id: str, timeout_s: float = 10.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        body = resp.json()
        if body["status"] in ("done", "error"):
            return body
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_s}s")


def _fake_tagger(audio, sample_rate):
    return [("Synthesizer", 0.65)]


def _build_client(tmp_path: Path) -> TestClient:
    app = create_app(
        projects_dir=tmp_path / "projects",
        cache_dir=tmp_path / "cache",
        eval_dir=tmp_path / "eval",
        separator_backend=_fake_separator,
        tagger_fn=_fake_tagger,
    )
    return TestClient(app)


def test_health_endpoint(tmp_path: Path) -> None:
    client = _build_client(tmp_path)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["hrtf_available"] is True
    assert data["hrtf_label"] == "MIT KEMAR"
    assert data["live_hrtf_label"] == "Browser HRTF"
    assert data["power_source"] in ("ac", "battery", "unknown")
    assert data["recommended_device"] in ("cuda", "cpu")
    assert isinstance(data["cpu_threads"], int) and data["cpu_threads"] >= 1


def test_upload_validation_errors(tmp_path: Path) -> None:
    client = _build_client(tmp_path)

    # Unsupported extension
    bad_ext = client.post("/api/songs/upload", files={"file": ("track.txt", b"hello", "text/plain")})
    assert bad_ext.status_code == 400
    assert "Unsupported audio format" in bad_ext.json()["error"]

    # Too short audio (< 1.0 s)
    short_bytes = _make_wav_bytes(duration_s=0.3)
    too_short = client.post("/api/songs/upload", files={"file": ("short.wav", short_bytes, "audio/wav")})
    assert too_short.status_code == 400
    assert "too short" in too_short.json()["error"]

    # Path traversal rejected
    traversal = client.get("/api/songs/bad..id")
    assert traversal.status_code in (400, 404)


def test_full_upload_separate_scene_render_download_flow(tmp_path: Path) -> None:
    client = _build_client(tmp_path)

    # 1. Upload valid stereo song
    wav_bytes = _make_wav_bytes(duration_s=1.5)
    up = client.post("/api/songs/upload", files={"file": ("demo.wav", wav_bytes, "audio/wav")})
    assert up.status_code == 201
    song = up.json()
    song_id = song["song_id"]
    assert song["filename"] == "demo.wav"
    assert song["was_mono"] is False

    # Original audio streams back cleanly
    orig_audio = client.get(f"/api/songs/{song_id}/audio")
    assert orig_audio.status_code == 200
    assert len(orig_audio.content) > 1000

    # 2. Separate stems
    sep_resp = client.post(f"/api/songs/{song_id}/separate?preview=true")
    assert sep_resp.status_code == 202
    sep_job = _wait_for_job(client, sep_resp.json()["job_id"])
    assert sep_job["status"] == "done", sep_job
    assert sep_job["percent"] == 100.0

    # 3. Get stems list & stream one WAV (never contains 'other')
    stems_resp = client.get(f"/api/songs/{song_id}/stems")
    assert stems_resp.status_code == 200
    stem_ids = [s["id"] for s in stems_resp.json()["stems"]]
    assert "vocals" in stem_ids
    assert "drums" in stem_ids
    assert "bass" in stem_ids
    assert all(sid.lower() != "other" for sid in stem_ids)

    vocal_wav = client.get(f"/api/songs/{song_id}/stems/vocals.wav")
    assert vocal_wav.status_code == 200
    assert vocal_wav.headers["content-type"].startswith("audio/wav")

    # 4. Get & update scene JSON
    scene = client.get(f"/api/songs/{song_id}/scene").json()
    scene["objects"][0]["position"] = {"x": -1.5, "y": 0.2, "z": -0.5}
    put_resp = client.put(f"/api/songs/{song_id}/scene", json=scene)
    assert put_resp.status_code == 200
    assert put_resp.json()["objects"][0]["position"]["x"] == -1.5

    # Invalid scene rejected with clear 422 JSON error
    bad_scene = dict(scene)
    bad_scene["objects"] = [dict(scene["objects"][0], gain=99.0)]
    bad_put = client.put(f"/api/songs/{song_id}/scene", json=bad_scene)
    assert bad_put.status_code == 422
    assert "error" in bad_put.json()

    # 5. Offline MIT KEMAR render & download
    ren_resp = client.post(f"/api/songs/{song_id}/render")
    assert ren_resp.status_code == 202
    ren_job = _wait_for_job(client, ren_resp.json()["job_id"])
    assert ren_job["status"] == "done", ren_job

    dl = client.get(f"/api/jobs/{ren_job['job_id']}/download")
    assert dl.status_code == 200
    rendered, sr = sf.read(io.BytesIO(dl.content), dtype="float64", always_2d=True)
    assert sr == 44100
    assert rendered.shape[1] == 2
    assert float(np.max(np.abs(rendered))) <= 1.0


def test_websocket_object_update_head_pose_and_errors(tmp_path: Path) -> None:
    client = _build_client(tmp_path)
    wav_bytes = _make_wav_bytes(duration_s=1.2)
    song_id = client.post("/api/songs/upload", files={"file": ("ws.wav", wav_bytes, "audio/wav")}).json()["song_id"]
    sep_job_id = client.post(f"/api/songs/{song_id}/separate").json()["job_id"]
    assert _wait_for_job(client, sep_job_id)["status"] == "done"

    with client.websocket_connect(f"/ws/{song_id}") as ws:
        # Ping/pong responds directly to sender
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"

        # Live object position update persists to scene.json (and does not echo back to sender)
        ws.send_json(
            {
                "type": "object_update",
                "id": "vocals",
                "position": {"x": -1.0, "y": 0.4, "z": -1.2},
                "gain": 1.25,
            }
        )
        # Head pose relay (also does not echo back to sender)
        ws.send_json({"type": "head_pose", "yaw": 12.5, "pitch": -3.0, "roll": 1.2, "source": "webcam"})

        # Invalid JSON & invalid type return friendly error events directly to sender
        ws.send_text("{not-json")
        assert ws.receive_json()["type"] == "error"

        ws.send_json({"type": "head_pose", "yaw": 9999, "pitch": 0, "roll": 0})
        assert ws.receive_json()["type"] == "error"

        ws.send_json({"type": "unknown_event"})
        assert ws.receive_json()["type"] == "error"

    # Confirm persisted update survived on disk
    scene = client.get(f"/api/songs/{song_id}/scene").json()
    vocals = next(o for o in scene["objects"] if o["id"] == "vocals")
    assert vocals["position"]["x"] == -1.0
    assert vocals["gain"] == 1.25


def test_connection_hub_excludes_sender_on_broadcast() -> None:
    """Broadcast with exclude=sender delivers to peers without echoing back."""
    import asyncio
    from auralix.api.ws import ConnectionHub

    class FakeWs:
        def __init__(self) -> None:
            self.accepted = False
            self.sent: list[dict] = []

        async def accept(self) -> None:
            self.accepted = True

        async def send_json(self, payload: dict) -> None:
            self.sent.append(payload)

    async def run() -> None:
        hub = ConnectionHub()
        ws_a, ws_b = FakeWs(), FakeWs()
        await hub.connect("song1234", ws_a)  # type: ignore[arg-type]
        await hub.connect("song1234", ws_b)  # type: ignore[arg-type]
        await hub.broadcast("song1234", {"type": "object_update", "id": "vocals"}, exclude=ws_a)  # type: ignore[arg-type]
        assert ws_a.sent == []
        assert ws_b.sent == [{"type": "object_update", "id": "vocals"}]

    asyncio.run(run())


def test_eval_results_csv_persistence_and_summary(tmp_path: Path) -> None:
    client = _build_client(tmp_path)

    r1 = client.post(
        "/api/eval/results",
        json={
            "listener_id": "L01",
            "song_name": "Track A",
            "auralix_clip": "Y",
            "preferred": "auralix",
            "immersion": 5,
            "clarity": 4,
            "naturalness": 4,
            "notes": "Wider stage",
        },
    )
    assert r1.status_code == 201

    r2 = client.post(
        "/api/eval/results",
        json={
            "listener_id": "L02",
            "song_name": "Track A",
            "auralix_clip": "X",
            "preferred": "original",
            "immersion": 3,
            "clarity": 4,
            "naturalness": 2,
        },
    )
    assert r2.status_code == 201

    # Out-of-range rating rejected
    bad = client.post(
        "/api/eval/results",
        json={
            "auralix_clip": "X",
            "preferred": "auralix",
            "immersion": 9,
            "clarity": 3,
            "naturalness": 3,
        },
    )
    assert bad.status_code == 422

    listed = client.get("/api/eval/results").json()
    assert listed["summary"]["count"] == 2
    assert listed["summary"]["preferred_counts"] == {"auralix": 1, "original": 1, "tie": 0}
    assert listed["summary"]["mean_immersion"] == 4.0
    assert listed["summary"]["mean_clarity"] == 4.0
    assert listed["summary"]["mean_naturalness"] == 3.0

    csv_resp = client.get("/api/eval/results.csv")
    assert csv_resp.status_code == 200
    assert "listener_id" in csv_resp.text
    assert "L01" in csv_resp.text


def test_render_resamples_48khz_reference_instead_of_dropping(tmp_path: Path) -> None:
    """A 48 kHz uploaded song rendered against 44.1 kHz stems must resample reference_stereo."""
    client = _build_client(tmp_path)
    wav_48k = _make_wav_bytes(duration_s=1.5, sr=48000)
    up = client.post("/api/songs/upload", files={"file": ("track48k.wav", wav_48k, "audio/wav")})
    assert up.status_code == 201
    song_id = up.json()["song_id"]

    sep = client.post(f"/api/songs/{song_id}/separate?preview=true")
    assert sep.status_code == 202
    assert _wait_for_job(client, sep.json()["job_id"])["status"] == "done"

    scene = client.get(f"/api/songs/{song_id}/scene").json()
    scene["spatial_amount"] = 0.0
    scene["output_tuning"]["preset"] = "speakers"
    scene["output_tuning"]["eq_bypass"] = True
    scene["room"]["enabled"] = False
    scene["detail"]["enabled"] = False
    assert client.put(f"/api/songs/{song_id}/scene", json=scene).status_code == 200

    ren = client.post(f"/api/songs/{song_id}/render?include_eq=false")
    assert ren.status_code == 202
    ren_job = _wait_for_job(client, ren.json()["job_id"])
    assert ren_job["status"] == "done", ren_job
    dl = client.get(ren_job["result"]["download_url"])
    assert dl.status_code == 200
    rendered, out_sr = sf.read(io.BytesIO(dl.content), dtype="float64", always_2d=True)
    assert out_sr == 44100

    from math import gcd
    from scipy.signal import resample_poly

    orig_48k, _ = sf.read(io.BytesIO(wav_48k), dtype="float64", always_2d=True)
    g = gcd(48000, 44100)
    orig_44k = resample_poly(orig_48k, 44100 // g, 48000 // g, axis=0)
    n = min(len(orig_44k), len(rendered))
    corr = float(
        np.sum(orig_44k[:n] * rendered[:n])
        / (np.linalg.norm(orig_44k[:n]) * np.linalg.norm(rendered[:n]) + 1e-12)
    )
    assert corr > 0.999, f"Expected resampled reference blend (corr > 0.999), got {corr:.4f}"


def test_eval_results_saves_and_upgrades_scene_settings(tmp_path: Path) -> None:
    """Blind Test saves spatial_amount, detail, preset, and lufs_match_ab (and upgrades older CSVs)."""
    client = _build_client(tmp_path)
    csv_path = tmp_path / "eval" / "results.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text(
        "timestamp,listener_id,song_name,auralix_clip,preferred,immersion,clarity,naturalness,notes\n"
        "2026-12-23T14:26:42+00:00,L01,Ashke.mp3,X,original,5,5,5,\n",
        encoding="utf-8",
    )

    resp = client.post(
        "/api/eval/results",
        json={
            "listener_id": "L02",
            "song_name": "Lalkara.mp3",
            "auralix_clip": "Y",
            "preferred": "auralix",
            "immersion": 5,
            "clarity": 4,
            "naturalness": 4,
            "notes": "wider stage",
            "spatial_amount": 0.5,
            "detail_enabled": False,
            "detail_amount": 0.0,
            "preset": "headphones",
            "lufs_match_ab": True,
        },
    )
    assert resp.status_code == 201
    listed = client.get("/api/eval/results").json()
    assert len(listed["results"]) == 2
    old_row, new_row = listed["results"]
    assert old_row["listener_id"] == "L01"
    assert old_row["spatial_amount"] is None
    assert new_row["spatial_amount"] == 0.5
    assert new_row["detail_enabled"] is False
    assert new_row["detail_amount"] == 0.0
    assert new_row["preset"] == "headphones"
    assert new_row["lufs_match_ab"] is True

    csv_text = client.get("/api/eval/results.csv").text
    header = csv_text.splitlines()[0]
    for col in ("spatial_amount", "detail_enabled", "detail_amount", "preset", "lufs_match_ab"):
        assert col in header
