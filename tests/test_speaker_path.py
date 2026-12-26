"""Phase B tests: Shared stereo stem splitting, non-HRTF Speakers renderer, and export wiring."""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from auralix.ai.separator import STAGE1_STEM_NAMES
from auralix.api.app import create_app
from auralix.config import load_config
from auralix.engine.clarity import true_peak_dbtp
from auralix.engine.eq_math import default_tuning_for_preset
from auralix.engine.hrtf import load_hrtf
from auralix.engine.output_tuning import (
    compute_stereo_split_angles,
    equal_power_pan_gains,
    measure_stereo_width,
    render_scene_for_output,
    render_stereo_speaker_scene,
)
from auralix.engine.renderer import BinauralRenderer, RendererConfig
from auralix.engine.scene import AudioObject, AuralixScene, EqBand, Vec3

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "stereo_pan_parity.json"


def _fake_separator(stereo_audio, sample_rate, model_name, segment_seconds, requested_device, progress_cb):
    progress_cb(50.0, "Stage 1/3: Separating test stems...")
    return {name: (stereo_audio * 0.16).astype(np.float32) for name in STAGE1_STEM_NAMES}, "cpu"


def _fake_tagger(audio, sample_rate):
    return [("Synthesizer", 0.65)]


def _make_wav_bytes(duration_s: float = 1.5, sr: int = 44100) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    data = np.stack([0.3 * np.sin(2 * np.pi * 440 * t), 0.3 * np.sin(2 * np.pi * 660 * t)], axis=1)
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV")
    return buf.getvalue()


def test_speaker_path_skips_hrtf_and_obeys_pan_and_distance_laws() -> None:
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float64) / sr
    mono = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    cfg = RendererConfig(sample_rate=sr, air_absorption_enabled=False, normalize_output=False)

    # Left (-X, az=+90°) -> strictly left channel
    scene_l = AuralixScene(
        spatial_amount=1.0,
        output_tuning=default_tuning_for_preset("speakers"),
        objects=[AudioObject(id="s", name="S", position=Vec3(x=-1.0, y=0.0, z=0.0))],
    )
    out_l = render_scene_for_output(scene_l, {"s": mono}, hrtf=None, config=cfg, include_eq=False)
    assert float(np.sqrt(np.mean(out_l[:, 0] ** 2))) > 0.15
    assert float(np.sqrt(np.mean(out_l[:, 1] ** 2))) < 1e-12

    # Right (+X, az=-90°) -> strictly right channel
    scene_r = AuralixScene(
        spatial_amount=1.0,
        output_tuning=default_tuning_for_preset("speakers"),
        objects=[AudioObject(id="s", name="S", position=Vec3(x=1.0, y=0.0, z=0.0))],
    )
    out_r = render_scene_for_output(scene_r, {"s": mono}, hrtf=None, config=cfg, include_eq=False)
    assert float(np.sqrt(np.mean(out_r[:, 1] ** 2))) > 0.15
    assert float(np.sqrt(np.mean(out_r[:, 0] ** 2))) < 1e-12

    # Front (-Z, az=0°) -> equal L and R
    scene_c = AuralixScene(
        spatial_amount=1.0,
        output_tuning=default_tuning_for_preset("speakers"),
        objects=[AudioObject(id="s", name="S", position=Vec3(x=0.0, y=0.0, z=-1.0))],
    )
    out_c = render_stereo_speaker_scene(scene_c, {"s": mono}, config=cfg)
    rms_l = float(np.sqrt(np.mean(out_c[:, 0] ** 2)))
    rms_r = float(np.sqrt(np.mean(out_c[:, 1] ** 2)))
    assert rms_l == pytest.approx(rms_r, rel=1e-6)

    # Farther source (2 m) is half the amplitude of closer source (1 m)
    scene_far = AuralixScene(
        spatial_amount=1.0,
        output_tuning=default_tuning_for_preset("speakers"),
        objects=[AudioObject(id="s", name="S", position=Vec3(x=0.0, y=0.0, z=-2.0))],
    )
    out_far = render_stereo_speaker_scene(scene_far, {"s": mono}, config=cfg)
    rms_far = float(np.sqrt(np.mean(out_far[:, 0] ** 2)))
    assert rms_far == pytest.approx(rms_l * 0.5, rel=1e-4)


def test_headphones_requires_hrtf() -> None:
    scene = AuralixScene(
        output_tuning=default_tuning_for_preset("headphones"),
        objects=[AudioObject(id="s", name="S", position=Vec3(x=0.0, y=0.0, z=-1.5))],
    )
    with pytest.raises(ValueError, match="HRTF dataset is required"):
        render_scene_for_output(scene, {"s": np.zeros(1024)}, hrtf=None)


def test_wide_stereo_stem_preserves_separation_on_speakers() -> None:
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float64) / sr
    # Distinct L (440 Hz) and R (1320 Hz) tones -> wide stereo
    wide = np.stack(
        [0.3 * np.sin(2.0 * np.pi * 440.0 * t), 0.3 * np.sin(2.0 * np.pi * 1320.0 * t)],
        axis=1,
    )
    width = measure_stereo_width(wide)
    assert width > 0.3
    angles = compute_stereo_split_angles(0.0, width)
    assert len(angles) == 2
    assert angles[0][0] > 0.0 and angles[1][0] < 0.0

    scene = AuralixScene(
        spatial_amount=1.0,
        output_tuning=default_tuning_for_preset("speakers"),
        objects=[AudioObject(id="synth", name="Synth", position=Vec3(x=0.0, y=0.0, z=-1.5))],
    )
    cfg = RendererConfig(sample_rate=sr, air_absorption_enabled=False, normalize_output=False)
    out = render_stereo_speaker_scene(scene, {"synth": wide}, config=cfg)

    freqs = np.fft.rfftfreq(len(out), d=1.0 / sr)
    spec_l = np.abs(np.fft.rfft(out[:, 0]))
    spec_r = np.abs(np.fft.rfft(out[:, 1]))
    idx_440 = int(np.argmin(np.abs(freqs - 440.0)))
    idx_1320 = int(np.argmin(np.abs(freqs - 1320.0)))
    # Left channel should carry more 440 Hz; right channel should carry more 1320 Hz
    assert spec_l[idx_440] > spec_r[idx_440] * 1.4
    assert spec_r[idx_1320] > spec_l[idx_1320] * 1.4


def test_include_eq_false_skips_eq_and_preserves_ceiling() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    sig = np.stack([0.8 * np.sin(2.0 * np.pi * 100.0 * t)] * 2, axis=1)
    tuning = default_tuning_for_preset("speakers").model_copy(
        update={
            "bands": [EqBand(id="b1", type="peaking", freq_hz=100.0, gain_db=12.0, q=0.8)],
            "include_eq_in_export": True,
        }
    )
    scene = AuralixScene(
        spatial_amount=1.0,
        output_tuning=tuning,
        objects=[AudioObject(id="s", name="S", position=Vec3(x=0.0, y=0.0, z=-1.0))],
    )
    cfg = RendererConfig(sample_rate=sr, normalize_output=True, loudness_match=True, true_peak_limit_dbtp=-1.0)
    out_with_eq = render_scene_for_output(scene, {"s": sig}, hrtf=None, config=cfg, include_eq=True)
    out_no_eq = render_scene_for_output(scene, {"s": sig}, hrtf=None, config=cfg, include_eq=False)

    assert true_peak_dbtp(out_with_eq) <= -0.95
    assert true_peak_dbtp(out_no_eq) <= -0.95
    # With EQ excluded, output matches an eq_bypass=True render identically
    bypassed_scene = scene.model_copy(update={"output_tuning": tuning.model_copy(update={"eq_bypass": True})})
    out_bypassed = render_scene_for_output(bypassed_scene, {"s": sig}, hrtf=None, config=cfg, include_eq=True)
    assert np.allclose(out_no_eq, out_bypassed, atol=1e-9)


def test_headphones_wrapper_delegates_without_double_limiting() -> None:
    cfg_app = load_config()
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float64) / sr
    sig = np.stack([0.2 * np.sin(2.0 * np.pi * 600.0 * t)] * 2, axis=1)
    hrtf = load_hrtf(cfg_app.default_hrtf_path, target_sr=sr, diffuse_field_eq=True, high_shelf_db=2.0)

    scene = AuralixScene(
        spatial_amount=1.0,
        output_tuning=default_tuning_for_preset("headphones"),
        objects=[AudioObject(id="v", name="Vocals", position=Vec3(x=-1.0, y=0.0, z=-1.0))],
    )
    ren_cfg = RendererConfig(sample_rate=sr, normalize_output=False, loudness_match=False)
    direct = BinauralRenderer(hrtf=hrtf, config=ren_cfg).render_scene(scene, {"v": sig})
    wrapped = render_scene_for_output(scene, {"v": sig}, hrtf=hrtf, config=ren_cfg)
    assert np.allclose(wrapped, direct, atol=1e-9)


def test_stereo_pan_parity_fixture_matches_python_math() -> None:
    assert FIXTURE_PATH.is_file(), f"Missing parity fixture: {FIXTURE_PATH}"
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    for case in fixture["pan_cases"]:
        g_l, g_r = equal_power_pan_gains(case["azimuth_deg"])
        assert g_l == pytest.approx(case["gain_l"], abs=1e-4)
        assert g_r == pytest.approx(case["gain_r"], abs=1e-4)
    for case in fixture["split_cases"]:
        got = compute_stereo_split_angles(case["azimuth_deg"], case["width"])
        assert len(got) == len(case["expected"])
        for (az_got, w_got), exp in zip(got, case["expected"]):
            assert az_got == pytest.approx(exp["azimuth_deg"], abs=1e-3)
            assert w_got == pytest.approx(exp["gain_weight"], abs=1e-4)


def test_api_speakers_render_and_loudness_endpoint(tmp_path: Path) -> None:
    app = create_app(
        projects_dir=tmp_path / "projects",
        cache_dir=tmp_path / "cache",
        eval_dir=tmp_path / "eval",
        separator_backend=_fake_separator,
        tagger_fn=_fake_tagger,
    )
    client = TestClient(app)
    upload = client.post("/api/songs/upload", files={"file": ("spk.wav", _make_wav_bytes(), "audio/wav")})
    assert upload.status_code == 201
    song_id = upload.json()["song_id"]

    lufs_resp = client.get(f"/api/songs/{song_id}/loudness")
    assert lufs_resp.status_code == 200
    assert isinstance(lufs_resp.json()["original_lufs"], float)

    sep = client.post(f"/api/songs/{song_id}/separate?preview=true")
    assert sep.status_code == 202
    sep_job = sep.json()["job_id"]
    deadline = time.time() + 10.0
    while time.time() < deadline:
        st = client.get(f"/api/jobs/{sep_job}").json()
        if st["status"] in ("done", "error"):
            assert st["status"] == "done"
            break
        time.sleep(0.05)

    scene = client.get(f"/api/songs/{song_id}/scene").json()
    scene["output_tuning"] = default_tuning_for_preset("speakers").model_dump()
    put = client.put(f"/api/songs/{song_id}/scene", json=scene)
    assert put.status_code == 200

    ren = client.post(f"/api/songs/{song_id}/render?include_eq=false")
    assert ren.status_code == 202
    ren_job = ren.json()["job_id"]
    deadline = time.time() + 10.0
    while time.time() < deadline:
        st = client.get(f"/api/jobs/{ren_job}").json()
        if st["status"] in ("done", "error"):
            assert st["status"] == "done"
            assert st["result"]["output_preset"] == "speakers"
            assert st["result"]["output_path"] == "stereo_pan"
            assert st["result"]["eq_included"] is False
            break
        time.sleep(0.05)
