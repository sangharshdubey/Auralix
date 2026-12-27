"""End-to-end CLI smoke test for Phase 1."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from auralix.engine.scene import AudioObject, AuralixScene, Vec3


def test_cli_renders_valid_binaural_wav(tmp_path: Path) -> None:
    sr = 44100
    t = np.arange(sr // 4, dtype=np.float64) / sr
    mono = 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    in_wav = tmp_path / "input.wav"
    out_wav = tmp_path / "output.wav"
    scene_json = tmp_path / "scene.json"

    sf.write(str(in_wav), mono, sr)
    scene = AuralixScene(
        name="CLI Test Left",
        objects=[AudioObject(id="lead", name="Lead", position=Vec3(x=-2.0, y=0.0, z=0.0))],
    )
    scene.to_json(scene_json)

    result = subprocess.run(
        [sys.executable, "-m", "auralix", str(in_wav), "--out", str(out_wav), "--scene", str(scene_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"CLI failed:\nSTDOUT: {result.stdout}\nSTDERR: {result.stderr}"
    assert out_wav.is_file()

    rendered, out_sr = sf.read(str(out_wav), dtype="float64", always_2d=True)
    assert out_sr == sr
    assert rendered.shape[1] == 2
    assert float(np.max(np.abs(rendered))) <= 1.0
    # Source at -X (left) must be louder in left ear than right ear
    l_rms = float(np.sqrt(np.mean(rendered[:, 0] ** 2)))
    r_rms = float(np.sqrt(np.mean(rendered[:, 1] ** 2)))
    assert l_rms > r_rms * 1.5


def test_cli_main_in_process_for_coverage(tmp_path: Path) -> None:
    from auralix.__main__ import main as cli_main

    sr = 44100
    t = np.arange(sr // 4, dtype=np.float64) / sr
    stereo = np.stack([0.25 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=1)
    in_wav = tmp_path / "in_st.wav"
    out_wav = tmp_path / "out_bin.wav"
    sf.write(str(in_wav), stereo, sr)

    code = cli_main([str(in_wav), "--out", str(out_wav), "--interp", "nearest", "--block-size", "1024"])
    assert code == 0
    assert out_wav.is_file()
    # Missing file returns non-zero exit code cleanly
    assert cli_main([str(tmp_path / "missing.wav"), "--out", str(out_wav)]) == 1


def test_cli_qa_and_api_share_same_loudness_setting(tmp_path: Path) -> None:
    """CLI, QA, and API source code all follow scene.loudness_mode == 'match' with reference_stereo."""
    import json
    from auralix.__main__ import main as cli_main
    from auralix.engine.clarity import measure_lufs
    from auralix.engine.scene import OutputTuningConfig, RoomConfig
    from auralix.qa import main as qa_main

    sr = 44100
    t = np.arange(sr * 2, dtype=np.float64) / sr
    stereo = np.stack([0.2 * np.sin(2 * np.pi * 330 * t), 0.2 * np.sin(2 * np.pi * 440 * t)], axis=1)
    in_wav = tmp_path / "song.wav"
    out_wav = tmp_path / "cli_out.wav"
    scene_json = tmp_path / "scene.json"
    qa_json = tmp_path / "qa.json"
    sf.write(str(in_wav), stereo, sr, subtype="FLOAT")

    scene = AuralixScene(
        name="Loudness Parity",
        sample_rate=sr,
        loudness_mode="match",
        spatial_amount=1.0,
        room=RoomConfig(enabled=False),
        output_tuning=OutputTuningConfig(preset="speakers", eq_bypass=True, include_eq_in_export=False),
        objects=[AudioObject(id="lead", name="Lead", position=Vec3(x=0.0, y=0.0, z=-1.5))],
    )
    scene.to_json(scene_json)

    assert cli_main([str(in_wav), "--out", str(out_wav), "--scene", str(scene_json)]) == 0
    qa_main([str(in_wav), "--scene", str(scene_json), "--json-out", str(qa_json)])

    cli_audio, _ = sf.read(str(out_wav), dtype="float64", always_2d=True)
    cli_lufs = measure_lufs(cli_audio, sr)
    qa_data = json.loads(qa_json.read_text(encoding="utf-8"))
    assert cli_lufs == pytest.approx(qa_data["render_lufs"], abs=0.05)

    # Confirm all 3 entry points use the exact same loudness_match rule
    for rel in ("auralix/api/routes.py", "auralix/__main__.py", "auralix/qa.py"):
        src = Path(rel).read_text(encoding="utf-8")
        assert 'scene.loudness_mode == "match"' in src
        assert "headroom_lufs=cfg.audio.headroom_lufs" in src
        assert "reference_stereo=" in src
