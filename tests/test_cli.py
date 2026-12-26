"""End-to-end CLI smoke test for Phase 1."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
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
