"""Phase A tests: OutputTuning schema, 10-band RBJ EQ math, combined peak headroom, and AutoEq parser."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from auralix.engine.eq_math import (
    OUTPUT_PRESET_LABELS,
    apply_parametric_eq,
    compute_eq_peak_and_headroom_db,
    compute_eq_response_db,
    default_bands_for_preset,
    default_tuning_for_preset,
    parse_autoeq_txt,
)
from auralix.engine.scene import AuralixScene, EqBand, OutputTuningConfig

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "eq_parity.json"
SAMPLE_AUTOEQ_TXT = """Preamp: -6.2 dB
Filter 1: ON LSC Fc 105 Hz Gain 5.5 dB Q 0.70
Filter 2: ON PK Fc 220 Hz Gain -2.4 dB Q 1.20
Filter 3: OFF PK Fc 1000 Hz Gain 12.0 dB Q 1.00
Filter 4: ON PK Fc 3500 Hz Gain 3.2 dB Q 2.10
Filter 5: ON HSC Fc 10000 Hz Gain -1.5 dB Q 0.70
"""


def test_legacy_scene_json_loads_with_default_output_tuning() -> None:
    raw = {
        "format": "auralix-scene",
        "version": "1.0",
        "name": "Legacy",
        "objects": [{"id": "vocals", "name": "Vocals"}],
    }
    scene = AuralixScene.model_validate(raw)
    assert scene.output_tuning.preset == "headphones"
    assert len(scene.output_tuning.bands) == 10
    assert all(b.gain_db == 0.0 for b in scene.output_tuning.bands)
    assert "Starting Point" in scene.output_tuning.profile_name


def test_preset_defaults_are_10_bands_and_honestly_labeled() -> None:
    for preset in ("headphones", "earbuds", "speakers"):
        tuning = default_tuning_for_preset(preset)  # type: ignore[arg-type]
        assert len(tuning.bands) == 10
        assert tuning.is_autoeq is False
        assert "Starting Point" in OUTPUT_PRESET_LABELS[preset]  # type: ignore[index]


def test_combined_headroom_exceeds_single_band_gain_on_overlapping_boosts() -> None:
    sr = 44100.0
    bands = [
        EqBand(id="b1", type="peaking", freq_hz=125.0, gain_db=6.0, q=0.6),
        EqBand(id="b2", type="peaking", freq_hz=250.0, gain_db=6.0, q=0.6),
    ]
    peak_db, headroom_db = compute_eq_peak_and_headroom_db(bands, sr)
    # Adjacent overlapping Q=0.6 boosts sum well above +6 dB
    assert peak_db > 7.5
    assert headroom_db == pytest.approx(-peak_db, abs=1e-4)


def test_autoeq_preamp_and_auto_headroom_do_not_double_attenuate() -> None:
    sr = 44100.0
    bands, preamp_db, name = parse_autoeq_txt(SAMPLE_AUTOEQ_TXT, profile_name="HD 650 Test")
    assert len(bands) == 4  # Filter 3 is OFF and must be skipped
    assert preamp_db == pytest.approx(-6.2)
    assert name == "HD 650 Test"

    peak_db, headroom_db = compute_eq_peak_and_headroom_db(bands, sr, autoeq_preamp_db=preamp_db)
    expected = min(min(0.0, -peak_db), min(0.0, preamp_db))
    assert headroom_db == pytest.approx(expected, abs=1e-4)
    # Must NEVER sum both trims together
    assert headroom_db > -peak_db + preamp_db + 1.0

    # If user subsequently boosts a band so peak exceeds |preamp_db|, auto-trim wins
    boosted_bands = [
        *bands,
        EqBand(id="user1", type="peaking", freq_hz=1000.0, gain_db=10.0, q=1.0),
    ]
    peak2, headroom2 = compute_eq_peak_and_headroom_db(boosted_bands, sr, autoeq_preamp_db=preamp_db)
    assert peak2 > abs(preamp_db)
    assert headroom2 == pytest.approx(-peak2, abs=1e-4)


def test_autoeq_parser_rejects_empty_and_invalid_text() -> None:
    with pytest.raises(ValueError, match="empty"):
        parse_autoeq_txt("   \n  ")
    with pytest.raises(ValueError, match="No valid AutoEq"):
        parse_autoeq_txt("Just some random text without filters")


def test_apply_parametric_eq_boost_cut_bypass_and_headroom() -> None:
    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    # Two-tone stereo signal: 125 Hz + 8000 Hz
    sig = np.stack(
        [
            0.35 * np.sin(2.0 * np.pi * 125.0 * t) + 0.35 * np.sin(2.0 * np.pi * 8000.0 * t),
            0.35 * np.sin(2.0 * np.pi * 125.0 * t) + 0.35 * np.sin(2.0 * np.pi * 8000.0 * t),
        ],
        axis=1,
    )
    bands = default_bands_for_preset("headphones")
    bands[2] = bands[2].model_copy(update={"gain_db": 6.0})   # 125 Hz +6 dB
    bands[8] = bands[8].model_copy(update={"gain_db": -6.0})  # 8 kHz -6 dB

    bypassed, bp_trim = apply_parametric_eq(sig, sr, bands, bypass=True)
    assert bp_trim == 0.0
    assert np.array_equal(bypassed, sig)

    processed, trim_db = apply_parametric_eq(sig, sr, bands, bypass=False)
    assert trim_db < -5.5
    assert float(np.max(np.abs(processed))) < float(np.max(np.abs(sig))) * 1.15

    # Ratio of 125 Hz to 8 kHz should rise by ~12 dB
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / sr)
    spec_in = np.abs(np.fft.rfft(sig[:, 0]))
    spec_out = np.abs(np.fft.rfft(processed[:, 0]))
    idx_125 = int(np.argmin(np.abs(freqs - 125.0)))
    idx_8k = int(np.argmin(np.abs(freqs - 8000.0)))
    in_ratio_db = 20.0 * np.log10(spec_in[idx_125] / spec_in[idx_8k])
    out_ratio_db = 20.0 * np.log10(spec_out[idx_125] / spec_out[idx_8k])
    assert abs((out_ratio_db - in_ratio_db) - 12.0) < 0.7


def test_eq_parity_fixture_matches_python_math() -> None:
    assert FIXTURE_PATH.is_file(), f"Missing parity fixture: {FIXTURE_PATH}"
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    sr = float(fixture["sample_rate"])
    freqs = fixture["freqs_hz"]

    for case in fixture["cases"]:
        bands = [EqBand.model_validate(b) for b in case["bands"]]
        resp = compute_eq_response_db(bands, freqs, sr)
        peak_db, headroom_db = compute_eq_peak_and_headroom_db(
            bands, sr, autoeq_preamp_db=case.get("autoeq_preamp_db")
        )
        assert np.allclose(resp, case["response_db"], atol=0.01)
        assert peak_db == pytest.approx(case["peak_db"], abs=0.01)
        assert headroom_db == pytest.approx(case["headroom_db"], abs=0.01)


def test_output_tuning_rejects_duplicate_band_ids() -> None:
    with pytest.raises(ValueError, match="Duplicate EQ band id"):
        OutputTuningConfig(
            bands=[
                EqBand(id="dup", freq_hz=100.0),
                EqBand(id="dup", freq_hz=500.0),
            ]
        )
