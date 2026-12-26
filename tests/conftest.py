"""Shared pytest fixtures for Auralix tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from auralix.config import load_config
from auralix.engine.hrtf import HrtfDataset, load_hrtf


def _find_downloaded_sofa() -> Path | None:
    cfg = load_config()
    if cfg.default_hrtf_path.is_file():
        return cfg.default_hrtf_path
    if cfg.paths.hrtf_dir.is_dir():
        files = sorted(cfg.paths.hrtf_dir.glob("*.sofa"))
        if files:
            return files[0]
    return None


@pytest.fixture(scope="session")
def hrtf_dataset() -> HrtfDataset:
    """Load the real downloaded SOFA HRTF dataset (e.g. MIT KEMAR)."""
    sofa_path = _find_downloaded_sofa()
    if sofa_path is None:
        pytest.fail(
            "No SOFA HRTF file found in data/hrtf/. "
            "Run 'python scripts/download_hrtf.py' before executing renderer tests."
        )
    return load_hrtf(sofa_path, target_sr=44100)


@pytest.fixture(scope="session")
def test_noise() -> np.ndarray:
    """Deterministic broadband test signal (0.5 s @ 44.1 kHz)."""
    rng = np.random.default_rng(seed=42)
    return rng.standard_normal(22050).astype(np.float64) * 0.25


@pytest.fixture(scope="session")
def test_tone() -> np.ndarray:
    """Deterministic multi-harmonic test signal (0.5 s @ 44.1 kHz)."""
    sr = 44100
    t = np.arange(sr // 2, dtype=np.float64) / sr
    return (
        0.2 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.1 * np.sin(2.0 * np.pi * 1200.0 * t)
        + 0.05 * np.sin(2.0 * np.pi * 3500.0 * t)
    )
