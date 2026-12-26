"""Dialogue enhancement & background sidechain ducking for Film and Podcast modes.

Pure SciPy/NumPy DSP — no heavy ML required:
  1. High-pass rumble filter (80 Hz) removes low mic thumps on enhanced speech.
  2. Gentle 2-4 kHz presence boost (+0 to +3.5 dB) improves consonant clarity.
  3. Smooth envelope-following sidechain ducker gently lowers background stems
     (up to -6 dB at dialogue_enhance=1.0) whenever speech/vocals are active.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt


def enhance_dialogue_track(
    stereo: np.ndarray,
    sample_rate: int,
    amount: float,
) -> np.ndarray:
    """Apply gentle rumble HPF + 2.8 kHz presence lift scaled by ``amount`` (0..1)."""
    amt = float(np.clip(amount, 0.0, 1.0))
    if amt <= 0.01 or stereo.size == 0:
        return stereo

    arr = np.asarray(stereo, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]

    # 80 Hz 2nd-order high-pass rumble cut (applied proportionally to amount)
    nyq = 0.5 * float(sample_rate)
    hp_wc = max(1e-4, min(0.5, 80.0 / nyq))
    sos_hp = butter(2, hp_wc, btype="highpass", output="sos")
    hp = sosfilt(sos_hp, arr, axis=0)
    out = arr * (1.0 - 0.5 * amt) + hp * (0.5 * amt)

    # Presence band (2.0 - 4.2 kHz) gentle parallel boost (up to +3.2 dB)
    lo = max(1e-4, min(0.85, 2000.0 / nyq))
    hi = max(lo + 1e-3, min(0.95, 4200.0 / nyq))
    sos_bp = butter(2, [lo, hi], btype="bandpass", output="sos")
    presence = sosfilt(sos_bp, out, axis=0)
    boost_lin = (10.0 ** ((3.2 * amt) / 20.0)) - 1.0
    return (out + presence * boost_lin).astype(np.float64)


def compute_ducking_envelope(
    speech_audio: np.ndarray,
    target_length: int,
    sample_rate: int,
    amount: float,
    max_duck_db: float = 6.0,
) -> np.ndarray:
    """Return a smooth per-sample gain multiplier (<= 1.0) that ducks background under speech."""
    amt = float(np.clip(amount, 0.0, 1.0))
    if amt <= 0.01 or speech_audio.size == 0 or target_length <= 0:
        return np.ones(target_length, dtype=np.float64)

    arr = np.asarray(speech_audio, dtype=np.float64)
    mono = np.mean(arr, axis=1) if arr.ndim == 2 else arr
    padded = np.zeros(target_length, dtype=np.float64)
    n = min(len(mono), target_length)
    padded[:n] = np.abs(mono[:n])

    # Smooth RMS-like detector (~120 ms window)
    win = max(64, int(round(0.12 * sample_rate)))
    env = np.sqrt(uniform_filter1d(padded * padded, size=win))
    peak = float(np.max(env))
    if peak < 1e-5:
        return np.ones(target_length, dtype=np.float64)

    # Active speech threshold relative to track peak
    thresh = 0.14 * peak
    activity = np.clip((env - thresh) / (0.35 * peak + 1e-12), 0.0, 1.0)
    duck_db = -float(max_duck_db) * amt * activity
    return (10.0 ** (duck_db / 20.0)).astype(np.float64)
