"""Simple objective QA report generator for Auralix.

Measures six core engineering metrics on an Original vs. Rendered pair:
  1. Integrated loudness (LUFS, ITU-R BS.1770-4) and delta (dLU)
  2. Independent 8x Kaiser-windowed true peak (dBTP)
  3. Stem reconstruction SNR (dB) when separated stems are provided
  4. Mono fold-down loss (dB): Original loss, Render loss, and Difference
  5. IACC (Interaural Cross-Correlation peak within +/-1 ms lag)
  6. Processing time (s) and Real-Time Factor (RTF = elapsed_s / duration_s)

Every generated report includes a plain-language table explaining what each
metric **can** and **cannot** prove, so automated numbers are never confused
with subjective listening quality.

Usage:
    python -m auralix.qa <original_audio> --scene <scene.json> [--stems-dir <dir>] [--out report.md]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from math import gcd
from pathlib import Path
from typing import Mapping

import numpy as np
import soundfile as sf
from scipy.signal import correlate, resample_poly

from auralix.config import load_config
from auralix.engine.clarity import measure_lufs
from auralix.engine.hrtf import load_hrtf
from auralix.engine.output_tuning import render_scene_for_output
from auralix.engine.renderer import RendererConfig
from auralix.engine.scene import AuralixScene


@dataclass(frozen=True)
class MonoFoldDownStats:
    """Energy retained when folding stereo ``(L, R)`` to mono ``0.5 * (L + R)``."""

    original_loss_db: float
    render_loss_db: float
    diff_db: float  # render_loss_db - original_loss_db (negative = render loses more in mono)

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class QaReport:
    """Objective QA metrics for one Auralix render."""

    audio_name: str
    duration_s: float
    sample_rate: int
    preset: str
    original_lufs: float
    render_lufs: float
    lufs_delta_lu: float
    original_match_trim_db: float
    render_match_trim_db: float
    matched_original_lufs: float
    matched_render_lufs: float
    matched_lufs_delta_lu: float
    original_true_peak_dbtp: float
    matched_original_true_peak_dbtp: float
    render_true_peak_dbtp: float
    reconstruction_snr_db: float | None
    mono_fold_down: MonoFoldDownStats
    original_iacc: float
    render_iacc: float
    iacc_delta: float
    processing_time_s: float
    real_time_factor: float

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["mono_fold_down"] = self.mono_fold_down.to_dict()
        return data


def _as_stereo(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=1)
    if arr.shape[1] == 1:
        return np.repeat(arr, 2, axis=1)
    return arr[:, :2]


def measure_true_peak_8x_kaiser_dbtp(audio: np.ndarray) -> float:
    """Independent 8x Kaiser-windowed oversampled true peak (distinct from 4x limiter)."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return -120.0
    if len(arr) < 16:
        pk = float(np.max(np.abs(arr)))
    else:
        up = resample_poly(arr, 8, 1, axis=0, window=("kaiser", 12.0))
        pk = float(np.max(np.abs(up)))
    return -120.0 if pk <= 1e-12 else float(20.0 * math.log10(pk))


def compute_mono_fold_down_loss_db(stereo: np.ndarray) -> float:
    """Return mono fold-down energy change in dB (0 dB = mono, -3 dB = uncorrelated, << 0 = cancellation)."""
    st = _as_stereo(stereo)
    if st.shape[0] == 0:
        return 0.0
    left, right = st[:, 0], st[:, 1]
    mono = 0.5 * (left + right)
    ref_pow = 0.5 * (float(np.mean(left * left)) + float(np.mean(right * right)))
    mono_pow = float(np.mean(mono * mono))
    if ref_pow <= 1e-18:
        return 0.0
    if mono_pow <= 1e-18:
        return -120.0
    return float(10.0 * math.log10(mono_pow / ref_pow))


def compute_iacc(stereo: np.ndarray, sample_rate: int, max_lag_ms: float = 1.0) -> float:
    """Compute Interaural Cross-Correlation peak ``max_{|tau|<=1ms} |R_LR(tau)| / sqrt(E_L * E_R)``."""
    st = _as_stereo(stereo)
    n = st.shape[0]
    if n == 0:
        return 0.0
    left = st[:, 0] - float(np.mean(st[:, 0]))
    right = st[:, 1] - float(np.mean(st[:, 1]))
    denom = math.sqrt(float(np.sum(left * left)) * float(np.sum(right * right)))
    if denom <= 1e-18:
        return 0.0

    # Use up to 10 s centered window for fast, representative correlation on long songs
    max_samples = int(10.0 * sample_rate)
    if n > max_samples:
        start = (n - max_samples) // 2
        left = left[start : start + max_samples]
        right = right[start : start + max_samples]
        denom = math.sqrt(float(np.sum(left * left)) * float(np.sum(right * right)))
        if denom <= 1e-18:
            return 0.0

    max_lag = max(1, int(round((max_lag_ms / 1000.0) * sample_rate)))
    corr = correlate(left, right, mode="full", method="fft")
    mid = len(corr) // 2
    lo = max(0, mid - max_lag)
    hi = min(len(corr), mid + max_lag + 1)
    peak = float(np.max(np.abs(corr[lo:hi])))
    return float(np.clip(peak / denom, 0.0, 1.0))


def compute_stem_reconstruction_snr_db(
    original: np.ndarray, stems: Mapping[str, np.ndarray]
) -> float:
    """Return SNR (dB) between ``original`` and ``sum(stems)``."""
    if not stems or original.size == 0:
        return 0.0
    orig = _as_stereo(original)
    recon = np.zeros_like(orig, dtype=np.float64)
    for arr in stems.values():
        s = _as_stereo(arr)
        n = min(len(recon), len(s))
        recon[:n] += s[:n]
    err = orig - recon
    sig_pow = float(np.sum(orig * orig))
    err_pow = float(np.sum(err * err))
    if err_pow <= 1e-18:
        return 120.0
    return float(10.0 * math.log10((sig_pow + 1e-18) / err_pow))


def build_qa_report(
    original: np.ndarray,
    rendered: np.ndarray,
    sample_rate: int,
    *,
    audio_name: str = "audio",
    preset: str = "headphones",
    processing_time_s: float = 0.0,
    stems: Mapping[str, np.ndarray] | None = None,
) -> QaReport:
    """Compute all 6 QA metrics comparing ``original`` and ``rendered``."""
    orig = _as_stereo(original)
    rend = _as_stereo(rendered)
    n = min(len(orig), len(rend))
    orig_n = orig[:n]
    rend_n = rend[:n]
    duration_s = n / float(sample_rate) if sample_rate > 0 else 0.0

    orig_lufs = measure_lufs(orig_n, sample_rate)
    rend_lufs = measure_lufs(rend_n, sample_rate)
    orig_tp = measure_true_peak_8x_kaiser_dbtp(orig_n)
    rend_tp = measure_true_peak_8x_kaiser_dbtp(rend_n)

    # Loudness-matched A/B comparison: always lower the louder track (never push hot masters into limiter)
    if orig_lufs > rend_lufs and orig_lufs > -65.0 and rend_lufs > -65.0:
        orig_trim_db = rend_lufs - orig_lufs
        rend_trim_db = 0.0
    elif rend_lufs > orig_lufs and orig_lufs > -65.0 and rend_lufs > -65.0:
        orig_trim_db = 0.0
        rend_trim_db = orig_lufs - rend_lufs
    else:
        orig_trim_db = 0.0
        rend_trim_db = 0.0
    matched_orig_lufs = orig_lufs + orig_trim_db
    matched_rend_lufs = rend_lufs + rend_trim_db
    matched_orig_tp = orig_tp + orig_trim_db

    orig_mono_loss = compute_mono_fold_down_loss_db(orig_n)
    rend_mono_loss = compute_mono_fold_down_loss_db(rend_n)
    mono_stats = MonoFoldDownStats(
        original_loss_db=round(orig_mono_loss, 2),
        render_loss_db=round(rend_mono_loss, 2),
        diff_db=round(rend_mono_loss - orig_mono_loss, 2),
    )

    orig_iacc = compute_iacc(orig_n, sample_rate)
    rend_iacc = compute_iacc(rend_n, sample_rate)
    snr_db = (
        round(compute_stem_reconstruction_snr_db(orig, stems), 2)
        if stems is not None
        else None
    )
    rtf = (processing_time_s / duration_s) if duration_s > 0 else 0.0

    return QaReport(
        audio_name=audio_name,
        duration_s=round(duration_s, 3),
        sample_rate=int(sample_rate),
        preset=preset,
        original_lufs=round(orig_lufs, 2),
        render_lufs=round(rend_lufs, 2),
        lufs_delta_lu=round(rend_lufs - orig_lufs, 2),
        original_match_trim_db=round(orig_trim_db, 2),
        render_match_trim_db=round(rend_trim_db, 2),
        matched_original_lufs=round(matched_orig_lufs, 2),
        matched_render_lufs=round(matched_rend_lufs, 2),
        matched_lufs_delta_lu=round(matched_rend_lufs - matched_orig_lufs, 2),
        original_true_peak_dbtp=round(orig_tp, 2),
        matched_original_true_peak_dbtp=round(matched_orig_tp, 2),
        render_true_peak_dbtp=round(rend_tp, 2),
        reconstruction_snr_db=snr_db,
        mono_fold_down=mono_stats,
        original_iacc=round(orig_iacc, 4),
        render_iacc=round(rend_iacc, 4),
        iacc_delta=round(rend_iacc - orig_iacc, 4),
        processing_time_s=round(float(processing_time_s), 3),
        real_time_factor=round(float(rtf), 4),
    )


def format_qa_markdown(report: QaReport) -> str:
    """Format a concise Markdown QA report including what each metric can and cannot prove."""
    snr_str = f"{report.reconstruction_snr_db:.2f} dB" if report.reconstruction_snr_db is not None else "N/A (no stems dir)"
    lines = [
        f"# Auralix QA Report — `{report.audio_name}`",
        "",
        f"- **Duration:** {report.duration_s:.2f} s @ {report.sample_rate} Hz",
        f"- **Output preset:** `{report.preset}`",
        "",
        "## Measurements",
        "",
        "| Metric | Original | Render | Difference |",
        "| :--- | ---: | ---: | ---: |",
        f"| **Integrated Loudness — Raw (LUFS)** | {report.original_lufs:.2f} LUFS | {report.render_lufs:.2f} LUFS | {report.lufs_delta_lu:+.2f} LU |",
        f"| **Integrated Loudness — Matched A/B (LUFS)** | {report.matched_original_lufs:.2f} LUFS ({report.original_match_trim_db:+.2f} dB) | {report.matched_render_lufs:.2f} LUFS ({report.render_match_trim_db:+.2f} dB) | {report.matched_lufs_delta_lu:+.2f} LU |",
        f"| **True Peak — Raw (8× Kaiser dBTP)** | {report.original_true_peak_dbtp:.2f} dBTP | {report.render_true_peak_dbtp:.2f} dBTP | {report.render_true_peak_dbtp - report.original_true_peak_dbtp:+.2f} dB |",
        f"| **True Peak — Matched Orig (8× dBTP)** | {report.matched_original_true_peak_dbtp:.2f} dBTP | {report.render_true_peak_dbtp:.2f} dBTP | {report.render_true_peak_dbtp - report.matched_original_true_peak_dbtp:+.2f} dB |",
        f"| **Mono Fold-Down Loss (dB)** | {report.mono_fold_down.original_loss_db:.2f} dB | {report.mono_fold_down.render_loss_db:.2f} dB | {report.mono_fold_down.diff_db:+.2f} dB |",
        f"| **IACC (±1 ms peak)** | {report.original_iacc:.4f} | {report.render_iacc:.4f} | {report.iacc_delta:+.4f} |",
        f"| **Stem Reconstruction SNR** | — | {snr_str} | — |",
        f"| **Processing Time / RTF** | — | {report.processing_time_s:.2f} s | RTF {report.real_time_factor:.3f}× |",
        "",
        "## What Each Result Can and Can't Prove",
        "",
        "| Metric | What It Can Prove | What It Cannot Prove |",
        "| :--- | :--- | :--- |",
        "| **LUFS & ΔLU** | Objective overall loudness parity so A/B comparisons aren't biased by volume. | Perceptual tone, clarity, punch, vocal focus, or listener preference. |",
        "| **True Peak (8× Kaiser dBTP)** | Whether inter-sample peaks stay below the clipping ceiling using a filter independent of the limiter. | Whether limiting introduced subtle pumping or transient softening. |",
        "| **Reconstruction SNR** | Mathematical completeness of stem splitting (no energy lost or invented when summed). | Separation *quality* — two heavily bleeding stems can still sum to >140 dB SNR. |",
        "| **Mono Fold-Down Loss (Orig / Render / Diff)** | How much energy is lost in mono playback (`L+R`) and whether spatial processing adds extra comb filtering beyond the original mix. | Stereo spaciousness, externalization, or headphone localization accuracy. |",
        "| **IACC (±1 ms)** | Objective interaural decorrelation (width): `1.0` = identical L/R (mono), lower values = wider/more decorrelated. | Whether that width sounds *natural*, or keeps lead vocals and bass properly anchored. |",
        "| **Processing Time & RTF** | Offline render speed on this machine (`RTF < 1.0` means faster than real time). | Audio quality, live browser playback latency, or webcam head-tracking latency. |",
        "",
    ]
    return "\n".join(lines)


def _resample_to_sr(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if int(src_sr) == int(dst_sr):
        return audio
    factor = gcd(int(src_sr), int(dst_sr))
    return resample_poly(audio, int(dst_sr) // factor, int(src_sr) // factor, axis=0)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate a simple objective Auralix QA report.")
    parser.add_argument("audio", type=Path, help="Original input audio file.")
    parser.add_argument("--scene", type=Path, required=True, help="Scene JSON to render.")
    parser.add_argument("--stems-dir", type=Path, default=None, help="Directory of separated stem WAVs.")
    parser.add_argument("--out", type=Path, default=None, help="Optional output Markdown report path.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional output JSON report path.")
    args = parser.parse_args(argv)

    cfg = load_config()
    orig_raw, orig_sr = sf.read(str(args.audio), dtype="float64", always_2d=True)
    scene = AuralixScene.model_validate_json(args.scene.read_text(encoding="utf-8"))

    sources: dict[str, np.ndarray] = {}
    target_sr = int(orig_sr)
    if args.stems_dir is not None and args.stems_dir.is_dir():
        raw_stems: list[tuple[str, np.ndarray, int]] = []
        for obj in scene.active_objects():
            wav = args.stems_dir / f"{obj.id}.wav"
            if wav.is_file():
                s_data, s_sr = sf.read(str(wav), dtype="float64", always_2d=True)
                raw_stems.append((obj.id, s_data, int(s_sr)))
        if raw_stems:
            target_sr = raw_stems[0][2]
            for obj_id, s_data, s_sr in raw_stems:
                sources[obj_id] = _resample_to_sr(s_data, s_sr, target_sr)

    orig = _resample_to_sr(orig_raw, int(orig_sr), target_sr)
    sr = target_sr
    if not sources:
        for obj in scene.active_objects():
            sources[obj.id] = orig

    orig_slice = orig[: max(len(v) for v in sources.values())] if sources else orig
    hrtf = None
    if scene.output_tuning.preset != "speakers":
        hrtf = load_hrtf(
            cfg.default_hrtf_path,
            target_sr=int(sr),
            diffuse_field_eq=cfg.hrtf.diffuse_field_eq,
            high_shelf_db=cfg.hrtf.high_shelf_db,
        )

    render_cfg = RendererConfig(
        sample_rate=int(sr),
        interpolation=cfg.hrtf.interpolation,
        idw_neighbors=cfg.hrtf.idw_neighbors,
        lf_bypass_enabled=True,
        lf_crossover_hz=cfg.audio.lf_crossover_hz,
        air_absorption_enabled=cfg.audio.air_absorption_enabled,
        air_absorption_start_m=cfg.audio.air_absorption_start_m,
        air_absorption_cutoff_near_hz=cfg.audio.air_absorption_cutoff_near_hz,
        air_absorption_cutoff_far_hz=cfg.audio.air_absorption_cutoff_far_hz,
        air_absorption_max_distance_m=cfg.audio.air_absorption_max_distance_m,
        true_peak_limit_dbtp=cfg.audio.true_peak_limit_dbtp,
        headroom_lufs=cfg.audio.headroom_lufs,
        normalize_output=True,
        loudness_match=(scene.loudness_mode == "match"),
    )

    t0 = time.perf_counter()
    rendered = render_scene_for_output(
        scene=scene,
        sources=sources,
        hrtf=hrtf,
        config=render_cfg,
        reference_stereo=orig_slice,
    )
    elapsed_s = time.perf_counter() - t0

    report = build_qa_report(
        original=orig_slice,
        rendered=rendered,
        sample_rate=int(sr),
        audio_name=args.audio.name,
        preset=scene.output_tuning.preset,
        processing_time_s=elapsed_s,
        stems=sources if args.stems_dir is not None else None,
    )
    md = format_qa_markdown(report)
    print(md)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
