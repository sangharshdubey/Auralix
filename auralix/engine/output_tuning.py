"""Unified output tuning renderer: non-HRTF Speakers path + shared master EQ/LUFS chain.

Keeps ``auralix/engine/renderer.py`` (``BinauralRenderer``) completely untouched:
  - ``headphones`` / ``earbuds`` delegate unchanged to ``BinauralRenderer`` with
    ``normalize_output=False`` and ``loudness_match=False`` (preventing double
    limiting or double loudness matching).
  - ``speakers`` skips HRTF completely and runs ``render_stereo_speaker_scene``
    using the exact same stereo width split rule and equal-power stereo panning
    implemented in the browser (``web/src/audio/outputTuning.ts``).
  - Both paths share one single master chain after rendering:
        EQ + Combined Headroom -> Measure LUFS -> Match Trim -> Final Limiter
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Mapping

import numpy as np

from auralix.engine.clarity import measure_lufs, true_peak_linear
from auralix.engine.coords import cartesian_to_spherical
from auralix.engine.detail import apply_detail_processor
from auralix.engine.dialogue import compute_ducking_envelope, enhance_dialogue_track
from auralix.engine.eq_math import apply_parametric_eq
from auralix.engine.filters import (
    apply_air_absorption,
    distance_attenuation_gain,
    normalize_peak,
)
from auralix.engine.hrtf import HrtfDataset
from auralix.engine.renderer import DISTANCE_ZONE_WET, BinauralRenderer, RendererConfig, to_mono
from auralix.engine.room import convolve_room_wet_only
from auralix.engine.scene import AuralixScene
from auralix.engine.true_peak_limiter import limit_true_peak_lookahead

STEREO_WIDTH_THRESHOLD = 0.03


def measure_stereo_width(stereo: np.ndarray) -> float:
    """Mid/Side stereo width ratio in ``[0, 1]`` (matches ``BinauralRenderer`` identically)."""
    arr = np.asarray(stereo, dtype=np.float64)
    if arr.ndim < 2 or arr.shape[1] < 2 or arr.shape[0] == 0:
        return 0.0
    left, right = arr[:, 0], arr[:, 1]
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    mid = (left + right) * inv_sqrt2
    side = (left - right) * inv_sqrt2
    mid_rms = float(np.sqrt(np.mean(mid * mid)))
    side_rms = float(np.sqrt(np.mean(side * side)))
    return float(np.clip(side_rms / (mid_rms + side_rms + 1e-12), 0.0, 1.0))


def compute_stereo_split_angles(
    azimuth_deg: float,
    width: float,
) -> list[tuple[float, float]]:
    """Return ``[(az_deg, gain_weight), ...]`` using the shared HRTF & Speakers split rule.

    - Narrow / mono (``width <= 0.03``): single centered source, weight ``1.0``.
    - Wide stereo (``width > 0.03``): two virtual sources at ``az +/- half_width_deg``
      (``+az`` = listener left ``-X``, ``-az`` = listener right ``+X``), weight ``0.5`` each.
    """
    w = max(0.0, min(1.0, float(width)))
    if w <= STEREO_WIDTH_THRESHOLD:
        return [(float(azimuth_deg), 1.0)]
    half_width_deg = min(38.0, 10.0 + w * 56.0)
    return [
        (float(azimuth_deg) + half_width_deg, 0.5),
        (float(azimuth_deg) - half_width_deg, 0.5),
    ]


def equal_power_pan_gains(azimuth_deg: float) -> tuple[float, float]:
    """Compute equal-power ``(left_gain, right_gain)`` from acoustic azimuth in degrees.

    Convention (matching Web Audio ``StereoPannerNode`` and Auralix coords):
        ``az = +90°`` (``-X`` left)  -> ``pan = -1.0`` -> ``(1.000, 0.000)``
        ``az =   0°`` (``-Z`` front) -> ``pan =  0.0`` -> ``(0.707, 0.707)``
        ``az = -90°`` (``+X`` right) -> ``pan = +1.0`` -> ``(0.000, 1.000)``
    """
    pan = max(-1.0, min(1.0, -math.sin(math.radians(float(azimuth_deg)))))
    theta = (pan + 1.0) * (math.pi * 0.25)
    return (math.cos(theta), math.sin(theta))


def render_stereo_speaker_scene(
    scene: AuralixScene,
    sources: Mapping[str, np.ndarray],
    config: RendererConfig | None = None,
    *,
    reference_stereo: np.ndarray | None = None,
) -> np.ndarray:
    """Render ``scene`` for loudspeakers: **NO HRTF**, equal-power stereo pan + 1/d volume.

    Output is intentionally **unnormalized** so ``render_scene_for_output`` can apply
    the single master chain (EQ + headroom -> LUFS match -> final limiter) once.
    """
    cfg = config or RendererConfig(sample_rate=scene.sample_rate)
    active = scene.active_objects()
    if not active:
        return np.zeros((0, 2), dtype=np.float64)

    speech_track = None
    if scene.dialogue_enhance > 0.01:
        for obj in active:
            if (obj.role or obj.id).lower() == "vocals" and obj.id in sources:
                speech_track = sources[obj.id]
                break

    rendered_tracks: list[np.ndarray] = []
    wet_sends: list[np.ndarray] = []
    max_len = 0

    for obj in active:
        if obj.id not in sources:
            continue
        raw_src = np.asarray(sources[obj.id], dtype=np.float64)
        if raw_src.size == 0:
            continue

        if scene.dialogue_enhance > 0.01 and (obj.role or obj.id).lower() == "vocals":
            raw_src = enhance_dialogue_track(raw_src, cfg.sample_rate, scene.dialogue_enhance)

        if obj.kind == "bed":
            arr2d = raw_src if raw_src.ndim == 2 else np.stack([raw_src, raw_src], axis=1)
            track = arr2d[:, :2] * float(obj.gain) * 0.65
        else:
            sph = cartesian_to_spherical(obj.position.x, obj.position.y, obj.position.z)
            dist = max(sph.distance_m, cfg.min_distance_m)
            atten = distance_attenuation_gain(
                distance_m=dist,
                reference_distance_m=cfg.reference_distance_m,
                min_distance_m=cfg.min_distance_m,
            )
            total_gain = float(obj.gain) * atten

            is_stereo = raw_src.ndim == 2 and raw_src.shape[1] >= 2
            width = measure_stereo_width(raw_src[:, :2]) if is_stereo else 0.0

            def _prep_air(ch: np.ndarray) -> np.ndarray:
                if not cfg.air_absorption_enabled:
                    return ch
                return apply_air_absorption(
                    signal=ch,
                    sample_rate=cfg.sample_rate,
                    distance_m=dist,
                    reference_distance_m=cfg.air_absorption_start_m,
                    max_distance_m=cfg.air_absorption_max_distance_m,
                    cutoff_near_hz=cfg.air_absorption_cutoff_near_hz,
                    cutoff_far_hz=cfg.air_absorption_cutoff_far_hz,
                )

            if cfg.preserve_stereo and is_stereo and width > STEREO_WIDTH_THRESHOLD:
                (az_l, w_l), (az_r, w_r) = compute_stereo_split_angles(sph.azimuth_deg, width)
                ch_l = _prep_air(raw_src[:, 0])
                ch_r = _prep_air(raw_src[:, 1])
                gl_l, gr_l = equal_power_pan_gains(az_l)
                gl_r, gr_r = equal_power_pan_gains(az_r)
                gain_l = total_gain * w_l
                gain_r = total_gain * w_r
                out_l = ch_l * (gl_l * gain_l) + ch_r * (gl_r * gain_r)
                out_r = ch_l * (gr_l * gain_l) + ch_r * (gr_r * gain_r)
                track = np.stack([out_l, out_r], axis=1)
            else:
                mono = _prep_air(to_mono(raw_src))
                g_l, g_r = equal_power_pan_gains(sph.azimuth_deg)
                track = np.stack([mono * (g_l * total_gain), mono * (g_r * total_gain)], axis=1)

        if obj.divergence > 0.01 and obj.kind != "bed":
            div = float(np.clip(obj.divergence, 0.0, 1.0))
            arr2d = raw_src if raw_src.ndim == 2 else np.stack([raw_src, raw_src], axis=1)
            n_div = min(len(track), len(arr2d))
            track = track * math.sqrt(1.0 - 0.35 * div)
            track[:n_div] += arr2d[:n_div, :2] * (float(obj.gain) * 0.25 * div)

        if speech_track is not None and (obj.role or obj.id).lower() != "vocals":
            env = compute_ducking_envelope(
                speech_track, len(track), cfg.sample_rate, scene.dialogue_enhance
            )
            track = track * env[:, None]

        if len(track) > max_len:
            max_len = len(track)
        rendered_tracks.append(track)

        if scene.room.enabled:
            zone_wet = DISTANCE_ZONE_WET.get(obj.distance_zone, 0.18)
            send_level = zone_wet * (0.4 + 0.6 * float(np.clip(scene.room.wet_mix / 0.22, 0.0, 2.0)))
            if send_level > 0.005:
                wet_sends.append(track * send_level)

    if not rendered_tracks or max_len == 0:
        return np.zeros((0, 2), dtype=np.float64)

    mix = np.zeros((max_len, 2), dtype=np.float64)
    for track in rendered_tracks:
        mix[: len(track), :] += track

    if scene.room.enabled and wet_sends:
        send_bus = np.zeros((max_len, 2), dtype=np.float64)
        for s in wet_sends:
            send_bus[: len(s), :] += s
        wet_tail = convolve_room_wet_only(send_bus, cfg.sample_rate, scene.room)
        if len(wet_tail) > len(mix):
            padded = np.zeros_like(wet_tail)
            padded[: len(mix)] = mix
            mix = padded
        mix[: len(wet_tail)] += wet_tail

    wet = float(np.clip(scene.spatial_amount, 0.0, 1.0))
    if reference_stereo is not None and wet < 0.999:
        ref = np.asarray(reference_stereo, dtype=np.float64)
        if ref.ndim == 1:
            ref = np.stack([ref, ref], axis=1)
        ref_n = min(len(mix), len(ref))
        mix_rms = float(np.sqrt(np.mean(mix[:ref_n] ** 2))) + 1e-12
        ref_rms = float(np.sqrt(np.mean(ref[:ref_n] ** 2))) + 1e-12
        mix_aligned = mix.copy()
        mix_aligned[:ref_n] *= ref_rms / mix_rms
        blended = np.zeros_like(mix_aligned)
        blended[:ref_n] = (1.0 - wet) * ref[:ref_n] + wet * mix_aligned[:ref_n]
        if len(mix_aligned) > ref_n:
            blended[ref_n:] = wet * mix_aligned[ref_n:]
        mix = blended

    return mix


def render_scene_for_output(
    scene: AuralixScene,
    sources: Mapping[str, np.ndarray],
    hrtf: HrtfDataset | None = None,
    config: RendererConfig | None = None,
    *,
    reference_stereo: np.ndarray | None = None,
    include_eq: bool | None = None,
) -> np.ndarray:
    """Render ``scene`` using the selected output path + single unified master chain.

    Order (zero double limiting / zero double loudness matching):
        1. Spatial branch (unnormalized):
           - ``speakers`` -> ``render_stereo_speaker_scene`` (no HRTF needed)
           - ``headphones`` / ``earbuds`` -> unchanged ``BinauralRenderer``
        2. Output EQ + combined-response headroom (when enabled and not bypassed)
        3. Measure post-EQ LUFS and apply match/headroom trim (when enabled)
        4. Final true-peak limiter (``-1.0 dBTP``) or peak normalization
    """
    cfg = config or RendererConfig(sample_rate=scene.sample_rate)
    tuning = scene.output_tuning

    # Step 1: Unnormalized branch render (BinauralRenderer stays untouched)
    from auralix.engine.dynamic_renderer import (
        render_scene_dynamic,
        render_stereo_speaker_scene_dynamic,
        scene_has_dynamic_motion,
    )

    is_dynamic = scene_has_dynamic_motion(scene)

    if tuning.preset == "speakers":
        if is_dynamic:
            mix = render_stereo_speaker_scene_dynamic(
                scene=scene,
                sources=sources,
                config=cfg,
                reference_stereo=reference_stereo,
            )
        else:
            mix = render_stereo_speaker_scene(
                scene=scene,
                sources=sources,
                config=cfg,
                reference_stereo=reference_stereo,
            )
    else:
        if hrtf is None:
            raise ValueError(
                f"HRTF dataset is required for output preset '{tuning.preset}'. "
                "Select 'speakers' to render without HRTF."
            )
        unnorm_cfg = replace(cfg, normalize_output=False, loudness_match=False)
        if is_dynamic:
            mix = render_scene_dynamic(
                scene=scene,
                sources=sources,
                hrtf=hrtf,
                config=unnorm_cfg,
                reference_stereo=reference_stereo,
            )
        else:
            renderer = BinauralRenderer(hrtf=hrtf, config=unnorm_cfg)
            mix = renderer.render_scene(
                scene=scene,
                sources=sources,
                reference_stereo=reference_stereo,
            )

    if mix.size == 0:
        return mix

    # Step 2: Gentle 3-band Detail recovery (NO separate loudness matcher inside Detail;
    # single fixed loudness-match stage runs once below for the entire chain).
    det = scene.detail
    if det.enabled and det.amount > 0.0:
        mix, _lift_db = apply_detail_processor(
            mix,
            cfg.sample_rate,
            amount=det.amount,
            enabled=det.enabled,
            gate_threshold_db=det.gate_threshold_db,
            side_boost_enabled=det.side_boost_enabled,
        )

    # Step 3: Parametric EQ + non-stacking AutoEq/combined-peak headroom
    use_eq = tuning.include_eq_in_export if include_eq is None else bool(include_eq)
    apply_eq = use_eq and not tuning.eq_bypass
    if apply_eq:
        preamp = tuning.autoeq_preamp_db if tuning.is_autoeq else None
        mix, _headroom_db = apply_parametric_eq(
            mix,
            cfg.sample_rate,
            tuning.bands,
            bypass=False,
            autoeq_preamp_db=preamp,
        )

    # Step 3 & 4: Post-EQ LUFS measurement, trim, and SINGLE final limiter/normalizer
    if not cfg.normalize_output:
        return mix

    # Safe peak-cap helper: never push a hot master harder into the -1 dBTP limiter.
    def _cap_gain_to_ceiling(arr: np.ndarray, requested_db: float) -> float:
        ceiling_lin = 10.0 ** (float(cfg.true_peak_limit_dbtp) / 20.0)
        cur_tp_lin = true_peak_linear(arr, oversample=8)
        if cur_tp_lin <= 1e-12:
            return requested_db
        max_no_limit_db = 20.0 * math.log10(ceiling_lin / cur_tp_lin)
        return min(requested_db, max_no_limit_db)

    if scene.loudness_mode == "headroom":
        cur_lufs = measure_lufs(mix, cfg.sample_rate)
        if cur_lufs > -65.0:
            delta_db = max(-24.0, min(18.0, float(cfg.headroom_lufs) - cur_lufs))
            safe_db = _cap_gain_to_ceiling(mix, delta_db)
            mix = mix * (10.0 ** (safe_db / 20.0))
        limited, _gr_db = limit_true_peak_lookahead(
            mix,
            sample_rate=cfg.sample_rate,
            ceiling_dbtp=cfg.true_peak_limit_dbtp,
        )
        return limited

    if cfg.loudness_match and reference_stereo is not None:
        ref = np.asarray(reference_stereo, dtype=np.float64)
        if ref.ndim == 1:
            ref = np.stack([ref, ref], axis=1)
        ref_lufs = measure_lufs(ref, cfg.sample_rate)
        cur_lufs = measure_lufs(mix, cfg.sample_rate)
        if cur_lufs > -65.0 and ref_lufs > -65.0:
            delta_db = max(-24.0, min(24.0, ref_lufs - cur_lufs))
            # Never push a hot render into the limiter; A/B and QA lower the Original instead.
            safe_db = _cap_gain_to_ceiling(mix, delta_db)
            mix = mix * (10.0 ** (safe_db / 20.0))
        limited, _gr_db = limit_true_peak_lookahead(
            mix,
            sample_rate=cfg.sample_rate,
            ceiling_dbtp=cfg.true_peak_limit_dbtp,
        )
        return limited

    if cfg.loudness_match:
        safe_db = _cap_gain_to_ceiling(mix, 0.0)
        if safe_db < 0.0:
            mix = mix * (10.0 ** (safe_db / 20.0))
        limited, _gr_db = limit_true_peak_lookahead(
            mix,
            sample_rate=cfg.sample_rate,
            ceiling_dbtp=cfg.true_peak_limit_dbtp,
        )
        return limited

    return normalize_peak(mix, target_peak=cfg.target_peak)
