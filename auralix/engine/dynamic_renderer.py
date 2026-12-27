"""Dynamic block-rate keyframe renderer for Auralix (HRTF & non-HRTF Speakers).

Leaves ``auralix/engine/renderer.py`` (``BinauralRenderer``) completely untouched.

Key design guarantees:
  1. **Spherical arc interpolation (``interpolate_object_spherical``):**
     Interpolates ``(azimuth, elevation, distance)`` using shortest angular arc
     and smooth linear distance — matching ITU-R BS.2076-2 (ADM) polar semantics.
     Exact 180-degree opposite moves (e.g. left ``+90°`` -> right ``-90°``)
     prefer the **front arc** (``0°``), so moving sources NEVER pass through
     the listener's head ``(0, 0, 0)``.
  2. **Exact Constant Overlap-Add (COLA) with full convolution tails:**
     Moving HRTF objects use input-windowed overlap-add (``block=2048``,
     ``hop=1024``, periodic Hann window where ``w[n] + w[n + hop] == 1.0``
     everywhere) with full ``scipy.signal.fftconvolve`` tails accumulated into
     an output sized ``N + num_taps - 1``. Static objects match
     ``BinauralRenderer`` to floating-point precision.
  3. **Click-free Speaker panning (NO HRTF):**
     Moving speaker objects linearly ramp equal-power pan gains across
     ``512``-sample sub-blocks with constant-power energy conservation.
"""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np
from scipy.signal import fftconvolve

from auralix.engine.clarity import linkwitz_riley_crossover
from auralix.engine.coords import cartesian_to_spherical, spherical_to_cartesian
from auralix.engine.dialogue import compute_ducking_envelope, enhance_dialogue_track
from auralix.engine.dynamics_auto import generate_chorus_keyframes
from auralix.engine.filters import apply_air_absorption, distance_attenuation_gain
from auralix.engine.hrtf import HrtfDataset
from auralix.engine.renderer import DISTANCE_ZONE_WET, RendererConfig, to_mono
from auralix.engine.room import convolve_room_wet_only
from auralix.engine.scene import AudioObject, AuralixScene

DEFAULT_OLA_BLOCK_SIZE = 2048
DEFAULT_OLA_HOP_SIZE = 1024
DEFAULT_SPEAKER_SUB_BLOCK = 512


def _wrap_azimuth_deg(az_deg: float) -> float:
    return ((float(az_deg) + 180.0) % 360.0) - 180.0


def _shortest_azimuth_delta_deg(az_a: float, az_b: float) -> float:
    """Return shortest signed angle from ``az_a`` to ``az_b`` in ``[-180, 180]``.

    On exact 180-degree opposite moves (e.g. ``+90°`` left -> ``-90°`` right),
    choose the direction whose midpoint lies on the **front hemisphere**
    (``|mid_az| <= 90°``) so objects travel in front of the listener rather
    than arbitrarily behind.
    """
    delta = _wrap_azimuth_deg(az_b - az_a)
    if abs(abs(delta) - 180.0) < 1e-6:
        mid_pos = abs(_wrap_azimuth_deg(az_a + 90.0))
        mid_neg = abs(_wrap_azimuth_deg(az_a - 90.0))
        if mid_neg < mid_pos:
            return -180.0
        return 180.0
    return delta


def interpolate_object_spherical(
    obj: AudioObject,
    time_s: float,
    *,
    min_distance_m: float = 0.0,
) -> tuple[float, float, float]:
    """Return ``(azimuth_deg, elevation_deg, distance_m)`` via spherical arc interpolation.

    - Uses shortest angular arc for azimuth (preferring the front arc on exact
      180° opposite moves; staying behind the listener for rear moves such as
      ``+120° -> -120°``).
    - Linearly interpolates elevation and distance so radii stay smooth and
      never collapse toward the origin ``(0, 0, 0)``.
    - Handles vertical poles (``|el| ≈ 90°``) by keeping the defined azimuth
      from the other keyframe so objects do not spin horizontally overhead.
    """
    if not obj.keyframes:
        s = cartesian_to_spherical(obj.position.x, obj.position.y, obj.position.z)
        return (s.azimuth_deg, s.elevation_deg, max(min_distance_m, s.distance_m))

    kfs = sorted(obj.keyframes, key=lambda k: k.time_s)
    if time_s <= kfs[0].time_s:
        s = cartesian_to_spherical(kfs[0].x, kfs[0].y, kfs[0].z)
        return (s.azimuth_deg, s.elevation_deg, max(min_distance_m, s.distance_m))
    if time_s >= kfs[-1].time_s:
        s = cartesian_to_spherical(kfs[-1].x, kfs[-1].y, kfs[-1].z)
        return (s.azimuth_deg, s.elevation_deg, max(min_distance_m, s.distance_m))

    for i in range(len(kfs) - 1):
        a, b = kfs[i], kfs[i + 1]
        if a.time_s <= time_s <= b.time_s:
            frac = (time_s - a.time_s) / max(1e-9, b.time_s - a.time_s)
            sa = cartesian_to_spherical(a.x, a.y, a.z)
            sb = cartesian_to_spherical(b.x, b.y, b.z)

            horiz_a = math.hypot(a.x, a.z)
            horiz_b = math.hypot(b.x, b.z)
            if horiz_a < 1e-6 and horiz_b >= 1e-6:
                az_a = az_b = sb.azimuth_deg
            elif horiz_b < 1e-6 and horiz_a >= 1e-6:
                az_a = az_b = sa.azimuth_deg
            else:
                az_a, az_b = sa.azimuth_deg, sb.azimuth_deg

            d_az = _shortest_azimuth_delta_deg(az_a, az_b)
            az = _wrap_azimuth_deg(az_a + frac * d_az)
            el = sa.elevation_deg + frac * (sb.elevation_deg - sa.elevation_deg)
            dist = max(min_distance_m, sa.distance_m + frac * (sb.distance_m - sa.distance_m))
            return (az, el, dist)

    s = cartesian_to_spherical(obj.position.x, obj.position.y, obj.position.z)
    return (s.azimuth_deg, s.elevation_deg, max(min_distance_m, s.distance_m))


def interpolate_object_position_arc(obj: AudioObject, time_s: float) -> tuple[float, float, float]:
    """Return ``(x, y, z)`` along the spherical arc (never passing through the head)."""
    az, el, dist = interpolate_object_spherical(obj, time_s)
    return spherical_to_cartesian(az, el, dist)


def scene_has_dynamic_motion(scene: AuralixScene) -> bool:
    """Return True if any active object has >= 2 keyframes or dynamic_widening is enabled."""
    if scene.dynamic_widening:
        return True
    return any(len(obj.keyframes) >= 2 for obj in scene.active_objects())


def _periodic_hann(length: int) -> np.ndarray:
    """Periodic Hann window satisfying exact COLA: w[n] + w[n + length//2] == 1.0."""
    n = np.arange(length, dtype=np.float64)
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * n / float(length)))


def _lookup_spread_hrir(
    hrtf: HrtfDataset,
    cfg: RendererConfig,
    azimuth_deg: float,
    elevation_deg: float,
    size: float,
    total_gain: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Match ``BinauralRenderer._lookup_hrir_at`` exactly without modifying ``renderer.py``."""
    clamped = max(0.0, min(1.0, float(size)))
    if clamped < 0.05:
        sub_sources = [(azimuth_deg, elevation_deg, 1.0)]
    else:
        spread_deg = clamped * 25.0
        center_w = 1.0 / math.sqrt(1.0 + 0.5 * clamped)
        side_w = math.sqrt((1.0 - center_w * center_w) * 0.5)
        sub_sources = [
            (azimuth_deg + spread_deg, elevation_deg, float(side_w)),
            (azimuth_deg, elevation_deg, float(center_w)),
            (azimuth_deg - spread_deg, elevation_deg, float(side_w)),
        ]

    hrir_l = np.zeros(hrtf.num_taps, dtype=np.float64)
    hrir_r = np.zeros(hrtf.num_taps, dtype=np.float64)
    for az, el, weight in sub_sources:
        sub_l, sub_r = hrtf.lookup(
            azimuth_deg=az,
            elevation_deg=el,
            method=cfg.interpolation,
            k=cfg.idw_neighbors,
        )
        hrir_l += weight * sub_l
        hrir_r += weight * sub_r
    return hrir_l * total_gain, hrir_r * total_gain


def _is_distance_constant(obj: AudioObject, tol_m: float = 1e-4) -> bool:
    if len(obj.keyframes) < 2:
        return True
    dists = [math.sqrt(k.x * k.x + k.y * k.y + k.z * k.z) for k in obj.keyframes]
    return (max(dists) - min(dists)) <= tol_m


def _maybe_air_absorb(
    signal: np.ndarray,
    cfg: RendererConfig,
    distance_m: float,
) -> np.ndarray:
    if not cfg.air_absorption_enabled:
        return signal
    return apply_air_absorption(
        signal=signal,
        sample_rate=cfg.sample_rate,
        distance_m=distance_m,
        reference_distance_m=cfg.air_absorption_start_m,
        max_distance_m=cfg.air_absorption_max_distance_m,
        cutoff_near_hz=cfg.air_absorption_cutoff_near_hz,
        cutoff_far_hz=cfg.air_absorption_cutoff_far_hz,
    )


def _convolve_dynamic_channel_hrtf(
    channel: np.ndarray,
    obj: AudioObject,
    hrtf: HrtfDataset,
    cfg: RendererConfig,
    *,
    azimuth_offset_deg: float,
    spread_size: float,
    gain_scale: float,
    block_size: int = DEFAULT_OLA_BLOCK_SIZE,
    hop_size: int = DEFAULT_OLA_HOP_SIZE,
) -> np.ndarray:
    """Render one mono channel through moving HRIRs via exact COLA overlap-add.

    Preserves the full convolution tail (length ``N + num_taps - 1``).
    For static distance, matches ``BinauralRenderer`` exactly when static.
    """
    n = len(channel)
    n_taps = hrtf.num_taps
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)

    dist_is_const = _is_distance_constant(obj)
    if dist_is_const:
        _, _, d0 = interpolate_object_spherical(obj, 0.0, min_distance_m=cfg.min_distance_m)
        sig_in = _maybe_air_absorb(channel, cfg, d0)
    else:
        sig_in = channel

    # Low-frequency bypass runs once zero-phase on the full track (same as BinauralRenderer)
    if cfg.lf_bypass_enabled and cfg.lf_crossover_hz > 0.0:
        low_band, high_band = linkwitz_riley_crossover(sig_in, cfg.sample_rate, cfg.lf_crossover_hz)
    else:
        low_band = np.zeros_like(sig_in)
        high_band = sig_in
    high_in = high_band

    # Exact COLA padding: place signal at offset `hop_size` so edge samples sum to weight 1.0
    if block_size % 2 != 0:
        raise ValueError("block_size must be even for periodic Hann COLA.")
    hop_size = block_size // 2
    n_hops = int(math.ceil((n + hop_size) / float(hop_size)))
    padded_len = max(block_size, n_hops * hop_size + hop_size)
    # Guarantee (padded_len - block_size) is divisible by hop_size
    rem = (padded_len - block_size) % hop_size
    if rem != 0:
        padded_len += hop_size - rem

    x_pad = np.zeros(padded_len, dtype=np.float64)
    x_pad[hop_size : hop_size + n] = high_in

    win = _periodic_hann(block_size)
    out_pad = np.zeros((padded_len + n_taps - 1, 2), dtype=np.float64)
    lf_gain_env = np.zeros(n, dtype=np.float64) if cfg.lf_bypass_enabled else None

    air_pad = 256
    sr_f = float(cfg.sample_rate)

    # Precompute per-block gain & HRIR positions
    block_starts = list(range(0, padded_len - block_size + 1, hop_size))
    for start in block_starts:
        center_sample = start + hop_size - hop_size  # aligns window peak with t_s
        # Window peak sits at x_pad[start + hop_size], which corresponds to original sample `start`
        t_center = max(0.0, min(n / sr_f, start / sr_f))
        az, el, dist = interpolate_object_spherical(obj, t_center, min_distance_m=cfg.min_distance_m)
        atten = distance_attenuation_gain(
            distance_m=dist,
            reference_distance_m=cfg.reference_distance_m,
            min_distance_m=cfg.min_distance_m,
        )
        total_gain = float(obj.gain) * float(gain_scale) * atten

        raw_blk = x_pad[start : start + block_size]
        if not dist_is_const and cfg.air_absorption_enabled:
            # Pad around the block before zero-phase filtering to avoid edge ringing
            p0 = max(0, start - air_pad)
            p1 = min(padded_len, start + block_size + air_pad)
            filt_seg = _maybe_air_absorb(x_pad[p0:p1], cfg, dist)
            off = start - p0
            blk_sig = filt_seg[off : off + block_size]
        else:
            blk_sig = raw_blk

        if not np.any(blk_sig):
            continue

        x_w = blk_sig * win
        hrir_l, hrir_r = _lookup_spread_hrir(
            hrtf, cfg, az + azimuth_offset_deg, el, spread_size, total_gain
        )
        conv_l = fftconvolve(x_w, hrir_l, mode="full")
        conv_r = fftconvolve(x_w, hrir_r, mode="full")
        end_out = start + len(conv_l)
        out_pad[start:end_out, 0] += conv_l
        out_pad[start:end_out, 1] += conv_r

    # Slice exact full-tail output starting at hop_size (sample 0 of original signal)
    out = out_pad[hop_size : hop_size + n + n_taps - 1].copy()

    # Add bypassed low-frequency band (< crossover_hz) with smooth per-sample distance gain
    # Matches BinauralRenderer exactly: full unity gain (1.0 * total_gain) to both ears.
    if lf_gain_env is not None and np.any(low_band):
        if dist_is_const:
            _, _, d0 = interpolate_object_spherical(obj, 0.0, min_distance_m=cfg.min_distance_m)
            atten0 = distance_attenuation_gain(
                distance_m=d0,
                reference_distance_m=cfg.reference_distance_m,
                min_distance_m=cfg.min_distance_m,
            )
            lf_gain_env[:] = float(obj.gain) * float(gain_scale) * atten0
        else:
            # Interpolate LF gain smoothly across blocks (zero steps/clicks)
            step = max(1, hop_size // 2)
            knots_x = list(range(0, n, step))
            if knots_x[-1] != n - 1:
                knots_x.append(n - 1)
            knots_y = []
            for kx in knots_x:
                _, _, dk = interpolate_object_spherical(obj, kx / sr_f, min_distance_m=cfg.min_distance_m)
                ak = distance_attenuation_gain(
                    distance_m=dk,
                    reference_distance_m=cfg.reference_distance_m,
                    min_distance_m=cfg.min_distance_m,
                )
                knots_y.append(float(obj.gain) * float(gain_scale) * ak)
            lf_gain_env = np.interp(np.arange(n, dtype=np.float64), knots_x, knots_y)

        mono_lf = low_band * lf_gain_env
        out[:n, 0] += mono_lf
        out[:n, 1] += mono_lf

    return out


def render_object_dynamic(
    audio: np.ndarray,
    obj: AudioObject,
    hrtf: HrtfDataset,
    cfg: RendererConfig,
    *,
    block_size: int = DEFAULT_OLA_BLOCK_SIZE,
    hop_size: int = DEFAULT_OLA_HOP_SIZE,
) -> np.ndarray:
    """Render one object (mono or stereo) along its spherical keyframe trajectory."""
    from auralix.engine.output_tuning import (
        STEREO_WIDTH_THRESHOLD,
        compute_stereo_split_angles,
        measure_stereo_width,
    )

    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float64)

    is_stereo = arr.ndim == 2 and arr.shape[1] >= 2
    if cfg.preserve_stereo and is_stereo:
        stereo = arr[:, :2]
        width = measure_stereo_width(stereo)
        if width > STEREO_WIDTH_THRESHOLD:
            (az_l, w_l), (az_r, w_r) = compute_stereo_split_angles(0.0, width)
            sub_size = obj.size * 0.45
            left_out = _convolve_dynamic_channel_hrtf(
                stereo[:, 0], obj, hrtf, cfg,
                azimuth_offset_deg=az_l, spread_size=sub_size, gain_scale=w_l,
                block_size=block_size, hop_size=hop_size,
            )
            right_out = _convolve_dynamic_channel_hrtf(
                stereo[:, 1], obj, hrtf, cfg,
                azimuth_offset_deg=az_r, spread_size=sub_size, gain_scale=w_r,
                block_size=block_size, hop_size=hop_size,
            )
            return left_out + right_out

    mono = to_mono(arr)
    return _convolve_dynamic_channel_hrtf(
        mono, obj, hrtf, cfg,
        azimuth_offset_deg=0.0, spread_size=obj.size, gain_scale=1.0,
        block_size=block_size, hop_size=hop_size,
    )


def _render_speaker_object_dynamic(
    audio: np.ndarray,
    obj: AudioObject,
    cfg: RendererConfig,
    *,
    sub_block: int = DEFAULT_SPEAKER_SUB_BLOCK,
) -> np.ndarray:
    """Render one object for loudspeakers (NO HRTF) with ramped equal-power gains."""
    from auralix.engine.output_tuning import (
        STEREO_WIDTH_THRESHOLD,
        compute_stereo_split_angles,
        equal_power_pan_gains,
        measure_stereo_width,
    )

    arr = np.asarray(audio, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)

    sr_f = float(cfg.sample_rate)
    is_stereo = arr.ndim == 2 and arr.shape[1] >= 2
    width = measure_stereo_width(arr[:, :2]) if is_stereo else 0.0
    use_split = bool(cfg.preserve_stereo and is_stereo and width > STEREO_WIDTH_THRESHOLD)
    dist_is_const = _is_distance_constant(obj)

    if dist_is_const:
        _, _, d0 = interpolate_object_spherical(obj, 0.0, min_distance_m=cfg.min_distance_m)
        if use_split:
            src_l = _maybe_air_absorb(arr[:, 0], cfg, d0)
            src_r = _maybe_air_absorb(arr[:, 1], cfg, d0)
        else:
            src_m = _maybe_air_absorb(to_mono(arr), cfg, d0)
    else:
        if use_split:
            src_l = arr[:, 0]
            src_r = arr[:, 1]
        else:
            src_m = to_mono(arr)

    # Precompute smooth block-boundary gain vectors (2x2 matrix for split, 1x2 for mono)
    knots = list(range(0, n, sub_block))
    if knots[-1] != n - 1:
        knots.append(n - 1)
    sample_idx = np.arange(n, dtype=np.float64)

    if use_split:
        (off_l, w_l), (off_r, w_r) = compute_stereo_split_angles(0.0, width)
        gll_k, grl_k, glr_k, grr_k = [], [], [], []
        for k in knots:
            az, _, dist = interpolate_object_spherical(obj, k / sr_f, min_distance_m=cfg.min_distance_m)
            atten = distance_attenuation_gain(dist, cfg.reference_distance_m, cfg.min_distance_m)
            base_l = float(obj.gain) * atten * w_l
            base_r = float(obj.gain) * atten * w_r
            gll, grl = equal_power_pan_gains(az + off_l)
            glr, grr = equal_power_pan_gains(az + off_r)
            gll_k.append(gll * base_l)
            grl_k.append(grl * base_l)
            glr_k.append(glr * base_r)
            grr_k.append(grr * base_r)

        gll_s = np.interp(sample_idx, knots, gll_k)
        grl_s = np.interp(sample_idx, knots, grl_k)
        glr_s = np.interp(sample_idx, knots, glr_k)
        grr_s = np.interp(sample_idx, knots, grr_k)

        if not dist_is_const and cfg.air_absorption_enabled:
            src_l = _apply_dynamic_air(src_l, obj, cfg, sub_block=sub_block * 2)
            src_r = _apply_dynamic_air(src_r, obj, cfg, sub_block=sub_block * 2)

        out_l = src_l * gll_s + src_r * glr_s
        out_r = src_l * grl_s + src_r * grr_s
        return np.stack([out_l, out_r], axis=1)

    gl_k, gr_k = [], []
    for k in knots:
        az, _, dist = interpolate_object_spherical(obj, k / sr_f, min_distance_m=cfg.min_distance_m)
        atten = distance_attenuation_gain(dist, cfg.reference_distance_m, cfg.min_distance_m)
        base = float(obj.gain) * atten
        gl, gr = equal_power_pan_gains(az)
        gl_k.append(gl * base)
        gr_k.append(gr * base)

    gl_s = np.interp(sample_idx, knots, gl_k)
    gr_s = np.interp(sample_idx, knots, gr_k)

    if not dist_is_const and cfg.air_absorption_enabled:
        src_m = _apply_dynamic_air(src_m, obj, cfg, sub_block=sub_block * 2)

    return np.stack([src_m * gl_s, src_m * gr_s], axis=1)


def _apply_dynamic_air(
    signal: np.ndarray,
    obj: AudioObject,
    cfg: RendererConfig,
    *,
    sub_block: int = 1024,
) -> np.ndarray:
    """Apply smooth COLA-windowed air absorption when distance changes over time."""
    n = len(signal)
    if n == 0 or not cfg.air_absorption_enabled:
        return signal
    block = max(256, int(sub_block) * 2)
    hop = block // 2
    n_hops = int(math.ceil((n + hop) / float(hop)))
    padded_len = max(block, n_hops * hop + hop)
    rem = (padded_len - block) % hop
    if rem != 0:
        padded_len += hop - rem
    x_pad = np.zeros(padded_len, dtype=np.float64)
    x_pad[hop : hop + n] = signal
    win = _periodic_hann(block)
    out_pad = np.zeros(padded_len, dtype=np.float64)
    air_pad = 256
    sr_f = float(cfg.sample_rate)
    for start in range(0, padded_len - block + 1, hop):
        t_center = max(0.0, min(n / sr_f, start / sr_f))
        _, _, dist = interpolate_object_spherical(obj, t_center, min_distance_m=cfg.min_distance_m)
        p0 = max(0, start - air_pad)
        p1 = min(padded_len, start + block + air_pad)
        filt = _maybe_air_absorb(x_pad[p0:p1], cfg, dist)
        off = start - p0
        out_pad[start : start + block] += filt[off : off + block] * win
    return out_pad[hop : hop + n]


def _render_scene_impl(
    scene: AuralixScene,
    sources: Mapping[str, np.ndarray],
    hrtf: HrtfDataset | None,
    cfg: RendererConfig,
    *,
    speakers_mode: bool,
    reference_stereo: np.ndarray | None = None,
    block_size: int = DEFAULT_OLA_BLOCK_SIZE,
    hop_size: int = DEFAULT_OLA_HOP_SIZE,
) -> np.ndarray:
    """Shared scene assembly (unnormalized) for dynamic HRTF & dynamic Speakers."""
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

        if scene.dynamic_widening and not obj.keyframes and obj.role in ("strings", "synth", "ambience"):
            kfs = generate_chorus_keyframes(obj, raw_src, cfg.sample_rate)
            if kfs:
                obj = obj.model_copy(update={"keyframes": kfs})

        if obj.kind == "bed":
            arr2d = raw_src if raw_src.ndim == 2 else np.stack([raw_src, raw_src], axis=1)
            track = arr2d[:, :2] * float(obj.gain) * 0.65
        elif speakers_mode:
            track = _render_speaker_object_dynamic(raw_src, obj, cfg)
        else:
            assert hrtf is not None
            track = render_object_dynamic(
                raw_src, obj, hrtf, cfg, block_size=block_size, hop_size=hop_size
            )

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


def render_scene_dynamic(
    scene: AuralixScene,
    sources: Mapping[str, np.ndarray],
    hrtf: HrtfDataset,
    config: RendererConfig | None = None,
    *,
    reference_stereo: np.ndarray | None = None,
    block_size: int = DEFAULT_OLA_BLOCK_SIZE,
    hop_size: int = DEFAULT_OLA_HOP_SIZE,
) -> np.ndarray:
    """Render an HRTF scene with dynamic spherical-arc keyframe motion (unnormalized)."""
    cfg = config or RendererConfig(sample_rate=hrtf.sample_rate)
    rs_hrtf = hrtf.resample(cfg.sample_rate)
    return _render_scene_impl(
        scene, sources, rs_hrtf, cfg,
        speakers_mode=False,
        reference_stereo=reference_stereo,
        block_size=block_size,
        hop_size=hop_size,
    )


def render_stereo_speaker_scene_dynamic(
    scene: AuralixScene,
    sources: Mapping[str, np.ndarray],
    config: RendererConfig | None = None,
    *,
    reference_stereo: np.ndarray | None = None,
) -> np.ndarray:
    """Render a Speakers scene (NO HRTF) with dynamic spherical-arc keyframe motion."""
    cfg = config or RendererConfig(sample_rate=scene.sample_rate)
    return _render_scene_impl(
        scene, sources, None, cfg,
        speakers_mode=True,
        reference_stereo=reference_stereo,
    )
