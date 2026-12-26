"""Custom block-based FFT binaural renderer for Auralix (with Clarity Pass).

Convolves each audio object with an HRTF impulse response pair (left and right
ear) using overlap-add FFT convolution (``scipy.signal.fftconvolve``).

Clarity Pass upgrades:
  1. Preserves stereo stem width via dual virtual sources placed at
     +/- (half width angle) around the object azimuth (derived from M/S width).
  2. Low-frequency bypass via zero-phase 4th-order Linkwitz-Riley crossover
     (default 150 Hz): bass fundamentals bypass HRTF and sum directly to both ears.
  3. Gentle air-absorption low-pass that only starts beyond 4.0 m.
  4. Optional dry/wet ``spatial_amount`` blend with the original stereo mix.
  5. Optional ITU-R BS.1770 LUFS loudness matching + -1 dBTP true-peak limiter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from scipy.signal import fftconvolve

from auralix.engine.clarity import linkwitz_riley_crossover, match_loudness, measure_lufs, true_peak_limit
from auralix.engine.coords import cartesian_to_spherical, spherical_to_cartesian
from auralix.engine.dialogue import compute_ducking_envelope, enhance_dialogue_track
from auralix.engine.dynamics_auto import generate_chorus_keyframes
from auralix.engine.filters import (
    apply_air_absorption,
    distance_attenuation_gain,
    normalize_peak,
)
from auralix.engine.hrtf import HrtfDataset
from auralix.engine.room import convolve_room_wet_only
from auralix.engine.scene import AudioObject, AuralixScene

# Per-object binaural distance zone wet-send ratios (Off / Near / Mid / Far)
DISTANCE_ZONE_WET: dict[str, float] = {
    "off": 0.0,
    "near": 0.06,
    "mid": 0.18,
    "far": 0.42,
}


@dataclass(frozen=True)
class RendererConfig:
    """Runtime DSP parameters for ``BinauralRenderer``."""

    sample_rate: int = 44100
    block_size: int = 2048
    interpolation: str = "idw"
    idw_neighbors: int = 4
    reference_distance_m: float = 1.0
    min_distance_m: float = 0.25
    # Clarity Pass: low-frequency bypass (Linkwitz-Riley 4th order)
    lf_bypass_enabled: bool = True
    lf_crossover_hz: float = 150.0
    # Clarity Pass: keep stereo stems wide using dual virtual sources
    preserve_stereo: bool = True
    # Air absorption (only acts beyond air_absorption_start_m)
    air_absorption_enabled: bool = True
    air_absorption_start_m: float = 4.0
    air_absorption_cutoff_near_hz: float = 20000.0
    air_absorption_cutoff_far_hz: float = 7500.0
    air_absorption_max_distance_m: float = 18.0
    # Output normalization / true-peak limiting
    target_peak: float = 0.98
    true_peak_limit_dbtp: float = -1.0
    headroom_lufs: float = -18.0
    normalize_output: bool = True
    loudness_match: bool = False


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert mono ``(N,)`` or multi-channel ``(N, C)`` audio to float64 mono."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        return np.mean(arr, axis=1)
    raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")


def _measure_stereo_width(stereo: np.ndarray) -> float:
    """Mid/Side stereo width ratio in [0, 1] (0 = mono, 1 = pure side)."""
    left, right = stereo[:, 0], stereo[:, 1]
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    mid = (left + right) * inv_sqrt2
    side = (left - right) * inv_sqrt2
    mid_rms = float(np.sqrt(np.mean(mid * mid)))
    side_rms = float(np.sqrt(np.mean(side * side)))
    return float(np.clip(side_rms / (mid_rms + side_rms + 1e-12), 0.0, 1.0))


class BinauralRenderer:
    """Block-based overlap-add FFT binaural renderer driven by a SOFA HRTF."""

    def __init__(self, hrtf: HrtfDataset, config: RendererConfig | None = None) -> None:
        self.config = config or RendererConfig(sample_rate=hrtf.sample_rate)
        self.hrtf = hrtf.resample(self.config.sample_rate)

    def _compute_spread_positions(
        self,
        azimuth_deg: float,
        elevation_deg: float,
        distance_m: float,
        size: float,
    ) -> list[tuple[float, float, float]]:
        """Represent object ``size`` (spread) using virtual sub-sources around center."""
        clamped = max(0.0, min(1.0, float(size)))
        if clamped < 0.05:
            return [(azimuth_deg, elevation_deg, 1.0)]

        spread_deg = clamped * 25.0
        center_w = 1.0 / np.sqrt(1.0 + 0.5 * clamped)
        side_w = np.sqrt((1.0 - center_w * center_w) * 0.5)
        return [
            (azimuth_deg + spread_deg, elevation_deg, float(side_w)),
            (azimuth_deg, elevation_deg, float(center_w)),
            (azimuth_deg - spread_deg, elevation_deg, float(side_w)),
        ]

    def _lookup_hrir_at(
        self,
        azimuth_deg: float,
        elevation_deg: float,
        size: float,
        total_gain: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        sub_sources = self._compute_spread_positions(azimuth_deg, elevation_deg, 1.0, size)
        hrir_l = np.zeros(self.hrtf.num_taps, dtype=np.float64)
        hrir_r = np.zeros(self.hrtf.num_taps, dtype=np.float64)
        for az, el, weight in sub_sources:
            sub_l, sub_r = self.hrtf.lookup(
                azimuth_deg=az,
                elevation_deg=el,
                method=self.config.interpolation,
                k=self.config.idw_neighbors,
            )
            hrir_l += weight * sub_l
            hrir_r += weight * sub_r
        return hrir_l * total_gain, hrir_r * total_gain

    def _get_hrir_pair(self, obj: AudioObject) -> tuple[np.ndarray, np.ndarray, float]:
        """Convert object position to spherical coords, look up HRIRs, and compute gain."""
        sph = cartesian_to_spherical(obj.position.x, obj.position.y, obj.position.z)
        dist = max(sph.distance_m, self.config.min_distance_m)
        atten = distance_attenuation_gain(
            distance_m=dist,
            reference_distance_m=self.config.reference_distance_m,
            min_distance_m=self.config.min_distance_m,
        )
        total_gain = float(obj.gain) * atten
        hrir_l, hrir_r = self._lookup_hrir_at(sph.azimuth_deg, sph.elevation_deg, obj.size, total_gain)
        return hrir_l, hrir_r, dist

    def _fft_overlap_add(self, mono: np.ndarray, hrir: np.ndarray) -> np.ndarray:
        """Convolve ``mono`` with ``hrir`` using block-based overlap-add FFT convolution."""
        n_samples = len(mono)
        n_taps = len(hrir)
        if n_samples == 0:
            return np.zeros(0, dtype=np.float64)

        block_size = max(1, int(self.config.block_size))
        out_len = n_samples + n_taps - 1
        out = np.zeros(out_len, dtype=np.float64)

        for start in range(0, n_samples, block_size):
            end = min(start + block_size, n_samples)
            block = mono[start:end]
            conv_block = fftconvolve(block, hrir, mode="full")
            out[start : start + len(conv_block)] += conv_block

        return out

    def _render_channel_binaural(
        self,
        channel: np.ndarray,
        azimuth_deg: float,
        elevation_deg: float,
        distance_m: float,
        size: float,
        total_gain: float,
    ) -> np.ndarray:
        """Binauralize one mono channel (with optional LF bypass + gentle air LPF)."""
        if len(channel) == 0:
            return np.zeros((0, 2), dtype=np.float64)

        sig = channel.astype(np.float64)
        if self.config.air_absorption_enabled:
            sig = apply_air_absorption(
                signal=sig,
                sample_rate=self.config.sample_rate,
                distance_m=distance_m,
                reference_distance_m=self.config.air_absorption_start_m,
                max_distance_m=self.config.air_absorption_max_distance_m,
                cutoff_near_hz=self.config.air_absorption_cutoff_near_hz,
                cutoff_far_hz=self.config.air_absorption_cutoff_far_hz,
            )

        if self.config.lf_bypass_enabled and self.config.lf_crossover_hz > 0.0:
            low, high = linkwitz_riley_crossover(
                sig,
                sample_rate=self.config.sample_rate,
                crossover_hz=self.config.lf_crossover_hz,
            )
            hrir_l, hrir_r = self._lookup_hrir_at(azimuth_deg, elevation_deg, size, total_gain)
            out_l = self._fft_overlap_add(high, hrir_l)
            out_r = self._fft_overlap_add(high, hrir_r)
            # Bypass low-end (< crossover) directly to both ears (tight bass, no HRTF mud)
            n = len(low)
            out_l[:n] += low * total_gain
            out_r[:n] += low * total_gain
            return np.stack([out_l, out_r], axis=1)

        hrir_l, hrir_r = self._lookup_hrir_at(azimuth_deg, elevation_deg, size, total_gain)
        return np.stack(
            [self._fft_overlap_add(sig, hrir_l), self._fft_overlap_add(sig, hrir_r)],
            axis=1,
        )

    def render_object(self, audio: np.ndarray, obj: AudioObject) -> np.ndarray:
        """Render a mono or stereo audio object to binaural stereo ``(N + M - 1, 2)``.

        When ``preserve_stereo`` is True and the input is genuine stereo, the Left
        and Right channels are rendered separately as **two virtual sources** placed
        at ``+/- half_width_deg`` around the object's center azimuth so the natural
        stereo image of the stem is never collapsed to mono.
        """
        arr = np.asarray(audio, dtype=np.float64)
        if arr.size == 0:
            return np.zeros((0, 2), dtype=np.float64)

        sph = cartesian_to_spherical(obj.position.x, obj.position.y, obj.position.z)
        dist = max(sph.distance_m, self.config.min_distance_m)
        atten = distance_attenuation_gain(
            distance_m=dist,
            reference_distance_m=self.config.reference_distance_m,
            min_distance_m=self.config.min_distance_m,
        )
        total_gain = float(obj.gain) * atten

        is_stereo = arr.ndim == 2 and arr.shape[1] >= 2
        if self.config.preserve_stereo and is_stereo:
            stereo = arr[:, :2]
            width = _measure_stereo_width(stereo)
            # If stereo content is genuinely wide, split L/R into two virtual sources
            if width > 0.03:
                # Width angle scales smoothly up to +/- 38° half-angle (76° total span)
                half_width_deg = min(38.0, 10.0 + width * 56.0)
                # Reduce extra HRIR virtual spread slightly to avoid double-smearing
                sub_size = obj.size * 0.45
                ch_gain = total_gain * 0.5
                left_render = self._render_channel_binaural(
                    stereo[:, 0],
                    sph.azimuth_deg + half_width_deg,  # +az is listener LEFT (-X)
                    sph.elevation_deg,
                    dist,
                    sub_size,
                    ch_gain,
                )
                right_render = self._render_channel_binaural(
                    stereo[:, 1],
                    sph.azimuth_deg - half_width_deg,  # -az is listener RIGHT (+X)
                    sph.elevation_deg,
                    dist,
                    sub_size,
                    ch_gain,
                )
                return left_render + right_render

        mono = to_mono(arr)
        return self._render_channel_binaural(
            mono,
            sph.azimuth_deg,
            sph.elevation_deg,
            dist,
            obj.size,
            total_gain,
        )

    def render_scene(
        self,
        scene: AuralixScene,
        sources: Mapping[str, np.ndarray],
        *,
        reference_stereo: np.ndarray | None = None,
    ) -> np.ndarray:
        """Render all active objects in ``scene`` and sum into stereo output.

        Args:
            scene: Scene description (positions, gains, spatial_amount, room, mute/solo).
            sources: Mapping from ``object.id`` -> mono or stereo NumPy waveform array.
            reference_stereo: Optional original stereo mix used for ``scene.spatial_amount``
                              dry/wet blend and ITU-R BS.1770 LUFS loudness matching.
        """
        active = scene.active_objects()
        if not active:
            return np.zeros((0, 2), dtype=np.float64)

        rendered_tracks: list[np.ndarray] = []
        wet_sends: list[np.ndarray] = []
        max_len = 0

        # Precompute optional dialogue sidechain ducking envelope from vocals/speech
        speech_track = None
        if scene.dialogue_enhance > 0.01:
            for obj in active:
                if (obj.role or obj.id).lower() == "vocals" and obj.id in sources:
                    speech_track = sources[obj.id]
                    break

        for obj in active:
            if obj.id not in sources:
                continue
            raw_src = np.asarray(sources[obj.id], dtype=np.float64)

            # Dialogue enhancement on vocals/speech (Film & Podcast modes)
            if scene.dialogue_enhance > 0.01 and (obj.role or obj.id).lower() == "vocals":
                raw_src = enhance_dialogue_track(raw_src, self.config.sample_rate, scene.dialogue_enhance)

            # Optional chorus energy-reactive widening metadata generation
            if scene.dynamic_widening and not obj.keyframes and obj.role in ("strings", "synth", "ambience"):
                kfs = generate_chorus_keyframes(obj, raw_src, self.config.sample_rate)
                if kfs:
                    obj = obj.model_copy(update={"keyframes": kfs})

            # Bed objects (e.g. ambience) stay diffuse with minimal directional collapse
            if obj.kind == "bed":
                arr2d = raw_src if raw_src.ndim == 2 else np.stack([raw_src, raw_src], axis=1)
                track = arr2d[:, :2] * float(obj.gain) * 0.65
            else:
                track = self.render_object(raw_src, obj)

            # Divergence ("glue"): gently bleed a fraction of direct stereo into the diffuse mix
            if obj.divergence > 0.01 and obj.kind != "bed":
                div = float(np.clip(obj.divergence, 0.0, 1.0))
                arr2d = raw_src if raw_src.ndim == 2 else np.stack([raw_src, raw_src], axis=1)
                n_div = min(len(track), len(arr2d))
                track = track * np.sqrt(1.0 - 0.35 * div)
                track[:n_div] += arr2d[:n_div, :2] * (float(obj.gain) * 0.25 * div)

            # Sidechain ducking on non-speech tracks during active dialogue
            if speech_track is not None and (obj.role or obj.id).lower() != "vocals":
                env = compute_ducking_envelope(
                    speech_track, len(track), self.config.sample_rate, scene.dialogue_enhance
                )
                track = track * env[:, None]

            if len(track) > max_len:
                max_len = len(track)
            rendered_tracks.append(track)

            # Per-object distance-zone wet send (Off / Near / Mid / Far)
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

        # Apply room simulation using per-object distance-zone wet bus when enabled.
        # Note: if every active object has distance_zone="off", wet_sends is empty
        # and no room tail is added (respecting explicit per-object "off").
        if scene.room.enabled and wet_sends:
            send_bus = np.zeros((max_len, 2), dtype=np.float64)
            for s in wet_sends:
                send_bus[: len(s), :] += s
            wet_tail = convolve_room_wet_only(send_bus, self.config.sample_rate, scene.room)
            if len(wet_tail) > len(mix):
                padded = np.zeros_like(wet_tail)
                padded[: len(mix)] = mix
                mix = padded
            mix[: len(wet_tail)] += wet_tail

        # Dry/wet spatial_amount blend with original stereo mix (when provided)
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

        # Loudness mode: -18 LUFS headroom spatial master OR match original LUFS for A/B
        if scene.loudness_mode == "headroom" and self.config.normalize_output:
            cur_lufs = measure_lufs(mix, self.config.sample_rate)
            if cur_lufs > -65.0:
                delta_db = max(-24.0, min(18.0, float(self.config.headroom_lufs) - cur_lufs))
                mix = mix * (10.0 ** (delta_db / 20.0))
            return true_peak_limit(
                mix,
                target_dbtp=self.config.true_peak_limit_dbtp,
                sample_rate=self.config.sample_rate,
            )

        if self.config.loudness_match and reference_stereo is not None:
            ref = np.asarray(reference_stereo, dtype=np.float64)
            if ref.ndim == 1:
                ref = np.stack([ref, ref], axis=1)
            return match_loudness(
                mix,
                ref,
                sample_rate=self.config.sample_rate,
                target_dbtp=self.config.true_peak_limit_dbtp,
            )

        if self.config.normalize_output:
            if self.config.loudness_match:
                return true_peak_limit(
                    mix,
                    target_dbtp=self.config.true_peak_limit_dbtp,
                    sample_rate=self.config.sample_rate,
                )
            return normalize_peak(mix, target_peak=self.config.target_peak)

        return mix


def render_scene(
    scene: AuralixScene,
    sources: Mapping[str, np.ndarray],
    hrtf: HrtfDataset,
    config: RendererConfig | None = None,
    *,
    reference_stereo: np.ndarray | None = None,
) -> np.ndarray:
    """Convenience function wrapping ``BinauralRenderer.render_scene``."""
    renderer = BinauralRenderer(hrtf=hrtf, config=config)
    return renderer.render_scene(scene=scene, sources=sources, reference_stereo=reference_stereo)


def place_object_spherical(
    obj: AudioObject, azimuth_deg: float, elevation_deg: float, distance_m: float
) -> AudioObject:
    """Return a copy of ``obj`` moved to the given spherical coordinates."""
    x, y, z = spherical_to_cartesian(azimuth_deg, elevation_deg, distance_m)
    return obj.model_copy(update={"position": {"x": x, "y": y, "z": z}})
