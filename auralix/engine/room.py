"""Room acoustics simulation: early reflections + damped convolution reverb.

Produces a stereo room impulse response (RIR) and applies it to a dry binaural
stereo mix using fast FFT convolution (``scipy.signal.fftconvolve``).

Parameters come from ``RoomConfig``:
    - ``size`` (0..1):    scales room dimensions, reflection delays, and RT60 decay time
    - ``damping`` (0..1): simulates soft wall absorption (higher damping = faster decay
                          and darker high frequencies)
    - ``wet_mix`` (0..1): balance between dry direct sound and wet room ambience
"""

from __future__ import annotations

import numpy as np

from auralix.engine.partitioned_conv import non_uniform_partitioned_convolve
from auralix.engine.scene import RoomConfig

SPEED_OF_SOUND_M_S = 343.0


def synthesize_room_ir(
    sample_rate: int,
    room: RoomConfig,
    seed: int = 1337,
) -> np.ndarray:
    """Generate a stereo room impulse response (shape ``(N, 2)``).

    Math in plain language:
        Real rooms have two audible phases after a direct sound hits your ears:
          1. Early reflections (10–80 ms): discrete bounces off walls, ceiling,
             and floor that give your brain the size of the room.
             We place 6 first-order image-source taps (front, back, left, right,
             ceiling, floor) using travel time ``t = d / c`` (c = 343 m/s),
             slightly offset between left and right ears for natural width.
          2. Late diffuse reverb tail: thousands of overlapping reflections that
             behave like exponentially decaying noise:
                 h_tail[n] = noise[n] * exp(-6.908 * t / RT60)
             (Note: ``-ln(0.001) ≈ 6.908``, the exact definition of RT60: time
             for reverb energy to drop by 60 dB.)
             A one-pole low-pass filter controlled by ``damping`` gently absorbs
             high frequencies as the tail decays, mimicking carpet/curtains/air.
    """
    size = float(np.clip(room.size, 0.0, 1.0))
    damping = float(np.clip(room.damping, 0.0, 1.0))

    # RT60 decay time from ~0.25 s (small booth) to ~2.8 s (concert hall)
    rt60_s = 0.25 + size * 2.55
    # Damping shortens the tail smoothly (heavily damped rooms die faster)
    effective_rt60 = rt60_s * (1.05 - 0.55 * damping)
    ir_len = max(256, int(round(sample_rate * min(effective_rt60, 3.2))))

    ir = np.zeros((ir_len, 2), dtype=np.float64)
    rng = np.random.default_rng(seed=seed)

    # First-order wall distances in meters (scaled by room size)
    room_half = 1.6 + size * 6.4  # half-width from 1.6 m (small) to 8.0 m (hall)
    wall_offsets_m = [
        (2.0 * room_half, 0.42, -0.35),        # left wall (stronger L)
        (2.0 * room_half, -0.35, 0.42),        # right wall (stronger R)
        (2.3 * room_half, 0.30, 0.30),         # front wall
        (2.6 * room_half, 0.24, 0.24),         # rear wall
        (1.8 * room_half, 0.28, 0.26),         # ceiling
        (1.9 * room_half, 0.22, 0.24),         # floor
    ]
    wall_refl = 0.62 - 0.30 * damping
    for idx, (dist_m, gain_l, gain_r) in enumerate(wall_offsets_m):
        # Slight interaural path offset (~1.2 ms) gives stereo spaciousness
        delay_l = int(round((dist_m / SPEED_OF_SOUND_M_S) * sample_rate))
        delay_r = int(round(((dist_m + (0.25 if idx % 2 == 0 else -0.25)) / SPEED_OF_SOUND_M_S) * sample_rate))
        if 1 <= delay_l < ir_len:
            ir[delay_l, 0] += gain_l * wall_refl
        if 1 <= delay_r < ir_len:
            ir[delay_r, 1] += gain_r * wall_refl

    # Late diffuse exponentially decaying tail (starts softly after pre-delay)
    t = np.arange(ir_len, dtype=np.float64) / float(sample_rate)
    decay = np.exp(-6.907755 * t / max(0.08, effective_rt60))
    pre_delay_samples = min(ir_len // 4, int(round(0.012 * sample_rate)))
    env = decay.copy()
    if pre_delay_samples > 0:
        env[:pre_delay_samples] *= np.linspace(0.0, 1.0, pre_delay_samples)

    # One-pole low-pass coefficient (higher damping -> lower alpha -> darker tail)
    lp_alpha = 0.14 + (1.0 - damping) * 0.70

    for ch in range(2):
        noise = rng.standard_normal(ir_len)
        filtered = np.empty(ir_len, dtype=np.float64)
        state = 0.0
        for i in range(ir_len):
            state = state + lp_alpha * (noise[i] - state)
            filtered[i] = state
        # Scale tail gently so early reflections & direct sound remain clear
        ir[:, ch] += filtered * env * 0.14

    # Normalize total L2 energy per channel (Parseval unity convolution gain).
    # Note: Using mean-RMS instead of L2 sum scaled the IR by sqrt(N), adding ~+25 dB
    # of unwanted reverb gain on a 1+ second room tail.
    ch_energy = np.sqrt(np.sum(ir * ir, axis=0))
    energy = float(np.mean(ch_energy))
    if energy > 1e-12:
        ir *= 1.0 / energy

    return ir


def apply_room_simulation(
    dry_stereo: np.ndarray,
    sample_rate: int,
    room: RoomConfig,
) -> np.ndarray:
    """Convolve a stereo binaural mix with a synthetic room IR and blend dry/wet.

    When ``room.enabled`` is False or ``room.wet_mix <= 0``, returns ``dry_stereo``
    unchanged.
    """
    if not room.enabled or room.wet_mix <= 0.0 or dry_stereo.size == 0:
        return dry_stereo

    wet_mix = float(np.clip(room.wet_mix, 0.0, 1.0))
    ir = synthesize_room_ir(sample_rate=sample_rate, room=room)

    wet_l = non_uniform_partitioned_convolve(dry_stereo[:, 0], ir[:, 0], base_block=512)
    wet_r = non_uniform_partitioned_convolve(dry_stereo[:, 1], ir[:, 1], base_block=512)
    wet = np.stack([wet_l, wet_r], axis=1)

    # Equal-power-style blend keeping dry direct localization crisp
    dry_gain = float(np.sqrt(1.0 - 0.5 * wet_mix))
    out = np.zeros_like(wet)
    out[: len(dry_stereo), :] = dry_stereo * dry_gain
    out += wet * wet_mix
    return out


def convolve_room_wet_only(
    stereo: np.ndarray,
    sample_rate: int,
    room: RoomConfig,
) -> np.ndarray:
    """Return ONLY the room wet tail (used for per-object distance-zone sends)."""
    if stereo.size == 0:
        return stereo
    ir = synthesize_room_ir(sample_rate=sample_rate, room=room)
    wet_l = non_uniform_partitioned_convolve(stereo[:, 0], ir[:, 0], base_block=512)
    wet_r = non_uniform_partitioned_convolve(stereo[:, 1], ir[:, 1], base_block=512)
    return np.stack([wet_l, wet_r], axis=1)
