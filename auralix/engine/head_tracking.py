"""Head-tracking rotation math and One Euro smoothing filter for Auralix.

When the listener turns their head, every sound source in world space must
rotate in the *opposite* direction relative to the listener's ears so sounds
remain anchored in the room.

Convention (matching ``auralix.engine.coords``):
    - Listener looks along -Z, left is -X, right is +X, up is +Y.
    - +yaw   = turn head LEFT   (counter-clockwise viewed from above)
    - +pitch = tilt head UP     (nose moves toward +Y)
    - +roll  = tilt head RIGHT  (right ear moves toward -Y)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HeadPose:
    """Euler head orientation angles in degrees."""

    yaw_deg: float = 0.0
    pitch_deg: float = 0.0
    roll_deg: float = 0.0


def rotation_matrix_head(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Build the 3x3 head orientation matrix R_head (yaw -> pitch -> roll)."""
    y = math.radians(yaw_deg)
    p = math.radians(pitch_deg)
    r = math.radians(roll_deg)

    cy, sy = math.cos(y), math.sin(y)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(r), math.sin(r)

    # Yaw around +Y (right-handed: +yaw turns -Z toward -X, i.e., left)
    ry = np.array(
        [
            [cy, 0.0, sy],
            [0.0, 1.0, 0.0],
            [-sy, 0.0, cy],
        ],
        dtype=np.float64,
    )
    # Pitch around +X (+pitch lifts -Z toward +Y)
    rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cp, -sp],
            [0.0, sp, cp],
        ],
        dtype=np.float64,
    )
    # Roll around +Z (+roll tilts right ear +X downward)
    rz = np.array(
        [
            [cr, -sr, 0.0],
            [sr, cr, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return ry @ rx @ rz


def rotate_soundfield_inverse(
    pos: tuple[float, float, float] | np.ndarray,
    pose: HeadPose,
) -> tuple[float, float, float]:
    """Transform a world-space object position into the listener's head frame.

    Math in plain language:
        If the listener's head rotates by R_head, then relative to the ears every
        stationary sound in the room rotates by the inverse matrix:
            R_inv = R_head^T   (because rotation matrices are orthogonal)
            p_listener = R_inv @ p_world
        Example: a vocalist sits straight ahead at (0, 0, -2). If you turn your
        head 90° left (+yaw), the vocalist now appears at (+2, 0, 0) — directly
        at your right ear.
    """
    vec = np.asarray(pos, dtype=np.float64)
    r_inv = rotation_matrix_head(pose.yaw_deg, pose.pitch_deg, pose.roll_deg).T
    out = r_inv @ vec
    return (float(out[0]), float(out[1]), float(out[2]))


def _smoothing_alpha(cutoff_hz: float, dt_s: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff_hz, 1e-6))
    return 1.0 / (1.0 + tau / max(dt_s, 1e-6))


class OneEuroFilter:
    """One Euro adaptive low-pass filter (Casiez et al., CHI 2012).

    Why use it for head tracking?
        A fixed heavy low-pass filter removes webcam jitter but feels laggy when
        you quickly turn your head. The One Euro filter adapts its cutoff
        frequency dynamically based on angular speed:
            cutoff = min_cutoff + beta * |dx/dt|
        When your head is still, cutoff stays low (rock-steady audio image).
        When you turn fast, cutoff rises automatically (snappy response).
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._prev_x: float | None = None
        self._prev_dx: float = 0.0
        self._prev_t: float | None = None

    def reset(self) -> None:
        self._prev_x = None
        self._prev_dx = 0.0
        self._prev_t = None

    def filter(self, value: float, timestamp_s: float) -> float:
        x = float(value)
        if self._prev_x is None or self._prev_t is None:
            self._prev_x = x
            self._prev_dx = 0.0
            self._prev_t = float(timestamp_s)
            return x

        dt = max(1e-4, float(timestamp_s) - self._prev_t)
        raw_dx = (x - self._prev_x) / dt
        alpha_d = _smoothing_alpha(self.d_cutoff, dt)
        dx = alpha_d * raw_dx + (1.0 - alpha_d) * self._prev_dx

        cutoff = self.min_cutoff + self.beta * abs(dx)
        alpha = _smoothing_alpha(cutoff, dt)
        filtered = alpha * x + (1.0 - alpha) * self._prev_x

        self._prev_x = filtered
        self._prev_dx = dx
        self._prev_t = float(timestamp_s)
        return filtered


class HeadPoseSmoother:
    """Three-axis One Euro filter + neutral-front calibration for head tracking."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.04) -> None:
        self._yaw = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._pitch = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._roll = OneEuroFilter(min_cutoff=min_cutoff, beta=beta)
        self._offset = HeadPose()
        self._last_raw = HeadPose()

    def calibrate(self) -> None:
        """Set the most recent raw pose as neutral front (0°, 0°, 0°)."""
        self._offset = self._last_raw
        self._yaw.reset()
        self._pitch.reset()
        self._roll.reset()

    def reset(self) -> None:
        self._offset = HeadPose()
        self._last_raw = HeadPose()
        self._yaw.reset()
        self._pitch.reset()
        self._roll.reset()

    def update(self, raw: HeadPose, timestamp_s: float) -> HeadPose:
        self._last_raw = raw
        yaw = self._yaw.filter(raw.yaw_deg - self._offset.yaw_deg, timestamp_s)
        pitch = self._pitch.filter(raw.pitch_deg - self._offset.pitch_deg, timestamp_s)
        roll = self._roll.filter(raw.roll_deg - self._offset.roll_deg, timestamp_s)
        return HeadPose(yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll)
