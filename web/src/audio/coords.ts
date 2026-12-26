import type { SphericalCoords, Vec3 } from '../types/auralix';

/**
 * Matches Python `auralix/engine/coords.py` exactly:
 *   -Z = forward (az   0°, el   0°)
 *   -X = left    (az +90°, el   0°)
 *   +X = right   (az -90°, el   0°)
 *   +Y = up      (         el +90°)
 */
export function cartesianToSpherical(pos: Vec3): SphericalCoords {
  const { x, y, z } = pos;
  const distanceM = Math.sqrt(x * x + y * y + z * z);
  if (distanceM === 0) {
    return { azimuthDeg: 0, elevationDeg: 0, distanceM: 0 };
  }
  const horiz = Math.hypot(x, z);
  let azimuthDeg = 0;
  if (horiz >= 1e-12) {
    azimuthDeg = (Math.atan2(-x, -z) * 180) / Math.PI;
    if (Math.abs(azimuthDeg + 180) < 1e-9) {
      azimuthDeg = 180;
    } else if (azimuthDeg === 0) {
      azimuthDeg = 0;
    }
  }
  let elevationDeg = (Math.atan2(y, horiz) * 180) / Math.PI;
  if (elevationDeg === 0) elevationDeg = 0;
  return { azimuthDeg, elevationDeg, distanceM };
}

export function sphericalToCartesian(
  azimuthDeg: number,
  elevationDeg: number,
  distanceM: number
): Vec3 {
  const az = (azimuthDeg * Math.PI) / 180;
  const el = (elevationDeg * Math.PI) / 180;
  const horiz = distanceM * Math.cos(el);
  return {
    x: Number((-horiz * Math.sin(az)).toFixed(4)),
    y: Number((distanceM * Math.sin(el)).toFixed(4)),
    z: Number((-horiz * Math.cos(az)).toFixed(4)),
  };
}

/**
 * Apply the inverse of the listener's head rotation to a world-space vector.
 * Rotating the soundfield opposite to head motion keeps objects anchored in space.
 * Angles are in degrees: +yaw = turn left, +pitch = look up, +roll = tilt right.
 */
export function rotateInverseHeadPose(
  pos: Vec3,
  yawDeg: number,
  pitchDeg: number,
  rollDeg: number
): Vec3 {
  const yaw = (-yawDeg * Math.PI) / 180;
  const pitch = (-pitchDeg * Math.PI) / 180;
  const roll = (-rollDeg * Math.PI) / 180;

  // 1. Inverse yaw around +Y
  const cy = Math.cos(yaw);
  const sy = Math.sin(yaw);
  const x1 = pos.x * cy + pos.z * sy;
  const y1 = pos.y;
  const z1 = -pos.x * sy + pos.z * cy;

  // 2. Inverse pitch around +X
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const x2 = x1;
  const y2 = y1 * cp - z1 * sp;
  const z2 = y1 * sp + z1 * cp;

  // 3. Inverse roll around +Z
  const cr = Math.cos(roll);
  const sr = Math.sin(roll);
  return {
    x: x2 * cr - y2 * sr,
    y: x2 * sr + y2 * cr,
    z: z2,
  };
}

export function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

export function formatTime(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '0:00';
  const total = Math.floor(seconds);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${s.toString().padStart(2, '0')}`;
}
