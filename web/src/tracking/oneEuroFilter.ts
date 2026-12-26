import type { HeadPose } from '../types/auralix';

function smoothingAlpha(cutoffHz: number, dtS: number): number {
  const tau = 1 / (2 * Math.PI * Math.max(cutoffHz, 1e-6));
  return 1 / (1 + tau / Math.max(dtS, 1e-6));
}

/**
 * One Euro adaptive low-pass filter (Casiez et al., CHI 2012).
 * Low cutoff when still removes jitter; high cutoff on fast head turns keeps latency low.
 */
export class OneEuroFilter {
  private prevX: number | null = null;
  private prevDx = 0;
  private prevT: number | null = null;

  constructor(
    private readonly minCutoff = 1.2,
    private readonly beta = 0.04,
    private readonly dCutoff = 1.0
  ) {}

  reset(): void {
    this.prevX = null;
    this.prevDx = 0;
    this.prevT = null;
  }

  filter(value: number, timestampS: number): number {
    if (this.prevX === null || this.prevT === null) {
      this.prevX = value;
      this.prevDx = 0;
      this.prevT = timestampS;
      return value;
    }

    const dt = Math.max(1e-4, timestampS - this.prevT);
    const rawDx = (value - this.prevX) / dt;
    const alphaD = smoothingAlpha(this.dCutoff, dt);
    const dx = alphaD * rawDx + (1 - alphaD) * this.prevDx;

    const cutoff = this.minCutoff + this.beta * Math.abs(dx);
    const alpha = smoothingAlpha(cutoff, dt);
    const filtered = alpha * value + (1 - alpha) * this.prevX;

    this.prevX = filtered;
    this.prevDx = dx;
    this.prevT = timestampS;
    return filtered;
  }
}

/**
 * Three-axis One Euro smoother with "set current pose as front" calibration.
 */
export class HeadPoseSmoother {
  private yawFilter: OneEuroFilter;
  private pitchFilter: OneEuroFilter;
  private rollFilter: OneEuroFilter;
  private offset = { yaw: 0, pitch: 0, roll: 0 };
  private lastRaw = { yaw: 0, pitch: 0, roll: 0 };

  constructor(minCutoff = 1.2, beta = 0.04) {
    this.yawFilter = new OneEuroFilter(minCutoff, beta);
    this.pitchFilter = new OneEuroFilter(minCutoff, beta);
    this.rollFilter = new OneEuroFilter(minCutoff, beta);
  }

  calibrate(): void {
    this.offset = { ...this.lastRaw };
    this.yawFilter.reset();
    this.pitchFilter.reset();
    this.rollFilter.reset();
  }

  reset(): void {
    this.offset = { yaw: 0, pitch: 0, roll: 0 };
    this.lastRaw = { yaw: 0, pitch: 0, roll: 0 };
    this.yawFilter.reset();
    this.pitchFilter.reset();
    this.rollFilter.reset();
  }

  update(raw: { yaw: number; pitch: number; roll: number }, timestampS: number, source: HeadPose['source']): HeadPose {
    this.lastRaw = { ...raw };
    return {
      yaw: this.yawFilter.filter(raw.yaw - this.offset.yaw, timestampS),
      pitch: this.pitchFilter.filter(raw.pitch - this.offset.pitch, timestampS),
      roll: this.rollFilter.filter(raw.roll - this.offset.roll, timestampS),
      source,
    };
  }
}
