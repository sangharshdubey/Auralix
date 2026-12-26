/**
 * Shared 4x oversampled look-ahead true-peak limiter core.
 *
 * Single source of truth imported directly by BOTH:
 *   1. `web/public/worklets/truePeakLimiter.worklet.js` (live audio thread)
 *   2. `web/src/test/limiterLufs.test.ts` (Vitest parity & verification suite)
 *
 * Mirrors `auralix/engine/true_peak_limiter.py` mathematically:
 *   - 32-tap (4 phases x 8 taps) Blackman-windowed sinc 4x polyphase FIR
 *   - 2.0 ms look-ahead delay line (inclusive of the 3-sample FIR center delay)
 *   - Smooth monotonic linear ramp attack across the look-ahead window
 *     (zero overshoot, no step discontinuities)
 *   - Exponential release (default 65 ms)
 */

export const OVERSAMPLE_FACTOR = 4;
export const TAPS_PER_PHASE = 12; // 4 x 12 = 48-tap prototype (ITU-R BS.1770-4 standard)
export const FIR_CENTER_DELAY = 5; // integer delay of phase 0 within 12-tap window

/**
 * Build 4 polyphase 12-tap Blackman-windowed sinc filters, each centered symmetrically
 * around x = 0 and normalized to unity DC gain.
 */
export function buildPolyphaseSincPhases() {
  const phases = [];
  for (let p = 0; p < OVERSAMPLE_FACTOR; p++) {
    const frac = p / OVERSAMPLE_FACTOR;
    const taps = new Float64Array(TAPS_PER_PHASE);
    let sum = 0;
    for (let i = 0; i < TAPS_PER_PHASE; i++) {
      // Sample offset relative to fractional interpolation point (symmetric for p=2)
      const x = i - FIR_CENTER_DELAY - frac;
      let sinc = 1;
      if (Math.abs(x) > 1e-12) {
        const px = Math.PI * x;
        sinc = Math.sin(px) / px;
      }
      // Symmetric Blackman window centered at x = 0 across [-TAPS_PER_PHASE/2, +TAPS_PER_PHASE/2]
      const u = Math.max(0, Math.min(1, 0.5 + x / TAPS_PER_PHASE));
      const win = 0.42 - 0.5 * Math.cos(2 * Math.PI * u) + 0.08 * Math.cos(4 * Math.PI * u);
      taps[i] = sinc * win;
      sum += taps[i];
    }
    const invSum = sum !== 0 ? 1 / sum : 1;
    for (let i = 0; i < TAPS_PER_PHASE; i++) {
      taps[i] *= invSum;
    }
    phases.push(taps);
  }
  return phases;
}

export const TRUE_PEAK_PHASES = buildPolyphaseSincPhases();

export class TruePeakLimiterCore {
  constructor(sampleRate, ceilingDbtp = -1.0, lookaheadMs = 2.0, releaseMs = 65.0) {
    this.sampleRate = sampleRate;
    this.ceilingLinear = Math.pow(10, ceilingDbtp / 20);
    // Tiny -0.05 dB guard band prevents sub-0.05 dB 4x-vs-8x ripple overshoot on harsh HF tones
    this.detectorCeiling = this.ceilingLinear * Math.pow(10, -0.05 / 20);
    this.lookaheadSamples = Math.max(TAPS_PER_PHASE + 1, Math.round((lookaheadMs / 1000) * sampleRate));
    this.aheadWindow = this.lookaheadSamples - FIR_CENTER_DELAY;
    this.releaseCoeff = Math.exp(-1 / Math.max(1, (releaseMs / 1000) * sampleRate));

    this.delayL = new Float64Array(this.lookaheadSamples);
    this.delayR = new Float64Array(this.lookaheadSamples);
    this.reqGain = new Float64Array(this.lookaheadSamples);
    this.reqGain.fill(1.0);

    // Recent 8 raw samples per channel for FIR interpolation (newest at index 7)
    this.histL = new Float64Array(TAPS_PER_PHASE);
    this.histR = new Float64Array(TAPS_PER_PHASE);
    this.histPos = 0;

    this.writePos = 0;
    this.currentGain = 1.0;
    this.minBlockGain = 1.0;
    this.maxBlockTruePeak = 0.0;
    this.pendingHotCount = 0;
  }

  setCeilingDbtp(ceilingDbtp) {
    this.ceilingLinear = Math.pow(10, ceilingDbtp / 20);
    this.detectorCeiling = this.ceilingLinear * Math.pow(10, -0.05 / 20);
  }

  _detectTruePeak(hist) {
    // Center sample (phase 0) lives at offset -FIR_CENTER_DELAY from newest entry
    const hPos = this.histPos;
    const centerIdx = (hPos - 1 - FIR_CENTER_DELAY + TAPS_PER_PHASE * 2) % TAPS_PER_PHASE;
    let peak = Math.abs(hist[centerIdx]);

    for (let p = 1; p < OVERSAMPLE_FACTOR; p++) {
      const taps = TRUE_PEAK_PHASES[p];
      let acc = 0;
      for (let i = 0; i < TAPS_PER_PHASE; i++) {
        // i=0 reads oldest sample (hPos), i=7 reads newest sample (hPos - 1)
        const sIdx = (hPos + i) % TAPS_PER_PHASE;
        acc += taps[TAPS_PER_PHASE - 1 - i] * hist[sIdx];
      }
      const a = Math.abs(acc);
      if (a > peak) peak = a;
    }
    return peak;
  }

  processSample(inL, inR) {
    // 1. Push incoming raw stereo sample into FIR history ring
    this.histL[this.histPos] = inL;
    this.histR[this.histPos] = inR;
    this.histPos = (this.histPos + 1) % TAPS_PER_PHASE;

    // 2. Estimate 4x oversampled true peak aligned with delay slot `w - FIR_CENTER_DELAY`
    const tpL = this._detectTruePeak(this.histL);
    const tpR = this._detectTruePeak(this.histR);
    const tp = tpL > tpR ? tpL : tpR;
    if (tp > this.maxBlockTruePeak) this.maxBlockTruePeak = tp;

    const req = tp > this.detectorCeiling ? this.detectorCeiling / (tp + 1e-18) : 1.0;

    // 3. Store raw sample at writePos; store aligned required gain at detector slot
    const w = this.writePos;
    const detSlot = (w - FIR_CENTER_DELAY + this.lookaheadSamples) % this.lookaheadSamples;
    this.delayL[w] = inL;
    this.delayR[w] = inR;
    this.reqGain[w] = 1.0;
    this.reqGain[detSlot] = req;
    if (req < 1.0) this.pendingHotCount = this.aheadWindow + 1;

    // 4. Read delayed sample exiting the look-ahead buffer (next writePos is oldest slot)
    const outIdx = (w + 1) % this.lookaheadSamples;
    const outL = this.delayL[outIdx];
    const outR = this.delayR[outIdx];
    const gNow = this.reqGain[outIdx];

    // 5. Monotonic linear ramp attack across look-ahead window (zero overshoot)
    let g = this.currentGain;
    let minSlope = 0;

    if (this.pendingHotCount > 0 || g < 0.999999) {
      let hasHotAhead = false;
      for (let d = 1; d <= this.aheadWindow; d++) {
        const idx = (outIdx + d) % this.lookaheadSamples;
        const target = this.reqGain[idx];
        if (target < 1.0) hasHotAhead = true;
        if (target < g) {
          const slope = (target - g) / d;
          if (slope < minSlope) minSlope = slope;
        }
      }
      if (!hasHotAhead && this.pendingHotCount > 0) this.pendingHotCount = 0;
      else if (this.pendingHotCount > 0) this.pendingHotCount--;
    }

    if (minSlope < 0) {
      g = Math.min(gNow, g + minSlope);
    } else {
      g = Math.min(gNow, this.releaseCoeff * g + (1 - this.releaseCoeff));
    }

    this.currentGain = g;
    if (g < this.minBlockGain) this.minBlockGain = g;

    this.writePos = outIdx;
    return [outL * g, outR * g];
  }

  processBlock(inL, inR, outL, outR) {
    const n = inL.length;
    for (let i = 0; i < n; i++) {
      const [yL, yR] = this.processSample(inL[i], inR[i]);
      outL[i] = yL;
      outR[i] = yR;
    }
  }

  consumeTelemetry() {
    const minG = Math.max(this.minBlockGain, 1e-6);
    const grDb = minG >= 0.99999 ? 0 : 20 * Math.log10(minG);
    const tpDb = this.maxBlockTruePeak <= 1e-12 ? -120 : 20 * Math.log10(this.maxBlockTruePeak);
    this.minBlockGain = this.currentGain;
    this.maxBlockTruePeak = 0;
    return { grDb, truePeakDb: tpDb };
  }
}
