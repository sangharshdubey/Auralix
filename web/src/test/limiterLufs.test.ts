import { describe, expect, it } from 'vitest';
import parityFixtureJson from '../../../tests/fixtures/limiter_lufs_parity.json';
import { TruePeakLimiterCore } from '../../public/worklets/truePeakLimiterCore.js';
import { measureIntegratedLufs } from '../audio/lufs';

interface LimiterLufsFixture {
  sample_rate: number;
  burst_samples: number;
  limiter: {
    peak_gr_db: number;
  };
  lufs: {
    num_samples: number;
    integrated_lufs: number;
  };
}

/**
 * Independent 8x windowed-sinc true-peak estimator (longer 64-tap prototype)
 * so we never verify the AudioWorklet limiter core using its own 4x filter.
 */
function independent8xTruePeakDbtp(left: Float64Array, right: Float64Array): number {
  const factor = 8;
  const half = 32;
  let maxPk = 0;

  const checkCh = (sig: Float64Array) => {
    const n = sig.length;
    for (let i = 0; i < n; i++) {
      const a = Math.abs(sig[i]);
      if (a > maxPk) maxPk = a;
    }
    // Check dense inter-sample positions across the active region
    for (let i = half; i < n - half; i++) {
      for (let p = 1; p < factor; p++) {
        const frac = p / factor;
        let acc = 0;
        let wsum = 0;
        for (let k = -half + 1; k <= half; k++) {
          const x = k - frac;
          const sinc = Math.abs(x) < 1e-12 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
          const u = (k + half - 1) / (2 * half - 1);
          const win = 0.42 - 0.5 * Math.cos(2 * Math.PI * u) + 0.08 * Math.cos(4 * Math.PI * u);
          const w = sinc * win;
          acc += w * sig[i + k];
          wsum += w;
        }
        const a = Math.abs(wsum !== 0 ? acc / wsum : 0);
        if (a > maxPk) maxPk = a;
      }
    }
  };

  checkCh(left);
  checkCh(right);
  return maxPk <= 1e-12 ? -120 : 20 * Math.log10(maxPk);
}

describe('Output Tuning Phase C — Shared AudioWorklet limiter core & BS.1770-4 LUFS parity', () => {
  it('shared AudioWorklet core matches Python GR within ±0.25 dB and stays <= -0.95 dBTP on independent 8x meter', () => {
    const fixture = parityFixtureJson as unknown as LimiterLufsFixture;
    const sr = fixture.sample_rate;
    const n = fixture.burst_samples;

    const inL = new Float64Array(n);
    const inR = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      const env = t >= 0.05 && t < 0.1 ? 1.6 : 0.25;
      const s = env * (0.65 * Math.sin(2 * Math.PI * 1000 * t) + 0.35 * Math.sin(2 * Math.PI * 3200 * t));
      inL[i] = s;
      inR[i] = s * 0.9;
    }

    const core = new TruePeakLimiterCore(sr, -1.0, 2.0, 65.0);
    const pad = core.lookaheadSamples;
    const outL = new Float64Array(n + pad);
    const outR = new Float64Array(n + pad);
    const zInL = new Float64Array(n + pad);
    const zInR = new Float64Array(n + pad);
    zInL.set(inL, 0);
    zInR.set(inR, 0);

    core.processBlock(zInL, zInR, outL, outR);
    const telemetry = core.consumeTelemetry();

    expect(Math.abs(telemetry.grDb - fixture.limiter.peak_gr_db)).toBeLessThanOrEqual(0.25);

    const indepTp = independent8xTruePeakDbtp(
      outL.subarray(pad, pad + n),
      outR.subarray(pad, pad + n)
    );
    expect(indepTp).toBeLessThanOrEqual(-0.95);
  });

  it('catches inter-sample fs/4 sine peaks with zero overshoot on independent 8x meter', () => {
    const sr = 44100;
    const n = 2048;
    const core = new TruePeakLimiterCore(sr, -1.0, 2.0, 65.0);
    const pad = core.lookaheadSamples;
    const inL = new Float64Array(n + pad);
    const inR = new Float64Array(n + pad);
    for (let i = 0; i < n; i++) {
      const w = 1.15 * Math.sin(0.5 * Math.PI * i + 0.25 * Math.PI);
      inL[i] = w;
      inR[i] = w;
    }
    const outL = new Float64Array(n + pad);
    const outR = new Float64Array(n + pad);
    core.processBlock(inL, inR, outL, outR);

    const indepTp = independent8xTruePeakDbtp(
      outL.subarray(pad, pad + n),
      outR.subarray(pad, pad + n)
    );
    expect(indepTp).toBeLessThanOrEqual(-0.95);
  });

  it('matches Python pyloudnorm ITU-R BS.1770-4 integrated LUFS within ±0.20 LU', () => {
    const fixture = parityFixtureJson as unknown as LimiterLufsFixture;
    const sr = fixture.sample_rate;
    const n = fixture.lufs.num_samples;

    const l = new Float64Array(n);
    const r = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      const s = 0.25 * Math.sin(2 * Math.PI * 440 * t) + 0.18 * Math.sin(2 * Math.PI * 1800 * t);
      l[i] = s;
      r[i] = s * 0.85;
    }

    const gotLufs = measureIntegratedLufs([l, r], sr);
    expect(Math.abs(gotLufs - fixture.lufs.integrated_lufs)).toBeLessThanOrEqual(0.2);
  });
});
