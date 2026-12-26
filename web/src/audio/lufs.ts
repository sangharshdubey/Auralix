/**
 * ITU-R BS.1770-4 K-weighted integrated loudness meter (LUFS) in pure TypeScript.
 *
 * Uses the standard two-stage K-weighting biquad cascade adapted to any sample rate:
 *   1. High-shelf pre-filter (+4 dB acoustic head-shadow weighting @ ~1682 Hz)
 *   2. RLB high-pass weighting filter (~38.1 Hz)
 * Followed by overlapping 400 ms gating blocks (75% overlap / 100 ms step):
 *   - Absolute gate: -70.0 LUFS
 *   - Relative gate: ungated_mean - 10.0 LU
 */

interface Biquad {
  b0: number;
  b1: number;
  b2: number;
  a1: number;
  a2: number;
}

function designKWeightingFilters(sampleRate: number): [Biquad, Biquad] {
  // Stage 1: ITU-R BS.1770-4 high-shelf pre-filter
  const f0Shelf = 1681.974450955533;
  const gDb = 3.999843853973347;
  const qShelf = 0.7071752369554196;
  const kShelf = Math.tan((Math.PI * f0Shelf) / sampleRate);
  const vH = Math.pow(10, gDb / 20);
  const vB = Math.pow(vH, 0.4996667741545416);
  const a0S = 1 + kShelf / qShelf + kShelf * kShelf;
  const shelf: Biquad = {
    b0: (vH + (vB * kShelf) / qShelf + kShelf * kShelf) / a0S,
    b1: (2 * (kShelf * kShelf - vH)) / a0S,
    b2: (vH - (vB * kShelf) / qShelf + kShelf * kShelf) / a0S,
    a1: (2 * (kShelf * kShelf - 1)) / a0S,
    a2: (1 - kShelf / qShelf + kShelf * kShelf) / a0S,
  };

  // Stage 2: ITU-R BS.1770-4 RLB high-pass weighting filter
  const f0Hp = 38.13547087602444;
  const qHp = 0.5003270373238773;
  const kHp = Math.tan((Math.PI * f0Hp) / sampleRate);
  const a0H = 1 + kHp / qHp + kHp * kHp;
  const hp: Biquad = {
    b0: 1 / a0H,
    b1: -2 / a0H,
    b2: 1 / a0H,
    a1: (2 * (kHp * kHp - 1)) / a0H,
    a2: (1 - kHp / qHp + kHp * kHp) / a0H,
  };

  return [shelf, hp];
}

function applyBiquad(x: Float32Array | Float64Array | number[], filt: Biquad): Float64Array {
  const n = x.length;
  const y = new Float64Array(n);
  let x1 = 0;
  let x2 = 0;
  let y1 = 0;
  let y2 = 0;
  for (let i = 0; i < n; i++) {
    const x0 = x[i];
    const y0 = filt.b0 * x0 + filt.b1 * x1 + filt.b2 * x2 - filt.a1 * y1 - filt.a2 * y2;
    y[i] = y0;
    x2 = x1;
    x1 = x0;
    y2 = y1;
    y1 = y0;
  }
  return y;
}

/**
 * Measure integrated loudness in LUFS for mono or stereo audio arrays.
 */
export function measureIntegratedLufs(
  channels: ReadonlyArray<Float32Array | Float64Array | number[]>,
  sampleRate: number
): number {
  if (channels.length === 0 || channels[0].length === 0) return -70.0;
  const nSamples = channels[0].length;

  // Match Python `measure_lufs` short-clip RMS fallback (< 450 ms)
  if (nSamples < Math.floor(0.45 * sampleRate)) {
    let sumSq = 0;
    let total = 0;
    for (const ch of channels) {
      for (let i = 0; i < ch.length; i++) {
        sumSq += ch[i] * ch[i];
      }
      total += ch.length;
    }
    const rms = total > 0 ? Math.sqrt(sumSq / total) : 0;
    return rms <= 1e-12 ? -70.0 : 20 * Math.log10(rms);
  }

  const [shelf, hp] = designKWeightingFilters(sampleRate);
  const weighted = channels.map((ch) => applyBiquad(applyBiquad(ch, shelf), hp));

  const blockSize = Math.round(0.4 * sampleRate);
  const stepSize = Math.round(0.1 * sampleRate);
  if (nSamples < blockSize) return -70.0;

  // Prefix sum of squared K-weighted energy summed across channels (channel weight 1.0 for L/R)
  const prefix = new Float64Array(nSamples + 1);
  for (let i = 0; i < nSamples; i++) {
    let e = 0;
    for (let c = 0; c < weighted.length; c++) {
      const v = weighted[c][i];
      e += v * v;
    }
    prefix[i + 1] = prefix[i] + e;
  }

  const blockPowers: number[] = [];
  for (let start = 0; start + blockSize <= nSamples; start += stepSize) {
    const meanSq = (prefix[start + blockSize] - prefix[start]) / blockSize;
    blockPowers.push(meanSq);
  }

  if (blockPowers.length === 0) return -70.0;

  // Absolute gate at -70.0 LUFS
  const absGatePow = Math.pow(10, (-70.0 + 0.691) / 10);
  const absPassed = blockPowers.filter((p) => p > absGatePow);
  if (absPassed.length === 0) return -70.0;

  const ungatedMean = absPassed.reduce((a, b) => a + b, 0) / absPassed.length;
  const relGateLufs = -0.691 + 10 * Math.log10(ungatedMean) - 10.0;
  const relGatePow = Math.pow(10, (relGateLufs + 0.691) / 10);

  const finalPassed = absPassed.filter((p) => p > relGatePow);
  if (finalPassed.length === 0) return -70.0;

  const finalMean = finalPassed.reduce((a, b) => a + b, 0) / finalPassed.length;
  const lufs = -0.691 + 10 * Math.log10(finalMean);
  return Number.isFinite(lufs) ? lufs : -70.0;
}
