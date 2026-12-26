/**
 * 10–16 band RBJ parametric EQ math, combined-response headroom, and AutoEq parser.
 * Mirrors `auralix/engine/eq_math.py` identically for live/offline parity.
 */

import type { EqBand, EqFilterType, OutputPreset, OutputTuningConfig } from '../types/auralix';

export interface BiquadCoeffs {
  b0: number;
  b1: number;
  b2: number;
  a0: number;
  a1: number;
  a2: number;
}

export const DEFAULT_BAND_SPECS: ReadonlyArray<{
  id: string;
  type: EqFilterType;
  freq_hz: number;
  q: number;
}> = [
  { id: 'b1', type: 'lowshelf', freq_hz: 31.25, q: 0.707 },
  { id: 'b2', type: 'peaking', freq_hz: 62.5, q: 1.0 },
  { id: 'b3', type: 'peaking', freq_hz: 125.0, q: 1.0 },
  { id: 'b4', type: 'peaking', freq_hz: 250.0, q: 1.0 },
  { id: 'b5', type: 'peaking', freq_hz: 500.0, q: 1.0 },
  { id: 'b6', type: 'peaking', freq_hz: 1000.0, q: 1.0 },
  { id: 'b7', type: 'peaking', freq_hz: 2000.0, q: 1.0 },
  { id: 'b8', type: 'peaking', freq_hz: 4000.0, q: 1.0 },
  { id: 'b9', type: 'peaking', freq_hz: 8000.0, q: 1.0 },
  { id: 'b10', type: 'highshelf', freq_hz: 16000.0, q: 0.707 },
];

export const OUTPUT_PRESET_LABELS: Record<OutputPreset, string> = {
  headphones: 'Headphones (Flat Reference · Starting Point)',
  earbuds: 'Earbuds (Starting Point)',
  speakers: 'Speakers (Starting Point · Stereo Pan)',
};

export const OUTPUT_PRESET_GAINS_DB: Record<OutputPreset, readonly number[]> = {
  headphones: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
  earbuds: [1.5, 2.0, 1.0, -0.5, -0.5, 0.0, 0.5, 1.5, 1.5, 1.0],
  speakers: [-3.0, -2.0, -1.0, 0.0, 0.0, 0.5, 1.0, 1.0, 0.5, 0.5],
};

export function defaultBandsForPreset(preset: OutputPreset): EqBand[] {
  const gains = OUTPUT_PRESET_GAINS_DB[preset];
  return DEFAULT_BAND_SPECS.map((spec, idx) => ({
    ...spec,
    gain_db: gains[idx],
    enabled: true,
  }));
}

export function defaultTuningForPreset(preset: OutputPreset): OutputTuningConfig {
  return {
    preset,
    profile_name: OUTPUT_PRESET_LABELS[preset],
    is_autoeq: false,
    autoeq_preamp_db: null,
    eq_bypass: false,
    include_eq_in_export: true,
    lufs_match_ab: true,
    bands: defaultBandsForPreset(preset),
  };
}

export const DEFAULT_OUTPUT_TUNING: OutputTuningConfig = defaultTuningForPreset('headphones');

export function isPresetModified(tuning: OutputTuningConfig): boolean {
  if (tuning.is_autoeq) return true;
  const baseline = defaultBandsForPreset(tuning.preset);
  if (tuning.bands.length !== baseline.length) return true;
  return tuning.bands.some((b, i) => {
    const ref = baseline[i];
    return (
      !ref ||
      b.type !== ref.type ||
      b.enabled !== ref.enabled ||
      Math.abs(b.freq_hz - ref.freq_hz) > 0.1 ||
      Math.abs(b.gain_db - ref.gain_db) > 0.01 ||
      Math.abs(b.q - ref.q) > 0.005
    );
  });
}

export function rbjBiquadCoeffs(
  filterType: EqFilterType,
  freqHz: number,
  gainDb: number,
  q: number,
  sampleRate: number
): BiquadCoeffs {
  const sr = sampleRate;
  const fc = Math.max(10.0, Math.min(freqHz, 0.49 * sr));
  const qVal = Math.max(0.1, q);

  if (Math.abs(gainDb) < 1e-6) {
    return { b0: 1, b1: 0, b2: 0, a0: 1, a1: 0, a2: 0 };
  }

  const A = Math.pow(10, gainDb / 40);
  const w0 = (2 * Math.PI * fc) / sr;
  const cosW0 = Math.cos(w0);
  const sinW0 = Math.sin(w0);
  const alpha = sinW0 / (2 * qVal);

  let b0 = 1;
  let b1 = 0;
  let b2 = 0;
  let a0 = 1;
  let a1 = 0;
  let a2 = 0;

  if (filterType === 'peaking') {
    b0 = 1 + alpha * A;
    b1 = -2 * cosW0;
    b2 = 1 - alpha * A;
    a0 = 1 + alpha / A;
    a1 = -2 * cosW0;
    a2 = 1 - alpha / A;
  } else if (filterType === 'lowshelf') {
    const twoSqrtAAlpha = 2 * Math.sqrt(A) * alpha;
    b0 = A * (A + 1 - (A - 1) * cosW0 + twoSqrtAAlpha);
    b1 = 2 * A * (A - 1 - (A + 1) * cosW0);
    b2 = A * (A + 1 - (A - 1) * cosW0 - twoSqrtAAlpha);
    a0 = A + 1 + (A - 1) * cosW0 + twoSqrtAAlpha;
    a1 = -2 * (A - 1 + (A + 1) * cosW0);
    a2 = A + 1 + (A - 1) * cosW0 - twoSqrtAAlpha;
  } else {
    const twoSqrtAAlpha = 2 * Math.sqrt(A) * alpha;
    b0 = A * (A + 1 + (A - 1) * cosW0 + twoSqrtAAlpha);
    b1 = -2 * A * (A - 1 + (A + 1) * cosW0);
    b2 = A * (A + 1 + (A - 1) * cosW0 - twoSqrtAAlpha);
    a0 = A + 1 - (A - 1) * cosW0 + twoSqrtAAlpha;
    a1 = 2 * (A - 1 - (A + 1) * cosW0);
    a2 = A + 1 - (A - 1) * cosW0 - twoSqrtAAlpha;
  }

  const invA0 = 1 / a0;
  return {
    b0: b0 * invA0,
    b1: b1 * invA0,
    b2: b2 * invA0,
    a0: 1,
    a1: a1 * invA0,
    a2: a2 * invA0,
  };
}

export function computeEqResponseDb(
  bands: readonly EqBand[],
  freqsHz: readonly number[],
  sampleRate: number
): number[] {
  const active = bands
    .filter((b) => b.enabled && Math.abs(b.gain_db) >= 1e-6)
    .map((b) => rbjBiquadCoeffs(b.type, b.freq_hz, b.gain_db, b.q, sampleRate));

  return freqsHz.map((f) => {
    const w = (2 * Math.PI * f) / sampleRate;
    const c1 = Math.cos(w);
    const s1 = -Math.sin(w);
    const c2 = Math.cos(2 * w);
    const s2 = -Math.sin(2 * w);

    let mag = 1;
    for (const c of active) {
      const nr = c.b0 + c.b1 * c1 + c.b2 * c2;
      const ni = c.b1 * s1 + c.b2 * s2;
      const dr = 1 + c.a1 * c1 + c.a2 * c2;
      const di = c.a1 * s1 + c.a2 * s2;
      const numMag = Math.hypot(nr, ni);
      const denMag = Math.max(Math.hypot(dr, di), 1e-18);
      mag *= numMag / denMag;
    }
    return 20 * Math.log10(Math.max(mag, 1e-12));
  });
}

export function makeLogFrequencies(numPoints = 512, fMin = 20, fMax = 20000): number[] {
  const out: number[] = [];
  const logMin = Math.log(fMin);
  const logSpan = Math.log(fMax) - logMin;
  for (let i = 0; i < numPoints; i++) {
    out.push(Math.exp(logMin + (i / Math.max(1, numPoints - 1)) * logSpan));
  }
  return out;
}

/**
 * Compute `{ peakDb, headroomDb }` using the combined cascaded response and the
 * non-stacking AutoEq preamp rule: `min(autoTrimDb, min(0, autoeqPreampDb))`.
 */
export function computeEqPeakAndHeadroomDb(
  bands: readonly EqBand[],
  sampleRate: number,
  autoeqPreampDb: number | null = null,
  numPoints = 512
): { peakDb: number; headroomDb: number } {
  const fMax = Math.min(20000, 0.49 * sampleRate);
  const freqs = makeLogFrequencies(Math.max(64, numPoints), 20, Math.max(25, fMax));
  const resp = computeEqResponseDb(bands, freqs, sampleRate);
  let peakDb = -Infinity;
  for (const v of resp) {
    if (v > peakDb) peakDb = v;
  }
  if (!Number.isFinite(peakDb)) peakDb = 0;
  const autoTrimDb = Math.min(0, -peakDb);
  const headroomDb =
    autoeqPreampDb !== null ? Math.min(autoTrimDb, Math.min(0, autoeqPreampDb)) : autoTrimDb;

  return {
    peakDb: Number(peakDb.toFixed(4)),
    headroomDb: Number(headroomDb.toFixed(4)),
  };
}

const PREAMP_RE = /^\s*Preamp:\s*([+-]?\d+(?:\.\d+)?)\s*dB/i;
const FILTER_RE =
  /^\s*Filter\s+\d+:\s*(ON|OFF)\s+(LSC|LS|PK|HSC|HS)\s+Fc\s+(\d+(?:\.\d+)?)\s*Hz\s+Gain\s+([+-]?\d+(?:\.\d+)?)\s*dB(?:\s+Q\s+(\d+(?:\.\d+)?))?/i;

const AUTOEQ_TYPE_MAP: Record<string, EqFilterType> = {
  LSC: 'lowshelf',
  LS: 'lowshelf',
  PK: 'peaking',
  HSC: 'highshelf',
  HS: 'highshelf',
};

export interface ParsedAutoEqProfile {
  bands: EqBand[];
  preampDb: number | null;
  profileName: string;
}

export const STEREO_WIDTH_THRESHOLD = 0.03;

/**
 * Mid/Side stereo width ratio in [0, 1]. Matches Python `output_tuning.py`
 * and `BinauralRenderer` identically.
 */
export function measureStereoWidth(left: Float32Array | number[], right: Float32Array | number[]): number {
  const n = Math.min(left.length, right.length);
  if (n === 0) return 0;
  const invSqrt2 = 1 / Math.SQRT2;
  let midSq = 0;
  let sideSq = 0;
  for (let i = 0; i < n; i++) {
    const m = (left[i] + right[i]) * invSqrt2;
    const s = (left[i] - right[i]) * invSqrt2;
    midSq += m * m;
    sideSq += s * s;
  }
  const midRms = Math.sqrt(midSq / n);
  const sideRms = Math.sqrt(sideSq / n);
  return Math.max(0, Math.min(1, sideRms / (midRms + sideRms + 1e-12)));
}

/**
 * Shared dual-virtual-source split rule for both HRTF and Speakers paths:
 *  - Narrow / mono (width <= 0.03): single centered source, weight 1.0.
 *  - Wide stereo (width > 0.03): L at az + halfW, R at az - halfW, weight 0.5 each.
 */
export function computeStereoSplitAngles(
  azimuthDeg: number,
  width: number
): Array<{ azimuthDeg: number; gainWeight: number }> {
  const w = Math.max(0, Math.min(1, width));
  if (w <= STEREO_WIDTH_THRESHOLD) {
    return [{ azimuthDeg, gainWeight: 1.0 }];
  }
  const halfWidthDeg = Math.min(38.0, 10.0 + w * 56.0);
  return [
    { azimuthDeg: azimuthDeg + halfWidthDeg, gainWeight: 0.5 },
    { azimuthDeg: azimuthDeg - halfWidthDeg, gainWeight: 0.5 },
  ];
}

/**
 * Equal-power stereo pan gain law matching Web Audio `StereoPannerNode` and Python:
 *   az = +90° (-X left)  -> pan = -1 -> [1.0, 0.0]
 *   az =   0° (-Z front) -> pan =  0 -> [0.707, 0.707]
 *   az = -90° (+X right) -> pan = +1 -> [0.0, 1.0]
 */
export function equalPowerPanGains(azimuthDeg: number): [number, number] {
  const pan = Math.max(-1, Math.min(1, -Math.sin((azimuthDeg * Math.PI) / 180)));
  const theta = (pan + 1) * (Math.PI * 0.25);
  return [Math.cos(theta), Math.sin(theta)];
}

export function azimuthToStereoPan(azimuthDeg: number): number {
  return Math.max(-1, Math.min(1, -Math.sin((azimuthDeg * Math.PI) / 180)));
}

export function distanceAttenuationGain(
  distanceM: number,
  referenceDistanceM = 1.0,
  minDistanceM = 0.25
): number {
  return referenceDistanceM / Math.max(distanceM, minDistanceM);
}

export function parseAutoEqTxt(text: string, profileName = ''): ParsedAutoEqProfile {
  if (!text || !text.trim()) {
    throw new Error('AutoEq profile file is empty.');
  }

  let preampDb: number | null = null;
  const bands: EqBand[] = [];

  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;

    const preMatch = PREAMP_RE.exec(line);
    if (preMatch) {
      preampDb = Math.max(-24, Math.min(12, parseFloat(preMatch[1])));
      continue;
    }

    const filtMatch = FILTER_RE.exec(line);
    if (filtMatch) {
      const [, state, rawType, rawFc, rawGain, rawQ] = filtMatch;
      if (state.toUpperCase() !== 'ON') continue;
      const ftype = AUTOEQ_TYPE_MAP[rawType.toUpperCase()];
      const freqHz = Math.max(20, Math.min(20000, parseFloat(rawFc)));
      const gainDb = Math.max(-18, Math.min(18, parseFloat(rawGain)));
      const defaultQ = ftype === 'lowshelf' || ftype === 'highshelf' ? 0.707 : 1.0;
      const qVal = Math.max(0.2, Math.min(10, rawQ !== undefined ? parseFloat(rawQ) : defaultQ));
      if (bands.length < 16) {
        bands.push({
          id: `aeq${bands.length + 1}`,
          type: ftype,
          freq_hz: Number(freqHz.toFixed(2)),
          gain_db: Number(gainDb.toFixed(2)),
          q: Number(qVal.toFixed(3)),
          enabled: true,
        });
      }
    }
  }

  if (bands.length === 0) {
    throw new Error(
      "No valid AutoEq filters found. Expected lines like 'Filter 1: ON PK Fc 100 Hz Gain -2.5 dB Q 1.4'."
    );
  }

  return {
    bands,
    preampDb,
    profileName: profileName.trim() || 'Imported AutoEq Profile',
  };
}
