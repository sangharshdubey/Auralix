import { describe, expect, it } from 'vitest';
import parityFixtureJson from '../../../tests/fixtures/eq_parity.json';
import stereoPanFixtureJson from '../../../tests/fixtures/stereo_pan_parity.json';
import {
  computeEqPeakAndHeadroomDb,
  computeEqResponseDb,
  computeStereoSplitAngles,
  defaultTuningForPreset,
  equalPowerPanGains,
  isPresetModified,
  OUTPUT_PRESET_LABELS,
  parseAutoEqTxt,
} from '../audio/outputTuning';
import type { EqBand } from '../types/auralix';

interface ParityCase {
  name: string;
  bands: EqBand[];
  autoeq_preamp_db: number | null;
  response_db: number[];
  peak_db: number;
  headroom_db: number;
}

interface ParityFixture {
  sample_rate: number;
  freqs_hz: number[];
  cases: ParityCase[];
}

const SAMPLE_AUTOEQ = `Preamp: -6.2 dB
Filter 1: ON LSC Fc 105 Hz Gain 5.5 dB Q 0.70
Filter 2: ON PK Fc 220 Hz Gain -2.4 dB Q 1.20
Filter 3: OFF PK Fc 1000 Hz Gain 12.0 dB Q 1.00
Filter 4: ON PK Fc 3500 Hz Gain 3.2 dB Q 2.10
Filter 5: ON HSC Fc 10000 Hz Gain -1.5 dB Q 0.70
`;

describe('Output Tuning Phase A — EQ math & AutoEq parity', () => {
  it('matches Python RBJ response and combined-peak headroom within ±0.05 dB', () => {
    const fixture = parityFixtureJson as unknown as ParityFixture;

    for (const c of fixture.cases) {
      const resp = computeEqResponseDb(c.bands, fixture.freqs_hz, fixture.sample_rate);
      expect(resp.length).toBe(c.response_db.length);
      for (let i = 0; i < resp.length; i++) {
        expect(Math.abs(resp[i] - c.response_db[i])).toBeLessThanOrEqual(0.05);
      }

      const { peakDb, headroomDb } = computeEqPeakAndHeadroomDb(
        c.bands,
        fixture.sample_rate,
        c.autoeq_preamp_db
      );
      expect(Math.abs(peakDb - c.peak_db)).toBeLessThanOrEqual(0.05);
      expect(Math.abs(headroomDb - c.headroom_db)).toBeLessThanOrEqual(0.05);
    }
  });

  it('uses honest Starting Point labels and tracks preset modification', () => {
    for (const preset of ['headphones', 'earbuds', 'speakers'] as const) {
      const tuning = defaultTuningForPreset(preset);
      expect(tuning.bands.length).toBe(10);
      expect(OUTPUT_PRESET_LABELS[preset]).toMatch(/Starting Point/i);
      expect(isPresetModified(tuning)).toBe(false);

      const edited = {
        ...tuning,
        bands: tuning.bands.map((b, i) => (i === 0 ? { ...b, gain_db: b.gain_db + 1.5 } : b)),
      };
      expect(isPresetModified(edited)).toBe(true);
    }
  });

  it('parses AutoEq profiles without double-attenuating preamp and rejects bad input', () => {
    const parsed = parseAutoEqTxt(SAMPLE_AUTOEQ, 'HD 650');
    expect(parsed.bands.length).toBe(4);
    expect(parsed.preampDb).toBeCloseTo(-6.2, 4);
    expect(parsed.profileName).toBe('HD 650');

    const { peakDb, headroomDb } = computeEqPeakAndHeadroomDb(
      parsed.bands,
      44100,
      parsed.preampDb
    );
    const expected = Math.min(Math.min(0, -peakDb), Math.min(0, parsed.preampDb ?? 0));
    expect(headroomDb).toBeCloseTo(expected, 3);
    expect(headroomDb).toBeGreaterThan(-peakDb + (parsed.preampDb ?? 0) + 1.0);

    expect(() => parseAutoEqTxt('   ')).toThrow(/empty/i);
    expect(() => parseAutoEqTxt('not a valid profile')).toThrow(/no valid autoeq/i);
  });

  it('computes overlapping adjacent boost headroom strictly above single-band gain', () => {
    const overlap: EqBand[] = [
      { id: 'b1', type: 'peaking', freq_hz: 125, gain_db: 6, q: 0.6, enabled: true },
      { id: 'b2', type: 'peaking', freq_hz: 250, gain_db: 6, q: 0.6, enabled: true },
    ];
    const { peakDb, headroomDb } = computeEqPeakAndHeadroomDb(overlap, 44100);
    expect(peakDb).toBeGreaterThan(7.5);
    expect(headroomDb).toBeCloseTo(-peakDb, 3);
  });
});

interface StereoPanFixture {
  pan_cases: Array<{ azimuth_deg: number; gain_l: number; gain_r: number }>;
  split_cases: Array<{
    azimuth_deg: number;
    width: number;
    expected: Array<{ azimuth_deg: number; gain_weight: number }>;
  }>;
}

describe('Output Tuning Phase B — Stereo split & equal-power pan parity', () => {
  it('matches Python equal-power pan and dual-source split angles within tolerance', () => {
    const fixture = stereoPanFixtureJson as unknown as StereoPanFixture;

    for (const c of fixture.pan_cases) {
      const [gL, gR] = equalPowerPanGains(c.azimuth_deg);
      expect(Math.abs(gL - c.gain_l)).toBeLessThanOrEqual(0.001);
      expect(Math.abs(gR - c.gain_r)).toBeLessThanOrEqual(0.001);
    }

    for (const c of fixture.split_cases) {
      const got = computeStereoSplitAngles(c.azimuth_deg, c.width);
      expect(got.length).toBe(c.expected.length);
      for (let i = 0; i < got.length; i++) {
        expect(Math.abs(got[i].azimuthDeg - c.expected[i].azimuth_deg)).toBeLessThanOrEqual(0.05);
        expect(Math.abs(got[i].gainWeight - c.expected[i].gain_weight)).toBeLessThanOrEqual(0.001);
      }
    }
  });
});
