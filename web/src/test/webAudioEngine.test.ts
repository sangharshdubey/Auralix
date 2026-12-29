import { describe, expect, it } from 'vitest';
import { computeAbMatchScales, WebAudioSpatialEngine } from '../audio/webAudioEngine';
import { DEFAULT_DEMO_SCENE } from '../audio/presets';
import { azimuthToStereoPan, defaultTuningForPreset, distanceAttenuationGain } from '../audio/outputTuning';

describe('Output Tuning Phase D — WebAudioSpatialEngine integration', () => {
  it('exposes clean initial limiter, headroom, and LUFS telemetry', () => {
    const engine = new WebAudioSpatialEngine();
    expect(engine.getLimiterTelemetry()).toEqual({
      grDb: 0,
      truePeakDb: -120,
      workletActive: false,
    });
    expect(engine.getEqHeadroomInfo()).toEqual({ peakDb: 0, headroomDb: 0 });
    expect(engine.getLoudnessInfo()).toEqual({
      originalLufs: null,
      spatialLufs: null,
      abTrimDb: 0,
      lufsMatchEnabled: true,
    });

    // Safe to switch presets and head pose before AudioContext exists
    expect(() =>
      engine.applyScene({
        ...DEFAULT_DEMO_SCENE,
        output_tuning: defaultTuningForPreset('speakers'),
      })
    ).not.toThrow();
    expect(() => engine.setHeadPose({ yaw: 30, pitch: 5, roll: 0, source: 'webcam' })).not.toThrow();
    engine.dispose();
  });

  it('maps azimuth and distance consistently for Speakers StereoPannerNode', () => {
    // +90° (left, -X) -> pan -1; 0° (front) -> 0; -90° (right, +X) -> +1
    expect(azimuthToStereoPan(90)).toBeCloseTo(-1, 5);
    expect(azimuthToStereoPan(0)).toBeCloseTo(0, 5);
    expect(azimuthToStereoPan(-90)).toBeCloseTo(1, 5);

    expect(distanceAttenuationGain(1.0)).toBeCloseTo(1.0, 5);
    expect(distanceAttenuationGain(2.0)).toBeCloseTo(0.5, 5);
    expect(distanceAttenuationGain(0.05)).toBeCloseTo(4.0, 5); // clamped at min 0.25 m
  });

  it('trims the louder bus down in live A/B and never boosts hot masters into limiter', () => {
    // Hot master: Original (-6.5 LUFS) louder than Spatial (-9.0 LUFS) -> lower Original, keep Spatial 1.0
    const hot = computeAbMatchScales(-6.5, -9.0, true);
    expect(hot.spatScale).toBe(1.0);
    expect(hot.origScale).toBeCloseTo(Math.pow(10, -2.5 / 20), 5);
    expect(hot.trimDb).toBe(-2.5);

    // Spatial louder than Original -> lower Spatial, keep Original 1.0
    const loudSpat = computeAbMatchScales(-14.0, -12.0, true);
    expect(loudSpat.origScale).toBe(1.0);
    expect(loudSpat.spatScale).toBeCloseTo(Math.pow(10, -2.0 / 20), 5);
    expect(loudSpat.trimDb).toBe(-2.0);

    // Disabled -> unity on both buses
    expect(computeAbMatchScales(-6.5, -9.0, false)).toEqual({
      origScale: 1.0,
      spatScale: 1.0,
      trimDb: 0,
    });
  });

  it('rejects HTML SPA fallback responses cleanly instead of returning undefined arrays', async () => {
    const { fetchSongs, fetchCloudDatasets, fetchCloudStatus } = await import('../api/client');
    const origFetch = globalThis.fetch;
    globalThis.fetch = async () =>
      new Response('<!doctype html><html></html>', {
        status: 200,
        headers: { 'Content-Type': 'text/html; charset=utf-8' },
      });
    try {
      await expect(fetchSongs()).rejects.toThrow(/non-JSON/i);
      await expect(fetchCloudDatasets()).rejects.toThrow(/non-JSON/i);
      await expect(fetchCloudStatus()).rejects.toThrow(/non-JSON/i);
    } finally {
      globalThis.fetch = origFetch;
    }
  });
});
