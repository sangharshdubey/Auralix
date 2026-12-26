import { describe, expect, it } from 'vitest';
import { WebAudioSpatialEngine } from '../audio/webAudioEngine';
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
});
