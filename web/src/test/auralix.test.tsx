import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import { cartesianToSpherical, rotateInverseHeadPose, sphericalToCartesian } from '../audio/coords';
import { applyPreset, DEFAULT_DEMO_SCENE } from '../audio/presets';
import { EvaluationView } from '../components/EvaluationView';
import { OutputTuningSection } from '../components/OutputTuningSection';
import { TopBar } from '../components/TopBar';
import { RotaryKnob } from '../components/RotaryKnob';
import { defaultTuningForPreset } from '../audio/outputTuning';
import { extractEulerFromMatrix } from '../tracking/faceTracker';
import { HeadPoseSmoother, OneEuroFilter } from '../tracking/oneEuroFilter';

describe('Auralix coordinate math', () => {
  it('matches final right-handed acoustic convention', () => {
    expect(cartesianToSpherical({ x: 0, y: 0, z: -2 }).azimuthDeg).toBeCloseTo(0, 4);
    expect(cartesianToSpherical({ x: -1, y: 0, z: 0 }).azimuthDeg).toBeCloseTo(90, 4);
    expect(cartesianToSpherical({ x: 1, y: 0, z: 0 }).azimuthDeg).toBeCloseTo(-90, 4);
    expect(cartesianToSpherical({ x: 0, y: 2, z: 0 }).elevationDeg).toBeCloseTo(90, 4);
    expect(cartesianToSpherical({ x: 0, y: 0, z: 2 }).azimuthDeg).toBeCloseTo(180, 4);
  });

  it('round-trips spherical <-> cartesian accurately', () => {
    const pos = sphericalToCartesian(45, 20, 2.5);
    const sph = cartesianToSpherical(pos);
    expect(sph.azimuthDeg).toBeCloseTo(45, 2);
    expect(sph.elevationDeg).toBeCloseTo(20, 2);
    expect(sph.distanceM).toBeCloseTo(2.5, 2);
  });

  it('rotates soundfield opposite to head yaw', () => {
    // Source directly in front (-Z). Turning head 90° left (+yaw) puts source 90° to the RIGHT (+X).
    const rotated = rotateInverseHeadPose({ x: 0, y: 0, z: -2 }, 90, 0, 0);
    expect(rotated.x).toBeGreaterThan(1.9);
    expect(Math.abs(rotated.z)).toBeLessThan(0.01);
  });
});

describe('Presets', () => {
  it('applies Concert, Studio, Cinema, and 360 Orbit presets', () => {
    for (const name of ['Concert', 'Studio', 'Cinema', '360 Orbit'] as const) {
      const next = applyPreset(DEFAULT_DEMO_SCENE, name);
      expect(next.objects.length).toBeGreaterThanOrEqual(4);
      expect(next.objects.every((o) => o.id.toLowerCase() !== 'other' && o.name.toLowerCase() !== 'other')).toBe(true);
      expect(next.room.enabled).toBe(true);
    }
  });
});

describe('UI Components', () => {
  it('renders honest Live vs Export HRTF badge and A/B toggle in TopBar', () => {
    const onAbChange = vi.fn();
    render(
      <TopBar
        viewMode="studio"
        onViewModeChange={vi.fn()}
        abMode="spatial"
        onAbChange={onAbChange}
        exportHrtfLabel="MIT KEMAR"
        latencyMs={14}
        wsConnected={true}
        gpuName="RTX 2050"
      />
    );
    expect(screen.getByText(/Live: Browser HRTF/i)).toBeInTheDocument();
    expect(screen.getByText(/Export: MIT KEMAR/i)).toBeInTheDocument();
    expect(screen.getByText('14 ms')).toBeInTheDocument();

    fireEvent.click(screen.getByText(/Original Stereo/i));
    expect(onAbChange).toHaveBeenCalledWith('original');
  });

  it('renders RotaryKnob with keyboard adjustment', () => {
    const onChange = vi.fn();
    render(<RotaryKnob label="Azimuth" value={0} min={-180} max={180} step={1} onChange={onChange} />);
    const slider = screen.getByRole('slider', { name: 'Azimuth' });
    fireEvent.keyDown(slider, { key: 'ArrowUp' });
    expect(onChange).toHaveBeenCalledWith(5);
  });
});

describe('Head tracking', () => {
  it('smooths jitter with OneEuroFilter and tracks fast step turns', () => {
    const f = new OneEuroFilter(1.0, 0.05);
    const raw = [0, 3, -3, 2, -2, 3, -3, 2, -2, 1];
    const smoothed = raw.map((v, i) => f.filter(v, i / 30));
    const rawMax = Math.max(...raw.slice(2).map(Math.abs));
    const smMax = Math.max(...smoothed.slice(2).map(Math.abs));
    expect(smMax).toBeLessThan(rawMax);

    let val = 0;
    for (let i = 0; i < 30; i++) {
      val = f.filter(60, 1 + i / 30);
    }
    expect(val).toBeGreaterThan(55);
  });

  it('calibrates neutral front pose with HeadPoseSmoother', () => {
    const smoother = new HeadPoseSmoother();
    smoother.update({ yaw: 15, pitch: -5, roll: 2 }, 0, 'webcam');
    smoother.calibrate();
    const zeroed = smoother.update({ yaw: 15, pitch: -5, roll: 2 }, 0.033, 'webcam');
    expect(zeroed.yaw).toBeCloseTo(0, 5);
    expect(zeroed.pitch).toBeCloseTo(0, 5);
    expect(zeroed.roll).toBeCloseTo(0, 5);
  });

  it('extracts neutral zero angles from an identity transformation matrix', () => {
    const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
    const pose = extractEulerFromMatrix(identity);
    expect(pose.yaw).toBeCloseTo(0, 5);
    expect(pose.pitch).toBeCloseTo(0, 5);
    expect(pose.roll).toBeCloseTo(0, 5);
  });

  it('extracts non-zero yaw angle accurately from a column-major Y-rotation matrix', () => {
    const rad = (30 * Math.PI) / 180;
    const c = Math.cos(rad);
    const s = Math.sin(rad);
    // Column-major Ry(+30°): col0=(c,0,-s,0), col1=(0,1,0,0), col2=(s,0,c,0), col3=(0,0,0,1)
    const ry30 = [c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1];
    const pose = extractEulerFromMatrix(ry30);
    expect(Math.abs(pose.yaw)).toBeCloseTo(30, 3);
    expect(pose.pitch).toBeCloseTo(0, 4);
    expect(pose.roll).toBeCloseTo(0, 4);
  });
});

describe('Evaluation view', () => {
  it('renders blind Clip X / Clip Y controls and summary chart', async () => {
    globalThis.fetch = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        results: [],
        summary: {
          count: 0,
          preferred_counts: { auralix: 0, original: 0, tie: 0 },
          mean_immersion: 0,
          mean_clarity: 0,
          mean_naturalness: 0,
        },
      }),
    }) as unknown as typeof fetch;

    render(
      <EvaluationView
        song={null}
        isPlaying={false}
        onTogglePlay={vi.fn()}
        onSwitchMode={vi.fn()}
      />
    );
    expect(await screen.findByText(/BLIND A\/B TRIAL/i)).toBeInTheDocument();
    expect(screen.getByText(/Listen: Clip X/i)).toBeInTheDocument();
    expect(screen.getByText(/Listen: Clip Y/i)).toBeInTheDocument();
    expect(await screen.findByText(/RESULTS SUMMARY/i)).toBeInTheDocument();
    expect(await screen.findByText(/TOTAL TRIALS:/i)).toBeInTheDocument();
  });
});

describe('Output Tuning UI', () => {
  it('switches TopBar badge honestly when Speakers output is selected', () => {
    render(
      <TopBar
        viewMode="studio"
        onViewModeChange={vi.fn()}
        abMode="spatial"
        onAbChange={vi.fn()}
        exportHrtfLabel="MIT KEMAR"
        outputPreset="speakers"
        latencyMs={16}
        wsConnected={true}
        gpuName={null}
      />
    );
    expect(screen.getByText(/Live: Stereo Pan/i)).toBeInTheDocument();
    expect(screen.getByText(/Export: Stereo Pan/i)).toBeInTheDocument();
  });

  it('renders OutputTuningSection with Starting Point label, path pill, EQ controls, and Reset state', () => {
    const onSelectPreset = vi.fn();
    const onReset = vi.fn();
    const onToggleBypass = vi.fn();
    const onToggleExportEq = vi.fn();
    const speakers = defaultTuningForPreset('speakers');

    const { rerender } = render(
      <OutputTuningSection
        tuning={speakers}
        limiterGrDb={-2.3}
        limiterWorkletActive={true}
        abTrimDb={0.5}
        onSelectPreset={onSelectPreset}
        onUpdateBand={vi.fn()}
        onResetPreset={onReset}
        onToggleBypass={onToggleBypass}
        onToggleIncludeEqExport={onToggleExportEq}
        onToggleLufsMatchAb={vi.fn()}
        onImportAutoEq={vi.fn()}
      />
    );

    expect(screen.getByText('STEREO PAN')).toBeInTheDocument();
    expect(screen.getByText(/Starting Point/i)).toBeInTheDocument();
    expect(screen.getByText(/GR -2.3 dB/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Reset/i })).toBeDisabled();

    fireEvent.click(screen.getByRole('button', { name: 'Earbuds' }));
    expect(onSelectPreset).toHaveBeenCalledWith('earbuds');

    fireEvent.click(screen.getByRole('button', { name: /Export EQ: ON/i }));
    expect(onToggleExportEq).toHaveBeenCalled();

    const edited = {
      ...speakers,
      bands: speakers.bands.map((b, i) => (i === 0 ? { ...b, gain_db: 4.0 } : b)),
    };
    rerender(
      <OutputTuningSection
        tuning={edited}
        limiterGrDb={0}
        limiterWorkletActive={true}
        abTrimDb={0}
        onSelectPreset={onSelectPreset}
        onUpdateBand={vi.fn()}
        onResetPreset={onReset}
        onToggleBypass={onToggleBypass}
        onToggleIncludeEqExport={onToggleExportEq}
        onToggleLufsMatchAb={vi.fn()}
        onImportAutoEq={vi.fn()}
      />
    );
    const resetBtn = screen.getByRole('button', { name: /Reset/i });
    expect(resetBtn).not.toBeDisabled();
    fireEvent.click(resetBtn);
    expect(onReset).toHaveBeenCalled();
  });
});
