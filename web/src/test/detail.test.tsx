import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import detailParityJson from '../../../tests/fixtures/detail_parity.json';
import { DetailProcessorCore } from '../../public/worklets/detailProcessorCore.js';
import { DEFAULT_DETAIL_CONFIG, DetailSection } from '../components/DetailSection';

interface DetailParityFixture {
  sample_rate: number;
  num_samples: number;
  amount: number;
  output_rms_db: number;
  peak_lift_db: number;
}

function rmsDb(l: Float64Array, r: Float64Array, startIdx: number): number {
  let sum = 0;
  const n = l.length - startIdx;
  for (let i = startIdx; i < l.length; i++) {
    sum += 0.5 * (l[i] * l[i] + r[i] * r[i]);
  }
  const rms = Math.sqrt(sum / Math.max(1, n));
  return rms <= 1e-12 ? -180 : 20 * Math.log10(rms);
}

describe('Detail control — shared AudioWorklet core & parity', () => {
  it('matches Python DetailProcessor RMS within ±0.20 dB and ramps smoothly with zero clicks', () => {
    const fx = detailParityJson as unknown as DetailParityFixture;
    const sr = fx.sample_rate;
    const n = fx.num_samples;

    const inL = new Float64Array(n);
    const inR = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const t = i / sr;
      const base = 0.15 * Math.sin(2 * Math.PI * 80 * t) + 0.025 * Math.sin(2 * Math.PI * 1500 * t);
      const wide = 0.02 * Math.sin(2 * Math.PI * 5000 * t);
      inL[i] = base + wide;
      inR[i] = base - wide;
    }

    const core = new DetailProcessorCore(sr);
    core.setParams({ enabled: true, amount: fx.amount, gateThresholdDb: -52, sideBoostEnabled: true });
    const outL = new Float64Array(n);
    const outR = new Float64Array(n);
    core.processBlock(inL, inR, outL, outR);

    const gotDb = rmsDb(outL, outR, Math.floor(sr / 4));
    expect(Math.abs(gotDb - fx.output_rms_db)).toBeLessThanOrEqual(0.2);

    // Toggle OFF mid-signal and verify smooth sample-to-sample transition (no click step)
    const midCore = new DetailProcessorCore(sr);
    midCore.setParams({ enabled: true, amount: 80 });
    let prev = 0;
    let maxStep = 0;
    const toneL = new Float64Array(4096);
    const toneR = new Float64Array(4096);
    for (let i = 0; i < 4096; i++) {
      const s = 0.04 * Math.sin((2 * Math.PI * 1000 * i) / sr);
      toneL[i] = s;
      toneR[i] = s;
    }
    const oL = new Float64Array(4096);
    const oR = new Float64Array(4096);
    midCore.processBlock(toneL.subarray(0, 2048), toneR.subarray(0, 2048), oL.subarray(0, 2048), oR.subarray(0, 2048));
    prev = oL[2047];
    midCore.setParams({ enabled: false });
    midCore.processBlock(toneL.subarray(2048), toneR.subarray(2048), oL.subarray(2048), oR.subarray(2048));
    for (let i = 2048; i < 2500; i++) {
      const step = Math.abs(oL[i] - prev);
      if (step > maxStep) maxStep = step;
      prev = oL[i];
    }
    expect(maxStep).toBeLessThan(0.02);
  });

  it('shows only Detail and ON/OFF by default and puts Gate, Side Lift, and LUFS Match under Advanced', () => {
    render(
      <DetailSection
        detail={DEFAULT_DETAIL_CONFIG}
        lufsMatchEnabled={true}
        liftDb={0}
        workletActive={true}
        onUpdateDetail={vi.fn()}
        onToggleLufsMatch={vi.fn()}
      />
    );

    expect(screen.getByRole('slider', { name: 'Detail' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'ON' })).toBeInTheDocument();
    expect(screen.queryByRole('slider', { name: 'Gate' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Side Lift/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /LUFS Match/i })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Advanced/i }));
    expect(screen.getByRole('slider', { name: 'Gate' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Side Lift/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /LUFS Match/i })).toBeInTheDocument();
  });
});
