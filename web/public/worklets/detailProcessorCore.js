/**
 * Shared 3-band Detail processor core (0–100%, gentle gated upward compression).
 *
 * Single source of truth imported directly by BOTH:
 *   1. `web/public/worklets/detailProcessor.worklet.js` (live audio thread)
 *   2. `web/src/test/detail.test.ts` (Vitest parity & verification suite)
 *
 * Always routes audio through the flat causal 3-band LR4 + matched all-pass
 * crossover so ramping `amount` (0 <-> >0) or toggling ON/OFF produces ZERO
 * clicks and ZERO phase-cancellation comb filtering.
 * Contains NO internal loudness matcher — one single fixed per-song loudness
 * match stage handles the whole chain.
 */

export const LOW_CROSSOVER_HZ = 250.0;
export const HIGH_CROSSOVER_HZ = 3500.0;
const MID_THRESHOLD_DB = -18.0;
const HIGH_THRESHOLD_DB = -22.0;
const MID_MAX_BOOST_DB = 4.5;
const HIGH_MAX_BOOST_DB = 5.5;
const GATE_KNEE_DB = 6.0;
const CREST_GUARD_START = 2.8;
const CREST_GUARD_FULL = 4.8;
const MAX_SIDE_BOOST_DB = 2.0;

function makeBiquad(b0, b1, b2, a1, a2) {
  return { b0, b1, b2, a1, a2, x1L: 0, x2L: 0, y1L: 0, y2L: 0, x1R: 0, x2R: 0, y1R: 0, y2R: 0 };
}

function stepBiquadL(f, x) {
  const y = f.b0 * x + f.b1 * f.x1L + f.b2 * f.x2L - f.a1 * f.y1L - f.a2 * f.y2L;
  f.x2L = f.x1L;
  f.x1L = x;
  f.y2L = f.y1L;
  f.y1L = y;
  return y;
}

function stepBiquadR(f, x) {
  const y = f.b0 * x + f.b1 * f.x1R + f.b2 * f.x2R - f.a1 * f.y1R - f.a2 * f.y2R;
  f.x2R = f.x1R;
  f.x1R = x;
  f.y2R = f.y1R;
  f.y1R = y;
  return y;
}

function designButterworth2(freqHz, sampleRate, type) {
  const nyq = 0.5 * sampleRate;
  const wc = Math.max(1e-4, Math.min(0.95, freqHz / nyq));
  const w0 = Math.PI * wc;
  const cosW0 = Math.cos(w0);
  const sinW0 = Math.sin(w0);
  const q = 0.7071067811865476;
  const alpha = sinW0 / (2 * q);
  const a0 = 1 + alpha;

  if (type === 'lowpass') {
    const b0 = ((1 - cosW0) / 2) / a0;
    const b1 = (1 - cosW0) / a0;
    const b2 = b0;
    return makeBiquad(b0, b1, b2, (-2 * cosW0) / a0, (1 - alpha) / a0);
  }
  if (type === 'highpass') {
    const b0 = ((1 + cosW0) / 2) / a0;
    const b1 = -(1 + cosW0) / a0;
    const b2 = b0;
    return makeBiquad(b0, b1, b2, (-2 * cosW0) / a0, (1 - alpha) / a0);
  }
  // All-pass matched to Q=0.7071
  return makeBiquad((1 - alpha) / a0, (-2 * cosW0) / a0, (1 + alpha) / a0, (-2 * cosW0) / a0, (1 - alpha) / a0);
}

export class DetailProcessorCore {
  constructor(sampleRate) {
    this.sampleRate = sampleRate;
    this.targetDetail = 0.0;
    this.currentDetail = 0.0;
    this.enabled = true;
    this.gateThresholdDb = -52.0;
    this.sideBoostEnabled = true;

    // 20 ms parameter smoother avoids clicks on 0% <-> >0% and ON/OFF toggles
    this.paramCoeff = Math.exp(-1 / Math.max(1, 0.02 * sampleRate));
    this.atkCoeff = Math.exp(-1 / Math.max(1, 0.015 * sampleRate));
    this.relCoeff = Math.exp(-1 / Math.max(1, 0.14 * sampleRate));

    // Causal 3-band LR4 crossover + matched all-pass on Low band
    this.loLp1 = designButterworth2(LOW_CROSSOVER_HZ, sampleRate, 'lowpass');
    this.loLp2 = designButterworth2(LOW_CROSSOVER_HZ, sampleRate, 'lowpass');
    this.loHp1 = designButterworth2(LOW_CROSSOVER_HZ, sampleRate, 'highpass');
    this.loHp2 = designButterworth2(LOW_CROSSOVER_HZ, sampleRate, 'highpass');
    this.apHi = designButterworth2(HIGH_CROSSOVER_HZ, sampleRate, 'allpass');
    this.hiLp1 = designButterworth2(HIGH_CROSSOVER_HZ, sampleRate, 'lowpass');
    this.hiLp2 = designButterworth2(HIGH_CROSSOVER_HZ, sampleRate, 'lowpass');
    this.hiHp1 = designButterworth2(HIGH_CROSSOVER_HZ, sampleRate, 'highpass');
    this.hiHp2 = designButterworth2(HIGH_CROSSOVER_HZ, sampleRate, 'highpass');

    this.midEnv = 0;
    this.highEnv = 0;
    this.peakLiftDb = 0;
  }

  setParams(params) {
    if (typeof params.enabled === 'boolean') this.enabled = params.enabled;
    if (typeof params.amount === 'number') {
      this.targetDetail = Math.max(0, Math.min(1, params.amount / 100));
    }
    if (typeof params.gateThresholdDb === 'number') {
      this.gateThresholdDb = Math.max(-72, Math.min(-30, params.gateThresholdDb));
    }
    if (typeof params.sideBoostEnabled === 'boolean') {
      this.sideBoostEnabled = params.sideBoostEnabled;
    }
  }

  _stepBand(bL, bR, env, detail, thresholdDb, maxBoostDb, gateDb) {
    const absMax = Math.max(Math.abs(bL), Math.abs(bR));
    const nextEnv =
      absMax > env
        ? this.atkCoeff * env + (1 - this.atkCoeff) * absMax
        : this.relCoeff * env + (1 - this.relCoeff) * absMax;

    if (detail <= 1e-5) {
      return [bL, bR, nextEnv, 0];
    }

    const envDb = nextEnv <= 1e-9 ? -180 : 20 * Math.log10(nextEnv);
    const gateLo = gateDb - GATE_KNEE_DB;
    let gateW = 0;
    if (envDb >= gateDb) {
      gateW = 1;
    } else if (envDb > gateLo) {
      const t = (envDb - gateLo) / GATE_KNEE_DB;
      gateW = t * t * (3 - 2 * t);
    }

    const crest = absMax / (nextEnv + 1e-6);
    let crestW = 1;
    if (crest >= CREST_GUARD_FULL) {
      crestW = 0;
    } else if (crest > CREST_GUARD_START) {
      crestW = 1 - (crest - CREST_GUARD_START) / (CREST_GUARD_FULL - CREST_GUARD_START);
    }

    const ratio = 1 + 0.65 * detail;
    const slope = 1 - 1 / ratio;
    let liftDb = 0;
    if (envDb < thresholdDb && gateW > 0 && crestW > 0) {
      liftDb = Math.min(maxBoostDb * detail, (thresholdDb - envDb) * slope) * gateW * crestW;
    }

    const g = liftDb > 0 ? Math.pow(10, liftDb / 20) : 1;
    let oL = bL * g;
    let oR = bR * g;

    if (this.sideBoostEnabled && gateW > 0) {
      const sideDb = MAX_SIDE_BOOST_DB * detail * gateW * crestW;
      const sg = Math.pow(10, sideDb / 20);
      const mid = 0.5 * (oL + oR);
      const side = 0.5 * (oL - oR) * sg;
      oL = mid + side;
      oR = mid - side;
    }
    return [oL, oR, nextEnv, liftDb];
  }

  processSample(inL, inR) {
    // Smoothly ramp effective detail (zero clicks, zero phase mismatch on 0 <-> >0 & ON/OFF)
    const goal = this.enabled ? this.targetDetail : 0;
    this.currentDetail = this.paramCoeff * this.currentDetail + (1 - this.paramCoeff) * goal;
    const d = this.currentDetail;

    // Always run flat causal LR4 + matched low all-pass crossover
    const loRawL = stepBiquadL(this.loLp2, stepBiquadL(this.loLp1, inL));
    const loRawR = stepBiquadR(this.loLp2, stepBiquadR(this.loLp1, inR));
    const loL = stepBiquadL(this.apHi, loRawL);
    const loR = stepBiquadR(this.apHi, loRawR);

    const upL = stepBiquadL(this.loHp2, stepBiquadL(this.loHp1, inL));
    const upR = stepBiquadR(this.loHp2, stepBiquadR(this.loHp1, inR));
    const midInL = stepBiquadL(this.hiLp2, stepBiquadL(this.hiLp1, upL));
    const midInR = stepBiquadR(this.hiLp2, stepBiquadR(this.hiLp1, upR));
    const hiInL = stepBiquadL(this.hiHp2, stepBiquadL(this.hiHp1, upL));
    const hiInR = stepBiquadR(this.hiHp2, stepBiquadR(this.hiHp1, upR));

    const [midL, midR, nextMidEnv, midLift] = this._stepBand(
      midInL,
      midInR,
      this.midEnv,
      d,
      MID_THRESHOLD_DB,
      MID_MAX_BOOST_DB,
      this.gateThresholdDb
    );
    this.midEnv = nextMidEnv;

    const [hiL, hiR, nextHiEnv, hiLift] = this._stepBand(
      hiInL,
      hiInR,
      this.highEnv,
      d,
      HIGH_THRESHOLD_DB,
      HIGH_MAX_BOOST_DB,
      this.gateThresholdDb - 4.0
    );
    this.highEnv = nextHiEnv;

    const lift = midLift > hiLift ? midLift : hiLift;
    if (lift > this.peakLiftDb) this.peakLiftDb = lift;

    return [loL + midL + hiL, loR + midR + hiR];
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
    const liftDb = this.peakLiftDb;
    this.peakLiftDb = 0;
    return { liftDb };
  }
}
