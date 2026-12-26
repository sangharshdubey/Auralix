import { TruePeakLimiterCore } from './truePeakLimiterCore.js';

/**
 * AudioWorkletProcessor wrapping the shared `TruePeakLimiterCore`.
 * Posts live `{ grDb, truePeakDb }` telemetry to the main thread (~20 Hz).
 */
class AuralixTruePeakLimiterProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    const opts = (options && options.processorOptions) || {};
    const ceilingDbtp = typeof opts.ceilingDbtp === 'number' ? opts.ceilingDbtp : -1.0;
    const lookaheadMs = typeof opts.lookaheadMs === 'number' ? opts.lookaheadMs : 2.0;
    const releaseMs = typeof opts.releaseMs === 'number' ? opts.releaseMs : 65.0;

    this.core = new TruePeakLimiterCore(sampleRate, ceilingDbtp, lookaheadMs, releaseMs);
    this.samplesSinceTelemetry = 0;
    this.telemetryInterval = Math.max(128, Math.round(sampleRate * 0.05));

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (msg && typeof msg.ceilingDbtp === 'number') {
        this.core.setCeilingDbtp(msg.ceilingDbtp);
      }
    };
  }

  process(inputs, outputs) {
    const input = inputs[0];
    const output = outputs[0];
    if (!output || output.length === 0) return true;

    const outL = output[0];
    const outR = output[1] || outL;
    const n = outL.length;

    if (!input || input.length === 0 || !input[0]) {
      outL.fill(0);
      if (output[1]) outR.fill(0);
      return true;
    }

    const inL = input[0];
    const inR = input[1] || inL;

    if (output.length >= 2) {
      this.core.processBlock(inL, inR, outL, outR);
    } else {
      for (let i = 0; i < n; i++) {
        const [yL, yR] = this.core.processSample(inL[i], inR[i]);
        outL[i] = 0.5 * (yL + yR);
      }
    }

    this.samplesSinceTelemetry += n;
    if (this.samplesSinceTelemetry >= this.telemetryInterval) {
      this.samplesSinceTelemetry = 0;
      this.port.postMessage(this.core.consumeTelemetry());
    }
    return true;
  }
}

registerProcessor('auralix-true-peak-limiter', AuralixTruePeakLimiterProcessor);
