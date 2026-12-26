import { DetailProcessorCore } from './detailProcessorCore.js';

/**
 * AudioWorkletProcessor wrapping the shared `DetailProcessorCore`.
 * Posts live `{ liftDb }` telemetry to the main thread (~20 Hz).
 */
class AuralixDetailProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.core = new DetailProcessorCore(sampleRate);
    this.samplesSinceTelemetry = 0;
    this.telemetryInterval = Math.max(128, Math.round(sampleRate * 0.05));

    this.port.onmessage = (event) => {
      if (event.data) this.core.setParams(event.data);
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

registerProcessor('auralix-detail-processor', AuralixDetailProcessor);
