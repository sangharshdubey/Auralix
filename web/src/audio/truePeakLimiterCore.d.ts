declare module '*/worklets/truePeakLimiterCore.js' {
  export const OVERSAMPLE_FACTOR: number;
  export const TAPS_PER_PHASE: number;
  export const FIR_CENTER_DELAY: number;
  export const TRUE_PEAK_PHASES: Float64Array[];

  export function buildPolyphaseSincPhases(): Float64Array[];

  export class TruePeakLimiterCore {
    readonly sampleRate: number;
    readonly lookaheadSamples: number;
    readonly aheadWindow: number;
    ceilingLinear: number;
    currentGain: number;

    constructor(sampleRate: number, ceilingDbtp?: number, lookaheadMs?: number, releaseMs?: number);
    setCeilingDbtp(ceilingDbtp: number): void;
    processSample(inL: number, inR: number): [number, number];
    processBlock(
      inL: Float32Array | Float64Array | number[],
      inR: Float32Array | Float64Array | number[],
      outL: Float32Array | Float64Array,
      outR: Float32Array | Float64Array
    ): void;
    consumeTelemetry(): { grDb: number; truePeakDb: number };
  }
}
