declare module '*/worklets/detailProcessorCore.js' {
  export const LOW_CROSSOVER_HZ: number;
  export const HIGH_CROSSOVER_HZ: number;

  export class DetailProcessorCore {
    readonly sampleRate: number;
    targetDetail: number;
    currentDetail: number;
    enabled: boolean;
    gateThresholdDb: number;
    sideBoostEnabled: boolean;

    constructor(sampleRate: number);
    setParams(params: {
      enabled?: boolean;
      amount?: number;
      gateThresholdDb?: number;
      sideBoostEnabled?: boolean;
    }): void;
    processSample(inL: number, inR: number): [number, number];
    processBlock(
      inL: Float32Array | Float64Array | number[],
      inR: Float32Array | Float64Array | number[],
      outL: Float32Array | Float64Array,
      outR: Float32Array | Float64Array
    ): void;
    consumeTelemetry(): { liftDb: number };
  }
}
