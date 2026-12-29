import type {
  AbMode,
  AuralixScene,
  DetailConfig,
  HeadPose,
  OutputPreset,
  OutputTuningConfig,
  RoomConfig,
} from '../types/auralix';
import { apiUrl } from '../api/client';
import { cartesianToSpherical, rotateInverseHeadPose } from './coords';
import { measureIntegratedLufs } from './lufs';
import {
  azimuthToStereoPan,
  computeEqPeakAndHeadroomDb,
  computeStereoSplitAngles,
  DEFAULT_OUTPUT_TUNING,
  distanceAttenuationGain,
  measureStereoWidth,
  STEREO_WIDTH_THRESHOLD,
} from './outputTuning';

const MAX_EQ_BANDS = 16;
const LIMITER_LOOKAHEAD_MS = 2.0;

interface StemBranchPair {
  isWideStereo: boolean;
  width: number;
  gain: GainNode;
  presenceFilter: BiquadFilterNode;
  airFilter: BiquadFilterNode;
  // HRTF branch (Headphones & Earbuds) — dual panners for wide stereo stems
  lfFilter: BiquadFilterNode;
  hfFilter: BiquadFilterNode;
  hrtfPanners: PannerNode[];
  hrtfGain: GainNode;
  // Speaker branch (Speakers ONLY — zero HRTF, equal-power stereo pan + 1/d)
  speakerPanners: StereoPannerNode[];
  speakerDistGain: GainNode;
  speakerGain: GainNode;
  // Optional splitters when wide stereo (rebuilt only on loadAudio)
  splitter: ChannelSplitterNode | null;
  spkSplitter: ChannelSplitterNode | null;
  hrtfLeftGain: GainNode | null;
  hrtfRightGain: GainNode | null;
  spkLeftGain: GainNode | null;
  spkRightGain: GainNode | null;
  // Post-branch mix/telemetry
  reverbSend: GainNode;
  analyser: AnalyserNode;
  timeData: Float32Array<ArrayBuffer>;
  freqData: Uint8Array<ArrayBuffer>;
}

const ZONE_WET_SEND: Record<string, number> = {
  off: 0.0,
  near: 0.06,
  mid: 0.18,
  far: 0.42,
};

export interface LimiterTelemetry {
  grDb: number;
  truePeakDb: number;
  workletActive: boolean;
}

export interface DetailTelemetry {
  liftDb: number;
  workletActive: boolean;
}

export interface LoudnessInfo {
  originalLufs: number | null;
  spatialLufs: number | null;
  abTrimDb: number;
  lufsMatchEnabled: boolean;
}

function buildReverbIR(
  ctx: BaseAudioContext,
  size: number,
  damping: number
): AudioBuffer {
  const duration = 0.25 + size * 2.6;
  const length = Math.max(256, Math.floor(ctx.sampleRate * duration));
  const buffer = ctx.createBuffer(2, length, ctx.sampleRate);

  const decayRate = 2.2 + damping * 5.0;
  const tapTimesMs = [11, 17, 23, 31, 43, 57, 71];

  for (let ch = 0; ch < 2; ch++) {
    const out = buffer.getChannelData(ch);
    let lpState = 0;
    const lpAlpha = 0.15 + (1 - damping) * 0.72;

    for (let i = 0; i < length; i++) {
      const t = i / length;
      const white = Math.random() * 2 - 1;
      lpState = lpState + lpAlpha * (white - lpState);
      out[i] = lpState * Math.pow(1 - t, decayRate) * 0.45;
    }

    tapTimesMs.forEach((ms, idx) => {
      const scaledMs = ms * (0.5 + size * 1.4) + ch * 1.9;
      const sampleIdx = Math.floor((scaledMs / 1000) * ctx.sampleRate);
      if (sampleIdx > 0 && sampleIdx < length) {
        const amp = 0.35 / (1 + idx * 0.45);
        out[sampleIdx] += (idx % 2 === 0 ? 1 : -1) * amp;
      }
    });
  }
  return buffer;
}

/**
 * Real-time browser Web Audio spatializer with output tuning:
 *   - Parallel HRTF (Headphones/Earbuds) and Stereo-Pan (Speakers, zero HRTF)
 *     branches kept permanently wired for click-free, zero-restart switching.
 *   - Identical dual-virtual-source stereo stem splitting rule as Python.
 *   - 16-slot RBJ BiquadFilterNode parametric EQ bank + combined-peak headroom.
 *   - AudioWorklet 4x12 oversampled look-ahead true-peak limiter (-1.0 dBTP)
 *     matching `auralix/engine/true_peak_limiter.py`.
 *   - ITU-R BS.1770-4 LUFS-matched A/B monitoring trim.
 */
export function computeAbMatchScales(
  originalLufs: number | null,
  spatialLufs: number | null,
  enabled: boolean
): { origScale: number; spatScale: number; trimDb: number } {
  if (!enabled || originalLufs === null || spatialLufs === null || originalLufs <= -65 || spatialLufs <= -65) {
    return { origScale: 1.0, spatScale: 1.0, trimDb: 0 };
  }
  const diffDb = Math.max(-12, Math.min(12, spatialLufs - originalLufs));
  if (diffDb < 0) {
    // Hot master: lower Original bus rather than pushing Spatial into the limiter
    return { origScale: Math.pow(10, diffDb / 20), spatScale: 1.0, trimDb: Number(diffDb.toFixed(2)) };
  }
  if (diffDb > 0) {
    // Spatial is louder: lower Spatial bus down to Original
    return { origScale: 1.0, spatScale: Math.pow(10, -diffDb / 20), trimDb: Number((-diffDb).toFixed(2)) };
  }
  return { origScale: 1.0, spatScale: 1.0, trimDb: 0 };
}

export class WebAudioSpatialEngine {
  private ctx: AudioContext | null = null;
  private originalBuffer: AudioBuffer | null = null;
  private stemBuffers = new Map<string, AudioBuffer>();
  private stemNodes = new Map<string, StemBranchPair>();

  private originalBus: GainNode | null = null;
  private spatialBus: GainNode | null = null;
  private dryBus: GainNode | null = null;
  private wetBus: GainNode | null = null;
  private convolver: ConvolverNode | null = null;
  private masterGain: GainNode | null = null;

  // Detail AudioWorklet (always routed through flat LR4 crossover for zero-click ramps)
  private detailInput: GainNode | null = null;
  private detailWorklet: AudioWorkletNode | null = null;
  private detailWorkletActive = false;
  private detailLiftDb = 0;

  // Master 16-slot parametric EQ + combined-response headroom trim
  private eqPreGain: GainNode | null = null;
  private eqFilters: BiquadFilterNode[] = [];

  // AudioWorklet 4x look-ahead true-peak limiter (with explicit fallback)
  private limiterInput: GainNode | null = null;
  private limiterOutput: GainNode | null = null;
  private limiterFallback: DynamicsCompressorNode | null = null;
  private limiterWorklet: AudioWorkletNode | null = null;
  private workletLoading = false;
  private workletActive = false;
  private limiterGrDb = 0;
  private limiterTruePeakDb = -120;

  private masterAnalyser: AnalyserNode | null = null;
  private masterTimeData: Float32Array<ArrayBuffer> = new Float32Array(256);

  private activeSources: AudioBufferSourceNode[] = [];
  private isPlaying = false;
  private loop = false;
  private playId = 0;
  private startCtxTime = 0;
  private pauseOffset = 0;
  private duration = 0;
  private originalDuration = 0;
  private abMode: AbMode = 'spatial';
  private masterMuted = false;
  private lastScene: AuralixScene | null = null;
  private headPose: HeadPose = { yaw: 0, pitch: 0, roll: 0, source: 'webcam' };
  private lastRoomKey = '';

  private originalLufs: number | null = null;
  private spatialLufs: number | null = null;
  private lastAbTrimDb = 0;
  private lastEqPeakDb = 0;
  private lastEqHeadroomDb = 0;

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.ctx = new AudioCtx({ latencyHint: 'interactive' });

      this.originalBus = this.ctx.createGain();
      this.spatialBus = this.ctx.createGain();
      this.dryBus = this.ctx.createGain();
      this.wetBus = this.ctx.createGain();
      this.convolver = this.ctx.createConvolver();
      this.masterGain = this.ctx.createGain();

      // Detail placeholder (splices auralix-detail-processor cleanly once loaded)
      this.detailInput = this.ctx.createGain();

      // Master EQ bank: pre-allocated 16 slots so switching 10-band <-> AutoEq never clicks
      this.eqPreGain = this.ctx.createGain();
      this.eqPreGain.gain.value = 1.0;
      this.eqFilters = [];
      let prevNode: AudioNode = this.eqPreGain;
      for (let i = 0; i < MAX_EQ_BANDS; i++) {
        const f = this.ctx.createBiquadFilter();
        f.type = 'peaking';
        f.frequency.value = 1000;
        f.Q.value = 1.0;
        f.gain.value = 0;
        prevNode.connect(f);
        prevNode = f;
        this.eqFilters.push(f);
      }

      // Limiter wrapper nodes allow hot-swapping in the AudioWorklet seamlessly on load
      this.limiterInput = this.ctx.createGain();
      this.limiterOutput = this.ctx.createGain();

      // Temporary fallback until AudioWorklet finishes loading (or if unsupported)
      this.limiterFallback = this.ctx.createDynamicsCompressor();
      this.limiterFallback.threshold.value = -1.5;
      this.limiterFallback.knee.value = 2;
      this.limiterFallback.ratio.value = 20;
      this.limiterFallback.attack.value = 0.001;
      this.limiterFallback.release.value = 0.065;

      this.masterAnalyser = this.ctx.createAnalyser();
      this.masterAnalyser.fftSize = 512;
      this.masterTimeData = new Float32Array(this.masterAnalyser.fftSize);

      // Routing:
      //  original -> originalBus -> masterGain
      //  stems -> dryBus -> spatialBus -> masterGain
      //        -> convolver -> wetBus -> spatialBus
      //  masterGain -> eqPreGain -> eqFilters[0..15] -> limiterInput -> [Worklet|Fallback]
      //             -> limiterOutput -> masterAnalyser -> destination
      this.originalBus.connect(this.masterGain);
      this.dryBus.connect(this.spatialBus);
      this.convolver.connect(this.wetBus);
      this.wetBus.connect(this.spatialBus);
      this.spatialBus.connect(this.masterGain);
      this.masterGain.connect(this.detailInput);
      this.detailInput.connect(this.eqPreGain);
      prevNode.connect(this.limiterInput);
      this.limiterInput.connect(this.limiterFallback);
      this.limiterFallback.connect(this.limiterOutput);
      this.limiterOutput.connect(this.masterAnalyser);
      this.masterAnalyser.connect(this.ctx.destination);

      this.applyAbCrossfade(this.abMode, 0.01);
      void this.initWorkletLimiter();
    }
    return this.ctx;
  }

  private async initWorkletLimiter(): Promise<void> {
    if (!this.ctx || this.workletLoading || this.workletActive) return;
    if (typeof this.ctx.audioWorklet === 'undefined' || typeof AudioWorkletNode === 'undefined') {
      return;
    }
    this.workletLoading = true;
    try {
      await this.ctx.audioWorklet.addModule('/worklets/detailProcessor.worklet.js');
      if (this.ctx && this.detailInput && this.eqPreGain) {
        const dNode = new AudioWorkletNode(this.ctx, 'auralix-detail-processor', {
          numberOfInputs: 1,
          numberOfOutputs: 1,
          outputChannelCount: [2],
        });
        dNode.port.onmessage = (event: MessageEvent<{ liftDb?: number }>) => {
          if (event.data && typeof event.data.liftDb === 'number' && Number.isFinite(event.data.liftDb)) {
            this.detailLiftDb = event.data.liftDb;
          }
        };
        this.detailInput.disconnect(this.eqPreGain);
        this.detailInput.connect(dNode);
        dNode.connect(this.eqPreGain);
        this.detailWorklet = dNode;
        this.detailWorkletActive = true;
        if (this.lastScene?.detail) {
          this.updateDetail(this.lastScene.detail);
        }
      }
    } catch {
      this.detailWorkletActive = false;
    }

    try {
      await this.ctx.audioWorklet.addModule('/worklets/truePeakLimiter.worklet.js');
      if (!this.ctx || !this.limiterInput || !this.limiterOutput) return;

      const node = new AudioWorkletNode(this.ctx, 'auralix-true-peak-limiter', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        outputChannelCount: [2],
        processorOptions: {
          ceilingDbtp: -1.0,
          lookaheadMs: LIMITER_LOOKAHEAD_MS,
          releaseMs: 65.0,
        },
      });
      node.port.onmessage = (event: MessageEvent<{ grDb?: number; truePeakDb?: number }>) => {
        const d = event.data;
        if (!d) return;
        if (typeof d.grDb === 'number' && Number.isFinite(d.grDb)) this.limiterGrDb = d.grDb;
        if (typeof d.truePeakDb === 'number' && Number.isFinite(d.truePeakDb)) {
          this.limiterTruePeakDb = d.truePeakDb;
        }
      };

      // Splice worklet in cleanly and disconnect fallback
      this.limiterInput.connect(node);
      node.connect(this.limiterOutput);
      if (this.limiterFallback) {
        try {
          this.limiterInput.disconnect(this.limiterFallback);
          this.limiterFallback.disconnect();
        } catch {
          // Ignore disconnect errors
        }
      }
      this.limiterWorklet = node;
      this.workletActive = true;
    } catch {
      // Explicit fallback remains active when AudioWorklet cannot load
      this.workletActive = false;
    } finally {
      this.workletLoading = false;
    }
  }

  private getOutputTuning(): OutputTuningConfig {
    return this.lastScene?.output_tuning ?? DEFAULT_OUTPUT_TUNING;
  }

  private disposeStemNode(id: string): void {
    const existing = this.stemNodes.get(id);
    if (!existing) return;
    try {
      existing.gain.disconnect();
      existing.presenceFilter.disconnect();
      existing.airFilter.disconnect();
      existing.lfFilter.disconnect();
      existing.hfFilter.disconnect();
      existing.hrtfPanners.forEach((p) => p.disconnect());
      existing.hrtfGain.disconnect();
      existing.speakerPanners.forEach((p) => p.disconnect());
      existing.speakerDistGain.disconnect();
      existing.speakerGain.disconnect();
      existing.splitter?.disconnect();
      existing.spkSplitter?.disconnect();
      existing.hrtfLeftGain?.disconnect();
      existing.hrtfRightGain?.disconnect();
      existing.spkLeftGain?.disconnect();
      existing.spkRightGain?.disconnect();
      existing.reverbSend.disconnect();
      existing.analyser.disconnect();
    } catch {
      // Ignore already disconnected nodes
    }
    this.stemNodes.delete(id);
  }

  private createStemNode(id: string, width: number, isStereo: boolean): StemBranchPair {
    const ctx = this.ensureContext();
    this.disposeStemNode(id);

    const isWide = isStereo && width > STEREO_WIDTH_THRESHOLD;
    const gain = ctx.createGain();

    const presenceFilter = ctx.createBiquadFilter();
    presenceFilter.type = 'peaking';
    presenceFilter.frequency.value = 2800;
    presenceFilter.Q.value = 1.0;
    presenceFilter.gain.value = 0;

    const airFilter = ctx.createBiquadFilter();
    airFilter.type = 'lowpass';
    airFilter.frequency.value = 20000;
    airFilter.Q.value = 0.5;

    // HRTF branch LF/HF bypass split (bass stays punchy & dry; highs go to HRTF)
    const lfFilter = ctx.createBiquadFilter();
    lfFilter.type = 'lowpass';
    lfFilter.frequency.value = 150;
    lfFilter.Q.value = 0.707;

    const hfFilter = ctx.createBiquadFilter();
    hfFilter.type = 'highpass';
    hfFilter.frequency.value = 150;
    hfFilter.Q.value = 0.707;

    const hrtfGain = ctx.createGain();
    const speakerDistGain = ctx.createGain();
    const speakerGain = ctx.createGain();

    const isSpeakers = this.getOutputTuning().preset === 'speakers';
    hrtfGain.gain.value = isSpeakers ? 0.0 : 1.0;
    speakerGain.gain.value = isSpeakers ? 1.0 : 0.0;

    const makeHrtfPanner = () => {
      const p = ctx.createPanner();
      p.panningModel = 'HRTF';
      p.distanceModel = 'inverse';
      p.refDistance = 1.0;
      p.maxDistance = 20.0;
      p.rolloffFactor = 1.0;
      return p;
    };

    const reverbSend = ctx.createGain();
    reverbSend.gain.value = 0.18;

    const analyser = ctx.createAnalyser();
    analyser.fftSize = 512;
    analyser.smoothingTimeConstant = 0.72;

    // Shared input chain: gain -> presence -> air
    gain.connect(presenceFilter);
    presenceFilter.connect(airFilter);

    // Low-end bypass stays inside the HRTF branch (never double-played in Speakers mode)
    airFilter.connect(lfFilter);
    lfFilter.connect(hrtfGain);

    const hrtfPanners: PannerNode[] = [];
    const speakerPanners: StereoPannerNode[] = [];
    let splitter: ChannelSplitterNode | null = null;
    let spkSplitter: ChannelSplitterNode | null = null;
    let hrtfLeftGain: GainNode | null = null;
    let hrtfRightGain: GainNode | null = null;
    let spkLeftGain: GainNode | null = null;
    let spkRightGain: GainNode | null = null;

    if (isWide) {
      // Exact parity dual-virtual-source split: L at az+halfW, R at az-halfW, weight 0.5 each
      splitter = ctx.createChannelSplitter(2);
      airFilter.connect(hfFilter);
      hfFilter.connect(splitter);

      const hLeft = makeHrtfPanner();
      const hRight = makeHrtfPanner();
      hrtfLeftGain = ctx.createGain();
      hrtfRightGain = ctx.createGain();
      hrtfLeftGain.gain.value = 0.5;
      hrtfRightGain.gain.value = 0.5;
      splitter.connect(hLeft, 0);
      splitter.connect(hRight, 1);
      hLeft.connect(hrtfLeftGain);
      hRight.connect(hrtfRightGain);
      hrtfLeftGain.connect(hrtfGain);
      hrtfRightGain.connect(hrtfGain);
      hrtfPanners.push(hLeft, hRight);

      // Speakers branch (NO HRTF): split full-range airFilter output directly
      spkSplitter = ctx.createChannelSplitter(2);
      airFilter.connect(spkSplitter);
      const sLeft = ctx.createStereoPanner();
      const sRight = ctx.createStereoPanner();
      spkLeftGain = ctx.createGain();
      spkRightGain = ctx.createGain();
      spkLeftGain.gain.value = 0.5;
      spkRightGain.gain.value = 0.5;
      spkSplitter.connect(sLeft, 0);
      spkSplitter.connect(sRight, 1);
      sLeft.connect(spkLeftGain);
      sRight.connect(spkRightGain);
      spkLeftGain.connect(speakerDistGain);
      spkRightGain.connect(speakerDistGain);
      speakerPanners.push(sLeft, sRight);
    } else {
      // Narrow / mono: single centered virtual source in both branches
      const hCenter = makeHrtfPanner();
      airFilter.connect(hfFilter);
      hfFilter.connect(hCenter);
      hCenter.connect(hrtfGain);
      hrtfPanners.push(hCenter);

      const sCenter = ctx.createStereoPanner();
      airFilter.connect(sCenter);
      sCenter.connect(speakerDistGain);
      speakerPanners.push(sCenter);
    }

    speakerDistGain.connect(speakerGain);
    hrtfGain.connect(analyser);
    speakerGain.connect(analyser);

    if (this.dryBus) analyser.connect(this.dryBus);
    analyser.connect(reverbSend);
    if (this.convolver) reverbSend.connect(this.convolver);

    const nodes: StemBranchPair = {
      isWideStereo: isWide,
      width,
      gain,
      presenceFilter,
      airFilter,
      lfFilter,
      hfFilter,
      hrtfPanners,
      hrtfGain,
      speakerPanners,
      speakerDistGain,
      speakerGain,
      splitter,
      spkSplitter,
      hrtfLeftGain,
      hrtfRightGain,
      spkLeftGain,
      spkRightGain,
      reverbSend,
      analyser,
      timeData: new Float32Array(analyser.fftSize),
      freqData: new Uint8Array(analyser.frequencyBinCount),
    };
    this.stemNodes.set(id, nodes);
    return nodes;
  }

  private ensureStemNode(id: string): StemBranchPair {
    const existing = this.stemNodes.get(id);
    if (existing) return existing;
    return this.createStemNode(id, 0, false);
  }

  private computeLoudnessBaselines(): void {
    if (this.originalBuffer) {
      const chs: Float32Array[] = [];
      for (let c = 0; c < Math.min(2, this.originalBuffer.numberOfChannels); c++) {
        chs.push(this.originalBuffer.getChannelData(c));
      }
      this.originalLufs = measureIntegratedLufs(chs, this.originalBuffer.sampleRate);
    } else {
      this.originalLufs = null;
    }

    if (this.stemBuffers.size > 0) {
      const first = this.stemBuffers.values().next().value as AudioBuffer;
      const n = Math.min(...Array.from(this.stemBuffers.values()).map((b) => b.length));
      const sumL = new Float32Array(n);
      const sumR = new Float32Array(n);
      for (const buf of this.stemBuffers.values()) {
        const l = buf.getChannelData(0);
        const r = buf.numberOfChannels >= 2 ? buf.getChannelData(1) : l;
        for (let i = 0; i < n; i++) {
          sumL[i] += l[i];
          sumR[i] += r[i];
        }
      }
      this.spatialLufs = measureIntegratedLufs([sumL, sumR], first.sampleRate);
    } else {
      this.spatialLufs = null;
    }
  }

  async loadAudio(originalUrl: string, stems: Record<string, string>): Promise<number> {
    const ctx = this.ensureContext();
    this.stop();

    const fetchDecode = async (url: string): Promise<AudioBuffer> => {
      const resp = await fetch(apiUrl(url));
      if (!resp.ok) throw new Error(`Failed to fetch audio (${resp.status}): ${url}`);
      const arr = await resp.arrayBuffer();
      return ctx.decodeAudioData(arr);
    };

    const orig = await fetchDecode(originalUrl);
    this.originalBuffer = orig;

    this.stemBuffers.clear();
    for (const id of Array.from(this.stemNodes.keys())) {
      this.disposeStemNode(id);
    }

    const entries = await Promise.all(
      Object.entries(stems).map(async ([id, url]) => [id, await fetchDecode(url)] as const)
    );
    this.originalDuration = orig.duration;
    let minStemDur = Infinity;
    for (const [id, buf] of entries) {
      this.stemBuffers.set(id, buf);
      const isStereo = buf.numberOfChannels >= 2;
      const width = isStereo
        ? measureStereoWidth(buf.getChannelData(0), buf.getChannelData(1))
        : 0;
      this.createStemNode(id, width, isStereo);
      if (buf.duration < minStemDur) minStemDur = buf.duration;
    }

    this.duration =
      entries.length > 0 && Number.isFinite(minStemDur) ? minStemDur : orig.duration;
    this.pauseOffset = 0;

    this.computeLoudnessBaselines();
    if (this.lastScene) {
      this.applyScene(this.lastScene);
    }
    return this.duration;
  }

  getOriginalDuration(): number {
    return this.originalDuration;
  }

  isPreviewClip(): boolean {
    return (
      this.stemBuffers.size > 0 &&
      this.originalDuration > 0 &&
      this.originalDuration > this.duration + 0.5
    );
  }

  setLoop(enabled: boolean): void {
    this.loop = enabled;
  }

  getLoop(): boolean {
    return this.loop;
  }

  hasLoadedStems(): boolean {
    return this.stemBuffers.size > 0;
  }

  getDuration(): number {
    return this.duration;
  }

  getCurrentTime(): number {
    if (!this.ctx || !this.isPlaying) return this.pauseOffset;
    const elapsed = this.ctx.currentTime - this.startCtxTime;
    return Math.min(this.duration, this.pauseOffset + elapsed);
  }

  getPlaying(): boolean {
    return this.isPlaying;
  }

  getLatencyMs(): number | null {
    if (!this.ctx) return null;
    const base = typeof this.ctx.baseLatency === 'number' ? this.ctx.baseLatency : 0;
    const out = typeof this.ctx.outputLatency === 'number' ? this.ctx.outputLatency : 0;
    const workletMs = this.workletActive ? LIMITER_LOOKAHEAD_MS : 0;
    const total = (base + out) * 1000 + workletMs;
    return total > 0
      ? Math.round(total)
      : Math.round((256 / this.ctx.sampleRate) * 1000 + workletMs);
  }

  getLimiterTelemetry(): LimiterTelemetry {
    return {
      grDb: this.limiterGrDb,
      truePeakDb: this.limiterTruePeakDb,
      workletActive: this.workletActive,
    };
  }

  getDetailTelemetry(): DetailTelemetry {
    return {
      liftDb: this.detailLiftDb,
      workletActive: this.detailWorkletActive,
    };
  }

  getEqHeadroomInfo(): { peakDb: number; headroomDb: number } {
    return { peakDb: this.lastEqPeakDb, headroomDb: this.lastEqHeadroomDb };
  }

  getLoudnessInfo(): LoudnessInfo {
    return {
      originalLufs: this.originalLufs,
      spatialLufs: this.spatialLufs,
      abTrimDb: this.lastAbTrimDb,
      lufsMatchEnabled: this.getOutputTuning().lufs_match_ab,
    };
  }

  async play(offsetSeconds?: number): Promise<void> {
    const ctx = this.ensureContext();
    if (ctx.state === 'suspended') {
      await ctx.resume();
    }
    if (typeof offsetSeconds === 'number') {
      this.pauseOffset = Math.max(0, Math.min(this.duration, offsetSeconds));
    }
    if (this.pauseOffset >= this.duration && this.duration > 0) {
      this.pauseOffset = 0;
    }
    this.stopSourcesOnly();
    const myPlayId = ++this.playId;

    const startAt = ctx.currentTime + 0.03;
    const started: AudioBufferSourceNode[] = [];
    let endTrackerNode: AudioBufferSourceNode | null = null;
    let endTrackerDur = Infinity;

    if (this.originalBuffer && this.originalBus) {
      const src = ctx.createBufferSource();
      src.buffer = this.originalBuffer;
      src.connect(this.originalBus);
      const offset = Math.min(this.pauseOffset, Math.max(0, this.originalBuffer.duration - 0.01));
      src.start(startAt, offset, Math.max(0.01, this.duration - this.pauseOffset));
      started.push(src);
      if (this.stemBuffers.size === 0) {
        endTrackerNode = src;
        endTrackerDur = this.originalBuffer.duration;
      }
    }

    for (const [id, buf] of this.stemBuffers.entries()) {
      const node = this.ensureStemNode(id);
      const src = ctx.createBufferSource();
      src.buffer = buf;
      src.connect(node.gain);
      const offset = Math.min(this.pauseOffset, Math.max(0, buf.duration - 0.01));
      src.start(startAt, offset, Math.max(0.01, this.duration - this.pauseOffset));
      started.push(src);
      if (buf.duration < endTrackerDur) {
        endTrackerDur = buf.duration;
        endTrackerNode = src;
      }
    }

    if (started.length === 0) return;

    this.activeSources = started;
    this.startCtxTime = startAt;
    this.isPlaying = true;
    if (endTrackerNode) {
      endTrackerNode.onended = () => {
        if (myPlayId !== this.playId || !this.isPlaying) return;
        if (this.getCurrentTime() >= this.duration - 0.12) {
          if (this.loop) {
            this.pauseOffset = 0;
            void this.play(0);
          } else {
            this.isPlaying = false;
            this.pauseOffset = 0;
          }
        }
      };
    }
  }

  pause(): void {
    if (!this.isPlaying) return;
    this.pauseOffset = this.getCurrentTime();
    this.stopSourcesOnly();
    this.isPlaying = false;
  }

  seek(seconds: number): void {
    const clamped = Math.max(0, Math.min(this.duration, seconds));
    const wasPlaying = this.isPlaying;
    this.pauseOffset = clamped;
    if (wasPlaying) {
      void this.play(clamped);
    }
  }

  stop(): void {
    this.stopSourcesOnly();
    this.isPlaying = false;
    this.pauseOffset = 0;
  }

  private stopSourcesOnly(): void {
    this.playId++;
    for (const src of this.activeSources) {
      src.onended = null;
      try {
        src.stop();
      } catch {
        // Already stopped
      }
      src.disconnect();
    }
    this.activeSources = [];
  }

  setAbMode(mode: AbMode): void {
    this.abMode = mode;
    this.applyAbCrossfade(mode, 0.08);
  }

  private applyAbCrossfade(mode: AbMode, rampSeconds: number): void {
    if (!this.ctx || !this.originalBus || !this.spatialBus) return;
    const now = this.ctx.currentTime;
    const spatialAmt = Math.max(0, Math.min(1, this.lastScene?.spatial_amount ?? 0.7));
    const lufsMatch = this.getOutputTuning().lufs_match_ab;

    const { origScale, spatScale, trimDb } = computeAbMatchScales(
      this.originalLufs,
      this.spatialLufs,
      lufsMatch
    );
    this.lastAbTrimDb = trimDb;

    const origTarget =
      mode === 'original'
        ? origScale
        : this.stemBuffers.size > 0
          ? (1.0 - spatialAmt) * origScale
          : origScale;
    const spatTarget = mode === 'spatial' ? spatialAmt * spatScale : 0.0;
    this.originalBus.gain.cancelScheduledValues(now);
    this.spatialBus.gain.cancelScheduledValues(now);
    this.originalBus.gain.setTargetAtTime(origTarget, now, rampSeconds / 3);
    this.spatialBus.gain.setTargetAtTime(spatTarget, now, rampSeconds / 3);
  }

  setMasterMuted(muted: boolean): void {
    this.masterMuted = muted;
    if (!this.ctx || !this.masterGain) return;
    this.masterGain.gain.setTargetAtTime(muted ? 0 : 1, this.ctx.currentTime, 0.02);
  }

  getMasterMuted(): boolean {
    return this.masterMuted;
  }

  setHeadPose(pose: HeadPose): void {
    this.headPose = pose;
    if (this.lastScene && this.getOutputTuning().preset !== 'speakers') {
      this.updateObjectSpatialization(this.lastScene);
    }
  }

  applyScene(scene: AuralixScene): void {
    this.lastScene = scene;
    if (!this.ctx) return;
    this.updateRoom(scene.room);
    if (scene.detail) this.updateDetail(scene.detail);
    this.updateOutputEq(scene.output_tuning ?? DEFAULT_OUTPUT_TUNING);
    this.updateObjectSpatialization(scene);
    this.applyAbCrossfade(this.abMode, 0.05);
  }

  private updateDetail(detail: DetailConfig): void {
    if (!this.detailWorklet) return;
    this.detailWorklet.port.postMessage({
      enabled: detail.enabled,
      amount: detail.amount,
      gateThresholdDb: detail.gate_threshold_db,
      sideBoostEnabled: detail.side_boost_enabled,
    });
  }

  private updateOutputEq(tuning: OutputTuningConfig): void {
    if (!this.ctx || !this.eqPreGain) return;
    const now = this.ctx.currentTime;

    if (tuning.eq_bypass) {
      this.lastEqPeakDb = 0;
      this.lastEqHeadroomDb = 0;
      this.eqPreGain.gain.setTargetAtTime(1.0, now, 0.015);
      for (const f of this.eqFilters) {
        f.gain.setTargetAtTime(0.0, now, 0.015);
      }
      return;
    }

    const preamp = tuning.is_autoeq ? tuning.autoeq_preamp_db : null;
    const { peakDb, headroomDb } = computeEqPeakAndHeadroomDb(
      tuning.bands,
      this.ctx.sampleRate,
      preamp
    );
    this.lastEqPeakDb = peakDb;
    this.lastEqHeadroomDb = headroomDb;
    this.eqPreGain.gain.setTargetAtTime(Math.pow(10, headroomDb / 20), now, 0.015);

    for (let i = 0; i < this.eqFilters.length; i++) {
      const f = this.eqFilters[i];
      const band = tuning.bands[i];
      if (!band || !band.enabled) {
        f.gain.setTargetAtTime(0.0, now, 0.015);
      } else {
        if (f.type !== band.type) f.type = band.type;
        f.frequency.setTargetAtTime(band.freq_hz, now, 0.015);
        f.Q.setTargetAtTime(band.q, now, 0.015);
        f.gain.setTargetAtTime(band.gain_db, now, 0.015);
      }
    }
  }

  private updateRoom(room: RoomConfig): void {
    if (!this.ctx || !this.dryBus || !this.wetBus || !this.convolver) return;
    const now = this.ctx.currentTime;
    if (!room.enabled) {
      this.dryBus.gain.setTargetAtTime(1.0, now, 0.05);
      this.wetBus.gain.setTargetAtTime(0.0, now, 0.05);
      return;
    }
    const key = `${room.size.toFixed(2)}_${room.damping.toFixed(2)}`;
    if (key !== this.lastRoomKey) {
      this.lastRoomKey = key;
      this.convolver.buffer = buildReverbIR(this.ctx, room.size, room.damping);
    }
    const wet = Math.max(0, Math.min(1, room.wet_mix));
    this.dryBus.gain.setTargetAtTime(Math.sqrt(1 - wet * 0.5), now, 0.05);
    this.wetBus.gain.setTargetAtTime(wet, now, 0.05);
  }

  private updateObjectSpatialization(scene: AuralixScene): void {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;
    const anySolo = scene.objects.some((o) => o.solo);
    const preset: OutputPreset = scene.output_tuning?.preset ?? 'headphones';
    const isSpeakers = preset === 'speakers';

    for (const obj of scene.objects) {
      const node = this.stemNodes.get(obj.id);
      if (!node) continue;

      const audible = anySolo ? obj.solo && !obj.mute : !obj.mute;
      node.gain.gain.setTargetAtTime(audible ? obj.gain : 0.0, now, 0.025);

      // Zero-click ~60 ms crossfade between HRTF and Speakers branches
      node.hrtfGain.gain.setTargetAtTime(isSpeakers ? 0.0 : 1.0, now, 0.02);
      node.speakerGain.gain.setTargetAtTime(isSpeakers ? 1.0 : 0.0, now, 0.02);

      // Head tracking rotates soundfield on Headphones/Earbuds only; Speakers stay fixed
      const hrtfPos = rotateInverseHeadPose(
        obj.position,
        this.headPose.yaw,
        this.headPose.pitch,
        this.headPose.roll
      );
      const hrtfSph = cartesianToSpherical(hrtfPos);
      const spkSph = cartesianToSpherical(obj.position);

      // Shared dual-virtual-source split angles
      const hrtfAngles = computeStereoSplitAngles(hrtfSph.azimuthDeg, node.isWideStereo ? node.width : 0);
      const spkAngles = computeStereoSplitAngles(spkSph.azimuthDeg, node.isWideStereo ? node.width : 0);

      for (let i = 0; i < node.hrtfPanners.length; i++) {
        const p = node.hrtfPanners[i];
        const azRad = ((hrtfAngles[i]?.azimuthDeg ?? hrtfSph.azimuthDeg) * Math.PI) / 180;
        const elRad = (hrtfSph.elevationDeg * Math.PI) / 180;
        const d = Math.max(0.25, hrtfSph.distanceM);
        const horiz = d * Math.cos(elRad);
        const x = -horiz * Math.sin(azRad);
        const y = d * Math.sin(elRad);
        const z = -horiz * Math.cos(azRad);
        if (p.positionX) {
          p.positionX.setTargetAtTime(x, now, 0.02);
          p.positionY.setTargetAtTime(y, now, 0.02);
          p.positionZ.setTargetAtTime(z, now, 0.02);
        } else {
          p.setPosition(x, y, z);
        }
      }

      // Speakers branch: exact equal-power pan + inverse-distance volume
      for (let i = 0; i < node.speakerPanners.length; i++) {
        const pan = azimuthToStereoPan(spkAngles[i]?.azimuthDeg ?? spkSph.azimuthDeg);
        node.speakerPanners[i].pan.setTargetAtTime(pan, now, 0.02);
      }
      const distGain = distanceAttenuationGain(spkSph.distanceM, 1.0, 0.25);
      node.speakerDistGain.gain.setTargetAtTime(distGain, now, 0.02);

      // Gentle air absorption matching Python filters.py (> 4.0 m)
      const activeDist = isSpeakers ? spkSph.distanceM : hrtfSph.distanceM;
      const t = Math.max(0, Math.min(1, (activeDist - 4.0) / 14.0));
      const cutoff = obj.distance_zone === 'off' ? 20000 : 20000 * Math.pow(7500 / 20000, t);
      node.airFilter.frequency.setTargetAtTime(cutoff, now, 0.03);

      // Per-object distance-zone reverb send (Off / Near / Mid / Far)
      const zoneWet = ZONE_WET_SEND[obj.distance_zone ?? 'mid'] ?? 0.18;
      node.reverbSend.gain.setTargetAtTime(zoneWet, now, 0.04);

      // Dialogue presence shelf on vocals/speech (Film & Podcast modes)
      const isVocals = (obj.role ?? obj.id).toLowerCase() === 'vocals';
      const dlgAmt = isVocals ? Math.max(0, Math.min(1, scene.dialogue_enhance ?? 0)) : 0;
      node.presenceFilter.gain.setTargetAtTime(dlgAmt * 3.2, now, 0.04);
    }
  }

  getStemRms(id: string): number {
    const node = this.stemNodes.get(id);
    if (!node || !this.isPlaying) return 0;
    node.analyser.getFloatTimeDomainData(node.timeData);
    let sum = 0;
    for (let i = 0; i < node.timeData.length; i++) {
      sum += node.timeData[i] * node.timeData[i];
    }
    return Math.sqrt(sum / node.timeData.length);
  }

  getStemWaveform(id: string): Float32Array | null {
    const node = this.stemNodes.get(id);
    if (!node) return null;
    node.analyser.getFloatTimeDomainData(node.timeData);
    return node.timeData;
  }

  getStemSpectrum(id: string): Uint8Array | null {
    const node = this.stemNodes.get(id);
    if (!node) return null;
    node.analyser.getByteFrequencyData(node.freqData);
    return node.freqData;
  }

  getMasterLevel(): { rms: number; peak: number } {
    if (!this.masterAnalyser || !this.isPlaying) return { rms: 0, peak: 0 };
    this.masterAnalyser.getFloatTimeDomainData(this.masterTimeData);
    let sum = 0;
    let peak = 0;
    for (let i = 0; i < this.masterTimeData.length; i++) {
      const v = this.masterTimeData[i];
      sum += v * v;
      const a = Math.abs(v);
      if (a > peak) peak = a;
    }
    return { rms: Math.sqrt(sum / this.masterTimeData.length), peak };
  }

  dispose(): void {
    this.stop();
    for (const id of Array.from(this.stemNodes.keys())) {
      this.disposeStemNode(id);
    }
    if (this.detailWorklet) {
      try {
        this.detailWorklet.disconnect();
      } catch {
        // Ignore
      }
      this.detailWorklet = null;
    }
    if (this.limiterWorklet) {
      try {
        this.limiterWorklet.disconnect();
      } catch {
        // Ignore
      }
      this.limiterWorklet = null;
    }
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
  }
}
