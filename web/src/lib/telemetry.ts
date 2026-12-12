/**
 * Lightweight runtime telemetry hook (`window.__FRETCRAFT_TELEMETRY__`) exposing live
 * RTF, DSP/ONNX latency, queue depth, audio onset arrival timestamps, and chord transition
 * DOM timestamps for Stage 06B Playwright E2E benchmarks (`latency_e2e_ms` & Mobile 4x).
 */

import type { LiveChordUpdate, LoadedModelStatus, ViterbiLag } from '../types/fretcraft';

export interface ChordTransitionEvent {
  perfMs: number;
  frameIndex: number;
  kind: 'tentative' | 'committed';
  symbol: string;
  harte: string;
  confidence: number;
  viterbiLag: ViterbiLag;
}

export interface AudioOnsetEvent {
  perfMs: number;
  dbfs: number;
}

export interface DomChordPaintEvent {
  perfMs: number;
  kind: 'tentative' | 'committed';
  symbol: string;
  viterbiLag: ViterbiLag;
}

export interface FretCraftTelemetryState {
  version: string;
  modelReady: boolean;
  track: string;
  precision: string;
  commitSha: string;
  crossOriginIsolated: boolean;
  ortNumThreads: number;
  ortProxy: boolean;
  viterbiLag: ViterbiLag;
  latest: {
    rtf: number;
    infer_ms: number;
    dsp_ms: number;
    queue_depth: number;
    tuning_cents: number;
    tentative_symbol: string;
    committed_symbol: string;
    updated_at_perf_ms: number;
  };
  samples: Array<{
    perf_ms: number;
    rtf: number;
    infer_ms: number;
    dsp_ms: number;
    queue_depth: number;
  }>;
  audioOnsets: AudioOnsetEvent[];
  chordChanges: ChordTransitionEvent[];
  domUpdates: DomChordPaintEvent[];
  reset: () => void;
}

declare global {
  interface Window {
    __FRETCRAFT_TELEMETRY__?: FretCraftTelemetryState;
  }
}

const MAX_SAMPLES = 600;
const MAX_EVENTS = 250;

let lastTentativeSymbol = 'N';
let lastCommittedSymbol = 'N';
let onsetArmed = true;
let lastOnsetPerfMs = -1e9;

export function initTelemetryHook(): FretCraftTelemetryState {
  if (typeof window === 'undefined') {
    throw new Error('Telemetry hook requires browser window');
  }
  if (!window.__FRETCRAFT_TELEMETRY__) {
    const state: FretCraftTelemetryState = {
      version: '1.2.0',
      modelReady: false,
      track: 'B',
      precision: 'int8',
      commitSha: '',
      crossOriginIsolated: Boolean(globalThis.crossOriginIsolated),
      ortNumThreads: 1,
      ortProxy: false,
      viterbiLag: 2,
      latest: {
        rtf: 0,
        infer_ms: 0,
        dsp_ms: 0,
        queue_depth: 0,
        tuning_cents: 0,
        tentative_symbol: 'N',
        committed_symbol: 'N',
        updated_at_perf_ms: 0,
      },
      samples: [],
      audioOnsets: [],
      chordChanges: [],
      domUpdates: [],
      reset() {
        state.samples.length = 0;
        state.audioOnsets.length = 0;
        state.chordChanges.length = 0;
        state.domUpdates.length = 0;
        lastTentativeSymbol = 'N';
        lastCommittedSymbol = 'N';
        onsetArmed = true;
        lastOnsetPerfMs = -1e9;
      },
    };
    window.__FRETCRAFT_TELEMETRY__ = state;
  }
  return window.__FRETCRAFT_TELEMETRY__;
}

export function syncTelemetryModelStatus(status: LoadedModelStatus, viterbiLag: ViterbiLag): void {
  if (typeof window === 'undefined') return;
  const t = initTelemetryHook();
  t.modelReady = status.ready;
  t.track = status.track;
  t.precision = status.precision;
  t.commitSha = status.commitSha;
  t.crossOriginIsolated = status.ortConfig.crossOriginIsolated;
  t.ortNumThreads = status.ortConfig.numThreads;
  t.ortProxy = status.ortConfig.proxy;
  t.viterbiLag = viterbiLag;
}

/**
 * Tracks acoustic onset arrivals at the AudioWorklet boundary using hysteresis
 * (`< -38 dBFS` re-arms, `> -22 dBFS` fires once per chord attack >= 400 ms apart).
 */
export function recordAudioChunkLevel(dbfs: number): void {
  if (typeof window === 'undefined') return;
  const t = initTelemetryHook();
  const now = performance.now();
  if (dbfs < -38) {
    onsetArmed = true;
    return;
  }
  if (onsetArmed && dbfs > -22 && now - lastOnsetPerfMs >= 400) {
    onsetArmed = false;
    lastOnsetPerfMs = now;
    t.audioOnsets.push({ perfMs: now, dbfs: Number(dbfs.toFixed(2)) });
    if (t.audioOnsets.length > MAX_EVENTS) {
      t.audioOnsets.splice(0, t.audioOnsets.length - MAX_EVENTS);
    }
  }
}

export function recordDomChordPaint(
  kind: 'tentative' | 'committed',
  symbol: string,
  viterbiLag: ViterbiLag
): void {
  if (typeof window === 'undefined') return;
  const t = initTelemetryHook();
  t.domUpdates.push({
    perfMs: performance.now(),
    kind,
    symbol,
    viterbiLag,
  });
  if (t.domUpdates.length > MAX_EVENTS) {
    t.domUpdates.splice(0, t.domUpdates.length - MAX_EVENTS);
  }
}

export function recordLiveTelemetry(update: LiveChordUpdate): void {
  if (typeof window === 'undefined') return;
  const t = initTelemetryHook();
  const now = performance.now();

  t.latest.rtf = update.rtf;
  t.latest.infer_ms = update.inferMs;
  t.latest.dsp_ms = update.dspMs;
  t.latest.queue_depth = update.queueDepth;
  t.latest.tuning_cents = update.tuningCents;
  t.latest.tentative_symbol = update.tentativeSymbol;
  if (update.committed) {
    t.latest.committed_symbol = update.committed.symbol;
  }
  t.latest.updated_at_perf_ms = now;

  t.samples.push({
    perf_ms: now,
    rtf: update.rtf,
    infer_ms: update.inferMs,
    dsp_ms: update.dspMs,
    queue_depth: update.queueDepth,
  });
  if (t.samples.length > MAX_SAMPLES) {
    t.samples.splice(0, t.samples.length - MAX_SAMPLES);
  }

  if (update.tentativeSymbol !== lastTentativeSymbol) {
    lastTentativeSymbol = update.tentativeSymbol;
    t.chordChanges.push({
      perfMs: now,
      frameIndex: update.frameIndex,
      kind: 'tentative',
      symbol: update.tentativeSymbol,
      harte: update.tentativeHarte,
      confidence: update.tentativeConfidence,
      viterbiLag: t.viterbiLag,
    });
  }

  if (update.committed && update.committed.symbol !== lastCommittedSymbol) {
    lastCommittedSymbol = update.committed.symbol;
    t.chordChanges.push({
      perfMs: now,
      frameIndex: update.committed.frameIndex,
      kind: 'committed',
      symbol: update.committed.symbol,
      harte: update.committed.harte,
      confidence: update.tentativeConfidence,
      viterbiLag: t.viterbiLag,
    });
  }

  if (t.chordChanges.length > MAX_EVENTS) {
    t.chordChanges.splice(0, t.chordChanges.length - MAX_EVENTS);
  }
}
