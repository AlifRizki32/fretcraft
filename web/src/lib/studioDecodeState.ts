/**
 * Pure File Studio pass-1 cache, CQT flattening, and fast `< 20 ms` vocab-tier re-decode
 * orchestration helpers (Stage 06O).
 */

import { NUM_CQT_BINS, stateBassToHarte, stateBassToSymbol } from './chordMath';
import type {
  AutoCapoSummary,
  OptimizationProfileId,
  StudioAnalysisResult,
  StudioSegment,
  StudioVocabModeId,
  TuningId,
  VoicingData,
} from '../types/fretcraft';

export const DEFAULT_STUDIO_VOCAB_MODE: StudioVocabModeId = 'pro';

export const STUDIO_VOCAB_MODES: readonly StudioVocabModeId[] = [
  'simple',
  'standard',
  'pro',
] as const;

export interface RawStudioDecodedSegment {
  state: number;
  start_frame: number;
  duration: number;
  bass: number | null;
}

export interface RawStudioDecodeResult {
  total_score: number;
  frame_states: number[];
  segments: RawStudioDecodedSegment[];
}

export interface StudioPass1Cache {
  fileName: string;
  durationSec: number;
  sampleRateHz: number;
  numFrames: number;
  meanTuningCents: number;
  hopSec: number;
  chordLpFlat: Float32Array;
  bassLpFlat: Float32Array;
  boundaryProbs: Float32Array;
  rawLogCqtFlat: Float32Array;
  dspMs: number;
  inferMs: number;
  tuning: TuningId;
  profile: OptimizationProfileId;
  capo: number | 'auto';
  vocabMode: StudioVocabModeId;
  inputActiveRmsDb?: number;
  inputAppliedGainDb?: number;
}

export type StudioSongDecodeFn = (
  chordLpFlat: Float32Array,
  bassLpFlat: Float32Array,
  boundaryProbs: Float32Array,
  rawLogCqtFlat: Float32Array,
  hopSec: number,
  vocabMode: StudioVocabModeId
) => RawStudioDecodeResult;

export type StudioVoicingSolveFn = (
  segSpecs: Array<{ state: number; bass: number | null }>,
  tuning: TuningId,
  profile: OptimizationProfileId,
  capoChoice: number | 'auto'
) => {
  activeCapo: number;
  totalCost: number;
  voicings: Array<VoicingData | null>;
  autoCapo: AutoCapoSummary;
};

/**
 * Packs `T` per-frame raw 1.0x `log1p` CQT arrays (`144` bins each) into a contiguous
 * `Float32Array(T * numBins)` for `decode_studio_song_wasm`.
 */
export function flattenRawLogCqtFrames(
  frames: ReadonlyArray<ArrayLike<number>>,
  numBins = NUM_CQT_BINS
): Float32Array {
  const flat = new Float32Array(frames.length * numBins);
  for (let t = 0; t < frames.length; t++) {
    const src = frames[t];
    const base = t * numBins;
    const copyLen = Math.min(numBins, src.length);
    for (let b = 0; b < copyLen; b++) {
      flat[base + b] = src[b];
    }
  }
  return flat;
}

/**
 * Runs Stage 06O Rust/WASM song decoding + ergonomic voicing DP over pass-1 buffers
 * and constructs a `StudioAnalysisResult` (keeping `fretcraft.studio.export.v1.2` compatible).
 */
export function buildStudioAnalysisResult(params: {
  cache: StudioPass1Cache;
  vocabMode: StudioVocabModeId;
  tuning: TuningId;
  profile: OptimizationProfileId;
  capo: number | 'auto';
  decodeSong: StudioSongDecodeFn;
  solveVoicings: StudioVoicingSolveFn;
  includePass1Timings: boolean;
  wallStartMs?: number;
  nowMs?: () => number;
  onStage?: (stage: 'hsmm' | 'voicing') => void;
}): StudioAnalysisResult {
  const {
    cache,
    vocabMode,
    tuning,
    profile,
    capo,
    decodeSong,
    solveVoicings,
    includePass1Timings,
    wallStartMs,
    onStage,
  } = params;
  const now = params.nowMs ?? (() => performance.now());

  onStage?.('hsmm');
  const tDec0 = now();
  const decoded: RawStudioDecodeResult =
    cache.numFrames > 0
      ? decodeSong(
          cache.chordLpFlat,
          cache.bassLpFlat,
          cache.boundaryProbs,
          cache.rawLogCqtFlat,
          cache.hopSec,
          vocabMode
        )
      : { total_score: 0, frame_states: [], segments: [] };
  const tDec1 = now();

  onStage?.('voicing');
  const tVoic0 = now();
  const segSpecs = decoded.segments.map((seg) => ({
    state: seg.state,
    bass: seg.bass ?? null,
  }));
  const solved = solveVoicings(segSpecs, tuning, profile, capo);
  const tVoic1 = now();

  const segments: StudioSegment[] = decoded.segments.map((seg, idx) => {
    const bass = seg.bass ?? null;
    const startSec = seg.start_frame * cache.hopSec;
    const endSec = Math.min(cache.durationSec, (seg.start_frame + seg.duration) * cache.hopSec);
    return {
      index: idx,
      startFrame: seg.start_frame,
      durationFrames: seg.duration,
      startSec,
      endSec: Math.max(startSec, endSec),
      state: seg.state,
      bass,
      symbol: stateBassToSymbol(seg.state, bass),
      harte: stateBassToHarte(seg.state, bass),
      voicing: solved.voicings[idx],
    };
  });

  const dspMs = includePass1Timings ? cache.dspMs : 0;
  const inferMs = includePass1Timings ? cache.inferMs : 0;
  const hsmmMs = Math.max(0, tDec1 - tDec0);
  const voicingMs = Math.max(0, tVoic1 - tVoic0);
  const totalMs =
    includePass1Timings && wallStartMs !== undefined
      ? Math.max(0, now() - wallStartMs)
      : dspMs + inferMs + hsmmMs + voicingMs;
  const rtf = cache.durationSec > 0 ? totalMs / 1000 / cache.durationSec : 0;

  return {
    fileName: cache.fileName,
    durationSec: cache.durationSec,
    sampleRateHz: cache.sampleRateHz,
    numFrames: cache.numFrames,
    meanTuningCents: cache.meanTuningCents,
    tuning,
    profile,
    activeCapo: solved.activeCapo,
    totalVoicingCost: solved.totalCost,
    segments,
    autoCapo: solved.autoCapo,
    vocabMode,
    ...(cache.inputActiveRmsDb !== undefined ? { inputActiveRmsDb: cache.inputActiveRmsDb } : {}),
    ...(cache.inputAppliedGainDb !== undefined
      ? { inputAppliedGainDb: cache.inputAppliedGainDb }
      : {}),
    timings: {
      dspMs: Number(dspMs.toFixed(1)),
      inferMs: Number(inferMs.toFixed(1)),
      hsmmMs: Number(hsmmMs.toFixed(1)),
      voicingMs: Number(voicingMs.toFixed(1)),
      totalMs: Number(totalMs.toFixed(1)),
      rtf: Number(rtf.toFixed(4)),
    },
  };
}

/**
 * Re-decodes a previously analyzed song from cached pass-1 buffers (zero ONNX inference)
 * when the user switches File Studio chord detail tier (`simple` / `standard` / `pro`).
 */
export function redecodeCachedStudioSong(params: {
  cache: StudioPass1Cache | null;
  vocabMode: StudioVocabModeId;
  tuning?: TuningId;
  profile?: OptimizationProfileId;
  capo?: number | 'auto';
  decodeSong: StudioSongDecodeFn;
  solveVoicings: StudioVoicingSolveFn;
  nowMs?: () => number;
}): { result: StudioAnalysisResult; nextCache: StudioPass1Cache } {
  const { cache, vocabMode, decodeSong, solveVoicings, nowMs } = params;
  if (!cache) {
    throw new Error('No cached File Studio analysis available for re-decode.');
  }
  const tuning = params.tuning ?? cache.tuning;
  const profile = params.profile ?? cache.profile;
  const capo = params.capo ?? cache.capo;

  const result = buildStudioAnalysisResult({
    cache,
    vocabMode,
    tuning,
    profile,
    capo,
    decodeSong,
    solveVoicings,
    includePass1Timings: false,
    nowMs,
  });

  const nextCache: StudioPass1Cache = {
    ...cache,
    tuning,
    profile,
    capo,
    vocabMode,
  };
  return { result, nextCache };
}
