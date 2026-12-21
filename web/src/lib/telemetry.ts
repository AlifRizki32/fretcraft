/**
 * Lightweight runtime telemetry hook (`window.__FRETCRAFT_TELEMETRY__`) exposing live
 * RTF, DSP/ONNX latency, queue depth, Anti-Noise Log-HPS gate metrics, audio onset arrival
 * timestamps, and chord transition DOM timestamps for Stage 06B/06C Playwright E2E benchmarks.
 */

import { DEFAULT_MODEL_GENERATION, resolveModelPinForMode } from './cdnPins';
import type {
  AppMode,
  AutoCalPhaseId,
  LiveChordUpdate,
  LiveDetectionModeId,
  LiveDiagnostic4WayReport,
  LiveStabilityPresetId,
  LiveVocabModeId,
  LoadedModelStatus,
  ModelGeneration,
  ModelVariantId,
  TwoStageStateId,
  ViterbiLag,
} from '../types/fretcraft';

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

export interface FretCraftTelemetrySample {
  perf_ms: number;
  frame_index: number;
  timestamp_sec: number;
  rtf: number;
  infer_ms: number;
  dsp_ms: number;
  queue_depth: number;
  gate_open: boolean;
  rms_db: number;
  agc_gain_db: number;
  harmonicity_score: number;
  spectral_flatness: number;
  auto_cal_phase?: AutoCalPhaseId;
  manual_override?: boolean;
  stability_preset: LiveStabilityPresetId;
  stability_enabled: boolean;
  vocab_mode: LiveVocabModeId;
  detection_mode: LiveDetectionModeId;
  stage_state: TwoStageStateId;
  newly_verified: boolean;
  verify_seq: number;
  reset_gen: number;
  verified_confidence: number;
  chroma_agreement: number;
  rejected_count: number;
  reject_code?: string;
  reject_seq?: number;
  cycle_hops?: number;
  cycle_restarts?: number;
  watchdog_count?: number;
  last_rearm?: string;
  verify_path?: string;
  quality_path?: string;
  slash_enabled?: boolean;
  eval_candidate?: string;
  eval_p_root?: number;
  eval_margin?: number;
  eval_consistency?: number;
  eval_chroma_sim?: number;
  eval_in_chord_energy?: number;
  eval_peak_rms_db?: number;
  eval_fused_post?: number;
  last_reject_reason?: string;
  polyphony_neff: number;
  solo_likely: boolean;
  transient_hold_active: boolean;
  confirm_streak: number;
  smoothed_margin: number;
  spurious_flip_count: number;
  suppressed_flicker_count: number;
  tuning_cents: number;
  tentative_symbol: string;
  committed_symbol: string;
}

export interface FretCraftTelemetryState {
  version: string;
  modelReady: boolean;
  track: string;
  precision: string;
  generation?: ModelGeneration;
  liveVariant?: ModelVariantId;
  studioVariant?: ModelVariantId;
  liveLookahead?: number;
  studioLookahead?: number;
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
    gate_open: boolean;
    rms_db: number;
    agc_gain_db: number;
    harmonicity_score: number;
    spectral_flatness: number;
    noise_floor_db: number;
    auto_cal_phase?: AutoCalPhaseId;
    manual_override?: boolean;
    stability_preset: LiveStabilityPresetId;
    stability_enabled: boolean;
    vocab_mode: LiveVocabModeId;
    detection_mode: LiveDetectionModeId;
    stage_state: TwoStageStateId;
    verified_confidence: number;
    chroma_agreement: number;
    rejected_count: number;
    polyphony_neff: number;
    solo_likely: boolean;
    transient_hold_active: boolean;
    confirm_streak: number;
    smoothed_margin: number;
    spurious_flip_count: number;
    suppressed_flicker_count: number;
    tentative_symbol: string;
    committed_symbol: string;
    updated_at_perf_ms: number;
  };
  samples: FretCraftTelemetrySample[];
  audioOnsets: AudioOnsetEvent[];
  chordChanges: ChordTransitionEvent[];
  domUpdates: DomChordPaintEvent[];
  lastDiagnosticReport: LiveDiagnostic4WayReport | null;
  lastDiagnosticTrace?: string;
  diagnosePcm?: (samples: Float32Array, sampleRate: number) => Promise<LiveDiagnostic4WayReport>;
  reset: () => void;
}

declare global {
  interface Window {
    __FRETCRAFT_TELEMETRY__?: FretCraftTelemetryState;
  }
}

const MAX_SAMPLES = 1500;
const MAX_EVENTS = 300;

let lastTentativeSymbol = 'N';
let lastCommittedSymbol = 'N';
let onsetArmed = true;
let lastOnsetPerfMs = -1e9;
let recentFloorDb = -54.0;
let recentPeakDb = -54.0;

export function initTelemetryHook(): FretCraftTelemetryState {
  if (typeof window === 'undefined') {
    throw new Error('Telemetry hook requires browser window');
  }
  if (!window.__FRETCRAFT_TELEMETRY__) {
    const defaultLivePin = resolveModelPinForMode('live', DEFAULT_MODEL_GENERATION, 'B', 'int8');
    const defaultStudioPin = resolveModelPinForMode('studio', DEFAULT_MODEL_GENERATION, 'B', 'int8');
    const state: FretCraftTelemetryState = {
      version: '1.3.0',
      modelReady: false,
      track: 'B',
      precision: 'int8',
      generation: DEFAULT_MODEL_GENERATION,
      liveVariant: defaultLivePin.variant,
      studioVariant: defaultStudioPin.variant,
      liveLookahead: defaultLivePin.lookahead,
      studioLookahead: defaultStudioPin.lookahead,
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
        gate_open: false,
        rms_db: -120,
        agc_gain_db: 0,
        harmonicity_score: 0,
        spectral_flatness: 1,
        noise_floor_db: -54,
        stability_preset: 'balanced',
        stability_enabled: true,
        vocab_mode: 'simple',
        detection_mode: 'two_stage',
        stage_state: 'idle',
        verified_confidence: 0,
        chroma_agreement: 0,
        rejected_count: 0,
        polyphony_neff: 1,
        solo_likely: false,
        transient_hold_active: false,
        confirm_streak: 0,
        smoothed_margin: 0,
        spurious_flip_count: 0,
        suppressed_flicker_count: 0,
        tentative_symbol: 'N',
        committed_symbol: 'N',
        updated_at_perf_ms: 0,
      },
      samples: [],
      audioOnsets: [],
      chordChanges: [],
      domUpdates: [],
      lastDiagnosticReport: null,
      lastDiagnosticTrace: undefined,
      reset() {
        state.samples.length = 0;
        state.audioOnsets.length = 0;
        state.chordChanges.length = 0;
        state.domUpdates.length = 0;
        lastTentativeSymbol = 'N';
        lastCommittedSymbol = 'N';
        onsetArmed = true;
        lastOnsetPerfMs = -1e9;
        recentFloorDb = -54.0;
        recentPeakDb = -54.0;
      },
    };
    window.__FRETCRAFT_TELEMETRY__ = state;
  }
  return window.__FRETCRAFT_TELEMETRY__;
}

export function syncTelemetryModelStatus(
  status: LoadedModelStatus,
  viterbiLag: ViterbiLag,
  activeMode?: AppMode
): void {
  if (typeof window === 'undefined') return;
  const t = initTelemetryHook();
  const generation = status.generation ?? DEFAULT_MODEL_GENERATION;
  const livePin = resolveModelPinForMode('live', generation, status.track, status.precision);
  const studioPin = resolveModelPinForMode('studio', generation, status.track, status.precision);

  t.modelReady =
    activeMode === 'studio'
      ? (status.studioReady ?? status.ready)
      : activeMode === 'live'
        ? (status.liveReady ?? status.ready)
        : status.ready;
  t.track = status.track;
  t.precision = status.precision;
  t.generation = generation;
  t.liveVariant = status.liveVariant ?? livePin.variant;
  t.studioVariant = status.studioVariant ?? studioPin.variant;
  t.liveLookahead = status.liveLookahead ?? livePin.lookahead;
  t.studioLookahead = status.studioLookahead ?? studioPin.lookahead;
  t.commitSha =
    activeMode === 'studio'
      ? (status.studioCommitSha ?? studioPin.commitSha)
      : (status.commitSha || livePin.commitSha);
  t.crossOriginIsolated = status.ortConfig.crossOriginIsolated;
  t.ortNumThreads = status.ortConfig.numThreads;
  t.ortProxy = status.ortConfig.proxy;
  t.viterbiLag = viterbiLag;
}

/**
 * Tracks acoustic onset arrivals at the AudioWorklet boundary using dual-regime hysteresis
 * (supports both standard `-18 dBFS` strums and quiet `-38..-40 dBFS` laptop-mic strums >= 400 ms apart).
 */
export function recordAudioChunkLevel(dbfs: number): void {
  if (typeof window === 'undefined') return;
  const t = initTelemetryHook();
  const now = performance.now();
  const clamped = Math.max(-90, Math.min(0, dbfs));

  if (clamped < recentFloorDb) {
    recentFloorDb += 0.35 * (clamped - recentFloorDb);
  } else {
    recentFloorDb += 0.015 * (clamped - recentFloorDb);
  }

  if (clamped < -42 || clamped <= recentPeakDb - 6.5) {
    onsetArmed = true;
  }

  const jumpAboveFloor = clamped - recentFloorDb;
  const firesLoud = clamped > -22;
  const firesQuietGuitar = clamped > -44.8 && jumpAboveFloor >= 7.0;

  if (
    firesLoud &&
    t.audioOnsets.length > 0 &&
    now - lastOnsetPerfMs < 400 &&
    t.audioOnsets[t.audioOnsets.length - 1].dbfs < -26
  ) {
    onsetArmed = false;
    lastOnsetPerfMs = now;
    recentPeakDb = clamped;
    t.audioOnsets[t.audioOnsets.length - 1] = { perfMs: now, dbfs: Number(dbfs.toFixed(2)) };
  } else if (onsetArmed && (firesLoud || firesQuietGuitar) && now - lastOnsetPerfMs >= 400) {
    onsetArmed = false;
    lastOnsetPerfMs = now;
    recentPeakDb = clamped;
    t.audioOnsets.push({ perfMs: now, dbfs: Number(dbfs.toFixed(2)) });
    if (t.audioOnsets.length > MAX_EVENTS) {
      t.audioOnsets.splice(0, t.audioOnsets.length - MAX_EVENTS);
    }
  } else if (clamped > recentPeakDb) {
    recentPeakDb = clamped;
  } else {
    recentPeakDb += 0.03 * (clamped - recentPeakDb);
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
  t.latest.gate_open = update.gateOpen;
  t.latest.rms_db = update.rmsDb;
  t.latest.agc_gain_db = update.agcGainDb;
  t.latest.harmonicity_score = update.harmonicityScore;
  t.latest.spectral_flatness = update.spectralFlatness;
  t.latest.noise_floor_db = update.noiseFloorDb;
  t.latest.auto_cal_phase = update.autoCalPhase;
  t.latest.manual_override = update.manualOverride;
  t.latest.stability_preset = update.stabilityPreset;
  t.latest.stability_enabled = update.stabilityEnabled;
  t.latest.vocab_mode = update.vocabMode;
  t.latest.detection_mode = update.detectionMode;
  t.latest.stage_state = update.stageState ?? 'idle';
  t.latest.verified_confidence = update.verifiedConfidence ?? 0;
  t.latest.chroma_agreement = update.chromaAgreement ?? 0;
  t.latest.rejected_count = update.rejectedCount ?? 0;
  t.latest.polyphony_neff = update.polyphonyNeff;
  t.latest.solo_likely = update.soloLikely;
  t.latest.transient_hold_active = update.transientHoldActive;
  t.latest.confirm_streak = update.confirmStreak;
  t.latest.smoothed_margin = update.smoothedMargin;
  t.latest.spurious_flip_count = update.spuriousFlipCount;
  t.latest.suppressed_flicker_count = update.suppressedFlickerCount;
  t.latest.tentative_symbol = update.tentativeSymbol;
  if (update.committed) {
    t.latest.committed_symbol = update.committed.symbol;
  }
  t.latest.updated_at_perf_ms = now;

  t.samples.push({
    perf_ms: now,
    frame_index: update.frameIndex,
    timestamp_sec: update.timestampSec,
    rtf: update.rtf,
    infer_ms: update.inferMs,
    dsp_ms: update.dspMs,
    queue_depth: update.queueDepth,
    gate_open: update.gateOpen,
    rms_db: update.rmsDb,
    agc_gain_db: update.agcGainDb,
    harmonicity_score: update.harmonicityScore,
    spectral_flatness: update.spectralFlatness,
    auto_cal_phase: update.autoCalPhase,
    manual_override: update.manualOverride,
    stability_preset: update.stabilityPreset,
    stability_enabled: update.stabilityEnabled,
    vocab_mode: update.vocabMode,
    detection_mode: update.detectionMode,
    stage_state: update.stageState ?? 'idle',
    newly_verified: Boolean(update.newlyVerified),
    verify_seq: update.verifySeq ?? 0,
    reset_gen: update.resetGen ?? 0,
    verified_confidence: update.verifiedConfidence ?? 0,
    chroma_agreement: update.chromaAgreement ?? 0,
    rejected_count: update.rejectedCount ?? 0,
    reject_code: update.rejectCode,
    reject_seq: update.rejectSeq,
    cycle_hops: update.cycleHops,
    cycle_restarts: update.cycleRestarts,
    watchdog_count: update.watchdogCount,
    last_rearm: update.lastRearm,
    verify_path: update.verifyPath,
    quality_path: update.qualityPath,
    slash_enabled: update.slashEnabled,
    eval_candidate: update.evalCandidate,
    eval_p_root: update.evalPRoot,
    eval_margin: update.evalMargin,
    eval_consistency: update.evalConsistency,
    eval_chroma_sim: update.evalChromaSim,
    eval_in_chord_energy: update.evalInChordEnergy,
    eval_peak_rms_db: update.evalPeakRmsDb,
    eval_fused_post: update.evalFusedPost,
    last_reject_reason: update.lastRejectReason,
    polyphony_neff: update.polyphonyNeff,
    solo_likely: update.soloLikely,
    transient_hold_active: update.transientHoldActive,
    confirm_streak: update.confirmStreak,
    smoothed_margin: update.smoothedMargin,
    spurious_flip_count: update.spuriousFlipCount,
    suppressed_flicker_count: update.suppressedFlickerCount,
    tuning_cents: update.tuningCents,
    tentative_symbol: update.tentativeSymbol,
    committed_symbol: update.committed?.symbol ?? t.latest.committed_symbol,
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
