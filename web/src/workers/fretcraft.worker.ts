/**
 * FretCraft v1.2 Dedicated Module Worker
 *
 * Runs 100% of DSP (`crates/fretcraft-wasm`), ONNX inference (`onnxruntime-web/wasm`),
 * adaptive anti-noise + Log-HPS harmonic gating (`WasmLiveNoiseGate`), temporal decoding
 * (`WasmLiveDecoder::step_live_gated` / `WasmFactoredHsmm`), and biomechanical voicing optimization
 * (`WasmVoicingSolver` / `WasmLiveVoicingTracker`) off the main thread.
 *
 * Locked runtime invariants:
 * - `ort.env.wasm.numThreads = 1`
 * - `ort.env.wasm.proxy = false`
 * - Zero `SharedArrayBuffer` / COOP / COEP requirement.
 * - Mandatory WebCrypto SHA-256 verification before `ort.InferenceSession.create()`.
 */

import * as ort from 'onnxruntime-web/wasm';
import ortWasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url';
import initWasm, {
  decode_studio_song_wasm,
  evaluate_live_side_channel,
  WasmFactoredHsmm,
  WasmLiveDecoder,
  WasmLiveNoiseGate,
  WasmLiveSmoother,
  WasmLiveVoicingTracker,
  WasmStreamProcessor,
  WasmTwoStageVerifier,
  WasmVoicingSolver,
} from '@wasm/fretcraft_wasm.js';
import {
  assertVariantAllowedInMode,
  DEFAULT_MODEL_GENERATION,
  DSP_CONTRACT,
  resolveModelPinForMode,
  validateManifestDspContract,
  type ResolvedModeModelPin,
} from '../lib/cdnPins';
import { normalizeStudioAudioPcm } from '../lib/studioAudioNorm';
import {
  buildStudioAnalysisResult,
  DEFAULT_STUDIO_VOCAB_MODE,
  flattenRawLogCqtFrames,
  redecodeCachedStudioSong,
  type RawStudioDecodeResult,
  type StudioPass1Cache,
} from '../lib/studioDecodeState';
import {
  buildNormalizedCausalWindow,
  combineFactoredLogProbs133,
  isLowConfidenceOrSolo,
  logSoftmaxInto,
  NO_CHORD_STATE,
  NUM_BASS_CLASSES,
  NUM_CHORD_STATES,
  NUM_CQT_BINS,
  stateBassToHarte,
  stateBassToSymbol,
} from '../lib/chordMath';
import { DEFAULT_LIVE_STABILITY_SETTINGS } from '../lib/liveStabilityPresets';
import {
  DEFAULT_LIVE_INPUT_AGC_SETTINGS,
  DEFAULT_NOISE_GATE_SETTINGS,
} from '../lib/noiseGatePresets';
import { fetchVerifiedPinnedAsset } from '../lib/modelCache';
import { ROOT_NAMES } from '../lib/chordMath';
import {
  OFFLINE_MODEL_FORBIDDEN_IN_LIVE,
  type AutoCalPhaseId,
  type AutoCapoSummary,
  type CacheSource,
  type Diagnostic4WayPathSummary,
  type DiagnosticHopTrace,
  type DiagnosticKillReason,
  type LiveChordUpdate,
  type LiveDetectionModeId,
  type LiveDiagnostic4WayReport,
  type LiveInputAgcSettings,
  type LiveNoiseGateSettings,
  type LiveStabilitySettings,
  type LiveVocabModeId,
  type ModelGeneration,
  type ModelManifestJson,
  type ModelPrecision,
  type ModelSlotKind,
  type ModelVariantId,
  type OptimizationProfileId,
  type StudioVocabModeId,
  type TrackId,
  type TuningId,
  type TwoStageStateId,
  type ViterbiLag,
  type VoicingData,
  type WorkerRequest,
  type WorkerResponse,
} from '../types/fretcraft';

interface WasmStreamFrameJs {
  frame_index: number;
  timestamp_sec: number;
  raw_log_cqt: number[];
  tuned_log_cqt: number[];
  tuning_cents: number;
  tuning_confidence: number;
  rms_db: number;
  agc_gain_db?: number;
}

interface WasmNoiseGateDecisionJs {
  gate_open: boolean;
  rms_db: number;
  harmonicity_score: number;
  spectral_flatness: number;
  open_db: number;
  noise_floor_db: number;
  auto_cal_phase?: AutoCalPhaseId;
  manual_override?: boolean;
}

interface WasmSideChannelJs {
  n_eff: number;
  solo_streak: number;
  solo_likely: boolean;
  maj7_overtone_mask: number;
  slash_bass_allowed_by_root: number[];
}

interface WasmCalibrationResultJs {
  noise_floor_db: number;
  ambient_harmonicity_p90: number;
  adapted_open_db: number;
  adapted_min_harmonicity: number;
  frames_measured: number;
  contamination_detected?: boolean;
}

interface WasmPreDecodeOutputJs {
  smoothed_chord_log_probs: number[];
  transient_hold_active: boolean;
  stay_bias: number;
  boundary_release_threshold: number;
  spectral_flux: number;
  ema_alpha: number;
}

interface WasmPostDecodeDecisionJs {
  state: number;
  bass: number | null;
  symbol: string;
  frame_index: number;
  confirm_streak: number;
  smoothed_margin: number;
  transient_hold_active: boolean;
  suppressed_flicker_count: number;
  spurious_flip_count: number;
}

interface WasmTwoStageDecisionJs {
  stage_state: TwoStageStateId;
  newly_verified: boolean;
  latched_state: number;
  latched_bass: number | null;
  latched_symbol: string;
  verified_confidence: number;
  chroma_agreement: number;
  in_chord_energy_ratio: number;
  rejected_count: number;
  verified_count: number;
  window_progress: number;
  gate_open: boolean;
  is_latched: boolean;
  last_reject_reason: string;
  reject_code?: string;
  reject_seq?: number;
  cycle_hops?: number;
  cycle_restarts?: number;
  watchdog_count?: number;
  last_rearm?: string;
  verify_path?: string;
  quality_path?: string;
  eval_candidate?: string;
  eval_p_root?: number;
  eval_margin?: number;
  eval_consistency?: number;
  eval_chroma_sim?: number;
  eval_in_chord_energy?: number;
  eval_peak_rms_db?: number;
  eval_fused_post?: number;
  eval_llr_margin?: number;
}

type WasmTwoStageVerifierInstance = Omit<WasmTwoStageVerifier, 'step_with_boundary'> & {
  step_with_boundary?: (
    probs133: Float32Array | number[],
    bassProbs: Float32Array | number[],
    rawLogCqt1x: Float32Array | number[],
    gateOpen: boolean,
    rmsDb: number,
    harmonicity: number,
    positiveFlux: number,
    boundaryProb: number
  ) => WasmTwoStageDecisionJs;
};

interface WasmLiveDecisionJs {
  frame_index: number;
  tentative_state: number;
  tentative_bass: number | null;
  tentative_symbol: string;
  tentative_confidence: number;
  top2_state: number;
  top2_bass: number | null;
  top2_symbol: string;
  top2_confidence: number;
  committed: {
    frame_index: number;
    state: number;
    bass: number | null;
    symbol: string;
  } | null;
}

interface WasmHsmmResultJs {
  total_score: number;
  frame_states: number[];
  segments: Array<{
    state: number;
    start_frame: number;
    duration: number;
    bass: number | null;
  }>;
}

interface WasmAutoCapoJs {
  best_capo: number;
  best_objective: number;
  capo_objectives: Array<[number, number]>;
  best_voicings: VoicingData[];
}

interface WasmProgressionJs {
  total_cost: number;
  voicings: VoicingData[];
}

// Lock ONNX Runtime Web single-threaded non-proxy execution (COOP/COEP OFF)
// Resolves single Vite-hashed ort-wasm-simd-threaded.wasm (< 15 MiB) without duplicating assets.
const resolvedOrtWasmUrl =
  typeof self !== 'undefined' && self.location?.origin
    ? new URL(ortWasmUrl, self.location.origin).href
    : ortWasmUrl;
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = { wasm: resolvedOrtWasmUrl };

interface LoadedModelSlot {
  variant: ModelVariantId;
  generation: ModelGeneration;
  track: TrackId;
  precision: ModelPrecision;
  commitSha: string;
  repoId: string;
  license: string;
  btcFree: boolean;
  lookahead: number;
  targetFrameIndex: number;
  offlineSymmetric: boolean;
  source: CacheSource;
  modelSha256: string;
  modelSizeBytes: number;
  fallbackReason: string | null;
  session: ort.InferenceSession;
  manifest: ModelManifestJson;
  normMean: Float32Array;
  normStd: Float32Array;
  hsmmDecoder: WasmFactoredHsmm;
}

let wasmInitialized = false;
const slots: Record<ModelSlotKind, LoadedModelSlot | null> = {
  live: null,
  studio: null,
};
let activeRequestedGeneration: ModelGeneration = DEFAULT_MODEL_GENERATION;
let activeRequestedTrack: TrackId = 'B';
let activeRequestedPrecision: ModelPrecision = 'int8';
let voicingSolver: WasmVoicingSolver | null = null;
let studioPass1Cache: StudioPass1Cache | null = null;

// Live streaming runtime state
let liveActive = false;
let activeLiveSampleRate = 48000;
let streamProc: WasmStreamProcessor | null = null;
let liveDecoder: WasmLiveDecoder | null = null;
let liveNoiseGate: WasmLiveNoiseGate | null = null;
let liveSmoother: WasmLiveSmoother | null = null;
let twoStageVerifier: WasmTwoStageVerifierInstance | null = null;
let liveVoicingTracker: WasmLiveVoicingTracker | null = null;
let liveRingBuffer: Float32Array[] = [];
let liveMetaRing: Array<{
  fr: WasmStreamFrameJs;
  gateDec: WasmNoiseGateDecisionJs;
  sideDec: WasmSideChannelJs;
}> = [];
let liveHoldRing: Array<{ transientHold: boolean; gateOpen: boolean }> = [];
let liveSoloStreak = 0;
let liveLastVoicingKey = '';
let liveLastVoicing: VoicingData | null = null;
let twoStageLastUpdate: LiveChordUpdate | null = null;
let prevRawCqtLinForFlux: Float32Array | null = null;
let liveResetGen = 0;
let liveVerifySeq = 0;
let liveNoiseSettings: LiveNoiseGateSettings = { ...DEFAULT_NOISE_GATE_SETTINGS };
let liveStabilitySettings: LiveStabilitySettings = { ...DEFAULT_LIVE_STABILITY_SETTINGS };
let liveAgcSettings: LiveInputAgcSettings = { ...DEFAULT_LIVE_INPUT_AGC_SETTINGS };
let liveAutoCalibrate = true;
let liveOsApoCeilingDb = -34.0;
let liveVocabMode: LiveVocabModeId = 'simple';
let liveDetectionMode: LiveDetectionModeId = 'two_stage';
let liveSlashEnabled = false;
let liveConfig = {
  viterbiLag: DSP_CONTRACT.liveViterbiLagDefault as ViterbiLag,
  tuning: 'eadgbe' as TuningId,
  capo: 0,
  profile: 'beginner' as OptimizationProfileId,
};

const livePcmQueue: Array<{ samples: Float32Array; sentAtPerfMs: number }> = [];
let drainingLiveQueue = false;
let drainLivePromise: Promise<void> | null = null;
let liveRunGen = 0;

function post(msg: WorkerResponse): void {
  self.postMessage(msg);
}

async function ensureWasmReady(): Promise<void> {
  if (wasmInitialized) return;
  post({
    type: 'model_progress',
    progress: { stage: 'wasm', loadedBytes: 0, totalBytes: 1, percent: 5 },
  });
  await initWasm();
  voicingSolver = WasmVoicingSolver.new_musical(null);
  wasmInitialized = true;
}

function getDspParamsForSlot(slot: LoadedModelSlot | null) {
  const m = slot?.manifest.dsp_contract;
  return {
    windowName: m?.window_name ?? DSP_CONTRACT.windowName,
    gamma: m?.vqt_gamma ?? DSP_CONTRACT.vqtGamma,
    rho: m?.asymmetry_rho ?? DSP_CONTRACT.asymmetryRho,
    hopSize: m?.hop_size_samples ?? DSP_CONTRACT.hopSizeSamples,
    hopMs: m?.hop_ms ?? DSP_CONTRACT.hopMs,
    windowLen: m?.window_len ?? DSP_CONTRACT.windowLen,
    lookahead: slot?.lookahead ?? m?.lookahead ?? DSP_CONTRACT.lookahead,
    sampleRate: m?.sample_rate_hz ?? DSP_CONTRACT.sampleRateHz,
  };
}

function buildLiveDecoderForLag(
  lag: ViterbiLag,
  slot: LoadedModelSlot | null = slots.live
): WasmLiveDecoder {
  const pStay = slot?.manifest.decoder_priors?.p_tail ?? 0.92;
  const clampedMax = Math.min(0.985, Math.max(0.5, pStay));
  return new WasmLiveDecoder(lag, 0.2, clampedMax);
}

function buildHsmmFromManifest(manifest: ModelManifestJson): WasmFactoredHsmm {
  const p = manifest.decoder_priors;
  if (
    p &&
    p.num_states === NUM_CHORD_STATES &&
    p.log_init?.length === NUM_CHORD_STATES &&
    p.log_trans?.length === NUM_CHORD_STATES * NUM_CHORD_STATES &&
    p.log_dur?.length === NUM_CHORD_STATES * p.d_max
  ) {
    return WasmFactoredHsmm.custom(
      p.num_states,
      p.d_max,
      p.p_tail,
      Float64Array.from(p.log_init),
      Float64Array.from(p.log_trans),
      Float64Array.from(p.log_dur)
    );
  }
  return WasmFactoredHsmm.default_guitar();
}

const sessionBorrowCounts = new Map<ort.InferenceSession, number>();
const deferredSessionDisposals = new Set<ort.InferenceSession>();
const hsmmBorrowCounts = new Map<WasmFactoredHsmm, number>();
const deferredHsmmDisposals = new Set<WasmFactoredHsmm>();

let initModelQueue: Promise<void> = Promise.resolve();
const latestSlotInitSeq: Record<ModelSlotKind, number> = {
  live: 0,
  studio: 0,
};

function isSessionReferencedBySlots(target: ort.InferenceSession): boolean {
  return slots.live?.session === target || slots.studio?.session === target;
}

function isHsmmReferencedBySlots(target: WasmFactoredHsmm): boolean {
  return slots.live?.hsmmDecoder === target || slots.studio?.hsmmDecoder === target;
}

function borrowSession(target: ort.InferenceSession): void {
  sessionBorrowCounts.set(target, (sessionBorrowCounts.get(target) ?? 0) + 1);
}

async function unborrowSession(target: ort.InferenceSession): Promise<void> {
  const next = (sessionBorrowCounts.get(target) ?? 1) - 1;
  if (next > 0) {
    sessionBorrowCounts.set(target, next);
    return;
  }
  sessionBorrowCounts.delete(target);
  if (deferredSessionDisposals.has(target) && !isSessionReferencedBySlots(target)) {
    deferredSessionDisposals.delete(target);
    try {
      await target.release();
    } catch {
      // Ignore already-released session cleanly
    }
  }
}

function borrowHsmm(target: WasmFactoredHsmm): void {
  hsmmBorrowCounts.set(target, (hsmmBorrowCounts.get(target) ?? 0) + 1);
}

function unborrowHsmm(target: WasmFactoredHsmm): void {
  const next = (hsmmBorrowCounts.get(target) ?? 1) - 1;
  if (next > 0) {
    hsmmBorrowCounts.set(target, next);
    return;
  }
  hsmmBorrowCounts.delete(target);
  if (deferredHsmmDisposals.has(target) && !isHsmmReferencedBySlots(target)) {
    deferredHsmmDisposals.delete(target);
    safeFree(target);
  }
}

async function releaseSessionIfUnreferenced(
  oldSession: ort.InferenceSession | null
): Promise<void> {
  if (!oldSession) return;
  if (isSessionReferencedBySlots(oldSession)) {
    return;
  }
  if ((sessionBorrowCounts.get(oldSession) ?? 0) > 0) {
    deferredSessionDisposals.add(oldSession);
    return;
  }
  deferredSessionDisposals.delete(oldSession);
  try {
    await oldSession.release();
  } catch {
    // Ignore already-released session cleanly
  }
}

function freeHsmmIfUnreferenced(oldHsmm: WasmFactoredHsmm | null): void {
  if (!oldHsmm) return;
  if (isHsmmReferencedBySlots(oldHsmm)) {
    return;
  }
  if ((hsmmBorrowCounts.get(oldHsmm) ?? 0) > 0) {
    deferredHsmmDisposals.add(oldHsmm);
    return;
  }
  deferredHsmmDisposals.delete(oldHsmm);
  safeFree(oldHsmm);
}

async function disposeLoadedSlots(targets: LoadedModelSlot[]): Promise<void> {
  const uniqueSessions = new Set<ort.InferenceSession>();
  const uniqueHsmms = new Set<WasmFactoredHsmm>();
  for (const s of targets) {
    uniqueSessions.add(s.session);
    uniqueHsmms.add(s.hsmmDecoder);
  }
  for (const sess of uniqueSessions) {
    await releaseSessionIfUnreferenced(sess);
  }
  for (const hsmm of uniqueHsmms) {
    freeHsmmIfUnreferenced(hsmm);
  }
}

function reserveInitSeq(slot?: ModelSlotKind): number {
  if (slot === 'live') {
    latestSlotInitSeq.live += 1;
    return latestSlotInitSeq.live;
  }
  if (slot === 'studio') {
    latestSlotInitSeq.studio += 1;
    return latestSlotInitSeq.studio;
  }
  const next = Math.max(latestSlotInitSeq.live, latestSlotInitSeq.studio) + 1;
  latestSlotInitSeq.live = next;
  latestSlotInitSeq.studio = next;
  return next;
}

function isInitSuperseded(seq: number, slot?: ModelSlotKind): boolean {
  if (slot === 'live') return seq < latestSlotInitSeq.live;
  if (slot === 'studio') return seq < latestSlotInitSeq.studio;
  return seq < latestSlotInitSeq.live || seq < latestSlotInitSeq.studio;
}

async function stopLiveBeforeLiveSlotSwap(): Promise<void> {
  const hadLiveState =
    liveActive ||
    streamProc !== null ||
    liveDecoder !== null ||
    liveNoiseGate !== null ||
    liveSmoother !== null ||
    twoStageVerifier !== null ||
    liveVoicingTracker !== null;
  liveActive = false;
  liveRunGen += 1;
  livePcmQueue.length = 0;
  if (drainLivePromise) {
    try {
      await drainLivePromise;
    } catch {
      // Ignore drained runtime error during slot teardown
    }
  }
  if (hadLiveState) {
    resetLiveObjects();
  }
}

async function loadSlotFromPin(
  pin: ResolvedModeModelPin,
  forceRefresh: boolean,
  progressStart: number,
  progressEnd: number
): Promise<LoadedModelSlot> {
  // Hard Live Mic guard BEFORE network fetch or session creation
  assertVariantAllowedInMode(pin.variant, pin.lookahead, pin.offlineSymmetric, pin.mode);

  const span = Math.max(1, progressEnd - progressStart);
  const manifestEnd = progressStart + span * 0.25;
  const onnxEnd = progressStart + span * 0.88;

  // 1. Fetch + WebCrypto SHA-256 verify `model-manifest.json`
  post({
    type: 'model_progress',
    progress: {
      stage: 'manifest',
      slot: pin.mode,
      loadedBytes: 0,
      totalBytes: pin.manifestFile.size_bytes,
      percent: Math.round(progressStart),
    },
  });

  const manifestAsset = await fetchVerifiedPinnedAsset({
    cacheName: pin.cacheName,
    url: pin.manifestFile.url,
    expectedSha256: pin.manifestFile.sha256,
    expectedSizeBytes: pin.manifestFile.size_bytes,
    forceRefresh,
    onProgress: (loaded, total, source) => {
      const frac = total > 0 ? loaded / total : 1;
      post({
        type: 'model_progress',
        progress: {
          stage: 'manifest',
          slot: pin.mode,
          loadedBytes: loaded,
          totalBytes: total,
          percent: Math.round(progressStart + (manifestEnd - progressStart) * frac),
          source,
        },
      });
    },
  });

  const manifestText = new TextDecoder('utf-8').decode(manifestAsset.buffer);
  const manifest = JSON.parse(manifestText) as ModelManifestJson;

  // Backward-compatible v1.2 / strict v1.3 dsp_contract validation + Live Mic L_a guard
  const validatedDsp = validateManifestDspContract(manifest, pin.variant, pin.mode);

  // 2. Fetch + WebCrypto SHA-256 verify pinned `.onnx` file
  const modelAsset = await fetchVerifiedPinnedAsset({
    cacheName: pin.cacheName,
    url: pin.modelFile.url,
    expectedSha256: pin.modelFile.sha256,
    expectedSizeBytes: pin.modelFile.size_bytes,
    forceRefresh,
    onProgress: (loaded, total, source) => {
      const frac = total > 0 ? loaded / total : 1;
      post({
        type: 'model_progress',
        progress: {
          stage: 'onnx',
          slot: pin.mode,
          loadedBytes: loaded,
          totalBytes: total,
          percent: Math.round(manifestEnd + (onnxEnd - manifestEnd) * frac),
          source,
        },
      });
    },
  });

  // 3. Instantiate ONNX Runtime Web WASM session (strictly single-threaded, no proxy)
  post({
    type: 'model_progress',
    progress: {
      stage: 'session',
      slot: pin.mode,
      loadedBytes: modelAsset.sizeBytes,
      totalBytes: modelAsset.sizeBytes,
      percent: Math.round(progressEnd),
      source: modelAsset.source,
      sha256Verified: true,
    },
  });

  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = { wasm: resolvedOrtWasmUrl };

  const ortSession = await ort.InferenceSession.create(new Uint8Array(modelAsset.buffer), {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  });

  let slotNormMean: Float32Array;
  let slotNormStd: Float32Array;
  let slotHsmm: WasmFactoredHsmm;
  try {
    slotNormMean = Float32Array.from(manifest.norm_stats.mean);
    slotNormStd = Float32Array.from(manifest.norm_stats.std);
    slotHsmm = buildHsmmFromManifest(manifest);
  } catch (err) {
    try {
      await ortSession.release();
    } catch {
      // Ignore release error during failed slot construction
    }
    throw err;
  }
  const combinedSource: CacheSource =
    manifestAsset.source === 'cache' && modelAsset.source === 'cache' ? 'cache' : 'network';

  return {
    variant: pin.variant,
    generation: pin.effectiveGeneration,
    track: pin.track,
    precision: pin.precision,
    commitSha: pin.commitSha,
    repoId: pin.repoId,
    license: pin.license,
    btcFree: pin.btcFree,
    lookahead: validatedDsp.lookahead,
    targetFrameIndex: validatedDsp.targetFrameIndex,
    offlineSymmetric: validatedDsp.offlineSymmetric,
    source: combinedSource,
    modelSha256: modelAsset.sha256,
    modelSizeBytes: modelAsset.sizeBytes,
    fallbackReason: pin.fallbackReason,
    session: ortSession,
    manifest,
    normMean: slotNormMean,
    normStd: slotNormStd,
    hsmmDecoder: slotHsmm,
  };
}

async function handleInitModel(
  track: TrackId,
  precision: ModelPrecision,
  forceRefresh = false,
  generation: ModelGeneration = DEFAULT_MODEL_GENERATION,
  slot?: ModelSlotKind
): Promise<void> {
  const mySeq = reserveInitSeq(slot);
  const exec = async () => {
    try {
      if (isInitSuperseded(mySeq, slot)) return;
      await ensureWasmReady();
      if (isInitSuperseded(mySeq, slot)) return;

      const oldSessions = new Set<ort.InferenceSession>();
      const oldHsmms = new Set<WasmFactoredHsmm>();

      if (slot) {
        const pin = resolveModelPinForMode(slot, generation, track, precision);
        const peerSlotKind: ModelSlotKind = slot === 'live' ? 'studio' : 'live';
        const peerPin = resolveModelPinForMode(peerSlotKind, generation, track, precision);
        if (slot === 'live') {
          assertVariantAllowedInMode(pin.variant, pin.lookahead, pin.offlineSymmetric, 'live');
        }

        const configChanged =
          activeRequestedGeneration !== generation ||
          activeRequestedTrack !== track ||
          activeRequestedPrecision !== precision;
        const canShareSingleSession =
          pin.variant === peerPin.variant &&
          pin.commitSha === peerPin.commitSha &&
          pin.manifestFile.url === peerPin.manifestFile.url &&
          pin.modelFile.url === peerPin.modelFile.url;

        const existingSlot = slots[slot];
        const alreadyLoadedMatch =
          !forceRefresh &&
          !configChanged &&
          existingSlot !== null &&
          existingSlot.variant === pin.variant &&
          existingSlot.commitSha === pin.commitSha &&
          existingSlot.precision === pin.precision &&
          existingSlot.track === pin.track;

        if (!alreadyLoadedMatch) {
          const nextSlot = await loadSlotFromPin(pin, forceRefresh, 12, 95);
          if (isInitSuperseded(mySeq, slot)) {
            await disposeLoadedSlots([nextSlot]);
            return;
          }
          if (slot === 'live' || (configChanged && peerSlotKind === 'live')) {
            await stopLiveBeforeLiveSlotSwap();
            if (isInitSuperseded(mySeq, slot)) {
              await disposeLoadedSlots([nextSlot]);
              return;
            }
          }
          const prevSlot = slots[slot];
          if (prevSlot) {
            oldSessions.add(prevSlot.session);
            oldHsmms.add(prevSlot.hsmmDecoder);
          }
          // Hazard H4: Dispose & clear stale peer slot whenever generation/track/precision changes
          // or forceRefresh is requested, unless both slots share the exact same v1.2 session.
          if ((configChanged || forceRefresh) && !canShareSingleSession) {
            const stalePeer = slots[peerSlotKind];
            if (stalePeer) {
              oldSessions.add(stalePeer.session);
              oldHsmms.add(stalePeer.hsmmDecoder);
              slots[peerSlotKind] = null;
            }
          }
          slots[slot] = nextSlot;
          if (canShareSingleSession) {
            const prevPeer = slots[peerSlotKind];
            if (prevPeer && prevPeer !== nextSlot) {
              oldSessions.add(prevPeer.session);
              oldHsmms.add(prevPeer.hsmmDecoder);
            }
            slots[peerSlotKind] = nextSlot;
          }
          if (slot === 'studio' || configChanged || forceRefresh) {
            studioPass1Cache = null;
          }
          activeRequestedGeneration = generation;
          activeRequestedTrack = track;
          activeRequestedPrecision = precision;
        }
      } else {
        const livePin = resolveModelPinForMode('live', generation, track, precision);
        const studioPin = resolveModelPinForMode('studio', generation, track, precision);
        assertVariantAllowedInMode(
          livePin.variant,
          livePin.lookahead,
          livePin.offlineSymmetric,
          'live'
        );

        const canShareSingleSession =
          livePin.variant === studioPin.variant &&
          livePin.commitSha === studioPin.commitSha &&
          livePin.manifestFile.url === studioPin.manifestFile.url &&
          livePin.modelFile.url === studioPin.modelFile.url;

        let nextLive: LoadedModelSlot;
        let nextStudio: LoadedModelSlot;

        if (canShareSingleSession) {
          const shared = await loadSlotFromPin(livePin, forceRefresh, 12, 95);
          nextLive = shared;
          nextStudio = shared;
        } else {
          nextLive = await loadSlotFromPin(livePin, forceRefresh, 12, 54);
          if (isInitSuperseded(mySeq, undefined)) {
            await disposeLoadedSlots([nextLive]);
            return;
          }
          try {
            nextStudio = await loadSlotFromPin(studioPin, forceRefresh, 54, 95);
          } catch (err) {
            await disposeLoadedSlots([nextLive]);
            throw err;
          }
        }

        if (isInitSuperseded(mySeq, undefined)) {
          await disposeLoadedSlots([nextLive, nextStudio]);
          return;
        }

        await stopLiveBeforeLiveSlotSwap();
        if (isInitSuperseded(mySeq, undefined)) {
          await disposeLoadedSlots([nextLive, nextStudio]);
          return;
        }

        if (slots.live) {
          oldSessions.add(slots.live.session);
          oldHsmms.add(slots.live.hsmmDecoder);
        }
        if (slots.studio) {
          oldSessions.add(slots.studio.session);
          oldHsmms.add(slots.studio.hsmmDecoder);
        }

        slots.live = nextLive;
        slots.studio = nextStudio;
        studioPass1Cache = null;
        activeRequestedGeneration = generation;
        activeRequestedTrack = track;
        activeRequestedPrecision = precision;
      }

      for (const oldSess of oldSessions) {
        await releaseSessionIfUnreferenced(oldSess);
      }
      for (const oldHsmm of oldHsmms) {
        freeHsmmIfUnreferenced(oldHsmm);
      }

      const liveSlot = slots.live;
      const studioSlot = slots.studio;
      const primarySlot = (slot ? slots[slot] : null) ?? liveSlot ?? studioSlot;
      if (!primarySlot) {
        throw new Error('Failed to initialize model slot');
      }

      // Resolve pinned metadata for both slots so unloaded peer slots never fall back to v1.2 labels (Hazard H4)
      const resolvedLivePin = resolveModelPinForMode(
        'live',
        activeRequestedGeneration,
        primarySlot.track,
        primarySlot.precision
      );
      const resolvedStudioPin = resolveModelPinForMode(
        'studio',
        activeRequestedGeneration,
        primarySlot.track,
        primarySlot.precision
      );

      const combinedSource: CacheSource = slot
        ? primarySlot.source
        : liveSlot?.source === 'network' || studioSlot?.source === 'network'
          ? 'network'
          : 'cache';
      const fallbackReason =
        liveSlot?.fallbackReason ??
        studioSlot?.fallbackReason ??
        resolvedLivePin.fallbackReason ??
        resolvedStudioPin.fallbackReason ??
        null;

      post({
        type: 'model_ready',
        readySlot: slot,
        liveReady: Boolean(liveSlot),
        studioReady: Boolean(studioSlot),
        track: primarySlot.track,
        precision: primarySlot.precision,
        generation: activeRequestedGeneration,
        liveVariant: liveSlot?.variant ?? resolvedLivePin.variant,
        studioVariant: studioSlot?.variant ?? resolvedStudioPin.variant,
        liveLookahead: liveSlot?.lookahead ?? resolvedLivePin.lookahead,
        studioLookahead: studioSlot?.lookahead ?? resolvedStudioPin.lookahead,
        studioCommitSha: studioSlot?.commitSha ?? resolvedStudioPin.commitSha,
        liveSource: liveSlot?.source ?? null,
        studioSource: studioSlot?.source ?? null,
        liveModelSha256: liveSlot?.modelSha256,
        studioModelSha256: studioSlot?.modelSha256,
        liveModelSizeBytes: liveSlot?.modelSizeBytes,
        studioModelSizeBytes: studioSlot?.modelSizeBytes,
        fallbackReason,
        commitSha: liveSlot?.commitSha ?? resolvedLivePin.commitSha,
        repoId: primarySlot.repoId,
        license: primarySlot.license,
        btcFree: primarySlot.btcFree,
        source: combinedSource,
        sha256Verified: true,
        modelSha256: primarySlot.modelSha256,
        modelSizeBytes: primarySlot.modelSizeBytes,
        ortConfig: {
          numThreads: Number(ort.env.wasm.numThreads ?? 1),
          proxy: Boolean(ort.env.wasm.proxy),
          crossOriginIsolated: Boolean(globalThis.crossOriginIsolated),
        },
      });
    } catch (err) {
      if (isInitSuperseded(mySeq, slot)) {
        return;
      }
      throw err;
    }
  };
  const run = initModelQueue.then(exec, exec);
  initModelQueue = run.catch(() => undefined);
  await run;
}

function safeFree(obj: { free: () => void } | null): void {
  if (!obj) return;
  try {
    obj.free();
  } catch {
    // Ignore double-free / dropped WASM handle cleanly
  }
}

function stripSlashIfDisabled(
  state: number,
  bass: number | null,
  slashEnabled: boolean
): { bass: number | null; symbol: string; harte: string } {
  if (slashEnabled || state < 0 || state >= NO_CHORD_STATE) {
    return {
      bass,
      symbol: stateBassToSymbol(state, bass),
      harte: stateBassToHarte(state, bass),
    };
  }
  const root = Math.floor(state / 11);
  const effBass = bass !== null && bass !== root ? null : bass;
  return {
    bass: effBass,
    symbol: stateBassToSymbol(state, effBass),
    harte: stateBassToHarte(state, effBass),
  };
}

function resetLiveObjects(): void {
  safeFree(streamProc);
  streamProc = null;
  safeFree(liveDecoder);
  liveDecoder = null;
  safeFree(liveNoiseGate);
  liveNoiseGate = null;
  safeFree(liveSmoother);
  liveSmoother = null;
  safeFree(twoStageVerifier);
  twoStageVerifier = null;
  safeFree(liveVoicingTracker);
  liveVoicingTracker = null;
  liveRingBuffer = [];
  liveMetaRing = [];
  liveHoldRing = [];
  liveSoloStreak = 0;
  liveLastVoicingKey = '';
  liveLastVoicing = null;
  twoStageLastUpdate = null;
  prevRawCqtLinForFlux = null;
  livePcmQueue.length = 0;
}

function handleLiveStart(req: Extract<WorkerRequest, { type: 'live_start' }>): void {
  const liveSlot = slots.live;
  if (!liveSlot || !wasmInitialized) {
    post({ type: 'error', code: 'MODEL_NOT_READY', message: 'Model is not loaded yet.' });
    return;
  }
  try {
    assertVariantAllowedInMode(
      liveSlot.variant,
      liveSlot.lookahead,
      liveSlot.offlineSymmetric,
      'live'
    );
  } catch (err) {
    post({
      type: 'error',
      code: OFFLINE_MODEL_FORBIDDEN_IN_LIVE,
      message: err instanceof Error ? err.message : OFFLINE_MODEL_FORBIDDEN_IN_LIVE,
    });
    return;
  }
  liveRunGen += 1;
  resetLiveObjects();
  liveResetGen = req.resetGen ?? liveResetGen;
  activeLiveSampleRate = req.inputSampleRate;
  const dsp = getDspParamsForSlot(liveSlot);
  liveNoiseSettings = { ...req.noiseGate };
  liveStabilitySettings = { ...req.stability };
  liveAgcSettings = req.inputAgc
    ? { ...req.inputAgc }
    : { ...DEFAULT_LIVE_INPUT_AGC_SETTINGS };
  liveDetectionMode = req.detectionMode ?? 'two_stage';
  liveVocabMode = req.vocabMode ?? (liveDetectionMode === 'two_stage' ? 'simple' : 'standard');
  liveSlashEnabled =
    req.slashEnabled !== undefined ? Boolean(req.slashEnabled) : liveDetectionMode === 'streaming';
  const hpfOn = Boolean(liveNoiseSettings.gateEnabled && liveNoiseSettings.hpfEnabled);

  streamProc = new WasmStreamProcessor(
    req.inputSampleRate,
    dsp.windowName,
    dsp.rho,
    null,
    null,
    dsp.gamma,
    dsp.hopSize,
    req.enableTuningCompensation,
    hpfOn
  );
  streamProc.set_live_stream_mode(true);
  streamProc.set_live_agc(
    liveAgcSettings.autoGainEnabled,
    liveAgcSettings.targetRmsDb,
    22.0,
    liveAgcSettings.manualBoostDb,
    liveNoiseSettings.openDb - 10
  );
  liveConfig = {
    viterbiLag: req.viterbiLag,
    tuning: req.tuning,
    capo: req.capo,
    profile: req.profile,
  };
  liveDecoder = buildLiveDecoderForLag(req.viterbiLag, liveSlot);
  liveNoiseGate = new WasmLiveNoiseGate(
    liveNoiseSettings.preset,
    liveNoiseSettings.openDb,
    liveNoiseSettings.minHarmonicity,
    liveNoiseSettings.harmonicGateEnabled,
    liveNoiseSettings.gateEnabled
  );
  liveNoiseGate.update_config(
    liveNoiseSettings.openDb,
    liveNoiseSettings.minHarmonicity,
    liveNoiseSettings.maxSpectralFlatness,
    liveNoiseSettings.harmonicGateEnabled,
    liveNoiseSettings.gateEnabled
  );
  liveAutoCalibrate = req.autoCalibrate ?? true;
  liveOsApoCeilingDb = req.osApoCeilingDb ?? -34.0;
  liveNoiseGate.set_auto_open_ceiling_db(liveOsApoCeilingDb);
  liveNoiseGate.set_auto_calibrate(liveAutoCalibrate);
  liveSmoother = new WasmLiveSmoother(liveStabilitySettings.preset, liveStabilitySettings.enabled);
  liveSmoother.set_min_confidence(liveNoiseSettings.minChordConfidence);
  liveSmoother.set_vocab_mode(liveVocabMode);
  twoStageVerifier = new WasmTwoStageVerifier(liveVocabMode, liveSlashEnabled);
  liveVoicingTracker = WasmLiveVoicingTracker.new_musical(req.tuning, req.capo, req.profile, null);

  // Initialize rolling ring buffer of W zero raw log1p frames + L_a causal metadata FIFO
  liveRingBuffer = Array.from({ length: dsp.windowLen }, () => new Float32Array(NUM_CQT_BINS));
  liveMetaRing = [];
  liveHoldRing = [];
  liveSoloStreak = 0;
  liveActive = true;
}

function handleLiveConfig(req: Extract<WorkerRequest, { type: 'live_config' }>): void {
  handleLiveMusicConfig({
    type: 'live_music_config',
    viterbiLag: req.viterbiLag,
    tuning: req.tuning,
    capo: req.capo,
    profile: req.profile,
    stability: req.stability,
    vocabMode: req.vocabMode,
    detectionMode: req.detectionMode,
    slashEnabled: req.slashEnabled,
  });
  handleLiveAudioConfig({
    type: 'live_audio_config',
    noiseGate: req.noiseGate,
    inputAgc: req.inputAgc,
    autoCalibrate: req.autoCalibrate,
    manualOverride: req.manualOverride,
    osApoCeilingDb: req.osApoCeilingDb,
  });
}

function handleLiveMusicConfig(
  req: Extract<WorkerRequest, { type: 'live_music_config' }>
): void {
  const nextLag = req.viterbiLag ?? liveConfig.viterbiLag;
  const nextTuning = req.tuning ?? liveConfig.tuning;
  const nextCapo = req.capo ?? liveConfig.capo;
  const nextProfile = req.profile ?? liveConfig.profile;
  const lagChanged = liveConfig.viterbiLag !== nextLag;
  const voicingChanged =
    liveConfig.tuning !== nextTuning ||
    liveConfig.capo !== nextCapo ||
    liveConfig.profile !== nextProfile;

  liveConfig = {
    viterbiLag: nextLag,
    tuning: nextTuning,
    capo: nextCapo,
    profile: nextProfile,
  };
  if (req.stability) {
    liveStabilitySettings = { ...req.stability };
  }
  if (req.vocabMode) {
    liveVocabMode = req.vocabMode;
  }
  if (req.detectionMode && req.detectionMode !== liveDetectionMode) {
    liveDetectionMode = req.detectionMode;
    twoStageVerifier?.reset();
    twoStageLastUpdate = null;
    prevRawCqtLinForFlux = null;
  }
  if (req.slashEnabled !== undefined) {
    liveSlashEnabled = Boolean(req.slashEnabled);
  } else if (req.detectionMode) {
    liveSlashEnabled = liveDetectionMode === 'streaming';
  }

  if (liveActive && liveSmoother) {
    liveSmoother.set_preset(liveStabilitySettings.preset, liveStabilitySettings.enabled);
    liveSmoother.set_vocab_mode(liveVocabMode);
  }
  if (liveActive && twoStageVerifier) {
    twoStageVerifier.set_vocab_mode(liveVocabMode);
    twoStageVerifier.set_slash_enabled(liveSlashEnabled);
  }
  if (liveActive && lagChanged) {
    if (liveDecoder) liveDecoder.free();
    liveDecoder = buildLiveDecoderForLag(nextLag, slots.live);
    liveHoldRing = [];
  }
  if (liveActive && voicingChanged) {
    if (liveVoicingTracker) liveVoicingTracker.free();
    liveVoicingTracker = WasmLiveVoicingTracker.new_musical(nextTuning, nextCapo, nextProfile, null);
    liveLastVoicingKey = '';
    liveLastVoicing = null;
    if (
      liveDetectionMode === 'two_stage' &&
      twoStageLastUpdate?.isLatched &&
      twoStageLastUpdate.committed &&
      twoStageLastUpdate.committed.state < NO_CHORD_STATE
    ) {
      try {
        const reSolved = liveVoicingTracker.step(
          twoStageLastUpdate.committed.state,
          twoStageLastUpdate.committed.bass
        ) as VoicingData;
        liveLastVoicing = reSolved;
        liveLastVoicingKey = `${twoStageLastUpdate.committed.state}:${twoStageLastUpdate.committed.bass ?? -1}`;
        twoStageLastUpdate = {
          ...twoStageLastUpdate,
          voicing: reSolved,
          resetGen: liveResetGen,
          verifySeq: liveVerifySeq,
        };
        post({ type: 'live_update', update: twoStageLastUpdate });
      } catch {
        // Ignore re-solve errors cleanly
      }
    }
  }
}

function handleLiveAudioConfig(
  req: Extract<WorkerRequest, { type: 'live_audio_config' }>
): void {
  if (req.noiseGate) {
    liveNoiseSettings = { ...req.noiseGate };
  }
  if (req.inputAgc) {
    liveAgcSettings = { ...req.inputAgc };
  }
  if (req.osApoCeilingDb !== undefined) {
    liveOsApoCeilingDb = req.osApoCeilingDb;
  }

  if (liveActive && streamProc) {
    if (req.noiseGate) {
      streamProc.set_live_hpf(
        Boolean(liveNoiseSettings.gateEnabled && liveNoiseSettings.hpfEnabled)
      );
    }
    if (req.inputAgc) {
      // S8: Preserve learned AGC noise_floor_db verbatim when updating AGC controls!
      streamProc.set_live_agc_controls(
        liveAgcSettings.autoGainEnabled,
        liveAgcSettings.targetRmsDb,
        22.0,
        liveAgcSettings.manualBoostDb
      );
    }
  }

  if (liveActive && liveNoiseGate) {
    if (req.osApoCeilingDb !== undefined) {
      liveNoiseGate.set_auto_open_ceiling_db(liveOsApoCeilingDb);
    }
    if (req.resetAutoCalibration) {
      liveAutoCalibrate = true;
      liveNoiseGate.clear_manual_override();
      liveNoiseGate.set_auto_calibrate(true);
    } else if (req.noiseGate) {
      liveNoiseGate.set_switches(
        liveNoiseSettings.gateEnabled,
        liveNoiseSettings.harmonicGateEnabled
      );
      if (req.manualOverride) {
        liveNoiseGate.apply_manual_override(
          liveNoiseSettings.openDb,
          liveNoiseSettings.minHarmonicity,
          liveNoiseSettings.maxSpectralFlatness
        );
      }
    }
    if (req.autoCalibrate !== undefined && !req.resetAutoCalibration) {
      liveAutoCalibrate = req.autoCalibrate;
      liveNoiseGate.set_auto_calibrate(req.autoCalibrate);
    }
  }

  if (liveActive && liveSmoother && req.noiseGate) {
    liveSmoother.set_min_confidence(liveNoiseSettings.minChordConfidence);
  }
}

function handleLiveResetLatch(req: Extract<WorkerRequest, { type: 'live_reset_latch' }>): void {
  liveResetGen = req.resetGen;
  twoStageVerifier?.reset_latch();
  liveLastVoicing = null;
  liveLastVoicingKey = 'N';
  if (liveActive) {
    if (liveVoicingTracker) liveVoicingTracker.free();
    liveVoicingTracker = WasmLiveVoicingTracker.new_musical(
      liveConfig.tuning,
      liveConfig.capo,
      liveConfig.profile,
      null
    );
  }
  const resetUpdate: LiveChordUpdate = {
    frameIndex: twoStageLastUpdate?.frameIndex ?? 0,
    timestampSec: twoStageLastUpdate?.timestampSec ?? 0,
    tentativeState: NO_CHORD_STATE,
    tentativeBass: null,
    tentativeSymbol: 'N',
    tentativeHarte: 'N',
    tentativeConfidence: 0,
    top2State: NO_CHORD_STATE,
    top2Bass: null,
    top2Symbol: '',
    top2Confidence: 0,
    committed: {
      frameIndex: twoStageLastUpdate?.frameIndex ?? 0,
      state: NO_CHORD_STATE,
      bass: null,
      symbol: 'N',
      harte: 'N',
    },
    voicing: null,
    tuningCents: twoStageLastUpdate?.tuningCents ?? 0,
    tuningConfidence: twoStageLastUpdate?.tuningConfidence ?? 0,
    tuningActive: false,
    soloLikely: false,
    gateOpen: twoStageLastUpdate?.gateOpen ?? false,
    rmsDb: twoStageLastUpdate?.rmsDb ?? -120,
    agcGainDb: twoStageLastUpdate?.agcGainDb ?? 0,
    harmonicityScore: twoStageLastUpdate?.harmonicityScore ?? 0,
    spectralFlatness: twoStageLastUpdate?.spectralFlatness ?? 1,
    noiseFloorDb: twoStageLastUpdate?.noiseFloorDb ?? -54,
    gateOpenDb: liveNoiseSettings.openDb,
    autoCalPhase: twoStageLastUpdate?.autoCalPhase ?? 'off',
    manualOverride: twoStageLastUpdate?.manualOverride ?? false,
    stabilityPreset: liveStabilitySettings.preset,
    stabilityEnabled: liveStabilitySettings.enabled,
    vocabMode: liveVocabMode,
    detectionMode: liveDetectionMode,
    slashEnabled: liveSlashEnabled,
    stageState: 'idle',
    newlyVerified: false,
    isLatched: false,
    verifiedConfidence: 0,
    chromaAgreement: 0,
    inChordEnergyRatio: 0,
    rejectedCount: twoStageLastUpdate?.rejectedCount ?? 0,
    verifiedCount: twoStageLastUpdate?.verifiedCount ?? 0,
    windowProgress: 0,
    lastRejectReason: 'none',
    resetGen: liveResetGen,
    verifySeq: liveVerifySeq,
    rejectCode: 'none',
    rejectSeq: twoStageLastUpdate?.rejectSeq ?? 0,
    cycleHops: 0,
    cycleRestarts: 0,
    watchdogCount: twoStageLastUpdate?.watchdogCount ?? 0,
    lastRearm: 'none',
    verifyPath: 'none',
    qualityPath: 'none',
    evalCandidate: 'N',
    evalPRoot: 0,
    evalMargin: 0,
    evalConsistency: 0,
    evalChromaSim: 0,
    evalInChordEnergy: 0,
    evalPeakRmsDb: -96,
    evalLlrMargin: 0,
    polyphonyNeff: 1,
    transientHoldActive: false,
    confirmStreak: 0,
    smoothedMargin: 0,
    spuriousFlipCount: 0,
    suppressedFlickerCount: 0,
    dspMs: 0,
    inferMs: 0,
    rtf: 0,
    queueDepth: 0,
    emittedAtPerfMs: performance.now(),
  };
  twoStageLastUpdate = null;
  post({ type: 'live_update', update: resetUpdate });
}

function computePositiveFlux(rawLogCqt: Float32Array | number[]): number {
  if (!prevRawCqtLinForFlux) {
    prevRawCqtLinForFlux = new Float32Array(108);
    for (let b = 0; b < 108; b++) {
      prevRawCqtLinForFlux[b] = Math.expm1(Math.max(0, rawLogCqt[b] ?? 0));
    }
    return 0;
  }
  let posDiff = 0;
  let prevEnergy = 0;
  for (let b = 0; b < 108; b++) {
    const curV = Math.expm1(Math.max(0, rawLogCqt[b] ?? 0));
    const prevV = prevRawCqtLinForFlux[b];
    if (curV > prevV) posDiff += curV - prevV;
    prevEnergy += prevV;
    prevRawCqtLinForFlux[b] = curV;
  }
  return posDiff / (prevEnergy + 0.05);
}

function handleLiveStop(): void {
  liveActive = false;
  liveRunGen += 1;
  resetLiveObjects();
}

async function drainLiveQueue(): Promise<void> {
  if (drainingLiveQueue) return;
  const liveSlot = slots.live;
  if (!liveSlot) return;
  drainingLiveQueue = true;

  const runGen = liveRunGen;
  const liveSession = liveSlot.session;
  borrowSession(liveSession);

  const runDrain = async () => {
    try {
      const dsp = getDspParamsForSlot(liveSlot);
      const liveNormMean = liveSlot.normMean;
      const liveNormStd = liveSlot.normStd;
      const inputName = liveSession.inputNames[0] ?? 'cqt_window';
      const windowBuf = new Float32Array(dsp.windowLen * NUM_CQT_BINS);
      const chordLp = new Float32Array(NUM_CHORD_STATES);
      const bassLp = new Float32Array(NUM_BASS_CLASSES);
      const probs133Buf = new Float32Array(NUM_CHORD_STATES);
      const bassProbsBuf = new Float32Array(NUM_BASS_CLASSES);

      while (
        liveActive &&
        runGen === liveRunGen &&
        livePcmQueue.length > 0 &&
        slots.live === liveSlot &&
        streamProc &&
        liveDecoder &&
        liveVoicingTracker
      ) {
      // Guardrail #2 (`RFC-0008`): Never drop raw PCM samples! Always run sequential DSP
      // (`streamProc.push`), `liveNoiseGate`, and `liveMetaRing` (`L_a + 1`) on every chunk.
      // Only when ONNX backlog reaches ~170 ms (`>= 16` chunks @ 48 kHz, e.g. Mobile CDP 4x),
      // coalesce intermediate hops so ONNX runs on the freshest hop without ballooning lag.
      const coalesceThresholdChunks = Math.max(
        12,
        Math.round((0.17 * activeLiveSampleRate) / 512)
      );
      const coalesceBurst = livePcmQueue.length >= coalesceThresholdChunks;
      const chunksToDrain = coalesceBurst ? livePcmQueue.length : 1;

      const pendingHops: Array<{
        alignedFr: WasmStreamFrameJs;
        alignedGate: WasmNoiseGateDecisionJs;
        alignedSide: WasmSideChannelJs;
        latestFr: WasmStreamFrameJs;
        dspPerFrame: number;
      }> = [];

      for (let cIdx = 0; cIdx < chunksToDrain && livePcmQueue.length > 0; cIdx++) {
        const item = livePcmQueue.shift()!;
        const t0 = performance.now();
        const frames = streamProc.push(item.samples) as WasmStreamFrameJs[];
        const t1 = performance.now();
        const dspMsTotal = t1 - t0;

        if (!frames || frames.length === 0) {
          continue;
        }
        const dspPerFrame = dspMsTotal / frames.length;

        for (let fIdx = 0; fIdx < frames.length; fIdx++) {
          const fr = frames[fIdx];

          // `RFC-0009` 1.0x Isolation: `fr.raw_log_cqt` is strictly pre-AGC 1.0x CQT!
          const gateDec: WasmNoiseGateDecisionJs = liveNoiseGate
            ? (liveNoiseGate.process_frame(fr.rms_db, fr.raw_log_cqt) as WasmNoiseGateDecisionJs)
            : {
                gate_open: true,
                rms_db: fr.rms_db,
                harmonicity_score: 0,
                spectral_flatness: 0,
                open_db: liveNoiseSettings.openDb,
                noise_floor_db: liveNoiseSettings.openDb - 10,
              };
          streamProc.set_live_gate_open_hint(gateDec.gate_open);
          streamProc.set_live_agc_noise_floor(gateDec.noise_floor_db);

          const sideDec = evaluate_live_side_channel(
            fr.raw_log_cqt,
            gateDec.gate_open,
            liveSoloStreak
          ) as WasmSideChannelJs;
          liveSoloStreak = sideDec.solo_streak;

          // Causal `L_a = 2` (`92.88 ms`) Delay Line (`RFC-0008` Tier 1 #1):
          // Pair ONNX predictions (`target_pos = W - 1 - L_a = 29`) with the exact frame metadata
          // & gate + side-channel decisions belonging to `t - L_a`.
          liveMetaRing.push({ fr, gateDec, sideDec });
          const aligned =
            liveMetaRing.length > dsp.lookahead ? liveMetaRing.shift()! : { fr, gateDec, sideDec };

          pendingHops.push({
            alignedFr: aligned.fr,
            alignedGate: aligned.gateDec,
            alignedSide: aligned.sideDec,
            latestFr: fr,
            dspPerFrame,
          });
        }
      }

      if (pendingHops.length === 0) {
        continue;
      }

      const startInferIdx = coalesceBurst && pendingHops.length > 1 ? pendingHops.length - 1 : 0;
      if (startInferIdx > 0) {
        for (let skipIdx = 0; skipIdx < startInferIdx; skipIdx++) {
          const skipped = pendingHops[skipIdx];
          liveRingBuffer.shift();
          liveRingBuffer.push(Float32Array.from(skipped.latestFr.tuned_log_cqt));
          if (liveSmoother) {
            liveSmoother.observe_skipped_frame(
              skipped.alignedFr.raw_log_cqt,
              skipped.alignedGate.rms_db,
              skipped.alignedGate.gate_open
            );
          }
          if (liveDetectionMode === 'two_stage' && twoStageVerifier) {
            twoStageVerifier.observe_skipped_hop(
              skipped.alignedGate.gate_open,
              skipped.alignedGate.rms_db
            );
          }
        }
      }

      const qDepth = livePcmQueue.length;

      for (let hIdx = startInferIdx; hIdx < pendingHops.length; hIdx++) {
        if (
          !liveActive ||
          runGen !== liveRunGen ||
          slots.live !== liveSlot ||
          !liveDecoder ||
          !liveVoicingTracker
        ) {
          break;
        }
        const { alignedFr, alignedGate, alignedSide, latestFr, dspPerFrame } = pendingHops[hIdx];

        liveRingBuffer.shift();
        liveRingBuffer.push(Float32Array.from(latestFr.tuned_log_cqt));

        // Normalize W x 144 window in-place
        for (let w = 0; w < dsp.windowLen; w++) {
          const row = liveRingBuffer[w];
          const base = w * NUM_CQT_BINS;
          for (let b = 0; b < NUM_CQT_BINS; b++) {
            const sd = liveNormStd[b] > 1e-8 ? liveNormStd[b] : 1.0;
            windowBuf[base + b] = (row[b] - liveNormMean[b]) / sd;
          }
        }

        const tInf0 = performance.now();
        const tensor = new ort.Tensor('float32', windowBuf, [1, dsp.windowLen, NUM_CQT_BINS]);
        const outputs = await liveSession.run({ [inputName]: tensor });
        const rootData = outputs.root_logits.data as Float32Array;
        const qualData = outputs.quality_logits.data as Float32Array;
        const bassData = outputs.bass_logits.data as Float32Array;
        const bndData = outputs.boundary_prob.data as Float32Array;

        combineFactoredLogProbs133(rootData, qualData, 0, 0, chordLp, 0);
        logSoftmaxInto(bassData, 0, NUM_BASS_CLASSES, bassLp, 0);
        const bndProb = Math.min(1, Math.max(0, Number(bndData[0] ?? 0)));

        tensor.dispose();
        outputs.root_logits.dispose();
        outputs.quality_logits.dispose();
        outputs.bass_logits.dispose();
        outputs.boundary_prob.dispose();

        if (
          !liveActive ||
          runGen !== liveRunGen ||
          slots.live !== liveSlot ||
          !liveDecoder ||
          !liveVoicingTracker
        ) {
          break;
        }

        const positiveFlux = computePositiveFlux(alignedFr.raw_log_cqt);

        if (liveDetectionMode === 'two_stage' && twoStageVerifier) {
          for (let s = 0; s < NUM_CHORD_STATES; s++) {
            probs133Buf[s] = Math.exp(chordLp[s]);
          }
          for (let b = 0; b < NUM_BASS_CLASSES; b++) {
            bassProbsBuf[b] = Math.exp(bassLp[b]);
          }

          const tsDec = (
            typeof twoStageVerifier.step_with_boundary === 'function'
              ? twoStageVerifier.step_with_boundary(
                  probs133Buf,
                  bassProbsBuf,
                  alignedFr.raw_log_cqt,
                  alignedGate.gate_open,
                  alignedGate.rms_db,
                  alignedGate.harmonicity_score,
                  positiveFlux,
                  bndProb
                )
              : twoStageVerifier.step(
                  probs133Buf,
                  bassProbsBuf,
                  alignedFr.raw_log_cqt,
                  alignedGate.gate_open,
                  alignedGate.rms_db,
                  alignedGate.harmonicity_score,
                  positiveFlux
                )
          ) as WasmTwoStageDecisionJs;
          if (tsDec.newly_verified) {
            liveVerifySeq += 1;
          }
          const tInf1 = performance.now();
          const inferMs = tInf1 - tInf0;

          let top1S = NO_CHORD_STATE;
          let top1P = 0;
          let top2S = NO_CHORD_STATE;
          let top2P = 0;
          if (alignedGate.gate_open) {
            for (let s = 0; s < NO_CHORD_STATE; s++) {
              const p = probs133Buf[s];
              if (p > top1P) {
                top2S = top1S;
                top2P = top1P;
                top1S = s;
                top1P = p;
              } else if (p > top2P) {
                top2S = s;
                top2P = p;
              }
            }
          }

          let voicing: VoicingData | null = null;
          if (tsDec.is_latched && tsDec.latched_state < NO_CHORD_STATE) {
            const vKey = `${tsDec.latched_state}:${tsDec.latched_bass ?? -1}`;
            if (tsDec.newly_verified || !liveLastVoicing || vKey !== liveLastVoicingKey) {
              try {
                voicing = liveVoicingTracker.step(
                  tsDec.latched_state,
                  tsDec.latched_bass
                ) as VoicingData;
                liveLastVoicing = voicing;
                liveLastVoicingKey = vKey;
              } catch {
                voicing = liveLastVoicing;
              }
            } else {
              voicing = liveLastVoicing;
            }
          } else {
            liveLastVoicing = null;
            liveLastVoicingKey = 'N';
          }

          const latchedHarte = stateBassToHarte(tsDec.latched_state, tsDec.latched_bass);
          const totalFrameMs = dspPerFrame + inferMs;
          const rtf = totalFrameMs / dsp.hopMs;
          const update: LiveChordUpdate = {
            frameIndex: latestFr.frame_index,
            timestampSec: alignedFr.timestamp_sec,
            tentativeState: alignedGate.gate_open ? top1S : NO_CHORD_STATE,
            tentativeBass: null,
            tentativeSymbol: alignedGate.gate_open ? stateBassToSymbol(top1S, null) : 'N',
            tentativeHarte: alignedGate.gate_open ? stateBassToHarte(top1S, null) : 'N',
            tentativeConfidence: alignedGate.gate_open ? Number(top1P.toFixed(4)) : 0,
            top2State: alignedGate.gate_open ? top2S : NO_CHORD_STATE,
            top2Bass: null,
            top2Symbol: alignedGate.gate_open ? stateBassToSymbol(top2S, null) : '',
            top2Confidence: alignedGate.gate_open ? Number(top2P.toFixed(4)) : 0,
            committed: {
              frameIndex: alignedFr.frame_index,
              state: tsDec.latched_state,
              bass: tsDec.latched_bass ?? null,
              symbol: tsDec.latched_symbol,
              harte: latchedHarte,
            },
            voicing,
            tuningCents: latestFr.tuning_cents,
            tuningConfidence: latestFr.tuning_confidence,
            tuningActive: latestFr.tuning_confidence > 0.55,
            soloLikely: alignedGate.gate_open && alignedSide.solo_likely,
            gateOpen: alignedGate.gate_open,
            rmsDb: Number(alignedGate.rms_db.toFixed(1)),
            agcGainDb: Number((alignedFr.agc_gain_db ?? 0).toFixed(2)),
            harmonicityScore: Number(alignedGate.harmonicity_score.toFixed(2)),
            spectralFlatness: Number(alignedGate.spectral_flatness.toFixed(3)),
            noiseFloorDb: Number(alignedGate.noise_floor_db.toFixed(1)),
            gateOpenDb: Number(alignedGate.open_db.toFixed(1)),
            autoCalPhase: alignedGate.auto_cal_phase ?? 'off',
            manualOverride: Boolean(alignedGate.manual_override),
            stabilityPreset: liveStabilitySettings.preset,
            stabilityEnabled: liveStabilitySettings.enabled,
            vocabMode: liveVocabMode,
            detectionMode: 'two_stage',
            slashEnabled: liveSlashEnabled,
            stageState: tsDec.stage_state,
            newlyVerified: tsDec.newly_verified,
            isLatched: tsDec.is_latched,
            verifiedConfidence: Number(tsDec.verified_confidence.toFixed(4)),
            chromaAgreement: Number(tsDec.chroma_agreement.toFixed(4)),
            inChordEnergyRatio: Number(tsDec.in_chord_energy_ratio.toFixed(4)),
            rejectedCount: tsDec.rejected_count,
            verifiedCount: tsDec.verified_count,
            windowProgress: Number(tsDec.window_progress.toFixed(3)),
            lastRejectReason: tsDec.last_reject_reason,
            resetGen: liveResetGen,
            verifySeq: liveVerifySeq,
            rejectCode: tsDec.reject_code ?? 'none',
            rejectSeq: tsDec.reject_seq ?? 0,
            cycleHops: tsDec.cycle_hops ?? 0,
            cycleRestarts: tsDec.cycle_restarts ?? 0,
            watchdogCount: tsDec.watchdog_count ?? 0,
            lastRearm: tsDec.last_rearm ?? 'none',
            verifyPath: tsDec.verify_path ?? 'none',
            qualityPath: tsDec.quality_path ?? 'none',
            evalCandidate: tsDec.eval_candidate ?? 'N',
            evalPRoot: Number((tsDec.eval_p_root ?? 0).toFixed(4)),
            evalMargin: Number((tsDec.eval_margin ?? 0).toFixed(4)),
            evalConsistency: Number((tsDec.eval_consistency ?? 0).toFixed(4)),
            evalChromaSim: Number((tsDec.eval_chroma_sim ?? 0).toFixed(4)),
            evalInChordEnergy: Number((tsDec.eval_in_chord_energy ?? 0).toFixed(4)),
            evalPeakRmsDb: Number((tsDec.eval_peak_rms_db ?? -96).toFixed(1)),
            evalFusedPost: Number((tsDec.eval_fused_post ?? 0).toFixed(4)),
            evalLlrMargin: Number(
              (typeof tsDec.eval_llr_margin === 'number' && Number.isFinite(tsDec.eval_llr_margin)
                ? tsDec.eval_llr_margin
                : 0
              ).toFixed(4)
            ) + 0,
            polyphonyNeff: Number(alignedSide.n_eff.toFixed(2)),
            transientHoldActive: false,
            confirmStreak: 0,
            smoothedMargin: 0,
            spuriousFlipCount: 0,
            suppressedFlickerCount: tsDec.rejected_count,
            dspMs: Number(dspPerFrame.toFixed(3)),
            inferMs: Number(inferMs.toFixed(3)),
            rtf: Number(rtf.toFixed(4)),
            queueDepth: qDepth,
            emittedAtPerfMs: performance.now(),
          };

          twoStageLastUpdate = update;
          post({ type: 'live_update', update });
          continue;
        }

        // Lapis 1 (Weighted EMA) + Lapis 3 (Strum Transient Hold) -> Lapis 2 (Boundary-coupled Sticky LiveDecoder)
        const preDec: WasmPreDecodeOutputJs | null = liveSmoother
          ? (liveSmoother.pre_decode(
              chordLp,
              bndProb,
              alignedFr.raw_log_cqt,
              alignedGate.rms_db,
              alignedGate.harmonicity_score,
              alignedGate.spectral_flatness,
              alignedGate.gate_open,
              alignedGate.open_db
            ) as WasmPreDecodeOutputJs)
          : null;

        if (preDec && preDec.smoothed_chord_log_probs.length === NUM_CHORD_STATES) {
          for (let s = 0; s < NUM_CHORD_STATES; s++) {
            chordLp[s] = preDec.smoothed_chord_log_probs[s];
          }
        }
        const transientHold = Boolean(preDec?.transient_hold_active);
        const stayBias = preDec ? preDec.stay_bias : 0.0;
        const bndReleaseThr = preDec ? preDec.boundary_release_threshold : 0.38;

        const dec: WasmLiveDecisionJs = liveNoiseSettings.gateEnabled
          ? (liveDecoder.step_live_gated(
              chordLp,
              bassLp,
              bndProb,
              alignedGate.gate_open,
              liveNoiseSettings.minChordConfidence,
              0.06,
              0.80,
              stayBias,
              bndReleaseThr,
              liveVocabMode,
              alignedSide.maj7_overtone_mask,
              Uint16Array.from(alignedSide.slash_bass_allowed_by_root)
            ) as WasmLiveDecisionJs)
          : (liveDecoder.step(chordLp, bassLp, bndProb) as WasmLiveDecisionJs);

        // Pair `dec.committed` (`t - L_v`) strictly with frame `(t - L_v)`'s own `transientHold` & `gateOpen`.
        liveHoldRing.push({ transientHold, gateOpen: alignedGate.gate_open });
        const committedMeta =
          liveHoldRing.length > liveConfig.viterbiLag
            ? liveHoldRing.shift()!
            : { transientHold, gateOpen: alignedGate.gate_open };

        // Lapis 4 (Root-Family Display Hysteresis & K-Frame Confirmation) applied to committed output
        const rawCommitted = dec.committed;
        const rawTargetState = rawCommitted ? rawCommitted.state : dec.tentative_state;
        const rawTargetBass = rawCommitted ? rawCommitted.bass : dec.tentative_bass;
        const rawTargetIdx = rawCommitted ? rawCommitted.frame_index : dec.frame_index;

        const postDec: WasmPostDecodeDecisionJs | null =
          liveSmoother && (rawCommitted !== null || liveConfig.viterbiLag === 0)
            ? (liveSmoother.post_decode(
                rawTargetState,
                rawTargetBass,
                rawTargetIdx,
                committedMeta.gateOpen,
                committedMeta.transientHold
              ) as WasmPostDecodeDecisionJs)
            : null;
        const tInf1 = performance.now();
        const inferMs = tInf1 - tInf0;

        const rawStabCommitted =
          postDec !== null
            ? {
                frameIndex: postDec.frame_index,
                state: postDec.state,
                bass: postDec.bass,
                symbol: postDec.symbol,
                harte: stateBassToHarte(postDec.state, postDec.bass),
              }
            : rawCommitted
              ? {
                  frameIndex: rawCommitted.frame_index,
                  state: rawCommitted.state,
                  bass: rawCommitted.bass,
                  symbol: rawCommitted.symbol,
                  harte: stateBassToHarte(rawCommitted.state, rawCommitted.bass),
                }
              : null;

        const streamSlashActive = liveSlashEnabled && liveVocabMode !== 'simple';
        const stabilizedCommitted = rawStabCommitted
          ? (() => {
              const norm = stripSlashIfDisabled(
                rawStabCommitted.state,
                rawStabCommitted.bass,
                streamSlashActive
              );
              return {
                frameIndex: rawStabCommitted.frameIndex,
                state: rawStabCommitted.state,
                bass: norm.bass,
                symbol: streamSlashActive ? rawStabCommitted.symbol : norm.symbol,
                harte: norm.harte,
              };
            })()
          : null;
        const normTent = stripSlashIfDisabled(
          dec.tentative_state,
          dec.tentative_bass,
          streamSlashActive
        );
        const normTop2 = stripSlashIfDisabled(dec.top2_state, dec.top2_bass, streamSlashActive);

        // Track ergonomic voicing using stabilized committed chord (or tentative during initial lag warmup)
        const targetState = stabilizedCommitted ? stabilizedCommitted.state : dec.tentative_state;
        const targetBass = stabilizedCommitted ? stabilizedCommitted.bass : normTent.bass;
        let voicing: VoicingData | null = liveLastVoicing;

        if (targetState === NO_CHORD_STATE) {
          voicing = null;
          liveLastVoicing = null;
          liveLastVoicingKey = 'N';
        } else {
          const vKey = `${targetState}:${targetBass ?? -1}`;
          if (vKey !== liveLastVoicingKey) {
            try {
              voicing = liveVoicingTracker.step(targetState, targetBass) as VoicingData;
              liveLastVoicing = voicing;
              liveLastVoicingKey = vKey;
            } catch {
              voicing = liveLastVoicing;
            }
          }
        }

        const totalFrameMs = dspPerFrame + inferMs;
        const rtf = totalFrameMs / dsp.hopMs;
        const update: LiveChordUpdate = {
          frameIndex: latestFr.frame_index,
          timestampSec: alignedFr.timestamp_sec,
          tentativeState: dec.tentative_state,
          tentativeBass: normTent.bass,
          tentativeSymbol: streamSlashActive ? dec.tentative_symbol : normTent.symbol,
          tentativeHarte: normTent.harte,
          tentativeConfidence: dec.tentative_confidence,
          top2State: dec.top2_state,
          top2Bass: normTop2.bass,
          top2Symbol: streamSlashActive ? dec.top2_symbol : normTop2.symbol,
          top2Confidence: dec.top2_confidence,
          committed: stabilizedCommitted,
          voicing,
          tuningCents: latestFr.tuning_cents,
          tuningConfidence: latestFr.tuning_confidence,
          tuningActive: latestFr.tuning_confidence > 0.55,
          soloLikely: isLowConfidenceOrSolo(
            dec.tentative_confidence,
            dec.top2_confidence,
            dec.tentative_state,
            liveNoiseSettings.minChordConfidence,
            alignedSide.solo_likely
          ),
          gateOpen: alignedGate.gate_open,
          rmsDb: Number(alignedGate.rms_db.toFixed(1)),
          agcGainDb: Number((alignedFr.agc_gain_db ?? 0).toFixed(2)),
          harmonicityScore: Number(alignedGate.harmonicity_score.toFixed(2)),
          spectralFlatness: Number(alignedGate.spectral_flatness.toFixed(3)),
          noiseFloorDb: Number(alignedGate.noise_floor_db.toFixed(1)),
          gateOpenDb: Number(alignedGate.open_db.toFixed(1)),
          autoCalPhase: alignedGate.auto_cal_phase ?? 'off',
          manualOverride: Boolean(alignedGate.manual_override),
          stabilityPreset: liveStabilitySettings.preset,
          stabilityEnabled: liveStabilitySettings.enabled,
          vocabMode: liveVocabMode,
          detectionMode: 'streaming',
          slashEnabled: streamSlashActive,
          resetGen: liveResetGen,
          verifySeq: liveVerifySeq,
          polyphonyNeff: Number(alignedSide.n_eff.toFixed(2)),
          transientHoldActive: transientHold,
          confirmStreak: postDec?.confirm_streak ?? 0,
          smoothedMargin: Number((postDec?.smoothed_margin ?? 0).toFixed(3)),
          spuriousFlipCount: postDec?.spurious_flip_count ?? 0,
          suppressedFlickerCount: postDec?.suppressed_flicker_count ?? 0,
          dspMs: Number(dspPerFrame.toFixed(3)),
          inferMs: Number(inferMs.toFixed(3)),
          rtf: Number(rtf.toFixed(4)),
          queueDepth: qDepth,
          emittedAtPerfMs: performance.now(),
        };

        post({ type: 'live_update', update });
      }
      }
    } catch (err) {
      if (liveActive && runGen === liveRunGen && slots.live === liveSlot) {
        post({
          type: 'error',
          code: 'LIVE_RUNTIME_ERROR',
          message: err instanceof Error ? err.message : String(err),
        });
      }
    } finally {
      await unborrowSession(liveSession);
      drainingLiveQueue = false;
      drainLivePromise = null;
    }
  };

  drainLivePromise = runDrain();
  await drainLivePromise;
}

function solveStudioVoicings(
  segSpecs: Array<{ state: number; bass: number | null }>,
  tuning: TuningId,
  profile: OptimizationProfileId,
  capoChoice: number | 'auto'
): {
  activeCapo: number;
  totalCost: number;
  voicings: Array<VoicingData | null>;
  autoCapo: AutoCapoSummary;
} {
  if (!voicingSolver) {
    throw new Error('WASM VoicingSolver is not initialized');
  }

  // Filter non-N chord indices so DP solves smooth trajectories across actual playable chords
  const chordIndices: number[] = [];
  const chordInputs: Array<{ state: number; bass: number | null }> = [];
  for (let i = 0; i < segSpecs.length; i++) {
    if (segSpecs[i].state >= 0 && segSpecs[i].state < NO_CHORD_STATE) {
      chordIndices.push(i);
      chordInputs.push({ state: segSpecs[i].state, bass: segSpecs[i].bass });
    }
  }

  if (chordInputs.length === 0) {
    return {
      activeCapo: typeof capoChoice === 'number' ? capoChoice : 0,
      totalCost: 0,
      voicings: segSpecs.map(() => null),
      autoCapo: {
        bestCapo: 0,
        bestObjective: 0,
        capoObjectives: Array.from({ length: 8 }, (_, c) => ({ capo: c, objective: 0 })),
        bestVoicings: [],
      },
    };
  }

  const autoRaw = voicingSolver.optimize_auto_capo(chordInputs, tuning, profile) as WasmAutoCapoJs;
  const autoCapo: AutoCapoSummary = {
    bestCapo: autoRaw.best_capo,
    bestObjective: autoRaw.best_objective,
    capoObjectives: autoRaw.capo_objectives.map(([capo, objective]) => ({ capo, objective })),
    bestVoicings: autoRaw.best_voicings,
  };

  let activeCapo: number;
  let totalCost: number;
  let solvedChordVoicings: VoicingData[];

  if (capoChoice === 'auto' || capoChoice === autoCapo.bestCapo) {
    activeCapo = autoCapo.bestCapo;
    totalCost = autoCapo.bestObjective;
    solvedChordVoicings = autoCapo.bestVoicings;
  } else {
    activeCapo = Math.max(0, Math.min(7, Math.round(capoChoice)));
    const prog = voicingSolver.optimize_progression(
      chordInputs,
      tuning,
      activeCapo,
      profile
    ) as WasmProgressionJs;
    totalCost = prog.total_cost;
    solvedChordVoicings = prog.voicings;
  }

  const voicings: Array<VoicingData | null> = segSpecs.map(() => null);
  for (let k = 0; k < chordIndices.length; k++) {
    voicings[chordIndices[k]] = solvedChordVoicings[k] ?? null;
  }

  return { activeCapo, totalCost, voicings, autoCapo };
}

async function handleStudioAnalyze(
  req: Extract<WorkerRequest, { type: 'studio_analyze' }>
): Promise<void> {
  // Hazard H1: Under v1.3-dual, NEVER fall back to slots.live (L_a=2 AcousticPro) for File Studio
  const studioSlot =
    activeRequestedGeneration === 'v1.3-dual' ? slots.studio : (slots.studio ?? slots.live);
  if (!studioSlot || !wasmInitialized || !studioSlot.hsmmDecoder || !voicingSolver) {
    post({
      type: 'error',
      requestId: req.requestId,
      code: 'MODEL_NOT_READY',
      message: 'Model is not loaded yet.',
    });
    return;
  }

  const tStart = performance.now();
  const dsp = getDspParamsForSlot(studioSlot);
  const studioSession = studioSlot.session;
  const studioHsmm = studioSlot.hsmmDecoder;
  const studioNormMean = studioSlot.normMean;
  const studioNormStd = studioSlot.normStd;
  const studioLookahead = studioSlot.lookahead;
  studioPass1Cache = null;

  borrowSession(studioSession);
  borrowHsmm(studioHsmm);
  try {
    // Stage 06N: Clamped active-frame loudness normalization for offline File Studio only
  // (pass-through deadband [-26, -14] dBFS; Live Mic untouched).
  const {
    pcm: studioSamples,
    activeRmsDb: inputActiveRmsDb,
    appliedGainDb: inputAppliedGainDb,
  } = normalizeStudioAudioPcm(req.samples, req.sampleRate);

  // Stage 1: Streaming-parity WASM DSP (live_hpf_enabled=false to preserve exact P1/P2/P3 parity)
  post({ type: 'studio_progress', requestId: req.requestId, stage: 'dsp', percent: 2 });
  const tDsp0 = performance.now();
  const proc = new WasmStreamProcessor(
    req.sampleRate,
    dsp.windowName,
    dsp.rho,
    null,
    null,
    dsp.gamma,
    dsp.hopSize,
    true,
    false
  );

  const rawFrames: Float32Array[] = [];
  const rawLogCqtFrames: Float32Array[] = [];
  let centsWeightedSum = 0;
  let centsWeightTotal = 0;

  try {
    const chunkLen = Math.max(4096, req.sampleRate); // ~1 second per progress update
    for (let off = 0; off < studioSamples.length; off += chunkLen) {
      const slice = studioSamples.subarray(off, Math.min(studioSamples.length, off + chunkLen));
      const chunkFrames = proc.push(slice) as WasmStreamFrameJs[];
      for (const fr of chunkFrames) {
        rawFrames.push(Float32Array.from(fr.tuned_log_cqt));
        rawLogCqtFrames.push(Float32Array.from(fr.raw_log_cqt));
        const w = Math.max(0.05, fr.tuning_confidence);
        centsWeightedSum += fr.tuning_cents * w;
        centsWeightTotal += w;
      }
      const frac = Math.min(1, (off + slice.length) / Math.max(1, studioSamples.length));
      post({
        type: 'studio_progress',
        requestId: req.requestId,
        stage: 'dsp',
        percent: Math.round(2 + frac * 26),
      });
    }
    const tailFrames = proc.flush() as WasmStreamFrameJs[];
    for (const fr of tailFrames) {
      rawFrames.push(Float32Array.from(fr.tuned_log_cqt));
      rawLogCqtFrames.push(Float32Array.from(fr.raw_log_cqt));
    }
  } finally {
    proc.free();
  }
  const tDsp1 = performance.now();

  const numFrames = rawFrames.length;
  const durationSec = studioSamples.length / req.sampleRate;
  const meanTuningCents = centsWeightTotal > 0 ? centsWeightedSum / centsWeightTotal : 0;

  // Stage 2: Batched ONNX Runtime Web WASM Inference
  const tInf0 = performance.now();
  const chordLpFlat = new Float32Array(numFrames * NUM_CHORD_STATES);
  const bassLpFlat = new Float32Array(numFrames * NUM_BASS_CLASSES);
  const boundaryProbs = new Float32Array(numFrames);
  const batchSize = 32;
  const inputName = studioSession.inputNames[0] ?? 'cqt_window';

  for (let s0 = 0; s0 < numFrames; s0 += batchSize) {
    const bLen = Math.min(batchSize, numFrames - s0);
    const batchData = new Float32Array(bLen * dsp.windowLen * NUM_CQT_BINS);
    for (let i = 0; i < bLen; i++) {
      buildNormalizedCausalWindow(
        rawFrames,
        s0 + i,
        studioNormMean,
        studioNormStd,
        dsp.windowLen,
        studioLookahead,
        batchData,
        i * dsp.windowLen * NUM_CQT_BINS
      );
    }

    const inputTensor = new ort.Tensor('float32', batchData, [bLen, dsp.windowLen, NUM_CQT_BINS]);
    const outputs = await studioSession.run({ [inputName]: inputTensor });
    const rData = outputs.root_logits.data as Float32Array;
    const qData = outputs.quality_logits.data as Float32Array;
    const bData = outputs.bass_logits.data as Float32Array;
    const bndData = outputs.boundary_prob.data as Float32Array;

    for (let i = 0; i < bLen; i++) {
      const frameIdx = s0 + i;
      combineFactoredLogProbs133(
        rData,
        qData,
        i * 13,
        i * 12,
        chordLpFlat,
        frameIdx * NUM_CHORD_STATES
      );
      logSoftmaxInto(bData, i * NUM_BASS_CLASSES, NUM_BASS_CLASSES, bassLpFlat, frameIdx * NUM_BASS_CLASSES);
      boundaryProbs[frameIdx] = Math.min(1, Math.max(0, Number(bndData[i] ?? 0)));
    }

    inputTensor.dispose();
    outputs.root_logits.dispose();
    outputs.quality_logits.dispose();
    outputs.bass_logits.dispose();
    outputs.boundary_prob.dispose();

    const frac = Math.min(1, (s0 + bLen) / Math.max(1, numFrames));
    post({
      type: 'studio_progress',
      requestId: req.requestId,
      stage: 'inference',
      percent: Math.round(28 + frac * 54),
    });
  }
  const tInf1 = performance.now();

  const hopSec = dsp.hopSize / dsp.sampleRate;
  const vocabMode: StudioVocabModeId = req.vocabMode ?? DEFAULT_STUDIO_VOCAB_MODE;
  const rawLogCqtFlat = flattenRawLogCqtFrames(rawLogCqtFrames, NUM_CQT_BINS);

  const cache: StudioPass1Cache = {
    fileName: req.fileName,
    durationSec,
    sampleRateHz: req.sampleRate,
    numFrames,
    meanTuningCents,
    hopSec,
    chordLpFlat,
    bassLpFlat,
    boundaryProbs,
    rawLogCqtFlat,
    dspMs: tDsp1 - tDsp0,
    inferMs: tInf1 - tInf0,
    tuning: req.tuning,
    profile: req.profile,
    capo: req.capo,
    vocabMode,
    inputActiveRmsDb: Number(inputActiveRmsDb.toFixed(1)),
    inputAppliedGainDb: Number(inputAppliedGainDb.toFixed(1)),
  };
    const studioSlotStillActive =
      activeRequestedGeneration === 'v1.3-dual'
        ? slots.studio === studioSlot
        : slots.studio === studioSlot || (slots.studio === null && slots.live === studioSlot);
    if (studioSlotStillActive) {
      studioPass1Cache = cache;
    }

    // Stage 3 & 4: Stage 06O Boundary-Coupled Song HSMM + Interior Rescore + Ergonomic DP Voicing
    const result = buildStudioAnalysisResult({
      cache,
      vocabMode,
      tuning: req.tuning,
      profile: req.profile,
      capo: req.capo,
      decodeSong: (lp, bp, bnd, cqt, hs, vm) =>
        decode_studio_song_wasm(lp, bp, bnd, cqt, hs, vm) as RawStudioDecodeResult,
      solveVoicings: solveStudioVoicings,
      includePass1Timings: true,
      wallStartMs: tStart,
      onStage: (stage) => {
        post({
          type: 'studio_progress',
          requestId: req.requestId,
          stage,
          percent: stage === 'hsmm' ? 85 : 93,
        });
      },
    });

    post({ type: 'studio_result', requestId: req.requestId, result });
  } finally {
    unborrowHsmm(studioHsmm);
    await unborrowSession(studioSession);
  }
}

function summarizeSymbolSequence(symbols: string[]): Diagnostic4WayPathSummary {
  const nonNSequence: string[] = [];
  let activeCount = 0;
  for (const sym of symbols) {
    if (sym !== 'N' && sym !== '—') {
      activeCount += 1;
      if (nonNSequence[nonNSequence.length - 1] !== sym) {
        nonNSequence.push(sym);
      }
    }
  }
  return {
    nonNSequence,
    uniqueChords: [...new Set(nonNSequence)],
    activeChordFramePct:
      symbols.length > 0 ? Number(((activeCount / symbols.length) * 100).toFixed(2)) : 0,
    totalFrames: symbols.length,
  };
}

/**
 * 4-Way A/B Forensic Diagnostic Replay (`RFC-0008` Bagian 3.1):
 * Replays the exact same PCM buffer across:
 * 1. `studioHsmm`: Offline `FactoredHsmm` (no HPF, no Pre-AGC, no 06C/06D)
 * 2. `liveRaw`: Causal `LiveDecoder::step` (no HPF, no Pre-AGC, no 06C/06D)
 * 3. `liveSoftAgc`: Causal `LiveDecoder::step` + `HPF 60 Hz` + Branch-isolated Soft Pre-AGC (`-20 dBFS`)
 * 4. `liveFull06f`: Full Stage 06F stack (`HPF 60 Hz` + Soft Pre-AGC + `L_a=2` aligned Gate + Root-Family Smoother)
 */
async function handleLiveDiagnosePcm(
  req: Extract<WorkerRequest, { type: 'live_diagnose_pcm' }>
): Promise<void> {
  const liveSlot = slots.live;
  if (!liveSlot || !wasmInitialized || !liveSlot.hsmmDecoder) {
    post({
      type: 'error',
      requestId: req.requestId,
      code: 'MODEL_NOT_READY',
      message: 'Model is not loaded yet.',
    });
    return;
  }
  try {
    assertVariantAllowedInMode(
      liveSlot.variant,
      liveSlot.lookahead,
      liveSlot.offlineSymmetric,
      'live'
    );
  } catch (err) {
    post({
      type: 'error',
      requestId: req.requestId,
      code: OFFLINE_MODEL_FORBIDDEN_IN_LIVE,
      message: err instanceof Error ? err.message : OFFLINE_MODEL_FORBIDDEN_IN_LIVE,
    });
    return;
  }

  const ortSession = liveSlot.session;
  const liveNormMean = liveSlot.normMean;
  const liveNormStd = liveSlot.normStd;
  const liveHsmm = liveSlot.hsmmDecoder;
  const dsp = getDspParamsForSlot(liveSlot);
  const inputName = ortSession.inputNames[0] ?? 'cqt_window';

  borrowSession(ortSession);
  borrowHsmm(liveHsmm);
  try {
    const diagNoise = { ...liveNoiseSettings };
  const diagStability = { ...liveStabilitySettings };
  const diagAgc = { ...liveAgcSettings };
  const diagLag = liveConfig.viterbiLag;
  const diagVocab: LiveVocabModeId = req.vocabMode ?? liveVocabMode;

  const extractStreamFrames = (hpfOn: boolean, agcOn: boolean): WasmStreamFrameJs[] => {
    const proc = new WasmStreamProcessor(
      req.sampleRate,
      dsp.windowName,
      dsp.rho,
      null,
      null,
      dsp.gamma,
      dsp.hopSize,
      true,
      hpfOn
    );
    if (hpfOn || agcOn) {
      proc.set_live_stream_mode(true);
    }
    let diagGate: WasmLiveNoiseGate | null = null;
    if (agcOn) {
      proc.set_live_agc(
        diagAgc.autoGainEnabled,
        diagAgc.targetRmsDb,
        22.0,
        diagAgc.manualBoostDb,
        diagNoise.openDb - 10
      );
      diagGate = new WasmLiveNoiseGate(
        diagNoise.preset,
        diagNoise.openDb,
        diagNoise.minHarmonicity,
        diagNoise.harmonicGateEnabled,
        diagNoise.gateEnabled
      );
      diagGate.update_config(
        diagNoise.openDb,
        diagNoise.minHarmonicity,
        diagNoise.maxSpectralFlatness,
        diagNoise.harmonicGateEnabled,
        diagNoise.gateEnabled
      );
    }
    const all: WasmStreamFrameJs[] = [];
    try {
      const chunk = 512;
      const pushAndTrack = (frs: WasmStreamFrameJs[]) => {
        for (const f of frs) {
          if (diagGate) {
            const g = diagGate.process_frame(f.rms_db, f.raw_log_cqt) as WasmNoiseGateDecisionJs;
            proc.set_live_gate_open_hint(g.gate_open);
            proc.set_live_agc_noise_floor(g.noise_floor_db);
          }
          all.push(f);
        }
      };
      for (let off = 0; off < req.samples.length; off += chunk) {
        const sub = req.samples.subarray(off, Math.min(req.samples.length, off + chunk));
        pushAndTrack(proc.push(sub) as WasmStreamFrameJs[]);
      }
      pushAndTrack(proc.flush() as WasmStreamFrameJs[]);
    } finally {
      if (diagGate) {
        diagGate.free();
      }
      proc.free();
    }
    return all;
  };

  const runBatchCausalInference = async (frames: WasmStreamFrameJs[]) => {
    const n = frames.length;
    const tuned = frames.map((f) => Float32Array.from(f.tuned_log_cqt));
    const chordLpFlat = new Float32Array(n * NUM_CHORD_STATES);
    const bassLpFlat = new Float32Array(n * NUM_BASS_CLASSES);
    const bndProbs = new Float32Array(n);

    // Causal rolling ring simulation matching exact live streaming window `[1, 32, 144]`
    const ring = Array.from({ length: dsp.windowLen }, () => new Float32Array(NUM_CQT_BINS));
    const batchSize = 32;
    const windows = new Float32Array(n * dsp.windowLen * NUM_CQT_BINS);

    for (let t = 0; t < n; t++) {
      ring.shift();
      ring.push(tuned[t]);
      const winOff = t * dsp.windowLen * NUM_CQT_BINS;
      for (let w = 0; w < dsp.windowLen; w++) {
        const row = ring[w];
        const base = winOff + w * NUM_CQT_BINS;
        for (let b = 0; b < NUM_CQT_BINS; b++) {
          const sd = liveNormStd[b] > 1e-8 ? liveNormStd[b] : 1.0;
          windows[base + b] = (row[b] - liveNormMean[b]) / sd;
        }
      }
    }

    for (let s0 = 0; s0 < n; s0 += batchSize) {
      const bLen = Math.min(batchSize, n - s0);
      const sub = windows.subarray(
        s0 * dsp.windowLen * NUM_CQT_BINS,
        (s0 + bLen) * dsp.windowLen * NUM_CQT_BINS
      );
      const tensor = new ort.Tensor('float32', sub, [bLen, dsp.windowLen, NUM_CQT_BINS]);
      const outputs = await ortSession.run({ [inputName]: tensor });
      const rData = outputs.root_logits.data as Float32Array;
      const qData = outputs.quality_logits.data as Float32Array;
      const bData = outputs.bass_logits.data as Float32Array;
      const bndData = outputs.boundary_prob.data as Float32Array;

      for (let i = 0; i < bLen; i++) {
        const fIdx = s0 + i;
        combineFactoredLogProbs133(rData, qData, i * 13, i * 12, chordLpFlat, fIdx * NUM_CHORD_STATES);
        logSoftmaxInto(bData, i * NUM_BASS_CLASSES, NUM_BASS_CLASSES, bassLpFlat, fIdx * NUM_BASS_CLASSES);
        bndProbs[fIdx] = Math.min(1, Math.max(0, Number(bndData[i] ?? 0)));
      }
      tensor.dispose();
      outputs.root_logits.dispose();
      outputs.quality_logits.dispose();
      outputs.bass_logits.dispose();
      outputs.boundary_prob.dispose();
    }

    // Also compute offline centered/causal studio windows for exact File Studio HSMM parity
    const studioChordLpFlat = new Float32Array(n * NUM_CHORD_STATES);
    const studioBassLpFlat = new Float32Array(n * NUM_BASS_CLASSES);
    for (let s0 = 0; s0 < n; s0 += batchSize) {
      const bLen = Math.min(batchSize, n - s0);
      const batchData = new Float32Array(bLen * dsp.windowLen * NUM_CQT_BINS);
      for (let i = 0; i < bLen; i++) {
        buildNormalizedCausalWindow(
          tuned,
          s0 + i,
          liveNormMean,
          liveNormStd,
          dsp.windowLen,
          dsp.lookahead,
          batchData,
          i * dsp.windowLen * NUM_CQT_BINS
        );
      }
      const tensor = new ort.Tensor('float32', batchData, [bLen, dsp.windowLen, NUM_CQT_BINS]);
      const outputs = await ortSession.run({ [inputName]: tensor });
      const rData = outputs.root_logits.data as Float32Array;
      const qData = outputs.quality_logits.data as Float32Array;
      const bData = outputs.bass_logits.data as Float32Array;
      for (let i = 0; i < bLen; i++) {
        const fIdx = s0 + i;
        combineFactoredLogProbs133(
          rData,
          qData,
          i * 13,
          i * 12,
          studioChordLpFlat,
          fIdx * NUM_CHORD_STATES
        );
        logSoftmaxInto(
          bData,
          i * NUM_BASS_CLASSES,
          NUM_BASS_CLASSES,
          studioBassLpFlat,
          fIdx * NUM_BASS_CLASSES
        );
      }
      tensor.dispose();
      outputs.root_logits.dispose();
      outputs.quality_logits.dispose();
      outputs.bass_logits.dispose();
      outputs.boundary_prob.dispose();
    }

    return { chordLpFlat, bassLpFlat, bndProbs, studioChordLpFlat, studioBassLpFlat };
  };

  const unboostedFrames = extractStreamFrames(false, false);
  const agcFrames = extractStreamFrames(true, true);

  const unboostedInf = await runBatchCausalInference(unboostedFrames);
  const agcInf = await runBatchCausalInference(agcFrames);

  // Path 1: File Studio FactoredHsmm (unboosted)
  const hsmmRes =
    unboostedFrames.length > 0
      ? (liveHsmm.decode(
          unboostedInf.studioChordLpFlat,
          unboostedFrames.length,
          unboostedInf.studioBassLpFlat
        ) as WasmHsmmResultJs)
      : { total_score: 0, frame_states: [], segments: [] };
  const studioSymbols = hsmmRes.frame_states.map((st) => stateBassToSymbol(st, null));

  // Path 2: Live Raw (unboosted, 06C OFF, 06D OFF)
  const decRaw = buildLiveDecoderForLag(2, liveSlot);
  const rawSymbols: string[] = [];
  try {
    for (let t = 0; t < unboostedFrames.length; t++) {
      const cLp = unboostedInf.chordLpFlat.subarray(t * NUM_CHORD_STATES, (t + 1) * NUM_CHORD_STATES);
      const bLp = unboostedInf.bassLpFlat.subarray(t * NUM_BASS_CLASSES, (t + 1) * NUM_BASS_CLASSES);
      const out = decRaw.step(cLp, bLp, unboostedInf.bndProbs[t]) as WasmLiveDecisionJs;
      rawSymbols.push(out.committed?.symbol ?? out.tentative_symbol);
    }
  } finally {
    decRaw.free();
  }

  // Path 3: Live + Soft Pre-AGC (06C OFF, 06D OFF)
  const decAgc = buildLiveDecoderForLag(2, liveSlot);
  const agcSymbols: string[] = [];
  try {
    for (let t = 0; t < agcFrames.length; t++) {
      const cLp = agcInf.chordLpFlat.subarray(t * NUM_CHORD_STATES, (t + 1) * NUM_CHORD_STATES);
      const bLp = agcInf.bassLpFlat.subarray(t * NUM_BASS_CLASSES, (t + 1) * NUM_BASS_CLASSES);
      const out = decAgc.step(cLp, bLp, agcInf.bndProbs[t]) as WasmLiveDecisionJs;
      agcSymbols.push(out.committed?.symbol ?? out.tentative_symbol);
    }
  } finally {
    decAgc.free();
  }

  // Path 4: Full Stage 06F Stack (Soft Pre-AGC + L_a=2 aligned Gate + Root-Family Smoother) + Hop Traces
  const gate06f = new WasmLiveNoiseGate(
    diagNoise.preset,
    diagNoise.openDb,
    diagNoise.minHarmonicity,
    diagNoise.harmonicGateEnabled,
    diagNoise.gateEnabled
  );
  gate06f.update_config(
    diagNoise.openDb,
    diagNoise.minHarmonicity,
    diagNoise.maxSpectralFlatness,
    diagNoise.harmonicGateEnabled,
    diagNoise.gateEnabled
  );
  const dec06f = buildLiveDecoderForLag(diagLag, liveSlot);
  const smooth06f = new WasmLiveSmoother(diagStability.preset, diagStability.enabled);
  smooth06f.set_min_confidence(diagNoise.minChordConfidence);
  smooth06f.set_vocab_mode(diagVocab);
  const fullSymbols: string[] = [];
  const hopTraces: DiagnosticHopTrace[] = [];
  const metaRing: Array<{
    fr: WasmStreamFrameJs;
    gate: WasmNoiseGateDecisionJs;
    side: WasmSideChannelJs;
  }> = [];
  const diagHoldRing: Array<{ transientHold: boolean; gateOpen: boolean }> = [];
  let diagSoloStreak = 0;

  try {
    for (let t = 0; t < agcFrames.length; t++) {
      const fr = agcFrames[t];
      const gate = gate06f.process_frame(fr.rms_db, fr.raw_log_cqt) as WasmNoiseGateDecisionJs;
      const side = evaluate_live_side_channel(
        fr.raw_log_cqt,
        gate.gate_open,
        diagSoloStreak
      ) as WasmSideChannelJs;
      diagSoloStreak = side.solo_streak;
      metaRing.push({ fr, gate, side });
      const aligned = metaRing.length > dsp.lookahead ? metaRing.shift()! : { fr, gate, side };

      const rawCLp = Float32Array.from(
        agcInf.chordLpFlat.subarray(t * NUM_CHORD_STATES, (t + 1) * NUM_CHORD_STATES)
      );
      const bLp = agcInf.bassLpFlat.subarray(t * NUM_BASS_CLASSES, (t + 1) * NUM_BASS_CLASSES);
      const bnd = agcInf.bndProbs[t];

      // Inspect raw posterior probabilities & Root-family mass before smoothing
      let maxLp = -Infinity;
      for (let s = 0; s < NUM_CHORD_STATES; s++) if (rawCLp[s] > maxLp) maxLp = rawCLp[s];
      const probs = new Float64Array(NUM_CHORD_STATES);
      let sumP = 0;
      for (let s = 0; s < NUM_CHORD_STATES; s++) {
        probs[s] = Math.exp(rawCLp[s] - maxLp);
        sumP += probs[s];
      }
      for (let s = 0; s < NUM_CHORD_STATES; s++) probs[s] /= Math.max(sumP, 1e-12);

      let sTop1 = 0;
      let sTop2 = 1;
      for (let s = 1; s < NUM_CHORD_STATES; s++) {
        if (probs[s] > probs[sTop1]) {
          sTop2 = sTop1;
          sTop1 = s;
        } else if (s !== sTop1 && probs[s] > probs[sTop2]) {
          sTop2 = s;
        }
      }
      let bestRoot = 0;
      let bestRootMass = 0;
      for (let r = 0; r < 12; r++) {
        let rm = 0;
        for (let q = 0; q < 11; q++) rm += probs[r * 11 + q];
        if (rm > bestRootMass) {
          bestRootMass = rm;
          bestRoot = r;
        }
      }

      let cqtRawSum = 0;
      let cqtZSum = 0;
      let cqtZMax = -Infinity;
      for (let b = 0; b < NUM_CQT_BINS; b++) {
        const v = aligned.fr.tuned_log_cqt[b] ?? 0;
        const z = (v - liveNormMean[b]) / (liveNormStd[b] > 1e-8 ? liveNormStd[b] : 1.0);
        cqtRawSum += v;
        cqtZSum += z;
        if (z > cqtZMax) cqtZMax = z;
      }

      const pre = smooth06f.pre_decode(
        rawCLp,
        bnd,
        aligned.fr.raw_log_cqt,
        aligned.gate.rms_db,
        aligned.gate.harmonicity_score,
        aligned.gate.spectral_flatness,
        aligned.gate.gate_open,
        aligned.gate.open_db
      ) as WasmPreDecodeOutputJs;

      const smoothCLp = Float32Array.from(pre.smoothed_chord_log_probs);
      const decOut = dec06f.step_live_gated(
        smoothCLp,
        bLp,
        bnd,
        aligned.gate.gate_open,
        diagNoise.minChordConfidence,
        0.06,
        0.80,
        pre.stay_bias,
        pre.boundary_release_threshold,
        diagVocab,
        aligned.side.maj7_overtone_mask,
        Uint16Array.from(aligned.side.slash_bass_allowed_by_root)
      ) as WasmLiveDecisionJs;

      diagHoldRing.push({
        transientHold: pre.transient_hold_active,
        gateOpen: aligned.gate.gate_open,
      });
      const diagCommitMeta =
        diagHoldRing.length > diagLag
          ? diagHoldRing.shift()!
          : { transientHold: pre.transient_hold_active, gateOpen: aligned.gate.gate_open };

      const rawComm = decOut.committed;
      const postOut = rawComm
        ? (smooth06f.post_decode(
            rawComm.state,
            rawComm.bass,
            rawComm.frame_index,
            diagCommitMeta.gateOpen,
            diagCommitMeta.transientHold
          ) as WasmPostDecodeDecisionJs)
        : null;

      const vitSym = rawComm?.symbol ?? decOut.tentative_symbol;
      const dispSym = postOut?.symbol ?? vitSym;
      fullSymbols.push(dispSym);

      let killReason: DiagnosticKillReason = 'NONE';
      if (dispSym === 'N' && bestRootMass >= 0.25) {
        if (cqtZMax < 0.25) killReason = 'LOW_CQT_ZSCORE';
        else if (!aligned.gate.gate_open && aligned.gate.rms_db < aligned.gate.open_db)
          killReason = 'GATE_RMS_CLOSED';
        else if (!aligned.gate.gate_open) killReason = 'GATE_HPS_BLOCKED';
        else if (vitSym === 'N') killReason = 'VITERBI_STUCK_IN_N';
        else if (pre.transient_hold_active) killReason = 'TRANSIENT_HOLD';
        else if (bestRootMass < 0.36) killReason = 'SMOOTHER_CONF_LT_MIN';
        else killReason = 'SMOOTHER_MARGIN_BLOCKED';
      }

      hopTraces.push({
        hop: t,
        timeSec: Number(aligned.fr.timestamp_sec.toFixed(3)),
        rawRmsDb: Number(aligned.gate.rms_db.toFixed(1)),
        agcGainDb: Number((aligned.fr.agc_gain_db ?? 0).toFixed(2)),
        cqtRawMean: Number((cqtRawSum / NUM_CQT_BINS).toFixed(5)),
        cqtZMean: Number((cqtZSum / NUM_CQT_BINS).toFixed(3)),
        cqtZMax: Number(cqtZMax.toFixed(2)),
        tuningCents: Number(aligned.fr.tuning_cents.toFixed(1)),
        logHps: Number(aligned.gate.harmonicity_score.toFixed(2)),
        spectralFlatness: Number(aligned.gate.spectral_flatness.toFixed(3)),
        gateOpen: aligned.gate.gate_open,
        rawRootTop1: ROOT_NAMES[bestRoot] ?? 'N',
        rawRootMass: Number(bestRootMass.toFixed(3)),
        rawStateTop1: stateBassToSymbol(sTop1, null),
        rawStateProb: Number(probs[sTop1].toFixed(3)),
        rawStateTop2: stateBassToSymbol(sTop2, null),
        boundaryProb: Number(bnd.toFixed(3)),
        rawOnnxSymbol: agcSymbols[t] ?? rawSymbols[t] ?? 'N',
        viterbiCommitted: vitSym,
        smootherDisplayed: dispSym,
        killReason,
      });
    }
  } finally {
    gate06f.free();
    dec06f.free();
    smooth06f.free();
  }

    const report: LiveDiagnostic4WayReport = {
      sampleRateHz: req.sampleRate,
      durationSec: Number((req.samples.length / Math.max(1, req.sampleRate)).toFixed(3)),
      numHops: agcFrames.length,
      studioHsmm: summarizeSymbolSequence(studioSymbols),
      liveRaw: summarizeSymbolSequence(rawSymbols),
      liveSoftAgc: summarizeSymbolSequence(agcSymbols),
      liveFull06f: summarizeSymbolSequence(fullSymbols),
      hopTraces,
    };

    post({ type: 'live_diagnostic_report', requestId: req.requestId, report });
  } finally {
    unborrowHsmm(liveHsmm);
    await unborrowSession(ortSession);
  }
}
function handleStudioRedecode(
  req: Extract<WorkerRequest, { type: 'studio_redecode' | 'studio-redecode' }>
): void {
  if (!wasmInitialized || !voicingSolver) {
    post({
      type: 'error',
      requestId: req.requestId,
      code: 'WASM_NOT_READY',
      message: 'WASM song decoder is not ready.',
    });
    return;
  }
  if (!studioPass1Cache) {
    post({
      type: 'error',
      requestId: req.requestId,
      code: 'NO_STUDIO_CACHE',
      message: 'No cached File Studio analysis available for re-decode.',
    });
    return;
  }
  const { result, nextCache } = redecodeCachedStudioSong({
    cache: studioPass1Cache,
    vocabMode: req.vocabMode,
    tuning: req.tuning,
    profile: req.profile,
    capo: req.capo,
    decodeSong: (lp, bp, bnd, cqt, hs, vm) =>
      decode_studio_song_wasm(lp, bp, bnd, cqt, hs, vm) as RawStudioDecodeResult,
    solveVoicings: solveStudioVoicings,
  });
  studioPass1Cache = nextCache;
  post({ type: 'studio_result', requestId: req.requestId, result });
}

function handleStudioRevoice(req: Extract<WorkerRequest, { type: 'studio_revoice' }>): void {
  if (!wasmInitialized || !voicingSolver) {
    post({
      type: 'error',
      requestId: req.requestId,
      code: 'WASM_NOT_READY',
      message: 'WASM voicing solver is not ready.',
    });
    return;
  }
  if (studioPass1Cache) {
    studioPass1Cache = {
      ...studioPass1Cache,
      tuning: req.tuning,
      profile: req.profile,
      capo: req.capo,
    };
  }
  const solved = solveStudioVoicings(req.segments, req.tuning, req.profile, req.capo);
  const nonNullVoicings = solved.voicings.map(
    (v, idx) =>
      v ?? {
        state: req.segments[idx]?.state ?? NO_CHORD_STATE,
        tuning: req.tuning,
        capo: solved.activeCapo,
        frets: [-1, -1, -1, -1, -1, -1] as [number, number, number, number, number, number],
        fingers: [0, 0, 0, 0, 0, 0] as [number, number, number, number, number, number],
        barre: 'none',
        is_open_anchor: false,
        span_mm: 0,
        cost_total: 0,
      }
  );
  post({
    type: 'studio_revoiced',
    requestId: req.requestId,
    tuning: req.tuning,
    profile: req.profile,
    activeCapo: solved.activeCapo,
    totalVoicingCost: solved.totalCost,
    voicings: nonNullVoicings,
    autoCapo: solved.autoCapo,
  });
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const req = event.data;
  try {
    switch (req.type) {
      case 'init_model':
        await handleInitModel(req.track, req.precision, req.forceRefresh, req.generation, req.slot);
        break;
      case 'live_start':
        handleLiveStart(req);
        break;
      case 'live_config':
        handleLiveConfig(req);
        break;
      case 'live_music_config':
        handleLiveMusicConfig(req);
        break;
      case 'live_audio_config':
        handleLiveAudioConfig(req);
        break;
      case 'live_calibrate_start':
        liveNoiseGate?.begin_calibration();
        break;
      case 'live_calibrate_finish':
        if (liveNoiseGate) {
          const cal = liveNoiseGate.finish_calibration() as WasmCalibrationResultJs;
          liveNoiseSettings = {
            ...liveNoiseSettings,
            openDb: Math.round(cal.adapted_open_db),
            minHarmonicity: Number(cal.adapted_min_harmonicity.toFixed(2)),
          };
          streamProc?.set_live_agc_noise_floor(cal.noise_floor_db);
          post({
            type: 'live_calibration_result',
            result: {
              noiseFloorDb: Number(cal.noise_floor_db.toFixed(1)),
              ambientHarmonicityP90: Number(cal.ambient_harmonicity_p90.toFixed(2)),
              adaptedOpenDb: Math.round(cal.adapted_open_db),
              adaptedMinHarmonicity: Number(cal.adapted_min_harmonicity.toFixed(2)),
              framesMeasured: cal.frames_measured,
              contaminationDetected: Boolean(cal.contamination_detected),
            },
          });
        }
        break;
      case 'live_pcm':
        if (liveActive) {
          // Guardrail #2 (`RFC-0008`): Never drop raw PCM samples (`livePcmQueue.shift()` removed);
          // `drainLiveQueue` runs sequential DSP on every sample and coalesces intermediate ONNX hops only if needed.
          livePcmQueue.push({ samples: req.samples, sentAtPerfMs: req.sentAtPerfMs });
          void drainLiveQueue();
        }
        break;
      case 'live_diagnose_pcm':
        await handleLiveDiagnosePcm(req);
        break;
      case 'live_stop':
        handleLiveStop();
        break;
      case 'live_reset_latch':
        handleLiveResetLatch(req);
        break;
      case 'studio_analyze':
        await handleStudioAnalyze(req);
        break;
      case 'studio_redecode':
      case 'studio-redecode':
        handleStudioRedecode(req);
        break;
      case 'studio_revoice':
        handleStudioRevoice(req);
        break;
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    const code = message.includes(OFFLINE_MODEL_FORBIDDEN_IN_LIVE)
      ? OFFLINE_MODEL_FORBIDDEN_IN_LIVE
      : undefined;
    post({
      type: 'error',
      requestId: 'requestId' in req ? req.requestId : undefined,
      code,
      message,
    });
  }
};
