export type TrackId = 'B' | 'A';
export type ModelPrecision = 'int8' | 'fp16';
export type ModelGeneration = 'v1.2' | 'v1.3-dual';
export type ModelVariantId =
  | 'v1.2-track-b'
  | 'v1.2-track-a'
  | 'v1.3-acousticpro'
  | 'v1.3-studiosym';
export type ModelSlotKind = 'live' | 'studio';
export const OFFLINE_MODEL_FORBIDDEN_IN_LIVE = 'OFFLINE_MODEL_FORBIDDEN_IN_LIVE' as const;
export type AppMode = 'live' | 'studio' | 'credits';
export type Locale = 'id' | 'en';

export type TuningId = 'eadgbe' | 'drop_d' | 'eb_standard' | 'dadgad' | 'open_g';
export type OptimizationProfileId = 'beginner' | 'intermediate_advanced';
export type ViterbiLag = 0 | 1 | 2 | 4 | 8;
export type FretLabelMode = 'notes' | 'fingers' | 'intervals';
export type AutoCalPhaseId = 'off' | 'startup_lock' | 'tracking' | 'manual_override';

export interface PinnedFileSpec {
  url: string;
  sha256: string;
  size_bytes: number;
  size_mb?: number;
}

export interface TrackPinSpec {
  id: TrackId;
  role: string;
  license: string;
  btcFree: boolean;
  repoId: string;
  commitSha: string;
  rirDisclosure?: string;
  calibratedTemperatures: {
    root: number;
    quality: number;
    bass: number;
    boundary: number;
  };
  files: {
    manifest: PinnedFileSpec;
    vocab: PinnedFileSpec;
    int8: PinnedFileSpec;
    fp16: PinnedFileSpec;
    fp32: PinnedFileSpec;
  };
}

export interface DspContractSpec {
  windowName: string;
  sampleRateHz: number;
  hopSizeSamples: number;
  hopMs: number;
  numCqtBins: number;
  binsPerOctave: number;
  fminHz: number;
  vqtGamma: number;
  asymmetryRho: number;
  windowLen: number;
  lookahead: number;
  liveViterbiLagDefault: ViterbiLag;
  groupDelayMs: number;
  algorithmicLatencyLv2Ms: number;
}

export interface ModelManifestJson {
  schema_version: string;
  model_id: string;
  model_variant?: string;
  track: TrackId;
  license: string;
  btc_free: boolean;
  source_checkpoint: string;
  dsp_contract: {
    window_name: string;
    sample_rate_hz: number;
    hop_size_samples: number;
    hop_ms: number;
    num_cqt_bins: number;
    bins_per_octave: number;
    fmin_hz: number;
    vqt_gamma: number;
    asymmetry_rho: number;
    window_len: number;
    lookahead: number;
    target_frame_index?: number;
    offline_symmetric?: boolean;
    offline_lookahead_ms?: number;
    live_viterbi_lag_default: number;
    group_delay_ms: number;
    algorithmic_latency_lv2_ms: number;
    temperature_baked_in_onnx: boolean;
  };
  calibrated_temperatures: {
    root: number;
    quality: number;
    bass: number;
    boundary: number;
  };
  norm_stats: {
    protocol: string;
    fold_id: string;
    window_name: string;
    num_bins: number;
    mean: number[];
    std: number[];
  };
  decoder_priors: {
    num_states: number;
    d_max: number;
    p_tail: number;
    log_init: number[];
    log_trans: number[];
    log_dur: number[];
  };
  chord_vocab_sha256: string;
}

export interface VoicingData {
  state: number;
  tuning: TuningId | string;
  capo: number;
  frets: [number, number, number, number, number, number];
  fingers: [number, number, number, number, number, number];
  barre: 'none' | 'partial' | 'full' | string;
  is_open_anchor: boolean;
  span_mm: number;
  cost_total: number;
}

export type NoiseGatePresetId = 'quiet' | 'normal' | 'noisy';

export type LiveStabilityPresetId = 'responsive' | 'balanced' | 'ultra_stable';

export type LiveVocabModeId = 'simple' | 'standard' | 'pro';
export type StudioVocabModeId = LiveVocabModeId;

export type LiveDetectionModeId = 'two_stage' | 'streaming';

export type TwoStageStateId = 'idle' | 'analyzing' | 'verified' | 'rejected_uncertain';

export interface LiveStabilitySettings {
  preset: LiveStabilityPresetId;
  enabled: boolean;
}

export interface LiveNoiseGateSettings {
  preset: NoiseGatePresetId;
  openDb: number;
  minHarmonicity: number;
  maxSpectralFlatness: number;
  minChordConfidence: number;
  hpfEnabled: boolean;
  harmonicGateEnabled: boolean;
  gateEnabled: boolean;
}

export interface LiveInputAgcSettings {
  autoGainEnabled: boolean;
  manualBoostDb: number;
  targetRmsDb: number;
}

export interface RoomCalibrationSummary {
  noiseFloorDb: number;
  ambientHarmonicityP90: number;
  adaptedOpenDb: number;
  adaptedMinHarmonicity: number;
  framesMeasured: number;
  contaminationDetected?: boolean;
}

export type DiagnosticKillReason =
  | 'NONE'
  | 'LOW_CQT_ZSCORE'
  | 'GATE_RMS_CLOSED'
  | 'GATE_HPS_BLOCKED'
  | 'VITERBI_STUCK_IN_N'
  | 'TRANSIENT_HOLD'
  | 'SMOOTHER_CONF_LT_MIN'
  | 'SMOOTHER_MARGIN_BLOCKED';

export interface DiagnosticHopTrace {
  hop: number;
  timeSec: number;
  rawRmsDb: number;
  agcGainDb: number;
  cqtRawMean: number;
  cqtZMean: number;
  cqtZMax: number;
  tuningCents: number;
  logHps: number;
  spectralFlatness: number;
  gateOpen: boolean;
  rawRootTop1: string;
  rawRootMass: number;
  rawStateTop1: string;
  rawStateProb: number;
  rawStateTop2: string;
  boundaryProb: number;
  rawOnnxSymbol?: string;
  viterbiCommitted: string;
  smootherDisplayed: string;
  killReason: DiagnosticKillReason;
}

export interface Diagnostic4WayPathSummary {
  nonNSequence: string[];
  uniqueChords: string[];
  activeChordFramePct: number;
  totalFrames: number;
}

export interface LiveDiagnostic4WayReport {
  sampleRateHz: number;
  durationSec: number;
  numHops: number;
  studioHsmm: Diagnostic4WayPathSummary;
  liveRaw: Diagnostic4WayPathSummary;
  liveSoftAgc: Diagnostic4WayPathSummary;
  liveFull06f: Diagnostic4WayPathSummary;
  hopTraces: DiagnosticHopTrace[];
}

export interface LiveChordUpdate {
  frameIndex: number;
  timestampSec: number;
  tentativeState: number;
  tentativeBass: number | null;
  tentativeSymbol: string;
  tentativeHarte: string;
  tentativeConfidence: number;
  top2State: number;
  top2Bass: number | null;
  top2Symbol: string;
  top2Confidence: number;
  committed: {
    frameIndex: number;
    state: number;
    bass: number | null;
    symbol: string;
    harte: string;
  } | null;
  voicing: VoicingData | null;
  tuningCents: number;
  tuningConfidence: number;
  tuningActive: boolean;
  soloLikely: boolean;
  gateOpen: boolean;
  rmsDb: number;
  agcGainDb: number;
  harmonicityScore: number;
  spectralFlatness: number;
  noiseFloorDb: number;
  gateOpenDb: number;
  autoCalPhase?: AutoCalPhaseId;
  manualOverride?: boolean;
  stabilityPreset: LiveStabilityPresetId;
  stabilityEnabled: boolean;
  vocabMode: LiveVocabModeId;
  detectionMode: LiveDetectionModeId;
  slashEnabled?: boolean;
  stageState?: TwoStageStateId;
  newlyVerified?: boolean;
  isLatched?: boolean;
  verifiedConfidence?: number;
  chromaAgreement?: number;
  inChordEnergyRatio?: number;
  rejectedCount?: number;
  verifiedCount?: number;
  windowProgress?: number;
  lastRejectReason?: string;
  resetGen: number;
  verifySeq: number;
  rejectCode?: string;
  rejectSeq?: number;
  cycleHops?: number;
  cycleRestarts?: number;
  watchdogCount?: number;
  lastRearm?: string;
  verifyPath?: string;
  qualityPath?: string;
  evalCandidate?: string;
  evalPRoot?: number;
  evalMargin?: number;
  evalConsistency?: number;
  evalChromaSim?: number;
  evalInChordEnergy?: number;
  evalPeakRmsDb?: number;
  evalFusedPost?: number;
  evalLlrMargin?: number;
  polyphonyNeff: number;
  transientHoldActive: boolean;
  confirmStreak: number;
  smoothedMargin: number;
  spuriousFlipCount: number;
  suppressedFlickerCount: number;
  dspMs: number;
  inferMs: number;
  rtf: number;
  queueDepth: number;
  emittedAtPerfMs: number;
}

export interface StudioSegment {
  index: number;
  startFrame: number;
  durationFrames: number;
  startSec: number;
  endSec: number;
  state: number;
  bass: number | null;
  symbol: string;
  harte: string;
  voicing: VoicingData | null;
}

export interface AutoCapoSummary {
  bestCapo: number;
  bestObjective: number;
  capoObjectives: Array<{ capo: number; objective: number }>;
  bestVoicings: VoicingData[];
}

export interface StudioAnalysisResult {
  fileName: string;
  durationSec: number;
  sampleRateHz: number;
  numFrames: number;
  meanTuningCents: number;
  tuning: TuningId;
  profile: OptimizationProfileId;
  activeCapo: number;
  totalVoicingCost: number;
  segments: StudioSegment[];
  autoCapo: AutoCapoSummary;
  vocabMode?: StudioVocabModeId;
  inputActiveRmsDb?: number;
  inputAppliedGainDb?: number;
  timings: {
    dspMs: number;
    inferMs: number;
    hsmmMs: number;
    voicingMs: number;
    totalMs: number;
    rtf: number;
  };
}

export type CacheSource = 'cache' | 'network';

export interface ModelLoadProgress {
  stage: 'manifest' | 'onnx' | 'session' | 'wasm' | 'ready' | 'error';
  loadedBytes: number;
  totalBytes: number;
  percent: number;
  slot?: ModelSlotKind;
  source?: CacheSource;
  sha256Verified?: boolean;
  message?: string;
}

export interface LoadedModelStatus {
  ready: boolean;
  loading: boolean;
  liveReady?: boolean;
  studioReady?: boolean;
  liveLoading?: boolean;
  studioLoading?: boolean;
  track: TrackId;
  precision: ModelPrecision;
  generation?: ModelGeneration;
  liveVariant?: ModelVariantId;
  studioVariant?: ModelVariantId;
  liveLookahead?: number;
  studioLookahead?: number;
  studioCommitSha?: string;
  liveSource?: CacheSource | null;
  studioSource?: CacheSource | null;
  liveModelSha256?: string;
  studioModelSha256?: string;
  liveModelSizeBytes?: number;
  studioModelSizeBytes?: number;
  fallbackReason?: string | null;
  commitSha: string;
  repoId: string;
  license: string;
  btcFree: boolean;
  source: CacheSource | null;
  sha256Verified: boolean;
  modelSha256: string;
  modelSizeBytes: number;
  progress: ModelLoadProgress;
  error: string | null;
  ortConfig: {
    numThreads: number;
    proxy: boolean;
    crossOriginIsolated: boolean;
  };
}

export type WorkerRequest =
  | {
      type: 'init_model';
      track: TrackId;
      precision: ModelPrecision;
      forceRefresh?: boolean;
      generation?: ModelGeneration;
      slot?: ModelSlotKind;
    }
  | {
      type: 'live_start';
      inputSampleRate: number;
      viterbiLag: ViterbiLag;
      tuning: TuningId;
      capo: number;
      profile: OptimizationProfileId;
      enableTuningCompensation: boolean;
      noiseGate: LiveNoiseGateSettings;
      stability: LiveStabilitySettings;
      inputAgc?: LiveInputAgcSettings;
      vocabMode?: LiveVocabModeId;
      detectionMode?: LiveDetectionModeId;
      slashEnabled?: boolean;
      autoCalibrate?: boolean;
      osApoCeilingDb?: number;
      resetGen?: number;
    }
  | {
      type: 'live_config';
      viterbiLag: ViterbiLag;
      tuning: TuningId;
      capo: number;
      profile: OptimizationProfileId;
      noiseGate: LiveNoiseGateSettings;
      stability: LiveStabilitySettings;
      inputAgc?: LiveInputAgcSettings;
      vocabMode?: LiveVocabModeId;
      detectionMode?: LiveDetectionModeId;
      slashEnabled?: boolean;
      autoCalibrate?: boolean;
      manualOverride?: boolean;
      osApoCeilingDb?: number;
    }
  | {
      type: 'live_music_config';
      viterbiLag?: ViterbiLag;
      tuning?: TuningId;
      capo?: number;
      profile?: OptimizationProfileId;
      stability?: LiveStabilitySettings;
      vocabMode?: LiveVocabModeId;
      detectionMode?: LiveDetectionModeId;
      slashEnabled?: boolean;
    }
  | {
      type: 'live_audio_config';
      noiseGate?: LiveNoiseGateSettings;
      inputAgc?: LiveInputAgcSettings;
      autoCalibrate?: boolean;
      manualOverride?: boolean;
      resetAutoCalibration?: boolean;
      osApoCeilingDb?: number;
    }
  | {
      type: 'live_reset_latch';
      resetGen: number;
    }
  | {
      type: 'live_diagnose_pcm';
      requestId: string;
      samples: Float32Array;
      sampleRate: number;
      vocabMode?: LiveVocabModeId;
    }
  | {
      type: 'live_calibrate_start';
    }
  | {
      type: 'live_calibrate_finish';
    }
  | {
      type: 'live_pcm';
      samples: Float32Array;
      sentAtPerfMs: number;
    }
  | {
      type: 'live_stop';
    }
  | {
      type: 'studio_analyze';
      requestId: string;
      fileName: string;
      samples: Float32Array;
      sampleRate: number;
      tuning: TuningId;
      profile: OptimizationProfileId;
      capo: number | 'auto';
      vocabMode?: StudioVocabModeId;
    }
  | {
      type: 'studio_redecode' | 'studio-redecode';
      requestId: string;
      vocabMode: StudioVocabModeId;
      tuning?: TuningId;
      profile?: OptimizationProfileId;
      capo?: number | 'auto';
    }
  | {
      type: 'studio_revoice';
      requestId: string;
      segments: Array<{ state: number; bass: number | null }>;
      tuning: TuningId;
      profile: OptimizationProfileId;
      capo: number | 'auto';
    };

export type WorkerResponse =
  | {
      type: 'model_progress';
      progress: ModelLoadProgress;
    }
  | {
      type: 'model_ready';
      readySlot?: ModelSlotKind;
      liveReady?: boolean;
      studioReady?: boolean;
      track: TrackId;
      precision: ModelPrecision;
      generation?: ModelGeneration;
      liveVariant?: ModelVariantId;
      studioVariant?: ModelVariantId;
      liveLookahead?: number;
      studioLookahead?: number;
      studioCommitSha?: string;
      liveSource?: CacheSource | null;
      studioSource?: CacheSource | null;
      liveModelSha256?: string;
      studioModelSha256?: string;
      liveModelSizeBytes?: number;
      studioModelSizeBytes?: number;
      fallbackReason?: string | null;
      commitSha: string;
      repoId: string;
      license: string;
      btcFree: boolean;
      source: CacheSource;
      sha256Verified: boolean;
      modelSha256: string;
      modelSizeBytes: number;
      ortConfig: {
        numThreads: number;
        proxy: boolean;
        crossOriginIsolated: boolean;
      };
    }
  | {
      type: 'live_update';
      update: LiveChordUpdate;
    }
  | {
      type: 'live_calibration_result';
      result: RoomCalibrationSummary;
    }
  | {
      type: 'live_diagnostic_report';
      requestId: string;
      report: LiveDiagnostic4WayReport;
    }
  | {
      type: 'studio_progress';
      requestId: string;
      stage: 'dsp' | 'inference' | 'hsmm' | 'voicing';
      percent: number;
    }
  | {
      type: 'studio_result';
      requestId: string;
      result: StudioAnalysisResult;
    }
  | {
      type: 'studio_revoiced';
      requestId: string;
      tuning: TuningId;
      profile: OptimizationProfileId;
      activeCapo: number;
      totalVoicingCost: number;
      voicings: VoicingData[];
      autoCapo: AutoCapoSummary;
    }
  | {
      type: 'error';
      requestId?: string;
      message: string;
      code?: string;
    };
