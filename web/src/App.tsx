import React, { useCallback, useEffect, useRef, useState } from 'react';
import { CreditsView } from './components/CreditsView';
import { FileStudioView, type StudioSessionState } from './components/FileStudioView';
import { LiveMicView } from './components/LiveMicView';
import { Navbar } from './components/Navbar';
import { I18nProvider, useI18n } from './i18n/I18nContext';
import {
  DEFAULT_MODEL_GENERATION,
  DEFAULT_MODEL_PRECISION,
  DEFAULT_PRODUCTION_TRACK,
  DSP_CONTRACT,
  resolveModelPinForMode,
} from './lib/cdnPins';
import { clearFretCraftCaches } from './lib/modelCache';
import {
  initTelemetryHook,
  recordLiveTelemetry,
  syncTelemetryModelStatus,
} from './lib/telemetry';
import {
  loadUserPrefs,
  saveUserPrefs,
  type FretCraftUserPrefs,
} from './lib/userPrefs';
import type {
  AppMode,
  LiveChordUpdate,
  LiveDetectionModeId,
  LiveDiagnostic4WayReport,
  LiveInputAgcSettings,
  LiveNoiseGateSettings,
  LiveStabilitySettings,
  LiveVocabModeId,
  LoadedModelStatus,
  ModelGeneration,
  ModelPrecision,
  ModelSlotKind,
  OptimizationProfileId,
  RoomCalibrationSummary,
  StudioAnalysisResult,
  StudioVocabModeId,
  TrackId,
  TuningId,
  ViterbiLag,
  WorkerRequest,
  WorkerResponse,
} from './types/fretcraft';

function resolveModeFromPath(pathname: string): AppMode {
  if (pathname === '/credits' || pathname.startsWith('/credits/')) return 'credits';
  if (pathname === '/studio' || pathname.startsWith('/studio/')) return 'studio';
  return 'live';
}

function buildInitialModelStatus(
  track: TrackId,
  precision: ModelPrecision,
  generation: ModelGeneration = DEFAULT_MODEL_GENERATION,
  initialSlot: ModelSlotKind = 'live'
): LoadedModelStatus {
  const livePin = resolveModelPinForMode('live', generation, track, precision);
  const studioPin = resolveModelPinForMode('studio', generation, track, precision);
  const primaryPin = initialSlot === 'studio' ? studioPin : livePin;
  return {
    ready: false,
    loading: true,
    liveReady: false,
    studioReady: false,
    liveLoading: initialSlot === 'live',
    studioLoading: initialSlot === 'studio',
    track: primaryPin.track,
    precision,
    generation,
    liveVariant: livePin.variant,
    studioVariant: studioPin.variant,
    liveLookahead: livePin.lookahead,
    studioLookahead: studioPin.lookahead,
    studioCommitSha: studioPin.commitSha,
    liveSource: null,
    studioSource: null,
    fallbackReason: livePin.fallbackReason ?? studioPin.fallbackReason,
    commitSha: livePin.commitSha,
    repoId: primaryPin.repoId,
    license: primaryPin.license,
    btcFree: primaryPin.btcFree,
    source: null,
    sha256Verified: false,
    modelSha256: primaryPin.modelFile.sha256,
    modelSizeBytes: primaryPin.modelFile.size_bytes,
    progress: {
      stage: 'wasm',
      slot: initialSlot,
      loadedBytes: 0,
      totalBytes: primaryPin.modelFile.size_bytes,
      percent: 0,
    },
    error: null,
    ortConfig: {
      numThreads: 1,
      proxy: false,
      crossOriginIsolated: Boolean(globalThis.crossOriginIsolated),
    },
  };
}

const INITIAL_STUDIO_SESSION: StudioSessionState = {
  audioUrl: null,
  waveformPeaks: new Float32Array(0),
  durationSec: 0,
  currentTimeSec: 0,
  playbackSpeed: 1.0,
  loopA: null,
  loopB: null,
  selectedSegIdx: null,
  decodeErr: null,
};

const FretCraftShell: React.FC = () => {
  const { t } = useI18n();
  const initialMode = resolveModeFromPath(window.location.pathname);
  const initialSlot: ModelSlotKind = initialMode === 'studio' ? 'studio' : 'live';

  const [mode, setMode] = useState<AppMode>(initialMode);
  const lastWorkspaceModeRef = useRef<'live' | 'studio'>(
    initialMode === 'studio' ? 'studio' : 'live'
  );
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [modelErrorDismissed, setModelErrorDismissed] = useState(false);
  const [userPrefs, setUserPrefs] = useState<FretCraftUserPrefs>(() => loadUserPrefs());
  const [viterbiLag, setViterbiLag] = useState<ViterbiLag>(DSP_CONTRACT.liveViterbiLagDefault);
  const [modelStatus, setModelStatus] = useState<LoadedModelStatus>(() =>
    buildInitialModelStatus(
      DEFAULT_PRODUCTION_TRACK,
      DEFAULT_MODEL_PRECISION,
      DEFAULT_MODEL_GENERATION,
      initialSlot
    )
  );
  const [latestLive, setLatestLive] = useState<LiveChordUpdate | null>(null);
  const [calibrationResult, setCalibrationResult] = useState<RoomCalibrationSummary | null>(null);
  const [studioResult, setStudioResult] = useState<StudioAnalysisResult | null>(null);
  const [studioProgress, setStudioProgress] = useState<{
    stage: 'dsp' | 'inference' | 'hsmm' | 'voicing';
    percent: number;
  } | null>(null);
  const [studioError, setStudioError] = useState<string | null>(null);
  const [studioSession, setStudioSession] = useState<StudioSessionState>(INITIAL_STUDIO_SESSION);

  const workerRef = useRef<Worker | null>(null);
  const activeReqIdRef = useRef<string>('');
  const liveResetGenRef = useRef<number>(0);
  const studioAudioUrlRef = useRef<string | null>(null);
  const inFlightSlotsRef = useRef<Set<ModelSlotKind>>(new Set());
  const diagResolversRef = useRef<
    Map<
      string,
      {
        resolve: (rep: LiveDiagnostic4WayReport) => void;
        reject: (err: Error) => void;
      }
    >
  >(new Map());

  const handleUpdateUserPrefs = useCallback((patch: Partial<FretCraftUserPrefs>) => {
    setUserPrefs((prev) => {
      const next = { ...prev, ...patch };
      saveUserPrefs(next);
      return next;
    });
  }, []);

  const handleUpdateStudioSession = useCallback((patch: Partial<StudioSessionState>) => {
    setStudioSession((prev) => ({ ...prev, ...patch }));
  }, []);

  const handleReplaceStudioAudioUrl = useCallback((nextUrl: string | null) => {
    if (studioAudioUrlRef.current && studioAudioUrlRef.current !== nextUrl) {
      URL.revokeObjectURL(studioAudioUrlRef.current);
    }
    studioAudioUrlRef.current = nextUrl;
    setStudioSession((prev) => ({ ...prev, audioUrl: nextUrl }));
  }, []);

  useEffect(() => {
    return () => {
      if (studioAudioUrlRef.current) {
        URL.revokeObjectURL(studioAudioUrlRef.current);
        studioAudioUrlRef.current = null;
      }
    };
  }, []);

  const postToWorker = useCallback((msg: WorkerRequest, transfer?: Transferable[]) => {
    const w = workerRef.current;
    if (!w) return;
    if (transfer && transfer.length > 0) {
      w.postMessage(msg, transfer);
    } else {
      w.postMessage(msg);
    }
  }, []);

  const requestSlotLoad = useCallback(
    (
      slot: ModelSlotKind,
      forceRefresh = false,
      generation: ModelGeneration = DEFAULT_MODEL_GENERATION
    ) => {
      if (!forceRefresh && inFlightSlotsRef.current.has(slot)) {
        return;
      }
      inFlightSlotsRef.current.add(slot);
      setModelErrorDismissed(false);
      setModelStatus((prev) => ({
        ...prev,
        loading: true,
        liveLoading: slot === 'live' ? true : Boolean(prev.liveLoading),
        studioLoading: slot === 'studio' ? true : Boolean(prev.studioLoading),
        ...(forceRefresh ? { liveReady: false, studioReady: false, ready: false } : {}),
        error: null,
        progress: {
          stage: 'manifest',
          slot,
          loadedBytes: 0,
          totalBytes: prev.modelSizeBytes,
          percent: 5,
        },
      }));
      postToWorker({
        type: 'init_model',
        track: DEFAULT_PRODUCTION_TRACK,
        precision: DEFAULT_MODEL_PRECISION,
        forceRefresh,
        generation,
        slot,
      });
    },
    [postToWorker]
  );

  // Sync URL navigation cleanly (/, /studio, /credits)
  const navigateTo = useCallback((nextMode: AppMode) => {
    if (nextMode === 'live' || nextMode === 'studio') {
      lastWorkspaceModeRef.current = nextMode;
    }
    setMode(nextMode);
    const targetPath =
      nextMode === 'credits' ? '/credits' : nextMode === 'studio' ? '/studio' : '/';
    if (window.location.pathname !== targetPath) {
      window.history.pushState({ mode: nextMode }, '', targetPath);
    }
  }, []);

  useEffect(() => {
    const onPop = () => {
      const next = resolveModeFromPath(window.location.pathname);
      if (next === 'live' || next === 'studio') {
        lastWorkspaceModeRef.current = next;
      }
      setMode(next);
    };
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  // Initialize Dedicated Module Worker once and lazy-load ONLY the active route's model slot (`S5`)
  useEffect(() => {
    initTelemetryHook();
    const worker = new Worker(new URL('./workers/fretcraft.worker.ts', import.meta.url), {
      type: 'module',
    });
    workerRef.current = worker;

    worker.onmessage = (event: MessageEvent<WorkerResponse>) => {
      const msg = event.data;
      switch (msg.type) {
        case 'model_progress':
          setModelStatus((prev) => ({
            ...prev,
            loading: true,
            liveLoading: msg.progress.slot === 'live' ? true : prev.liveLoading,
            studioLoading: msg.progress.slot === 'studio' ? true : prev.studioLoading,
            progress: msg.progress,
            source: msg.progress.source ?? prev.source,
          }));
          break;
        case 'model_ready': {
          if (msg.readySlot) {
            inFlightSlotsRef.current.delete(msg.readySlot);
          } else {
            inFlightSlotsRef.current.clear();
          }
          setModelErrorDismissed(false);
          setModelStatus((prev) => {
            const nextLiveReady = msg.liveReady ?? (msg.readySlot ? prev.liveReady : true) ?? false;
            const nextStudioReady =
              msg.studioReady ?? (msg.readySlot ? prev.studioReady : true) ?? false;
            const nextLiveLoading =
              msg.readySlot === 'live' || !msg.readySlot ? false : Boolean(prev.liveLoading);
            const nextStudioLoading =
              msg.readySlot === 'studio' || !msg.readySlot ? false : Boolean(prev.studioLoading);
            return {
              ready: nextLiveReady || nextStudioReady,
              loading: nextLiveLoading || nextStudioLoading,
              liveReady: nextLiveReady,
              studioReady: nextStudioReady,
              liveLoading: nextLiveLoading,
              studioLoading: nextStudioLoading,
              track: msg.track,
              precision: msg.precision,
              generation: msg.generation ?? DEFAULT_MODEL_GENERATION,
              liveVariant: msg.liveVariant ?? prev.liveVariant,
              studioVariant: msg.studioVariant ?? prev.studioVariant,
              liveLookahead: msg.liveLookahead ?? prev.liveLookahead,
              studioLookahead: msg.studioLookahead ?? prev.studioLookahead,
              studioCommitSha: msg.studioCommitSha ?? prev.studioCommitSha ?? msg.commitSha,
              liveSource: msg.liveSource ?? prev.liveSource ?? null,
              studioSource: msg.studioSource ?? prev.studioSource ?? null,
              liveModelSha256: msg.liveModelSha256 ?? prev.liveModelSha256,
              studioModelSha256: msg.studioModelSha256 ?? prev.studioModelSha256,
              liveModelSizeBytes: msg.liveModelSizeBytes ?? prev.liveModelSizeBytes,
              studioModelSizeBytes: msg.studioModelSizeBytes ?? prev.studioModelSizeBytes,
              fallbackReason: msg.fallbackReason ?? null,
              commitSha: msg.commitSha,
              repoId: msg.repoId,
              license: msg.license,
              btcFree: msg.btcFree,
              source: msg.source,
              sha256Verified: msg.sha256Verified,
              modelSha256: msg.modelSha256,
              modelSizeBytes: msg.modelSizeBytes,
              progress: {
                stage: 'ready',
                slot: msg.readySlot,
                loadedBytes: msg.modelSizeBytes,
                totalBytes: msg.modelSizeBytes,
                percent: 100,
                source: msg.source,
                sha256Verified: true,
              },
              error: null,
              ortConfig: msg.ortConfig,
            };
          });
          break;
        }
        case 'live_update':
          if ((msg.update.resetGen ?? 0) < liveResetGenRef.current) {
            break;
          }
          setLatestLive(msg.update);
          recordLiveTelemetry(msg.update);
          break;
        case 'live_calibration_result':
          setCalibrationResult(msg.result);
          break;
        case 'live_diagnostic_report': {
          if (window.__FRETCRAFT_TELEMETRY__) {
            window.__FRETCRAFT_TELEMETRY__.lastDiagnosticReport = msg.report;
          }
          const pending = diagResolversRef.current.get(msg.requestId);
          if (pending) {
            diagResolversRef.current.delete(msg.requestId);
            pending.resolve(msg.report);
          }
          break;
        }
        case 'studio_progress':
          if (msg.requestId === activeReqIdRef.current) {
            setStudioProgress({ stage: msg.stage, percent: msg.percent });
          }
          break;
        case 'studio_result':
          if (msg.requestId === activeReqIdRef.current) {
            setStudioProgress(null);
            setStudioResult(msg.result);
          }
          break;
        case 'studio_revoiced':
          if (msg.requestId === activeReqIdRef.current) {
            setStudioResult((prev) => {
              if (!prev) return prev;
              return {
                ...prev,
                tuning: msg.tuning,
                profile: msg.profile,
                activeCapo: msg.activeCapo,
                totalVoicingCost: msg.totalVoicingCost,
                autoCapo: msg.autoCapo,
                segments: prev.segments.map((seg, idx) => ({
                  ...seg,
                  voicing: seg.symbol === 'N' ? null : (msg.voicings[idx] ?? seg.voicing),
                })),
              };
            });
          }
          break;
        case 'error':
          if (msg.requestId && diagResolversRef.current.has(msg.requestId)) {
            const pending = diagResolversRef.current.get(msg.requestId)!;
            diagResolversRef.current.delete(msg.requestId);
            pending.reject(new Error(msg.message));
          } else if (msg.requestId && msg.requestId === activeReqIdRef.current) {
            setStudioProgress(null);
            setStudioError(msg.message);
          } else {
            inFlightSlotsRef.current.clear();
            setModelErrorDismissed(false);
            setModelStatus((prev) => ({
              ...prev,
              loading: false,
              liveLoading: false,
              studioLoading: false,
              ready: prev.ready && msg.code === 'LIVE_RUNTIME_ERROR',
              error: msg.message,
              progress: { ...prev.progress, stage: 'error', message: msg.message },
            }));
          }
          break;
      }
    };

    worker.onerror = (ev) => {
      inFlightSlotsRef.current.clear();
      setModelErrorDismissed(false);
      setModelStatus((prev) => ({
        ...prev,
        loading: false,
        liveLoading: false,
        studioLoading: false,
        ready: false,
        error: ev.message || 'Dedicated Module Worker failed to initialize.',
        progress: { ...prev.progress, stage: 'error' },
      }));
    };

    const tel = initTelemetryHook();
    tel.diagnosePcm = (samples: Float32Array, sampleRate: number, vocabMode?: LiveVocabModeId) =>
      new Promise<LiveDiagnostic4WayReport>((resolve, reject) => {
        const reqId = `diag-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
        diagResolversRef.current.set(reqId, { resolve, reject });
        const copy = new Float32Array(samples);
        worker.postMessage(
          {
            type: 'live_diagnose_pcm',
            requestId: reqId,
            samples: copy,
            sampleRate,
            vocabMode,
          } satisfies WorkerRequest,
          [copy.buffer]
        );
      });

    // Boot ONLY the active route's model slot (`1.87 MiB` vs `3.74 MiB` eager dual load)
    const bootSlot: ModelSlotKind =
      resolveModeFromPath(window.location.pathname) === 'studio' ? 'studio' : 'live';
    inFlightSlotsRef.current.add(bootSlot);
    worker.postMessage({
      type: 'init_model',
      track: DEFAULT_PRODUCTION_TRACK,
      precision: DEFAULT_MODEL_PRECISION,
      generation: DEFAULT_MODEL_GENERATION,
      slot: bootSlot,
    } satisfies WorkerRequest);

    return () => {
      if (window.__FRETCRAFT_TELEMETRY__) {
        window.__FRETCRAFT_TELEMETRY__.diagnosePcm = undefined;
      }
      diagResolversRef.current.clear();
      inFlightSlotsRef.current.clear();
      worker.terminate();
      workerRef.current = null;
    };
  }, []);

  // Lazy-load the peer slot automatically when the user navigates between Live Mic & File Studio (`S5`)
  useEffect(() => {
    if (mode === 'live' && !modelStatus.liveReady && !modelStatus.liveLoading && !modelStatus.error) {
      requestSlotLoad('live', false, modelStatus.generation ?? DEFAULT_MODEL_GENERATION);
    } else if (
      mode === 'studio' &&
      !modelStatus.studioReady &&
      !modelStatus.studioLoading &&
      !modelStatus.error
    ) {
      requestSlotLoad('studio', false, modelStatus.generation ?? DEFAULT_MODEL_GENERATION);
    }
  }, [
    mode,
    modelStatus.liveReady,
    modelStatus.studioReady,
    modelStatus.liveLoading,
    modelStatus.studioLoading,
    modelStatus.error,
    modelStatus.generation,
    requestSlotLoad,
  ]);

  useEffect(() => {
    syncTelemetryModelStatus(modelStatus, viterbiLag, mode);
  }, [modelStatus, viterbiLag, mode]);

  const handleStartLive = useCallback(
    (params: {
      inputSampleRate: number;
      viterbiLag: ViterbiLag;
      tuning: TuningId;
      capo: number;
      profile: OptimizationProfileId;
      noiseGate: LiveNoiseGateSettings;
      stability: LiveStabilitySettings;
      inputAgc: LiveInputAgcSettings;
      vocabMode: LiveVocabModeId;
      detectionMode: LiveDetectionModeId;
      slashEnabled: boolean;
      autoCalibrate: boolean;
      osApoCeilingDb: number;
    }) => {
      window.__FRETCRAFT_TELEMETRY__?.reset();
      setCalibrationResult(null);
      setLatestLive(null);
      postToWorker({
        type: 'live_start',
        inputSampleRate: params.inputSampleRate,
        viterbiLag: params.viterbiLag,
        tuning: params.tuning,
        capo: params.capo,
        profile: params.profile,
        enableTuningCompensation: true,
        noiseGate: params.noiseGate,
        stability: params.stability,
        inputAgc: params.inputAgc,
        vocabMode: params.vocabMode,
        detectionMode: params.detectionMode,
        slashEnabled: params.slashEnabled,
        autoCalibrate: params.autoCalibrate,
        osApoCeilingDb: params.osApoCeilingDb,
        resetGen: liveResetGenRef.current,
      });
    },
    [postToWorker]
  );

  const handleUpdateLiveMusicConfig = useCallback(
    (params: {
      viterbiLag?: ViterbiLag;
      tuning?: TuningId;
      capo?: number;
      profile?: OptimizationProfileId;
      stability?: LiveStabilitySettings;
      vocabMode?: LiveVocabModeId;
      detectionMode?: LiveDetectionModeId;
      slashEnabled?: boolean;
    }) => {
      postToWorker({
        type: 'live_music_config',
        ...params,
      });
    },
    [postToWorker]
  );

  const handleUpdateLiveAudioConfig = useCallback(
    (params: {
      noiseGate?: LiveNoiseGateSettings;
      inputAgc?: LiveInputAgcSettings;
      autoCalibrate?: boolean;
      manualOverride?: boolean;
      resetAutoCalibration?: boolean;
      osApoCeilingDb?: number;
    }) => {
      postToWorker({
        type: 'live_audio_config',
        ...params,
      });
    },
    [postToWorker]
  );

  const handleResetLatch = useCallback(() => {
    liveResetGenRef.current += 1;
    setLatestLive(null);
    postToWorker({ type: 'live_reset_latch', resetGen: liveResetGenRef.current });
  }, [postToWorker]);

  const handleCalibrateStart = useCallback(() => {
    postToWorker({ type: 'live_calibrate_start' });
  }, [postToWorker]);

  const handleCalibrateFinish = useCallback(() => {
    postToWorker({ type: 'live_calibrate_finish' });
  }, [postToWorker]);

  const handlePushPcm = useCallback(
    (samples: Float32Array) => {
      postToWorker(
        {
          type: 'live_pcm',
          samples,
          sentAtPerfMs: performance.now(),
        },
        [samples.buffer]
      );
    },
    [postToWorker]
  );

  const handleStopLive = useCallback(() => {
    postToWorker({ type: 'live_stop' });
  }, [postToWorker]);

  const handleAnalyzeAudio = useCallback(
    (params: {
      fileName: string;
      samples: Float32Array;
      sampleRate: number;
      tuning: TuningId;
      profile: OptimizationProfileId;
      capo: number | 'auto';
      vocabMode?: StudioVocabModeId;
    }) => {
      const reqId = `studio-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      activeReqIdRef.current = reqId;
      setStudioError(null);
      setStudioProgress({ stage: 'dsp', percent: 1 });
      const copy = new Float32Array(params.samples);
      postToWorker(
        {
          type: 'studio_analyze',
          requestId: reqId,
          fileName: params.fileName,
          samples: copy,
          sampleRate: params.sampleRate,
          tuning: params.tuning,
          profile: params.profile,
          capo: params.capo,
          vocabMode: params.vocabMode ?? 'pro',
        },
        [copy.buffer]
      );
    },
    [postToWorker]
  );

  const handleRedecodeStudio = useCallback(
    (params: {
      vocabMode: StudioVocabModeId;
      tuning: TuningId;
      profile: OptimizationProfileId;
      capo: number | 'auto';
    }) => {
      const reqId = `redecode-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      activeReqIdRef.current = reqId;
      setStudioError(null);
      postToWorker({
        type: 'studio_redecode',
        requestId: reqId,
        vocabMode: params.vocabMode,
        tuning: params.tuning,
        profile: params.profile,
        capo: params.capo,
      });
    },
    [postToWorker]
  );

  const handleRevoice = useCallback(
    (params: {
      segments: Array<{ state: number; bass: number | null }>;
      tuning: TuningId;
      profile: OptimizationProfileId;
      capo: number | 'auto';
    }) => {
      const reqId = `revoice-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
      activeReqIdRef.current = reqId;
      postToWorker({
        type: 'studio_revoice',
        requestId: reqId,
        segments: params.segments,
        tuning: params.tuning,
        profile: params.profile,
        capo: params.capo,
      });
    },
    [postToWorker]
  );

  const activeGeneration = modelStatus.generation ?? DEFAULT_MODEL_GENERATION;
  const activeSlot: ModelSlotKind = mode === 'studio' ? 'studio' : 'live';

  const handleRetryModel = useCallback(() => {
    requestSlotLoad(activeSlot, true, activeGeneration);
  }, [activeGeneration, activeSlot, requestSlotLoad]);

  const handleClearCache = useCallback(async () => {
    await clearFretCraftCaches();
    requestSlotLoad(activeSlot, true, activeGeneration);
  }, [activeGeneration, activeSlot, requestSlotLoad]);

  const handleToggleAdvanced = useCallback(() => {
    if (mode === 'credits') {
      navigateTo(lastWorkspaceModeRef.current);
      setAdvancedOpen(true);
      return;
    }
    setAdvancedOpen((prev) => !prev);
  }, [mode, navigateTo]);

  return (
    <div className="app-shell">
      <Navbar
        mode={mode}
        onNavigate={navigateTo}
        modelStatus={modelStatus}
        aiDrawerOpen={advancedOpen && mode !== 'credits'}
        onToggleAiDrawer={handleToggleAdvanced}
      />

      {/* S1: Standalone dismissible load-error alert (zero cold-load drawer flash) */}
      {mode !== 'credits' && modelStatus.error && !modelErrorDismissed && (
        <div className="error-banner" role="alert" data-testid="model-load-error-banner">
          <span>{modelStatus.error}</span>
          <div className="pill-group">
            <button
              type="button"
              className="dark-btn"
              onClick={handleRetryModel}
              data-testid="model-load-retry-btn"
            >
              {t('model.retry')}
            </button>
            <button
              type="button"
              className="dark-btn"
              onClick={() => setModelErrorDismissed(true)}
            >
              {t('common.dismiss')}
            </button>
          </div>
        </div>
      )}

      <main>
        {mode === 'live' && (
          <LiveMicView
            modelStatus={modelStatus}
            modelReady={Boolean(modelStatus.liveReady)}
            viterbiLag={viterbiLag}
            onChangeViterbiLag={setViterbiLag}
            latestUpdate={latestLive}
            calibrationResult={calibrationResult}
            userPrefs={userPrefs}
            onUpdateUserPrefs={handleUpdateUserPrefs}
            advancedOpen={advancedOpen}
            onToggleAdvanced={() => setAdvancedOpen((prev) => !prev)}
            onCloseAdvanced={() => setAdvancedOpen(false)}
            onRetryModel={handleRetryModel}
            onClearCache={() => void handleClearCache()}
            onStartLive={handleStartLive}
            onUpdateLiveMusicConfig={handleUpdateLiveMusicConfig}
            onUpdateLiveAudioConfig={handleUpdateLiveAudioConfig}
            onPushPcm={handlePushPcm}
            onCalibrateStart={handleCalibrateStart}
            onCalibrateFinish={handleCalibrateFinish}
            onStopLive={handleStopLive}
            onResetLatch={handleResetLatch}
          />
        )}

        {mode === 'studio' && (
          <FileStudioView
            modelStatus={modelStatus}
            studioReady={Boolean(modelStatus.studioReady)}
            studioResult={studioResult}
            studioProgress={studioProgress}
            studioError={studioError}
            studioSession={studioSession}
            onUpdateStudioSession={handleUpdateStudioSession}
            onReplaceStudioAudioUrl={handleReplaceStudioAudioUrl}
            userPrefs={userPrefs}
            onUpdateUserPrefs={handleUpdateUserPrefs}
            advancedOpen={advancedOpen}
            onToggleAdvanced={() => setAdvancedOpen((prev) => !prev)}
            onCloseAdvanced={() => setAdvancedOpen(false)}
            onRetryModel={handleRetryModel}
            onClearCache={() => void handleClearCache()}
            onAnalyzeAudio={handleAnalyzeAudio}
            onRedecode={handleRedecodeStudio}
            onRevoice={handleRevoice}
            onDismissError={() => setStudioError(null)}
          />
        )}

        {mode === 'credits' && (
          <CreditsView onBack={() => navigateTo(lastWorkspaceModeRef.current)} />
        )}
      </main>

      {/* Quiet Global Footer housing Licenses & Credits cleanly as a plain text link */}
      <footer className="studio-footer">
        <span className="studio-footer-brand">{t('app.brand')}</span>
        <button
          type="button"
          className={`footer-text-link ${mode === 'credits' ? 'active' : ''}`}
          onClick={() => navigateTo('credits')}
          data-testid="nav-tab-credits"
        >
          {t('nav.credits')}
        </button>
      </footer>
    </div>
  );
};

export const App: React.FC = () => (
  <I18nProvider>
    <FretCraftShell />
  </I18nProvider>
);

export default App;
