import React, { useCallback, useEffect, useRef, useState } from 'react';
import { CreditsView } from './components/CreditsView';
import { FileStudioView } from './components/FileStudioView';
import { LiveMicView } from './components/LiveMicView';
import { ModelManagerBar } from './components/ModelManagerBar';
import { Navbar } from './components/Navbar';
import { I18nProvider } from './i18n/I18nContext';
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
  generation: ModelGeneration = DEFAULT_MODEL_GENERATION
): LoadedModelStatus {
  const livePin = resolveModelPinForMode('live', generation, track, precision);
  const studioPin = resolveModelPinForMode('studio', generation, track, precision);
  return {
    ready: false,
    loading: true,
    track: livePin.track,
    precision,
    generation,
    liveVariant: livePin.variant,
    studioVariant: studioPin.variant,
    liveLookahead: livePin.lookahead,
    studioLookahead: studioPin.lookahead,
    studioCommitSha: studioPin.commitSha,
    fallbackReason: livePin.fallbackReason ?? studioPin.fallbackReason,
    commitSha: livePin.commitSha,
    repoId: livePin.repoId,
    license: livePin.license,
    btcFree: livePin.btcFree,
    source: null,
    sha256Verified: false,
    modelSha256: livePin.modelFile.sha256,
    modelSizeBytes: livePin.modelFile.size_bytes,
    progress: {
      stage: 'wasm',
      loadedBytes: 0,
      totalBytes: livePin.modelFile.size_bytes,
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

const FretCraftShell: React.FC = () => {
  const [mode, setMode] = useState<AppMode>(() => resolveModeFromPath(window.location.pathname));
  const [aiDrawerOpen, setAiDrawerOpen] = useState(false);
  const [viterbiLag, setViterbiLag] = useState<ViterbiLag>(DSP_CONTRACT.liveViterbiLagDefault);
  const [modelStatus, setModelStatus] = useState<LoadedModelStatus>(() =>
    buildInitialModelStatus(DEFAULT_PRODUCTION_TRACK, DEFAULT_MODEL_PRECISION)
  );
  const [latestLive, setLatestLive] = useState<LiveChordUpdate | null>(null);
  const [calibrationResult, setCalibrationResult] = useState<RoomCalibrationSummary | null>(null);
  const [studioResult, setStudioResult] = useState<StudioAnalysisResult | null>(null);
  const [studioProgress, setStudioProgress] = useState<{
    stage: 'dsp' | 'inference' | 'hsmm' | 'voicing';
    percent: number;
  } | null>(null);
  const [studioError, setStudioError] = useState<string | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const activeReqIdRef = useRef<string>('');
  const liveResetGenRef = useRef<number>(0);
  const diagResolversRef = useRef<
    Map<
      string,
      {
        resolve: (rep: LiveDiagnostic4WayReport) => void;
        reject: (err: Error) => void;
      }
    >
  >(new Map());

  const postToWorker = useCallback((msg: WorkerRequest, transfer?: Transferable[]) => {
    const w = workerRef.current;
    if (!w) return;
    if (transfer && transfer.length > 0) {
      w.postMessage(msg, transfer);
    } else {
      w.postMessage(msg);
    }
  }, []);

  const loadModel = useCallback(
    (
      track: TrackId,
      precision: ModelPrecision,
      forceRefresh = false,
      generation: ModelGeneration = DEFAULT_MODEL_GENERATION
    ) => {
      setModelStatus(buildInitialModelStatus(track, precision, generation));
      postToWorker({ type: 'init_model', track, precision, forceRefresh, generation });
    },
    [postToWorker]
  );

  // Sync URL navigation cleanly (/live, /studio, /credits)
  const navigateTo = useCallback((nextMode: AppMode) => {
    setMode(nextMode);
    const targetPath = nextMode === 'credits' ? '/credits' : nextMode === 'studio' ? '/studio' : '/';
    if (window.location.pathname !== targetPath) {
      window.history.pushState({ mode: nextMode }, '', targetPath);
    }
  }, []);

  useEffect(() => {
    const onPop = () => setMode(resolveModeFromPath(window.location.pathname));
    window.addEventListener('popstate', onPop);
    return () => window.removeEventListener('popstate', onPop);
  }, []);

  // Initialize Dedicated Module Worker once and load default Track B INT8 model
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
            progress: msg.progress,
            source: msg.progress.source ?? prev.source,
          }));
          break;
        case 'model_ready':
          setModelStatus({
            ready: true,
            loading: false,
            track: msg.track,
            precision: msg.precision,
            generation: msg.generation ?? DEFAULT_MODEL_GENERATION,
            liveVariant: msg.liveVariant,
            studioVariant: msg.studioVariant,
            liveLookahead: msg.liveLookahead,
            studioLookahead: msg.studioLookahead,
            studioCommitSha: msg.studioCommitSha ?? msg.commitSha,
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
              loadedBytes: msg.modelSizeBytes,
              totalBytes: msg.modelSizeBytes,
              percent: 100,
              source: msg.source,
              sha256Verified: true,
            },
            error: null,
            ortConfig: msg.ortConfig,
          });
          break;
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
            setModelStatus((prev) => ({
              ...prev,
              loading: false,
              ready: prev.ready && msg.code === 'LIVE_RUNTIME_ERROR',
              error: msg.message,
              progress: { ...prev.progress, stage: 'error', message: msg.message },
            }));
          }
          break;
      }
    };

    worker.onerror = (ev) => {
      setModelStatus((prev) => ({
        ...prev,
        loading: false,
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

    worker.postMessage({
      type: 'init_model',
      track: DEFAULT_PRODUCTION_TRACK,
      precision: DEFAULT_MODEL_PRECISION,
      generation: DEFAULT_MODEL_GENERATION,
    } satisfies WorkerRequest);

    return () => {
      if (window.__FRETCRAFT_TELEMETRY__) {
        window.__FRETCRAFT_TELEMETRY__.diagnosePcm = undefined;
      }
      diagResolversRef.current.clear();
      worker.terminate();
      workerRef.current = null;
    };
  }, []);

  useEffect(() => {
    syncTelemetryModelStatus(modelStatus, viterbiLag);
  }, [modelStatus, viterbiLag]);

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
        resetGen: liveResetGenRef.current,
      });
    },
    [postToWorker]
  );

  const handleUpdateLiveConfig = useCallback(
    (params: {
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
    }) => {
      postToWorker({
        type: 'live_config',
        viterbiLag: params.viterbiLag,
        tuning: params.tuning,
        capo: params.capo,
        profile: params.profile,
        noiseGate: params.noiseGate,
        stability: params.stability,
        inputAgc: params.inputAgc,
        vocabMode: params.vocabMode,
        detectionMode: params.detectionMode,
        slashEnabled: params.slashEnabled,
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

  const handleClearCache = useCallback(async () => {
    await clearFretCraftCaches();
    loadModel(modelStatus.track, modelStatus.precision, true, activeGeneration);
  }, [activeGeneration, loadModel, modelStatus.precision, modelStatus.track]);

  const showModelDrawer =
    mode !== 'credits' && (aiDrawerOpen || modelStatus.loading || Boolean(modelStatus.error));

  return (
    <div className="app-shell">
      <Navbar
        mode={mode}
        onNavigate={navigateTo}
        modelStatus={modelStatus}
        aiDrawerOpen={aiDrawerOpen}
        onToggleAiDrawer={() => setAiDrawerOpen((prev) => !prev)}
      />

      {showModelDrawer && (
        <ModelManagerBar
          status={modelStatus}
          onSelectGeneration={(gen) =>
            loadModel(gen === 'v1.3-dual' ? 'B' : modelStatus.track, modelStatus.precision, false, gen)
          }
          onSelectTrack={(tr) =>
            loadModel(tr, modelStatus.precision, false, tr === 'A' ? 'v1.2' : activeGeneration)
          }
          onSelectPrecision={(pr) => loadModel(modelStatus.track, pr, false, activeGeneration)}
          onRetry={() => loadModel(modelStatus.track, modelStatus.precision, true, activeGeneration)}
          onClearCache={() => void handleClearCache()}
          onClose={() => setAiDrawerOpen(false)}
        />
      )}

      <main>
        {mode === 'live' && (
          <LiveMicView
            modelReady={modelStatus.ready}
            viterbiLag={viterbiLag}
            onChangeViterbiLag={setViterbiLag}
            latestUpdate={latestLive}
            calibrationResult={calibrationResult}
            onStartLive={handleStartLive}
            onUpdateLiveConfig={handleUpdateLiveConfig}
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
            studioResult={studioResult}
            studioProgress={studioProgress}
            studioError={studioError}
            onAnalyzeAudio={handleAnalyzeAudio}
            onRedecode={handleRedecodeStudio}
            onRevoice={handleRevoice}
            onDismissError={() => setStudioError(null)}
          />
        )}

        {mode === 'credits' && <CreditsView onBack={() => navigateTo('studio')} />}
      </main>
    </div>
  );
};

export const App: React.FC = () => (
  <I18nProvider>
    <FretCraftShell />
  </I18nProvider>
);

export default App;
