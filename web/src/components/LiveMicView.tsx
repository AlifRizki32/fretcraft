import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useI18n } from '../i18n/I18nContext';
import type { TranslationKey } from '../i18n/translations';
import {
  ALLOWED_VITERBI_LAGS,
  computeAlgorithmicLatencyMs,
  TUNING_META,
} from '../lib/chordMath';
import { analyzeChordComposition } from '../lib/chordTheory';
import {
  formatConfidenceAndAltDisplay,
  pushDeduplicatedHistory,
  type RecentChordEntry,
} from '../lib/liveHistory';
import {
  buildDiagTraceJson,
  DEFAULT_DIAG_MAX_EVENTS,
  pushDiagEvent,
  rejectHintKey,
  resolveSlashEnabled,
  shouldPushVerifiedTile,
  type DiagnosticTraceEvent,
} from '../lib/twoStageDiagnostics';
import {
  applyLiveStabilityPreset,
  DEFAULT_LIVE_STABILITY_SETTINGS,
} from '../lib/liveStabilityPresets';
import {
  applyNoiseGatePreset,
  DEFAULT_LIVE_INPUT_AGC_SETTINGS,
  DEFAULT_NOISE_GATE_SETTINGS,
} from '../lib/noiseGatePresets';
import { recordAudioChunkLevel, recordDomChordPaint } from '../lib/telemetry';
import type {
  LiveChordUpdate,
  LiveDetectionModeId,
  LiveInputAgcSettings,
  LiveNoiseGateSettings,
  LiveStabilityPresetId,
  LiveStabilitySettings,
  LiveVocabModeId,
  NoiseGatePresetId,
  OptimizationProfileId,
  RoomCalibrationSummary,
  TuningId,
  ViterbiLag,
} from '../types/fretcraft';
import { ChordCompositionPanel } from './ChordCompositionPanel';
import { ChordDial } from './ChordDial';
import { FretboardSvg } from './FretboardSvg';
import { LiveTunerBadge } from './LiveTunerBadge';
import { StringField } from './StringField';
import { VuMeter } from './VuMeter';

interface LiveMicViewProps {
  modelReady: boolean;
  viterbiLag: ViterbiLag;
  onChangeViterbiLag: (lag: ViterbiLag) => void;
  latestUpdate: LiveChordUpdate | null;
  calibrationResult: RoomCalibrationSummary | null;
  onStartLive: (params: {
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
  }) => void;
  onUpdateLiveConfig: (params: {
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
  }) => void;
  onPushPcm: (samples: Float32Array) => void;
  onCalibrateStart: () => void;
  onCalibrateFinish: () => void;
  onStopLive: () => void;
  onResetLatch: () => void;
}

export const LiveMicView: React.FC<LiveMicViewProps> = ({
  modelReady,
  viterbiLag,
  onChangeViterbiLag,
  latestUpdate,
  calibrationResult,
  onStartLive,
  onUpdateLiveConfig,
  onPushPcm,
  onCalibrateStart,
  onCalibrateFinish,
  onStopLive,
  onResetLatch,
}) => {
  const { locale, t } = useI18n();
  const [micActive, setMicActive] = useState(false);
  const [micError, setMicError] = useState<string | null>(null);
  const [tuning, setTuning] = useState<TuningId>('eadgbe');
  const [capo, setCapo] = useState<number>(0);
  const [profile, setProfile] = useState<OptimizationProfileId>('beginner');
  const [noiseGate, setNoiseGate] = useState<LiveNoiseGateSettings>(() => ({
    ...DEFAULT_NOISE_GATE_SETTINGS,
  }));
  const [stability, setStability] = useState<LiveStabilitySettings>(() => ({
    ...DEFAULT_LIVE_STABILITY_SETTINGS,
  }));
  const [inputAgc, setInputAgc] = useState<LiveInputAgcSettings>(() => ({
    ...DEFAULT_LIVE_INPUT_AGC_SETTINGS,
  }));
  const [detectionMode, setDetectionMode] = useState<LiveDetectionModeId>('two_stage');
  const [vocabMode, setVocabMode] = useState<LiveVocabModeId>('simple');
  const [slashTwoStage, setSlashTwoStage] = useState<boolean>(false);
  const [slashStreaming, setSlashStreaming] = useState<boolean>(true);
  const activeSlashEnabled = resolveSlashEnabled(detectionMode, vocabMode, {
    twoStage: slashTwoStage,
    streaming: slashStreaming,
  });
  const modeSlashChecked = detectionMode === 'two_stage' ? slashTwoStage : slashStreaming;
  const [calibrating, setCalibrating] = useState(false);
  const [vuState, setVuState] = useState({ dbfs: -120, clipped: false });
  const [recentChords, setRecentChords] = useState<RecentChordEntry[]>([]);
  const [selectedHistoryIdx, setSelectedHistoryIdx] = useState<number | null>(null);
  const [osApoSuspected, setOsApoSuspected] = useState(false);
  const [osApoDismissed, setOsApoDismissed] = useState(false);
  const [activeRejectHint, setActiveRejectHint] = useState<TranslationKey | null>(null);
  const [diagCopied, setDiagCopied] = useState(false);
  const lastVerifySeqRef = useRef<number>(0);
  const lastRejectSeqRef = useRef<number>(0);
  const lastDiagStageRef = useRef<string>('idle');
  const lastDiagRejSeqRef = useRef<number>(0);
  const diagEventsRef = useRef<DiagnosticTraceEvent[]>([]);
  const rejectHintTimerRef = useRef<number | null>(null);
  const copiedTimerRef = useRef<number | null>(null);

  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const workletNodeRef = useRef<AudioWorkletNode | null>(null);
  const calTimerRef = useRef<number | null>(null);
  const lastVuRenderMsRef = useRef<number>(0);
  const sustainAuditRef = useRef<{
    activePeakDb: number;
    activeStartMs: number;
    abruptChokeCount: number;
  }>({ activePeakDb: -120, activeStartMs: 0, abruptChokeCount: 0 });

  const stopMicPipeline = useCallback(() => {
    if (calTimerRef.current !== null) {
      window.clearTimeout(calTimerRef.current);
      calTimerRef.current = null;
    }
    if (rejectHintTimerRef.current !== null) {
      window.clearTimeout(rejectHintTimerRef.current);
      rejectHintTimerRef.current = null;
    }
    if (copiedTimerRef.current !== null) {
      window.clearTimeout(copiedTimerRef.current);
      copiedTimerRef.current = null;
    }
    setActiveRejectHint(null);
    setCalibrating(false);
    if (workletNodeRef.current) {
      try {
        workletNodeRef.current.port.postMessage({ type: 'stop' });
        workletNodeRef.current.disconnect();
      } catch {
        // Ignore teardown race
      }
      workletNodeRef.current = null;
    }
    if (mediaStreamRef.current) {
      for (const tr of mediaStreamRef.current.getTracks()) {
        tr.stop();
      }
      mediaStreamRef.current = null;
    }
    if (audioCtxRef.current) {
      void audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
    setMicActive(false);
    lastVuRenderMsRef.current = 0;
    setVuState({ dbfs: -120, clipped: false });
    setOsApoSuspected(false);
    sustainAuditRef.current = { activePeakDb: -120, activeStartMs: 0, abruptChokeCount: 0 };
    onStopLive();
  }, [onStopLive]);

  useEffect(() => {
    return () => {
      if (mediaStreamRef.current || audioCtxRef.current) {
        stopMicPipeline();
      }
    };
  }, [stopMicPipeline]);

  useEffect(() => {
    if (calibrationResult) {
      setNoiseGate((prev) => ({
        ...prev,
        openDb: calibrationResult.adaptedOpenDb,
        minHarmonicity: calibrationResult.adaptedMinHarmonicity,
      }));
    }
  }, [calibrationResult]);

  useEffect(() => {
    if (micActive) {
      onUpdateLiveConfig({
        viterbiLag,
        tuning,
        capo,
        profile,
        noiseGate,
        stability,
        inputAgc,
        vocabMode,
        detectionMode,
        slashEnabled: activeSlashEnabled,
      });
    }
  }, [
    micActive,
    viterbiLag,
    tuning,
    capo,
    profile,
    noiseGate,
    stability,
    inputAgc,
    vocabMode,
    detectionMode,
    activeSlashEnabled,
    onUpdateLiveConfig,
  ]);

  const handleSelectPreset = (preset: NoiseGatePresetId) => {
    setNoiseGate((prev) => applyNoiseGatePreset(preset, prev));
  };

  const handleSelectStabilityPreset = (preset: LiveStabilityPresetId) => {
    setStability((prev) => applyLiveStabilityPreset(preset, prev));
  };

  const handleCalibrateRoomNoise = () => {
    if (!micActive || calibrating) return;
    setCalibrating(true);
    onCalibrateStart();
    calTimerRef.current = window.setTimeout(() => {
      calTimerRef.current = null;
      setCalibrating(false);
      onCalibrateFinish();
    }, 2000);
  };

  const startMicPipeline = async () => {
    if (!modelReady) return;
    setMicError(null);
    lastVuRenderMsRef.current = 0;
    setRecentChords([]);
    setSelectedHistoryIdx(null);
    setActiveRejectHint(null);
    diagEventsRef.current = [];
    lastDiagStageRef.current = 'idle';
    lastDiagRejSeqRef.current = 0;

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('getUserMedia is unavailable in this browser context.');
      }

      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      let ctx: AudioContext;
      try {
        ctx = new AudioCtx({ sampleRate: 48000, latencyHint: 'interactive' });
      } catch {
        ctx = new AudioCtx({ latencyHint: 'interactive' });
      }
      audioCtxRef.current = ctx;

      if (ctx.state === 'suspended') {
        await ctx.resume();
      }

      // Pre-load AudioWorklet & prepare worker BEFORE `getUserMedia` resolves so initial live /
      // fake-capture audio frames are never discarded during `addModule()` (`RFC-0009`).
      await ctx.audioWorklet.addModule('/audio/pcm-capture-worklet.js');

      const worklet = new AudioWorkletNode(ctx, 'fretcraft-pcm-capture', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        channelCount: 1,
        processorOptions: { chunkSize: 512 },
      });
      workletNodeRef.current = worklet;

      const zeroGain = ctx.createGain();
      zeroGain.gain.value = 0;
      worklet.connect(zeroGain);
      zeroGain.connect(ctx.destination);

      // `RFC-0008` Tier 1 #3: Pass exact hardware/browser AudioContext sampleRate (never lie 48000 Hz!)
      const sr = Math.max(8000, Math.min(192000, Math.round(ctx.sampleRate) || 48000));
      onStartLive({
        inputSampleRate: sr,
        viterbiLag,
        tuning,
        capo,
        profile,
        noiseGate,
        stability,
        inputAgc,
        vocabMode,
        detectionMode,
        slashEnabled: activeSlashEnabled,
      });

      worklet.port.onmessage = (ev: MessageEvent) => {
        const msg = ev.data;
        if (!msg || msg.type !== 'pcm') return;
        const dbfs = Number(msg.dbfs);
        recordAudioChunkLevel(dbfs);
        const nowMs = performance.now();
        const isClipped = Boolean(msg.clipped);
        if (isClipped || nowMs - lastVuRenderMsRef.current >= 36) {
          lastVuRenderMsRef.current = nowMs;
          setVuState({ dbfs, clipped: isClipped });
        }

        // Lightweight OS Audio Enhancements / Realtek speech-gate sustain-choke detector (`RFC-0008`):
        // Flags repeated unnatural cliff drops (> 28 dB drop to < -64 dBFS within 80..360 ms of an active strum).
        const sa = sustainAuditRef.current;
        if (dbfs > -28) {
          if (sa.activeStartMs === 0 || dbfs > sa.activePeakDb) {
            sa.activePeakDb = dbfs;
            if (sa.activeStartMs === 0) sa.activeStartMs = nowMs;
          }
        } else if (sa.activeStartMs > 0) {
          const elapsed = nowMs - sa.activeStartMs;
          if (dbfs < -64 && sa.activePeakDb - dbfs > 28 && elapsed >= 70 && elapsed <= 360) {
            sa.abruptChokeCount += 1;
            sa.activeStartMs = 0;
            sa.activePeakDb = -120;
            if (sa.abruptChokeCount >= 3) {
              setOsApoSuspected(true);
            }
          } else if (elapsed > 500 || dbfs < -55) {
            sa.activeStartMs = 0;
            sa.activePeakDb = -120;
          }
        }

        if (msg.samples instanceof Float32Array) {
          onPushPcm(msg.samples);
        }
      };

      // Locked raw audio contract: AEC/NS/AGC MUST all be false (`channelCount: ideal 1`)
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
          channelCount: { ideal: 1 },
        },
        video: false,
      });
      mediaStreamRef.current = stream;
      const trackSettings = stream.getAudioTracks()[0]?.getSettings?.();
      if (
        trackSettings &&
        (trackSettings.noiseSuppression === true || trackSettings.autoGainControl === true)
      ) {
        setOsApoSuspected(true);
      } else {
        setOsApoSuspected(false);
      }
      setOsApoDismissed(false);
      sustainAuditRef.current = { activePeakDb: -120, activeStartMs: 0, abruptChokeCount: 0 };
      if (ctx.state === 'suspended') {
        void ctx.resume();
      }
      const source = ctx.createMediaStreamSource(stream);
      source.connect(worklet);

      setMicActive(true);
    } catch (err) {
      stopMicPipeline();
      setMicError(err instanceof Error ? err.message : String(err));
    }
  };

  const committedSymbol = latestUpdate?.committed?.symbol ?? (micActive ? 'N' : '—');
  const committedHarte = latestUpdate?.committed?.harte ?? 'N';
  const tentativeSymbol = latestUpdate?.tentativeSymbol ?? (micActive ? 'N' : '—');
  const activeBass = latestUpdate?.committed?.bass ?? null;
  const activeState = latestUpdate?.committed?.state ?? null;

  useEffect(() => {
    if (micActive && tentativeSymbol !== '—') {
      recordDomChordPaint('tentative', tentativeSymbol, viterbiLag);
    }
  }, [micActive, tentativeSymbol, viterbiLag]);

  useEffect(() => {
    if (!micActive || detectionMode !== 'two_stage' || !latestUpdate) return;
    const rSeq = latestUpdate.rejectSeq ?? 0;
    if (rSeq > lastRejectSeqRef.current) {
      lastRejectSeqRef.current = rSeq;
      const key = rejectHintKey(latestUpdate.rejectCode);
      if (key) {
        setActiveRejectHint(key);
        if (rejectHintTimerRef.current !== null) {
          window.clearTimeout(rejectHintTimerRef.current);
        }
        rejectHintTimerRef.current = window.setTimeout(() => {
          rejectHintTimerRef.current = null;
          setActiveRejectHint(null);
        }, 2000);
      }
    }
    const st = latestUpdate.stageState ?? 'idle';
    const shouldLog =
      st !== lastDiagStageRef.current ||
      Boolean(latestUpdate.newlyVerified) ||
      rSeq > lastDiagRejSeqRef.current;
    if (shouldLog) {
      lastDiagStageRef.current = st;
      lastDiagRejSeqRef.current = rSeq;
      diagEventsRef.current = pushDiagEvent(
        diagEventsRef.current,
        latestUpdate,
        DEFAULT_DIAG_MAX_EVENTS,
        {
          latchedSymbol: latestUpdate.committed?.symbol ?? 'N',
          evalCandidate: latestUpdate.evalCandidate ?? 'N',
          evalLlrMargin: latestUpdate.evalLlrMargin ?? 0,
          evalPeakRmsDb: latestUpdate.evalPeakRmsDb ?? -96,
          agcGainDb: latestUpdate.agcGainDb ?? 0,
        }
      );
    }
  }, [latestUpdate, micActive, detectionMode]);

  useEffect(() => {
    if (!micActive || committedSymbol === '—') return;
    recordDomChordPaint('committed', committedSymbol, viterbiLag);
    if (committedSymbol === 'N') return;

    const isTwoStageUpdate = detectionMode === 'two_stage';
    if (isTwoStageUpdate) {
      if (!latestUpdate) {
        return;
      }
      const shouldPush = shouldPushVerifiedTile(latestUpdate, lastVerifySeqRef.current);
      if (!shouldPush) {
        // Refresh voicing/metadata on active tile if tuning/capo re-solved while latched
        if (latestUpdate.isLatched && latestUpdate.voicing) {
          setRecentChords((prev) => {
            const last = prev[prev.length - 1];
            if (!last || last.symbol !== committedSymbol) return prev;
            const next = [...prev];
            next[next.length - 1] = { ...last, voicing: latestUpdate.voicing };
            return next;
          });
        }
        return;
      }
      lastVerifySeqRef.current = latestUpdate.verifySeq;
    }

    setSelectedHistoryIdx(null);
    setRecentChords((prev) => {
      const res = pushDeduplicatedHistory(
        prev,
        {
          symbol: committedSymbol,
          harte: committedHarte,
          state: activeState,
          bass: activeBass,
          voicing: latestUpdate?.voicing ?? null,
          verifiedConfidence: latestUpdate?.verifiedConfidence,
          chromaAgreement: latestUpdate?.chromaAgreement,
        },
        4
      );
      return res.next;
    });
  }, [
    micActive,
    detectionMode,
    committedSymbol,
    committedHarte,
    activeState,
    activeBass,
    viterbiLag,
    latestUpdate,
    latestUpdate?.newlyVerified,
    latestUpdate?.verifySeq,
    latestUpdate?.verifiedCount,
    latestUpdate?.isLatched,
    latestUpdate?.voicing,
    latestUpdate?.verifiedConfidence,
    latestUpdate?.chromaAgreement,
  ]);

  const selectedEntry =
    selectedHistoryIdx !== null ? (recentChords[selectedHistoryIdx] ?? null) : null;
  const isTwoStage = detectionMode === 'two_stage';
  const displayedSymbol = selectedEntry
    ? selectedEntry.symbol
    : isTwoStage
      ? latestUpdate?.isLatched
        ? (latestUpdate.committed?.symbol ?? '—')
        : micActive
          ? 'N'
          : '—'
      : committedSymbol;
  const displayedHarte = selectedEntry
    ? selectedEntry.harte
    : isTwoStage
      ? latestUpdate?.isLatched
        ? (latestUpdate.committed?.harte ?? 'N')
        : 'N'
      : committedHarte;
  const displayedState = selectedEntry
    ? selectedEntry.state
    : isTwoStage
      ? latestUpdate?.isLatched
        ? activeState
        : null
      : activeState;
  const displayedBass = selectedEntry
    ? selectedEntry.bass
    : isTwoStage
      ? latestUpdate?.isLatched
        ? activeBass
        : null
      : activeBass;
  const displayedVoicing = selectedEntry
    ? selectedEntry.voicing
    : isTwoStage
      ? latestUpdate?.isLatched
        ? (latestUpdate.voicing ?? null)
        : null
      : (latestUpdate?.voicing ?? null);

  const dialSubtitle = useMemo(() => {
    if (!micActive && !selectedEntry && !(isTwoStage && latestUpdate?.isLatched)) {
      return t('live.waitingSignal');
    }
    if (displayedSymbol === 'N' || displayedSymbol === '—') return t('live.noChord');
    const comp = analyzeChordComposition(
      displayedHarte !== 'N' ? displayedHarte : displayedSymbol,
      displayedState,
      displayedBass
    );
    if (comp.isNoChord) return t('live.noChord');
    return locale === 'id' ? comp.qualityNameId : comp.qualityNameEn;
  }, [
    micActive,
    selectedEntry,
    isTwoStage,
    latestUpdate?.isLatched,
    displayedSymbol,
    displayedHarte,
    displayedState,
    displayedBass,
    locale,
    t,
  ]);

  const isAnalyzing = Boolean(
    micActive && isTwoStage && latestUpdate?.stageState === 'analyzing'
  );
  const isLatchedDisplay = Boolean(
    isTwoStage &&
      (selectedEntry !== null || (latestUpdate?.isLatched && displayedSymbol !== 'N'))
  );
  const dialStatusTag = isAnalyzing
    ? t('live.verifyingNotes')
    : isLatchedDisplay
      ? t('live.latchedBadge')
      : null;
  const dialStatusTone: 'brass' | 'emerald' | 'muted' = isAnalyzing
    ? 'brass'
    : isLatchedDisplay
      ? 'emerald'
      : 'muted';
  const micQuietNote =
    micActive && isTwoStage && !latestUpdate?.gateOpen ? t('live.silentIndicator') : null;
  const twoStageStatusText =
    micActive && isTwoStage
      ? isAnalyzing
        ? (latestUpdate?.cycleRestarts ?? 0) > 0
          ? t('live.ts.settling')
          : t('live.ts.analyzing')
        : isLatchedDisplay
          ? `${t('live.ts.lockedPrefix')} (${Math.round(
              (selectedEntry?.verifiedConfidence ?? latestUpdate?.verifiedConfidence ?? 0) * 100
            )}%)`
          : t('live.ts.ready')
      : null;
  const twoStageRejectHintText =
    micActive && isTwoStage && activeRejectHint ? t(activeRejectHint) : null;

  const confAlt = formatConfidenceAndAltDisplay({
    micActive,
    detectionMode,
    tentativeSymbol,
    tentativeConfidence: latestUpdate?.tentativeConfidence ?? 0,
    top2Symbol: latestUpdate?.top2Symbol ?? '—',
    gateOpen: Boolean(latestUpdate?.gateOpen),
    isLatched: isLatchedDisplay,
    verifiedConfidence:
      selectedEntry?.verifiedConfidence ?? latestUpdate?.verifiedConfidence ?? 0,
  });
  const algoLatencyMs = computeAlgorithmicLatencyMs(viterbiLag);
  const activeTileIdx =
    selectedHistoryIdx !== null ? selectedHistoryIdx : recentChords.length - 1;

  const handleResetLatch = () => {
    lastVerifySeqRef.current = Math.max(
      lastVerifySeqRef.current,
      latestUpdate?.verifySeq ?? 0
    );
    setRecentChords([]);
    setSelectedHistoryIdx(null);
    setActiveRejectHint(null);
    onResetLatch();
  };

  const handleCopyDiagTrace = async () => {
    const payload = buildDiagTraceJson({
      detectionMode,
      vocabMode,
      events: diagEventsRef.current,
    });
    if (typeof window !== 'undefined' && window.__FRETCRAFT_TELEMETRY__) {
      window.__FRETCRAFT_TELEMETRY__.lastDiagnosticTrace = payload;
    }
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(payload);
      } else {
        const ta = document.createElement('textarea');
        ta.value = payload;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.focus();
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
      }
    } catch {
      try {
        const ta = document.createElement('textarea');
        ta.value = payload;
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.appendChild(ta);
        ta.focus();
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
      } catch {
        // Ignore clipboard denial without emitting console.error
      }
    }
    setDiagCopied(true);
    if (copiedTimerRef.current !== null) {
      window.clearTimeout(copiedTimerRef.current);
    }
    copiedTimerRef.current = window.setTimeout(() => {
      copiedTimerRef.current = null;
      setDiagCopied(false);
    }, 2000);
  };

  return (
    <section className="studio-stage" aria-label={t('live.heroTitle')}>
      {micError && (
        <div className="error-banner" role="alert">
          <span>{micError}</span>
          <button type="button" className="dark-btn" onClick={() => setMicError(null)}>
            {t('common.dismiss')}
          </button>
        </div>
      )}

      {micActive && osApoSuspected && !osApoDismissed && (
        <div className="error-banner" role="status" data-testid="os-apo-warning">
          <span>{t('live.osApoWarn')}</span>
          <button type="button" className="dark-btn" onClick={() => setOsApoDismissed(true)}>
            {t('common.dismiss')}
          </button>
        </div>
      )}

      {calibrationResult?.contaminationDetected && (
        <div className="error-banner" role="status" data-testid="calibration-warning">
          <span>{t('live.calContamWarn')}</span>
        </div>
      )}

      {/* Main Musical Stage: Balanced 2-Column Hero */}
      <div className="console-bay">
        <StringField active={micActive} pluckKey={displayedSymbol} voicing={displayedVoicing} />
        <div className="studio-hero-grid">
          {/* Left Column: Minimalist Vinyl Dial + Clear Action Buttons + Live Gauges */}
          <div className="dial-column">
            <ChordDial
              chordSymbol={displayedSymbol}
              eyebrow={isTwoStage ? t('live.modeTwoStage') : 'LIVE MIC'}
              subtitle={dialSubtitle}
              active={micActive || isLatchedDisplay}
              spinning={Boolean(
                micActive &&
                  displayedSymbol !== 'N' &&
                  displayedSymbol !== '—' &&
                  (isTwoStage ? latestUpdate?.gateOpen : true)
              )}
              analyzing={isAnalyzing}
              latched={isLatchedDisplay}
              statusTag={dialStatusTag}
              statusTone={dialStatusTone}
              micQuietNote={micQuietNote}
              twoStageStatusText={twoStageStatusText}
              twoStageRejectHint={twoStageRejectHintText}
              symbolTestId="committed-chord-symbol"
              cardTestId="committed-chord-card"
            />

            <div className="transport-console">
              {/* Unmistakable Primary, Calibration & Reset Buttons */}
              <div className="primary-action-row">
                <button
                  type="button"
                  className={`brass-cta-btn ${micActive ? 'danger' : ''}`}
                  onClick={micActive ? stopMicPipeline : startMicPipeline}
                  disabled={!modelReady && !micActive}
                  data-testid="live-mic-toggle"
                >
                  <span aria-hidden="true">{micActive ? '■' : '●'}</span>
                  <span>{micActive ? t('live.stopMic') : t('live.startMic')}</span>
                </button>

                <button
                  type="button"
                  className={`outline-brass-btn ${calibrating ? 'active-glow' : ''}`}
                  disabled={!micActive || calibrating || !noiseGate.gateEnabled}
                  onClick={handleCalibrateRoomNoise}
                  data-testid="calibrate-noise-btn"
                >
                  <span>{calibrating ? t('live.gateCalibrating') : t('live.gateCalibrate')}</span>
                </button>

                {(isLatchedDisplay || recentChords.length > 0) && (
                  <button
                    type="button"
                    className="dark-btn"
                    onClick={handleResetLatch}
                    data-testid="reset-latch-btn"
                  >
                    {t('live.resetLatch')}
                  </button>
                )}
              </div>

              {/* Quiet Detection Readout + Confidence (Hides bogus Alternatif on N/Hening) */}
              <div className="quiet-readout" data-testid="tentative-chord-card">
                <div className="quiet-readout-row">
                  <span>
                    {t('live.tentative')}:{' '}
                    <strong data-testid="tentative-chord-symbol">{tentativeSymbol}</strong>
                    {confAlt.showAlt ? (
                      <span
                        data-testid="tentative-alt-hint"
                        style={{ color: 'var(--ivory-muted)', marginLeft: 10 }}
                      >
                        {t('live.top2Hint')}: {confAlt.altSymbol}
                      </span>
                    ) : confAlt.isWaiting ? (
                      <span style={{ color: 'var(--ivory-muted)', marginLeft: 10 }}>
                        {t('live.waitingForStrum')}
                      </span>
                    ) : null}
                  </span>
                  <span
                    className="mono"
                    data-testid="tentative-confidence-pct"
                    style={{
                      fontWeight: 700,
                      color: confAlt.isWaiting ? 'var(--ivory-muted)' : 'var(--brass-light)',
                    }}
                  >
                    {confAlt.barPercent}%
                  </span>
                </div>
                <div className="conf-bar-bg">
                  <div
                    className="conf-bar-fill"
                    style={{
                      width: `${confAlt.barPercent}%`,
                      opacity: confAlt.barPercent === 0 ? 0.25 : 1,
                    }}
                  />
                </div>
                {latestUpdate?.soloLikely && micActive && (
                  <span className="badge badge-amber" style={{ alignSelf: 'flex-start' }}>
                    {t('live.soloBadge')}
                  </span>
                )}
              </div>

              {/* Compact Side-by-Side Volume & Tuner */}
              <div className="sub-grid-2">
                <VuMeter
                  dbfs={vuState.dbfs}
                  clipped={vuState.clipped}
                  active={micActive}
                  gateOpen={latestUpdate?.gateOpen ?? false}
                  gateEnabled={noiseGate.gateEnabled}
                />
                <LiveTunerBadge
                  cents={latestUpdate?.tuningCents ?? 0}
                  confidence={latestUpdate?.tuningConfidence ?? 0}
                  active={Boolean(micActive && latestUpdate?.tuningActive)}
                />
              </div>
            </div>
          </div>

          {/* Right Column: Recent Chords + Chord Notes + Guitar Setup */}
          <div className="controls-column">
            <div className="calm-card">
              <div className="conf-row" style={{ marginBottom: 10, flexWrap: 'wrap' }}>
                <span className="micro-label">
                  {t('live.recentTiles')}
                  {recentChords.length > 0 ? ` · ${t('live.clickTileHint')}` : ''}
                </span>
                <span
                  className="mono"
                  style={{ fontSize: '0.72rem', color: 'var(--ivory-muted)', whiteSpace: 'nowrap' }}
                >
                  {TUNING_META[tuning].notes.join('-')}
                  {capo > 0 ? ` · Capo\u00A0${capo}` : ''}
                </span>
              </div>
              <div className="prog-tiles-grid" data-testid="recent-chords-strip">
                {[0, 1, 2, 3].map((idx) => {
                  const entry = recentChords[idx];
                  const isAct = idx === activeTileIdx && activeTileIdx >= 0;
                  return (
                    <button
                      type="button"
                      key={idx}
                      disabled={!entry}
                      onClick={() =>
                        entry && setSelectedHistoryIdx((prev) => (prev === idx ? null : idx))
                      }
                      className={`prog-tile-wrap ${isAct ? 'active' : ''}`}
                      data-testid={`recent-chord-tile-${idx}`}
                    >
                      <div className="prog-tile" data-testid={`recent-chord-symbol-${idx}`}>
                        {entry ? entry.symbol : '—'}
                      </div>
                      <span className="prog-tile-caption">
                        {t('live.stepLabel')} {idx + 1}
                      </span>
                    </button>
                  );
                })}
              </div>
            </div>

            <ChordCompositionPanel
              harteOrSymbol={
                displayedSymbol === '—'
                  ? 'N'
                  : displayedHarte !== 'N'
                    ? displayedHarte
                    : displayedSymbol
              }
              state={displayedState}
              bass={displayedBass}
              voicing={displayedVoicing}
              tuning={tuning}
              capo={capo}
            />

            {/* Main Mode, Vocabulary, & Guitar Setup (Prominent in Main Right Panel) */}
            <div className="calm-card">
              <div className="conf-row" style={{ marginBottom: 10 }}>
                <span className="micro-label">{t('live.guitarSettingsTitle')}</span>
              </div>

              <div className="mode-switch-stack">
                <div className="mode-switch-row">
                  <span className="control-label">{t('live.detectionModeLabel')}</span>
                  <div
                    className="seg-group"
                    role="group"
                    aria-label={t('live.detectionModeLabel')}
                    data-testid="detection-mode-selector"
                  >
                    <button
                      type="button"
                      className={`seg-btn ${detectionMode === 'two_stage' ? 'selected' : ''}`}
                      onClick={() => setDetectionMode('two_stage')}
                      data-testid="detection-mode-two-stage"
                    >
                      {t('live.modeTwoStage')}
                    </button>
                    <button
                      type="button"
                      className={`seg-btn ${detectionMode === 'streaming' ? 'selected' : ''}`}
                      onClick={() => setDetectionMode('streaming')}
                      data-testid="detection-mode-streaming"
                    >
                      {t('live.modeStreaming')}
                    </button>
                  </div>
                </div>
                <p className="vocab-mode-hint" data-testid="detection-mode-hint">
                  {detectionMode === 'two_stage'
                    ? t('live.modeTwoStageHint')
                    : t('live.modeStreamingHint')}
                </p>

                <div className="mode-switch-row">
                  <span className="control-label">{t('live.vocabModeLabel')}</span>
                  <div
                    className="seg-group vocab-seg-group"
                    role="group"
                    aria-label={t('live.vocabModeLabel')}
                    data-testid="vocab-mode-selector"
                  >
                    {(['simple', 'standard', 'pro'] as LiveVocabModeId[]).map((vm) => (
                      <button
                        key={vm}
                        type="button"
                        className={`seg-btn ${vocabMode === vm ? 'selected' : ''}`}
                        onClick={() => setVocabMode(vm)}
                        data-testid={`vocab-mode-${vm}`}
                      >
                        {vm === 'simple'
                          ? t('live.vocabSimple')
                          : vm === 'standard'
                            ? t('live.vocabStandard')
                            : t('live.vocabPro')}
                      </button>
                    ))}
                  </div>
                </div>
                <p className="vocab-mode-hint" data-testid="vocab-mode-hint">
                  {vocabMode === 'simple'
                    ? t('live.vocabSimpleHint')
                    : vocabMode === 'standard'
                      ? t('live.vocabStandardHint')
                      : t('live.vocabProHint')}
                </p>

                <div className="slash-toggle-wrap">
                  <label
                    className={`slash-toggle-label ${vocabMode === 'simple' ? 'is-disabled' : ''}`}
                  >
                    <input
                      type="checkbox"
                      className="brass-switch"
                      checked={vocabMode === 'simple' ? false : modeSlashChecked}
                      disabled={vocabMode === 'simple'}
                      onChange={(e) => {
                        const checked = e.target.checked;
                        if (detectionMode === 'two_stage') {
                          setSlashTwoStage(checked);
                        } else {
                          setSlashStreaming(checked);
                        }
                      }}
                      data-testid="slash-toggle"
                    />
                    <span className="slash-toggle-text">
                      <span className="slash-toggle-title">{t('live.slashToggleLabel')}</span>
                      <span className="slash-toggle-hint">{t('live.slashToggleHint')}</span>
                    </span>
                  </label>
                </div>
              </div>

              <div className="controls-grid-3">
                <div className="control-field">
                  <label className="control-label" htmlFor="live-tuning-select">
                    {t('live.tuningLabel')}
                  </label>
                  <select
                    id="live-tuning-select"
                    className="studio-select"
                    value={tuning}
                    onChange={(e) => setTuning(e.target.value as TuningId)}
                  >
                    {(Object.keys(TUNING_META) as TuningId[]).map((tid) => (
                      <option key={tid} value={tid}>
                        {TUNING_META[tid].label}
                      </option>
                    ))}
                  </select>
                </div>

                <div className="control-field">
                  <label className="control-label" htmlFor="live-profile-select">
                    {t('live.profileLabel')}
                  </label>
                  <select
                    id="live-profile-select"
                    className="studio-select"
                    value={profile}
                    onChange={(e) => setProfile(e.target.value as OptimizationProfileId)}
                  >
                    <option value="beginner">{t('studio.profileBeginner')}</option>
                    <option value="intermediate_advanced">{t('studio.profileAdvanced')}</option>
                  </select>
                </div>

                <div className="control-field">
                  <label className="control-label" htmlFor="live-capo-select">
                    {t('live.capoLabel')}
                  </label>
                  <select
                    id="live-capo-select"
                    className="studio-select"
                    value={capo}
                    onChange={(e) => setCapo(Number(e.target.value))}
                  >
                    {Array.from({ length: 8 }, (_, c) => (
                      <option key={c} value={c}>
                        {c === 0 ? t('common.capoNone') : `${t('common.fret')} ${c}`}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <details className="tech-drawer diag-trace" data-testid="diag-trace-panel">
                <summary>
                  <span>{t('live.diag.title')}</span>
                  <span aria-hidden="true">▾</span>
                </summary>
                <div className="tech-drawer-body">
                  <div className="diag-trace-actions">
                    <button
                      type="button"
                      className="outline-brass-btn"
                      onClick={() => void handleCopyDiagTrace()}
                      data-testid="copy-diag-trace-btn"
                    >
                      {t('live.diag.copy')}
                    </button>
                    {diagCopied && (
                      <span className="badge badge-teal" data-testid="diag-trace-copied">
                        {t('live.diag.copied')}
                      </span>
                    )}
                  </div>
                </div>
              </details>
            </div>
          </div>
        </div>
      </div>

      {/* Bottom Balanced Dock: Rosewood Fretboard + Calm Room Sound & Stability Settings */}
      <div className="console-bay">
        <div className="bottom-dock-grid">
          <FretboardSvg
            voicing={displayedVoicing}
            chordSymbol={displayedSymbol === '—' ? tentativeSymbol : displayedSymbol}
            harteLabel={displayedHarte}
            tuning={tuning}
            capo={capo}
          />

          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div className="calm-card" data-testid="noise-gate-panel">
              {/* Section 1: Room Sound / Anti-Noise */}
              <div className="settings-group">
                <div className="settings-row-head">
                  <span className="micro-label">{t('live.gateTitle')}</span>
                  <label className="studio-toggle">
                    <input
                      type="checkbox"
                      checked={noiseGate.gateEnabled}
                      onChange={(e) =>
                        setNoiseGate((prev) => ({ ...prev, gateEnabled: e.target.checked }))
                      }
                      data-testid="noise-gate-master-toggle"
                    />
                    <span>{t('live.gateMasterToggle')}</span>
                  </label>
                </div>

                <div className="settings-inline-row">
                  <div className="seg-group" role="group" aria-label={t('live.gateTitle')}>
                    <button
                      type="button"
                      className={`seg-btn ${noiseGate.preset === 'quiet' ? 'selected' : ''}`}
                      onClick={() => handleSelectPreset('quiet')}
                      data-testid="preset-quiet"
                    >
                      {t('live.gatePresetQuiet')}
                    </button>
                    <button
                      type="button"
                      className={`seg-btn ${noiseGate.preset === 'normal' ? 'selected' : ''}`}
                      onClick={() => handleSelectPreset('normal')}
                      data-testid="preset-normal"
                    >
                      {t('live.gatePresetNormal')}
                    </button>
                    <button
                      type="button"
                      className={`seg-btn ${noiseGate.preset === 'noisy' ? 'selected' : ''}`}
                      onClick={() => handleSelectPreset('noisy')}
                      data-testid="preset-noisy"
                    >
                      {t('live.gatePresetNoisy')}
                    </button>
                  </div>

                  <label className="studio-toggle">
                    <input
                      type="checkbox"
                      checked={noiseGate.harmonicGateEnabled}
                      disabled={!noiseGate.gateEnabled}
                      onChange={(e) =>
                        setNoiseGate((prev) => ({
                          ...prev,
                          harmonicGateEnabled: e.target.checked,
                        }))
                      }
                      data-testid="log-hps-toggle"
                    />
                    <span>{t('live.gateLogHpsToggle')}</span>
                  </label>
                </div>

                <div className="slider-row">
                  <span className="control-label slider-label">
                    {t('live.gateThreshold')}
                  </span>
                  <input
                    type="range"
                    min={-60}
                    max={-20}
                    step={1}
                    value={noiseGate.openDb}
                    disabled={!noiseGate.gateEnabled}
                    onChange={(e) =>
                      setNoiseGate((prev) => ({ ...prev, openDb: Number(e.target.value) }))
                    }
                    className="studio-range"
                    aria-label={t('live.gateThreshold')}
                    data-testid="gate-threshold-slider"
                  />
                  <span className="mono slider-value">
                    {noiseGate.openDb} dB
                  </span>
                </div>

                <div className="settings-inline-row" style={{ marginTop: 6 }}>
                  <label className="studio-toggle">
                    <input
                      type="checkbox"
                      checked={inputAgc.autoGainEnabled}
                      onChange={(e) =>
                        setInputAgc((prev) => ({ ...prev, autoGainEnabled: e.target.checked }))
                      }
                      data-testid="live-agc-toggle"
                    />
                    <span>{t('live.agcToggle')}</span>
                  </label>
                  {micActive && (inputAgc.autoGainEnabled || inputAgc.manualBoostDb > 0) && (
                    <span className="badge badge-teal mono" data-testid="live-agc-gain-badge">
                      {(latestUpdate?.agcGainDb ?? 0) >= 0 ? '+' : ''}
                      {(latestUpdate?.agcGainDb ?? 0).toFixed(1)} dB
                    </span>
                  )}
                </div>

                <div className="slider-row">
                  <span className="control-label slider-label">{t('live.inputBoost')}</span>
                  <input
                    type="range"
                    min={0}
                    max={18}
                    step={1}
                    value={inputAgc.manualBoostDb}
                    onChange={(e) =>
                      setInputAgc((prev) => ({
                        ...prev,
                        manualBoostDb: Number(e.target.value),
                      }))
                    }
                    className="studio-range"
                    aria-label={t('live.inputBoost')}
                    data-testid="input-boost-slider"
                  />
                  <span className="mono slider-value">+{inputAgc.manualBoostDb} dB</span>
                </div>
              </div>

              {/* Section 2: Chord Stability & Smoothing */}
              <div className="settings-divider settings-group" data-testid="stability-panel">
                <div className="settings-row-head">
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <span className="micro-label">{t('live.stabilityTitle')}</span>
                    {micActive && latestUpdate?.transientHoldActive && (
                      <span className="badge badge-blue" data-testid="transient-hold-badge">
                        {t('live.stabilityHoldActive')}
                      </span>
                    )}
                  </div>
                  <label className="studio-toggle">
                    <input
                      type="checkbox"
                      checked={stability.enabled}
                      onChange={(e) =>
                        setStability((prev) => ({ ...prev, enabled: e.target.checked }))
                      }
                      data-testid="stability-master-toggle"
                    />
                    <span>{t('live.stabilityMasterToggle')}</span>
                  </label>
                </div>

                <div className="settings-inline-row">
                  <div className="seg-group" role="group" aria-label={t('live.stabilityTitle')}>
                    <button
                      type="button"
                      disabled={!stability.enabled}
                      className={`seg-btn ${stability.preset === 'responsive' ? 'selected' : ''}`}
                      onClick={() => handleSelectStabilityPreset('responsive')}
                      data-testid="stability-responsive"
                    >
                      {t('live.stabilityResponsive')}
                    </button>
                    <button
                      type="button"
                      disabled={!stability.enabled}
                      className={`seg-btn ${stability.preset === 'balanced' ? 'selected' : ''}`}
                      onClick={() => handleSelectStabilityPreset('balanced')}
                      data-testid="stability-balanced"
                    >
                      {t('live.stabilityBalanced')}
                    </button>
                    <button
                      type="button"
                      disabled={!stability.enabled}
                      className={`seg-btn ${stability.preset === 'ultra_stable' ? 'selected' : ''}`}
                      onClick={() => handleSelectStabilityPreset('ultra_stable')}
                      data-testid="stability-ultra"
                    >
                      {t('live.stabilityUltra')}
                    </button>
                  </div>

                  <div className="lag-row">
                    <span className="control-label">{t('live.lagLabel')}</span>
                    <div className="seg-group" role="group" aria-label={t('live.lagLabel')}>
                      {ALLOWED_VITERBI_LAGS.map((lag) => (
                        <button
                          key={lag}
                          type="button"
                          className={`seg-btn compact ${viterbiLag === lag ? 'selected' : ''}`}
                          onClick={() => onChangeViterbiLag(lag)}
                          title={`${computeAlgorithmicLatencyMs(lag)} ms`}
                          data-testid={`lag-btn-${lag}`}
                        >
                          {lag}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* Collapsed Technical Details Drawer (Hidden from casual musicians by default) */}
            <details className="tech-drawer">
              <summary>
                <span>{t('live.telemetryTitle')}</span>
                <span aria-hidden="true">▾</span>
              </summary>
              <div className="tech-drawer-body">
                <div className="telemetry-strip mono" data-testid="live-telemetry-strip">
                  <span>RTF: {(latestUpdate?.rtf ?? 0).toFixed(3)}x</span>
                  <span>DSP: {(latestUpdate?.dspMs ?? 0).toFixed(2)} ms</span>
                  <span>ONNX: {(latestUpdate?.inferMs ?? 0).toFixed(2)} ms</span>
                  <span>Queue: {latestUpdate?.queueDepth ?? 0}</span>
                  <span>Latency: {algoLatencyMs} ms</span>
                  <span>
                    {t('live.gateNoiseFloor')}:{' '}
                    {(calibrationResult
                      ? calibrationResult.noiseFloorDb
                      : (latestUpdate?.noiseFloorDb ?? noiseGate.openDb - 10)
                    ).toFixed(1)}{' '}
                    dBFS
                  </span>
                  <span>Log-HPS: {(latestUpdate?.harmonicityScore ?? 0).toFixed(2)}</span>
                  <span>AGC: {(latestUpdate?.agcGainDb ?? 0).toFixed(1)} dB</span>
                  <span>
                    {t('live.stabilitySuppressed')}: {latestUpdate?.suppressedFlickerCount ?? 0}
                  </span>
                </div>
                <p style={{ margin: 0, fontSize: '0.73rem', color: 'var(--ivory-muted)' }}>
                  {t('live.micPermissionHint')}
                </p>
              </div>
            </details>
          </div>
        </div>
      </div>
    </section>
  );
};
