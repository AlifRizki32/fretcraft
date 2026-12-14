import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useI18n } from '../i18n/I18nContext';
import {
  ALLOWED_VITERBI_LAGS,
  computeAlgorithmicLatencyMs,
  TUNING_META,
} from '../lib/chordMath';
import { analyzeChordComposition } from '../lib/chordTheory';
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
  }) => void;
  onPushPcm: (samples: Float32Array) => void;
  onCalibrateStart: () => void;
  onCalibrateFinish: () => void;
  onStopLive: () => void;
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
  const [vocabMode, setVocabMode] = useState<LiveVocabModeId>('standard');
  const [calibrating, setCalibrating] = useState(false);
  const [vuState, setVuState] = useState({ dbfs: -120, clipped: false });
  const [recentChords, setRecentChords] = useState<Array<{ symbol: string; harte: string }>>([]);
  const [osApoSuspected, setOsApoSuspected] = useState(false);
  const [osApoDismissed, setOsApoDismissed] = useState(false);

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
    if (micActive && committedSymbol !== '—') {
      recordDomChordPaint('committed', committedSymbol, viterbiLag);
      if (committedSymbol !== 'N') {
        setRecentChords((prev) => {
          const last = prev[prev.length - 1];
          if (last && last.symbol === committedSymbol) return prev;
          return [...prev.slice(-3), { symbol: committedSymbol, harte: committedHarte }];
        });
      }
    }
  }, [micActive, committedSymbol, committedHarte, viterbiLag]);

  const dialSubtitle = useMemo(() => {
    if (!micActive) return t('live.waitingSignal');
    if (committedSymbol === 'N' || committedSymbol === '—') return t('live.noChord');
    const comp = analyzeChordComposition(
      committedHarte !== 'N' ? committedHarte : committedSymbol,
      activeState,
      activeBass
    );
    if (comp.isNoChord) return t('live.noChord');
    return locale === 'id' ? comp.qualityNameId : comp.qualityNameEn;
  }, [micActive, committedSymbol, committedHarte, activeState, activeBass, locale, t]);

  const confidencePct = Math.round((latestUpdate?.tentativeConfidence ?? 0) * 100);
  const top2Symbol = latestUpdate?.top2Symbol ?? '—';
  const algoLatencyMs = computeAlgorithmicLatencyMs(viterbiLag);
  const activeTileIdx = recentChords.length - 1;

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
        <div className="studio-hero-grid">
          {/* Left Column: Minimalist Vinyl Dial + Clear Action Buttons + Live Gauges */}
          <div className="dial-column">
            <ChordDial
              chordSymbol={committedSymbol}
              eyebrow="LIVE MIC"
              subtitle={dialSubtitle}
              active={micActive}
              spinning={Boolean(micActive && committedSymbol !== 'N' && committedSymbol !== '—')}
              symbolTestId="committed-chord-symbol"
              cardTestId="committed-chord-card"
            />

            <div className="transport-console">
              {/* Unmistakable Primary & Room Calibration Buttons */}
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
              </div>

              {/* Quiet Detection Readout + Confidence */}
              <div className="quiet-readout" data-testid="tentative-chord-card">
                <div className="quiet-readout-row">
                  <span>
                    {t('live.tentative')}:{' '}
                    <strong data-testid="tentative-chord-symbol">{tentativeSymbol}</strong>
                    {top2Symbol !== '—' && top2Symbol !== 'N' && (
                      <span style={{ color: 'var(--ivory-muted)', marginLeft: 10 }}>
                        {t('live.top2Hint')}: {top2Symbol}
                      </span>
                    )}
                  </span>
                  <span className="mono" style={{ fontWeight: 700, color: 'var(--brass-light)' }}>
                    {confidencePct}%
                  </span>
                </div>
                <div className="conf-bar-bg">
                  <div className="conf-bar-fill" style={{ width: `${confidencePct}%` }} />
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
                <span className="micro-label">{t('live.recentTiles')}</span>
                <span
                  className="mono"
                  style={{ fontSize: '0.72rem', color: 'var(--ivory-muted)', whiteSpace: 'nowrap' }}
                >
                  {TUNING_META[tuning].notes.join('-')}
                  {capo > 0 ? ` · Capo\u00A0${capo}` : ''}
                </span>
              </div>
              <div className="prog-tiles-grid">
                {[0, 1, 2, 3].map((idx) => {
                  const entry = recentChords[idx];
                  const isAct = idx === activeTileIdx && activeTileIdx >= 0;
                  return (
                    <div key={idx} className={`prog-tile-wrap ${isAct ? 'active' : ''}`}>
                      <div className="prog-tile">{entry ? entry.symbol : '—'}</div>
                      <span className="prog-tile-caption">
                        {t('live.stepLabel')} {idx + 1}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>

            <ChordCompositionPanel
              harteOrSymbol={
                committedSymbol === '—'
                  ? 'N'
                  : committedHarte !== 'N'
                    ? committedHarte
                    : committedSymbol
              }
              state={activeState}
              bass={activeBass}
              voicing={latestUpdate?.voicing ?? null}
              tuning={tuning}
              capo={capo}
            />

            {/* Quick Guitar Setup (3 Clean Equal Columns) */}
            <div className="calm-card">
              <div className="conf-row" style={{ marginBottom: 10 }}>
                <span className="micro-label">{t('live.guitarSettingsTitle')}</span>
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
            </div>
          </div>
        </div>
      </div>

      {/* Bottom Balanced Dock: Rosewood Fretboard + Calm Room Sound & Stability Settings */}
      <div className="console-bay">
        <div className="bottom-dock-grid">
          <FretboardSvg
            voicing={latestUpdate?.voicing ?? null}
            chordSymbol={committedSymbol === '—' ? tentativeSymbol : committedSymbol}
            harteLabel={committedHarte}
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

                <div className="settings-inline-row" style={{ marginTop: 8 }}>
                  <span className="control-label">{t('live.vocabModeLabel')}</span>
                  <div
                    className="seg-group"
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
