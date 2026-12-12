import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useI18n } from '../i18n/I18nContext';
import {
  ALLOWED_VITERBI_LAGS,
  computeAlgorithmicLatencyMs,
  TUNING_META,
} from '../lib/chordMath';
import {
  applyLiveStabilityPreset,
  DEFAULT_LIVE_STABILITY_SETTINGS,
} from '../lib/liveStabilityPresets';
import {
  applyNoiseGatePreset,
  DEFAULT_NOISE_GATE_SETTINGS,
} from '../lib/noiseGatePresets';
import { recordAudioChunkLevel, recordDomChordPaint } from '../lib/telemetry';
import type {
  LiveChordUpdate,
  LiveNoiseGateSettings,
  LiveStabilityPresetId,
  LiveStabilitySettings,
  NoiseGatePresetId,
  OptimizationProfileId,
  RoomCalibrationSummary,
  TuningId,
  ViterbiLag,
} from '../types/fretcraft';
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
  }) => void;
  onUpdateLiveConfig: (params: {
    viterbiLag: ViterbiLag;
    tuning: TuningId;
    capo: number;
    profile: OptimizationProfileId;
    noiseGate: LiveNoiseGateSettings;
    stability: LiveStabilitySettings;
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
  const { t } = useI18n();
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
  const [calibrating, setCalibrating] = useState(false);
  const [vuState, setVuState] = useState({ dbfs: -120, clipped: false });

  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const workletNodeRef = useRef<AudioWorkletNode | null>(null);
  const calTimerRef = useRef<number | null>(null);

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
    setVuState({ dbfs: -120, clipped: false });
    onStopLive();
  }, [onStopLive]);

  useEffect(() => {
    return () => {
      if (mediaStreamRef.current || audioCtxRef.current) {
        stopMicPipeline();
      }
    };
  }, [stopMicPipeline]);

  // Apply adaptive room calibration result when worker finishes 2-second ambient capture
  useEffect(() => {
    if (calibrationResult) {
      setNoiseGate((prev) => ({
        ...prev,
        openDb: calibrationResult.adaptedOpenDb,
        minHarmonicity: calibrationResult.adaptedMinHarmonicity,
      }));
    }
  }, [calibrationResult]);

  // Propagate live tuning / capo / profile / L_v / noise-gate / stability updates smoothly
  useEffect(() => {
    if (micActive) {
      onUpdateLiveConfig({ viterbiLag, tuning, capo, profile, noiseGate, stability });
    }
  }, [micActive, viterbiLag, tuning, capo, profile, noiseGate, stability, onUpdateLiveConfig]);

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

    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error('getUserMedia is unavailable in this browser context.');
      }

      // Locked raw audio contract: AEC/NS/AGC MUST all be false
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
        video: false,
      });
      mediaStreamRef.current = stream;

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

      await ctx.audioWorklet.addModule('/audio/pcm-capture-worklet.js');

      const source = ctx.createMediaStreamSource(stream);
      const worklet = new AudioWorkletNode(ctx, 'fretcraft-pcm-capture', {
        numberOfInputs: 1,
        numberOfOutputs: 1,
        channelCount: 1,
        processorOptions: { chunkSize: 512 },
      });
      workletNodeRef.current = worklet;

      // Silent monitor sink keeps AudioWorklet active without speaker feedback
      const zeroGain = ctx.createGain();
      zeroGain.gain.value = 0;
      source.connect(worklet);
      worklet.connect(zeroGain);
      zeroGain.connect(ctx.destination);

      const sr = ctx.sampleRate === 44100 || ctx.sampleRate === 22050 ? ctx.sampleRate : 48000;
      onStartLive({
        inputSampleRate: sr,
        viterbiLag,
        tuning,
        capo,
        profile,
        noiseGate,
        stability,
      });

      worklet.port.onmessage = (ev: MessageEvent) => {
        const msg = ev.data;
        if (!msg || msg.type !== 'pcm') return;
        const dbfs = Number(msg.dbfs);
        recordAudioChunkLevel(dbfs);
        setVuState({ dbfs, clipped: Boolean(msg.clipped) });
        if (msg.samples instanceof Float32Array) {
          onPushPcm(msg.samples);
        }
      };

      setMicActive(true);
    } catch (err) {
      stopMicPipeline();
      setMicError(err instanceof Error ? err.message : String(err));
    }
  };

  const committedSymbol = latestUpdate?.committed?.symbol ?? (micActive ? 'N' : '—');
  const committedHarte = latestUpdate?.committed?.harte ?? 'N';
  const tentativeSymbol = latestUpdate?.tentativeSymbol ?? (micActive ? 'N' : '—');
  const tentativeHarte = latestUpdate?.tentativeHarte ?? 'N';

  useEffect(() => {
    if (micActive && tentativeSymbol !== '—') {
      recordDomChordPaint('tentative', tentativeSymbol, viterbiLag);
    }
  }, [micActive, tentativeSymbol, viterbiLag]);

  useEffect(() => {
    if (micActive && committedSymbol !== '—') {
      recordDomChordPaint('committed', committedSymbol, viterbiLag);
    }
  }, [micActive, committedSymbol, viterbiLag]);
  const confidencePct = Math.round((latestUpdate?.tentativeConfidence ?? 0) * 100);
  const top2Symbol = latestUpdate?.top2Symbol ?? '—';
  const top2Pct = Math.round((latestUpdate?.top2Confidence ?? 0) * 100);
  const algoLatencyMs = computeAlgorithmicLatencyMs(viterbiLag);

  return (
    <section className="glass-card" aria-label={t('live.heroTitle')}>
      <div className="hero-header">
        <div>
          <h2 className="hero-title">{t('live.heroTitle')}</h2>
          <p className="hero-sub">{t('live.heroSubtitle')}</p>
        </div>

        <button
          type="button"
          className={`clay-btn ${micActive ? 'clay-btn-danger' : 'clay-btn-primary'}`}
          onClick={micActive ? stopMicPipeline : startMicPipeline}
          disabled={!modelReady && !micActive}
          data-testid="live-mic-toggle"
        >
          {micActive ? t('live.stopMic') : t('live.startMic')}
        </button>
      </div>

      {micError && (
        <div className="error-banner" role="alert" style={{ marginBottom: 14 }}>
          <span>{micError}</span>
          <button type="button" className="clay-btn clay-btn-sm" onClick={() => setMicError(null)}>
            {t('common.dismiss')}
          </button>
        </div>
      )}

      <div className="live-grid">
        {/* Left Column: Chords, Confidence, VU, Tuner, Controls */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          {/* Committed vs Tentative Chord Cards */}
          <div className="chord-stage-grid">
            <div className="chord-display-box chord-committed-box" data-testid="committed-chord-card">
              <div className="conf-row" style={{ marginBottom: 0 }}>
                <span className="badge badge-blue">{t('live.committed')}</span>
                <span className="mono" style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                  L_v={viterbiLag} · {algoLatencyMs} {t('common.ms')}
                </span>
              </div>
              <div className="chord-big" data-testid="committed-chord-symbol">
                {committedSymbol === 'N' ? 'N' : committedSymbol}
              </div>
              <div className="chord-harte mono">
                {committedSymbol === 'N' ? t('live.noChord') : committedHarte}
              </div>
            </div>

            <div className="chord-display-box chord-tentative-box" data-testid="tentative-chord-card">
              <div className="conf-row" style={{ marginBottom: 0 }}>
                <span className="badge badge-purple">{t('live.tentative')}</span>
                <span className="mono" style={{ fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                  {t('live.top2Hint')}: <strong>{top2Symbol}</strong> ({top2Pct}%)
                </span>
              </div>
              <div className="chord-medium" data-testid="tentative-chord-symbol">
                {tentativeSymbol}
              </div>
              <div className="chord-harte mono">
                {!micActive
                  ? t('live.waitingSignal')
                  : tentativeSymbol === 'N'
                    ? t('live.noChord')
                    : tentativeHarte}
              </div>
            </div>
          </div>

          {/* Confidence Meter & Solo / Uncertainty Indicator */}
          <div className="glass-card-compact">
            <div className="conf-row">
              <strong>{t('live.confidence')}</strong>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                {latestUpdate?.soloLikely && micActive && (
                  <span className="badge badge-amber">{t('live.soloBadge')}</span>
                )}
                <span className="mono">
                  <strong>{confidencePct}%</strong>
                </span>
              </div>
            </div>
            <div className="conf-bar-bg">
              <div className="conf-bar-fill" style={{ width: `${confidencePct}%` }} />
            </div>
          </div>

          {/* VU Meter + Live Tuner */}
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

          {/* Anti-Noise & Log-HPS Harmonic Gate Panel */}
          <div className="glass-card-compact" data-testid="noise-gate-panel">
            <div className="gate-panel-header">
              <strong>{t('live.gateTitle')}</strong>
              <label className="clay-toggle-label">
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

            <div className="pill-group" style={{ justifyContent: 'space-between' }}>
              <div className="pill-group" role="group" aria-label="Noise gate presets">
                <button
                  type="button"
                  className={`clay-btn clay-btn-sm ${noiseGate.preset === 'quiet' ? 'selected' : ''}`}
                  onClick={() => handleSelectPreset('quiet')}
                  data-testid="preset-quiet"
                >
                  {t('live.gatePresetQuiet')}
                </button>
                <button
                  type="button"
                  className={`clay-btn clay-btn-sm ${noiseGate.preset === 'normal' ? 'selected' : ''}`}
                  onClick={() => handleSelectPreset('normal')}
                  data-testid="preset-normal"
                >
                  {t('live.gatePresetNormal')}
                </button>
                <button
                  type="button"
                  className={`clay-btn clay-btn-sm ${noiseGate.preset === 'noisy' ? 'selected' : ''}`}
                  onClick={() => handleSelectPreset('noisy')}
                  data-testid="preset-noisy"
                >
                  {t('live.gatePresetNoisy')}
                </button>
              </div>

              <button
                type="button"
                className="clay-btn clay-btn-sm"
                disabled={!micActive || calibrating || !noiseGate.gateEnabled}
                onClick={handleCalibrateRoomNoise}
                data-testid="calibrate-noise-btn"
              >
                {calibrating ? t('live.gateCalibrating') : t('live.gateCalibrate')}
              </button>
            </div>

            <div className="gate-controls-row">
              <div className="control-field">
                <span className="control-label">
                  {t('live.gateThreshold')}:{' '}
                  <span className="mono">{noiseGate.openDb} dBFS</span>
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
                  className="clay-range"
                  data-testid="gate-threshold-slider"
                />
              </div>

              <label className="clay-toggle-label">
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

              <div className="mono" style={{ fontSize: '0.76rem', color: 'var(--text-secondary)' }}>
                {t('live.gateNoiseFloor')}:{' '}
                <strong>
                  {calibrationResult
                    ? `${calibrationResult.noiseFloorDb.toFixed(1)}`
                    : (latestUpdate?.noiseFloorDb ?? noiseGate.openDb - 10).toFixed(1)}{' '}
                  dBFS
                </strong>
                {' · '}
                Log-HPS:{' '}
                <strong>{(latestUpdate?.harmonicityScore ?? 0).toFixed(2)}</strong>
              </div>
            </div>

            {/* RFC-0007 Smooth Live Chord Tracking Stack */}
            <div className="stability-divider" data-testid="stability-panel">
              <div className="gate-panel-header" style={{ marginBottom: 8 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <strong>{t('live.stabilityTitle')}</strong>
                  {micActive && latestUpdate?.transientHoldActive && (
                    <span className="badge badge-amber" data-testid="transient-hold-badge">
                      {t('live.stabilityHoldActive')}
                    </span>
                  )}
                </div>
                <label className="clay-toggle-label">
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

              <div className="pill-group" style={{ justifyContent: 'space-between' }}>
                <div className="pill-group" role="group" aria-label={t('live.stabilityTitle')}>
                  <button
                    type="button"
                    disabled={!stability.enabled}
                    className={`clay-btn clay-btn-sm ${stability.preset === 'responsive' ? 'selected' : ''}`}
                    onClick={() => handleSelectStabilityPreset('responsive')}
                    data-testid="stability-responsive"
                  >
                    {t('live.stabilityResponsive')}
                  </button>
                  <button
                    type="button"
                    disabled={!stability.enabled}
                    className={`clay-btn clay-btn-sm ${stability.preset === 'balanced' ? 'selected' : ''}`}
                    onClick={() => handleSelectStabilityPreset('balanced')}
                    data-testid="stability-balanced"
                  >
                    {t('live.stabilityBalanced')}
                  </button>
                  <button
                    type="button"
                    disabled={!stability.enabled}
                    className={`clay-btn clay-btn-sm ${stability.preset === 'ultra_stable' ? 'selected' : ''}`}
                    onClick={() => handleSelectStabilityPreset('ultra_stable')}
                    data-testid="stability-ultra"
                  >
                    {t('live.stabilityUltra')}
                  </button>
                </div>

                <span className="mono" style={{ fontSize: '0.76rem', color: 'var(--text-secondary)' }}>
                  {t('live.stabilitySuppressed')}:{' '}
                  <strong>{latestUpdate?.suppressedFlickerCount ?? 0}</strong>
                </span>
              </div>
            </div>
          </div>

          {/* Live Controls: L_v, Tuning, Capo, DP Profile */}
          <div className="glass-card-compact">
            <div className="controls-grid" style={{ marginTop: 0 }}>
              <div className="control-field">
                <span className="control-label">
                  {t('live.lagLabel')} ({algoLatencyMs} {t('common.ms')})
                </span>
                <div className="pill-group" role="group" aria-label={t('live.lagLabel')}>
                  {ALLOWED_VITERBI_LAGS.map((lag) => (
                    <button
                      key={lag}
                      type="button"
                      className={`clay-btn clay-btn-sm ${viterbiLag === lag ? 'selected' : ''}`}
                      onClick={() => onChangeViterbiLag(lag)}
                      data-testid={`lag-btn-${lag}`}
                    >
                      {lag}
                    </button>
                  ))}
                </div>
              </div>

              <div className="control-field">
                <label className="control-label" htmlFor="live-tuning-select">
                  {t('live.tuningLabel')}
                </label>
                <select
                  id="live-tuning-select"
                  className="clay-select"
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
                  className="clay-select"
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
                  className="clay-select"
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

          {/* Real-Time Worker Telemetry Strip */}
          <div className="telemetry-strip mono" data-testid="live-telemetry-strip">
            <span>
              <strong>{t('live.telemetryTitle')}:</strong>
            </span>
            <span>RTF: {(latestUpdate?.rtf ?? 0).toFixed(3)}x</span>
            <span>DSP: {(latestUpdate?.dspMs ?? 0).toFixed(2)} ms</span>
            <span>ONNX: {(latestUpdate?.inferMs ?? 0).toFixed(2)} ms</span>
            <span>Queue: {latestUpdate?.queueDepth ?? 0}</span>
            <span>Algo Latency: {algoLatencyMs} ms</span>
          </div>

          {!micActive && (
            <p style={{ margin: 0, fontSize: '0.8rem', color: 'var(--text-muted)' }}>
              {t('live.micPermissionHint')}
            </p>
          )}
        </div>

        {/* Right Column: Real-Time Ergonomic Fretboard SVG */}
        <div className="glass-card-compact">
          <FretboardSvg
            voicing={latestUpdate?.voicing ?? null}
            chordSymbol={committedSymbol === '—' ? tentativeSymbol : committedSymbol}
            tuning={tuning}
            capo={capo}
          />
        </div>
      </div>
    </section>
  );
};
