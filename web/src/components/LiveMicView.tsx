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
  const [recentChords, setRecentChords] = useState<Array<{ symbol: string; harte: string }>>([]);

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
    setRecentChords([]);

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

  const confidencePct = Math.round((latestUpdate?.tentativeConfidence ?? 0) * 100);
  const top2Symbol = latestUpdate?.top2Symbol ?? '—';
  const top2Pct = Math.round((latestUpdate?.top2Confidence ?? 0) * 100);
  const algoLatencyMs = computeAlgorithmicLatencyMs(viterbiLag);
  const activeTileIdx = recentChords.length - 1;
  const activeBass = latestUpdate?.committed?.bass ?? null;
  const activeState = latestUpdate?.committed?.state ?? null;

  return (
    <section className="console-bay" aria-label={t('live.heroTitle')}>
      {micError && (
        <div className="error-banner" role="alert" style={{ marginBottom: 14 }}>
          <span>{micError}</span>
          <button type="button" className="dark-btn" onClick={() => setMicError(null)}>
            {t('common.dismiss')}
          </button>
        </div>
      )}

      <div className="studio-hero-grid">
        {/* Left Column: Analog Vinyl Chord Dial + Transport + LCD + VU/Tuner */}
        <div className="dial-column">
          <ChordDial
            chordSymbol={committedSymbol}
            eyebrow="FRETCRAFT · LIVE"
            subtitle={
              !micActive
                ? TUNING_META[tuning].notes.join('-')
                : `${committedHarte} · L_v=${viterbiLag}`
            }
            active={micActive}
            spinning={Boolean(micActive && committedSymbol !== 'N' && committedSymbol !== '—')}
            symbolTestId="committed-chord-symbol"
            cardTestId="committed-chord-card"
          />

          <div className="transport-console">
            <div className="transport-round-row">
              <button
                type="button"
                className={`brass-round-btn lg ${micActive ? 'danger' : ''}`}
                onClick={micActive ? stopMicPipeline : startMicPipeline}
                disabled={!modelReady && !micActive}
                title={micActive ? t('live.stopMic') : t('live.startMic')}
                data-testid="live-mic-toggle"
              >
                {micActive ? '■' : '●'}
              </button>

              <button
                type="button"
                className={`brass-round-btn ${calibrating ? 'active-glow' : ''}`}
                disabled={!micActive || calibrating || !noiseGate.gateEnabled}
                onClick={handleCalibrateRoomNoise}
                title={calibrating ? t('live.gateCalibrating') : t('live.gateCalibrate')}
                data-testid="calibrate-noise-btn"
              >
                {calibrating ? '…' : '2s'}
              </button>

              <span className="badge badge-blue mono">
                {micActive ? t('live.stopMic') : t('live.startMic')}
              </span>
            </div>

            <div className="lcd-readout mono" data-testid="tentative-chord-card">
              <span>
                {t('live.tentative')}: <strong data-testid="tentative-chord-symbol">{tentativeSymbol}</strong>
              </span>
              <span>
                {t('live.top2Hint')}: <strong>{top2Symbol}</strong> ({top2Pct}%)
              </span>
              <span>
                {algoLatencyMs} {t('common.ms')}
              </span>
            </div>

            <div className="console-bay-compact" style={{ width: '100%' }}>
              <div className="conf-row">
                <span className="micro-label-brass">{t('live.confidence')}</span>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  {latestUpdate?.soloLikely && micActive && (
                    <span className="badge badge-amber">{t('live.soloBadge')}</span>
                  )}
                  <strong className="mono">{confidencePct}%</strong>
                </div>
              </div>
              <div className="conf-bar-bg">
                <div className="conf-bar-fill" style={{ width: `${confidencePct}%` }} />
              </div>
            </div>

            <div style={{ width: '100%', display: 'flex', flexDirection: 'column', gap: 10 }}>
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

        {/* Right Column: 4 Trapezoidal Tiles + Brushed Brass Composition Plate + Console Controls */}
        <div className="controls-column">
          <div className="console-bay-compact">
            <div className="conf-row" style={{ marginBottom: 8 }}>
              <span className="micro-label-brass">{t('live.recentTiles')}</span>
              <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--brass-muted)' }}>
                {TUNING_META[tuning].notes.join('-')} · Capo {capo}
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

          {/* Brushed Brass Plate A: Chord Tone Composition & Per-String Mapping */}
          <ChordCompositionPanel
            harteOrSymbol={committedSymbol === '—' ? 'N' : committedHarte !== 'N' ? committedHarte : committedSymbol}
            state={activeState}
            bass={activeBass}
            voicing={latestUpdate?.voicing ?? null}
            tuning={tuning}
            capo={capo}
          />

          {/* Brushed Brass Plate B: Anti-Noise Stack + Smooth Tracking + Tuning / L_v */}
          <div className="brass-plate" data-testid="noise-gate-panel">
            <span className="rivet rivet-tl" aria-hidden="true" />
            <span className="rivet rivet-tr" aria-hidden="true" />
            <span className="rivet rivet-bl" aria-hidden="true" />
            <span className="rivet rivet-br" aria-hidden="true" />

            <div className="gate-panel-header">
              <span className="micro-label-dark">{t('live.gateTitle')}</span>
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
                  className={`ivory-btn ${noiseGate.preset === 'quiet' ? 'selected' : ''}`}
                  onClick={() => handleSelectPreset('quiet')}
                  data-testid="preset-quiet"
                >
                  {t('live.gatePresetQuiet')}
                </button>
                <button
                  type="button"
                  className={`ivory-btn ${noiseGate.preset === 'normal' ? 'selected' : ''}`}
                  onClick={() => handleSelectPreset('normal')}
                  data-testid="preset-normal"
                >
                  {t('live.gatePresetNormal')}
                </button>
                <button
                  type="button"
                  className={`ivory-btn ${noiseGate.preset === 'noisy' ? 'selected' : ''}`}
                  onClick={() => handleSelectPreset('noisy')}
                  data-testid="preset-noisy"
                >
                  {t('live.gatePresetNoisy')}
                </button>
              </div>

              <span className="mono" style={{ fontSize: '0.74rem', fontWeight: 700, color: '#3F2B11' }}>
                {t('live.gateNoiseFloor')}:{' '}
                {(calibrationResult
                  ? calibrationResult.noiseFloorDb
                  : (latestUpdate?.noiseFloorDb ?? noiseGate.openDb - 10)
                ).toFixed(1)}{' '}
                dBFS · Log-HPS: {(latestUpdate?.harmonicityScore ?? 0).toFixed(2)}
              </span>
            </div>

            <div className="gate-controls-row">
              <div className="control-field">
                <span className="control-label">
                  {t('live.gateThreshold')}: {noiseGate.openDb} dBFS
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
            </div>

            {/* Smooth Tracking Stack (RFC-0007) */}
            <div className="stability-divider" data-testid="stability-panel">
              <div className="gate-panel-header" style={{ marginBottom: 6 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                  <span className="micro-label-dark">{t('live.stabilityTitle')}</span>
                  {micActive && latestUpdate?.transientHoldActive && (
                    <span className="badge badge-dark-solid" data-testid="transient-hold-badge">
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
                    className={`ivory-btn ${stability.preset === 'responsive' ? 'selected' : ''}`}
                    onClick={() => handleSelectStabilityPreset('responsive')}
                    data-testid="stability-responsive"
                  >
                    {t('live.stabilityResponsive')}
                  </button>
                  <button
                    type="button"
                    disabled={!stability.enabled}
                    className={`ivory-btn ${stability.preset === 'balanced' ? 'selected' : ''}`}
                    onClick={() => handleSelectStabilityPreset('balanced')}
                    data-testid="stability-balanced"
                  >
                    {t('live.stabilityBalanced')}
                  </button>
                  <button
                    type="button"
                    disabled={!stability.enabled}
                    className={`ivory-btn ${stability.preset === 'ultra_stable' ? 'selected' : ''}`}
                    onClick={() => handleSelectStabilityPreset('ultra_stable')}
                    data-testid="stability-ultra"
                  >
                    {t('live.stabilityUltra')}
                  </button>
                </div>

                <span className="mono" style={{ fontSize: '0.73rem', fontWeight: 700, color: '#3F2B11' }}>
                  {t('live.stabilitySuppressed')}:{' '}
                  <strong>{latestUpdate?.suppressedFlickerCount ?? 0}</strong>
                </span>
              </div>
            </div>

            <div className="stability-divider">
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
                        className={`ivory-btn ${viterbiLag === lag ? 'selected' : ''}`}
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
          </div>
        </div>
      </div>

      {/* Bottom Recessed Console Dock: Rosewood Fretboard + Worker Telemetry */}
      <div className="console-bay-compact" style={{ marginTop: 16 }}>
        <div className="bottom-dock-grid">
          <FretboardSvg
            voicing={latestUpdate?.voicing ?? null}
            chordSymbol={committedSymbol === '—' ? tentativeSymbol : committedSymbol}
            harteLabel={committedHarte}
            tuning={tuning}
            capo={capo}
          />
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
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
            <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--brass-muted)' }}>
              {t('live.micPermissionHint')}
            </p>
          </div>
        </div>
      </div>
    </section>
  );
};
