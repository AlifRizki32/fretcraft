import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useI18n } from '../i18n/I18nContext';
import { decodeAudioFileInBrowser } from '../lib/audioDecode';
import { DEFAULT_MODEL_GENERATION, resolveModelPinForMode } from '../lib/cdnPins';
import { TUNING_META } from '../lib/chordMath';
import { analyzeChordComposition } from '../lib/chordTheory';
import {
  buildJsonExport,
  buildLabExport,
  buildTxtChordChartExport,
  downloadTextBlob,
  sanitizeBaseFilename,
} from '../lib/exporters';
import { STUDIO_VOCAB_MODES } from '../lib/studioDecodeState';
import type { FretCraftUserPrefs } from '../lib/userPrefs';
import type {
  LoadedModelStatus,
  OptimizationProfileId,
  StudioAnalysisResult,
  StudioVocabModeId,
  TuningId,
} from '../types/fretcraft';
import { AdvancedSettingsDrawer } from './AdvancedSettingsDrawer';
import { ChordCompositionPanel } from './ChordCompositionPanel';
import { ChordDial } from './ChordDial';
import { FretboardSvg } from './FretboardSvg';
import { ModelManagerBar } from './ModelManagerBar';
import { WaveformTimeline } from './WaveformTimeline';

export interface StudioSessionState {
  audioUrl: string | null;
  waveformPeaks: Float32Array;
  durationSec: number;
  currentTimeSec: number;
  playbackSpeed: number;
  loopA: number | null;
  loopB: number | null;
  selectedSegIdx: number | null;
  decodeErr: string | null;
}

interface FileStudioViewProps {
  modelStatus: LoadedModelStatus;
  studioReady: boolean;
  studioResult: StudioAnalysisResult | null;
  studioProgress: { stage: 'dsp' | 'inference' | 'hsmm' | 'voicing'; percent: number } | null;
  studioError: string | null;
  studioSession: StudioSessionState;
  onUpdateStudioSession: (patch: Partial<StudioSessionState>) => void;
  onReplaceStudioAudioUrl: (nextUrl: string | null) => void;
  userPrefs: FretCraftUserPrefs;
  onUpdateUserPrefs: (patch: Partial<FretCraftUserPrefs>) => void;
  advancedOpen: boolean;
  onToggleAdvanced: () => void;
  onCloseAdvanced: () => void;
  onRetryModel: () => void;
  onClearCache: () => void;
  onAnalyzeAudio: (params: {
    fileName: string;
    samples: Float32Array;
    sampleRate: number;
    tuning: TuningId;
    profile: OptimizationProfileId;
    capo: number | 'auto';
    vocabMode: StudioVocabModeId;
  }) => void;
  onRedecode: (params: {
    vocabMode: StudioVocabModeId;
    tuning: TuningId;
    profile: OptimizationProfileId;
    capo: number | 'auto';
  }) => void;
  onRevoice: (params: {
    segments: Array<{ state: number; bass: number | null }>;
    tuning: TuningId;
    profile: OptimizationProfileId;
    capo: number | 'auto';
  }) => void;
  onDismissError: () => void;
}

const SPEED_OPTIONS = [0.5, 0.75, 1.0, 1.25] as const;

function formatClock(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  const ds = Math.floor((sec - Math.floor(sec)) * 10);
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${ds}`;
}

export const FileStudioView: React.FC<FileStudioViewProps> = ({
  modelStatus,
  studioReady,
  studioResult,
  studioProgress,
  studioError,
  studioSession,
  onUpdateStudioSession,
  onReplaceStudioAudioUrl,
  userPrefs,
  onUpdateUserPrefs,
  advancedOpen,
  onToggleAdvanced,
  onCloseAdvanced,
  onRetryModel,
  onClearCache,
  onAnalyzeAudio,
  onRedecode,
  onRevoice,
  onDismissError,
}) => {
  const { locale, t } = useI18n();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  const [dragging, setDragging] = useState(false);
  const [isPlaying, setIsPlaying] = useState(false);

  const {
    audioUrl,
    waveformPeaks,
    durationSec,
    currentTimeSec,
    playbackSpeed,
    loopA,
    loopB,
    selectedSegIdx,
    decodeErr,
  } = studioSession;

  const tuning = userPrefs.tuning;
  const profile = userPrefs.profile;
  const capoChoice = userPrefs.studioCapoChoice;
  const vocabMode = userPrefs.studioVocabMode;
  const labelMode = userPrefs.labelMode;

  // Restore exact playback cursor when returning from Live Mic / Credits tab (`S3`)
  useEffect(() => {
    const el = audioRef.current;
    if (!el || !audioUrl) return;
    if (Math.abs(el.currentTime - currentTimeSec) > 0.25 && Number.isFinite(currentTimeSec)) {
      try {
        el.currentTime = currentTimeSec;
      } catch {
        // Metadata may still be loading; onLoadedMetadata handles it
      }
    }
    // Only run on audioUrl mount/change
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [audioUrl]);

  // If shared tuning/profile changed on Live Mic while a song was loaded, sync voicings cleanly
  useEffect(() => {
    if (
      studioResult &&
      studioResult.segments.length > 0 &&
      (studioResult.tuning !== tuning || studioResult.profile !== profile)
    ) {
      onRevoice({
        segments: studioResult.segments.map((s) => ({ state: s.state, bass: s.bass })),
        tuning,
        profile,
        capo: capoChoice,
      });
    }
  }, [studioResult, tuning, profile, capoChoice, onRevoice]);

  useEffect(() => {
    const el = audioRef.current;
    if (!el) return;
    el.playbackRate = playbackSpeed;
    const pitchEl = el as HTMLAudioElement & {
      preservesPitch?: boolean;
      webkitPreservesPitch?: boolean;
    };
    if ('preservesPitch' in pitchEl) pitchEl.preservesPitch = true;
    if ('webkitPreservesPitch' in pitchEl) pitchEl.webkitPreservesPitch = true;
  }, [playbackSpeed, audioUrl]);

  useEffect(() => {
    const el = audioRef.current;
    if (!el) return;
    let rafId = 0;

    const tick = () => {
      const now = el.currentTime;
      if (loopA !== null && loopB !== null && loopB > loopA && now >= loopB) {
        el.currentTime = loopA;
        onUpdateStudioSession({ currentTimeSec: loopA });
      } else {
        onUpdateStudioSession({ currentTimeSec: now });
      }
      if (!el.paused) {
        rafId = requestAnimationFrame(tick);
      }
    };

    const onPlay = () => {
      setIsPlaying(true);
      rafId = requestAnimationFrame(tick);
    };
    const onPause = () => {
      setIsPlaying(false);
      cancelAnimationFrame(rafId);
      onUpdateStudioSession({ currentTimeSec: el.currentTime });
    };
    const onEnded = () => {
      if (loopA !== null && loopB !== null && loopB > loopA) {
        el.currentTime = loopA;
        void el.play();
      } else {
        setIsPlaying(false);
      }
    };

    el.addEventListener('play', onPlay);
    el.addEventListener('pause', onPause);
    el.addEventListener('ended', onEnded);
    return () => {
      cancelAnimationFrame(rafId);
      el.removeEventListener('play', onPlay);
      el.removeEventListener('pause', onPause);
      el.removeEventListener('ended', onEnded);
    };
  }, [audioUrl, loopA, loopB, onUpdateStudioSession]);

  const handleFile = async (file: File) => {
    if (!studioReady) return;
    onDismissError();
    setIsPlaying(false);
    onUpdateStudioSession({
      decodeErr: null,
      loopA: null,
      loopB: null,
      selectedSegIdx: null,
      currentTimeSec: 0,
    });

    const nextUrl = URL.createObjectURL(file);
    onReplaceStudioAudioUrl(nextUrl);

    try {
      const decoded = await decodeAudioFileInBrowser(file);
      onUpdateStudioSession({
        waveformPeaks: decoded.waveformPeaks,
        durationSec: decoded.durationSec,
      });
      onAnalyzeAudio({
        fileName: file.name,
        samples: decoded.monoSamples,
        sampleRate: decoded.sampleRate,
        tuning,
        profile,
        capo: capoChoice,
        vocabMode,
      });
    } catch (err) {
      onUpdateStudioSession({
        decodeErr: err instanceof Error ? err.message : String(err),
      });
    }
  };

  const handleSelectVocabMode = (nextVocab: StudioVocabModeId) => {
    if (nextVocab === vocabMode) return;
    onUpdateUserPrefs({ studioVocabMode: nextVocab });
    onUpdateStudioSession({ selectedSegIdx: null });
    if (studioResult) {
      onRedecode({
        vocabMode: nextVocab,
        tuning,
        profile,
        capo: capoChoice,
      });
    }
  };

  const triggerRevoice = (
    nextTuning: TuningId,
    nextProfile: OptimizationProfileId,
    nextCapo: number | 'auto'
  ) => {
    onUpdateUserPrefs({
      tuning: nextTuning,
      profile: nextProfile,
      studioCapoChoice: nextCapo,
    });
    if (studioResult && studioResult.segments.length > 0) {
      onRevoice({
        segments: studioResult.segments.map((s) => ({ state: s.state, bass: s.bass })),
        tuning: nextTuning,
        profile: nextProfile,
        capo: nextCapo,
      });
    }
  };

  const seekTo = (sec: number) => {
    const clamped = Math.max(0, Math.min(durationSec, sec));
    onUpdateStudioSession({ currentTimeSec: clamped });
    if (audioRef.current) {
      audioRef.current.currentTime = clamped;
    }
  };

  const togglePlay = () => {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) {
      if (loopA !== null && loopB !== null && (el.currentTime < loopA || el.currentTime >= loopB)) {
        el.currentTime = loopA;
      }
      void el.play();
    } else {
      el.pause();
    }
  };

  const activeSegment = useMemo(() => {
    if (!studioResult || studioResult.segments.length === 0) return null;
    if (isPlaying) {
      const found = studioResult.segments.find(
        (seg) => currentTimeSec >= seg.startSec && currentTimeSec < seg.endSec
      );
      if (found) return found;
    }
    if (selectedSegIdx !== null && studioResult.segments[selectedSegIdx]) {
      return studioResult.segments[selectedSegIdx];
    }
    const atCursor = studioResult.segments.find(
      (seg) => currentTimeSec >= seg.startSec && currentTimeSec < seg.endSec
    );
    if (atCursor && atCursor.symbol !== 'N') {
      return atCursor;
    }
    return studioResult.segments.find((s) => s.symbol !== 'N') ?? studioResult.segments[0];
  }, [studioResult, isPlaying, currentTimeSec, selectedSegIdx]);

  const dialSubtitle = useMemo(() => {
    if (!activeSegment || activeSegment.symbol === 'N') return t('live.noChord');
    const comp = analyzeChordComposition(
      activeSegment.harte,
      activeSegment.state,
      activeSegment.bass
    );
    const quality = locale === 'id' ? comp.qualityNameId : comp.qualityNameEn;
    const capoSuffix =
      studioResult && studioResult.activeCapo > 0
        ? ` · Capo\u00A0${studioResult.activeCapo}`
        : '';
    return `${quality}${capoSuffix}`;
  }, [activeSegment, studioResult, locale, t]);

  const tileSegments = useMemo(() => {
    if (!studioResult) return [];
    const musical = studioResult.segments.filter((s) => s.symbol !== 'N');
    const source = musical.length > 0 ? musical : studioResult.segments;
    if (source.length <= 4) return source;
    const pos = activeSegment ? source.findIndex((s) => s.index === activeSegment.index) : 0;
    const start = Math.max(0, Math.min(source.length - 4, pos >= 0 ? pos - 1 : 0));
    return source.slice(start, start + 4);
  }, [studioResult, activeSegment]);

  const resolvedStudioPin = resolveModelPinForMode(
    'studio',
    modelStatus.generation ?? DEFAULT_MODEL_GENERATION,
    modelStatus.track,
    modelStatus.precision
  );
  const studioVariant = modelStatus.studioVariant ?? resolvedStudioPin.variant;
  const studioLookahead = modelStatus.studioLookahead ?? resolvedStudioPin.lookahead;

  const exportMeta = {
    track: modelStatus.track,
    precision: modelStatus.precision,
    commitSha: modelStatus.studioCommitSha ?? modelStatus.commitSha,
    license: modelStatus.license,
    variant: studioVariant,
    lookahead: studioLookahead,
  };

  const handleExport = (kind: 'lab' | 'json' | 'txt') => {
    if (!studioResult) return;
    const base = sanitizeBaseFilename(studioResult.fileName);
    if (kind === 'lab') {
      downloadTextBlob(buildLabExport(studioResult), `${base}.lab`, 'text/plain;charset=utf-8');
    } else if (kind === 'json') {
      downloadTextBlob(
        buildJsonExport(studioResult, exportMeta),
        `${base}_fretcraft.json`,
        'application/json;charset=utf-8'
      );
    } else {
      downloadTextBlob(
        buildTxtChordChartExport(studioResult, exportMeta),
        `${base}_chords.txt`,
        'text/plain;charset=utf-8'
      );
    }
  };

  const stageLabel = (() => {
    if (!studioProgress) return '';
    switch (studioProgress.stage) {
      case 'dsp':
        return t('studio.stageDsp');
      case 'inference':
        return t('studio.stageInference');
      case 'hsmm':
        return t('studio.stageHsmm');
      case 'voicing':
        return t('studio.stageVoicing');
    }
  })();

  // S3: Invert Auto-Capo bars into Ease / Comfort bars (taller bar = lower biomechanical cost = easier!)
  const capoStats = studioResult?.autoCapo.capoObjectives ?? [];
  const minCapoObj = capoStats.length > 0 ? Math.min(...capoStats.map((c) => c.objective)) : 0;
  const maxCapoObj = capoStats.length > 0 ? Math.max(...capoStats.map((c) => c.objective)) : 1;
  const capoSpan = maxCapoObj - minCapoObj;

  const canSetLoopB = currentTimeSec > (loopA ?? 0) + 0.1;
  const uploadDisabled = !studioReady || Boolean(studioProgress);
  const isQuietFile =
    typeof studioResult?.inputActiveRmsDb === 'number' && studioResult.inputActiveRmsDb < -48.0;

  const modelAndExportsSection = (
    <div className="settings-group">
      <ModelManagerBar
        status={modelStatus}
        onRetry={onRetryModel}
        onClearCache={onClearCache}
      />
      {studioResult && (
        <div className="settings-divider">
          <div className="conf-row" style={{ marginBottom: 0, flexWrap: 'wrap' }}>
            <span className="micro-label">{t('studio.exportTitle')} (MIREX / JSON)</span>
            <div className="pill-group">
              <button
                type="button"
                className="dark-btn"
                data-testid="studio-export-lab"
                onClick={() => handleExport('lab')}
              >
                {t('studio.exportLab')}
              </button>
              <button
                type="button"
                className="dark-btn"
                data-testid="studio-export-json"
                onClick={() => handleExport('json')}
              >
                {t('studio.exportJson')}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );

  const diagnosticsSection = studioResult ? (
    <div className="settings-group">
      {isQuietFile && (
        <div className="notice-box" role="status" data-testid="studio-quiet-file-warning">
          {t('studio.quietFileWarn')}
        </div>
      )}
      <div className="telemetry-strip mono">
        <span>
          {t('studio.modelSlotLabel')}: {studioVariant} (L_a={studioLookahead})
        </span>
        <span>RTF: {studioResult.timings.rtf.toFixed(3)}x</span>
        <span>Total: {(studioResult.timings.totalMs / 1000).toFixed(2)}s</span>
        <span>
          Detune: {studioResult.meanTuningCents >= 0 ? '+' : ''}
          {studioResult.meanTuningCents.toFixed(1)}¢
        </span>
        <span>Voicing Cost: {studioResult.totalVoicingCost.toFixed(2)}</span>
        {typeof studioResult.inputActiveRmsDb === 'number' && (
          <span>
            {t('studio.inputLevelLabel')}: {studioResult.inputActiveRmsDb.toFixed(1)} dBFS
          </span>
        )}
        {typeof studioResult.inputAppliedGainDb === 'number' && (
          <span>
            {t('studio.normGainLabel')}: {studioResult.inputAppliedGainDb >= 0 ? '+' : ''}
            {studioResult.inputAppliedGainDb.toFixed(1)} dB
          </span>
        )}
      </div>
    </div>
  ) : undefined;

  return (
    <section className="studio-stage" aria-label={t('studio.heroTitle')}>
      {audioUrl && (
        <audio
          ref={audioRef}
          src={audioUrl}
          preload="auto"
          onLoadedMetadata={(e) => {
            if (currentTimeSec > 0 && Math.abs(e.currentTarget.currentTime - currentTimeSec) > 0.25) {
              e.currentTarget.currentTime = currentTimeSec;
            }
          }}
        />
      )}

      {/* Clean Minimalist Song Upload Dropzone (Zero engineering/L_a/07C badges) */}
      <div
        role="button"
        tabIndex={uploadDisabled ? -1 : 0}
        aria-disabled={uploadDisabled}
        aria-label={t('studio.chooseFile')}
        className={`dropzone ${dragging ? 'dragging' : ''} ${studioResult ? 'compact' : ''}`}
        onDragOver={(e) => {
          e.preventDefault();
          if (!uploadDisabled) setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          if (uploadDisabled) return;
          const f = e.dataTransfer.files?.[0];
          if (f) void handleFile(f);
        }}
        onClick={() => {
          if (!uploadDisabled) fileInputRef.current?.click();
        }}
        onKeyDown={(e) => {
          if (!uploadDisabled && (e.key === 'Enter' || e.key === ' ')) {
            e.preventDefault();
            fileInputRef.current?.click();
          }
        }}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".wav,.mp3,.ogg,.m4a,audio/*"
          data-testid="studio-file-input"
          style={{ display: 'none' }}
          disabled={uploadDisabled}
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void handleFile(f);
            e.target.value = '';
          }}
        />
        <div>
          <p
            style={{
              margin: '0 0 3px',
              fontWeight: 700,
              fontSize: studioResult ? '0.92rem' : '1rem',
              color: 'var(--ivory)',
            }}
          >
            {studioResult ? studioResult.fileName : t('studio.dropTitle')}
          </p>
          <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--ivory-muted)' }}>
            {!studioReady && !modelStatus.error
              ? t('studio.loadingModelHint')
              : t('studio.dropFormats')}
          </p>
        </div>

        <div
          className="pill-group"
          style={studioResult ? undefined : { justifyContent: 'center', marginTop: 14 }}
          onClick={(e) => e.stopPropagation()}
        >
          <button
            type="button"
            className="brass-cta-btn"
            disabled={uploadDisabled}
            onClick={() => fileInputRef.current?.click()}
          >
            {t('studio.chooseFile')}
          </button>
        </div>
      </div>

      {studioProgress && (
        <div className="calm-card">
          <div className="conf-row">
            <span style={{ color: 'var(--ivory)' }}>{stageLabel}</span>
            <span className="mono" style={{ color: 'var(--brass-light)' }}>
              {studioProgress.percent}%
            </span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${studioProgress.percent}%` }} />
          </div>
        </div>
      )}

      {(decodeErr || studioError) && (
        <div className="error-banner" role="alert">
          <span>{decodeErr || studioError}</span>
          <button
            type="button"
            className="dark-btn"
            onClick={() => {
              onUpdateStudioSession({ decodeErr: null });
              onDismissError();
            }}
          >
            {t('common.dismiss')}
          </button>
        </div>
      )}

      {/* Main Minimalist File Studio Stage */}
      {studioResult && (
        <>
          <div className="console-bay">
            <div className="studio-hero-grid">
              {/* Left Column: Vinyl Chord Dial + Clear Playback & Loop Controls */}
              <div className="dial-column">
                <ChordDial
                  chordSymbol={activeSegment ? activeSegment.symbol : '—'}
                  eyebrow="FILE STUDIO"
                  subtitle={dialSubtitle}
                  active={Boolean(activeSegment && activeSegment.symbol !== 'N')}
                  spinning={isPlaying}
                />

                <div className="transport-console">
                  <div className="primary-action-row">
                    <button
                      type="button"
                      className="brass-cta-btn"
                      onClick={togglePlay}
                    >
                      <span aria-hidden="true">{isPlaying ? '❚❚' : '▶'}</span>
                      <span>{isPlaying ? t('studio.pause') : t('studio.play')}</span>
                    </button>

                    <div className="seg-group" role="group" aria-label={t('studio.speed')}>
                      {SPEED_OPTIONS.map((spd) => (
                        <button
                          key={spd}
                          type="button"
                          className={`seg-btn compact ${playbackSpeed === spd ? 'selected' : ''}`}
                          onClick={() => onUpdateStudioSession({ playbackSpeed: spd })}
                          data-testid={`studio-speed-${spd}`}
                        >
                          {spd}x
                        </button>
                      ))}
                    </div>
                  </div>

                  <div className="primary-action-row">
                    <button
                      type="button"
                      className={`dark-btn ${loopA !== null ? 'selected' : ''}`}
                      data-testid="studio-set-a"
                      onClick={() => {
                        onUpdateStudioSession({
                          loopA: currentTimeSec,
                          ...(loopB !== null && loopB <= currentTimeSec ? { loopB: null } : {}),
                        });
                      }}
                    >
                      {t('studio.setA')}
                      {loopA !== null ? ` (${formatClock(loopA)})` : ''}
                    </button>
                    <button
                      type="button"
                      className={`dark-btn ${loopB !== null ? 'selected' : ''}`}
                      data-testid="studio-set-b"
                      disabled={!canSetLoopB}
                      onClick={() => {
                        const startA = loopA ?? 0;
                        if (currentTimeSec > startA + 0.1) {
                          onUpdateStudioSession({ loopA: startA, loopB: currentTimeSec });
                        }
                      }}
                    >
                      {t('studio.setB')}
                      {loopB !== null ? ` (${formatClock(loopB)})` : ''}
                    </button>
                    {(loopA !== null || loopB !== null) && (
                      <button
                        type="button"
                        className="dark-btn"
                        onClick={() => onUpdateStudioSession({ loopA: null, loopB: null })}
                      >
                        {t('studio.clearLoop')}
                      </button>
                    )}
                  </div>

                  <div className="quiet-readout">
                    <div className="quiet-readout-row mono">
                      <span>
                        {formatClock(currentTimeSec)} / {formatClock(durationSec)}
                      </span>
                      <span style={{ color: 'var(--brass-light)' }}>
                        {studioResult.activeCapo > 0
                          ? `Capo ${studioResult.activeCapo}`
                          : t('common.capoNone')}
                      </span>
                    </div>
                  </div>
                </div>
              </div>

              {/* Right Column: Progression Flow + Chord Notes + Tuning & Smart Capo */}
              <div className="controls-column">
                <div className="calm-card">
                  <div className="conf-row" style={{ marginBottom: 10, flexWrap: 'wrap' }}>
                    <span className="micro-label">{t('studio.tileWindow')}</span>
                    <span
                      className="mono"
                      style={{ fontSize: '0.73rem', color: 'var(--ivory-muted)', whiteSpace: 'nowrap' }}
                    >
                      {TUNING_META[studioResult.tuning].notes.join('-')}
                    </span>
                  </div>
                  <div className="prog-tiles-grid">
                    {[0, 1, 2, 3].map((idx) => {
                      const seg = tileSegments[idx];
                      const isAct = Boolean(seg && activeSegment && seg.index === activeSegment.index);
                      return (
                        <button
                          key={idx}
                          type="button"
                          disabled={!seg}
                          className={`prog-tile-wrap ${isAct ? 'active' : ''}`}
                          onClick={() => {
                            if (!seg) return;
                            onUpdateStudioSession({ selectedSegIdx: seg.index });
                            seekTo(seg.startSec);
                          }}
                        >
                          <div className="prog-tile">{seg ? seg.symbol : '—'}</div>
                          <span className="prog-tile-caption">
                            {seg ? formatClock(seg.startSec) : `${t('live.stepLabel')} ${idx + 1}`}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <ChordCompositionPanel
                  harteOrSymbol={activeSegment?.harte ?? 'N'}
                  state={activeSegment?.state ?? null}
                  bass={activeSegment?.bass ?? null}
                  voicing={activeSegment?.voicing ?? null}
                  tuning={studioResult.tuning}
                  capo={studioResult.activeCapo}
                />

                {/* Calm Dark Tuning & Smart Capo Card */}
                <div className="calm-card">
                  <div className="mode-switch-stack">
                    <div className="mode-switch-row">
                      <span className="control-label">{t('studio.vocabLabel')}</span>
                      <div
                        className="seg-group vocab-seg-group"
                        role="group"
                        aria-label={t('studio.vocabLabel')}
                        data-testid="studio-vocab-selector"
                      >
                        {STUDIO_VOCAB_MODES.map((vm) => (
                          <button
                            key={vm}
                            type="button"
                            className={`seg-btn ${vocabMode === vm ? 'selected' : ''}`}
                            onClick={() => handleSelectVocabMode(vm)}
                            data-testid={`studio-vocab-${vm}`}
                          >
                            {vm === 'simple'
                              ? t('studio.vocabSimple')
                              : vm === 'standard'
                                ? t('studio.vocabStandard')
                                : t('studio.vocabPro')}
                          </button>
                        ))}
                      </div>
                    </div>
                    <p className="vocab-mode-hint" data-testid="studio-vocab-hint">
                      {vocabMode === 'simple'
                        ? t('studio.vocabSimpleHint')
                        : vocabMode === 'standard'
                          ? t('studio.vocabStandardHint')
                          : t('studio.vocabProHint')}
                    </p>
                  </div>

                  <div className="controls-grid-2">
                    <div className="control-field">
                      <label className="control-label" htmlFor="studio-tuning-select">
                        {t('studio.tuningLabel')}
                      </label>
                      <select
                        id="studio-tuning-select"
                        className="studio-select"
                        value={tuning}
                        onChange={(e) =>
                          triggerRevoice(e.target.value as TuningId, profile, capoChoice)
                        }
                      >
                        {(Object.keys(TUNING_META) as TuningId[]).map((tid) => (
                          <option key={tid} value={tid}>
                            {TUNING_META[tid].label}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div className="control-field">
                      <label className="control-label" htmlFor="studio-profile-select">
                        {t('studio.profileLabel')}
                      </label>
                      <select
                        id="studio-profile-select"
                        className="studio-select"
                        value={profile}
                        onChange={(e) =>
                          triggerRevoice(tuning, e.target.value as OptimizationProfileId, capoChoice)
                        }
                      >
                        <option value="beginner">{t('studio.profileBeginner')}</option>
                        <option value="intermediate_advanced">{t('studio.profileAdvanced')}</option>
                      </select>
                    </div>
                  </div>

                  <div className="settings-divider">
                    <div className="conf-row" style={{ flexWrap: 'wrap' }}>
                      <span className="micro-label">{t('studio.autoCapoTitle')}</span>
                      <div className="pill-group">
                        <span className="badge badge-teal">
                          {t('studio.autoCapoBest')}: {t('common.fret')}{' '}
                          {studioResult.autoCapo.bestCapo}
                        </span>
                        <button
                          type="button"
                          className={`dark-btn ${capoChoice === 'auto' ? 'selected' : ''}`}
                          data-testid="studio-autocapo-apply"
                          onClick={() => triggerRevoice(tuning, profile, 'auto')}
                        >
                          {t('studio.autoCapoApply')}
                        </button>
                      </div>
                    </div>
                    <p
                      style={{
                        margin: '0 0 10px',
                        fontSize: '0.74rem',
                        color: 'var(--ivory-muted)',
                      }}
                    >
                      {t('studio.capoCostHint')}
                    </p>

                    <div className="capo-grid">
                      {capoStats.map((entry) => {
                        const easePct =
                          capoSpan <= 1e-6
                            ? 100
                            : Math.max(
                                20,
                                Math.min(
                                  100,
                                  Math.round(20 + ((maxCapoObj - entry.objective) / capoSpan) * 80)
                                )
                              );
                        const isBest = entry.capo === studioResult.autoCapo.bestCapo;
                        const isActive = entry.capo === studioResult.activeCapo;
                        return (
                          <button
                            key={entry.capo}
                            type="button"
                            className={`capo-col ${isActive ? 'active' : ''} ${isBest ? 'best' : ''}`}
                            onClick={() => triggerRevoice(tuning, profile, entry.capo)}
                          >
                            <span className="mono" style={{ fontSize: '0.72rem', fontWeight: 700 }}>
                              C{entry.capo}
                            </span>
                            <div className="capo-bar-track">
                              <div className="capo-bar-fill" style={{ height: `${easePct}%` }} />
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Bottom Dock: Rosewood Fretboard + Timeline + Chord List + Primary Text Export */}
          <div className="console-bay">
            <div className="bottom-dock-grid">
              <FretboardSvg
                voicing={activeSegment?.voicing ?? null}
                chordSymbol={activeSegment?.symbol ?? 'N'}
                harteLabel={activeSegment?.harte}
                tuning={studioResult.tuning}
                capo={studioResult.activeCapo}
                labelMode={labelMode}
                onChangeLabelMode={(next) => onUpdateUserPrefs({ labelMode: next })}
              />

              <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                <div>
                  <div className="conf-row">
                    <span className="micro-label">{t('studio.waveformTitle')}</span>
                    <span className="mono" style={{ fontSize: '0.74rem', color: 'var(--ivory-muted)' }}>
                      {formatClock(currentTimeSec)} / {formatClock(durationSec)}
                    </span>
                  </div>
                  <WaveformTimeline
                    peaks={waveformPeaks}
                    durationSec={durationSec}
                    currentTimeSec={currentTimeSec}
                    segments={studioResult.segments}
                    loopA={loopA}
                    loopB={loopB}
                    onSeek={seekTo}
                  />
                </div>

                <div>
                  <div className="conf-row">
                    <span className="micro-label">
                      {t('studio.segmentsTitle')} ({studioResult.segments.length})
                    </span>
                  </div>
                  <div className="segment-strip">
                    {studioResult.segments.map((seg) => {
                      const isAct = activeSegment?.index === seg.index;
                      return (
                        <button
                          key={seg.index}
                          type="button"
                          className={`segment-chip ${isAct ? 'active' : ''}`}
                          onClick={() => {
                            onUpdateStudioSession({ selectedSegIdx: seg.index });
                            seekTo(seg.startSec);
                          }}
                        >
                          <span className="segment-sym">{seg.symbol}</span>
                          <span className="segment-time mono">{formatClock(seg.startSec)}</span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="conf-row" style={{ marginBottom: 0, flexWrap: 'wrap' }}>
                  <span className="micro-label">{t('studio.exportTitle')}</span>
                  <div className="pill-group">
                    <button
                      type="button"
                      className="outline-brass-btn"
                      style={{ padding: '7px 14px', fontSize: '0.78rem' }}
                      data-testid="studio-export-txt"
                      onClick={() => handleExport('txt')}
                    >
                      {t('studio.exportTxt')}
                    </button>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </>
      )}

      {/* Unified Collapsed Advanced Menu (Always accessible on /studio for AI Engine, Cache, Data Exports & Diagnostics) */}
      <div className="console-bay">
        <AdvancedSettingsDrawer
          open={advancedOpen}
          onToggle={onToggleAdvanced}
          onClose={onCloseAdvanced}
          toggleLabel={t('adv.toggleStudio')}
          caption={t('live.privacyCaption')}
          modelAndExportsSection={modelAndExportsSection}
          diagnosticsSection={diagnosticsSection}
        />
      </div>
    </section>
  );
};
