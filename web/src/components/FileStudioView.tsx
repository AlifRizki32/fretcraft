import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useI18n } from '../i18n/I18nContext';
import { decodeAudioFileInBrowser } from '../lib/audioDecode';
import { TUNING_META } from '../lib/chordMath';
import { analyzeChordComposition } from '../lib/chordTheory';
import {
  buildJsonExport,
  buildLabExport,
  buildTxtChordChartExport,
  downloadTextBlob,
  sanitizeBaseFilename,
} from '../lib/exporters';
import { DEFAULT_STUDIO_VOCAB_MODE, STUDIO_VOCAB_MODES } from '../lib/studioDecodeState';
import type {
  LoadedModelStatus,
  OptimizationProfileId,
  StudioAnalysisResult,
  StudioVocabModeId,
  TuningId,
} from '../types/fretcraft';
import { ChordCompositionPanel } from './ChordCompositionPanel';
import { ChordDial } from './ChordDial';
import { FretboardSvg } from './FretboardSvg';
import { WaveformTimeline } from './WaveformTimeline';

interface FileStudioViewProps {
  modelStatus: LoadedModelStatus;
  studioResult: StudioAnalysisResult | null;
  studioProgress: { stage: 'dsp' | 'inference' | 'hsmm' | 'voicing'; percent: number } | null;
  studioError: string | null;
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
  studioResult,
  studioProgress,
  studioError,
  onAnalyzeAudio,
  onRedecode,
  onRevoice,
  onDismissError,
}) => {
  const { locale, t } = useI18n();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  const [dragging, setDragging] = useState(false);
  const [decodeErr, setDecodeErr] = useState<string | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [waveformPeaks, setWaveformPeaks] = useState<Float32Array>(new Float32Array(0));
  const [durationSec, setDurationSec] = useState(0);
  const [currentTimeSec, setCurrentTimeSec] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1.0);
  const [loopA, setLoopA] = useState<number | null>(null);
  const [loopB, setLoopB] = useState<number | null>(null);
  const [selectedSegIdx, setSelectedSegIdx] = useState<number | null>(null);

  const [tuning, setTuning] = useState<TuningId>('eadgbe');
  const [profile, setProfile] = useState<OptimizationProfileId>('beginner');
  const [capoChoice, setCapoChoice] = useState<number | 'auto'>('auto');
  const [vocabMode, setVocabMode] = useState<StudioVocabModeId>(DEFAULT_STUDIO_VOCAB_MODE);

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
  }, [audioUrl]);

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
        setCurrentTimeSec(loopA);
      } else {
        setCurrentTimeSec(now);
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
      setCurrentTimeSec(el.currentTime);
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
  }, [audioUrl, loopA, loopB]);

  const handleFile = async (file: File) => {
    if (!modelStatus.ready) return;
    setDecodeErr(null);
    onDismissError();
    setLoopA(null);
    setLoopB(null);
    setSelectedSegIdx(null);
    setCurrentTimeSec(0);
    setIsPlaying(false);

    if (audioUrl) {
      URL.revokeObjectURL(audioUrl);
    }
    const nextUrl = URL.createObjectURL(file);
    setAudioUrl(nextUrl);

    try {
      const decoded = await decodeAudioFileInBrowser(file);
      setWaveformPeaks(decoded.waveformPeaks);
      setDurationSec(decoded.durationSec);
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
      setDecodeErr(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSelectVocabMode = (nextVocab: StudioVocabModeId) => {
    if (nextVocab === vocabMode) return;
    setVocabMode(nextVocab);
    setSelectedSegIdx(null);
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
    setTuning(nextTuning);
    setProfile(nextProfile);
    setCapoChoice(nextCapo);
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
    setCurrentTimeSec(clamped);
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
    const comp = analyzeChordComposition(activeSegment.harte, activeSegment.state, activeSegment.bass);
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

  const studioVariant =
    modelStatus.studioVariant ?? (modelStatus.track === 'A' ? 'v1.2-track-a' : 'v1.2-track-b');
  const studioLookahead = modelStatus.studioLookahead ?? 2;
  const showV13PendingFallback =
    modelStatus.generation === 'v1.3-dual' && Boolean(modelStatus.fallbackReason);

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

  const capoStats = studioResult?.autoCapo.capoObjectives ?? [];
  const maxCapoObj = capoStats.length > 0 ? Math.max(...capoStats.map((c) => c.objective), 0.001) : 1;

  return (
    <section className="studio-stage" aria-label={t('studio.heroTitle')}>
      {audioUrl && <audio ref={audioRef} src={audioUrl} preload="auto" />}

      {/* Clean Minimalist Song Upload Bar */}
      <div
        className={`dropzone ${dragging ? 'dragging' : ''} ${studioResult ? 'compact' : ''}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const f = e.dataTransfer.files?.[0];
          if (f) void handleFile(f);
        }}
        onClick={() => fileInputRef.current?.click()}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".wav,.mp3,.ogg,.m4a,audio/*"
          data-testid="studio-file-input"
          style={{ display: 'none' }}
          disabled={!modelStatus.ready || Boolean(studioProgress)}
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
            {t('studio.dropFormats')}
          </p>
          <div className="pill-group" style={{ marginTop: 8, flexWrap: 'wrap' }}>
            <span className="badge badge-blue mono" data-testid="studio-model-slot-badge">
              {t('studio.modelSlotLabel')}: {studioVariant} (L_a={studioLookahead})
            </span>
            {showV13PendingFallback && (
              <span className="badge badge-amber" data-testid="studio-v13-fallback-badge">
                {t('model.pendingV13Fallback')}
              </span>
            )}
          </div>
        </div>

        <div
          className="pill-group"
          style={studioResult ? undefined : { justifyContent: 'center', marginTop: 14 }}
          onClick={(e) => e.stopPropagation()}
        >
          <button
            type="button"
            className="brass-cta-btn"
            disabled={!modelStatus.ready || Boolean(studioProgress)}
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
              setDecodeErr(null);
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
                          onClick={() => setPlaybackSpeed(spd)}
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
                        setLoopA(currentTimeSec);
                        if (loopB !== null && loopB <= currentTimeSec) setLoopB(null);
                      }}
                    >
                      {t('studio.setA')}
                      {loopA !== null ? ` (${formatClock(loopA)})` : ''}
                    </button>
                    <button
                      type="button"
                      className={`dark-btn ${loopB !== null ? 'selected' : ''}`}
                      data-testid="studio-set-b"
                      onClick={() => {
                        const startA = loopA ?? 0;
                        if (currentTimeSec > startA + 0.1) {
                          setLoopA(startA);
                          setLoopB(currentTimeSec);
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
                        onClick={() => {
                          setLoopA(null);
                          setLoopB(null);
                        }}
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
                            setSelectedSegIdx(seg.index);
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
                        const heightPct = Math.max(
                          14,
                          Math.round((entry.objective / maxCapoObj) * 100)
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
                              <div className="capo-bar-fill" style={{ height: `${heightPct}%` }} />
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

          {/* Bottom Dock: Rosewood Fretboard + Timeline + Chord List + Export */}
          <div className="console-bay">
            <div className="bottom-dock-grid">
              <FretboardSvg
                voicing={activeSegment?.voicing ?? null}
                chordSymbol={activeSegment?.symbol ?? 'N'}
                harteLabel={activeSegment?.harte}
                tuning={studioResult.tuning}
                capo={studioResult.activeCapo}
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
                            setSelectedSegIdx(seg.index);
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
                    <button
                      type="button"
                      className="dark-btn"
                      data-testid="studio-export-txt"
                      onClick={() => handleExport('txt')}
                    >
                      {t('studio.exportTxt')}
                    </button>
                  </div>
                </div>

                <details className="tech-drawer">
                  <summary>
                    <span>{t('studio.techDrawer')}</span>
                    <span aria-hidden="true">▾</span>
                  </summary>
                  <div className="tech-drawer-body">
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
                      {showV13PendingFallback && (
                        <span className="badge badge-amber">{t('model.pendingV13Fallback')}</span>
                      )}
                    </div>
                  </div>
                </details>
              </div>
            </div>
          </div>
        </>
      )}
    </section>
  );
};
