import React, { useEffect, useMemo, useRef, useState } from 'react';
import { useI18n } from '../i18n/I18nContext';
import { decodeAudioFileInBrowser } from '../lib/audioDecode';
import { TUNING_META } from '../lib/chordMath';
import {
  buildJsonExport,
  buildLabExport,
  buildTxtChordChartExport,
  downloadTextBlob,
  sanitizeBaseFilename,
} from '../lib/exporters';
import type {
  LoadedModelStatus,
  OptimizationProfileId,
  StudioAnalysisResult,
  TuningId,
} from '../types/fretcraft';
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
  onRevoice,
  onDismissError,
}) => {
  const { t } = useI18n();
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

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
  }, [audioUrl]);

  useEffect(() => {
    const el = audioRef.current;
    if (!el) return;
    el.playbackRate = playbackSpeed;
    // Preserve guitar pitch cleanly during 0.5x / 0.75x slowdown practice
    const pitchEl = el as HTMLAudioElement & {
      preservesPitch?: boolean;
      webkitPreservesPitch?: boolean;
    };
    if ('preservesPitch' in pitchEl) pitchEl.preservesPitch = true;
    if ('webkitPreservesPitch' in pitchEl) pitchEl.webkitPreservesPitch = true;
  }, [playbackSpeed, audioUrl]);

  // Smooth playhead polling + A-B loop enforcement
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
      });
    } catch (err) {
      setDecodeErr(err instanceof Error ? err.message : String(err));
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

  const exportMeta = {
    track: modelStatus.track,
    precision: modelStatus.precision,
    commitSha: modelStatus.commitSha,
    license: modelStatus.license,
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
    <section className="glass-card" aria-label={t('studio.heroTitle')}>
      <div className="hero-header">
        <div>
          <h2 className="hero-title">{t('studio.heroTitle')}</h2>
          <p className="hero-sub">{t('studio.heroSubtitle')}</p>
        </div>
        {studioResult && (
          <div className="pill-group">
            <span className="badge badge-teal mono">
              RTF: {studioResult.timings.rtf.toFixed(3)}x ({(studioResult.timings.totalMs / 1000).toFixed(2)}s)
            </span>
            <span className="badge badge-blue mono">
              {studioResult.meanTuningCents >= 0 ? '+' : ''}
              {studioResult.meanTuningCents.toFixed(1)}¢
            </span>
          </div>
        )}
      </div>

      {/* Hidden HTML Audio Element */}
      {audioUrl && <audio ref={audioRef} src={audioUrl} preload="auto" />}

      {/* Drag & Drop File Upload (compact bar once a track is loaded so timeline & fretboard fit cleanly) */}
      <div
        className={`dropzone ${dragging ? 'dragging' : ''}`}
        style={
          studioResult
            ? {
                padding: '12px 18px',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                gap: 12,
                textAlign: 'left',
              }
            : undefined
        }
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
          <p style={{ margin: '0 0 2px', fontWeight: 700, fontSize: studioResult ? '0.92rem' : '1rem' }}>
            {studioResult ? studioResult.fileName : t('studio.dropTitle')}
          </p>
          <p
            style={{
              margin: studioResult ? 0 : '0 0 14px',
              fontSize: '0.78rem',
              color: 'var(--text-muted)',
            }}
          >
            {t('studio.dropFormats')}
          </p>
        </div>
        <button
          type="button"
          className="clay-btn clay-btn-primary clay-btn-sm"
          disabled={!modelStatus.ready || Boolean(studioProgress)}
          onClick={(e) => {
            e.stopPropagation();
            fileInputRef.current?.click();
          }}
        >
          {t('studio.chooseFile')}
        </button>
      </div>

      {studioProgress && (
        <div className="glass-card-compact" style={{ marginTop: 14 }}>
          <div className="conf-row">
            <strong>{stageLabel}</strong>
            <span className="mono">{studioProgress.percent}%</span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${studioProgress.percent}%` }} />
          </div>
        </div>
      )}

      {(decodeErr || studioError) && (
        <div className="error-banner" role="alert" style={{ marginTop: 14 }}>
          <span>{decodeErr || studioError}</span>
          <button
            type="button"
            className="clay-btn clay-btn-sm"
            onClick={() => {
              setDecodeErr(null);
              onDismissError();
            }}
          >
            {t('common.dismiss')}
          </button>
        </div>
      )}

      {/* Main Studio Workspace */}
      {studioResult && (
        <div className="studio-grid" style={{ marginTop: 18 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            {/* Waveform + Chord Timeline + Transport / A-B Loop / Speed */}
            <div className="glass-card-compact">
              <div className="conf-row">
                <strong>{t('studio.waveformTitle')}</strong>
                <span className="mono" style={{ fontSize: '0.8rem' }}>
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

              <div className="transport-bar">
                <div className="pill-group">
                  <button type="button" className="clay-btn clay-btn-primary clay-btn-sm" onClick={togglePlay}>
                    {isPlaying ? t('studio.pause') : t('studio.play')}
                  </button>

                  {SPEED_OPTIONS.map((spd) => (
                    <button
                      key={spd}
                      type="button"
                      className={`clay-btn clay-btn-sm ${playbackSpeed === spd ? 'selected' : ''}`}
                      onClick={() => setPlaybackSpeed(spd)}
                      data-testid={`studio-speed-${spd}`}
                    >
                      {spd}x
                    </button>
                  ))}
                </div>

                <div className="pill-group">
                  <button
                    type="button"
                    className={`clay-btn clay-btn-sm ${loopA !== null ? 'selected' : ''}`}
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
                    className={`clay-btn clay-btn-sm ${loopB !== null ? 'selected' : ''}`}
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
                      className="clay-btn clay-btn-sm"
                      onClick={() => {
                        setLoopA(null);
                        setLoopB(null);
                      }}
                    >
                      {t('studio.clearLoop')}
                    </button>
                  )}
                </div>
              </div>
            </div>

            {/* Tuning, DP Profile & Smart Auto-Capo Panel */}
            <div className="glass-card-compact">
              <div className="controls-grid" style={{ marginTop: 0 }}>
                <div className="control-field">
                  <label className="control-label" htmlFor="studio-tuning-select">
                    {t('studio.tuningLabel')}
                  </label>
                  <select
                    id="studio-tuning-select"
                    className="clay-select"
                    value={tuning}
                    onChange={(e) => triggerRevoice(e.target.value as TuningId, profile, capoChoice)}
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
                    className="clay-select"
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

              <div style={{ marginTop: 14 }}>
                <div className="conf-row">
                  <strong>{t('studio.autoCapoTitle')}</strong>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <span className="badge badge-teal">
                      {t('studio.autoCapoBest')}: {t('common.fret')} {studioResult.autoCapo.bestCapo}
                    </span>
                    <button
                      type="button"
                      className={`clay-btn clay-btn-sm ${capoChoice === 'auto' ? 'selected' : ''}`}
                      data-testid="studio-autocapo-apply"
                      onClick={() => triggerRevoice(tuning, profile, 'auto')}
                    >
                      {t('studio.autoCapoApply')}
                    </button>
                  </div>
                </div>
                <p style={{ margin: '0 0 8px', fontSize: '0.76rem', color: 'var(--text-muted)' }}>
                  {t('studio.capoCostHint')}
                </p>

                <div className="capo-grid">
                  {capoStats.map((entry) => {
                    const heightPct = Math.max(14, Math.round((entry.objective / maxCapoObj) * 100));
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
                        <span className="mono" style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>
                          {entry.objective.toFixed(1)}
                        </span>
                      </button>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Segment List */}
            <div className="glass-card-compact">
              <div className="conf-row">
                <strong>
                  {t('studio.segmentsTitle')} ({studioResult.segments.length})
                </strong>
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

            {/* Local Export Panel */}
            <div className="glass-card-compact">
              <div className="conf-row">
                <strong>{t('studio.exportTitle')}</strong>
              </div>
              <div className="pill-group">
                <button
                  type="button"
                  className="clay-btn clay-btn-sm"
                  data-testid="studio-export-lab"
                  onClick={() => handleExport('lab')}
                >
                  {t('studio.exportLab')}
                </button>
                <button
                  type="button"
                  className="clay-btn clay-btn-sm"
                  data-testid="studio-export-json"
                  onClick={() => handleExport('json')}
                >
                  {t('studio.exportJson')}
                </button>
                <button
                  type="button"
                  className="clay-btn clay-btn-sm"
                  data-testid="studio-export-txt"
                  onClick={() => handleExport('txt')}
                >
                  {t('studio.exportTxt')}
                </button>
              </div>
            </div>
          </div>

          {/* Right Column: Synchronized Fretboard SVG for Active Segment */}
          <div className="glass-card-compact">
            <div className="conf-row">
              <strong>{t('studio.activeChord')}</strong>
              <span className="badge badge-blue mono">
                {activeSegment ? `${activeSegment.symbol} (${activeSegment.harte})` : '—'}
              </span>
            </div>
            <FretboardSvg
              voicing={activeSegment?.voicing ?? null}
              chordSymbol={activeSegment?.symbol ?? 'N'}
              tuning={studioResult.tuning}
              capo={studioResult.activeCapo}
            />
          </div>
        </div>
      )}
    </section>
  );
};
