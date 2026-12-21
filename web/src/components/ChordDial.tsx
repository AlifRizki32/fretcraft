import React, { memo, useCallback, useEffect, useLayoutEffect, useRef } from 'react';
import { chordFontScale } from '../lib/dialFit';
import { useTilt3D } from '../lib/tilt3d';

interface ChordDialProps {
  chordSymbol: string;
  eyebrow: string;
  subtitle: string;
  active?: boolean;
  spinning?: boolean;
  analyzing?: boolean;
  latched?: boolean;
  statusTag?: string | null;
  statusTone?: 'brass' | 'emerald' | 'muted';
  micQuietNote?: string | null;
  twoStageStatusText?: string | null;
  twoStageRejectHint?: string | null;
  symbolTestId?: string;
  cardTestId?: string;
}

/**
 * Compact Guitar Studio Chord Monitor (boutique tuner-pedal / tube-amp display aesthetic).
 * Replaces the oversized vinyl turntable platter so the fretboard diagram fits directly
 * beside the active chord readout above the fold, while guaranteeing zero truncation on
 * long symbols (`F#maj7/C#`) via `chordFontScale` + `ResizeObserver`.
 */
export const ChordDial: React.FC<ChordDialProps> = memo(({
  chordSymbol,
  eyebrow,
  subtitle,
  active = false,
  spinning = false,
  analyzing = false,
  latched = false,
  statusTag = null,
  statusTone = 'muted',
  micQuietNote = null,
  twoStageStatusText = null,
  twoStageRejectHint = null,
  symbolTestId,
  cardTestId,
}) => {
  const frameRef = useRef<HTMLDivElement | null>(null);
  const symbolRef = useRef<HTMLDivElement | null>(null);
  const stageRef = useTilt3D<HTMLDivElement>(3);
  const isMusicalChord = chordSymbol !== 'N' && chordSymbol !== '—';
  const showStrumWave = active && isMusicalChord;

  const fitSymbol = useCallback(() => {
    const el = symbolRef.current;
    if (!el) return;
    if ([...(el.textContent || '')].length <= 4) {
      if (el.style.transform) el.style.transform = '';
      return;
    }
    el.style.transform = '';
    const cw = el.clientWidth;
    const sw = el.scrollWidth;
    if (cw > 0 && sw > cw) {
      const ratio = Math.max(0.45, (cw / sw) * 0.98);
      el.style.transform = `scale(${ratio.toFixed(4)})`;
    }
  }, []);

  useEffect(() => {
    const container = frameRef.current;
    if (!container || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      fitSymbol();
    });
    observer.observe(container);
    return () => observer.disconnect();
  }, [fitSymbol]);

  useLayoutEffect(() => {
    const el = symbolRef.current;
    if (!el) return;
    if ([...chordSymbol].length <= 4) {
      if (el.style.transform) el.style.transform = '';
      return;
    }
    const rafId = window.requestAnimationFrame(() => {
      fitSymbol();
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [chordSymbol, fitSymbol]);

  const fontScale = chordFontScale(chordSymbol);
  const statusToneClass =
    statusTone === 'emerald' ? 'tone-sage' : statusTone === 'brass' ? 'tone-brass' : 'tone-muted';

  return (
    <div className="chord-monitor-wrap">
      <div
        ref={stageRef}
        className={`chord-monitor ${active ? 'active' : ''} ${spinning ? 'is-live' : ''} ${analyzing ? 'analyzing' : ''}`}
        data-testid={cardTestId}
      >
        <div className="chord-monitor-top">
          <span className="chord-monitor-mode">
            {spinning && <span className="live-pulse-dot" aria-hidden="true" />}
            <span>{eyebrow}</span>
          </span>

          <div className="chord-monitor-flags">
            {statusTag && (
              <span
                className={`monitor-status-text ${statusToneClass}`}
                data-testid={
                  analyzing
                    ? 'analyzing-status-badge'
                    : latched
                      ? 'latched-chord-badge'
                      : 'dial-status-badge'
                }
              >
                {statusTag}
              </span>
            )}
            {micQuietNote && (
              <span className="monitor-status-text tone-muted mono" data-testid="mic-quiet-indicator">
                {micQuietNote}
              </span>
            )}
          </div>
        </div>

        <div ref={frameRef} className="chord-monitor-body">
          {showStrumWave && (
            <span key={chordSymbol} className="monitor-strum-sheen" aria-hidden="true" />
          )}
          <div
            ref={symbolRef}
            className={`chord-monitor-symbol ${isMusicalChord ? '' : 'is-empty'}`}
            style={{ fontSize: `calc(var(--monitor-symbol-base) * ${fontScale})` }}
            data-testid={symbolTestId}
          >
            {chordSymbol}
          </div>
          <div className="chord-monitor-subtitle">{subtitle}</div>
        </div>
      </div>

      {twoStageStatusText && (
        <p className="ts-status-line" data-testid="two-stage-status-line">
          {twoStageStatusText}
        </p>
      )}
      {twoStageRejectHint && (
        <p className="ts-reject-hint" data-testid="two-stage-reject-hint" role="status">
          {twoStageRejectHint}
        </p>
      )}
    </div>
  );
});
