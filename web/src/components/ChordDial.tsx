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
 * Luxury Analog Vinyl & Satin Champagne Brass Chord Dial centerpiece.
 * Scales dynamically via `--dial-size` and guarantees any chord symbol (up to 9+ chars)
 * fits cleanly inside the center medallion without truncation or ellipsis.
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
  const labelRef = useRef<HTMLDivElement | null>(null);
  const symbolRef = useRef<HTMLDivElement | null>(null);
  const stageRef = useTilt3D<HTMLDivElement>(6);
  const showStrumRipple = active && chordSymbol !== 'N' && chordSymbol !== '—';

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
    const labelEl = labelRef.current;
    if (!labelEl || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      fitSymbol();
    });
    observer.observe(labelEl);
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
    <div className="vinyl-plinth">
      <div
        ref={stageRef}
        className={`vinyl-stage ${active ? 'active' : ''} ${spinning ? 'spinning' : ''} ${analyzing ? 'analyzing' : ''}`}
        data-testid={cardTestId}
      >
        <div className="vinyl-platter-ring" aria-hidden="true" />
        <div className="vinyl-strobe-ring" aria-hidden="true">
          <div className="vinyl-disc" />
        </div>
        <div className="vinyl-sheen" aria-hidden="true" />
        <div className="vinyl-specular" aria-hidden="true" />
        {showStrumRipple && <span key={chordSymbol} className="strum-ripple" aria-hidden="true" />}

        {/* Subtle Satin Champagne Pivot Tonearm Accent */}
        <svg className="vinyl-tonearm" viewBox="0 0 80 170" aria-hidden="true">
          <circle cx="58" cy="18" r="11.5" fill="#1F1711" stroke="#E5C682" strokeWidth="2.2" />
          <circle cx="58" cy="18" r="4.5" fill="#F5E3B3" />
          <path
            d="M58 22 L46 112 L34 134"
            fill="none"
            stroke="url(#brassArmGrad)"
            strokeWidth="4.4"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
          <rect
            x="25"
            y="130"
            width="13"
            height="19"
            rx="3"
            transform="rotate(24 32 140)"
            fill="#1A130F"
            stroke="#E5C682"
            strokeWidth="1.5"
          />
          <circle cx="30" cy="145" r="2.2" fill="#8DA878" />
          <defs>
            <linearGradient id="brassArmGrad" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stopColor="#FAF0CE" />
              <stop offset="50%" stopColor="#DFBC74" />
              <stop offset="100%" stopColor="#8F6E2E" />
            </linearGradient>
          </defs>
        </svg>

        {/* Satin Champagne Brass Center Medallion */}
        <div ref={labelRef} className="vinyl-center-label">
          <div className="vinyl-spindle" aria-hidden="true" />
          <span className="vinyl-label-eyebrow">{eyebrow}</span>
          <div
            ref={symbolRef}
            className="vinyl-chord-big"
            style={{ fontSize: `calc(var(--dial-size) * 0.2 * ${fontScale})` }}
            data-testid={symbolTestId}
          >
            {chordSymbol}
          </div>
          <span className="vinyl-chord-sub">{subtitle}</span>
        </div>
      </div>

      {(statusTag || micQuietNote || latched) && (
        <div className="vinyl-status-strip">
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
      )}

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
