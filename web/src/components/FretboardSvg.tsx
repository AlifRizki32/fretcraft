import React from 'react';
import { useI18n } from '../i18n/I18nContext';
import { TUNING_META } from '../lib/chordMath';
import type { TuningId, VoicingData } from '../types/fretcraft';

interface FretboardSvgProps {
  voicing: VoicingData | null;
  chordSymbol: string;
  tuning: TuningId;
  capo?: number;
}

/**
 * Interactive SVG Guitar Fretboard rendering 6 strings (`low E -> high e`),
 * Capo indicator, open/muted markers, finger dots (`1..4`), partial/full barre arcs,
 * and ergonomic cost metadata directly from `crates/fretcraft-core::voicing.rs`.
 */
export const FretboardSvg: React.FC<FretboardSvgProps> = ({
  voicing,
  chordSymbol,
  tuning,
  capo,
}) => {
  const { t } = useI18n();
  const tuningInfo = TUNING_META[tuning];
  const activeCapo = voicing ? voicing.capo : (capo ?? 0);

  const positiveFrets = voicing ? voicing.frets.filter((f) => f > 0) : [];
  const minPosFret = positiveFrets.length > 0 ? Math.min(...positiveFrets) : 1;
  const maxPosFret = positiveFrets.length > 0 ? Math.max(...positiveFrets) : 4;
  const startFret = maxPosFret <= 5 ? 1 : Math.max(1, minPosFret);
  const numVisibleFrets = 5;

  // Detect index-finger barre span across strings at minPosFret when barre !== 'none'
  const barreStrings: number[] = [];
  if (voicing && voicing.barre !== 'none') {
    for (let s = 0; s < 6; s++) {
      if (voicing.frets[s] === minPosFret && voicing.fingers[s] === 1) {
        barreStrings.push(s);
      }
    }
  }
  const hasBarreBar = barreStrings.length >= 2;
  const barreStartStr = hasBarreBar ? Math.min(...barreStrings) : 0;
  const barreEndStr = hasBarreBar ? Math.max(...barreStrings) : 0;

  const width = 286;
  const height = 276;
  const leftPad = 48;
  const rightPad = 24;
  const topPad = 48;
  const bottomPad = 34;
  const gridWidth = width - leftPad - rightPad;
  const gridHeight = height - topPad - bottomPad;
  const stringGap = gridWidth / 5;
  const fretGap = gridHeight / numVisibleFrets;

  const stringX = (s: number) => leftPad + s * stringGap;
  const fretLineY = (fIdx: number) => topPad + fIdx * fretGap;
  const dotY = (relFret: number) => topPad + (relFret - startFret + 0.5) * fretGap;

  return (
    <div className="fretboard-card">
      <div className="conf-row" style={{ marginBottom: 0 }}>
        <strong>{t('fretboard.title')}</strong>
        <span className="badge badge-blue mono">
          {tuningInfo.notes.join('-')}
          {activeCapo > 0 ? ` · ${t('fretboard.capoFret')} ${activeCapo}` : ''}
        </span>
      </div>

      <div className="fretboard-svg-wrap">
        {!voicing || chordSymbol === 'N' ? (
          <div
            style={{
              height: 240,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              textAlign: 'center',
              color: 'var(--text-muted)',
              padding: '0 16px',
              fontSize: '0.88rem',
            }}
          >
            {t('fretboard.empty')}
          </div>
        ) : (
          <svg
            viewBox={`0 0 ${width} ${height}`}
            width="100%"
            style={{ maxWidth: 300, height: 'auto' }}
            role="img"
            aria-label={`${chordSymbol} fretboard diagram`}
          >
            {/* Nut or Capo / Position Bar */}
            {startFret === 1 ? (
              <rect
                x={leftPad - 2}
                y={topPad - (activeCapo > 0 ? 7 : 5)}
                width={gridWidth + 4}
                height={activeCapo > 0 ? 9 : 6}
                rx={3}
                fill={activeCapo > 0 ? '#12B89A' : '#1E293B'}
              />
            ) : (
              <text
                x={leftPad - 12}
                y={topPad + fretGap * 0.6}
                textAnchor="end"
                fontSize="12"
                fontWeight="800"
                fill="#3B6EF6"
              >
                {startFret + activeCapo}fr
              </text>
            )}

            {/* Fret Horizontal Lines */}
            {Array.from({ length: numVisibleFrets + 1 }, (_, i) => (
              <line
                key={`fret-${i}`}
                x1={leftPad}
                y1={fretLineY(i)}
                x2={leftPad + gridWidth}
                y2={fretLineY(i)}
                stroke="#CBD5E8"
                strokeWidth={i === 0 ? 2 : 1.5}
              />
            ))}

            {/* Fret Numbers on Left Margin */}
            {Array.from({ length: numVisibleFrets }, (_, i) => {
              const absFret = startFret + i + activeCapo;
              return (
                <text
                  key={`fnum-${i}`}
                  x={14}
                  y={topPad + (i + 0.58) * fretGap}
                  fontSize="10"
                  fontWeight="600"
                  fill="#8B98B4"
                >
                  {absFret}
                </text>
              );
            })}

            {/* 6 Vertical Guitar Strings (thick bass -> thin treble) */}
            {Array.from({ length: 6 }, (_, s) => (
              <line
                key={`str-${s}`}
                x1={stringX(s)}
                y1={topPad}
                x2={stringX(s)}
                y2={topPad + gridHeight}
                stroke="#64748B"
                strokeWidth={2.5 - s * 0.28}
              />
            ))}

            {/* Barre Pill Indicator */}
            {hasBarreBar && minPosFret >= startFret && minPosFret < startFret + numVisibleFrets && (
              <rect
                x={stringX(barreStartStr) - 11}
                y={dotY(minPosFret) - 11}
                width={stringX(barreEndStr) - stringX(barreStartStr) + 22}
                height={22}
                rx={11}
                fill="rgba(59, 110, 246, 0.25)"
                stroke="#3B6EF6"
                strokeWidth={1.8}
              />
            )}

            {/* Open (O), Muted (X), and Fretted Finger Dots */}
            {voicing.frets.map((fret, s) => {
              const x = stringX(s);
              if (fret < 0) {
                return (
                  <g key={`m-${s}`}>
                    <line
                      x1={x - 5}
                      y1={topPad - 24}
                      x2={x + 5}
                      y2={topPad - 14}
                      stroke="#E04457"
                      strokeWidth={2}
                      strokeLinecap="round"
                    />
                    <line
                      x1={x + 5}
                      y1={topPad - 24}
                      x2={x - 5}
                      y2={topPad - 14}
                      stroke="#E04457"
                      strokeWidth={2}
                      strokeLinecap="round"
                    />
                  </g>
                );
              }
              if (fret === 0) {
                return (
                  <circle
                    key={`o-${s}`}
                    cx={x}
                    cy={topPad - 19}
                    r={6}
                    fill="none"
                    stroke="#12B89A"
                    strokeWidth={2.2}
                  />
                );
              }
              if (fret < startFret || fret >= startFret + numVisibleFrets) {
                return null;
              }
              const y = dotY(fret);
              const finger = voicing.fingers[s];
              return (
                <g key={`d-${s}`}>
                  <circle cx={x} cy={y} r={11} fill="#3B6EF6" />
                  {finger > 0 && (
                    <text
                      x={x}
                      y={y + 4}
                      textAnchor="middle"
                      fontSize="11"
                      fontWeight="800"
                      fill="#FFFFFF"
                    >
                      {finger}
                    </text>
                  )}
                </g>
              );
            })}

            {/* String Tuning Names Along Bottom */}
            {tuningInfo.notes.map((note, s) => (
              <text
                key={`tn-${s}`}
                x={stringX(s)}
                y={height - 10}
                textAnchor="middle"
                fontSize="11"
                fontWeight="700"
                fill="#4C5873"
              >
                {note}
              </text>
            ))}
          </svg>
        )}
      </div>

      {voicing && chordSymbol !== 'N' && (
        <div className="fretboard-meta">
          <span className={`badge ${voicing.is_open_anchor ? 'badge-teal' : 'badge-purple'}`}>
            {voicing.is_open_anchor ? t('fretboard.openAnchor') : t('fretboard.algorithmic')}
          </span>
          <span className="badge badge-neutral">
            {voicing.barre === 'full'
              ? t('fretboard.barreFull')
              : voicing.barre === 'partial'
                ? t('fretboard.barrePartial')
                : t('fretboard.noBarre')}
          </span>
          <span className="badge badge-neutral mono">
            {t('fretboard.spanMm')}: {voicing.span_mm.toFixed(1)} mm
          </span>
          <span className="badge badge-neutral mono">
            {t('fretboard.cost')}: {voicing.cost_total.toFixed(2)}
          </span>
        </div>
      )}
    </div>
  );
};
