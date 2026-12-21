import React, { useId, useMemo, useState } from 'react';
import { useI18n } from '../i18n/I18nContext';
import { TUNING_META } from '../lib/chordMath';
import { analyzeChordComposition, mapVoicingToStringNotes } from '../lib/chordTheory';
import type { FretLabelMode, TuningId, VoicingData } from '../types/fretcraft';

interface FretboardSvgProps {
  voicing: VoicingData | null;
  chordSymbol: string;
  harteLabel?: string;
  tuning: TuningId;
  capo?: number;
  labelMode?: FretLabelMode;
  onChangeLabelMode?: (next: FretLabelMode) => void;
}

/**
 * Interactive Rosewood & Satin Brass SVG Guitar Fretboard rendering 6 strings (`low -> high`),
 * Capo indicator, open/muted markers, note/finger/interval dot overlays, and barre arcs.
 */
export const FretboardSvg: React.FC<FretboardSvgProps> = React.memo(({
  voicing,
  chordSymbol,
  harteLabel,
  tuning,
  capo,
  labelMode: controlledLabelMode,
  onChangeLabelMode,
}) => {
  const { t } = useI18n();
  const gradId = useId().replace(/:/g, '');
  const [internalLabelMode, setInternalLabelMode] = useState<FretLabelMode>('notes');
  const labelMode = controlledLabelMode ?? internalLabelMode;
  const tuningInfo = TUNING_META[tuning];
  const activeCapo = voicing ? voicing.capo : (capo ?? 0);

  const stringNotes = useMemo(() => {
    const comp = analyzeChordComposition(harteLabel || chordSymbol, voicing?.state);
    return mapVoicingToStringNotes(voicing, tuning, activeCapo, comp);
  }, [harteLabel, chordSymbol, voicing, tuning, activeCapo]);

  const positiveFrets = voicing ? voicing.frets.filter((f) => f > 0) : [];
  const minPosFret = positiveFrets.length > 0 ? Math.min(...positiveFrets) : 1;
  const maxPosFret = positiveFrets.length > 0 ? Math.max(...positiveFrets) : 4;
  const startFret = maxPosFret <= 5 ? 1 : Math.max(1, minPosFret);
  const numVisibleFrets = 5;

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

  const width = 292;
  const height = 278;
  const leftPad = 48;
  const rightPad = 24;
  const topPad = 48;
  const bottomPad = 36;
  const gridWidth = width - leftPad - rightPad;
  const gridHeight = height - topPad - bottomPad;
  const stringGap = gridWidth / 5;
  const fretGap = gridHeight / numVisibleFrets;

  const stringX = (s: number) => leftPad + s * stringGap;
  const fretLineY = (fIdx: number) => topPad + fIdx * fretGap;
  const dotY = (relFret: number) => topPad + (relFret - startFret + 0.5) * fretGap;

  const cycleLabelMode = () => {
    const next: FretLabelMode =
      labelMode === 'notes' ? 'fingers' : labelMode === 'fingers' ? 'intervals' : 'notes';
    if (onChangeLabelMode) {
      onChangeLabelMode(next);
    } else {
      setInternalLabelMode(next);
    }
  };

  return (
    <div className="fretboard-card">
      <div className="conf-row" style={{ marginBottom: 0, flexWrap: 'wrap' }}>
        <span className="micro-label">{t('fretboard.title')}</span>
        <div className="pill-group">
          <button
            type="button"
            className="dark-btn"
            style={{ padding: '3px 9px', fontSize: '0.71rem' }}
            onClick={cycleLabelMode}
            data-testid="fretboard-label-toggle"
          >
            {labelMode === 'notes'
              ? t('fretboard.labelNotes')
              : labelMode === 'fingers'
                ? t('fretboard.labelFingers')
                : t('fretboard.labelIntervals')}
          </button>
          <span className="badge badge-blue mono">
            {tuningInfo.notes.join('-')}
            {activeCapo > 0 ? ` · ${t('fretboard.capoFret')} ${activeCapo}` : ''}
          </span>
        </div>
      </div>

      <div className="fretboard-svg-wrap">
        {!voicing || chordSymbol === 'N' ? (
          <div
            style={{
              height: 236,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              textAlign: 'center',
              color: 'var(--ivory-muted)',
              padding: '0 18px',
              fontSize: '0.82rem',
            }}
          >
            {t('fretboard.empty')}
          </div>
        ) : (
          <svg
            viewBox={`0 0 ${width} ${height}`}
            width="100%"
            style={{ maxWidth: 292, height: 'auto' }}
            role="img"
            aria-label={`${chordSymbol} fretboard diagram`}
          >
            {/* Rosewood Fingerboard Backdrop */}
            <defs>
              <linearGradient id={`fbRose-${gradId}`} x1="0" y1="0" x2="1" y2="0">
                <stop offset="0%" stopColor="#1C120C" />
                <stop offset="50%" stopColor="#2C1C13" />
                <stop offset="100%" stopColor="#1C120C" />
              </linearGradient>
              <radialGradient id={`fbPearl-${gradId}`} cx="0.35" cy="0.3" r="0.75">
                <stop offset="0%" stopColor="#FFFDF6" />
                <stop offset="45%" stopColor="#E3E0D6" />
                <stop offset="100%" stopColor="#A9A194" />
              </radialGradient>
            </defs>
            <rect
              x={leftPad - 8}
              y={topPad}
              width={gridWidth + 16}
              height={gridHeight}
              rx={5}
              fill={`url(#fbRose-${gradId})`}
              stroke="#3E2D20"
              strokeWidth={1.2}
            />

            {/* Decorative mother-of-pearl position inlays (frets 3/5/7/9/12) */}
            {Array.from({ length: numVisibleFrets }, (_, i) => {
              const absFret = startFret + i + activeCapo;
              if (![3, 5, 7, 9, 12, 15].includes(absFret)) return null;
              return (
                <circle
                  key={`inlay-${i}`}
                  cx={leftPad + gridWidth / 2}
                  cy={topPad + (i + 0.5) * fretGap}
                  r={5}
                  fill={`url(#fbPearl-${gradId})`}
                  opacity={0.32}
                  aria-hidden="true"
                />
              );
            })}

            {/* Ivory Bone Nut or Satin Brass Capo Bar */}
            {startFret === 1 ? (
              <rect
                x={leftPad - 4}
                y={topPad - (activeCapo > 0 ? 8 : 5)}
                width={gridWidth + 8}
                height={activeCapo > 0 ? 10 : 6}
                rx={3}
                fill={activeCapo > 0 ? '#DDBB74' : '#F6EFE2'}
              />
            ) : (
              <text
                x={leftPad - 12}
                y={topPad + fretGap * 0.6}
                textAnchor="end"
                fontSize="12"
                fontWeight="800"
                fill="#DDBB74"
              >
                {startFret + activeCapo}fr
              </text>
            )}

            {/* Satin Brass Fret Wires */}
            {Array.from({ length: numVisibleFrets + 1 }, (_, i) => (
              <line
                key={`fret-${i}`}
                x1={leftPad - 2}
                y1={fretLineY(i)}
                x2={leftPad + gridWidth + 2}
                y2={fretLineY(i)}
                stroke={i === 0 ? '#DDBB74' : '#AEB3BA'}
                strokeWidth={i === 0 ? 2 : 1.6}
              />
            ))}

            {/* Fret Numbers on Left Margin */}
            {Array.from({ length: numVisibleFrets }, (_, i) => {
              const absFret = startFret + i + activeCapo;
              return (
                <text
                  key={`fnum-${i}`}
                  x={12}
                  y={topPad + (i + 0.58) * fretGap}
                  fontSize="10"
                  fontWeight="700"
                  fill="#A68D64"
                >
                  {absFret}
                </text>
              );
            })}

            {/* 6 Wound Brass / Silver Guitar Strings */}
            {Array.from({ length: 6 }, (_, s) => (
              <line
                key={`str-${s}`}
                x1={stringX(s)}
                y1={topPad}
                x2={stringX(s)}
                y2={topPad + gridHeight}
                stroke={s < 3 ? '#B99254' : '#CFD3D8'}
                strokeWidth={2.4 - s * 0.26}
              />
            ))}

            {/* Satin Gold Barre Arc */}
            {hasBarreBar && minPosFret >= startFret && minPosFret < startFret + numVisibleFrets && (
              <rect
                x={stringX(barreStartStr) - 11}
                y={dotY(minPosFret) - 11}
                width={stringX(barreEndStr) - stringX(barreStartStr) + 22}
                height={22}
                rx={11}
                fill="rgba(221, 187, 116, 0.24)"
                stroke="#F3DFAC"
                strokeWidth={1.6}
              />
            )}

            {/* Open (O), Muted (X), and Fretted Gold Dots */}
            {voicing.frets.map((fret, s) => {
              const x = stringX(s);
              const sn = stringNotes[s];
              if (fret < 0) {
                return (
                  <g key={`m-${s}`}>
                    <line
                      x1={x - 5}
                      y1={topPad - 24}
                      x2={x + 5}
                      y2={topPad - 14}
                      stroke="#E86876"
                      strokeWidth={2}
                      strokeLinecap="round"
                    />
                    <line
                      x1={x + 5}
                      y1={topPad - 24}
                      x2={x - 5}
                      y2={topPad - 14}
                      stroke="#E86876"
                      strokeWidth={2}
                      strokeLinecap="round"
                    />
                  </g>
                );
              }
              if (fret === 0) {
                return (
                  <g key={`o-${s}`}>
                    <circle
                      cx={x}
                      cy={topPad - 19}
                      r={6.2}
                      fill={sn?.isRoot ? '#38CFA0' : 'none'}
                      stroke="#38CFA0"
                      strokeWidth={2.1}
                    />
                    {labelMode !== 'fingers' && sn?.note && (
                      <text
                        x={x}
                        y={topPad - 30}
                        textAnchor="middle"
                        fontSize="9"
                        fontWeight="800"
                        fill="#F6EFE2"
                      >
                        {labelMode === 'notes' ? sn.note : (sn.interval ?? '')}
                      </text>
                    )}
                  </g>
                );
              }
              if (fret < startFret || fret >= startFret + numVisibleFrets) {
                return null;
              }
              const y = dotY(fret);
              const finger = voicing.fingers[s];
              const dotText =
                labelMode === 'notes'
                  ? (sn?.note ?? String(finger || ''))
                  : labelMode === 'intervals'
                    ? (sn?.interval ?? String(finger || ''))
                    : finger > 0
                      ? String(finger)
                      : '';
              return (
                <g key={`d-${s}`}>
                  <circle
                    cx={x}
                    cy={y}
                    r={11.5}
                    fill={sn?.isRoot ? '#F3DFAC' : '#DDBB74'}
                    stroke="#18120C"
                    strokeWidth={1.6}
                  />
                  {dotText && (
                    <text
                      x={x}
                      y={y + 3.8}
                      textAnchor="middle"
                      fontSize={dotText.length > 2 ? '8.5' : '10.5'}
                      fontWeight="800"
                      fill="#18120C"
                    >
                      {dotText}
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
                fill="#DDBB74"
              >
                {note}
              </text>
            ))}
          </svg>
        )}
      </div>

      {voicing && chordSymbol !== 'N' && (
        <div className="fretboard-meta">
          <span className={`badge ${voicing.is_open_anchor ? 'badge-teal' : 'badge-neutral'}`}>
            {voicing.is_open_anchor ? t('fretboard.openAnchor') : t('fretboard.algorithmic')}
          </span>
          <span className="badge badge-neutral">
            {voicing.barre === 'full'
              ? t('fretboard.barreFull')
              : voicing.barre === 'partial'
                ? t('fretboard.barrePartial')
                : t('fretboard.noBarre')}
          </span>
        </div>
      )}
    </div>
  );
});
