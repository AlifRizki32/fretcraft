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
 * Rosewood & Satin Brass SVG Guitar Fretboard rendering 6 strings (`low -> high`),
 * Capo bar, warm sage open rings, terracotta muted markers, note/finger/interval overlays,
 * and plain calm metadata without excessive pill badges.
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

  const width = 296;
  const height = 274;
  const leftPad = 48;
  const rightPad = 24;
  const topPad = 46;
  const bottomPad = 34;
  const gridWidth = width - leftPad - rightPad;
  const gridHeight = height - topPad - bottomPad;
  const stringGap = gridWidth / 5;
  const fretGap = gridHeight / numVisibleFrets;

  const stringX = (s: number) => leftPad + s * stringGap;
  const fretLineY = (fIdx: number) => topPad + fIdx * fretGap;
  const dotY = (relFret: number) => topPad + (relFret - startFret + 0.5) * fretGap;

  const selectLabelMode = (next: FretLabelMode) => {
    if (onChangeLabelMode) {
      onChangeLabelMode(next);
    } else {
      setInternalLabelMode(next);
    }
  };

  const labelModeOptions: { id: FretLabelMode; label: string }[] = [
    { id: 'notes', label: t('fretboard.labelNotes') },
    { id: 'fingers', label: t('fretboard.labelFingers') },
    { id: 'intervals', label: t('fretboard.labelIntervals') },
  ];

  const barreText = voicing
    ? voicing.barre === 'full'
      ? t('fretboard.barreFull')
      : voicing.barre === 'partial'
        ? t('fretboard.barrePartial')
        : t('fretboard.noBarre')
    : '';

  return (
    <div className="fretboard-card">
      <div className="fretboard-head">
        <div className="fretboard-title-row">
          <h2 className="section-title">{t('fretboard.title')}</h2>
          <span className="fretboard-tuning-text mono">
            {tuningInfo.notes.join('-')}
            {activeCapo > 0 ? `, ${t('fretboard.capoFret')} ${activeCapo}` : ''}
          </span>
        </div>

        <div
          className="seg-group fret-label-seg"
          role="group"
          aria-label={t('fretboard.title')}
          data-testid="fretboard-label-toggle"
        >
          {labelModeOptions.map((opt) => (
            <button
              key={opt.id}
              type="button"
              className={`seg-btn mini ${labelMode === opt.id ? 'selected' : ''}`}
              aria-pressed={labelMode === opt.id}
              onClick={() => selectLabelMode(opt.id)}
              data-testid={`fretboard-label-${opt.id}`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      <div className="fretboard-svg-wrap">
        {!voicing || chordSymbol === 'N' ? (
          <div className="fretboard-empty-state">{t('fretboard.empty')}</div>
        ) : (
          <svg
            viewBox={`0 0 ${width} ${height}`}
            width="100%"
            style={{ maxWidth: 304, height: 'auto' }}
            role="img"
            aria-label={`${chordSymbol} fretboard diagram`}
          >
            <defs>
              <linearGradient id={`fbRose-${gradId}`} x1="0" y1="0" x2="1" y2="0">
                <stop offset="0%" stopColor="#1B120C" />
                <stop offset="50%" stopColor="#2A1B12" />
                <stop offset="100%" stopColor="#1B120C" />
              </linearGradient>
              <radialGradient id={`fbPearl-${gradId}`} cx="0.35" cy="0.3" r="0.75">
                <stop offset="0%" stopColor="#FBF8F0" />
                <stop offset="48%" stopColor="#DDD8CC" />
                <stop offset="100%" stopColor="#A2998A" />
              </radialGradient>
            </defs>

            <rect
              x={leftPad - 8}
              y={topPad}
              width={gridWidth + 16}
              height={gridHeight}
              rx={5}
              fill={`url(#fbRose-${gradId})`}
              stroke="#3B2B1F"
              strokeWidth={1.1}
            />

            {Array.from({ length: numVisibleFrets }, (_, i) => {
              const absFret = startFret + i + activeCapo;
              if (![3, 5, 7, 9, 12, 15].includes(absFret)) return null;
              return (
                <circle
                  key={`inlay-${i}`}
                  cx={leftPad + gridWidth / 2}
                  cy={topPad + (i + 0.5) * fretGap}
                  r={4.8}
                  fill={`url(#fbPearl-${gradId})`}
                  opacity={0.3}
                  aria-hidden="true"
                />
              );
            })}

            {startFret === 1 ? (
              <rect
                x={leftPad - 4}
                y={topPad - (activeCapo > 0 ? 8 : 5)}
                width={gridWidth + 8}
                height={activeCapo > 0 ? 10 : 6}
                rx={3}
                fill={activeCapo > 0 ? '#D7B46E' : '#EFE7D8'}
              />
            ) : (
              <text
                x={leftPad - 12}
                y={topPad + fretGap * 0.6}
                textAnchor="end"
                fontSize="12"
                fontWeight="800"
                fill="#D7B46E"
              >
                {startFret + activeCapo}fr
              </text>
            )}

            {Array.from({ length: numVisibleFrets + 1 }, (_, i) => (
              <line
                key={`fret-${i}`}
                x1={leftPad - 2}
                y1={fretLineY(i)}
                x2={leftPad + gridWidth + 2}
                y2={fretLineY(i)}
                stroke={i === 0 ? '#D7B46E' : '#A6ACB3'}
                strokeWidth={i === 0 ? 2 : 1.5}
              />
            ))}

            {Array.from({ length: numVisibleFrets }, (_, i) => {
              const absFret = startFret + i + activeCapo;
              return (
                <text
                  key={`fnum-${i}`}
                  x={12}
                  y={topPad + (i + 0.58) * fretGap}
                  fontSize="10"
                  fontWeight="700"
                  fill="#9E8968"
                >
                  {absFret}
                </text>
              );
            })}

            {Array.from({ length: 6 }, (_, s) => (
              <line
                key={`str-${s}`}
                x1={stringX(s)}
                y1={topPad}
                x2={stringX(s)}
                y2={topPad + gridHeight}
                stroke={s < 3 ? '#B48D52' : '#C8CCD1'}
                strokeWidth={2.4 - s * 0.26}
              />
            ))}

            {hasBarreBar && minPosFret >= startFret && minPosFret < startFret + numVisibleFrets && (
              <rect
                x={stringX(barreStartStr) - 11}
                y={dotY(minPosFret) - 11}
                width={stringX(barreEndStr) - stringX(barreStartStr) + 22}
                height={22}
                rx={11}
                fill="rgba(215, 180, 110, 0.24)"
                stroke="#EDD9AA"
                strokeWidth={1.5}
              />
            )}

            {voicing.frets.map((fret, s) => {
              const x = stringX(s);
              const sn = stringNotes[s];
              if (fret < 0) {
                return (
                  <g key={`m-${s}`}>
                    <line
                      x1={x - 4.8}
                      y1={topPad - 23}
                      x2={x + 4.8}
                      y2={topPad - 13.4}
                      stroke="#C96B5B"
                      strokeWidth={1.9}
                      strokeLinecap="round"
                    />
                    <line
                      x1={x + 4.8}
                      y1={topPad - 23}
                      x2={x - 4.8}
                      y2={topPad - 13.4}
                      stroke="#C96B5B"
                      strokeWidth={1.9}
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
                      cy={topPad - 18.5}
                      r={6}
                      fill={sn?.isRoot ? '#8DA878' : 'none'}
                      stroke="#8DA878"
                      strokeWidth={2}
                    />
                    {labelMode !== 'fingers' && sn?.note && (
                      <text
                        x={x}
                        y={topPad - 29}
                        textAnchor="middle"
                        fontSize="9"
                        fontWeight="800"
                        fill="#EFE7D8"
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
                    fill={sn?.isRoot ? '#F3DFB0' : '#D7B46E'}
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

            {tuningInfo.notes.map((note, s) => (
              <text
                key={`tn-${s}`}
                x={stringX(s)}
                y={height - 10}
                textAnchor="middle"
                fontSize="11"
                fontWeight="700"
                fill="#D7B46E"
              >
                {note}
              </text>
            ))}
          </svg>
        )}
      </div>

      {voicing && chordSymbol !== 'N' && (
        <p className="fretboard-meta-line">
          {voicing.is_open_anchor ? t('fretboard.openAnchor') : t('fretboard.algorithmic')} (
          {barreText})
        </p>
      )}
    </div>
  );
});
