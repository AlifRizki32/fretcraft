import React, { memo, useMemo } from 'react';
import { TUNING_META } from '../lib/chordMath';
import type { TuningId, VoicingData } from '../types/fretcraft';

/** Number of frets drawn on the decorative neck (nut + 15 frets). */
export const STRING_FIELD_FRETS = 15;

/** Single-dot inlay frets on a standard guitar neck (12 carries a double inlay). */
const INLAY_FRETS = [3, 5, 7, 9, 12, 15];

/**
 * Real 12-TET fret placement: distance from the nut to fret `n` on a scale of length `L`
 * is `L * (1 - 2^(-n/12))`, so fret 12 always sits exactly at `L / 2`.
 */
export function fretPositions(count: number, scaleLength = 1): number[] {
  const out: number[] = [];
  for (let n = 0; n <= count; n++) {
    out.push(scaleLength * (1 - Math.pow(2, -n / 12)));
  }
  return out;
}

/**
 * Acoustic phosphor-bronze light set (.012–.053 in), ordered in standard Guitar TAB orientation:
 * row 0 (top) = String 1 high `e` (.012 plain), row 5 (bottom) = String 6 low `E` (.053 wound).
 * `voicingIdx` maps each visual TAB row back to Rust/voicing string index (`0 = low E`, `5 = high e`).
 */
const TAB_STRINGS = [
  { voicingIdx: 5, gauge: 0.012, wound: false },
  { voicingIdx: 4, gauge: 0.016, wound: false },
  { voicingIdx: 3, gauge: 0.024, wound: true },
  { voicingIdx: 2, gauge: 0.032, wound: true },
  { voicingIdx: 1, gauge: 0.042, wound: true },
  { voicingIdx: 0, gauge: 0.053, wound: true },
] as const;

const NUT_PCT = 4.2;
const END_PCT = 99.2;
const VIEW_H = 68;
const STRING_TOP = 9;
const STRING_GAP = (VIEW_H - STRING_TOP * 2) / 5;

interface StringFieldProps {
  /** Mic is live: strings take on a brighter nickel sheen (static, no infinite motion). */
  active: boolean;
  /** Changing chord symbol replays a one-shot strum sweep across the six strings. */
  pluckKey: string;
  /** Optional current voicing, rendered as fingertip markers on the neck. */
  voicing?: VoicingData | null;
  /** Active guitar tuning for left-of-nut TAB string labels (`e B G D A E` top-to-bottom). */
  tuning?: TuningId;
}

/**
 * Guitar-neck strip in standard Guitar TAB orientation (high `e` on top, low `E` on bottom)
 * with left-of-nut tuning labels, 12-TET nickel frets, pearl inlays, and fingertip markers.
 */
export const StringField: React.FC<StringFieldProps> = memo(({
  active,
  pluckKey,
  voicing = null,
  tuning = 'eadgbe',
}) => {
  const fretX = useMemo(() => {
    const raw = fretPositions(STRING_FIELD_FRETS);
    const last = raw[raw.length - 1];
    return raw.map((d) => NUT_PCT + (d / last) * (END_PCT - NUT_PCT));
  }, []);

  const tuningNotes = TUNING_META[tuning].notes; // ['E','A','D','G','B','e'] low->high
  const isChord = pluckKey !== 'N' && pluckKey !== '—' && pluckKey.trim() !== '';
  const capo = voicing?.capo ?? 0;

  const markers = useMemo(() => {
    if (!voicing || !isChord) return [];
    const res: { row: number; x: number; open: boolean }[] = [];
    voicing.frets.forEach((f, s) => {
      if (f < 0) return;
      const abs = f + capo;
      if (abs > STRING_FIELD_FRETS) return;
      const row = 5 - s; // TAB order: s=5 (high e) at row 0, s=0 (low E) at row 5
      if (f === 0) {
        res.push({ row, x: capo > 0 ? fretX[capo] - 1.1 : NUT_PCT * 0.45, open: true });
      } else {
        res.push({ row, x: (fretX[abs - 1] + fretX[abs]) / 2, open: false });
      }
    });
    return res;
  }, [voicing, isChord, capo, fretX]);

  const rowY = (row: number) => STRING_TOP + row * STRING_GAP;

  return (
    <div className={`string-field ${active ? 'is-live' : ''}`} aria-hidden="true">
      {/* Left-of-nut TAB string labels: high `e` on top down to low `E` on bottom */}
      <div className="sf-tuning-col">
        {TAB_STRINGS.map((st, row) => (
          <span
            key={`lbl-${row}`}
            className="sf-string-label mono"
            style={{ top: `${(rowY(row) / VIEW_H) * 100}%` }}
          >
            {tuningNotes[st.voicingIdx]}
          </span>
        ))}
      </div>

      <div className="sf-neck">

        {INLAY_FRETS.map((n) => {
          const mid = (fretX[n - 1] + fretX[n]) / 2;
          return n === 12 ? (
            <React.Fragment key={n}>
              <span className="sf-inlay" style={{ left: `${mid}%`, top: '30%' }} />
              <span className="sf-inlay" style={{ left: `${mid}%`, top: '70%' }} />
            </React.Fragment>
          ) : (
            <span key={n} className="sf-inlay" style={{ left: `${mid}%`, top: '50%' }} />
          );
        })}

        <svg className="sf-svg" viewBox={`0 0 100 ${VIEW_H}`} preserveAspectRatio="none" focusable="false">
          {/* Bone nut */}
          <rect className="sf-nut" x={NUT_PCT - 0.85} y={2} width={0.85} height={VIEW_H - 4} rx={0.25} />

          {/* Nickel-silver frets at true 12-TET spacing */}
          {fretX.slice(1).map((x, i) => (
            <line
              key={`f-${i}`}
              className={`sf-fret ${capo > 0 && i + 1 === capo ? 'is-capo' : ''}`}
              x1={x}
              y1={3}
              x2={x}
              y2={VIEW_H - 3}
              vectorEffect="non-scaling-stroke"
            />
          ))}

          {/* Six gauged strings in TAB order (thin high `e` top -> thick low `E` bottom) */}
          {TAB_STRINGS.map((st, row) => {
            const y = rowY(row);
            const px = 0.55 + st.gauge * 36;
            const strumOrder = 5 - row; // Down-strum hits low E first -> high e last
            return (
              <g key={`s-${row}`} className="sf-string-group" style={{ '--sf-i': strumOrder } as React.CSSProperties}>
                <line
                  className={`sf-string ${st.wound ? 'is-wound' : ''}`}
                  x1={0}
                  y1={y}
                  x2={100}
                  y2={y}
                  stroke={st.wound ? '#C29A5C' : '#D3D7DD'}
                  strokeWidth={px}
                  vectorEffect="non-scaling-stroke"
                />
                <line
                  className="sf-string-glint"
                  x1={0}
                  y1={y - px * 0.12}
                  x2={100}
                  y2={y - px * 0.12}
                  stroke={st.wound ? '#F6DDA6' : '#FFFFFF'}
                  strokeWidth={Math.max(0.5, px * 0.34)}
                  strokeDasharray={st.wound ? '1.2 1.3' : undefined}
                  vectorEffect="non-scaling-stroke"
                />
                {isChord && (
                  <path
                    key={pluckKey}
                    className="sf-vibe"
                    d={`M ${NUT_PCT} ${y} Q 52 ${y - 2.4 - (5 - row) * 0.14} 100 ${y} Q 52 ${y + 2.4 + (5 - row) * 0.14} ${NUT_PCT} ${y} Z`}
                    fill={st.wound ? '#E8C27A' : '#E9ECF0'}
                  />
                )}
              </g>
            );
          })}
        </svg>

        {markers.map((m) => (
          <span
            key={`m-${m.row}`}
            className={`sf-finger ${m.open ? 'is-open' : ''}`}
            style={{ left: `${m.x}%`, top: `${(rowY(m.row) / VIEW_H) * 100}%` }}
          />
        ))}
      </div>
    </div>
  );
});
