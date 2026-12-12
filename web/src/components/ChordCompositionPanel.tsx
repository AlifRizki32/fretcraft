import React, { useMemo } from 'react';
import { useI18n } from '../i18n/I18nContext';
import { analyzeChordComposition, mapVoicingToStringNotes } from '../lib/chordTheory';
import type { TuningId, VoicingData } from '../types/fretcraft';

interface ChordCompositionPanelProps {
  harteOrSymbol: string;
  state?: number | null;
  bass?: number | null;
  voicing: VoicingData | null;
  tuning: TuningId;
  capo?: number;
}

/**
 * Brushed Brass Hardware Plate displaying full Chord Tone Composition:
 * - Quality formula (`1 · 3 · 5`, `1 · b3 · 5 · b7`, ...)
 * - Constituent chord tone pills highlighting Root (`R`) and inversion/slash Bass
 * - Per-string sounded note + octave mapping (`Senar 6 -> 1`) synced to active tuning & Capo.
 */
export const ChordCompositionPanel: React.FC<ChordCompositionPanelProps> = ({
  harteOrSymbol,
  state,
  bass,
  voicing,
  tuning,
  capo = 0,
}) => {
  const { locale, t } = useI18n();

  const composition = useMemo(
    () => analyzeChordComposition(harteOrSymbol, state, bass),
    [harteOrSymbol, state, bass]
  );

  const stringNotes = useMemo(
    () => mapVoicingToStringNotes(voicing, tuning, capo, composition),
    [voicing, tuning, capo, composition]
  );

  return (
    <section className="brass-plate" data-testid="chord-composition-panel" aria-label={t('comp.title')}>
      <span className="rivet rivet-tl" aria-hidden="true" />
      <span className="rivet rivet-tr" aria-hidden="true" />
      <span className="rivet rivet-bl" aria-hidden="true" />
      <span className="rivet rivet-br" aria-hidden="true" />

      <div className="comp-header">
        <div>
          <div className="micro-label-dark">{t('comp.title')}</div>
          <div className="comp-chord-name">
            {composition.isNoChord
              ? '—'
              : `${composition.displaySymbol} · ${
                  locale === 'id' ? composition.qualityNameId : composition.qualityNameEn
                }`}
          </div>
        </div>
        {!composition.isNoChord && (
          <span className="badge badge-dark-solid mono">
            {t('comp.formula')}: {composition.formula}
          </span>
        )}
      </div>

      {composition.isNoChord ? (
        <p style={{ margin: '4px 0 0', fontSize: '0.82rem', fontWeight: 700, color: '#4B3513' }}>
          {t('comp.empty')}
        </p>
      ) : (
        <>
          <div className="comp-tones-row" data-testid="composition-tones">
            {composition.tones.map((tone) => (
              <span
                key={`${tone.note}-${tone.interval}`}
                className={`tone-pill ${tone.isRoot ? 'root' : ''} ${tone.isBass ? 'bass' : ''}`}
                title={locale === 'id' ? tone.roleId : tone.roleEn}
              >
                <span>{tone.note}</span>
                <span className="tone-interval mono">{tone.interval}</span>
                {tone.isBass && (
                  <span className="tone-interval mono" style={{ background: '#7C4F10', color: '#FAF0CA' }}>
                    BASS
                  </span>
                )}
              </span>
            ))}
          </div>

          <div className="micro-label-dark" style={{ marginBottom: 6 }}>
            {t('comp.perString')}
          </div>
          <div className="comp-strings-grid" data-testid="composition-strings">
            {stringNotes.map((s) => (
              <div
                key={s.stringNumber}
                className={`string-note-slot ${s.muted ? 'muted' : ''} ${s.isRoot ? 'root' : ''}`}
              >
                <span className="mono" style={{ fontSize: '0.64rem', fontWeight: 800, color: '#5B411C' }}>
                  S{s.stringNumber} ({s.openLabel})
                </span>
                <strong className="mono" style={{ fontSize: '0.82rem', color: '#1A120B' }}>
                  {s.muted ? 'X' : s.noteWithOctave}
                </strong>
                <span className="mono" style={{ fontSize: '0.62rem', fontWeight: 700, color: '#4B3513' }}>
                  {s.muted
                    ? t('comp.muted')
                    : s.fret === 0
                      ? `${t('comp.open')} [${s.interval ?? '·'}]`
                      : `f${s.absFret} [${s.interval ?? '·'}]`}
                </span>
              </div>
            ))}
          </div>
        </>
      )}
    </section>
  );
};
