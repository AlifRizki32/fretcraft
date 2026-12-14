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
 * Minimalist Dark Obsidian + Satin Champagne Accent card displaying Chord Tone Composition:
 * - Chord name + clean formula (`1 · 3 · 5`)
 * - Constituent note pills highlighting Root (`R`) and slash/inversion Bass
 * - Per-string sounded note + octave mapping (`S6 -> S1`) synced to tuning & Capo.
 */
export const ChordCompositionPanel: React.FC<ChordCompositionPanelProps> = React.memo(({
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
    <section
      className="calm-card-brass-top"
      data-testid="chord-composition-panel"
      aria-label={t('comp.title')}
    >
      <div className="comp-header">
        <div>
          <div className="micro-label">{t('comp.title')}</div>
          <div className="comp-chord-name">
            {composition.isNoChord
              ? '—'
              : `${composition.displaySymbol} · ${
                  locale === 'id' ? composition.qualityNameId : composition.qualityNameEn
                }`}
          </div>
        </div>
        {!composition.isNoChord && (
          <span className="badge badge-blue mono">
            {t('comp.formula')}: {composition.formula}
          </span>
        )}
      </div>

      {composition.isNoChord ? (
        <p style={{ margin: '2px 0 0', fontSize: '0.82rem', color: 'var(--ivory-muted)' }}>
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
                {tone.isBass && <span className="tone-bass-tag mono">BASS</span>}
              </span>
            ))}
          </div>

          <div className="micro-label" style={{ marginBottom: 7 }}>
            {t('comp.perString')}
          </div>
          <div className="comp-strings-grid" data-testid="composition-strings">
            {stringNotes.map((s) => (
              <div
                key={s.stringNumber}
                className={`string-note-slot ${s.muted ? 'muted' : ''} ${s.isRoot ? 'root' : ''}`}
              >
                <span className="string-slot-open mono">
                  S{s.stringNumber} ({s.openLabel})
                </span>
                <strong className="string-slot-note mono">
                  {s.muted ? 'X' : s.noteWithOctave}
                </strong>
                <span className="string-slot-pos mono">
                  {s.muted
                    ? t('comp.muted')
                    : s.fret === 0
                      ? t('comp.open')
                      : `Fret ${s.absFret}`}
                </span>
              </div>
            ))}
          </div>
        </>
      )}
    </section>
  );
});
