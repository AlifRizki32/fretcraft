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
  showChordName?: boolean;
}

/**
 * Clean, flat editorial Chord Tone Composition section:
 * - Single heading + quiet monospace formula (no pill badge, no duplicate chord title by default)
 * - Constituent notes highlighting Root and optional Slash Bass
 * - Flat 6-column string table (`S6 -> S1`) with hairline dividers instead of 6 nested cards.
 */
export const ChordCompositionPanel: React.FC<ChordCompositionPanelProps> = React.memo(({
  harteOrSymbol,
  state,
  bass,
  voicing,
  tuning,
  capo = 0,
  showChordName = false,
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

  const cleanFormula = composition.formula.replace(/\s*·\s*/g, ' - ');

  return (
    <section
      className="composition-section"
      data-testid="chord-composition-panel"
      aria-label={t('comp.title')}
    >
      <div className="comp-header">
        <div className="comp-title-group">
          <h2 className="section-title">{t('comp.title')}</h2>
          {showChordName && !composition.isNoChord && (
            <span className="comp-chord-inline">
              {composition.displaySymbol} ({locale === 'id' ? composition.qualityNameId : composition.qualityNameEn})
            </span>
          )}
        </div>
        {!composition.isNoChord && (
          <span className="comp-formula-text mono">
            {t('comp.formula')} {cleanFormula}
          </span>
        )}
      </div>

      {composition.isNoChord ? (
        <p className="quiet-empty-note">{t('comp.empty')}</p>
      ) : (
        <>
          <div className="comp-tones-row" data-testid="composition-tones">
            {composition.tones.map((tone) => (
              <span
                key={`${tone.note}-${tone.interval}`}
                className={`tone-chip ${tone.isRoot ? 'root' : ''} ${tone.isBass ? 'bass' : ''}`}
                title={locale === 'id' ? tone.roleId : tone.roleEn}
              >
                <span className="tone-note-name">{tone.note}</span>
                <span className="tone-interval mono">{tone.interval}</span>
                {tone.isBass && !tone.isRoot && <span className="tone-bass-tag mono">Bass</span>}
              </span>
            ))}
          </div>

          <div className="comp-strings-table" data-testid="composition-strings">
            {stringNotes.map((s) => (
              <div
                key={s.stringNumber}
                className={`string-note-cell ${s.muted ? 'muted' : ''} ${s.isRoot ? 'root' : ''}`}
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
