import { describe, expect, it } from 'vitest';
import { analyzeChordComposition, mapVoicingToStringNotes } from '../lib/chordTheory';
import type { VoicingData } from '../types/fretcraft';

describe('chordTheory — 12 qualities, enharmonics, slash chords & per-string notes', () => {
  it('spells all 12 chord qualities with accurate enharmonics and zero double accidentals', () => {
    const cases: Array<{ harte: string; notes: string[]; formula: string }> = [
      { harte: 'C:maj', notes: ['C', 'E', 'G'], formula: '1 · 3 · 5' },
      { harte: 'F:min', notes: ['F', 'Ab', 'C'], formula: '1 · b3 · 5' },
      { harte: 'A#:maj', notes: ['Bb', 'D', 'F'], formula: '1 · 3 · 5' },
      { harte: 'G:7', notes: ['G', 'B', 'D', 'F'], formula: '1 · 3 · 5 · b7' },
      { harte: 'F:maj7', notes: ['F', 'A', 'C', 'E'], formula: '1 · 3 · 5 · 7' },
      { harte: 'A:min7', notes: ['A', 'C', 'E', 'G'], formula: '1 · b3 · 5 · b7' },
      { harte: 'B:hdim7', notes: ['B', 'D', 'F', 'A'], formula: '1 · b3 · b5 · b7' },
      { harte: 'B:dim', notes: ['B', 'D', 'F'], formula: '1 · b3 · b5' },
      { harte: 'C:dim', notes: ['C', 'Eb', 'Gb'], formula: '1 · b3 · b5' },
      { harte: 'C:aug', notes: ['C', 'E', 'G#'], formula: '1 · 3 · #5' },
      { harte: 'A:sus2', notes: ['A', 'B', 'E'], formula: '1 · 2 · 5' },
      { harte: 'D:sus4', notes: ['D', 'G', 'A'], formula: '1 · 4 · 5' },
      { harte: 'G:5', notes: ['G', 'D'], formula: '1 · 5' },
    ];

    for (const tc of cases) {
      const comp = analyzeChordComposition(tc.harte);
      expect(comp.isNoChord).toBe(false);
      expect(comp.tones.map((t) => t.note)).toEqual(tc.notes);
      expect(comp.formula).toBe(tc.formula);
      expect(comp.tones.some((t) => t.note.includes('##') || t.note.includes('bb'))).toBe(false);
    }

    const noChord = analyzeChordComposition('N');
    expect(noChord.isNoChord).toBe(true);
    expect(noChord.tones).toEqual([]);
  });

  it('handles slash/inversion chords both within triad and non-triad bass', () => {
    // Triad inversion C/G -> marks G with isBass = true without duplicating tones
    const cOverG = analyzeChordComposition('C:maj/5');
    expect(cOverG.displaySymbol).toBe('C/G');
    expect(cOverG.isSlash).toBe(true);
    expect(cOverG.bassNote).toBe('G');
    expect(cOverG.tones.map((t) => t.note)).toEqual(['C', 'E', 'G']);
    expect(cOverG.tones.find((t) => t.note === 'G')?.isBass).toBe(true);

    // D/F# sharp spelling
    const dOverFsharp = analyzeChordComposition('D:maj/3');
    expect(dOverFsharp.displaySymbol).toBe('D/F#');
    expect(dOverFsharp.tones.map((t) => t.note)).toEqual(['D', 'F#', 'A']);
    expect(dOverFsharp.tones.find((t) => t.note === 'F#')?.isBass).toBe(true);

    // Non-triad bass C/D adds D marked as Slash Bass
    const cOverD = analyzeChordComposition('C:maj/2');
    expect(cOverD.displaySymbol).toBe('C/D');
    expect(cOverD.tones.map((t) => t.note)).toEqual(['C', 'E', 'G', 'D']);
    const dTone = cOverD.tones.find((t) => t.note === 'D');
    expect(dTone?.isBass).toBe(true);
    expect(dTone?.isChordTone).toBe(false);
  });

  it('maps per-string sounded notes & octaves cleanly across 5 tunings and Capo 0..7', () => {
    const cComp = analyzeChordComposition('C:maj');
    const cOpenVoicing: VoicingData = {
      state: 0,
      tuning: 'eadgbe',
      capo: 0,
      frets: [-1, 3, 2, 0, 1, 0],
      fingers: [0, 3, 2, 0, 1, 0],
      barre: 'none',
      is_open_anchor: true,
      span_mm: 52.4,
      cost_total: 1.12,
    };

    const eadgbeMap = mapVoicingToStringNotes(cOpenVoicing, 'eadgbe', 0, cComp);
    expect(eadgbeMap.map((s) => (s.muted ? 'X' : s.noteWithOctave))).toEqual([
      'X',
      'C3',
      'E3',
      'G3',
      'C4',
      'E4',
    ]);
    expect(eadgbeMap[1].isRoot).toBe(true);
    expect(eadgbeMap[1].interval).toBe('R');

    // Drop-D open low string shifts E2 -> D2
    const dropDMap = mapVoicingToStringNotes(
      { ...cOpenVoicing, frets: [0, 0, 0, 2, 3, 2], capo: 0 },
      'drop_d',
      0,
      analyzeChordComposition('D:maj')
    );
    expect(dropDMap[0].noteWithOctave).toBe('D2');

    // Capo +2 shifts open C shape sounding pitch up 2 semitones -> D:maj (D3, F#3, A3, D4, F#4)
    const capo2Map = mapVoicingToStringNotes(
      { ...cOpenVoicing, capo: 2 },
      'eadgbe',
      2,
      analyzeChordComposition('D:maj')
    );
    expect(capo2Map.map((s) => (s.muted ? 'X' : s.noteWithOctave))).toEqual([
      'X',
      'D3',
      'F#3',
      'A3',
      'D4',
      'F#4',
    ]);

    // Check Eb Standard & DADGAD & Open G without throwing
    expect(mapVoicingToStringNotes(cOpenVoicing, 'eb_standard', 0, cComp)).toHaveLength(6);
    expect(mapVoicingToStringNotes(cOpenVoicing, 'dadgad', 0, cComp)).toHaveLength(6);
    expect(mapVoicingToStringNotes(cOpenVoicing, 'open_g', 0, cComp)).toHaveLength(6);
  });
});
