/**
 * Deterministic Music-Theory Chord Tone Composition & Per-String Voicing Mapper.
 *
 * Parses all 133 Harte chord states + conditioned bass classes from `shared/chord_vocab.json`,
 * generates enharmonically accurate note spellings, scale-degree intervals/roles, and maps
 * active `VoicingSolver` / `LiveVoicingTracker` fret arrays to exact sounded notes + octaves
 * across all 5 supported guitar tunings and Capo `0..7`.
 */

import { NO_CHORD_STATE, NUM_QUALITIES, NUM_ROOTS, ROOT_NAMES, TUNING_META } from './chordMath';
import type { TuningId, VoicingData } from '../types/fretcraft';

export interface ChordTone {
  note: string;
  pitchClass: number;
  interval: string;
  roleId: string;
  roleEn: string;
  isRoot: boolean;
  isBass: boolean;
  isChordTone: boolean;
}

export interface StringNoteMapping {
  stringNumber: 6 | 5 | 4 | 3 | 2 | 1;
  openLabel: string;
  fret: number;
  absFret: number | null;
  muted: boolean;
  midi: number | null;
  note: string | null;
  noteWithOctave: string | null;
  interval: string | null;
  isRoot: boolean;
  isBass: boolean;
}

export interface ChordComposition {
  isNoChord: boolean;
  displaySymbol: string;
  harte: string;
  rootNote: string | null;
  bassNote: string | null;
  quality: string;
  qualityNameEn: string;
  qualityNameId: string;
  formula: string;
  tones: ChordTone[];
  isSlash: boolean;
}

export const TUNING_OPEN_MIDI: Record<TuningId, readonly [number, number, number, number, number, number]> = {
  eadgbe: [40, 45, 50, 55, 59, 64],
  drop_d: [38, 45, 50, 55, 59, 64],
  eb_standard: [39, 44, 49, 54, 58, 63],
  dadgad: [38, 45, 50, 55, 57, 62],
  open_g: [38, 43, 50, 55, 59, 62],
};

interface IntervalSpec {
  semitones: number;
  letterStep: number;
  interval: string;
  roleId: string;
  roleEn: string;
}

interface QualityTheorySpec {
  harte: string;
  suffix: string;
  nameEn: string;
  nameId: string;
  formula: string;
  intervals: readonly IntervalSpec[];
}

export const QUALITY_THEORY: Record<string, QualityTheorySpec> = {
  maj: {
    harte: 'maj',
    suffix: '',
    nameEn: 'Major Triad',
    nameId: 'Mayor (Triad)',
    formula: '1 · 3 · 5',
    intervals: [
      { semitones: 0, letterStep: 0, interval: 'R', roleId: 'Root', roleEn: 'Root' },
      { semitones: 4, letterStep: 2, interval: '3', roleId: 'Terts Mayor', roleEn: 'Major 3rd' },
      { semitones: 7, letterStep: 4, interval: '5', roleId: 'Kuint Murni', roleEn: 'Perfect 5th' },
    ],
  },
  min: {
    harte: 'min',
    suffix: 'm',
    nameEn: 'Minor Triad',
    nameId: 'Minor (Triad)',
    formula: '1 · b3 · 5',
    intervals: [
      { semitones: 0, letterStep: 0, interval: 'R', roleId: 'Root', roleEn: 'Root' },
      { semitones: 3, letterStep: 2, interval: 'b3', roleId: 'Terts Minor', roleEn: 'Minor 3rd' },
      { semitones: 7, letterStep: 4, interval: '5', roleId: 'Kuint Murni', roleEn: 'Perfect 5th' },
    ],
  },
  '7': {
    harte: '7',
    suffix: '7',
    nameEn: 'Dominant 7th',
    nameId: 'Dominan 7',
    formula: '1 · 3 · 5 · b7',
    intervals: [
      { semitones: 0, letterStep: 0, interval: 'R', roleId: 'Root', roleEn: 'Root' },
      { semitones: 4, letterStep: 2, interval: '3', roleId: 'Terts Mayor', roleEn: 'Major 3rd' },
      { semitones: 7, letterStep: 4, interval: '5', roleId: 'Kuint Murni', roleEn: 'Perfect 5th' },
      { semitones: 10, letterStep: 6, interval: 'b7', roleId: 'Septim Minor', roleEn: 'Minor 7th' },
    ],
  },
  maj7: {
    harte: 'maj7',
    suffix: 'maj7',
    nameEn: 'Major 7th',
    nameId: 'Mayor 7',
    formula: '1 · 3 · 5 · 7',
    intervals: [
      { semitones: 0, letterStep: 0, interval: 'R', roleId: 'Root', roleEn: 'Root' },
      { semitones: 4, letterStep: 2, interval: '3', roleId: 'Terts Mayor', roleEn: 'Major 3rd' },
      { semitones: 7, letterStep: 4, interval: '5', roleId: 'Kuint Murni', roleEn: 'Perfect 5th' },
      { semitones: 11, letterStep: 6, interval: '7', roleId: 'Septim Mayor', roleEn: 'Major 7th' },
    ],
  },
  min7: {
    harte: 'min7',
    suffix: 'm7',
    nameEn: 'Minor 7th',
    nameId: 'Minor 7',
    formula: '1 · b3 · 5 · b7',
    intervals: [
      { semitones: 0, letterStep: 0, interval: 'R', roleId: 'Root', roleEn: 'Root' },
      { semitones: 3, letterStep: 2, interval: 'b3', roleId: 'Terts Minor', roleEn: 'Minor 3rd' },
      { semitones: 7, letterStep: 4, interval: '5', roleId: 'Kuint Murni', roleEn: 'Perfect 5th' },
      { semitones: 10, letterStep: 6, interval: 'b7', roleId: 'Septim Minor', roleEn: 'Minor 7th' },
    ],
  },
  hdim7: {
    harte: 'hdim7',
    suffix: 'm7b5',
    nameEn: 'Half-Diminished 7th',
    nameId: 'Setengah Diminished (m7b5)',
    formula: '1 · b3 · b5 · b7',
    intervals: [
      { semitones: 0, letterStep: 0, interval: 'R', roleId: 'Root', roleEn: 'Root' },
      { semitones: 3, letterStep: 2, interval: 'b3', roleId: 'Terts Minor', roleEn: 'Minor 3rd' },
      { semitones: 6, letterStep: 4, interval: 'b5', roleId: 'Kuint Diminished', roleEn: 'Diminished 5th' },
      { semitones: 10, letterStep: 6, interval: 'b7', roleId: 'Septim Minor', roleEn: 'Minor 7th' },
    ],
  },
  dim: {
    harte: 'dim',
    suffix: 'dim',
    nameEn: 'Diminished Triad',
    nameId: 'Diminished',
    formula: '1 · b3 · b5',
    intervals: [
      { semitones: 0, letterStep: 0, interval: 'R', roleId: 'Root', roleEn: 'Root' },
      { semitones: 3, letterStep: 2, interval: 'b3', roleId: 'Terts Minor', roleEn: 'Minor 3rd' },
      { semitones: 6, letterStep: 4, interval: 'b5', roleId: 'Kuint Diminished', roleEn: 'Diminished 5th' },
    ],
  },
  aug: {
    harte: 'aug',
    suffix: 'aug',
    nameEn: 'Augmented Triad',
    nameId: 'Augmented',
    formula: '1 · 3 · #5',
    intervals: [
      { semitones: 0, letterStep: 0, interval: 'R', roleId: 'Root', roleEn: 'Root' },
      { semitones: 4, letterStep: 2, interval: '3', roleId: 'Terts Mayor', roleEn: 'Major 3rd' },
      { semitones: 8, letterStep: 4, interval: '#5', roleId: 'Kuint Augmented', roleEn: 'Augmented 5th' },
    ],
  },
  sus2: {
    harte: 'sus2',
    suffix: 'sus2',
    nameEn: 'Suspended 2nd',
    nameId: 'Suspended 2 (sus2)',
    formula: '1 · 2 · 5',
    intervals: [
      { semitones: 0, letterStep: 0, interval: 'R', roleId: 'Root', roleEn: 'Root' },
      { semitones: 2, letterStep: 1, interval: '2', roleId: 'Sekon Mayor', roleEn: 'Major 2nd' },
      { semitones: 7, letterStep: 4, interval: '5', roleId: 'Kuint Murni', roleEn: 'Perfect 5th' },
    ],
  },
  sus4: {
    harte: 'sus4',
    suffix: 'sus4',
    nameEn: 'Suspended 4th',
    nameId: 'Suspended 4 (sus4)',
    formula: '1 · 4 · 5',
    intervals: [
      { semitones: 0, letterStep: 0, interval: 'R', roleId: 'Root', roleEn: 'Root' },
      { semitones: 5, letterStep: 3, interval: '4', roleId: 'Kuart Murni', roleEn: 'Perfect 4th' },
      { semitones: 7, letterStep: 4, interval: '5', roleId: 'Kuint Murni', roleEn: 'Perfect 5th' },
    ],
  },
  '5': {
    harte: '5',
    suffix: '5',
    nameEn: 'Power Chord (5th)',
    nameId: 'Power Chord (5)',
    formula: '1 · 5',
    intervals: [
      { semitones: 0, letterStep: 0, interval: 'R', roleId: 'Root', roleEn: 'Root' },
      { semitones: 7, letterStep: 4, interval: '5', roleId: 'Kuint Murni', roleEn: 'Perfect 5th' },
    ],
  },
};

const LETTERS = ['C', 'D', 'E', 'F', 'G', 'A', 'B'] as const;
const LETTER_PC: Record<(typeof LETTERS)[number], number> = {
  C: 0,
  D: 2,
  E: 4,
  F: 5,
  G: 7,
  A: 9,
  B: 11,
};

const SHARP_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const;
const FLAT_NAMES = ['C', 'Db', 'D', 'Eb', 'E', 'F', 'Gb', 'G', 'Ab', 'A', 'Bb', 'B'] as const;

const ROOT_NOTE_PC: Record<string, number> = {
  C: 0,
  'B#': 0,
  'C#': 1,
  Db: 1,
  D: 2,
  'D#': 3,
  Eb: 3,
  E: 4,
  Fb: 4,
  F: 5,
  'E#': 5,
  'F#': 6,
  Gb: 6,
  G: 7,
  'G#': 8,
  Ab: 8,
  A: 9,
  'A#': 10,
  Bb: 10,
  B: 11,
  Cb: 11,
};

const DEGREE_MAP: Record<string, { semitones: number; step: number; label: string }> = {
  '1': { semitones: 0, step: 0, label: '1' },
  R: { semitones: 0, step: 0, label: 'R' },
  b2: { semitones: 1, step: 1, label: 'b2' },
  '2': { semitones: 2, step: 1, label: '2' },
  '#2': { semitones: 3, step: 1, label: '#2' },
  b3: { semitones: 3, step: 2, label: 'b3' },
  '3': { semitones: 4, step: 2, label: '3' },
  '4': { semitones: 5, step: 3, label: '4' },
  '#4': { semitones: 6, step: 3, label: '#4' },
  b5: { semitones: 6, step: 4, label: 'b5' },
  '5': { semitones: 7, step: 4, label: '5' },
  '#5': { semitones: 8, step: 4, label: '#5' },
  b6: { semitones: 8, step: 5, label: 'b6' },
  '6': { semitones: 9, step: 5, label: '6' },
  bb7: { semitones: 9, step: 6, label: 'bb7' },
  b7: { semitones: 10, step: 6, label: 'b7' },
  '7': { semitones: 11, step: 6, label: '7' },
};

const SYMBOL_QUAL_ALIAS: Record<string, string> = {
  '': 'maj',
  maj: 'maj',
  m: 'min',
  min: 'min',
  '7': '7',
  maj7: 'maj7',
  m7: 'min7',
  min7: 'min7',
  m7b5: 'hdim7',
  hdim7: 'hdim7',
  dim: 'dim',
  aug: 'aug',
  sus2: 'sus2',
  sus4: 'sus4',
  '5': '5',
};

function normalizeRootSpelling(rootStr: string, quality: string, explicitAccidental: boolean): string {
  const pc = ROOT_NOTE_PC[rootStr];
  if (pc === undefined) return 'C';

  // If caller already gave e.g. Bb or F# and it doesn't force double-accidentals, keep unless impossible
  if (explicitAccidental) {
    if (rootStr === 'A#' && ['maj', '7', 'maj7', 'aug', 'sus2', 'sus4', '5'].includes(quality)) {
      return 'Bb';
    }
    if (rootStr === 'D#' && ['maj', '7', 'maj7', 'aug'].includes(quality)) {
      return 'Eb';
    }
    if (rootStr === 'G#' && ['maj', '7', 'maj7', 'aug'].includes(quality)) {
      return 'Ab';
    }
    return rootStr;
  }

  // Standard canonical sharp -> clean enharmonic mapping avoiding double sharps/flats
  if (pc === 10) return 'Bb';
  if (pc === 3) return quality === 'min' || quality === 'dim' ? 'D#' : 'Eb';
  if (pc === 8) return quality === 'min' || quality === 'min7' || quality === 'hdim7' ? 'G#' : 'Ab';
  if (pc === 1) return quality === 'maj' || quality === 'maj7' || quality === 'sus2' || quality === 'sus4' ? 'Db' : 'C#';
  if (pc === 6) return 'F#';
  return SHARP_NAMES[pc];
}

function spellNoteFromRoot(rootName: string, letterStep: number, targetPc: number): string {
  const baseLetter = rootName[0] as (typeof LETTERS)[number];
  const baseIdx = LETTERS.indexOf(baseLetter);
  const letter = LETTERS[(baseIdx + letterStep) % 7];
  const naturalPc = LETTER_PC[letter];
  let diff = (targetPc - naturalPc + 12) % 12;
  if (diff > 6) diff -= 12;

  if (diff === 0) return letter;
  if (diff === 1) return `${letter}#`;
  if (diff === -1) return `${letter}b`;
  if (diff === 2) return `${letter}##`;
  if (diff === -2) return `${letter}bb`;
  return FLAT_NAMES[targetPc];
}

function hasDoubleAccidental(tones: ChordTone[]): boolean {
  return tones.some((t) => t.note.includes('##') || t.note.includes('bb'));
}

function parseChordInput(
  harteOrSymbol: string,
  state?: number | null,
  bassPc?: number | null
): {
  isNoChord: boolean;
  rootName: string;
  rootPc: number;
  quality: string;
  explicitAccidental: boolean;
  explicitBassPc: number | null;
  explicitBassDegree: { semitones: number; step: number; label: string } | null;
} {
  const trimmed = (harteOrSymbol || '').trim();
  if (trimmed === 'N' || trimmed === '—' || trimmed === '' || state === NO_CHORD_STATE) {
    if (typeof state === 'number' && state >= 0 && state < NO_CHORD_STATE) {
      // Recover from state index even if symbol string was empty
    } else {
      return {
        isNoChord: true,
        rootName: 'N',
        rootPc: -1,
        quality: 'N',
        explicitAccidental: false,
        explicitBassPc: null,
        explicitBassDegree: null,
      };
    }
  }

  // Prefer parsing string if valid Harte/symbol, else fall back to state index
  if (trimmed && trimmed !== 'N' && trimmed !== '—') {
    const slashSplit = trimmed.split('/');
    const head = slashSplit[0];
    const slashPart = slashSplit[1];

    let rootToken = '';
    let qualToken = 'maj';
    let explicitAcc = false;

    if (head.includes(':')) {
      const [r, q] = head.split(':');
      rootToken = r;
      qualToken = q || 'maj';
      explicitAcc = r.includes('#') || r.includes('b');
    } else {
      const m = /^([A-G](?:#|b)?)(.*)$/.exec(head);
      if (m) {
        rootToken = m[1];
        qualToken = SYMBOL_QUAL_ALIAS[m[2]] ?? (m[2] || 'maj');
        explicitAcc = m[1].includes('#') || m[1].includes('b');
      }
    }

    const rPc = ROOT_NOTE_PC[rootToken];
    if (rPc !== undefined && QUALITY_THEORY[qualToken]) {
      let expBassPc: number | null = null;
      let expBassDeg: { semitones: number; step: number; label: string } | null = null;
      if (slashPart) {
        if (DEGREE_MAP[slashPart]) {
          expBassDeg = DEGREE_MAP[slashPart];
          expBassPc = (rPc + expBassDeg.semitones) % 12;
        } else if (ROOT_NOTE_PC[slashPart] !== undefined) {
          expBassPc = ROOT_NOTE_PC[slashPart];
        }
      } else if (typeof bassPc === 'number' && bassPc >= 0 && bassPc < NUM_ROOTS) {
        expBassPc = bassPc;
      }

      return {
        isNoChord: false,
        rootName: rootToken,
        rootPc: rPc,
        quality: qualToken,
        explicitAccidental: explicitAcc,
        explicitBassPc: expBassPc,
        explicitBassDegree: expBassDeg,
      };
    }
  }

  if (typeof state === 'number' && state >= 0 && state < NO_CHORD_STATE) {
    const rPc = Math.floor(state / NUM_QUALITIES);
    const qIdx = state % NUM_QUALITIES;
    const keys = Object.keys(QUALITY_THEORY);
    const qKey = keys[qIdx] ?? 'maj';
    return {
      isNoChord: false,
      rootName: ROOT_NAMES[rPc],
      rootPc: rPc,
      quality: qKey,
      explicitAccidental: false,
      explicitBassPc: typeof bassPc === 'number' && bassPc >= 0 && bassPc < NUM_ROOTS ? bassPc : null,
      explicitBassDegree: null,
    };
  }

  return {
    isNoChord: true,
    rootName: 'N',
    rootPc: -1,
    quality: 'N',
    explicitAccidental: false,
    explicitBassPc: null,
    explicitBassDegree: null,
  };
}

/** Computes complete music-theory chord tone composition for any Harte label, symbol, or state. */
export function analyzeChordComposition(
  harteOrSymbol: string,
  state?: number | null,
  bassPc?: number | null
): ChordComposition {
  const parsed = parseChordInput(harteOrSymbol, state, bassPc);
  if (parsed.isNoChord) {
    return {
      isNoChord: true,
      displaySymbol: 'N',
      harte: 'N',
      rootNote: null,
      bassNote: null,
      quality: 'N',
      qualityNameEn: 'No Chord',
      qualityNameId: 'Tidak Ada Akor',
      formula: '—',
      tones: [],
      isSlash: false,
    };
  }

  const spec = QUALITY_THEORY[parsed.quality] ?? QUALITY_THEORY.maj;
  let rootSpelling = normalizeRootSpelling(parsed.rootName, spec.harte, parsed.explicitAccidental);

  const buildTones = (rName: string): ChordTone[] =>
    spec.intervals.map((iv) => {
      const pc = (parsed.rootPc + iv.semitones) % 12;
      return {
        note: spellNoteFromRoot(rName, iv.letterStep, pc),
        pitchClass: pc,
        interval: iv.interval,
        roleId: iv.roleId,
        roleEn: iv.roleEn,
        isRoot: iv.interval === 'R',
        isBass: false,
        isChordTone: true,
      };
    });

  let tones = buildTones(rootSpelling);
  if (hasDoubleAccidental(tones)) {
    const altRoot = SHARP_NAMES[parsed.rootPc] === rootSpelling
      ? FLAT_NAMES[parsed.rootPc]
      : SHARP_NAMES[parsed.rootPc];
    const altTones = buildTones(altRoot);
    if (!hasDoubleAccidental(altTones)) {
      rootSpelling = altRoot;
      tones = altTones;
    }
  }

  // Resolve slash/inversion bass note if present
  const effectiveBassPc =
    parsed.explicitBassPc !== null && parsed.explicitBassPc >= 0 && parsed.explicitBassPc < 12
      ? parsed.explicitBassPc
      : parsed.rootPc;
  const isSlash = effectiveBassPc !== parsed.rootPc;
  let bassNote = rootSpelling;

  const matchingTone = tones.find((t) => t.pitchClass === effectiveBassPc);
  if (matchingTone) {
    matchingTone.isBass = true;
    bassNote = matchingTone.note;
  } else if (isSlash) {
    if (parsed.explicitBassDegree) {
      bassNote = spellNoteFromRoot(rootSpelling, parsed.explicitBassDegree.step, effectiveBassPc);
      if (bassNote.includes('##') || bassNote.includes('bb')) {
        bassNote = rootSpelling.includes('b') ? FLAT_NAMES[effectiveBassPc] : SHARP_NAMES[effectiveBassPc];
      }
    } else {
      bassNote = rootSpelling.includes('b') ? FLAT_NAMES[effectiveBassPc] : SHARP_NAMES[effectiveBassPc];
    }
    tones.push({
      note: bassNote,
      pitchClass: effectiveBassPc,
      interval: parsed.explicitBassDegree ? `Bass (${parsed.explicitBassDegree.label})` : 'Bass',
      roleId: 'Bas Inversi / Slash',
      roleEn: 'Slash Bass',
      isRoot: false,
      isBass: true,
      isChordTone: false,
    });
  }

  const baseSymbol = `${rootSpelling}${spec.suffix}`;
  const displaySymbol = isSlash ? `${baseSymbol}/${bassNote}` : baseSymbol;
  const bassDegForHarte = (() => {
    if (!isSlash) return '';
    if (parsed.explicitBassDegree) return `/${parsed.explicitBassDegree.label}`;
    const rel = (effectiveBassPc - parsed.rootPc + 12) % 12;
    const matchEntry = Object.entries(DEGREE_MAP).find(([, v]) => v.semitones === rel);
    return matchEntry ? `/${matchEntry[0]}` : '';
  })();

  return {
    isNoChord: false,
    displaySymbol,
    harte: `${rootSpelling}:${spec.harte}${bassDegForHarte}`,
    rootNote: rootSpelling,
    bassNote,
    quality: spec.harte,
    qualityNameEn: spec.nameEn,
    qualityNameId: spec.nameId,
    formula: spec.formula,
    tones,
    isSlash,
  };
}

/**
 * Maps an active 6-string guitar voicing array (`frets[0..5]` from string 6 -> 1) + active tuning
 * + Capo (`0..7`) onto exact MIDI pitches, note names with octaves, and harmonic interval roles.
 */
export function mapVoicingToStringNotes(
  voicing: VoicingData | null,
  tuning: TuningId,
  capo: number,
  composition: ChordComposition
): StringNoteMapping[] {
  const openMidi = TUNING_OPEN_MIDI[tuning];
  const openLabels = TUNING_META[tuning].notes;
  const activeCapo = voicing ? voicing.capo : capo;
  const preferFlats = composition.rootNote?.includes('b') || tuning === 'eb_standard';

  return ([0, 1, 2, 3, 4, 5] as const).map((idx) => {
    const stringNumber = (6 - idx) as 6 | 5 | 4 | 3 | 2 | 1;
    const openLabel = openLabels[idx];
    if (!voicing || composition.isNoChord) {
      return {
        stringNumber,
        openLabel,
        fret: -1,
        absFret: null,
        muted: true,
        midi: null,
        note: null,
        noteWithOctave: null,
        interval: null,
        isRoot: false,
        isBass: false,
      };
    }

    const relFret = voicing.frets[idx];
    if (relFret < 0) {
      return {
        stringNumber,
        openLabel,
        fret: -1,
        absFret: null,
        muted: true,
        midi: null,
        note: null,
        noteWithOctave: null,
        interval: null,
        isRoot: false,
        isBass: false,
      };
    }

    const absFret = activeCapo + relFret;
    const midi = openMidi[idx] + absFret;
    const pc = ((midi % 12) + 12) % 12;
    const octave = Math.floor(midi / 12) - 1;
    const matchedTone = composition.tones.find((t) => t.pitchClass === pc);
    const note = matchedTone ? matchedTone.note : preferFlats ? FLAT_NAMES[pc] : SHARP_NAMES[pc];

    return {
      stringNumber,
      openLabel,
      fret: relFret,
      absFret,
      muted: false,
      midi,
      note,
      noteWithOctave: `${note}${octave}`,
      interval: matchedTone ? matchedTone.interval : null,
      isRoot: Boolean(matchedTone?.isRoot),
      isBass: Boolean(matchedTone?.isBass),
    };
  });
}
