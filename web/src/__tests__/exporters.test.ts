import { describe, expect, it } from 'vitest';
import {
  buildJsonExport,
  buildLabExport,
  buildTxtChordChartExport,
  formatFretsCompact,
  sanitizeBaseFilename,
} from '../lib/exporters';
import type { StudioAnalysisResult } from '../types/fretcraft';

const MOCK_RESULT: StudioAnalysisResult = {
  fileName: 'Acoustic Demo (Take 1).wav',
  durationSec: 6.5,
  sampleRateHz: 48000,
  numFrames: 140,
  meanTuningCents: -4.2,
  tuning: 'eadgbe',
  profile: 'beginner',
  activeCapo: 2,
  totalVoicingCost: 3.45,
  segments: [
    {
      index: 0,
      startFrame: 0,
      durationFrames: 43,
      startSec: 0.0,
      endSec: 2.0,
      state: 0, // C:maj
      bass: 0,
      symbol: 'C',
      harte: 'C:maj',
      voicing: {
        state: 0,
        tuning: 'eadgbe',
        capo: 2,
        frets: [-1, 3, 2, 0, 1, 0],
        fingers: [0, 3, 2, 0, 1, 0],
        barre: 'none',
        is_open_anchor: true,
        span_mm: 52.4,
        cost_total: 1.12,
      },
    },
    {
      index: 1,
      startFrame: 43,
      durationFrames: 54,
      startSec: 2.0,
      endSec: 4.5,
      state: 22, // D:maj (2 * 11 + 0)
      bass: 6, // F# inversion
      symbol: 'D/F#',
      harte: 'D:maj/3',
      voicing: {
        state: 22,
        tuning: 'eadgbe',
        capo: 2,
        frets: [2, 0, 0, 2, 3, 2],
        fingers: [1, 0, 0, 2, 4, 3],
        barre: 'none',
        is_open_anchor: false,
        span_mm: 48.1,
        cost_total: 2.33,
      },
    },
    {
      index: 2,
      startFrame: 97,
      durationFrames: 43,
      startSec: 4.5,
      endSec: 6.5,
      state: 132, // N
      bass: null,
      symbol: 'N',
      harte: 'N',
      voicing: null,
    },
  ],
  autoCapo: {
    bestCapo: 2,
    bestObjective: 3.45,
    capoObjectives: Array.from({ length: 8 }, (_, c) => ({
      capo: c,
      objective: c === 2 ? 3.45 : 4.2 + c * 0.25,
    })),
    bestVoicings: [],
  },
  timings: {
    dspMs: 42.5,
    inferMs: 188.0,
    hsmmMs: 11.2,
    voicingMs: 6.4,
    totalMs: 248.1,
    rtf: 0.0382,
  },
};

const MOCK_META = {
  track: 'B' as const,
  precision: 'int8' as const,
  commitSha: 'a8a69a343e156ddd2557442330c398e3bf5876c1',
  license: 'MIT',
};

describe('exporters — .lab, .json, .txt', () => {
  it('generates standard Harte tab-separated .lab annotations', () => {
    const lab = buildLabExport(MOCK_RESULT);
    const lines = lab.trim().split('\n');
    expect(lines).toEqual([
      '0.0000\t2.0000\tC:maj',
      '2.0000\t4.5000\tD:maj/3',
      '4.5000\t6.5000\tN',
    ]);
  });

  it('generates valid structured .json export preserving voicings, capo, and model provenance', () => {
    const raw = buildJsonExport(MOCK_RESULT, MOCK_META);
    const parsed = JSON.parse(raw);
    expect(parsed.schema).toBe('fretcraft.studio.export.v1.2');
    expect(parsed.model.track).toBe('B');
    expect(parsed.model.hf_commit_sha).toBe(MOCK_META.commitSha);
    expect(parsed.guitar.active_capo).toBe(2);
    expect(parsed.guitar.capo_objectives).toHaveLength(8);
    expect(parsed.segments).toHaveLength(3);
    expect(parsed.segments[1].harte).toBe('D:maj/3');
    expect(parsed.segments[1].notes).toEqual(['D', 'F#', 'A']);
    expect(parsed.segments[1].intervals).toEqual(['R', '3', '5']);
    expect(parsed.segments[1].voicing.frets).toEqual([2, 0, 0, 2, 3, 2]);
    expect(parsed.segments[2].voicing).toBeNull();
  });

  it('generates readable .txt guitar chord chart with fret shapes, tones, and capo info', () => {
    const txt = buildTxtChordChartExport(MOCK_RESULT, MOCK_META);
    expect(txt).toContain('FretCraft Studio v1.2');
    expect(txt).toContain('Capo         : Fret 2 (Auto-Capo Best: Fret 2)');
    expect(txt).toContain('C:maj');
    expect(txt).toContain('C E G');
    expect(txt).toContain('x-3-2-0-1-0');
    expect(txt).toContain('D/F#');
    expect(txt).toContain('D F# A');
    expect(txt).toContain('2-0-0-2-3-2');
  });

  it('formats compact frets and sanitizes filenames cleanly', () => {
    expect(formatFretsCompact(null)).toBe('x-x-x-x-x-x');
    expect(sanitizeBaseFilename('My Song (Live #1).mp3')).toBe('My_Song_Live_1');
    expect(sanitizeBaseFilename('...')).toBe('fretcraft_chords');
  });
});
