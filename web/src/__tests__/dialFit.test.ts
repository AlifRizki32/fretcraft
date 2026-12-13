import { describe, expect, it } from 'vitest';
import { chordFontScale } from '../lib/dialFit';

describe('dialFit — Auto-fit chord font scaling', () => {
  it('returns 1 for short root/minor symbols like C and Am', () => {
    expect(chordFontScale('C')).toBe(1);
    expect(chordFontScale('Am')).toBe(1);
  });

  it('scales down long slash/extended chords like F#maj7/C# to <= 0.4', () => {
    expect(chordFontScale('F#maj7/C#')).toBeLessThanOrEqual(0.4);
    expect(chordFontScale('G#sus4/D#')).toBeLessThanOrEqual(0.4);
  });

  it('is monotonically non-increasing for chord lengths 1..12', () => {
    let prev = Infinity;
    for (let len = 1; len <= 12; len++) {
      const sample = 'C'.repeat(len);
      const scale = chordFontScale(sample);
      expect(scale).toBeGreaterThan(0);
      expect(scale).toBeLessThanOrEqual(prev);
      prev = scale;
    }
  });
});
