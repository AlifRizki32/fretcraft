import { describe, expect, it } from 'vitest';
import { STRING_FIELD_FRETS, fretPositions } from '../components/StringField';
import { NEUTRAL_TILT, computeTilt } from '../lib/tilt3d';

describe('Stage 06L luthier visuals', () => {
  it('places decorative frets with the real 12-TET rule (fret 12 = half scale)', () => {
    const pos = fretPositions(STRING_FIELD_FRETS, 650);
    expect(pos).toHaveLength(STRING_FIELD_FRETS + 1);
    expect(pos[0]).toBe(0);
    expect(Math.abs(pos[12] - 325)).toBeLessThan(1e-9);
    for (let n = 1; n <= STRING_FIELD_FRETS; n++) {
      expect(pos[n]).toBeCloseTo(650 * (1 - 2 ** (-n / 12)), 9);
      expect(pos[n]).toBeGreaterThan(pos[n - 1]);
    }
    // Fret spacing shrinks toward the body.
    expect(pos[1] - pos[0]).toBeGreaterThan(pos[STRING_FIELD_FRETS] - pos[STRING_FIELD_FRETS - 1]);
  });

  it('maps pointer position to a clamped, centered 3D tilt', () => {
    const rect = { left: 100, top: 50, width: 200, height: 200 };
    expect(computeTilt(200, 150, rect, 6)).toEqual({ rx: -0, ry: 0, mx: 50, my: 50 });

    const topRight = computeTilt(300, 50, rect, 6);
    expect(topRight).toEqual({ rx: 6, ry: 6, mx: 100, my: 0 });

    const farOutside = computeTilt(-500, 900, rect, 6);
    expect(farOutside.rx).toBe(-6);
    expect(farOutside.ry).toBe(-6);
    expect(farOutside.mx).toBe(0);
    expect(farOutside.my).toBe(100);

    expect(computeTilt(10, 10, { left: 0, top: 0, width: 0, height: 0 })).toEqual(NEUTRAL_TILT);
  });
});
