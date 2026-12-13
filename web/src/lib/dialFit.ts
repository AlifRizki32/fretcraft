/**
 * Returns a monotonically non-increasing font-scale factor so chord symbols
 * from 1 character (`C`) up to 9+ characters (`F#maj7/C#`) stay comfortably
 * centered inside the circular vinyl medallion without clipping or ellipsis.
 */
export function chordFontScale(symbol: string): number {
  const n = [...(symbol || '')].length;
  if (n <= 2) return 1;
  if (n === 3) return 0.84;
  if (n === 4) return 0.72;
  if (n === 5) return 0.62;
  if (n === 6) return 0.54;
  if (n === 7) return 0.48;
  if (n === 8) return 0.43;
  return 0.38;
}
