import { describe, expect, it } from 'vitest';
import { TRANSLATIONS } from '../i18n/translations';
import {
  formatConfidenceAndAltDisplay,
  pushDeduplicatedHistory,
  type RecentChordEntry,
} from '../lib/liveHistory';

const makeEntry = (symbol: string, harte: string, state: number): RecentChordEntry => ({
  symbol,
  harte,
  state,
  bass: null,
  voicing: {
    state,
    tuning: 'eadgbe',
    capo: 0,
    frets: [-1, 3, 2, 0, 1, 0],
    fingers: [0, 3, 2, 0, 1, 0],
    barre: 'none',
    is_open_anchor: true,
    span_mm: 52,
    cost_total: 1.4,
  },
  verifiedConfidence: 0.91,
  chromaAgreement: 0.95,
});

describe('Stage 06H Two-Stage Beginner Learning UX Helpers', () => {
  it('deduplicates consecutive identical chords while building C -> Am -> Dm history', () => {
    let hist: RecentChordEntry[] = [];
    hist = pushDeduplicatedHistory(hist, makeEntry('N', 'N', 132)).next;
    expect(hist).toHaveLength(0);

    const r1 = pushDeduplicatedHistory(hist, makeEntry('C', 'C:maj', 0));
    expect(r1.wasDuplicate).toBe(false);
    hist = r1.next;

    // Sympathetic repeat of C updates cleanly without pushing duplicate tile
    const r2 = pushDeduplicatedHistory(hist, makeEntry('C', 'C:maj', 0));
    expect(r2.wasDuplicate).toBe(true);
    expect(r2.next).toHaveLength(1);
    hist = r2.next;

    hist = pushDeduplicatedHistory(hist, makeEntry('Am', 'A:min', 100)).next;
    hist = pushDeduplicatedHistory(hist, makeEntry('Dm', 'D:min', 23)).next;
    expect(hist.map((e) => e.symbol)).toEqual(['C', 'Am', 'Dm']);

    // Rolling window caps at 4 tiles cleanly
    hist = pushDeduplicatedHistory(hist, makeEntry('G', 'G:maj', 77)).next;
    hist = pushDeduplicatedHistory(hist, makeEntry('F', 'F:maj', 55)).next;
    expect(hist.map((e) => e.symbol)).toEqual(['Am', 'Dm', 'G', 'F']);
  });

  it('masks Alternatif and forces 0% dimmed confidence bar whenever N / idle is active', () => {
    const nDisp = formatConfidenceAndAltDisplay({
      micActive: true,
      detectionMode: 'two_stage',
      tentativeSymbol: 'N',
      tentativeConfidence: 1.0,
      top2Symbol: 'D#',
      gateOpen: false,
      isLatched: false,
      verifiedConfidence: 0,
    });
    expect(nDisp.showAlt).toBe(false);
    expect(nDisp.altSymbol).toBe('');
    expect(nDisp.barPercent).toBe(0);
    expect(nDisp.isWaiting).toBe(true);

    // Streaming mode on N must also never show 100% D#
    const streamN = formatConfidenceAndAltDisplay({
      micActive: true,
      detectionMode: 'streaming',
      tentativeSymbol: 'N',
      tentativeConfidence: 0.99,
      top2Symbol: 'D#',
      gateOpen: false,
    });
    expect(streamN.showAlt).toBe(false);
    expect(streamN.barPercent).toBe(0);
    expect(streamN.isWaiting).toBe(true);

    // Latched chord during silence retains verified confidence without bogus Alternatif
    const latchedSilent = formatConfidenceAndAltDisplay({
      micActive: true,
      detectionMode: 'two_stage',
      tentativeSymbol: 'N',
      tentativeConfidence: 0,
      top2Symbol: 'D#',
      gateOpen: false,
      isLatched: true,
      verifiedConfidence: 0.89,
    });
    expect(latchedSilent.showAlt).toBe(false);
    expect(latchedSilent.barPercent).toBe(89);
    expect(latchedSilent.isWaiting).toBe(false);
  });

  it('maintains 100% ID and EN translation key parity', () => {
    const idKeys = Object.keys(TRANSLATIONS.id).sort();
    const enKeys = Object.keys(TRANSLATIONS.en).sort();
    expect(idKeys).toEqual(enKeys);
  });
});
