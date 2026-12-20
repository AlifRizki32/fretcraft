import { describe, expect, it } from 'vitest';
import {
  DEFAULT_MODEL_PRECISION,
  DEFAULT_PRODUCTION_TRACK,
  DSP_CONTRACT,
  getPinnedModelSpec,
  isFullCommitSha,
  MODEL_CDN_PINS,
  TRACK_PINS,
} from '../lib/cdnPins';
import {
  ALLOWED_VITERBI_LAGS,
  buildNormalizedCausalWindow,
  combineFactoredLogProbs133,
  computeAlgorithmicLatencyMs,
  NO_CHORD_STATE,
  NUM_CHORD_STATES,
  NUM_CQT_BINS,
  stateBassToHarte,
  stateBassToSymbol,
  TUNING_META,
} from '../lib/chordMath';

describe('RFC-0005 model CDN pins & DSP contract', () => {
  it('defaults to Track B Cleanroom (MIT, btcFree=true) INT8 < 8 MB pinned by 40-char SHA', () => {
    expect(DEFAULT_PRODUCTION_TRACK).toBe('B');
    expect(DEFAULT_MODEL_PRECISION).toBe('int8');

    const pinB = getPinnedModelSpec('B', 'int8');
    expect(pinB.track.license).toBe('MIT');
    expect(pinB.track.btcFree).toBe(true);
    expect(isFullCommitSha(pinB.track.commitSha)).toBe(true);
    expect(pinB.modelFile.url).toContain(pinB.track.commitSha);
    expect(pinB.modelFile.size_bytes).toBeLessThan(8 * 1024 * 1024);
    expect(pinB.cacheName).toContain(pinB.track.commitSha);
  });

  it('isolates Track A Research (CC-BY-NC-SA-4.0) on a separate HF CDN repository & commit SHA', () => {
    const pinA = getPinnedModelSpec('A', 'int8');
    const pinB = getPinnedModelSpec('B', 'int8');
    expect(pinA.track.license).toBe('CC-BY-NC-SA-4.0');
    expect(pinA.track.btcFree).toBe(false);
    expect(isFullCommitSha(pinA.track.commitSha)).toBe(true);
    expect(pinA.track.repoId).not.toBe(pinB.track.repoId);
    expect(TRACK_PINS.A.commitSha).not.toBe(TRACK_PINS.B.commitSha);
  });

  it('locks winning hybrid_asym_vqt DSP parameters & Pareto latency formula', () => {
    expect(DSP_CONTRACT.windowName).toBe('hybrid_asym_vqt');
    expect(DSP_CONTRACT.vqtGamma).toBe(2.0);
    expect(DSP_CONTRACT.asymmetryRho).toBe(0.25);
    expect(DSP_CONTRACT.windowLen).toBe(32);
    expect(DSP_CONTRACT.lookahead).toBe(2);
    expect(DSP_CONTRACT.liveViterbiLagDefault).toBe(2);
    expect(ALLOWED_VITERBI_LAGS).toEqual([0, 1, 2, 4, 8]);
    expect(computeAlgorithmicLatencyMs(2)).toBeCloseTo(249.58, 1);
    expect(computeAlgorithmicLatencyMs(0)).toBeCloseTo(156.7, 1);
  });

  it('preserves v1.2 Track B/A pins intact while adding pending v13_dual_models metadata', () => {
    expect(MODEL_CDN_PINS.default_production_track).toBe('B');
    expect(MODEL_CDN_PINS.locked_stage2_unchanged).toBe(true);
    expect(MODEL_CDN_PINS.v13_dual_models).toBeDefined();
    expect(MODEL_CDN_PINS.v13_dual_models?.status).toBe('pending_07c_export');
    expect(MODEL_CDN_PINS.v13_dual_models?.v12_root_preserved).toBe(true);
  });
});

describe('chordMath — 133-state factored log-probs, causal windows, and 5 tunings', () => {
  it('combines factored (13 root, 12 quality) logits into valid normalized 133-state log-probs', () => {
    const rootLogits = new Float32Array(13).fill(0);
    const qualLogits = new Float32Array(12).fill(0);
    rootLogits[7] = 6.0; // G
    qualLogits[0] = 5.0; // maj

    const lp = combineFactoredLogProbs133(rootLogits, qualLogits);
    expect(lp.length).toBe(NUM_CHORD_STATES);

    let probSum = 0;
    let bestIdx = 0;
    let bestVal = -Infinity;
    for (let i = 0; i < lp.length; i++) {
      probSum += Math.exp(lp[i]);
      if (lp[i] > bestVal) {
        bestVal = lp[i];
        bestIdx = i;
      }
    }
    expect(probSum).toBeCloseTo(1.0, 4);
    expect(bestIdx).toBe(7 * 11 + 0); // G:maj
    expect(stateBassToSymbol(bestIdx, 7)).toBe('G');
    expect(stateBassToHarte(bestIdx, 7)).toBe('G:maj');
  });

  it('formats slash inversions and No-Chord identically to audit_gate.py & viterbi.rs', () => {
    expect(stateBassToSymbol(0, 7)).toBe('C/G');
    expect(stateBassToHarte(0, 7)).toBe('C:maj/5');
    expect(stateBassToSymbol(22, 6)).toBe('D/F#');
    expect(stateBassToHarte(22, 6)).toBe('D:maj/3');
    expect(stateBassToSymbol(NO_CHORD_STATE, null)).toBe('N');
    expect(stateBassToHarte(NO_CHORD_STATE, 12)).toBe('N');
  });

  it('slices and Z-normalizes [W=32, 144] causal window with raw-space zero padding', () => {
    const frames = [
      new Float32Array(NUM_CQT_BINS).fill(2.0),
      new Float32Array(NUM_CQT_BINS).fill(4.0),
      new Float32Array(NUM_CQT_BINS).fill(6.0),
    ];
    const mean = new Float32Array(NUM_CQT_BINS).fill(1.0);
    const std = new Float32Array(NUM_CQT_BINS).fill(2.0);

    // For targetFrame=0, W=32, L_a=2 => start = -29, slots 0..28 are raw 0 -> (0-1)/2 = -0.5;
    // slot 29 = frame 0 (2-1)/2 = 0.5; slot 30 = frame 1 (4-1)/2 = 1.5; slot 31 = frame 2 (6-1)/2 = 2.5.
    const win = buildNormalizedCausalWindow(frames, 0, mean, std, 32, 2);
    expect(win.length).toBe(32 * NUM_CQT_BINS);
    expect(win[0]).toBeCloseTo(-0.5, 5);
    expect(win[28 * NUM_CQT_BINS]).toBeCloseTo(-0.5, 5);
    expect(win[29 * NUM_CQT_BINS]).toBeCloseTo(0.5, 5);
    expect(win[30 * NUM_CQT_BINS]).toBeCloseTo(1.5, 5);
    expect(win[31 * NUM_CQT_BINS]).toBeCloseTo(2.5, 5);

    // Offline symmetric L_a=15 places target frame t at slot 16 (= 32 - 1 - 15)
    const symFrames = Array.from({ length: 40 }, (_, i) =>
      new Float32Array(NUM_CQT_BINS).fill(i + 1)
    );
    const symWin = buildNormalizedCausalWindow(symFrames, 20, mean, std, 32, 15);
    expect(symWin.length).toBe(32 * NUM_CQT_BINS);
    // Target frame 20 has raw value 21 -> (21 - 1) / 2 = 10.0 at slot 16
    expect(symWin[16 * NUM_CQT_BINS]).toBeCloseTo(10.0, 5);
    // Slot 0 = frame 4 (raw 5 -> 2.0); Slot 31 = frame 35 (raw 36 -> 17.5)
    expect(symWin[0]).toBeCloseTo(2.0, 5);
    expect(symWin[31 * NUM_CQT_BINS]).toBeCloseTo(17.5, 5);
  });

  it('defines all 5 locked guitar tunings with 6 string labels each', () => {
    const keys = Object.keys(TUNING_META).sort();
    expect(keys).toEqual(['dadgad', 'drop_d', 'eadgbe', 'eb_standard', 'open_g']);
    for (const k of keys as Array<keyof typeof TUNING_META>) {
      expect(TUNING_META[k].notes).toHaveLength(6);
    }
  });
});
