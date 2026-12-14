/**
 * Exact numerical post-processing and chord label utilities aligned 1:1 with
 * `train/models/fretcraft_net.py`, `train/data/shard_dataset.py`,
 * `train/eval/audit_gate.py`, and `crates/fretcraft-core/src/viterbi.rs`.
 */

import { DSP_CONTRACT } from './cdnPins';
import type { TuningId, ViterbiLag } from '../types/fretcraft';

export const NUM_ROOTS = 12;
export const NUM_QUALITIES = 11;
export const NUM_CHORD_STATES = 133;
export const NO_CHORD_STATE = 132;
export const NUM_BASS_CLASSES = 13;
export const NUM_CQT_BINS = 144;

export const ROOT_NAMES = [
  'C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B',
] as const;

export const HARTE_QUALITIES = [
  'maj', 'min', '7', 'maj7', 'min7', 'hdim7', 'dim', 'aug', 'sus2', 'sus4', '5',
] as const;

export const SYMBOL_SUFFIXES = [
  '', 'm', '7', 'maj7', 'm7', 'm7b5', 'dim', 'aug', 'sus2', 'sus4', '5',
] as const;

/** Relative semitone interval above root -> canonical Harte scale degree for bass inversions. */
export const REL_SEMITONE_TO_DEGREE: Record<number, string> = {
  0: '',
  1: 'b2',
  2: '2',
  3: 'b3',
  4: '3',
  5: '4',
  6: 'b5',
  7: '5',
  8: 'b6',
  9: '6',
  10: 'b7',
  11: '7',
};

export const TUNING_META: Record<
  TuningId,
  { id: TuningId; label: string; notes: [string, string, string, string, string, string] }
> = {
  eadgbe: {
    id: 'eadgbe',
    label: 'EADGBE (Standard)',
    notes: ['E', 'A', 'D', 'G', 'B', 'e'],
  },
  drop_d: {
    id: 'drop_d',
    label: 'Drop-D (DADGBE)',
    notes: ['D', 'A', 'D', 'G', 'B', 'e'],
  },
  eb_standard: {
    id: 'eb_standard',
    label: 'Eb Standard',
    notes: ['Eb', 'Ab', 'Db', 'Gb', 'Bb', 'eb'],
  },
  dadgad: {
    id: 'dadgad',
    label: 'DADGAD',
    notes: ['D', 'A', 'D', 'G', 'A', 'd'],
  },
  open_g: {
    id: 'open_g',
    label: 'Open G (DGDGBD)',
    notes: ['D', 'G', 'D', 'G', 'B', 'd'],
  },
};

export const ALLOWED_VITERBI_LAGS: readonly ViterbiLag[] = [0, 1, 2, 4, 8] as const;

/** Numerically stable log-softmax over a slice `[offset, offset + length)`. */
export function logSoftmaxInto(
  input: ArrayLike<number>,
  offset: number,
  length: number,
  out: Float32Array,
  outOffset = 0
): Float32Array {
  let maxVal = -Infinity;
  for (let i = 0; i < length; i++) {
    const v = input[offset + i];
    if (v > maxVal) maxVal = v;
  }
  let sumExp = 0;
  for (let i = 0; i < length; i++) {
    sumExp += Math.exp(input[offset + i] - maxVal);
  }
  const logNorm = maxVal + Math.log(Math.max(sumExp, 1e-30));
  for (let i = 0; i < length; i++) {
    out[outOffset + i] = input[offset + i] - logNorm;
  }
  return out;
}

/**
 * Exact 1:1 port of `train/models/fretcraft_net.py::combine_factored_log_probs_133`.
 * Maps calibrated `(13)` root logits and `(12)` quality logits into normalized `(133)`
 * chord log-probabilities matching `viterbi.rs` indexing (`root * 11 + qual`, `132 = N`).
 */
export function combineFactoredLogProbs133(
  rootLogits: ArrayLike<number>,
  qualityLogits: ArrayLike<number>,
  rootOffset = 0,
  qualOffset = 0,
  out?: Float32Array,
  outOffset = 0
): Float32Array {
  const logR = new Float32Array(13);
  const logQ = new Float32Array(12);
  logSoftmaxInto(rootLogits, rootOffset, 13, logR, 0);
  logSoftmaxInto(qualityLogits, qualOffset, 12, logQ, 0);

  const raw133 = new Float32Array(NUM_CHORD_STATES);
  for (let r = 0; r < NUM_ROOTS; r++) {
    const lr = logR[r];
    const base = r * NUM_QUALITIES;
    for (let q = 0; q < NUM_QUALITIES; q++) {
      raw133[base + q] = lr + logQ[q];
    }
  }
  raw133[NO_CHORD_STATE] = 0.5 * (logR[12] + logQ[11]);

  const target = out ?? new Float32Array(NUM_CHORD_STATES);
  return logSoftmaxInto(raw133, 0, NUM_CHORD_STATES, target, outOffset);
}

/**
 * Builds a single `[1, W, 144]` Z-normalized causal window around `targetFrame` matching
 * `train/data/shard_dataset.py::slice_causal_window` + `(x - mean) / std`:
 *   start = targetFrame - (W - 1 - L_a)
 *   Out-of-range frames are zero in raw `log1p` space BEFORE Z-normalization.
 */
export function buildNormalizedCausalWindow(
  rawFrames: ArrayLike<ArrayLike<number>>,
  targetFrame: number,
  normMean: ArrayLike<number>,
  normStd: ArrayLike<number>,
  windowLen = DSP_CONTRACT.windowLen,
  lookahead = DSP_CONTRACT.lookahead,
  out?: Float32Array,
  outOffset = 0
): Float32Array {
  const numFrames = rawFrames.length;
  const start = targetFrame - (windowLen - 1 - lookahead);
  const target = out ?? new Float32Array(windowLen * NUM_CQT_BINS);

  for (let w = 0; w < windowLen; w++) {
    const srcIdx = start + w;
    const dstBase = outOffset + w * NUM_CQT_BINS;
    if (srcIdx >= 0 && srcIdx < numFrames) {
      const frame = rawFrames[srcIdx];
      for (let b = 0; b < NUM_CQT_BINS; b++) {
        const std = normStd[b] > 1e-8 ? normStd[b] : 1.0;
        target[dstBase + b] = (frame[b] - normMean[b]) / std;
      }
    } else {
      for (let b = 0; b < NUM_CQT_BINS; b++) {
        const std = normStd[b] > 1e-8 ? normStd[b] : 1.0;
        target[dstBase + b] = (0.0 - normMean[b]) / std;
      }
    }
  }
  return target;
}

/** Computes theoretical algorithmic latency in ms: `group_delay + (L_a + L_v) * hop_ms`. */
export function computeAlgorithmicLatencyMs(
  viterbiLag: ViterbiLag,
  lookahead = DSP_CONTRACT.lookahead,
  groupDelayMs = DSP_CONTRACT.groupDelayMs,
  hopMs = DSP_CONTRACT.hopMs
): number {
  return Number((groupDelayMs + (lookahead + viterbiLag) * hopMs).toFixed(2));
}

/** Formats `(state, bass)` into standard chord symbol (e.g. `C`, `F#m`, `D/F#`, `N`). */
export function stateBassToSymbol(state: number, bass: number | null | undefined): string {
  if (state < 0 || state >= NO_CHORD_STATE) {
    return 'N';
  }
  const rootIdx = Math.floor(state / NUM_QUALITIES);
  const qualIdx = state % NUM_QUALITIES;
  const base = `${ROOT_NAMES[rootIdx]}${SYMBOL_SUFFIXES[qualIdx]}`;
  if (bass !== null && bass !== undefined && bass >= 0 && bass < NUM_ROOTS && bass !== rootIdx) {
    return `${base}/${ROOT_NAMES[bass]}`;
  }
  return base;
}

/** Formats `(state, bass)` into canonical Harte notation matching `audit_gate.py::state_bass_to_harte`. */
export function stateBassToHarte(state: number, bass: number | null | undefined): string {
  if (state < 0 || state >= NO_CHORD_STATE) {
    return 'N';
  }
  const rootIdx = Math.floor(state / NUM_QUALITIES);
  const qualIdx = state % NUM_QUALITIES;
  const base = `${ROOT_NAMES[rootIdx]}:${HARTE_QUALITIES[qualIdx]}`;
  if (bass === null || bass === undefined || bass === 12 || bass === rootIdx || bass < 0 || bass >= NUM_ROOTS) {
    return base;
  }
  const rel = (bass - rootIdx + NUM_ROOTS) % NUM_ROOTS;
  const deg = REL_SEMITONE_TO_DEGREE[rel];
  return deg ? `${base}/${deg}` : base;
}

/**
 * Unified confidence & polyphony solo indicator (`RFC-0009`):
 * uses the single active `minChordConfidence` threshold paired with the `1.0x` causal `N_eff`
 * polyphony streak signal (`soloByPolyphony`) rather than a conflicting third constant.
 */
export function isLowConfidenceOrSolo(
  tentativeConfidence: number,
  top2Confidence: number,
  state: number,
  minChordConfidence = 0.36,
  soloByPolyphony = false
): boolean {
  if (state === NO_CHORD_STATE) return Boolean(soloByPolyphony);
  return (
    Boolean(soloByPolyphony) ||
    tentativeConfidence < minChordConfidence ||
    (tentativeConfidence < minChordConfidence + 0.14 && tentativeConfidence - top2Confidence < 0.12)
  );
}
