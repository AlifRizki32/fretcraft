"""Unit tests for classical PCP + Krumhansl-Schmuckler baseline using PyO3 `fretcraft_core`."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import fretcraft_core  # noqa: E402
from pcp_baseline import predict_chords_pcp  # noqa: E402


def _synth_chord(sr: int, duration_sec: float, midi_notes: list[float]) -> np.ndarray:
    n = int(sr * duration_sec)
    t = np.arange(n, dtype=np.float64) / sr
    env = (1.0 - np.exp(-t * 14.0)) * np.exp(-0.25 * t)
    sig = np.zeros(n, dtype=np.float64)
    for m in midi_notes:
        f0 = 440.0 * (2.0 ** ((m - 69.0) / 12.0))
        sig += np.sin(2.0 * math.pi * f0 * t) + 0.45 * np.sin(2.0 * math.pi * 2.0 * f0 * t)
    sig = 0.55 * env * sig / max(len(midi_notes), 1)
    return sig.astype(np.float32)


def test_pcp_baseline_recognizes_synthetic_major_minor_guitar_chords() -> None:
    sr = 22_050
    hop = fretcraft_core.HOP_SIZE
    progression = [
        (fretcraft_core.encode_chord_state(0, 0), [48.0, 52.0, 55.0, 60.0, 64.0]),  # C maj
        (fretcraft_core.encode_chord_state(7, 0), [43.0, 47.0, 50.0, 55.0, 59.0]),  # G maj
        (fretcraft_core.encode_chord_state(9, 1), [45.0, 52.0, 57.0, 60.0, 64.0]),  # Am
        (fretcraft_core.encode_chord_state(5, 0), [41.0, 48.0, 53.0, 57.0, 60.0]),  # F maj
        (fretcraft_core.encode_chord_state(2, 0), [38.0, 45.0, 50.0, 54.0, 57.0]),  # D maj
        (fretcraft_core.encode_chord_state(4, 1), [40.0, 47.0, 52.0, 55.0, 59.0]),  # Em
    ]
    seg_sec = 1.6
    chunks = [_synth_chord(sr, seg_sec, notes) for _, notes in progression]
    silence = np.zeros(int(sr * 1.2), dtype=np.float32)
    audio = np.concatenate(chunks + [silence])

    res = predict_chords_pcp(audio, input_sample_rate=sr, window="asym_dual_hann")
    pred = res["frame_states"]
    assert len(pred) > 150

    # Evaluate interior steady-state frames of each chord segment (skipping transition boundary)
    correct = 0
    total = 0
    for idx, (gt_state, _) in enumerate(progression):
        start_f = int((idx * seg_sec + 0.25) * sr / hop)
        end_f = int(((idx + 1) * seg_sec - 0.15) * sr / hop)
        for f in range(start_f, end_f):
            total += 1
            if pred[f] == gt_state:
                correct += 1

    acc = correct / max(total, 1)
    assert acc >= 0.90, f"expected >= 90% accuracy on synthetic guitar chords, got {acc:.3f}"

    # Verify trailing silence maps cleanly to No-Chord (`N`, state 132)
    assert pred[-1] == fretcraft_core.NO_CHORD_STATE
