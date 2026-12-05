"""Classical PCP + Krumhansl-Schmuckler Baseline smoothed with `fretcraft_core.FactoredHsmm`.

Uses the single Rust core (`fretcraft_core` PyO3 binding) for CQT feature extraction and
Viterbi/HSMM decoding. Official GuitarSet LOPO P1 evaluation producing
`docs/paper/tables/baseline_pcp.csv` is scheduled at the start of Tahap 02 once GuitarSet
and `split_manifest.json` are downloaded and locked.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import fretcraft_core

# Krumhansl-Schmuckler key profiles (C=0 .. B=11)
_KS_MAJOR = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88],
    dtype=np.float32,
)
_KS_MINOR = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17],
    dtype=np.float32,
)

# Canonical 11 chord qualities in `fretcraft_core` (order matches `viterbi::ChordQuality` per RFC-0002):
# 0:Maj, 1:Min, 2:Dom7, 3:Maj7, 4:Min7, 5:Hdim7, 6:Dim, 7:Aug, 8:Sus2, 9:Sus4, 10:Power5
_QUALITY_INTERVALS: list[tuple[int, ...]] = [
    (0, 4, 7),      # 0: maj
    (0, 3, 7),      # 1: min
    (0, 4, 7, 10),  # 2: 7
    (0, 4, 7, 11),  # 3: maj7
    (0, 3, 7, 10),  # 4: min7
    (0, 3, 6, 10),  # 5: hdim7
    (0, 3, 6),      # 6: dim
    (0, 4, 8),      # 7: aug
    (0, 2, 7),      # 8: sus2
    (0, 5, 7),      # 9: sus4
    (0, 7),         # 10: 5
]


def _normalize_template(vec: np.ndarray) -> np.ndarray:
    v = vec.astype(np.float32, copy=True)
    v -= v.mean()
    norm = float(np.linalg.norm(v))
    return v / max(norm, 1e-8)


def build_pcp_templates() -> np.ndarray:
    """Builds `(132, 12)` normalized PCP templates combining chord tones with KS priors."""
    ks_maj = _KS_MAJOR / _KS_MAJOR.max()
    ks_min = _KS_MINOR / _KS_MINOR.max()
    templates = np.zeros((132, 12), dtype=np.float32)
    for root in range(12):
        for q_idx, intervals in enumerate(_QUALITY_INTERVALS):
            vec = np.zeros(12, dtype=np.float32)
            # Triadic / chord tone weights (boost root and 3rd, gentle harmonic weights)
            for pos, iv in enumerate(intervals):
                pc = (root + iv) % 12
                vec[pc] += 1.0 if pos == 0 else (0.85 if pos == 1 else 0.72)
            # Blend subtle Krumhansl-Schmuckler contextual profile for minor vs major/neutral families
            if q_idx in (1, 4, 5, 6):
                ks_rot = np.roll(ks_min, root)
            else:
                ks_rot = np.roll(ks_maj, root)
            vec = 0.85 * vec + 0.15 * ks_rot
            templates[root * 11 + q_idx] = _normalize_template(vec)
    return templates


_TEMPLATES = build_pcp_templates()


def fold_cqt_to_pcp(log_cqt: np.ndarray) -> np.ndarray:
    """Folds `(T, 144)` CQT (`D2` at bin 0, 24 bpo) into normalized `(T, 12)` PCP (`C..B`)."""
    cqt = np.asarray(log_cqt, dtype=np.float32)
    if cqt.ndim != 2 or cqt.shape[1] != fretcraft_core.NUM_CQT_BINS:
        raise ValueError(f"expected shape (T, {fretcraft_core.NUM_CQT_BINS}), got {cqt.shape}")

    # Convert log1p magnitude back to linear amplitude for harmonic chroma summation
    amp = np.expm1(np.maximum(cqt, 0.0))
    # Combine semitone center bin (2*s) with gentle neighbor quarter-tone bins (+/-1)
    pcp = np.zeros((cqt.shape[0], 12), dtype=np.float32)
    for semi in range(72):
        c_bin = 2 * semi
        pc = (2 + semi) % 12  # bin 0 = D2 (pitch class 2)
        band = amp[:, c_bin]
        if c_bin > 0:
            band = band + 0.35 * amp[:, c_bin - 1]
        if c_bin + 1 < fretcraft_core.NUM_CQT_BINS:
            band = band + 0.35 * amp[:, c_bin + 1]
        # Down-weight very high octave (> C6) to reduce pick noise
        octave_w = 1.0 if semi < 48 else 0.55
        pcp[:, pc] += octave_w * band
    return pcp


def compute_chord_log_emissions(
    log_cqt: np.ndarray,
    temperature: float = 12.0,
    silence_energy_floor: float = 0.08,
) -> np.ndarray:
    """Computes `(T, 133)` log-probabilities over the 133-state vocabulary."""
    pcp = fold_cqt_to_pcp(log_cqt)
    t_len = pcp.shape[0]
    if t_len == 0:
        return np.zeros((0, fretcraft_core.NUM_CHORD_STATES), dtype=np.float32)

    # Energy gate per frame for No-Chord (`N`, state 132)
    rms_energy = np.linalg.norm(pcp, axis=1)
    pcp_centered = pcp - pcp.mean(axis=1, keepdims=True)
    pcp_norm = np.linalg.norm(pcp_centered, axis=1, keepdims=True)
    pcp_unit = pcp_centered / np.maximum(pcp_norm, 1e-8)

    sim = pcp_unit @ _TEMPLATES.T  # (T, 132) cosine similarity in [-1, 1]
    logits = np.full((t_len, fretcraft_core.NUM_CHORD_STATES), -12.0, dtype=np.float32)
    logits[:, :132] = temperature * sim

    # Encourage major/minor triads cleanly over extended color chords when PCP is ambiguous
    for root in range(12):
        for q_idx in range(11):
            if q_idx >= 2:
                logits[:, root * 11 + q_idx] -= 0.45

    # Set No-Chord logit based on frame energy relative to silence floor
    n_logit = np.where(rms_energy < silence_energy_floor, temperature * 0.95, -6.0).astype(
        np.float32
    )
    logits[:, fretcraft_core.NO_CHORD_STATE] = n_logit

    # Stable log-softmax per frame
    max_l = logits.max(axis=1, keepdims=True)
    lse = max_l + np.log(np.exp(logits - max_l).sum(axis=1, keepdims=True))
    return (logits - lse).astype(np.float32)


def predict_chords_pcp(
    samples: np.ndarray,
    input_sample_rate: int = 22_050,
    window: str = "asym_dual_hann",
    enable_tuning_compensation: bool = True,
) -> dict:
    """Runs `fretcraft_core.StreamProcessor` -> PCP templates -> `FactoredHsmm` smoothing."""
    audio = np.ascontiguousarray(samples, dtype=np.float32)
    proc = fretcraft_core.StreamProcessor(
        input_sample_rate=input_sample_rate,
        window=window,
        enable_tuning_compensation=enable_tuning_compensation,
    )
    feats = proc.process_batch_arrays(audio)
    tuned_cqt = feats["tuned_log_cqt"]
    emissions = compute_chord_log_emissions(tuned_cqt)
    hsmm = fretcraft_core.FactoredHsmm.default_guitar()
    decoded = hsmm.decode(emissions, None)
    symbols = [fretcraft_core.chord_symbol(s) for s in decoded["frame_states"]]
    return {
        "frame_states": decoded["frame_states"],
        "symbols": symbols,
        "segments": decoded["segments"],
        "pcp": fold_cqt_to_pcp(tuned_cqt),
        "tuning_cents": feats["tuning_cents"],
    }


def predict_chords_pcp_modes(
    samples: np.ndarray,
    input_sample_rate: int = 22_050,
    window: str = "asym_dual_hann",
    enable_tuning_compensation: bool = True,
    live_lag: int = 4,
) -> dict:
    """Runs CQT -> PCP emissions and decodes Mode A (Raw Argmax), Mode B (HSMM), and Live Viterbi."""
    audio = np.ascontiguousarray(samples, dtype=np.float32)
    proc = fretcraft_core.StreamProcessor(
        input_sample_rate=input_sample_rate,
        window=window,
        enable_tuning_compensation=enable_tuning_compensation,
    )
    feats = proc.process_batch_arrays(audio)
    tuned_cqt = feats["tuned_log_cqt"]
    pcp = fold_cqt_to_pcp(tuned_cqt)
    emissions = compute_chord_log_emissions(tuned_cqt)

    # Mode A: framewise argmax (no temporal smoothing)
    raw_states = np.argmax(emissions, axis=1).astype(int).tolist() if len(emissions) > 0 else []

    # Mode B: Factored HSMM (Rust single core)
    hsmm = fretcraft_core.FactoredHsmm.default_guitar()
    decoded_hsmm = hsmm.decode(emissions, None)

    # Mode B (live path): Fixed-lag Viterbi (default L_v = 4) with PCP flux boundary probability
    live = fretcraft_core.LiveDecoder(lag=live_lag)
    uniform_bass = np.full(
        fretcraft_core.NUM_BASS_CLASSES,
        -np.log(fretcraft_core.NUM_BASS_CLASSES),
        dtype=np.float32,
    )
    live_committed: list[int] = []
    if len(pcp) > 0:
        pcp_norms = np.maximum(np.linalg.norm(pcp, axis=1, keepdims=True), 1e-8)
        pcp_u = pcp / pcp_norms
        for t in range(len(emissions)):
            if t == 0:
                b_prob = 0.0
            else:
                cos_sim = float(np.clip(np.dot(pcp_u[t], pcp_u[t - 1]), -1.0, 1.0))
                b_prob = float(np.clip(1.0 - cos_sim, 0.0, 1.0))
            step_out = live.step(emissions[t], uniform_bass, b_prob)
            if step_out["committed"] is not None:
                live_committed.append(int(step_out["committed"]["state"]))
        for tail_item in live.flush():
            live_committed.append(int(tail_item["state"]))

    return {
        "mode_a_raw_argmax": raw_states,
        "mode_b_rust_hsmm": [int(s) for s in decoded_hsmm["frame_states"]],
        "mode_b_live_viterbi": live_committed,
        "hsmm_segments": decoded_hsmm["segments"],
        "tuning_cents": feats["tuning_cents"],
    }


def write_placeholder_or_results_csv(csv_path: Path, rows: list[dict]) -> None:
    """Writes PCP baseline evaluation metrics CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["fold", "style", "root_acc", "majmin_acc", "mirex_acc", "triads_acc"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classical PCP + KS Template + Rust HSMM Baseline for FretCraft v1.2"
    )
    parser.add_argument(
        "--check-init",
        action="store_true",
        help="Verify templates and fretcraft_core PyO3 linkage without dataset audio.",
    )
    args = parser.parse_args()
    if args.check_init:
        assert _TEMPLATES.shape == (132, 12)
        print("PCP baseline ready (GuitarSet P1 evaluation scheduled in Tahap 02).")


if __name__ == "__main__":
    main()
