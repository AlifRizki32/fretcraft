"""Leak-free & prior-shift-free FactoredHsmm parameter estimator (Tahap 03).

Estimates initial state priors, 133-state transition probabilities, and explicit duration histograms
(`D_max = 64` + geometric tail `p_tail`) **strictly ONLY from real un-augmented GuitarSet clips in
the active training fold**, excluding `val`, `test`, `P3`, `Guitar-TECHS`, and `synth_cleanroom`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

NUM_STATES = 133
IGNORE_INDEX = -100
DEFAULT_D_MAX = 64


def _run_length_states(states_1d: np.ndarray) -> list[tuple[int, int]]:
    """Run-length encodes valid `0..132` frame state sequence, splitting at `-100` boundaries."""
    segs: list[tuple[int, int]] = []
    cur_s: int | None = None
    cur_len = 0
    for val in states_1d:
        s = int(val)
        if s == IGNORE_INDEX or s < 0 or s >= NUM_STATES:
            if cur_s is not None and cur_len > 0:
                segs.append((cur_s, cur_len))
            cur_s = None
            cur_len = 0
            continue
        if s == cur_s:
            cur_len += 1
        else:
            if cur_s is not None and cur_len > 0:
                segs.append((cur_s, cur_len))
            cur_s = s
            cur_len = 1
    if cur_s is not None and cur_len > 0:
        segs.append((cur_s, cur_len))
    return segs


def estimate_guitarset_train_priors(
    shards_index: dict[str, Any],
    labels_array: np.ndarray,
    split_manifest: dict[str, Any],
    fold_id: str = "fold_00",
    protocol: str = "P1_LOPO",
    d_max: int = DEFAULT_D_MAX,
    smooth_alpha: float = 0.25,
) -> dict[str, Any]:
    """Estimates FactoredHsmm priors ONLY from real GuitarSet `train` clips of `(protocol, fold_id)`."""
    protos = split_manifest["protocols"]
    if protocol == "P1_LOPO":
        fspec = protos["P1_LOPO"][fold_id]
    elif protocol == "P2_LPO":
        fspec = protos["P2_LPO"]
    else:
        raise ValueError(f"Decoder prior estimation requires P1_LOPO or P2_LPO, got {protocol!r}")

    allowed_train = set(fspec["train"])
    forbidden = set(fspec["val"]) | set(fspec["test"])
    assert not (allowed_train & forbidden), "Overlap detected between train and val/test in manifest!"

    init_cnt = np.full(NUM_STATES, float(smooth_alpha), dtype=np.float64)
    trans_cnt = np.full((NUM_STATES, NUM_STATES), float(smooth_alpha), dtype=np.float64)
    dur_cnt = np.full((NUM_STATES, d_max), float(smooth_alpha) * 0.2, dtype=np.float64)

    tail_excess: list[int] = []
    source_ids_used: list[str] = []

    for rec in shards_index["clips"]:
        corpus = rec["corpus"]
        is_aug = bool(rec.get("is_augmented", False))
        sid = rec["source_id"]
        psid = rec.get("parent_source_id", sid)

        if corpus != "guitarset" or is_aug or psid not in allowed_train:
            continue
        assert psid not in forbidden, f"Forbidden clip leaked into prior estimator: {psid}"

        off = int(rec["student_frame_offset"])
        n_fr = int(rec["student_num_frames"])
        states = labels_array[off : off + n_fr, 3]
        segs = _run_length_states(states)
        if not segs:
            continue

        source_ids_used.append(sid)
        init_cnt[segs[0][0]] += 1.0
        for i, (s, d) in enumerate(segs):
            d_bin = min(max(d, 1), d_max) - 1
            dur_cnt[s, d_bin] += 1.0
            if d > d_max:
                tail_excess.append(d - d_max)
            if i + 1 < len(segs):
                nxt = segs[i + 1][0]
                if nxt != s:
                    trans_cnt[s, nxt] += 1.0

    if not source_ids_used:
        raise RuntimeError(f"No real GuitarSet train clips found for {protocol}/{fold_id}")

    # Semi-Markov constraint: diagonal must be 0 (-inf log prob)
    np.fill_diagonal(trans_cnt, 0.0)

    init_probs = init_cnt / init_cnt.sum()
    log_init = np.log(np.maximum(init_probs, 1e-12)).tolist()

    row_sums = np.maximum(trans_cnt.sum(axis=1, keepdims=True), 1e-12)
    trans_probs = trans_cnt / row_sums
    log_trans_mat = np.where(trans_probs > 0.0, np.log(np.maximum(trans_probs, 1e-12)), -1e9)
    np.fill_diagonal(log_trans_mat, -math.inf)
    log_trans = log_trans_mat.reshape(-1).tolist()

    # Estimate geometric tail p_tail strictly in (0.50, 0.98) for sustained chords > D_max
    if tail_excess:
        mean_ex = float(np.mean(tail_excess))
        p_tail = min(0.98, max(0.55, mean_ex / (mean_ex + 1.0)))
    else:
        p_tail = 0.92

    dur_sums = np.maximum(dur_cnt.sum(axis=1, keepdims=True), 1e-12)
    dur_probs = dur_cnt / dur_sums
    log_dur = np.log(np.maximum(dur_probs, 1e-12)).reshape(-1).tolist()

    return {
        "schema_version": "1.2.0",
        "protocol": protocol,
        "fold_id": fold_id,
        "num_states": NUM_STATES,
        "d_max": int(d_max),
        "p_tail": round(float(p_tail), 6),
        "num_real_guitarset_train_clips": len(source_ids_used),
        "excludes_synth_and_val_test": True,
        "source_ids_used": source_ids_used,
        "log_init": [float(x) for x in log_init],
        "log_trans": [float(x) for x in log_trans],
        "log_dur": [float(x) for x in log_dur],
    }


def build_hsmm_from_priors(priors: dict[str, Any]) -> Any:
    """Instantiates Rust `fretcraft_core.FactoredHsmm.custom(...)` from estimated priors."""
    import fretcraft_core

    return fretcraft_core.FactoredHsmm.custom(
        int(priors["num_states"]),
        int(priors["d_max"]),
        float(priors["p_tail"]),
        list(priors["log_init"]),
        list(priors["log_trans"]),
        list(priors["log_dur"]),
    )


def save_priors_json(priors: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(priors, indent=2) + "\n", encoding="utf-8")
