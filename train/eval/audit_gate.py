"""Locked evaluator and cleanroom license/split audit gate for FretCraft v1.2.

Stage-2 Lock Candidate (`shared/LOCKS.json`).
All evaluations use **original Harte reference labels** via `mir_eval.chord` (never OOV-folded
reference labels) and exclude `X` (unknown) intervals cleanly.
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

import mir_eval
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_VOCAB_PATH = ROOT / "shared" / "chord_vocab.json"

ROOTS: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
ROOT_NAMES_13: tuple[str, ...] = ROOTS + ("N",)
HARTE_QUALITIES: tuple[str, ...] = (
    "maj",
    "min",
    "7",
    "maj7",
    "min7",
    "hdim7",
    "dim",
    "aug",
    "sus2",
    "sus4",
    "5",
)
QUALITY_NAMES_12: tuple[str, ...] = HARTE_QUALITIES + ("N",)

NUM_ROOTS_PITCH = 12
NUM_QUALITIES_PITCH = 11
NUM_CHORD_STATES = 133
NO_CHORD_STATE = 132
IGNORE_INDEX = -100

ROOT_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(ROOTS)}
QUALITY_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(HARTE_QUALITIES)}

ENHARMONIC_ROOT_MAP: dict[str, str] = {
    "C": "C",
    "B#": "C",
    "C#": "C#",
    "Db": "C#",
    "D": "D",
    "D#": "D#",
    "Eb": "D#",
    "E": "E",
    "Fb": "E",
    "E#": "F",
    "F": "F",
    "F#": "F#",
    "Gb": "F#",
    "G": "G",
    "G#": "G#",
    "Ab": "G#",
    "A": "A",
    "A#": "A#",
    "Bb": "A#",
    "B": "B",
    "Cb": "B",
    "Bbb": "A",
    "Ebb": "D",
    "Abb": "G",
    "Dbb": "C",
    "Gbb": "F",
    "Cbb": "A#",
    "Fbb": "D#",
    "F##": "G",
    "C##": "D",
    "G##": "A",
    "D##": "E",
    "A##": "B",
    "E##": "F#",
    "B##": "C#",
}

# Relative semitone offset `(bass_pc - root_pc) % 12` -> canonical Harte scale degree.
REL_SEMITONE_TO_DEGREE: dict[int, str] = {
    0: "",
    1: "b2",
    2: "2",
    3: "b3",
    4: "3",
    5: "4",
    6: "b5",
    7: "5",
    8: "b6",
    9: "6",
    10: "b7",
    11: "7",
}

OOV_QUALITY_MAP: dict[str, str] = {
    "": "maj",
    "maj": "maj",
    "min": "min",
    "7": "7",
    "maj7": "maj7",
    "min7": "min7",
    "hdim7": "hdim7",
    "dim": "dim",
    "aug": "aug",
    "sus2": "sus2",
    "sus4": "sus4",
    "5": "5",
    "1": "5",
    "maj6": "maj",
    "6": "maj",
    "min6": "min",
    "9": "7",
    "maj9": "maj7",
    "min9": "min7",
    "minmaj7": "min",
    "dim7": "dim",
    "7sus4": "sus4",
    "11": "7",
    "maj11": "maj7",
    "min11": "min7",
    "13": "7",
    "maj13": "maj7",
    "min13": "min7",
    "add9": "maj",
}

# Locked pass thresholds on P1 GuitarSet `comp` mean (FretCraft v1.2)
LOCKED_P1_COMP_GATES: dict[str, float] = {
    "majmin": 0.82,
    "root": 0.86,
    "mirex": 0.82,
    "triads": 0.78,
    "sevenths": 0.68,
    "fragmentation_reduction": 0.40,
}

# Blacklist keywords from `docs/licenses/AUDIT.md` (must never appear in cleanroom splits)
BLACKLIST_PATTERNS: tuple[str, ...] = (
    "basic-pitch",
    "basic_pitch",
    "idmt-smt",
    "idmt_smt",
    "chordmini",
    "demand",
    "7791968",
    "musdb18",
    "moisesdb",
    "medleydb",
    "mit_ir",
    "ir_survey",
    "tone3000",
    "rodriler",
    "gp_mit",
    "gp_ace",
    "gp_slr28",
)


def load_chord_vocab(path: Path = DEFAULT_VOCAB_PATH) -> dict[str, Any]:
    """Loads `shared/chord_vocab.json`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def state_bass_to_harte(state: int, bass_idx: int | None = None) -> str:
    """Converts a 133-state index + optional absolute bass pitch class `0..12` to valid Harte."""
    if not isinstance(state, (int, np.integer)) or state < 0 or state >= NUM_CHORD_STATES:
        raise ValueError(f"state must be in 0..132, got {state!r}")
    state_i = int(state)

    if state_i == NO_CHORD_STATE:
        if bass_idx is not None and int(bass_idx) not in (12, IGNORE_INDEX):
            raise ValueError(f"No-Chord state 132 requires bass N (12) or None, got {bass_idx!r}")
        return "N"

    root_idx = state_i // NUM_QUALITIES_PITCH
    qual_idx = state_i % NUM_QUALITIES_PITCH
    root_name = ROOTS[root_idx]
    qual_name = HARTE_QUALITIES[qual_idx]
    base = f"{root_name}:{qual_name}"

    if bass_idx is None:
        return base
    bass_i = int(bass_idx)
    if bass_i < 0 or bass_i > 12:
        raise ValueError(f"bass_idx must be in 0..12 or None, got {bass_idx!r}")
    if bass_i == 12 or bass_i == root_idx:
        return base
    rel = (bass_i - root_idx) % NUM_ROOTS_PITCH
    deg = REL_SEMITONE_TO_DEGREE[rel]
    return f"{base}/{deg}"


def _map_quality_with_extensions(qual_raw: str) -> str | None:
    """Maps raw Harte quality (possibly with parenthesized extensions) onto canonical 11 qualities."""
    q = qual_raw.strip()
    if q in OOV_QUALITY_MAP:
        return OOV_QUALITY_MAP[q]

    m = re.match(r"^([A-Za-z0-9]+)\(([^)]+)\)$", q)
    if m:
        base_q = m.group(1)
        ext = m.group(2).replace(" ", "")
        ext_parts = [p for p in ext.split(",") if p]
        # Explicit half-diminished forms e.g. GuitarSet `min7(b5)` / `min(b5,b7)`
        if base_q == "min7" and "b5" in ext_parts:
            return "hdim7"
        if base_q == "min" and "b5" in ext_parts and "b7" in ext_parts:
            return "hdim7"
        if base_q == "dim" and "b7" in ext_parts:
            return "hdim7"
        if base_q == "sus4" and ("b7" in ext_parts or "7" in ext_parts):
            return "sus4"
        if base_q == "min" and ("7" in ext_parts or "b7" in ext_parts):
            return "min7"
        if base_q == "maj" and "7" in ext_parts:
            return "maj7"
        if base_q in OOV_QUALITY_MAP:
            return OOV_QUALITY_MAP[base_q]

    # Standalone parenthesized intervals like `C:(1,5)` or `C:(1,3,5)`
    if q.startswith("(") and q.endswith(")"):
        parts = {p.strip() for p in q[1:-1].split(",") if p.strip()}
        if "b3" in parts and "b5" in parts and "b7" in parts:
            return "hdim7"
        if "b5" in parts and "b7" in parts and "3" not in parts and "b3" not in parts:
            return "hdim7"
        if "b3" in parts and "b5" in parts:
            return "dim"
        if "b5" in parts and "3" not in parts and "b3" not in parts:
            return "dim"
        if "b3" in parts and "b7" in parts:
            return "min7"
        if "b3" in parts:
            return "min"
        if "3" in parts and "#5" in parts:
            return "aug"
        if "3" in parts and "b7" in parts:
            return "7"
        if "3" in parts and "7" in parts:
            return "maj7"
        if "4" in parts and "5" in parts:
            return "sus4"
        if "2" in parts and "5" in parts:
            return "sus2"
        if ("1" in parts and "5" in parts) or parts <= {"1", "5"}:
            return "5"
        return "maj"

    return None


def parse_harte_label(raw_label: str) -> dict[str, Any]:
    """Parses an original Harte chord string into canonical 133-state + bass + mask metadata.

    Preserves `raw_harte` (for un-folded `mir_eval.chord` evaluation) while computing the locked
    133-state + Bass targets under `shared/chord_vocab.json` rules.
    """
    lbl = (raw_label or "").strip()
    if not lbl or lbl == "X":
        return {
            "raw_harte": "X",
            "is_masked": True,
            "is_no_chord": False,
            "root": "X",
            "quality": "X",
            "bass": "X",
            "root_idx": IGNORE_INDEX,
            "quality_idx": IGNORE_INDEX,
            "bass_idx": IGNORE_INDEX,
            "state_133": IGNORE_INDEX,
            "harte_canonical": "X",
            "raw_quality": "X",
            "is_inversion": False,
        }

    if lbl == "N":
        return {
            "raw_harte": "N",
            "is_masked": False,
            "is_no_chord": True,
            "root": "N",
            "quality": "N",
            "bass": "N",
            "root_idx": 12,
            "quality_idx": 11,
            "bass_idx": 12,
            "state_133": NO_CHORD_STATE,
            "harte_canonical": "N",
            "raw_quality": "N",
            "is_inversion": False,
        }

    bass_part: str | None = None
    main_part = lbl
    if "/" in lbl:
        main_part, bass_part = lbl.split("/", 1)
        bass_part = bass_part.strip()

    if ":" in main_part:
        root_part, qual_part = main_part.split(":", 1)
    else:
        root_part, qual_part = main_part, "maj"

    root_norm = ENHARMONIC_ROOT_MAP.get(root_part.strip())
    if root_norm is None:
        return {
            "raw_harte": "X",
            "is_masked": True,
            "is_no_chord": False,
            "root": "X",
            "quality": "X",
            "bass": "X",
            "root_idx": IGNORE_INDEX,
            "quality_idx": IGNORE_INDEX,
            "bass_idx": IGNORE_INDEX,
            "state_133": IGNORE_INDEX,
            "harte_canonical": "X",
            "raw_quality": qual_part.strip(),
            "is_inversion": False,
        }

    root_idx = ROOT_TO_IDX[root_norm]
    raw_qual = qual_part.strip() or "maj"
    mapped_qual = _map_quality_with_extensions(raw_qual)
    if mapped_qual is None:
        return {
            "raw_harte": "X",
            "is_masked": True,
            "is_no_chord": False,
            "root": "X",
            "quality": "X",
            "bass": "X",
            "root_idx": IGNORE_INDEX,
            "quality_idx": IGNORE_INDEX,
            "bass_idx": IGNORE_INDEX,
            "state_133": IGNORE_INDEX,
            "harte_canonical": "X",
            "raw_quality": raw_qual,
            "is_inversion": False,
        }

    qual_idx = QUALITY_TO_IDX[mapped_qual]
    state_133 = root_idx * NUM_QUALITIES_PITCH + qual_idx

    if bass_part:
        # Handle either scale-degree bass (`/3`, `/b7`, `/5`) or pitch-name bass if present
        if bass_part in ENHARMONIC_ROOT_MAP:
            bass_idx = ROOT_TO_IDX[ENHARMONIC_ROOT_MAP[bass_part]]
            rel_deg = REL_SEMITONE_TO_DEGREE[(bass_idx - root_idx) % NUM_ROOTS_PITCH]
            harte_for_eval = f"{root_norm}:{raw_qual}" + (f"/{rel_deg}" if rel_deg else "")
        else:
            try:
                semi = mir_eval.chord.scale_degree_to_semitone(bass_part) % NUM_ROOTS_PITCH
                bass_idx = (root_idx + semi) % NUM_ROOTS_PITCH
                harte_for_eval = lbl
            except Exception:
                bass_idx = root_idx
                harte_for_eval = f"{root_norm}:{raw_qual}"
    else:
        bass_idx = root_idx
        harte_for_eval = lbl

    # Ensure raw_harte is valid for mir_eval.chord.encode; otherwise canonicalize gracefully
    try:
        mir_eval.chord.validate_chord_label(harte_for_eval)
    except mir_eval.chord.InvalidChordException:
        harte_for_eval = state_bass_to_harte(state_133, bass_idx)

    return {
        "raw_harte": harte_for_eval,
        "is_masked": False,
        "is_no_chord": False,
        "root": root_norm,
        "quality": mapped_qual,
        "bass": ROOTS[bass_idx],
        "root_idx": root_idx,
        "quality_idx": qual_idx,
        "bass_idx": bass_idx,
        "state_133": state_133,
        "harte_canonical": state_bass_to_harte(state_133, bass_idx),
        "raw_quality": raw_qual,
        "is_inversion": bass_idx != root_idx,
    }


def frames_to_harte_intervals(
    frame_states: list[int] | np.ndarray,
    frame_basses: list[int | None] | np.ndarray | None = None,
    hop_size: int = 1024,
    sample_rate: int = 22_050,
    total_duration_sec: float | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Run-length encodes framewise predictions into `(N, 2)` time intervals and Harte labels."""
    n_frames = len(frame_states)
    if n_frames == 0:
        end_t = float(total_duration_sec) if total_duration_sec and total_duration_sec > 0 else 1.0
        return np.array([[0.0, end_t]], dtype=np.float64), ["N"]

    if frame_basses is not None and len(frame_basses) != n_frames:
        raise ValueError(
            f"frame_basses length ({len(frame_basses)}) != frame_states length ({n_frames})"
        )

    frame_sec = hop_size / float(sample_rate)
    labels_per_frame = [
        state_bass_to_harte(
            int(frame_states[i]),
            None if frame_basses is None else frame_basses[i],
        )
        for i in range(n_frames)
    ]

    intervals: list[list[float]] = []
    labels: list[str] = []
    seg_start = 0
    cur_lbl = labels_per_frame[0]
    for i in range(1, n_frames):
        if labels_per_frame[i] != cur_lbl:
            intervals.append([seg_start * frame_sec, i * frame_sec])
            labels.append(cur_lbl)
            seg_start = i
            cur_lbl = labels_per_frame[i]
    end_sec = n_frames * frame_sec
    if total_duration_sec is not None and total_duration_sec > intervals[-1][1] if intervals else True:
        if total_duration_sec is not None and total_duration_sec > seg_start * frame_sec:
            end_sec = max(end_sec, float(total_duration_sec))
    intervals.append([seg_start * frame_sec, end_sec])
    labels.append(cur_lbl)

    return np.array(intervals, dtype=np.float64), labels


def _mask_unknown_intervals(
    intervals: np.ndarray, ref_labels: list[str], est_labels: list[str]
) -> tuple[np.ndarray, list[str], list[str]]:
    """Filters out segments whose original reference label is `X` (unknown/masked)."""
    keep = [i for i, lbl in enumerate(ref_labels) if lbl != "X"]
    if not keep:
        return np.zeros((0, 2), dtype=np.float64), [], []
    return (
        intervals[keep],
        [ref_labels[i] for i in keep],
        [est_labels[i] for i in keep],
    )


def evaluate_track(
    ref_intervals: np.ndarray,
    ref_labels_orig: list[str],
    est_intervals: np.ndarray,
    est_labels_harte: list[str],
    transition_tol_sec: float = 0.25,
) -> OrderedDict[str, float]:
    """Evaluates one track with `mir_eval.chord` using original Harte reference labels."""
    ref_iv = np.asarray(ref_intervals, dtype=np.float64)
    est_iv = np.asarray(est_intervals, dtype=np.float64)
    if ref_iv.ndim != 2 or ref_iv.shape[0] == 0:
        raise ValueError("ref_intervals must be a non-empty (N, 2) array")
    if est_iv.ndim != 2 or est_iv.shape[0] == 0:
        est_iv = np.array([[float(ref_iv.min()), float(ref_iv.max())]], dtype=np.float64)
        est_labels_harte = ["N"]

    est_adj_iv, est_adj_lbl = mir_eval.util.adjust_intervals(
        est_iv,
        list(est_labels_harte),
        float(ref_iv.min()),
        float(ref_iv.max()),
        mir_eval.chord.NO_CHORD,
        mir_eval.chord.NO_CHORD,
    )

    merged_ref_iv = mir_eval.chord.merge_chord_intervals(ref_iv, list(ref_labels_orig))
    merged_est_iv = mir_eval.chord.merge_chord_intervals(est_adj_iv, est_adj_lbl)

    common_iv, m_ref, m_est = mir_eval.util.merge_labeled_intervals(
        ref_iv, list(ref_labels_orig), est_adj_iv, est_adj_lbl
    )
    eval_iv, eval_ref, eval_est = _mask_unknown_intervals(common_iv, m_ref, m_est)
    durations = mir_eval.util.intervals_to_durations(eval_iv) if len(eval_iv) > 0 else np.array([1.0])

    scores: OrderedDict[str, float] = OrderedDict()
    if len(eval_iv) > 0:
        for name, fn in (
            ("root", mir_eval.chord.root),
            ("majmin", mir_eval.chord.majmin),
            ("mirex", mir_eval.chord.mirex),
            ("triads", mir_eval.chord.triads),
            ("sevenths", mir_eval.chord.sevenths),
            ("tetrads", mir_eval.chord.tetrads),
            ("thirds", mir_eval.chord.thirds),
            ("majmin_inv", mir_eval.chord.majmin_inv),
            ("triads_inv", mir_eval.chord.triads_inv),
            ("sevenths_inv", mir_eval.chord.sevenths_inv),
            ("tetrads_inv", mir_eval.chord.tetrads_inv),
        ):
            scores[name] = float(mir_eval.chord.weighted_accuracy(fn(eval_ref, eval_est), durations))
    else:
        for name in (
            "root",
            "majmin",
            "mirex",
            "triads",
            "sevenths",
            "tetrads",
            "thirds",
            "majmin_inv",
            "triads_inv",
            "sevenths_inv",
            "tetrads_inv",
        ):
            scores[name] = 0.0

    over = float(mir_eval.chord.overseg(merged_ref_iv, merged_est_iv))
    under = float(mir_eval.chord.underseg(merged_ref_iv, merged_est_iv))
    d_ref_est = float(mir_eval.chord.directional_hamming_distance(merged_ref_iv, merged_est_iv))
    d_est_ref = float(mir_eval.chord.directional_hamming_distance(merged_est_iv, merged_ref_iv))

    scores["overseg"] = over
    scores["underseg"] = under
    scores["seg"] = min(over, under)
    scores["directional_hamming_ref_to_est"] = d_ref_est
    scores["directional_hamming_est_to_ref"] = d_est_ref
    scores["directional_hamming"] = max(d_ref_est, d_est_ref)

    total_dur = max(float(ref_iv.max() - ref_iv.min()), 1e-6)
    dur_min = total_dur / 60.0
    ref_changes = max(len(merged_ref_iv) - 1, 0)
    est_changes = max(len(merged_est_iv) - 1, 0)

    ref_bounds = merged_ref_iv[1:, 0] if len(merged_ref_iv) > 1 else np.zeros((0,), dtype=np.float64)
    est_bounds = merged_est_iv[1:, 0] if len(merged_est_iv) > 1 else np.zeros((0,), dtype=np.float64)
    if len(est_bounds) > 0:
        if len(ref_bounds) == 0:
            spurious_cnt = len(est_bounds)
        else:
            dists = np.abs(est_bounds[:, None] - ref_bounds[None, :]).min(axis=1)
            spurious_cnt = int(np.sum(dists > transition_tol_sec))
    else:
        spurious_cnt = 0

    scores["ref_changes_per_min"] = float(ref_changes / dur_min)
    scores["est_changes_per_min"] = float(est_changes / dur_min)
    scores["spurious_changes_per_min"] = float(spurious_cnt / dur_min)
    scores["excess_changes_per_min"] = float(max(0, est_changes - ref_changes) / dur_min)
    scores["duration_sec"] = total_dur
    scores["eval_duration_sec"] = float(np.sum(durations)) if len(eval_iv) > 0 else 0.0
    return scores


_METRIC_KEYS: tuple[str, ...] = (
    "root",
    "majmin",
    "mirex",
    "triads",
    "sevenths",
    "tetrads",
    "thirds",
    "majmin_inv",
    "triads_inv",
    "sevenths_inv",
    "tetrads_inv",
    "overseg",
    "underseg",
    "seg",
    "directional_hamming",
    "directional_hamming_ref_to_est",
    "directional_hamming_est_to_ref",
    "ref_changes_per_min",
    "est_changes_per_min",
    "spurious_changes_per_min",
    "excess_changes_per_min",
)


def aggregate_track_scores(track_scores: list[dict[str, float]]) -> dict[str, float]:
    """Computes duration-weighted mean over a list of per-track metric dicts."""
    if not track_scores:
        return {k: 0.0 for k in _METRIC_KEYS} | {"duration_sec": 0.0, "eval_duration_sec": 0.0, "num_tracks": 0}
    weights = np.array([max(float(s.get("eval_duration_sec", s.get("duration_sec", 1.0))), 1e-6) for s in track_scores])
    total_w = float(weights.sum())
    out: dict[str, float] = {}
    for k in _METRIC_KEYS:
        vals = np.array([float(s[k]) for s in track_scores], dtype=np.float64)
        out[k] = float(np.sum(vals * weights) / total_w)
    out["duration_sec"] = float(sum(s.get("duration_sec", 0.0) for s in track_scores))
    out["eval_duration_sec"] = float(sum(s.get("eval_duration_sec", 0.0) for s in track_scores))
    out["num_tracks"] = len(track_scores)
    return out


def check_p1_comp_gates(
    p1_comp_mean: dict[str, float], fragmentation_reduction: float | None = None
) -> dict[str, Any]:
    """Checks locked P1 `comp` pass thresholds."""
    checks: dict[str, dict[str, Any]] = {}
    for metric, threshold in (
        ("majmin", LOCKED_P1_COMP_GATES["majmin"]),
        ("root", LOCKED_P1_COMP_GATES["root"]),
        ("mirex", LOCKED_P1_COMP_GATES["mirex"]),
        ("triads", LOCKED_P1_COMP_GATES["triads"]),
        ("sevenths", LOCKED_P1_COMP_GATES["sevenths"]),
    ):
        val = float(p1_comp_mean.get(metric, 0.0))
        checks[metric] = {
            "value": val,
            "threshold": threshold,
            "passed": val >= threshold,
        }

    frag_thresh = LOCKED_P1_COMP_GATES["fragmentation_reduction"]
    if fragmentation_reduction is None:
        checks["fragmentation_reduction"] = {
            "value": None,
            "threshold": frag_thresh,
            "passed": False,
        }
    else:
        frag_val = float(fragmentation_reduction)
        checks["fragmentation_reduction"] = {
            "value": frag_val,
            "threshold": frag_thresh,
            "passed": frag_val >= frag_thresh,
        }

    return {
        "thresholds": dict(LOCKED_P1_COMP_GATES),
        "checks": checks,
        "passed": all(c["passed"] for c in checks.values()),
    }


def evaluate_p1_lopo(
    fold_track_scores: dict[str, dict[str, list[dict[str, float]]]],
    raw_argmax_fold_scores: dict[str, dict[str, list[dict[str, float]]]] | None = None,
) -> dict[str, Any]:
    """Aggregates 6-fold LOPO GuitarSet scores separately for `comp`, `solo`, and `all`.

    `fold_track_scores[fold_id][style]` -> list of per-track dicts (`style in {"comp", "solo"}`).
    """
    per_fold: dict[str, dict[str, dict[str, float]]] = {}
    style_fold_means: dict[str, list[dict[str, float]]] = {"comp": [], "solo": [], "all": []}

    for fold_id in sorted(fold_track_scores.keys()):
        by_style = fold_track_scores[fold_id]
        comp_tracks = by_style.get("comp", [])
        solo_tracks = by_style.get("solo", [])
        all_tracks = comp_tracks + solo_tracks
        per_fold[fold_id] = {
            "comp": aggregate_track_scores(comp_tracks),
            "solo": aggregate_track_scores(solo_tracks),
            "all": aggregate_track_scores(all_tracks),
        }
        for st in ("comp", "solo", "all"):
            style_fold_means[st].append(per_fold[fold_id][st])

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for st in ("comp", "solo", "all"):
        rows = style_fold_means[st]
        ddof = 1 if len(rows) > 1 else 0
        mean_d: dict[str, float] = {}
        std_d: dict[str, float] = {}
        for k in _METRIC_KEYS:
            vals = np.array([r[k] for r in rows], dtype=np.float64)
            mean_d[k] = float(np.mean(vals))
            std_d[k] = float(np.std(vals, ddof=ddof))
        summary[st] = {"mean": mean_d, "std": std_d}

    frag_reduction_by_style: dict[str, dict[str, float]] = {}
    if raw_argmax_fold_scores is not None:
        raw_agg = evaluate_p1_lopo(raw_argmax_fold_scores, raw_argmax_fold_scores=None)
        for st in ("comp", "solo", "all"):
            raw_spur = max(raw_agg["summary"][st]["mean"]["spurious_changes_per_min"], 1e-9)
            dec_spur = summary[st]["mean"]["spurious_changes_per_min"]
            raw_chg = max(raw_agg["summary"][st]["mean"]["est_changes_per_min"], 1e-9)
            dec_chg = summary[st]["mean"]["est_changes_per_min"]
            frag_reduction_by_style[st] = {
                "spurious_changes_reduction": float(1.0 - dec_spur / raw_spur),
                "total_changes_reduction": float(1.0 - dec_chg / raw_chg),
                "raw_spurious_changes_per_min": float(raw_spur),
                "decoded_spurious_changes_per_min": float(dec_spur),
                "raw_est_changes_per_min": float(raw_chg),
                "decoded_est_changes_per_min": float(dec_chg),
            }

    comp_frag = (
        frag_reduction_by_style["comp"]["spurious_changes_reduction"]
        if "comp" in frag_reduction_by_style
        else None
    )
    return {
        "protocol": "P1_LOPO_6fold_GuitarSet",
        "per_fold": per_fold,
        "summary": summary,
        "fragmentation_reduction": frag_reduction_by_style,
        "gate_check": check_p1_comp_gates(summary["comp"]["mean"], comp_frag),
    }


def evaluate_p2_lpo(track_scores_by_style: dict[str, list[dict[str, float]]]) -> dict[str, Any]:
    """Aggregates P2 Leave-Progression-Out scores across `comp`, `solo`, and `all`."""
    comp_t = track_scores_by_style.get("comp", [])
    solo_t = track_scores_by_style.get("solo", [])
    return {
        "protocol": "P2_Leave_Progression_Out",
        "comp": aggregate_track_scores(comp_t),
        "solo": aggregate_track_scores(solo_t),
        "all": aggregate_track_scores(comp_t + solo_t),
    }


def evaluate_p3_zeroshot(
    egset12_tracks: list[dict[str, float]],
    isolated_tracks: list[dict[str, float]],
) -> dict[str, Any]:
    """Aggregates P3 zero-shot out-of-domain scores (`EGSet12` + clean `isolated-guitar-chords`)."""
    return {
        "protocol": "P3_ZeroShot_OOD",
        "egset12": aggregate_track_scores(egset12_tracks),
        "isolated_guitar_chords": aggregate_track_scores(isolated_tracks),
        "combined": aggregate_track_scores(egset12_tracks + isolated_tracks),
    }


def _check_disjoint(
    a_items: list[dict[str, Any]],
    b_items: list[dict[str, Any]],
    label_a: str,
    label_b: str,
    errors: list[str],
) -> None:
    """Asserts empty intersection between two splits by source_id, PCM MD5, and fpcalc hash."""
    for field in ("source_id", "pcm_22k_md5", "fpcalc_hash"):
        set_a = {str(x[field]) for x in a_items if x.get(field)}
        set_b = {str(x[field]) for x in b_items if x.get(field)}
        overlap = sorted(set_a & set_b)
        if overlap:
            errors.append(
                f"LEAKAGE ({field}) between {label_a} and {label_b}: {len(overlap)} matches (e.g. {overlap[:3]})"
            )


def audit_manifest_cleanroom(manifest: dict[str, Any]) -> tuple[bool, list[str]]:
    """Audits `shared/split_manifest.json` for zero leakage, zero Noise/, and zero blacklist."""
    errors: list[str] = []
    entries_by_id: dict[str, dict[str, Any]] = manifest.get("clips", {})
    if not entries_by_id:
        return False, ["manifest contains no clips"]

    # 1. License / Noise / Blacklist checks on every clip
    for sid, clip in entries_by_id.items():
        rel_path = str(clip.get("rel_path", "")).replace("\\", "/").lower()
        corpus = str(clip.get("corpus", "")).lower()
        joined = f"{sid.lower()} {corpus} {rel_path}"
        if "/noise/" in f"/{rel_path}" or rel_path.startswith("noise/"):
            errors.append(f"AMBER VIOLATION: Noise/ file present: {sid} ({rel_path})")
        if corpus == "egfxset":
            errors.append(f"RFC-0003 VIOLATION: monophonic egfxset excluded from ACR split_manifest: {sid}")
        for bad in BLACKLIST_PATTERNS:
            if bad in joined:
                errors.append(f"BLACKLIST VIOLATION ({bad}): {sid} ({rel_path})")
        if not clip.get("pcm_22k_md5"):
            errors.append(f"MISSING pcm_22k_md5 on clip {sid}")

    def resolve(ids: list[str]) -> list[dict[str, Any]]:
        out = []
        for i in ids:
            if i not in entries_by_id:
                errors.append(f"UNKNOWN source_id in split: {i}")
            else:
                out.append(entries_by_id[i])
        return out

    # 2. P1 6-fold LOPO disjointness
    p1_folds: dict[str, dict[str, list[str]]] = manifest.get("protocols", {}).get("P1_LOPO", {})
    if len(p1_folds) != 6:
        errors.append(f"P1_LOPO must have 6 folds, found {len(p1_folds)}")
    for fold_id, split in p1_folds.items():
        tr = resolve(split.get("train", []))
        va = resolve(split.get("val", []))
        te = resolve(split.get("test", []))
        _check_disjoint(tr, va, f"P1.{fold_id}.train", f"P1.{fold_id}.val", errors)
        _check_disjoint(tr, te, f"P1.{fold_id}.train", f"P1.{fold_id}.test", errors)
        _check_disjoint(va, te, f"P1.{fold_id}.val", f"P1.{fold_id}.test", errors)

    # 3. P2 Leave-Progression-Out disjointness (clip-level + progression_group-level)
    p2 = manifest.get("protocols", {}).get("P2_LPO", {})
    p2_tr = resolve(p2.get("train", []))
    p2_va = resolve(p2.get("val", []))
    p2_te = resolve(p2.get("test", []))
    _check_disjoint(p2_tr, p2_va, "P2.train", "P2.val", errors)
    _check_disjoint(p2_tr, p2_te, "P2.train", "P2.test", errors)
    _check_disjoint(p2_va, p2_te, "P2.val", "P2.test", errors)
    tr_pg = {c.get("progression_group") for c in p2_tr if c.get("progression_group")}
    va_pg = {c.get("progression_group") for c in p2_va if c.get("progression_group")}
    te_pg = {c.get("progression_group") for c in p2_te if c.get("progression_group")}
    if (tr_pg & va_pg) or (tr_pg & te_pg) or (va_pg & te_pg):
        errors.append(
            f"P2 progression_group overlap: tr&va={tr_pg & va_pg}, tr&te={tr_pg & te_pg}, va&te={va_pg & te_pg}"
        )

    # 4. P3 zero-shot vs GuitarSet & active train_aux disjointness
    p3 = manifest.get("protocols", {}).get("P3_ZeroShot", {})
    p3_ids = list(
        dict.fromkeys(
            p3.get("isolated_guitar_chords", [])
            + p3.get("egset12", [])
            + p3.get("p3_note_midi_aux", [])
        )
    )
    p3_all = resolve(p3_ids)
    gs_all = resolve(p2.get("train", []) + p2.get("val", []) + p2.get("test", []))
    train_aux_block = manifest.get("protocols", {}).get("train_aux", {})
    aux_ids = train_aux_block.get("all", [])
    quarantined_ids = set(train_aux_block.get("quarantined_train_aux", []))
    if set(aux_ids) & quarantined_ids:
        errors.append(f"quarantined_train_aux still present in active train_aux.all: {set(aux_ids) & quarantined_ids}")
    aux_all = resolve(aux_ids)
    _check_disjoint(p3_all, gs_all, "P3.test", "GuitarSet", errors)
    _check_disjoint(p3_all, aux_all, "P3.test", "train_aux", errors)
    _check_disjoint(aux_all, gs_all, "train_aux", "GuitarSet", errors)

    return len(errors) == 0, errors
