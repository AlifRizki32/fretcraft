"""Synthetic unit tests for `shared/chord_vocab.json` and `train/eval/audit_gate.py` (0 MB local data)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mir_eval
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train" / "eval"))

import fretcraft_core  # noqa: E402
from audit_gate import (  # noqa: E402
    HARTE_QUALITIES,
    IGNORE_INDEX,
    NO_CHORD_STATE,
    NUM_CHORD_STATES,
    ROOTS,
    audit_manifest_cleanroom,
    check_p1_comp_gates,
    evaluate_track,
    frames_to_harte_intervals,
    load_chord_vocab,
    parse_harte_label,
    state_bass_to_harte,
)


def test_chord_vocab_aligns_100_percent_with_rust_viterbi() -> None:
    vocab = load_chord_vocab(ROOT / "shared" / "chord_vocab.json")
    assert vocab["roots"] == [*ROOTS, "N"]
    assert vocab["qualities"] == [*HARTE_QUALITIES, "N"]
    assert vocab["bass"] == [*ROOTS, "N"]
    states = vocab["decoder_states_133"]["states"]
    assert len(states) == NUM_CHORD_STATES == 133

    for entry in states:
        s = entry["state"]
        if s == NO_CHORD_STATE:
            assert fretcraft_core.decode_chord_state(s) is None
            assert entry["root"] == "N"
            assert entry["quality"] == "N"
            assert entry["harte"] == "N"
            assert fretcraft_core.chord_symbol(s, None) == "N"
        else:
            r_idx, q_idx = fretcraft_core.decode_chord_state(s)
            assert entry["root_idx"] == r_idx
            assert entry["quality_idx"] == q_idx
            assert fretcraft_core.encode_chord_state(r_idx, q_idx) == s
            assert entry["harte"] == f"{ROOTS[r_idx]}:{HARTE_QUALITIES[q_idx]}"
            assert entry["symbol"] == fretcraft_core.chord_symbol(s, None)


def test_state_bass_to_harte_all_133_states_and_12_bass_classes() -> None:
    vocab = load_chord_vocab()
    for s in range(NUM_CHORD_STATES - 1):
        r_idx = s // 11
        q_idx = s % 11
        expected_bm = np.zeros(12, dtype=int)
        for iv in vocab["quality_intervals"][HARTE_QUALITIES[q_idx]]:
            expected_bm[iv % 12] = 1

        for b_idx in [None, *range(13)]:
            lbl = state_bass_to_harte(s, b_idx)
            mir_eval.chord.validate_chord_label(lbl)
            dec_root, dec_bm, dec_rel_bass = mir_eval.chord.encode(lbl)
            assert dec_root == r_idx
            exp_with_bass = expected_bm.copy()
            exp_with_bass[dec_rel_bass] = 1
            assert np.array_equal(dec_bm, exp_with_bass), f"{lbl}: got {dec_bm} vs {exp_with_bass}"
            if b_idx is None or b_idx == 12 or b_idx == r_idx:
                assert "/" not in lbl
                assert dec_rel_bass == 0
            else:
                assert dec_rel_bass == (b_idx - r_idx) % 12

    assert state_bass_to_harte(NO_CHORD_STATE, None) == "N"
    assert state_bass_to_harte(NO_CHORD_STATE, 12) == "N"
    with pytest.raises(ValueError):
        state_bass_to_harte(NO_CHORD_STATE, 0)
    with pytest.raises(ValueError):
        state_bass_to_harte(133, None)


def test_oov_mapping_and_consistency_rules() -> None:
    oov_cases = [
        ("C:maj6", "maj", 0, 0),
        ("A:min6", "min", 9, 9),
        ("G:9", "7", 7, 7),
        ("F:maj9", "maj7", 5, 5),
        ("D:min9", "min7", 2, 2),
        ("C:minmaj7", "min", 0, 0),
        ("B:dim7", "dim", 11, 11),
        ("D:7sus4", "sus4", 2, 2),
        ("G:11", "7", 7, 7),
        ("A:maj13", "maj7", 9, 9),
        ("E:min11", "min7", 4, 4),
        ("B:min7(b5)", "hdim7", 11, 11),
        ("A:(1,5)", "5", 9, 9),
        ("D:maj/3", "maj", 2, 6),
        ("Db:min7/b7", "min7", 1, 11),
    ]
    for raw, exp_q, exp_r, exp_b in oov_cases:
        p = parse_harte_label(raw)
        assert not p["is_masked"]
        assert p["quality"] == exp_q, f"{raw} -> {p['quality']} != {exp_q}"
        assert p["root_idx"] == exp_r
        assert p["bass_idx"] == exp_b

    p_n = parse_harte_label("N")
    assert p_n["state_133"] == NO_CHORD_STATE
    assert p_n["root_idx"] == 12 and p_n["quality_idx"] == 11 and p_n["bass_idx"] == 12

    p_x = parse_harte_label("X")
    assert p_x["is_masked"] is True
    assert p_x["state_133"] == IGNORE_INDEX and p_x["bass_idx"] == IGNORE_INDEX


def test_audit_gate_original_harte_x_masking_and_fragmentation() -> None:
    ref_iv = np.array([[0.0, 4.0], [4.0, 6.0], [6.0, 10.0]], dtype=np.float64)
    ref_lbl = ["C:maj6", "X", "A:min"]

    est_clean_iv = np.array([[0.0, 6.0], [6.0, 10.0]], dtype=np.float64)
    est_clean_lbl = ["C:maj", "A:min"]
    s_clean = evaluate_track(ref_iv, ref_lbl, est_clean_iv, est_clean_lbl)
    assert s_clean["root"] == pytest.approx(1.0)
    assert s_clean["majmin"] == pytest.approx(1.0)
    assert s_clean["triads"] == pytest.approx(1.0)
    assert s_clean["tetrads"] < 1.0
    assert s_clean["eval_duration_sec"] == pytest.approx(8.0)

    noisy_states = [0 if (i % 2 == 0) else 22 for i in range(120)] + [100] * 80
    est_noisy_iv, est_noisy_lbl = frames_to_harte_intervals(noisy_states)
    s_noisy = evaluate_track(ref_iv, ref_lbl, est_noisy_iv, est_noisy_lbl)
    assert s_noisy["spurious_changes_per_min"] > 50.0
    assert s_noisy["overseg"] < s_clean["overseg"]

    assert check_p1_comp_gates(
        {"majmin": 0.85, "root": 0.88, "mirex": 0.84, "triads": 0.80, "sevenths": 0.71},
        fragmentation_reduction=0.55,
    )["passed"] is True

    assert check_p1_comp_gates(
        {"majmin": 0.819, "root": 0.88, "mirex": 0.84, "triads": 0.80, "sevenths": 0.71},
        fragmentation_reduction=0.55,
    )["passed"] is False


def test_synthetic_cleanroom_manifest_leak_noise_and_blacklist_detection() -> None:
    def _clip(sid: str, rel: str, md5: str, fp: str, pg: str | None = None) -> dict:
        return {
            "source_id": sid,
            "corpus": sid.split(":")[0],
            "rel_path": rel,
            "pcm_22k_md5": md5,
            "fpcalc_hash": fp,
            "progression_group": pg,
        }

    base_clips = {
        "guitarset:c0": _clip("guitarset:c0", "guitarset/0.wav", "m0", "f0", "BN1"),
        "guitarset:c1": _clip("guitarset:c1", "guitarset/1.wav", "m1", "f1", "BN2"),
        "guitarset:c2": _clip("guitarset:c2", "guitarset/2.wav", "m2", "f2", "BN3"),
        "guitarset:c3": _clip("guitarset:c3", "guitarset/3.wav", "m3", "f3", "Funk1"),
        "guitarset:c4": _clip("guitarset:c4", "guitarset/4.wav", "m4", "f4", "Funk3"),
        "guitarset:c5": _clip("guitarset:c5", "guitarset/5.wav", "m5", "f5", "Jazz3"),
        "egset12:01": _clip("egset12:01", "egset12/01.wav", "m6", "f6"),
        "guitar_techs:x": _clip("guitar_techs:x", "guitar_techs/x.wav", "m7", "f7"),
    }
    p1_ok = {
        f"fold_{i:02d}": {
            "train": [f"guitarset:c{j}" for j in range(6) if j not in (i, (i + 1) % 6)],
            "val": [f"guitarset:c{(i + 1) % 6}"],
            "test": [f"guitarset:c{i}"],
        }
        for i in range(6)
    }
    manifest = {
        "clips": base_clips,
        "protocols": {
            "P1_LOPO": p1_ok,
            "P2_LPO": {
                "train": ["guitarset:c0", "guitarset:c1", "guitarset:c3"],
                "val": ["guitarset:c4"],
                "test": ["guitarset:c2", "guitarset:c5"],
            },
            "P3_ZeroShot": {"egset12": ["egset12:01"], "isolated_guitar_chords": []},
            "train_aux": {"all": ["guitar_techs:x"]},
        },
    }
    ok, errs = audit_manifest_cleanroom(manifest)
    assert ok, errs

    # Inject Noise/ violation
    manifest_noise = json.loads(json.dumps(manifest))
    manifest_noise["clips"]["isolated_guitar_chords:n"] = _clip(
        "isolated_guitar_chords:n", "isolated_guitar_chords/data/Train/Noise/n.wav", "m9", "f9"
    )
    ok_n, errs_n = audit_manifest_cleanroom(manifest_noise)
    assert not ok_n and any("Noise/" in e for e in errs_n)

    # Inject cross-split PCM MD5 leak between train_aux and P3 test
    manifest_leak = json.loads(json.dumps(manifest))
    manifest_leak["clips"]["guitar_techs:x"]["pcm_22k_md5"] = "m6"
    ok_l, errs_l = audit_manifest_cleanroom(manifest_leak)
    assert not ok_l and any("LEAKAGE (pcm_22k_md5)" in e for e in errs_l)
