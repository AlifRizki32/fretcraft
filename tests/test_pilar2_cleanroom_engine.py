"""Unit tests for the 100% Cleanroom MIT Pilar 2 Data Engine (`train/data/pilar2_cleanroom_engine.py`)."""

from __future__ import annotations

import ast
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import pytest

from train.data.pilar2_cleanroom_engine import (
    LABELS_COLS,
    NO_CHORD_PC,
    NO_CHORD_QUAL,
    NO_CHORD_STATE,
    NUM_CQT_BINS,
    QUALITIES,
    QUALITY_INTERVALS,
    build_pilar2_heldout_eval,
    build_pilar2_part_a_acousticpro,
    build_pilar2_part_b_studiosym,
    clean_chord_chroma,
    encode_state,
    load_pilar2_shard,
)

ENGINE_PATH = Path(__file__).resolve().parent.parent / "train" / "data" / "pilar2_cleanroom_engine.py"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assert_canonical_shard(shard_dir: Path, manifest: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feat, lbl, chroma, loaded_man = load_pilar2_shard(shard_dir, mmap=False)
    n = int(manifest["total_frames"])
    assert n > 0
    assert loaded_man["total_frames"] == n
    assert loaded_man["num_clips"] == len(loaded_man["clips"])
    assert feat.dtype == np.float16 and feat.shape == (n, NUM_CQT_BINS)
    assert lbl.dtype == np.int16 and lbl.shape == (n, LABELS_COLS)
    assert chroma.dtype == np.float16 and chroma.shape == (n, 12)

    assert np.all(np.isfinite(feat))
    assert np.all(feat >= 0.0)
    assert np.all(np.isfinite(chroma))
    assert np.all((chroma >= 0.0) & (chroma <= 1.0))

    assert _sha256(shard_dir / manifest["features_file"]) == manifest["sha256_features"]
    assert _sha256(shard_dir / manifest["labels_file"]) == manifest["sha256_labels"]
    assert _sha256(shard_dir / manifest["aux_chroma_file"]) == manifest["sha256_chroma"]

    # Check clip offsets are contiguous and match both start_frame and student_frame_offset aliases
    cursor = 0
    for rec in manifest["clips"]:
        off = int(rec["start_frame"])
        nf = int(rec["num_frames"])
        assert off == cursor
        assert int(rec["student_frame_offset"]) == off
        assert int(rec["student_num_frames"]) == nf
        assert rec["clip_id"] == rec["source_id"]
        assert nf > 0

        seg_lbl = lbl[off : off + nf]
        seg_chr = chroma[off : off + nf]
        # Verify exact 5-column label semantics & clean aux_chroma12 parity
        roots = seg_lbl[:, 0]
        quals = seg_lbl[:, 1]
        basses = seg_lbl[:, 2]
        states = seg_lbl[:, 3]
        bnds = seg_lbl[:, 4]

        assert np.all(((roots >= 0) & (roots <= 12)))
        assert np.all(((quals >= 0) & (quals <= 11)))
        assert np.all(((basses >= 0) & (basses <= 12)))
        assert np.all(((bnds == 0) | (bnds == 1)))
        assert int(bnds[0]) == 0
        if nf > 1:
            expected_bnds = (states[1:] != states[:-1]).astype(np.int16)
            assert np.array_equal(bnds[1:], expected_bnds)

        for t in (0, nf // 2, nf - 1):
            r, q, b, st = int(roots[t]), int(quals[t]), int(basses[t]), int(states[t])
            if r == NO_CHORD_PC or q == NO_CHORD_QUAL:
                assert (r, q, b, st) == (NO_CHORD_PC, NO_CHORD_QUAL, NO_CHORD_PC, NO_CHORD_STATE)
                assert np.allclose(seg_chr[t].astype(np.float32), 0.0)
            else:
                assert st == encode_state(r, q)
                assert 0 <= b < 12
                expected_c = clean_chord_chroma(r, q)
                assert np.allclose(seg_chr[t].astype(np.float32), expected_c, atol=1e-3)
        cursor += nf
    assert cursor == n

    # Zero stray temporary files left behind
    stray = [p.name for p in shard_dir.iterdir() if p.name.endswith(".tmp")]
    assert stray == []
    return feat, lbl, chroma


def test_cleanroom_mit_imports_and_bundle_size() -> None:
    """Guarantees zero GPL/external-audio imports and lean bundle size budget."""
    raw = ENGINE_PATH.read_text(encoding="utf-8")
    size_bytes = ENGINE_PATH.stat().st_size
    assert size_bytes <= 48 * 1024, f"pilar2_cleanroom_engine.py too large for bundle budget: {size_bytes} B"

    tree = ast.parse(raw)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])

    forbidden = {"pedalboard", "soundfile", "fluidsynth", "sfizz", "urllib", "requests", "librosa", "torchaudio"}
    assert imported.isdisjoint(forbidden), f"Forbidden cleanroom imports found: {imported & forbidden}"


def test_part_a_acousticpro_tiny_build_and_idempotent_cache(tmp_path: Path) -> None:
    out_dir = tmp_path / "part_a"
    t0 = time.perf_counter()
    man = build_pilar2_part_a_acousticpro(out_dir, seed=20260701, scale=0.003, num_workers=1)
    dt_build = time.perf_counter() - t0
    assert dt_build < 20.0, f"Tiny Part A build too slow: {dt_build:.2f}s"

    feat, lbl, chroma = _assert_canonical_shard(out_dir, man)

    # All 11 qualities + N + triad-bleed controls must be present
    present_quals = set(int(q) for q in np.unique(lbl[:, 1]))
    assert set(range(len(QUALITIES))).issubset(present_quals)
    assert NO_CHORD_QUAL in present_quals

    bleed_clips = [c for c in man["clips"] if c["has_bleed"]]
    assert len(bleed_clips) >= 1
    for bc in bleed_clips:
        assert bc["bleed_db"] is not None and -18.5 <= float(bc["bleed_db"]) <= -7.5
        s, nf = int(bc["start_frame"]), int(bc["num_frames"])
        seg_q = lbl[s : s + nf, 1]
        seg_c = chroma[s : s + nf].astype(np.float32)
        # Clean base triad labeling & exact 3-tone clean chroma (zero bleed leakage!)
        assert np.all((seg_q == 0) | (seg_q == 1))
        assert np.allclose(seg_c.sum(axis=1), 3.0, atol=1e-2)

    # Stage-2 norm_stats distribution sanity on active chord frames
    active = feat[lbl[:, 3] != NO_CHORD_STATE].astype(np.float32)
    assert active.shape[0] > 100
    mean_all = float(active.mean())
    std_all = float(active.std())
    mean_hi = float(active[:, 96:].mean())
    assert 0.0015 <= mean_all <= 0.06, f"Unexpected CQT log1p mean={mean_all:.5f}"
    assert std_all >= 0.003, f"Unexpected CQT log1p std={std_all:.5f}"
    assert mean_hi > 0.0002, f"Upper CQT bins too dark: {mean_hi:.6f}"

    # Idempotent cache skip check (mtime untouched & identical manifest)
    f_path = out_dir / "features_fp16.bin"
    mtime_before = f_path.stat().st_mtime_ns
    man_cached = build_pilar2_part_a_acousticpro(out_dir, seed=20260701, scale=0.003, num_workers=1)
    assert f_path.stat().st_mtime_ns == mtime_before
    assert man_cached["sha256_features"] == man["sha256_features"]


def test_part_b_studiosym_tiny_build(tmp_path: Path) -> None:
    out_dir = tmp_path / "part_b"
    man = build_pilar2_part_b_studiosym(out_dir, seed=20260702, scale=0.003, num_workers=1)
    feat, lbl, chroma = _assert_canonical_shard(out_dir, man)

    tags = {c["quality_tag"] for c in man["clips"]}
    assert tags == {"ballad_6_8", "pop_rock_4_4", "jazz_pop", "modulation"}
    assert all(bool(c["is_multistem"]) for c in man["clips"])

    # Slash-chord inversions present in multi-stem songs
    valid = lbl[:, 3] != NO_CHORD_STATE
    has_slash = bool(np.any(lbl[valid, 0] != lbl[valid, 2]))
    assert has_slash, "Expected real slash-chord bass frames (e.g. G/B) in Part B songs"

    # Active multi-stem feature energy sanity
    assert float(feat.astype(np.float32).mean()) > 0.002
    assert float(chroma.astype(np.float32).sum(axis=1).mean()) >= 2.5


def test_heldout_eval_tiny_build_and_mmap(tmp_path: Path) -> None:
    out_dir = tmp_path / "heldout"
    man = build_pilar2_heldout_eval(out_dir, seed=20260799, scale=0.003, num_workers=1)
    feat, lbl, chroma = _assert_canonical_shard(out_dir, man)

    g4_ac = [c for c in man["clips"] if c["subset"] == "g4_acousticpro"]
    g4_ms = [c for c in man["clips"] if c["subset"] == "g4_multistem_songs"]

    # 11 qualities + 1 mixed N + 4 bleed levels (-15, -12, -9, -6 dB) = 16 clips
    assert len(g4_ac) == 16
    bleed_dbs = sorted(float(c["bleed_db"]) for c in g4_ac if c["has_bleed"])
    assert bleed_dbs == [-15.0, -12.0, -9.0, -6.0]
    clean_q_clips = [c for c in g4_ac if c["quality_tag"] in QUALITIES]
    assert len(clean_q_clips) == 11
    assert all(not c["has_bleed"] for c in clean_q_clips)

    # Exact 4 benchmark songs
    song_ids = [c["clip_id"] for c in g4_ms]
    assert song_ids == [
        "eval_song_paramore_ballad_bmaj",
        "eval_song_pop_gmaj_slash_fast",
        "eval_song_jazzpop_cmaj_borrowed",
        "eval_song_modulation_g_to_a",
    ]
    # Paramore ballad has open drone bleed enabled; modulation song shifts G (7) -> A (9)
    assert g4_ms[0]["has_bleed"] is True
    mod_rec = g4_ms[3]
    ms, mn = int(mod_rec["start_frame"]), int(mod_rec["num_frames"])
    first_half_roots = set(int(r) for r in np.unique(lbl[ms : ms + mn // 2, 0]))
    second_half_roots = set(int(r) for r in np.unique(lbl[ms + mn // 2 : ms + mn, 0]))
    assert 7 in first_half_roots and 9 in second_half_roots

    # Verify mmap loader matches in-memory loader byte-for-byte
    f_mm, l_mm, c_mm, _ = load_pilar2_shard(out_dir, mmap=True)
    assert np.array_equal(f_mm, feat)
    assert np.array_equal(l_mm, lbl)
    assert np.array_equal(c_mm, chroma)
    del f_mm, l_mm, c_mm


def test_multiworker_bit_exact_determinism(tmp_path: Path) -> None:
    """Verifies `num_workers=2` produces bit-identical SHA-256 shards as `num_workers=1`."""
    d1 = tmp_path / "w1"
    d2 = tmp_path / "w2"
    m1 = build_pilar2_part_b_studiosym(d1, seed=20260755, scale=0.003, num_workers=1)
    m2 = build_pilar2_part_b_studiosym(d2, seed=20260755, scale=0.003, num_workers=2)
    assert m1["sha256_features"] == m2["sha256_features"]
    assert m1["sha256_labels"] == m2["sha256_labels"]
    assert m1["sha256_chroma"] == m2["sha256_chroma"]


def test_shard_dataset_pilar2_end_to_end_integration(tmp_path: Path) -> None:
    """Verifies Part A + Part B shards mount cleanly in `FretCraftShardDataset` (`L_a=2` & `L_a=15`)."""
    import json

    from train.data.shard_dataset import FretCraftShardDataset

    # Build tiny Part A & Part B shards
    dir_a = tmp_path / "pilar2_a"
    dir_b = tmp_path / "pilar2_b"
    man_a = build_pilar2_part_a_acousticpro(dir_a, seed=20260701, scale=0.003, num_workers=1)
    man_b = build_pilar2_part_b_studiosym(dir_b, seed=20260702, scale=0.003, num_workers=1)

    # Create minimal synthetic base 02B directory (synthetic_dry_run=True)
    base_dir = tmp_path / "base_02b"
    base_dir.mkdir()
    n_base = 80
    base_feat = np.full((n_base, NUM_CQT_BINS), 0.01, dtype="<f2")
    base_lbl = np.zeros((n_base, LABELS_COLS), dtype="<i2")
    base_lbl[:, 0], base_lbl[:, 1], base_lbl[:, 2], base_lbl[:, 3] = 0, 0, 0, 0
    (base_dir / "student_hybrid_asym_vqt_fp16.bin").write_bytes(base_feat.tobytes())
    (base_dir / "labels_i16.bin").write_bytes(base_lbl.tobytes())
    (base_dir / "shards_index.json").write_text(
        json.dumps(
            {
                "labels_file": "labels_i16.bin",
                "total_student_frames": n_base,
                "student_files": {"hybrid_asym_vqt": "student_hybrid_asym_vqt_fp16.bin"},
                "clips": [
                    {
                        "source_id": "gs_train_0",
                        "parent_source_id": "gs_train_0",
                        "corpus": "guitarset",
                        "student_frame_offset": 0,
                        "student_num_frames": 40,
                        "is_augmented": False,
                    },
                    {
                        "source_id": "gs_val_0",
                        "parent_source_id": "gs_val_0",
                        "corpus": "guitarset",
                        "student_frame_offset": 40,
                        "student_num_frames": 40,
                        "is_augmented": False,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    split_man = {
        "protocols": {
            "P1_LOPO": {
                "fold_00": {"train": ["gs_train_0"], "val": ["gs_val_0"], "test": []}
            }
        }
    }
    norm_stats = {
        "P1_LOPO": {
            "fold_00": {
                "windows": {
                    "hybrid_asym_vqt": {
                        "mean": [0.008] * NUM_CQT_BINS,
                        "std": [0.02] * NUM_CQT_BINS,
                    }
                }
            }
        }
    }

    ds_train = FretCraftShardDataset(
        shards_dir=base_dir,
        labels_dir=base_dir,
        split_manifest=split_man,
        norm_stats=norm_stats,
        window_name="hybrid_asym_vqt",
        protocol="P1_LOPO",
        fold_id="fold_00",
        split="train",
        window_len=32,
        lookahead=15,
        synthetic_dry_run=True,
        extra_train_shard_dirs=[dir_a, dir_b],
        pilar2_loss_weight=0.65,
    )
    expected_extra = int(man_a["total_frames"]) + int(man_b["total_frames"])
    assert ds_train.extra_train_frames == expected_extra
    assert len(ds_train) == 40 + expected_extra

    # Sample both single-item and vectorized batch spanning base + Part A + Part B
    batch = ds_train.__getitems__([0, 45, 40 + int(man_a["total_frames"]) + 10])
    assert batch["x"].shape == (3, 32, NUM_CQT_BINS)
    assert batch["aux_chroma"].shape == (3, 12)
    assert np.all(np.isfinite(batch["x"].numpy()))
    assert np.all(np.isfinite(batch["aux_chroma"].numpy()))

    priors = ds_train.compute_train_quality_priors()
    assert priors.shape == (12,) and np.isclose(float(priors.sum()), 1.0, atol=1e-5)
    assert np.all(priors > 0.0)

    # Confirm ZERO leakage into val split even if extra_train_shard_dirs is passed
    ds_val = FretCraftShardDataset(
        shards_dir=base_dir,
        labels_dir=base_dir,
        split_manifest=split_man,
        norm_stats=norm_stats,
        window_name="hybrid_asym_vqt",
        protocol="P1_LOPO",
        fold_id="fold_00",
        split="val",
        window_len=32,
        lookahead=15,
        synthetic_dry_run=True,
        shared_buffers=ds_train.export_shared_buffers(),
        extra_train_shard_dirs=[dir_a, dir_b],
    )
    assert ds_val.extra_train_frames == 0
    assert len(ds_val) == 40

