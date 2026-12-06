"""Kaggle CPU Kernel `johndoee32/fretcraft-02b-labels` (~45s Performed-Relabel Patch).

Mounts `johndoee32/fretcraft-code-bundle`, `johndoee32/fretcraft-02a-ingest`, and
`johndoee32/fretcraft-02b-shards` on CPU (`0` GPU hours) without recomputing `2.720 GiB` of CQT
feature binaries:
1. Extracts `annotations.tar.gz` and loads `labels_i16.bin` + `shards_index.json`.
2. Re-extracts GuitarSet annotations using the authoritative `performed` (`semi-automatic`) tier
   matching `stage_02a_analyze.py` across all 360 GuitarSet clips and their 720 augmented copies.
3. Leaves all `synth_cleanroom`, `isolated_guitar_chords`, `guitar_techs` (`-100`), and `egset12` (`-100`)
   frame labels untouched.
4. Recomputes exact `corpus_distribution_summary.csv`, verifies empirical match with Tahap 02A
   `performed` distributions, and writes authoritative `labels_i16.bin`,
   `corpus_distribution_summary.csv`, and `phase02b_shards_audit.json`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ANN_TMP = Path("/tmp/ann_relabel_02b")
OUT_DEFAULT = Path("/kaggle/working")
TARGET_SR = 22_050
HOP_SIZE = 1024


def find_dir_containing(filename: str, required_sibling: str | None = None) -> Path:
    root = Path("/kaggle/input")
    for p in root.rglob(filename):
        parent = p.parent
        if required_sibling is None or (parent / required_sibling).exists():
            return parent
    raise FileNotFoundError(f"Could not find {filename} under {root}")


def _label_durations_from_slice(frame_labels: np.ndarray, hop_sec: float = HOP_SIZE / float(TARGET_SR)) -> dict[str, float]:
    from train.data.synth_cleanroom import IGNORE_INDEX, QUALITIES

    r_col = frame_labels[:, 0]
    q_col = frame_labels[:, 1]
    b_col = frame_labels[:, 2]

    mask_x = (r_col == IGNORE_INDEX) | (q_col == IGNORE_INDEX)
    mask_n = (~mask_x) & ((r_col == 12) | (q_col == 11))
    chord_mask = (~mask_x) & (~mask_n)

    out: dict[str, float] = {
        "N": float(np.sum(mask_n)) * hop_sec,
        "X": float(np.sum(mask_x)) * hop_sec,
        "slash_inversions": float(np.sum(chord_mask & (b_col != r_col) & (b_col >= 0) & (b_col < 12))) * hop_sec,
        "labeled_sec": float(np.sum(chord_mask) + np.sum(mask_n)) * hop_sec,
        "total_sec": float(frame_labels.shape[0]) * hop_sec,
    }
    for qi, qname in enumerate(QUALITIES):
        out[qname] = float(np.sum(chord_mask & (q_col == qi))) * hop_sec
    return out


def main() -> None:
    t0 = time.monotonic()
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mir_eval>=0.8"], check=True)

    bundle_dir = find_dir_containing("Cargo.toml", "train")
    ingest_dir = find_dir_containing("annotations.tar.gz", "curated_index.json")
    shards_dir = find_dir_containing("shards_index.json", "labels_i16.bin")

    sys.path.insert(0, str(bundle_dir))
    sys.path.insert(0, str(bundle_dir / "train" / "eval"))
    sys.path.insert(0, str(bundle_dir / "train" / "kaggle" / "shards_02b"))

    from audit_gate import parse_harte_label  # noqa: E402
    from build_02b_shards import extract_guitarset_chords  # noqa: E402
    from train.data.synth_cleanroom import QUALITIES, intervals_to_frame_labels  # noqa: E402

    shutil.rmtree(ANN_TMP, ignore_errors=True)
    ANN_TMP.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(ingest_dir / "annotations.tar.gz", "r:gz") as tf:
            tf.extractall(ANN_TMP)

        manifest = json.loads((bundle_dir / "shared" / "split_manifest.json").read_text(encoding="utf-8"))
        shards_index = json.loads((shards_dir / "shards_index.json").read_text(encoding="utf-8"))
        audit_v3 = json.loads((shards_dir / "phase02b_shards_audit.json").read_text(encoding="utf-8"))

        raw_lbl_bytes = (shards_dir / "labels_i16.bin").read_bytes()
        labels = np.frombuffer(raw_lbl_bytes, dtype="<i2").reshape(-1, 5).copy()
        total_frames = int(shards_index["total_student_frames"])
        assert labels.shape == (total_frames, 5), f"Shape mismatch: {labels.shape} != ({total_frames}, 5)"

        clips = shards_index["clips"]
        gs_parents_modes: dict[str, str] = {}
        gs_interval_cache: dict[str, list[tuple[float, float, int, int, int]]] = {}

        # 1. Replace GuitarSet frame labels using authoritative `performed` JAMS tier
        relabeled_clips = 0
        for rec in clips:
            if rec.get("corpus") != "guitarset":
                continue
            psid = rec["parent_source_id"]
            if psid not in gs_interval_cache:
                jams_rel = manifest["clips"][psid]["jams_rel_path"]
                segs, mode = extract_guitarset_chords(ANN_TMP / jams_rel)
                gs_parents_modes[psid] = mode
                assert mode == "performed", f"Expected performed tier for {psid}, got {mode!r}"
                gs_interval_cache[psid] = [
                    (
                        float(s["time"]),
                        float(s["time"] + s["duration"]),
                        int(parsed["root_idx"]),
                        int(parsed["quality_idx"]),
                        int(parsed["bass_idx"]),
                    )
                    for s in segs
                    for parsed in (parse_harte_label(s["value"]),)
                ]
            off = int(rec["student_frame_offset"])
            n_fr = int(rec["student_num_frames"])
            labels[off : off + n_fr] = intervals_to_frame_labels(
                gs_interval_cache[psid], n_frames=n_fr, hop_size=HOP_SIZE, sr=TARGET_SR
            )
            relabeled_clips += 1

        assert len(gs_parents_modes) == 360, f"Expected 360 GuitarSet parents, got {len(gs_parents_modes)}"
        assert relabeled_clips == 1080, f"Expected 1080 GuitarSet clean+aug clips, got {relabeled_clips}"
        print(f"Relabeled {relabeled_clips} GuitarSet clips ({len(gs_parents_modes)}/360 performed verified).", flush=True)

        # 2. Recompute exact frame-accurate corpus distribution summary across all 5 regimes
        per_clip_durs: dict[str, dict[str, float]] = {}
        corpus_dur_buckets: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for rec in clips:
            c_name = rec.get("corpus")
            if c_name not in ("guitarset", "synth_cleanroom"):
                continue
            off = int(rec["student_frame_offset"])
            n_fr = int(rec["student_num_frames"])
            d_stats = _label_durations_from_slice(labels[off : off + n_fr])
            per_clip_durs[rec["source_id"]] = d_stats
            is_aug = bool(rec.get("is_augmented", False))
            if c_name == "guitarset" and not is_aug:
                bname = "guitarset_real_all"
            elif c_name == "guitarset" and is_aug:
                bname = "guitarset_aug_only"
            elif c_name == "synth_cleanroom" and not is_aug:
                bname = "synth_cleanroom_clean"
            else:
                bname = "synth_cleanroom_aug"
            for dk, dv in d_stats.items():
                corpus_dur_buckets[bname][dk] += dv

        p1_fold_effective_durs: list[dict[str, float]] = []
        for _, fspec in sorted(manifest["protocols"]["P1_LOPO"].items()):
            tr_set = set(fspec["train"])
            f_dur: dict[str, float] = defaultdict(float)
            for rec in clips:
                if (rec.get("corpus") == "guitarset" and rec.get("parent_source_id") in tr_set) or (
                    rec.get("corpus") == "synth_cleanroom"
                ):
                    for dk, dv in per_clip_durs[rec["source_id"]].items():
                        f_dur[dk] += dv
            p1_fold_effective_durs.append(dict(f_dur))

        p1_mean_eff: dict[str, float] = defaultdict(float)
        for fd in p1_fold_effective_durs:
            for dk, dv in fd.items():
                p1_mean_eff[dk] += dv / len(p1_fold_effective_durs)

        clean_only_combined: dict[str, float] = defaultdict(float)
        for bname in ("guitarset_real_all", "synth_cleanroom_clean"):
            for dk, dv in corpus_dur_buckets[bname].items():
                clean_only_combined[dk] += dv

        all_train_eff: dict[str, float] = defaultdict(float)
        for bname in ("guitarset_real_all", "guitarset_aug_only", "synth_cleanroom_clean", "synth_cleanroom_aug"):
            for dk, dv in corpus_dur_buckets[bname].items():
                all_train_eff[dk] += dv

        classes_order = list(QUALITIES) + ["N", "X", "slash_inversions"]
        regimes = [
            ("guitarset_real_before", corpus_dur_buckets["guitarset_real_all"]),
            ("synth_cleanroom_only", corpus_dur_buckets["synth_cleanroom_clean"]),
            ("combined_clean_after", clean_only_combined),
            ("p1_fold_mean_train_with_aug", p1_mean_eff),
            ("all_train_with_aug", all_train_eff),
        ]
        dist_rows: list[dict[str, Any]] = []
        pct_lookup: dict[tuple[str, str], float] = {}
        for reg_name, bkt in regimes:
            tot_s = max(float(bkt.get("total_sec", 0.0)), 1e-6)
            for cls_name in classes_order:
                sec = float(bkt.get(cls_name, 0.0))
                pct = 100.0 * sec / tot_s
                pct_lookup[(reg_name, cls_name)] = pct
                dist_rows.append(
                    {
                        "regime": reg_name,
                        "class_label": cls_name,
                        "duration_sec": round(sec, 3),
                        "duration_hours": round(sec / 3600.0, 4),
                        "pct_of_regime": round(pct, 4),
                        "total_regime_sec": round(tot_s, 3),
                    }
                )

        # Assert empirical match with Tahap 02A performed GuitarSet distribution
        assert pct_lookup[("guitarset_real_before", "maj7")] > 5.0
        assert pct_lookup[("guitarset_real_before", "min7")] > 5.0
        assert pct_lookup[("guitarset_real_before", "5")] > 7.0
        assert pct_lookup[("guitarset_real_before", "slash_inversions")] > 20.0
        assert pct_lookup[("guitarset_real_before", "dim")] > 0.10
        assert pct_lookup[("guitarset_real_before", "aug")] > 0.20
        assert pct_lookup[("guitarset_real_before", "N")] == 0.0

        # 3. Write updated persistent labels_i16.bin + light CSV & audit JSON
        OUT_DEFAULT.mkdir(parents=True, exist_ok=True)
        lbl_out = OUT_DEFAULT / "labels_i16.bin"
        csv_out = OUT_DEFAULT / "corpus_distribution_summary.csv"
        audit_out = OUT_DEFAULT / "phase02b_shards_audit.json"

        lbl_out.write_bytes(labels.astype("<i2").tobytes())
        with csv_out.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(
                fh,
                fieldnames=["regime", "class_label", "duration_sec", "duration_hours", "pct_of_regime", "total_regime_sec"],
            )
            w.writeheader()
            w.writerows(dist_rows)

        lbl_size = lbl_out.stat().st_size
        shards_bytes = int(audit_v3["shards_storage"]["total_working_bytes"])
        # Labels kernel supersedes v3 labels_i16.bin; combined footprint = v3 CQT features/index + performed labels
        prev_lbl_size = int(audit_v3["shards_storage"]["files"]["labels_i16.bin"])
        combined_bytes = shards_bytes - prev_lbl_size + lbl_size
        assert combined_bytes <= 4_000_000_000

        audit_v3["kernel_id"] = "johndoee32/fretcraft-02b-shards"
        audit_v3["labels_kernel_id"] = "johndoee32/fretcraft-02b-labels"
        audit_v3["guitarset_annotation_mode"] = "performed"
        audit_v3["guitarset_performed_clips_verified"] = len(gs_parents_modes)
        audit_v3["guitarset_clips_relabeled"] = relabeled_clips
        audit_v3["relabel_elapsed_sec"] = round(time.monotonic() - t0, 2)
        audit_v3["shards_storage"]["combined_02b_bytes"] = combined_bytes
        audit_v3["shards_storage"]["combined_02b_gb"] = round(combined_bytes / (1024**3), 4)
        audit_v3["labels_performed_sha256"] = hashlib.sha256(lbl_out.read_bytes()).hexdigest()
        audit_v3["corpus_distribution_csv_sha256"] = hashlib.sha256(csv_out.read_bytes()).hexdigest()

        audit_out.write_text(json.dumps(audit_v3, indent=2) + "\n", encoding="utf-8")
        print(
            f"STAGE_02B_LABELS_COMPLETE | performed=360/360 | guitarset_maj7={pct_lookup[('guitarset_real_before', 'maj7')]:.2f}% | "
            f"slash={pct_lookup[('guitarset_real_before', 'slash_inversions')]:.2f}% | "
            f"combined_gb={combined_bytes / (1024**3):.3f} GiB <= 4.0 GB | elapsed={time.monotonic() - t0:.1f}s",
            flush=True,
        )
    finally:
        shutil.rmtree(ANN_TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
