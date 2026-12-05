"""Official 6-fold GuitarSet LOPO (P1) evaluation of Classical PCP Baseline.

Compares Mode A (Raw Argmax), Mode B (Rust FactoredHsmm), and Mode B-Live (LiveDecoder lag=4)
using `fretcraft_core` + `train/eval/audit_gate.py` on original GuitarSet Harte annotations.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "train" / "eval"))

import fretcraft_core  # noqa: E402
from audit_gate import (  # noqa: E402
    evaluate_p1_lopo,
    evaluate_track,
    frames_to_harte_intervals,
)
from build_split_manifest import extract_guitarset_chords, load_wav_mono_f32  # noqa: E402
from pcp_baseline import predict_chords_pcp_modes  # noqa: E402

SEED = 42


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit_hash(repo_root: Path = ROOT) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def run_eval(
    data_dir: Path,
    manifest_path: Path,
    csv_out: Path,
    json_out: Path,
    locks_path: Path,
    git_commit: str | None = None,
) -> None:
    random.seed(SEED)
    np.random.seed(SEED)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = manifest["clips"]
    p1_lopo = manifest["protocols"]["P1_LOPO"]

    all_test_ids = sorted({sid for fold in p1_lopo.values() for sid in fold["test"]})
    print(f"Evaluating Classical PCP Baseline across {len(all_test_ids)} GuitarSet tracks ...", flush=True)

    per_clip_scores: dict[str, dict[str, dict[str, float]]] = {
        "mode_a_raw_argmax": {},
        "mode_b_rust_hsmm": {},
        "mode_b_live_viterbi": {},
    }

    for idx, sid in enumerate(all_test_ids, 1):
        meta = clips[sid]
        wav_path = data_dir / meta["rel_path"]
        jams_path = data_dir / meta["jams_rel_path"]
        sr, mono = load_wav_mono_f32(wav_path)
        segs, _ann_mode = extract_guitarset_chords(jams_path)
        ref_iv = np.array([[s["time"], s["time"] + s["duration"]] for s in segs], dtype=np.float64)
        ref_lbl = [s["value"] for s in segs]
        total_dur = float(ref_iv.max())

        preds = predict_chords_pcp_modes(
            mono,
            input_sample_rate=sr,
            window="asym_dual_hann",
            enable_tuning_compensation=True,
            live_lag=4,
        )

        for mode_key in ("mode_a_raw_argmax", "mode_b_rust_hsmm", "mode_b_live_viterbi"):
            est_iv, est_lbl = frames_to_harte_intervals(
                preds[mode_key],
                frame_basses=None,
                hop_size=fretcraft_core.HOP_SIZE,
                sample_rate=fretcraft_core.TARGET_SAMPLE_RATE,
                total_duration_sec=total_dur,
            )
            per_clip_scores[mode_key][sid] = dict(evaluate_track(ref_iv, ref_lbl, est_iv, est_lbl))

        if idx % 60 == 0 or idx == len(all_test_ids):
            print(f"  processed {idx}/{len(all_test_ids)} tracks", flush=True)

    def _gather_folds(mode_key: str) -> dict[str, dict[str, list[dict[str, float]]]]:
        folds: dict[str, dict[str, list[dict[str, float]]]] = {}
        for fold_id, split in sorted(p1_lopo.items()):
            folds[fold_id] = {"comp": [], "solo": []}
            for sid in split["test"]:
                style = clips[sid]["style"]
                folds[fold_id][style].append(per_clip_scores[mode_key][sid])
        return folds

    raw_folds = _gather_folds("mode_a_raw_argmax")
    hsmm_folds = _gather_folds("mode_b_rust_hsmm")
    live_folds = _gather_folds("mode_b_live_viterbi")

    res_mode_a = evaluate_p1_lopo(raw_folds, raw_argmax_fold_scores=raw_folds)
    res_mode_b = evaluate_p1_lopo(hsmm_folds, raw_argmax_fold_scores=raw_folds)
    res_live = evaluate_p1_lopo(live_folds, raw_argmax_fold_scores=raw_folds)

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "mode",
        "style",
        "fold",
        "root",
        "majmin",
        "mirex",
        "triads",
        "sevenths",
        "tetrads",
        "overseg",
        "underseg",
        "seg",
        "directional_hamming",
        "ref_changes_per_min",
        "est_changes_per_min",
        "spurious_changes_per_min",
        "frag_reduction_vs_mode_a",
    ]

    def _row(mode: str, style: str, fold_label: str, d: dict[str, float], frag: float | str = "") -> dict[str, Any]:
        return {
            "mode": mode,
            "style": style,
            "fold": fold_label,
            "root": f"{d['root']:.6f}",
            "majmin": f"{d['majmin']:.6f}",
            "mirex": f"{d['mirex']:.6f}",
            "triads": f"{d['triads']:.6f}",
            "sevenths": f"{d['sevenths']:.6f}",
            "tetrads": f"{d['tetrads']:.6f}",
            "overseg": f"{d['overseg']:.6f}",
            "underseg": f"{d['underseg']:.6f}",
            "seg": f"{d['seg']:.6f}",
            "directional_hamming": f"{d['directional_hamming']:.6f}",
            "ref_changes_per_min": f"{d['ref_changes_per_min']:.4f}",
            "est_changes_per_min": f"{d['est_changes_per_min']:.4f}",
            "spurious_changes_per_min": f"{d['spurious_changes_per_min']:.4f}",
            "frag_reduction_vs_mode_a": f"{frag:.6f}" if isinstance(frag, float) else frag,
        }

    with csv_out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for mode_label, res_obj in (
            ("mode_a_raw_argmax", res_mode_a),
            ("mode_b_rust_hsmm", res_mode_b),
            ("mode_b_live_viterbi", res_live),
        ):
            for style in ("comp", "solo", "all"):
                for fold_id in sorted(res_obj["per_fold"].keys()):
                    d = res_obj["per_fold"][fold_id][style]
                    raw_spur = max(res_mode_a["per_fold"][fold_id][style]["spurious_changes_per_min"], 1e-9)
                    frag_fold = 1.0 - (d["spurious_changes_per_min"] / raw_spur)
                    writer.writerow(_row(mode_label, style, fold_id, d, frag_fold))
                writer.writerow(
                    _row(
                        mode_label,
                        style,
                        "mean",
                        res_obj["summary"][style]["mean"],
                        res_obj["fragmentation_reduction"][style]["spurious_changes_reduction"],
                    )
                )
                writer.writerow(_row(mode_label, style, "std", res_obj["summary"][style]["std"], ""))

    vocab_path = ROOT / "shared" / "chord_vocab.json"
    payload = {
        "schema_version": "1.2.0",
        "stage": "02A",
        "execution_env": "kaggle_cpu_cloud" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "linux_cloud",
        "baseline_name": "Classical_KS_PCP_CQT_AsymDualHann",
        "seed": SEED,
        "git_commit": git_commit or git_commit_hash(),
        "locks_sha256": sha256_file(locks_path) if locks_path.exists() else None,
        "chord_vocab_sha256": sha256_file(vocab_path) if vocab_path.exists() else None,
        "split_manifest_sha256": sha256_file(manifest_path),
        "num_tracks_evaluated": len(all_test_ids),
        "results": {
            "mode_a_raw_argmax": res_mode_a,
            "mode_b_rust_hsmm": res_mode_b,
            "mode_b_live_viterbi": res_live,
        },
    }
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {csv_out} and {json_out}", flush=True)
    for mode_label, r in (("Mode A (Raw Argmax)", res_mode_a), ("Mode B (Rust HSMM)", res_mode_b)):
        for st in ("comp", "solo", "all"):
            m = r["summary"][st]["mean"]
            s = r["summary"][st]["std"]
            print(
                f"  {mode_label:20s} [{st:4s}] Root={m['root']*100:.2f}±{s['root']*100:.2f}% "
                f"MajMin={m['majmin']*100:.2f}±{s['majmin']*100:.2f}% "
                f"MIREX={m['mirex']*100:.2f}±{s['mirex']*100:.2f}% "
                f"Triads={m['triads']*100:.2f}% Sevenths={m['sevenths']*100:.2f}% "
                f"Spur/min={m['spurious_changes_per_min']:.2f}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate GuitarSet P1 Classical PCP Baseline")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("FRETCRAFT_DATA_RAW", "/tmp/data_raw")))
    parser.add_argument("--manifest", type=Path, default=Path("/kaggle/working/split_manifest.json"))
    parser.add_argument("--csv-out", type=Path, default=Path("/kaggle/working/baseline_pcp.csv"))
    parser.add_argument("--json-out", type=Path, default=Path("/kaggle/working/baseline_pcp_p1.json"))
    parser.add_argument("--locks-path", type=Path, default=ROOT / "shared" / "LOCKS.json")
    parser.add_argument("--git-commit", type=str, default=None)
    args = parser.parse_args()
    run_eval(args.data_dir, args.manifest, args.csv_out, args.json_out, args.locks_path, args.git_commit)


if __name__ == "__main__":
    main()
