"""Central GPU Dispatcher for `johndoee32/fretcraft-gpu-trainer` (Tahap 04 — T4x2 Resumable).

Created in Tahap 03 (DRY-RUN ONLY in Tahap 03; DO NOT execute Tahap 04 GPU training yet).
Routes `kaggle_stage_mode.txt` modes (`04_TRAIN_TRACK_B`, `04_TRAIN_TRACK_A`,
`04_ABLATION_WINDOWS`, `04_PARETO_GRID`) to `train.trainer.run_parallel_t4x2`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from train.trainer import TrainConfig, run_parallel_t4x2


def find_mounted_dir(filename: str, required_sibling: str | None = None) -> Path:
    root = Path("/kaggle/input")
    for p in root.rglob(filename):
        parent = p.parent
        if required_sibling is None or (parent / required_sibling).exists():
            return parent
    raise FileNotFoundError(f"Could not locate {filename} under {root}")


def build_configs_for_mode(mode: str) -> list[TrainConfig]:
    m = mode.strip().upper()
    if m == "04_TRAIN_TRACK_B":
        return [
            TrainConfig(
                run_id=f"trackB_asym_w32_la2_fold{i:02d}",
                track="B",
                window_name="asym_dual_hann",
                window_len=32,
                lookahead=2,
                protocol="P1_LOPO",
                fold_id=f"fold_{i:02d}",
                enable_hf_backup=True,
            )
            for i in range(6)
        ]
    if m == "04_TRAIN_TRACK_A":
        return [
            TrainConfig(
                run_id=f"trackA_asym_w32_la2_fold{i:02d}",
                track="A",
                window_name="asym_dual_hann",
                window_len=32,
                lookahead=2,
                protocol="P1_LOPO",
                fold_id=f"fold_{i:02d}",
                enable_hf_backup=True,
            )
            for i in range(6)
        ]
    if m == "04_ABLATION_WINDOWS":
        return [
            TrainConfig(
                run_id=f"ablation_{win}_w32_la2_fold00",
                track="B",
                window_name=win,
                window_len=32,
                lookahead=2,
                protocol="P1_LOPO",
                fold_id="fold_00",
                enable_hf_backup=True,
            )
            for win in ("sym_hann", "asym_dual_hann", "causal_gammatone", "hybrid_asym_vqt")
        ]
    if m == "04_PARETO_GRID":
        return [
            TrainConfig(
                run_id=f"pareto_w{w}_la{la}_fold00",
                track="B",
                window_name="asym_dual_hann",
                window_len=w,
                lookahead=la,
                protocol="P1_LOPO",
                fold_id="fold_00",
                enable_hf_backup=True,
            )
            for w in (32, 44)
            for la in (1, 2, 3)
        ]
    raise ValueError(f"Unsupported GPU stage mode: {mode!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="FretCraft Kaggle T4x2 GPU Dispatcher")
    parser.add_argument("--mode", type=str, required=True)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"))
    args = parser.parse_args()

    sys.path.insert(0, str(args.bundle_dir))
    shards_dir = find_mounted_dir("shards_index.json", "student_asym_dual_hann_fp16.bin")
    labels_dir = find_mounted_dir("labels_i16.bin", "corpus_distribution_summary.csv")
    manifest_p = args.bundle_dir / "shared" / "split_manifest.json"
    norm_p = shards_dir / "norm_stats.json"
    if not norm_p.exists():
        norm_p = args.bundle_dir / "shared" / "norm_stats.json"

    configs = build_configs_for_mode(args.mode)
    run_parallel_t4x2(
        configs=configs,
        shards_dir=shards_dir,
        labels_dir=labels_dir,
        manifest_path=manifest_p,
        norm_stats_path=norm_p,
        out_root=args.out_dir,
    )


if __name__ == "__main__":
    main()
