"""Unit & E2E tests for Tahap 04B-1 (`04B1_TRACKB_6FOLD_AND_P2`, P3 chord_label fix, 12x12 CM, fig2/fig3)."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from train.data.shard_dataset import (  # noqa: E402
    FretCraftShardDataset,
    create_synthetic_mini_shard,
)
from train.eval.audit_gate import parse_harte_label  # noqa: E402
from train.eval.decoder_priors import estimate_guitarset_train_priors  # noqa: E402
from train.eval.generate_paper_figures import generate_fig2, generate_fig3  # noqa: E402
from train.kaggle.dispatch_gpu import run_04b1_trackb_6fold_and_p2  # noqa: E402
from train.models.fretcraft_net import FretCraftNetTiny  # noqa: E402
from train.trainer import (  # noqa: E402
    TrainConfig,
    compute_quality_confusion_summary,
    save_checkpoint_safetensors,
)


def test_p3_split_manifest_chord_label_parses_all_774_clips() -> None:
    """Verifies all 774 non-Noise isolated-guitar-chords clips map cleanly via `chord_label` (0 lost)."""
    manifest = json.loads((ROOT / "shared" / "split_manifest.json").read_text(encoding="utf-8"))
    p3_ids = manifest["protocols"]["P3_ZeroShot"]["isolated_guitar_chords"]
    assert len(p3_ids) == 774
    valid_cnt = 0
    for sid in p3_ids:
        clip_meta = manifest["clips"][sid]
        raw_lbl = clip_meta.get("chord_label")
        assert raw_lbl, f"Missing chord_label on {sid}"
        parsed = parse_harte_label(raw_lbl)
        assert not parsed["is_masked"], f"Masked P3 label {raw_lbl!r} on {sid}"
        assert 0 <= int(parsed["state_133"]) <= 132
        valid_cnt += 1
    assert valid_cnt == 774


def test_quality_confusion_summary_exact_metrics() -> None:
    """Verifies 12x12 quality confusion matrix normalization and per-class P/R/F1."""
    cm = np.zeros((12, 12), dtype=np.int64)
    cm[0, 0] = 8
    cm[0, 1] = 2
    cm[1, 1] = 5
    cm[11, 11] = 5
    out = compute_quality_confusion_summary(cm)
    assert out["total_frames"] == 20
    assert out["overall_frame_acc"] == pytest.approx(18.0 / 20.0)
    assert out["per_class"]["maj"]["recall"] == pytest.approx(0.8)
    assert out["per_class"]["maj"]["precision"] == pytest.approx(1.0)
    assert out["per_class"]["min"]["precision"] == pytest.approx(5.0 / 7.0)
    assert out["per_class"]["N"]["f1"] == pytest.approx(1.0)


def _build_synthetic_04b1_bundle(base_dir: Path) -> dict[str, Path]:
    """Creates a synthetic multi-fold P1 (`fold_00..05`) + P2_LPO + P3 (`chord_label`) shard bundle."""
    mini = create_synthetic_mini_shard(
        base_dir / "shards_02b",
        num_train_clips=2,
        num_val_clips=1,
        num_test_clips=1,
        num_synth_clips=1,
        num_masked_gt_clips=0,
        frames_per_clip=36,
    )
    sh_idx = json.loads((mini["shards_dir"] / "shards_index.json").read_text(encoding="utf-8"))
    manifest = json.loads(mini["manifest_path"].read_text(encoding="utf-8"))
    ns = json.loads(mini["norm_stats_path"].read_text(encoding="utf-8"))

    # Add synthetic P3 clip pointing at real features with -100 in labels_i16.bin to prove chord_label override works
    lbl_arr = np.frombuffer((mini["labels_dir"] / "labels_i16.bin").read_bytes(), dtype="<i2").reshape(-1, 5).copy()
    p3_sid = "isolated_guitar_chords:test_C_maj"
    sh_idx["clips"].append(
        {
            "source_id": p3_sid,
            "parent_source_id": p3_sid,
            "corpus": "isolated_guitar_chords",
            "is_augmented": False,
            "style": "comp",
            "student_frame_offset": 0,
            "student_num_frames": 36,
        }
    )
    (mini["shards_dir"] / "shards_index.json").write_text(json.dumps(sh_idx, indent=2), encoding="utf-8")

    f0_spec = manifest["protocols"]["P1_LOPO"]["fold_00"]
    for i in range(1, 6):
        manifest["protocols"]["P1_LOPO"][f"fold_{i:02d}"] = dict(f0_spec)
        ns["P1_LOPO"][f"fold_{i:02d}"] = ns["P1_LOPO"]["fold_00"]
    manifest["protocols"]["P2_LPO"] = dict(f0_spec)
    ns["P2_LPO"] = {"fold_00": ns["P1_LOPO"]["fold_00"]}
    manifest["protocols"]["P3_ZeroShot"] = {"isolated_guitar_chords": [p3_sid]}
    manifest["clips"][p3_sid] = {"source_id": p3_sid, "corpus": "isolated_guitar_chords", "chord_label": "C:maj"}

    bundle_dir = base_dir / "bundle"
    (bundle_dir / "shared").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "shared" / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (mini["shards_dir"] / "norm_stats.json").write_text(json.dumps(ns), encoding="utf-8")
    (bundle_dir / "git_commit.txt").write_text("dryrun_04b1\n", encoding="utf-8")

    # Pre-create synthetic Phase 04A fold_00 checkpoint dir
    f0_ckpt_dir = base_dir / "fold0_04a_ckpt"
    model = FretCraftNetTiny(lookahead=2)
    save_checkpoint_safetensors(model, {"run_id": "fold_00_sw0.5", "next_epoch": 2, "status": "completed"}, f0_ckpt_dir)
    (f0_ckpt_dir / "metrics.jsonl").write_text(
        json.dumps({"epoch": 0, "lr": 0.001, "train_loss": 2.5, "val_loss": 2.1, "val_comp_majmin": 0.55, "val_all_majmin": 0.55, "lambda_kd": 0.0, "epoch_sec": 1.0, "elapsed_sec": 1.0}) + "\n",
        encoding="utf-8",
    )
    (f0_ckpt_dir / "audit_report.json").write_text(json.dumps({"epochs_completed": 1, "peak_vram_mb": 0.0}), encoding="utf-8")

    return {
        "bundle_dir": bundle_dir,
        "shards_dir": mini["shards_dir"],
        "labels_dir": mini["labels_dir"],
        "manifest_path": bundle_dir / "shared" / "split_manifest.json",
        "norm_stats_path": mini["shards_dir"] / "norm_stats.json",
        "fold0_ckpt_dir": f0_ckpt_dir,
    }


def test_p2_lpo_dataset_and_priors_and_04b1_e2e_with_fig2_fig3(tmp_path: Path) -> None:
    """Verifies P2_LPO leak-free loading, full 04B1 dispatcher (fold_00 reeval + P1 + P2 + P3), & fig2/fig3."""
    paths = _build_synthetic_04b1_bundle(tmp_path / "b1")
    manifest = json.loads(paths["manifest_path"].read_text(encoding="utf-8"))
    norm_stats = json.loads(paths["norm_stats_path"].read_text(encoding="utf-8"))

    p2_ds = FretCraftShardDataset(
        shards_dir=paths["shards_dir"],
        labels_dir=paths["labels_dir"],
        split_manifest=manifest,
        norm_stats=norm_stats,
        protocol="P2_LPO",
        fold_id="fold_00",
        split="train",
        synthetic_dry_run=True,
    )
    assert len(p2_ds) > 0
    priors = estimate_guitarset_train_priors(p2_ds.shards_index, p2_ds.labels, manifest, fold_id="fold_00", protocol="P2_LPO")
    assert priors["num_real_guitarset_train_clips"] > 0

    out_dir = tmp_path / "kaggle_working"
    summary = run_04b1_trackb_6fold_and_p2(
        bundle_dir=paths["bundle_dir"],
        shards_dir=paths["shards_dir"],
        labels_dir=paths["labels_dir"],
        out_dir=out_dir,
        hf_guard_info={"blocked": False, "hf_user": "dryrun", "hf_role": "write"},
        work_root=tmp_path / "work_04b1",
        config_overrides={
            "epochs": 1,
            "warmup_epochs": 1,
            "batch_size": 16,
            "eval_batch_size": 32,
            "max_steps_per_epoch": 2,
            "enable_hf_backup": False,
            "synthetic_dry_run": True,
        },
        fold0_local_ckpt_dir=paths["fold0_ckpt_dir"],
        force_parallel_subprocesses=True,
    )

    assert not list(out_dir.rglob("*.safetensors"))
    assert not list(out_dir.rglob("*.pt"))
    sum_json = out_dir / "phase04b1_trackb_summary.json"
    p1_csv = out_dir / "phase04b1_trackb_p1_table.csv"
    ep_csv = out_dir / "phase04b1_trackb_epoch_metrics.csv"
    assert sum_json.exists() and p1_csv.exists() and ep_csv.exists()

    assert len(summary["p1_lopo_6fold"]["mode_b_hsmm"]["per_fold"]) == 6
    assert summary["p3_zero_shot"]["p1_6fold_mean_std"]["mode_b_hsmm"]["mean"]["eval_duration_sec"] > 0.0
    assert summary["p1_confusion_matrix_12x12"]["mode_b_hsmm_comp"]["total_frames"] > 0
    assert "decoders" in summary["p2_lpo"]

    figs_dir = tmp_path / "figs"
    f2_png, f2_pdf = generate_fig2(ep_csv, sum_json, ROOT / "docs" / "paper" / "tables" / "baseline_pcp.csv", figs_dir)
    f3_png, f3_pdf = generate_fig3(sum_json, figs_dir)
    assert f2_png.exists() and f2_png.stat().st_size > 10_000 and f2_pdf.exists()
    assert f3_png.exists() and f3_png.stat().st_size > 10_000 and f3_pdf.exists()
