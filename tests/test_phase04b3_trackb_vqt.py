"""Unit & E2E tests for Tahap 04B-3 (`quality_class_weights`, `BTC-ISMIR19` teacher cache, & `04B3_TRACKB_HYBRID_VQT_6FOLD`)."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from train.data.shard_dataset import (  # noqa: E402
    IGNORE_INDEX,
    FretCraftShardDataset,
    create_synthetic_mini_shard,
)
from train.distill.btc_teacher import (  # noqa: E402
    attach_btc170_cache_to_dataset,
    extract_btc170_logits_cache_from_shard,
    load_btc_ismir19_teacher_track_a,
)
from train.distill.kd_loss import FretCraftMultiTaskLoss  # noqa: E402
from train.kaggle.dispatch_gpu import (  # noqa: E402
    build_configs_for_mode,
    run_04b3_trackb_hybrid_vqt_6fold,
)
from train.models.fretcraft_net import FretCraftNetTiny  # noqa: E402
from train.trainer import save_checkpoint_safetensors  # noqa: E402


def test_quality_class_weights_scales_power5_and_zero_nan_with_ignore_index() -> None:
    """Verifies `quality_class_weights={'5': 1.35}` scales quality loss strictly and stays 0.0 (no NaN) under -100."""
    loss_base = FretCraftMultiTaskLoss(track="B", quality_class_weights=None)
    loss_w5 = FretCraftMultiTaskLoss(track="B", quality_class_weights={"5": 1.35})
    assert float(loss_w5.qual_class_weight[10].item()) == pytest.approx(1.35)
    assert float(loss_w5.qual_class_weight[0].item()) == pytest.approx(1.0)

    bsz = 8
    outputs = {
        "root_logits": torch.randn(bsz, 13, dtype=torch.float32),
        "quality_logits": torch.randn(bsz, 12, dtype=torch.float32),
        "bass_logits": torch.randn(bsz, 13, dtype=torch.float32),
        "boundary_logits": torch.randn(bsz, dtype=torch.float32),
    }
    batch_5 = {
        "root": torch.zeros(bsz, dtype=torch.long),
        "quality": torch.full((bsz,), 10, dtype=torch.long),  # quality='5'
        "bass": torch.zeros(bsz, dtype=torch.long),
        "boundary": torch.zeros(bsz, dtype=torch.float32),
    }
    res_base = loss_base(outputs, batch_5)
    res_w5 = loss_w5(outputs, batch_5)
    assert res_w5["loss_qual"].item() == pytest.approx(res_base["loss_qual"].item() * 1.35, rel=1e-4)

    batch_masked = {
        "root": torch.full((bsz,), IGNORE_INDEX, dtype=torch.long),
        "quality": torch.full((bsz,), IGNORE_INDEX, dtype=torch.long),
        "bass": torch.full((bsz,), IGNORE_INDEX, dtype=torch.long),
        "boundary": torch.zeros(bsz, dtype=torch.float32),
        "boundary_valid": torch.zeros(bsz, dtype=torch.float32),
    }
    res_masked = loss_w5(outputs, batch_masked)
    assert torch.isfinite(res_masked["loss"])
    assert float(res_masked["loss_qual"].item()) == pytest.approx(0.0)
    assert float(res_masked["loss"].item()) == pytest.approx(0.0)


def test_btc_teacher_fallback_and_fp16_ram_logit_cache_extraction(tmp_path: Path) -> None:
    """Verifies BTC loader (clean fallback offline), FP16 RAM cache extraction, and continuous alignment."""
    mini = create_synthetic_mini_shard(
        tmp_path / "mini_btc",
        window_name="hybrid_asym_vqt",
        num_train_clips=2,
        num_val_clips=1,
        num_test_clips=1,
        num_synth_clips=1,
        num_masked_gt_clips=1,
        frames_per_clip=60,
    )
    teacher_bundle = load_btc_ismir19_teacher_track_a(
        cache_dir=tmp_path / "btc_cache",
        device="cpu",
        allow_download=False,
        allow_fallback=True,
    )
    assert teacher_bundle["is_official_btc"] is False
    assert teacher_bundle["timestep"] == 108

    cache = extract_btc170_logits_cache_from_shard(
        teacher_bundle=teacher_bundle,
        shards_dir=mini["shards_dir"],
        device="cpu",
        batch_windows=4,
    )
    arr = cache["logits_170_fp16"]
    assert arr.dtype == np.float16
    assert arr.shape == (mini["shards_index"]["total_teacher_frames"], 170)
    assert np.isfinite(arr.astype(np.float32)).all()

    ds = FretCraftShardDataset(
        shards_dir=mini["shards_dir"],
        labels_dir=mini["labels_dir"],
        split_manifest=mini["split_manifest"],
        norm_stats=mini["norm_stats"],
        window_name="hybrid_asym_vqt",
        protocol="P1_LOPO",
        fold_id="fold_00",
        split="train",
        window_len=32,
        lookahead=2,
        synthetic_dry_run=True,
        preload_ram=True,
    )
    n_att = attach_btc170_cache_to_dataset(ds, mini["shards_index"], arr, window_name="hybrid_asym_vqt")
    assert n_att == len(ds.clips)
    sample = ds[0]
    assert float(sample["has_teacher"].item()) == 1.0
    assert float(sample["teacher_root_probs"].sum().item()) == pytest.approx(1.0, abs=1e-4)
    assert float(sample["teacher_qual_probs"].sum().item()) == pytest.approx(1.0, abs=1e-4)


def _build_synthetic_04b3_bundle(base_dir: Path, frames_per_clip: int = 36) -> dict[str, Any]:
    """Builds a synthetic `hybrid_asym_vqt` bundle with 6 P1 folds, P2_LPO, P3 chord_label, & reused f00/f05 ckpts."""
    mini = create_synthetic_mini_shard(
        base_dir / "shards_02b",
        window_name="hybrid_asym_vqt",
        num_train_clips=2,
        num_val_clips=1,
        num_test_clips=1,
        num_synth_clips=1,
        num_masked_gt_clips=0,
        frames_per_clip=frames_per_clip,
    )
    shards_dir = mini["shards_dir"]
    sh_idx = json.loads((shards_dir / "shards_index.json").read_text(encoding="utf-8"))
    manifest = json.loads(mini["manifest_path"].read_text(encoding="utf-8"))
    ns = json.loads(mini["norm_stats_path"].read_text(encoding="utf-8"))

    # Also ensure student_asym_dual_hann_fp16.bin sibling is present if dispatch_gpu CLI checks it
    vqt_bytes = (shards_dir / "student_hybrid_asym_vqt_fp16.bin").read_bytes()
    (shards_dir / "student_asym_dual_hann_fp16.bin").write_bytes(vqt_bytes)

    p3_sid = "isolated_guitar_chords:test_D_maj"
    sh_idx["clips"].append(
        {
            "source_id": p3_sid,
            "parent_source_id": p3_sid,
            "corpus": "isolated_guitar_chords",
            "is_augmented": False,
            "style": "comp",
            "student_frame_offset": 0,
            "student_num_frames": frames_per_clip,
        }
    )
    (shards_dir / "shards_index.json").write_text(json.dumps(sh_idx, indent=2), encoding="utf-8")

    f0_spec = manifest["protocols"]["P1_LOPO"]["fold_00"]
    for i in range(1, 6):
        manifest["protocols"]["P1_LOPO"][f"fold_{i:02d}"] = dict(f0_spec)
        ns["P1_LOPO"][f"fold_{i:02d}"] = ns["P1_LOPO"]["fold_00"]
    manifest["protocols"]["P2_LPO"] = dict(f0_spec)
    ns["P2_LPO"] = {"fold_00": ns["P1_LOPO"]["fold_00"]}
    manifest["protocols"]["P3_ZeroShot"] = {"isolated_guitar_chords": [p3_sid]}
    manifest["clips"][p3_sid] = {"source_id": p3_sid, "corpus": "isolated_guitar_chords", "chord_label": "D:maj"}

    # Add quality='5' frames in test split so power5_diagnostics_comp exercises non-zero denominator
    lbl_p = mini["labels_dir"] / "labels_i16.bin"
    lbl_arr = np.frombuffer(lbl_p.read_bytes(), dtype="<i2").reshape(-1, 5).copy()
    test_sid = f0_spec["test"][0]
    for rec in sh_idx["clips"]:
        if rec["source_id"] == test_sid:
            o0 = int(rec["student_frame_offset"])
            lbl_arr[o0 : o0 + 4, 0] = 0
            lbl_arr[o0 : o0 + 4, 1] = 10
            lbl_arr[o0 : o0 + 4, 2] = 0
            lbl_arr[o0 : o0 + 4, 3] = 10
            break
    lbl_p.write_bytes(lbl_arr.tobytes())

    bundle_dir = base_dir / "bundle"
    (bundle_dir / "shared").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "shared" / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (shards_dir / "norm_stats.json").write_text(json.dumps(ns), encoding="utf-8")
    (bundle_dir / "git_commit.txt").write_text("dryrun_04b3\n", encoding="utf-8")

    reused_dirs: dict[str, Path] = {}
    for fid in ("fold_00", "fold_05"):
        r_dir = base_dir / f"reused_vqt_{fid}"
        model = FretCraftNetTiny(lookahead=2)
        save_checkpoint_safetensors(model, {"run_id": fid, "next_epoch": 10, "status": "completed"}, r_dir)
        (r_dir / "metrics.jsonl").write_text(
            json.dumps({"epoch": 0, "train_loss": 2.1, "val_loss": 2.0, "val_comp_majmin": 0.65}) + "\n",
            encoding="utf-8",
        )
        (r_dir / "audit_report.json").write_text(
            json.dumps({"epochs_completed": 10, "peak_vram_mb": 0.0, "mean_epoch_sec": 1.0}), encoding="utf-8"
        )
        reused_dirs[fid] = r_dir

    return {
        "bundle_dir": bundle_dir,
        "shards_dir": shards_dir,
        "labels_dir": mini["labels_dir"],
        "reused_dirs": reused_dirs,
    }


def test_04b3_configs_and_e2e_synthetic_6fold_vqt(tmp_path: Path) -> None:
    """Verifies 5 configs + fold_00/05 reuse, quality_class_weights={'5': 1.35}, and strictly 3 output files."""
    cfgs = build_configs_for_mode("04B3_TRACKB_HYBRID_VQT_6FOLD")
    assert [(c.run_id, c.protocol, c.fold_id) for c in cfgs] == [
        ("fold_01", "P1_LOPO", "fold_01"),
        ("fold_02", "P1_LOPO", "fold_02"),
        ("fold_03", "P1_LOPO", "fold_03"),
        ("fold_04", "P1_LOPO", "fold_04"),
        ("p2_lpo_fold_00", "P2_LPO", "fold_00"),
    ]
    for c in cfgs:
        assert c.window_name == "hybrid_asym_vqt"
        assert c.window_len == 32
        assert c.lookahead == 2
        assert c.synth_loss_weight == pytest.approx(0.5)
        assert c.quality_class_weights == {"5": 1.35}
        assert c.num_workers == 0
        assert c.keep_local_weights is False

    b = _build_synthetic_04b3_bundle(tmp_path / "sim")
    out_dir = tmp_path / "kaggle_working"
    summary = run_04b3_trackb_hybrid_vqt_6fold(
        bundle_dir=b["bundle_dir"],
        shards_dir=b["shards_dir"],
        labels_dir=b["labels_dir"],
        out_dir=out_dir,
        hf_guard_info={"blocked": False, "hf_user": "dryrun", "hf_role": "write"},
        work_root=tmp_path / "work",
        config_overrides={
            "epochs": 1,
            "warmup_epochs": 1,
            "batch_size": 16,
            "eval_batch_size": 32,
            "max_steps_per_epoch": 1,
            "enable_hf_backup": False,
            "synthetic_dry_run": True,
        },
        reused_local_ckpt_dirs=b["reused_dirs"],
        force_parallel_subprocesses=True,
    )

    out_files = {p.name for p in out_dir.iterdir() if p.is_file()}
    assert out_files == {
        "phase04b3_trackb_vqt_summary.json",
        "phase04b3_trackb_vqt_p1_table.csv",
        "phase04b3_trackb_vqt_epoch_metrics.csv",
    }
    assert not list(out_dir.rglob("*.safetensors"))
    assert not list(out_dir.rglob("*.pt"))
    assert len(summary["p1_lopo_6fold"]["mode_b_hsmm"]["per_fold"]) == 6
    assert summary["p2_lpo"]["run_id"] == "p2_lpo_fold_00"
    assert summary["p3_zero_shot"]["p1_6fold_mean_std"]["mode_b_hsmm"]["mean"]["eval_duration_sec"] > 0.0
    assert summary["power5_diagnostics_comp"]["overall_power5_support_frames"] > 0
    shutil.rmtree(tmp_path / "work", ignore_errors=True)
