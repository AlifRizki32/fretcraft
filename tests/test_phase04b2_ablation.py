"""Unit & E2E tests for Tahap 04B-1 player diagnostics & Tahap 04B-2 (`04B2_WINDOW_AND_PARETO_ABLATION`)."""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from train.data.shard_dataset import create_synthetic_mini_shard  # noqa: E402
from train.eval.diagnose_player_variance import build_player_diagnostics  # noqa: E402
from train.kaggle.dispatch_gpu import (  # noqa: E402
    algorithmic_latency_ms,
    build_configs_for_mode,
    run_04b2_window_and_pareto_ablation,
    window_group_delay_ms,
)
from train.models.fretcraft_net import FretCraftNetTiny  # noqa: E402
from train.trainer import save_checkpoint_safetensors  # noqa: E402


def _build_synthetic_04b2_bundle(base_dir: Path, frames_per_clip: int = 48) -> dict[str, Any]:
    """Creates a synthetic mini-shard supporting all 4 causal windows, `W=44, L_a=3`, `fold_00/05`, and P3."""
    mini = create_synthetic_mini_shard(
        base_dir / "shards_02b",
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

    # Materialize all 4 causal window shards & norm_stats cleanly
    base_bin = (shards_dir / "student_asym_dual_hann_fp16.bin").read_bytes()
    base_ns = ns["P1_LOPO"]["fold_00"]["windows"]["asym_dual_hann"]
    for win in ("asym_dual_hann", "sym_hann", "causal_gammatone", "hybrid_asym_vqt"):
        fname = f"student_{win}_fp16.bin"
        if not (shards_dir / fname).exists():
            (shards_dir / fname).write_bytes(base_bin)
        sh_idx["student_files"][win] = fname
        ns["P1_LOPO"]["fold_00"]["windows"][win] = dict(base_ns)
    ns["P1_LOPO"]["fold_05"] = {"windows": {w: dict(base_ns) for w in sh_idx["student_files"]}}

    # Add P3 clip via manifest chord_label
    p3_sid = "isolated_guitar_chords:test_G_maj"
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

    # Add fold_05 spec sharing synthetic clips so train/val/test all resolve cleanly
    f0_spec = manifest["protocols"]["P1_LOPO"]["fold_00"]
    manifest["protocols"]["P1_LOPO"]["fold_05"] = dict(f0_spec)
    manifest["protocols"]["P3_ZeroShot"] = {"isolated_guitar_chords": [p3_sid]}
    manifest["clips"][p3_sid] = {"source_id": p3_sid, "corpus": "isolated_guitar_chords", "chord_label": "G:maj"}

    # Ensure at least a few frames carry quality='5' (idx=10 -> state=10) so power5_to_maj_rate is exercised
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
    (bundle_dir / "git_commit.txt").write_text("dryrun_04b2\n", encoding="utf-8")

    baseline_dirs: dict[str, Path] = {}
    for fid in ("fold_00", "fold_05"):
        b_dir = base_dir / f"baseline_{fid}"
        model = FretCraftNetTiny(lookahead=2)
        save_checkpoint_safetensors(model, {"run_id": fid, "next_epoch": 2, "status": "completed"}, b_dir)
        (b_dir / "metrics.jsonl").write_text(
            json.dumps({"epoch": 0, "train_loss": 2.0, "val_loss": 2.0, "val_comp_majmin": 0.6}) + "\n",
            encoding="utf-8",
        )
        (b_dir / "audit_report.json").write_text(
            json.dumps({"epochs_completed": 1, "peak_vram_mb": 0.0, "mean_epoch_sec": 1.0}), encoding="utf-8"
        )
        baseline_dirs[fid] = b_dir

    return {
        "bundle_dir": bundle_dir,
        "shards_dir": shards_dir,
        "labels_dir": mini["labels_dir"],
        "baseline_dirs": baseline_dirs,
    }


def test_player_diagnostics_offline_and_report_exists() -> None:
    """Verifies forensic player diagnostics script & existing Phase 04B-1 diagnostics report."""
    diag_offline = build_player_diagnostics(offline=True)
    assert set(diag_offline["per_player"].keys()) == {f"fold_{i:02d}" for i in range(6)}
    assert diag_offline["per_player"]["fold_02"]["track_b_mode_b_comp"]["triads"] < 60.0
    assert diag_offline["per_player"]["fold_05"]["track_b_mode_b_comp"]["majmin"] < 75.0

    saved_p = ROOT / "docs" / "paper" / "03_eval_reports" / "phase04b1_player_diagnostics.json"
    assert saved_p.exists()
    saved = json.loads(saved_p.read_text(encoding="utf-8"))
    assert saved["hf_per_fold_cm_loaded"] is True
    assert saved["per_player"]["fold_02"]["quality_diagnostics_comp"]["per_quality"]["5"]["share_pct"] > 30.0


def test_04b2_configs_and_latency_formula() -> None:
    """Verifies 12 parallel-pair configs, live_lags={0,1,2,4,8}, and theoretical algorithmic latencies."""
    cfgs = build_configs_for_mode("04B2_WINDOW_AND_PARETO_ABLATION")
    assert len(cfgs) == 12
    assert [(c.window_name, c.window_len, c.lookahead, c.fold_id) for c in cfgs] == [
        ("sym_hann", 32, 2, "fold_00"),
        ("sym_hann", 32, 2, "fold_05"),
        ("causal_gammatone", 32, 2, "fold_00"),
        ("causal_gammatone", 32, 2, "fold_05"),
        ("hybrid_asym_vqt", 32, 2, "fold_00"),
        ("hybrid_asym_vqt", 32, 2, "fold_05"),
        ("asym_dual_hann", 32, 1, "fold_00"),
        ("asym_dual_hann", 32, 1, "fold_05"),
        ("asym_dual_hann", 44, 2, "fold_00"),
        ("asym_dual_hann", 44, 2, "fold_05"),
        ("asym_dual_hann", 44, 3, "fold_00"),
        ("asym_dual_hann", 44, 3, "fold_05"),
    ]
    for c in cfgs:
        assert c.live_lags == (0, 1, 2, 4, 8)
        assert c.synth_loss_weight == pytest.approx(0.5)
        assert c.num_workers == 0
        assert c.keep_local_weights is False

    assert window_group_delay_ms("asym_dual_hann") == pytest.approx(97.20, abs=0.05)
    assert window_group_delay_ms("causal_gammatone") == pytest.approx(97.20, abs=0.05)
    assert window_group_delay_ms("hybrid_asym_vqt") == pytest.approx(63.82, abs=0.05)
    assert window_group_delay_ms("sym_hann") == pytest.approx(235.07, abs=0.05)
    assert algorithmic_latency_ms("asym_dual_hann", 2, 2) == pytest.approx(282.96, abs=0.1)
    assert algorithmic_latency_ms("hybrid_asym_vqt", 2, 1) == pytest.approx(203.14, abs=0.1)


def test_04b2_e2e_synthetic_all_4_windows_and_pareto_grid(tmp_path: Path) -> None:
    """E2E simulation: baseline re-eval + all 6 parallel pairs, 5 live lags, power5 collapse, and 3 light outputs."""
    b = _build_synthetic_04b2_bundle(tmp_path / "sim")
    out_dir = tmp_path / "kaggle_working"
    summary = run_04b2_window_and_pareto_ablation(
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
        baseline_local_ckpt_dirs=b["baseline_dirs"],
        force_parallel_subprocesses=True,
    )

    out_files = {p.name for p in out_dir.iterdir() if p.is_file()}
    assert out_files == {
        "phase04b2_ablation_summary.json",
        "phase04b2_window_ablation.csv",
        "phase04b2_pareto_grid.csv",
    }
    assert not list(out_dir.rglob("*.safetensors"))
    assert not list(out_dir.rglob("*.pt"))

    assert set(summary["window_ablation"].keys()) == {
        "asym_dual_hann",
        "sym_hann",
        "causal_gammatone",
        "hybrid_asym_vqt",
    }
    assert len(summary["per_run_telemetry"]) == 14  # 2 baselines + 12 new runs
    # 7 variants x 7 decoders (mode_a_raw, live_lv{0,1,2,4,8}, mode_b_hsmm) = 49 Pareto points
    assert len(summary["pareto_grid"]) == 49
    with (out_dir / "phase04b2_pareto_grid.csv").open("r", encoding="utf-8") as fh:
        p_rows = list(csv.DictReader(fh))
    assert len(p_rows) == 49
    assert any(r["decoder"] == "live_lv0" for r in p_rows)
    assert any(r["decoder"] == "live_lv8" for r in p_rows)
    shutil.rmtree(tmp_path / "work", ignore_errors=True)
