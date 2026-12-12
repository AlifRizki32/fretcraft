"""Unit & E2E tests for Tahap 04B-5 (`04B5_TRACKA_KD_T1_SPRINT` with `fold_00`/`fold_05` HF reuse)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.test_phase04b4_tracka_kd import _build_synthetic_04b4_bundle  # noqa: E402
from train.kaggle.dispatch_gpu import (  # noqa: E402
    build_configs_for_mode,
    run_04b5_tracka_kd_t1_sprint,
)
from train.models.fretcraft_net import FretCraftNetTiny  # noqa: E402
from train.trainer import save_checkpoint_safetensors  # noqa: E402


def _build_synthetic_04b5_bundle(base_dir: Path, frames_per_clip: int = 48) -> dict[str, Any]:
    """Builds minimal synthetic bundle/shards/labels + reused `T=1.0` checkpoints for `fold_00` and `fold_05`."""
    b = _build_synthetic_04b4_bundle(base_dir, frames_per_clip=frames_per_clip)
    reused_dirs: dict[str, Path] = {}
    for fid in ("fold_00", "fold_05"):
        r_dir = base_dir / f"reused_kd_t1_{fid}"
        model = FretCraftNetTiny(lookahead=2)
        save_checkpoint_safetensors(model, {"run_id": fid, "next_epoch": 12, "status": "completed"}, r_dir)
        (r_dir / "metrics.jsonl").write_text(
            json.dumps({"epoch": 0, "train_loss": 2.0, "val_loss": 1.9, "val_comp_majmin": 0.68}) + "\n",
            encoding="utf-8",
        )
        (r_dir / "audit_report.json").write_text(
            json.dumps({"epochs_completed": 12, "peak_vram_mb": 0.0, "mean_epoch_sec": 1.0}), encoding="utf-8"
        )
        reused_dirs[fid] = r_dir
    b["reused_dirs"] = reused_dirs
    return b


def test_04b5_configs_and_e2e_synthetic_tracka_kd_t1_with_reuse(tmp_path: Path) -> None:
    """Verifies 5 training configs (`T=1.0`), `fold_00`/`fold_05` reuse, per-track 6-fold scores, and strictly 3 outputs."""
    cfgs = build_configs_for_mode("04B5_TRACKA_KD_T1_SPRINT")
    assert [(c.run_id, c.protocol, c.fold_id) for c in cfgs] == [
        ("fold_01", "P1_LOPO", "fold_01"),
        ("fold_02", "P1_LOPO", "fold_02"),
        ("fold_03", "P1_LOPO", "fold_03"),
        ("fold_04", "P1_LOPO", "fold_04"),
        ("p2_lpo_fold_00", "P2_LPO", "fold_00"),
    ]
    for c in cfgs:
        assert c.track == "A"
        assert c.kd_temperature == pytest.approx(1.0)
        assert c.kd_lambda_start == pytest.approx(0.5)
        assert c.kd_lambda_end == pytest.approx(0.1)
        assert c.kd_schedule == "cosine"
        assert c.kd_on_unlabeled is False
        assert c.window_name == "hybrid_asym_vqt"
        assert c.window_len == 32
        assert c.lookahead == 2
        assert c.synth_loss_weight == pytest.approx(0.5)
        assert c.quality_class_weights == {"5": 1.35}
        assert tuple(c.live_lags) == (0, 1, 2, 4, 8)
        assert c.hf_run_prefix == f"phase04b5_tracka_kd_t1/{c.run_id}"
        assert c.num_workers == 0
        assert c.keep_local_weights is False

    b = _build_synthetic_04b5_bundle(tmp_path / "sim_04b5", frames_per_clip=48)
    out_dir = tmp_path / "kaggle_working"
    summary = run_04b5_tracka_kd_t1_sprint(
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
        "phase04b5_tracka_kd_t1_summary.json",
        "phase04b5_tracka_kd_t1_p1_table.csv",
        "phase04b5_tracka_kd_t1_epoch_metrics.csv",
    }
    assert not list(out_dir.rglob("*.safetensors"))
    assert not list(out_dir.rglob("*.pt"))
    assert not list(out_dir.rglob("*.npy"))
    assert len(summary["p1_lopo_6fold"]["mode_b_hsmm"]["per_fold"]) == 6
    for dk in ("mode_a_raw", "live_lv0", "live_lv1", "live_lv2", "live_lv4", "live_lv8", "mode_b_hsmm"):
        assert dk in summary["p1_lopo_6fold"]
    assert summary["p2_lpo"]["run_id"] == "p2_lpo_fold_00"
    assert summary["p3_zero_shot"]["p1_6fold_mean_std"]["mode_b_hsmm"]["mean"]["eval_duration_sec"] > 0.0
    assert summary["per_run_telemetry"]["fold_00"]["reused_from_hf_prefix"] == "phase04b4_tracka_kd/kd_temp_t10_fold00"
    assert summary["per_run_telemetry"]["fold_05"]["reused_from_hf_prefix"] == "phase04b4_tracka_kd/kd_temp_t10_fold05"
    folds_seen = {r["fold_id"] for r in summary["p1_comp_per_track_scores"]["mode_b_hsmm"]}
    assert folds_seen == {"fold_00", "fold_01", "fold_02", "fold_03", "fold_04", "fold_05"}


def test_phase04b5_stat_tests_and_fig4_updated(tmp_path: Path) -> None:
    """Verifies updated `phase045_stat_tests.json` (all 9 comparisons incl. T=1.0) & updated `fig4`."""
    from train.eval.generate_paper_figures import generate_fig4

    stat_json = ROOT / "docs" / "paper" / "04_ablation_and_onnx" / "phase045_stat_tests.json"
    assert stat_json.is_file()
    rep = json.loads(stat_json.read_text(encoding="utf-8"))
    for key in (
        "tracka_kd_t2_vs_tracka_kd_t1_per_track",
        "tracka_kd_t2_vs_tracka_kd_t1_per_fold",
        "btc_raw_direct_vs_tracka_kd_t1_hsmm_per_track",
        "trackb_vqt_vs_tracka_kd_t1_per_fold",
        "mode_a_raw_vs_mode_b_hsmm_tracka_t1_per_track",
    ):
        assert key in rep["comparisons"]
    assert rep["comparisons"]["tracka_kd_t2_vs_tracka_kd_t1_per_track"]["metrics"]["majmin"]["n"] == 180
    assert rep["comparisons"]["btc_raw_direct_vs_tracka_kd_t1_hsmm_per_track"]["metrics"]["majmin"]["significant_holm_0_05"] is True

    png_p, pdf_p = generate_fig4(out_dir=tmp_path / "figs_04b5")
    assert png_p.is_file() and png_p.stat().st_size > 20_000
    assert pdf_p.is_file() and pdf_p.stat().st_size > 5_000
