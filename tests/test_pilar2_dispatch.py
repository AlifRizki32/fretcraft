"""Unit & end-to-end dry-run tests for Stage 07 Pilar 2 Kaggle dispatchers (`07A`, `07B`, `07C`)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.data.pilar2_cleanroom_engine import build_pilar2_heldout_eval
from train.data.shard_dataset import create_synthetic_mini_shard
from train.export.export_onnx import (
    MAX_CLOUDFLARE_ARTIFACT_BYTES,
    upload_cdn_bundle_to_hf,
    validate_v13_hf_target,
)
from train.kaggle.dispatch_pilar2 import (
    ALLOWED_V13_SUBFOLDERS,
    DEFAULT_PILAR2_RUN_REV,
    HF_PUBLIC_ONNX_REPO,
    PILAR2_GATE_THRESHOLDS,
    PILAR2_MODES,
    build_pilar2_configs,
    dispatch_pilar2_mode,
    evaluate_g3_p3_zeroshot,
    evaluate_g6_delta_majmin_gate,
    evaluate_heldout_g4_acousticpro,
    evaluate_heldout_multistem_songs,
    evaluate_pilar2_g1_g5_gates,
    resolve_pilar2_hf_base,
    resolve_pilar2_run_rev,
    run_07a_pilar2_acousticpro_6fold,
    run_07b_pilar2_studiosym_6fold,
    run_07c_export_pilar2_onnx_and_gates,
)
from train.models.fretcraft_net import FretCraftNetTiny
from train.trainer import save_checkpoint_safetensors


def _load_runner_entry():
    p = ROOT / "train" / "kaggle" / "gpu_trainer" / "runner_entry.py"
    spec = importlib.util.spec_from_file_location("gpu_runner_entry_test", p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_stage_mode_txt_and_runner_entry_routing() -> None:
    mode_txt = (ROOT / "train" / "kaggle" / "kaggle_stage_mode.txt").read_text(encoding="utf-8").strip()
    assert mode_txt == "07C_EXPORT_PILAR2_ONNX_AND_GATES"

    runner = _load_runner_entry()
    fake_bundle = Path("/fake/bundle")
    for m in PILAR2_MODES:
        assert runner.resolve_dispatcher_for_mode(fake_bundle, m).name == "dispatch_pilar2.py"
    assert runner.resolve_dispatcher_for_mode(fake_bundle, "05_EXPORT_ONNX_AND_PARITY").name == "dispatch_gpu.py"
    assert runner.resolve_dispatcher_for_mode(fake_bundle, "04B3_TRACKB_HYBRID_VQT_6FOLD").name == "dispatch_gpu.py"
    assert "07C_EXPORT_PILAR2_ONNX_AND_GATES" in runner.CPU_ONLY_EXPORT_MODES


def test_frozen_kaggle_dispatch_gpu_delegates_07_modes_and_public_repo_visibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import train.kaggle.dispatch_gpu as dg
    import train.kaggle.dispatch_pilar2 as dp

    captured: list[tuple[list[str] | None, str | None]] = []

    def _fake_pilar2_main(argv: list[str] | None = None) -> None:
        captured.append((argv, os.environ.get("CUDA_VISIBLE_DEVICES")))

    monkeypatch.setattr(dp, "main", _fake_pilar2_main)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    # 1. Frozen Kaggle cell invokes dispatch_gpu.main() with 07A -> delegates cleanly to dispatch_pilar2.main()
    dg.main(["--mode", "07A_PILAR2_ACOUSTICPRO_6FOLD", "--bundle-dir", str(tmp_path), "--out-dir", str(tmp_path / "out")])
    assert len(captured) == 1
    assert captured[0][0] is not None and "07A_PILAR2_ACOUSTICPRO_6FOLD" in captured[0][0]

    # 2. Frozen Kaggle cell invokes dispatch_gpu.main() with 07C -> forces CUDA_VISIBLE_DEVICES="" (CPU-only)
    dg.main(["--mode", "07C_EXPORT_PILAR2_ONNX_AND_GATES", "--bundle-dir", str(tmp_path), "--out-dir", str(tmp_path / "out")])
    assert len(captured) == 2
    assert captured[1][1] == ""

    # 3. Verify public repo visibility guard (never hardcoded private=True on public HF repo)
    runner_src = (ROOT / "train" / "kaggle" / "gpu_trainer" / "runner_entry.py").read_text(encoding="utf-8")
    dg_src = (ROOT / "train" / "kaggle" / "dispatch_gpu.py").read_text(encoding="utf-8")
    assert "private=(repo_id == HF_CHECKPOINT_REPO)" in runner_src
    assert "private=(repo_id == HF_CHECKPOINT_REPO)" in dg_src

    # 4. Verify ensure_fretcraft_core has rustup fallback + HF wheel cache tag
    dp_src = (ROOT / "train" / "kaggle" / "dispatch_pilar2.py").read_text(encoding="utf-8")
    assert "sh.rustup.rs" in dp_src
    assert "invalidate_caches()" in dp_src
    tag = dp._compute_wheel_cache_tag(ROOT)
    assert tag.startswith("fretcraft_core_cp")
    rel = dp._hf_wheel_cache_relpath(tag, "fretcraft_core-1.2.0-cp311-cp311-linux_x86_64.whl")
    assert rel == f"wheels/{tag}/fretcraft_core-1.2.0-cp311-cp311-linux_x86_64.whl"
    with pytest.raises(ValueError):
        dp._hf_wheel_cache_relpath(tag, f"{tag}.whl")


def test_safe_stop_emits_partial_summary_without_crashing_when_p2_ckpt_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import train.trainer as tr

    monkeypatch.setenv("FRETCRAFT_PILAR2_SKIP_HF_UPLOAD", "1")
    monkeypatch.setenv("FRETCRAFT_PILAR2_RUN_IDS", "fold_00")
    monkeypatch.delenv("HF_TOKEN", raising=False)

    mini = create_synthetic_mini_shard(
        tmp_path / "mini_02b",
        num_train_clips=2,
        num_val_clips=1,
        num_test_clips=2,
        num_synth_clips=1,
        num_masked_gt_clips=0,
        frames_per_clip=44,
        window_name="hybrid_asym_vqt",
    )
    bundle = tmp_path / "bundle"
    (bundle / "shared").mkdir(parents=True, exist_ok=True)
    (bundle / "shared" / "split_manifest.json").write_bytes(mini["manifest_path"].read_bytes())
    (bundle / "git_commit.txt").write_text("safestop_test\n", encoding="utf-8")

    # Simulate 675-min safe-stop returning partial fold summary without saving any checkpoint
    monkeypatch.setattr(
        tr,
        "run_parallel_t4x2",
        lambda **kwargs: [
            {
                "run_id": "fold_00",
                "protocol": "P1_LOPO",
                "fold_id": "fold_00",
                "epochs_completed": 3,
                "run_completed": False,
                "safe_stopped": True,
                "final_full_eval": {},
            }
        ],
    )
    out_dir = tmp_path / "out_ss"
    summary = run_07a_pilar2_acousticpro_6fold(
        bundle_dir=bundle,
        shards_dir=mini["shards_dir"],
        labels_dir=mini["labels_dir"],
        out_dir=out_dir,
        hf_guard_info={"blocked": False, "hf_secret_source": "dry_run"},
        pilar2_shards_root=tmp_path / "p2_ss",
        work_root=tmp_path / "work_ss",
        pilar2_scale=0.002,
        shard_workers=1,
        synthetic_dry_run=True,
    )
    assert (out_dir / "phase07a_acousticpro_summary.json").exists()
    assert summary["heldout_eval_summary"]["skipped_safe_stopped"] is True
    assert summary["gates_g1_g5"]["G4_heldout_passed"] is None


def test_pilar2_configs_enforce_t4x2_and_lookahead_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FRETCRAFT_PILAR2_RUN_REV", raising=False)
    assert DEFAULT_PILAR2_RUN_REV == "v2"
    assert resolve_pilar2_run_rev() == "v2"
    assert resolve_pilar2_hf_base("acousticpro") == "phase07_pilar2_v13/acousticpro_v2"
    assert resolve_pilar2_hf_base("studiosym") == "phase07_pilar2_v13/studiosym_v2"
    assert resolve_pilar2_hf_base("acousticpro", rev="v1") == "phase07_pilar2_v13/acousticpro"
    assert resolve_pilar2_hf_base("studiosym", rev="v1") == "phase07_pilar2_v13/studiosym"

    cfgs_a = build_pilar2_configs("07A_PILAR2_ACOUSTICPRO_6FOLD", extra_train_shard_dirs=["/tmp/p_a"])
    cfgs_b = build_pilar2_configs("07B_PILAR2_STUDIOSYM_6FOLD", extra_train_shard_dirs=["/tmp/p_a", "/tmp/p_b"])
    assert len(cfgs_a) == 7
    assert len(cfgs_b) == 7

    for c in cfgs_a:
        assert c.lookahead == 2
        assert c.window_name == "hybrid_asym_vqt"
        assert c.use_aux_chroma is True
        assert c.use_pilar2_loss is True
        assert c.mask_guitarset_aug_quality is True
        assert c.num_workers == 0
        assert c.gpu_augment is True
        assert c.preload_ram is True
        assert c.keep_local_weights is False
        assert abs(c.synth_loss_weight - 0.5) < 1e-6
        assert abs(c.pilar2_loss_weight - 0.65) < 1e-6
        assert abs(c.logit_adjust_tau - 0.0) < 1e-6
        assert abs(c.sus_strict_weight - 1.0) < 1e-6
        assert str(c.hf_run_prefix).startswith("phase07_pilar2_v13/acousticpro_v2/")
        assert c.extra_train_shard_dirs == ("/tmp/p_a",)

    for c in cfgs_b:
        assert c.lookahead == 15
        assert c.use_aux_chroma is True
        assert c.use_pilar2_loss is True
        assert c.mask_guitarset_aug_quality is True
        assert c.num_workers == 0
        assert c.keep_local_weights is False
        assert abs(c.logit_adjust_tau - 0.0) < 1e-6
        assert abs(c.sus_strict_weight - 1.0) < 1e-6
        assert str(c.hf_run_prefix).startswith("phase07_pilar2_v13/studiosym_v2/")
        assert c.extra_train_shard_dirs == ("/tmp/p_a", "/tmp/p_b")

    # Explicit legacy v1 opt-in via environment variable
    monkeypatch.setenv("FRETCRAFT_PILAR2_RUN_REV", "v1")
    cfgs_a_v1 = build_pilar2_configs("07A_PILAR2_ACOUSTICPRO_6FOLD", extra_train_shard_dirs=["/tmp/p_a"])
    assert all(str(c.hf_run_prefix).startswith("phase07_pilar2_v13/acousticpro/") for c in cfgs_a_v1)


def test_hf_token_fail_fast_guard_blocks_before_shards_or_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("FRETCRAFT_PILAR2_SKIP_HF_UPLOAD", raising=False)
    out_dir = tmp_path / "working"

    with pytest.raises(SystemExit) as exc:
        dispatch_pilar2_mode(
            mode="07A_PILAR2_ACOUSTICPRO_6FOLD",
            bundle_dir=tmp_path,
            out_dir=out_dir,
            skip_deps_install=True,
        )
    assert exc.value.code == 2
    guard_file = out_dir / "hf_guard_blocked.json"
    assert guard_file.exists()
    payload = json.loads(guard_file.read_text(encoding="utf-8"))
    assert payload["blocked"] is True


def test_heldout_g4_and_multistem_evaluators_on_tiny_shard(tmp_path: Path) -> None:
    heldout_dir = tmp_path / "heldout"
    build_pilar2_heldout_eval(heldout_dir, seed=20260799, scale=0.003, num_workers=1)

    mean = np.zeros(144, dtype=np.float32)
    std = np.ones(144, dtype=np.float32)
    priors = {
        "num_states": 133,
        "d_max": 16,
        "p_tail": 0.92,
        "log_init": [float(-np.log(133.0))] * 133,
        "log_trans": [float(-np.log(132.0))] * (133 * 133),
        "log_dur": [float(-np.log(16.0))] * (133 * 16),
    }

    m_la2 = FretCraftNetTiny(lookahead=2, use_aux_chroma=False).eval()
    g4_res = evaluate_heldout_g4_acousticpro(
        m_la2, heldout_dir, mean, std, priors, lookahead=2, device=torch.device("cpu"), batch_size=64
    )
    assert g4_res["num_quality_families"] == 11
    assert set(g4_res["triad_bleed_by_db"].keys()) == {"-15dB", "-12dB", "-9dB", "-6dB"}
    assert "false_positive_rate" in g4_res["n_cleanroom"]
    for diag_k in ("raw_n_accuracy", "raw_false_positive_rate", "raw_fp_le_10pct", "hsmm_fp_le_10pct"):
        assert diag_k in g4_res["n_cleanroom"]
    assert "all_g4_passed" in g4_res["gates"]

    m_la15 = FretCraftNetTiny(lookahead=15, use_aux_chroma=False).eval()
    ms_res = evaluate_heldout_multistem_songs(
        m_la15, heldout_dir, mean, std, priors, lookahead=15, device=torch.device("cpu"), batch_size=64
    )
    assert ms_res["num_songs"] == 4
    assert ms_res["lookahead"] == 15
    assert "mode_b_hsmm" in ms_res["macro_mean"]
    assert set(ms_res["gates"].keys()) == {
        "macro_majmin_ge_090",
        "macro_exact_ge_085",
        "min_song_majmin_ge_085",
        "spurious_per_min_le_10",
        "all_g4_passed",
    }


def test_07a_07b_and_07c_cpu_dry_run_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRETCRAFT_PILAR2_SKIP_HF_UPLOAD", "1")
    monkeypatch.setenv("FRETCRAFT_PILAR2_RUN_IDS", "fold_00,p2_lpo_fold_00")

    mini = create_synthetic_mini_shard(
        tmp_path / "mini_02b",
        num_train_clips=2,
        num_val_clips=1,
        num_test_clips=2,
        num_synth_clips=1,
        num_masked_gt_clips=0,
        frames_per_clip=44,
        window_name="hybrid_asym_vqt",
    )
    bundle = tmp_path / "bundle"
    (bundle / "shared").mkdir(parents=True, exist_ok=True)
    (bundle / "shared" / "split_manifest.json").write_bytes(mini["manifest_path"].read_bytes())
    (bundle / "shared" / "chord_vocab.json").write_bytes((ROOT / "shared" / "chord_vocab.json").read_bytes())
    (bundle / "git_commit.txt").write_text("dryrun07test\n", encoding="utf-8")

    p2_shards_root = tmp_path / "pilar2_shards"
    dry_overrides = {
        "epochs": 1,
        "warmup_epochs": 1,
        "batch_size": 16,
        "eval_batch_size": 32,
        "max_steps_per_epoch": 2,
        "enable_hf_backup": False,
        "keep_local_weights": False,
    }

    # 1. Stage 07A dry-run
    out_07a = tmp_path / "out_07a"
    sum_07a = run_07a_pilar2_acousticpro_6fold(
        bundle_dir=bundle,
        shards_dir=mini["shards_dir"],
        labels_dir=mini["labels_dir"],
        out_dir=out_07a,
        hf_guard_info={"blocked": False, "hf_secret_source": "dry_run"},
        pilar2_shards_root=p2_shards_root,
        work_root=tmp_path / "work_07a",
        config_overrides=dry_overrides,
        pilar2_scale=0.002,
        shard_workers=1,
        synthetic_dry_run=True,
    )
    expected_07a = {
        "phase07a_acousticpro_summary.json",
        "phase07a_acousticpro_epoch_metrics.csv",
        "phase07a_acousticpro_per_track_comp.json",
        "phase07a_acousticpro_g4_eval.json",
    }
    assert {p.name for p in out_07a.iterdir() if p.is_file()} == expected_07a
    assert not list(out_07a.rglob("*.safetensors"))
    assert sum_07a["locked_config"]["lookahead"] == 2
    assert "gates_g1_g5" in sum_07a

    # 2. Stage 07B dry-run (L_a=15 symmetric)
    out_07b = tmp_path / "out_07b"
    sum_07b = run_07b_pilar2_studiosym_6fold(
        bundle_dir=bundle,
        shards_dir=mini["shards_dir"],
        labels_dir=mini["labels_dir"],
        out_dir=out_07b,
        hf_guard_info={"blocked": False, "hf_secret_source": "dry_run"},
        pilar2_shards_root=p2_shards_root,
        work_root=tmp_path / "work_07b",
        config_overrides=dry_overrides,
        pilar2_scale=0.002,
        shard_workers=1,
        synthetic_dry_run=True,
    )
    expected_07b = {
        "phase07b_studiosym_summary.json",
        "phase07b_studiosym_epoch_metrics.csv",
        "phase07b_studiosym_per_track_comp.json",
        "phase07b_studiosym_multistem_eval.json",
    }
    assert {p.name for p in out_07b.iterdir() if p.is_file()} == expected_07b
    assert not list(out_07b.rglob("*.safetensors"))
    assert sum_07b["locked_config"]["lookahead"] == 15
    assert sum_07b["heldout_eval_summary"]["num_songs"] == 4

    # 3. Stage 07C CPU-only ONNX export & parity dry-run (with aux_chroma_head stripping!)
    ckpt_a_dir = tmp_path / "ckpt_a"
    ckpt_b_dir = tmp_path / "ckpt_b"
    save_checkpoint_safetensors(
        FretCraftNetTiny(lookahead=2, use_aux_chroma=True).eval(),
        {"status": "completed"},
        ckpt_a_dir,
    )
    save_checkpoint_safetensors(
        FretCraftNetTiny(lookahead=15, use_aux_chroma=True).eval(),
        {"status": "completed"},
        ckpt_b_dir,
    )
    out_07c = tmp_path / "out_07c"
    rep_07c = run_07c_export_pilar2_onnx_and_gates(
        bundle_dir=bundle,
        shards_dir=mini["shards_dir"],
        labels_dir=mini["labels_dir"],
        out_dir=out_07c,
        hf_guard_info={"blocked": False, "hf_secret_source": "dry_run"},
        work_root=tmp_path / "work_07c",
        local_ckpt_sources={"acousticpro": ckpt_a_dir, "studiosym": ckpt_b_dir},
        upload_to_hf=False,
        synthetic_dry_run=True,
        batch_size=32,
    )
    assert (out_07c / "phase07c_pilar2_onnx_parity_report.json").exists()
    assert not list(out_07c.rglob("*.onnx"))
    assert not list(out_07c.rglob("*.safetensors"))
    assert rep_07c["hardware"]["device_used"] == "cpu"
    assert rep_07c["hardware"]["gpu_hours_used"] == 0.0
    assert rep_07c["v12_root_preserved"] is True

    for key, exp_la, exp_sub in (
        ("acousticpro", 2, "v1.3/acousticpro"),
        ("studiosym", 15, "v1.3/studiosym"),
    ):
        v = rep_07c["variants"][key]
        assert v["lookahead"] == exp_la
        assert v["path_in_repo"] == exp_sub
        assert v["path_in_repo"] in ALLOWED_V13_SUBFOLDERS
        assert v["hf_release"]["repo_id"] == HF_PUBLIC_ONNX_REPO
        assert v["models"]["int8"]["size_mb"] < 2.0
        assert v["models"]["int8"]["wasm_compatible"] is True
        assert v["g6_gates"]["int8_size_lt_2mb"] is True
        assert v["g6_gates"]["cpu_rtf_p50_lt_1_0"] is True
        assert v["g6_gates"]["all_files_lt_25mib"] is True


def test_archived_07a_07b_fixtures_g1_g5_and_multistem_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2 AC #1: Verifies apples-to-apples G3 & 07B G4 gates directly against archived 07A/07B reports."""
    reports_dir = ROOT / "docs" / "paper" / "03_eval_reports"
    sum_07a = json.loads((reports_dir / "phase07a_acousticpro_summary.json").read_text(encoding="utf-8"))
    sum_07b = json.loads((reports_dir / "phase07b_studiosym_summary.json").read_text(encoding="utf-8"))
    ms_07b = json.loads((reports_dir / "phase07b_studiosym_multistem_eval.json").read_text(encoding="utf-8"))

    # 1. Stage 07A v1 archived fixture: G1=False, G2=True, G3=False (P1 60.89% < 61.60%, P2 63.62% >= 63.22%), G4=False, G5=True
    p1_a = sum_07a["p1_lopo_6fold"]["mode_b_hsmm"]["summary"]["comp"]["mean"]
    p2_a = sum_07a["p2_lpo"]["decoders"]["mode_b_hsmm"]["comp"]
    p3_p1_a = sum_07a["p3_zero_shot"]["p1_6fold_mean_std"]["mode_b_hsmm"]["mean"]["majmin"]
    p3_p2_a = sum_07a["p3_zero_shot"]["per_run"]["p2_lpo_fold_00"]["mode_b_hsmm"]["majmin"]
    g3_a_ok, g3_a_det = evaluate_g3_p3_zeroshot(p3_p1_a, p3_p2_a)
    assert g3_a_ok is False
    assert g3_a_det["p1_mean_passed"] is False and abs(g3_a_det["p1_mean_p3_majmin"] - 0.6089) < 0.002
    assert g3_a_det["p2_lpo_passed"] is True and abs(g3_a_det["p2_lpo_p3_majmin"] - 0.6362) < 0.002

    gates_a = evaluate_pilar2_g1_g5_gates(
        p1_comp_mean=p1_a,
        p2_comp=p2_a,
        p1_mean_p3_majmin=p3_p1_a,
        p2_lpo_p3_majmin=p3_p2_a,
        g4_passed_flag=bool(sum_07a["heldout_eval_summary"]["gates"]["all_g4_passed"]),
        wilcoxon_res=sum_07a["wilcoxon_vs_04b3"],
    )
    assert gates_a["G1_p1_comp_passed"] is False
    assert gates_a["G2_p2_comp_passed"] is True
    assert gates_a["G3_p3_zeroshot_passed"] is False
    assert gates_a["G4_heldout_passed"] is False
    assert gates_a["G5_wilcoxon_no_degradation"] is True
    assert gates_a["all_evaluated_passed"] is False

    # 2. Stage 07B v1 archived fixture: G1..G5 ALL PASS (resolving G3 apples-to-apples & G4: null)
    p1_b = sum_07b["p1_lopo_6fold"]["mode_b_hsmm"]["summary"]["comp"]["mean"]
    p2_b = sum_07b["p2_lpo"]["decoders"]["mode_b_hsmm"]["comp"]
    p3_p1_b = sum_07b["p3_zero_shot"]["p1_6fold_mean_std"]["mode_b_hsmm"]["mean"]["majmin"]
    p3_p2_b = sum_07b["p3_zero_shot"]["per_run"]["p2_lpo_fold_00"]["mode_b_hsmm"]["majmin"]
    g3_b_ok, g3_b_det = evaluate_g3_p3_zeroshot(p3_p1_b, p3_p2_b)
    assert g3_b_ok is True
    assert g3_b_det["p1_mean_passed"] is True and abs(g3_b_det["p1_mean_p3_majmin"] - 0.6284) < 0.002
    assert g3_b_det["p2_lpo_passed"] is True and abs(g3_b_det["p2_lpo_p3_majmin"] - 0.6501) < 0.002

    ms_hsmm = ms_07b["macro_mean"]["mode_b_hsmm"]
    min_song_mm = min(float(s["mode_b_hsmm"]["majmin"]) for s in ms_07b["per_song"].values())
    g4_b_resolved = (
        float(ms_hsmm["majmin"]) >= PILAR2_GATE_THRESHOLDS["g4_studiosym_macro_majmin_min"]
        and float(ms_hsmm["exact_state_acc"]) >= PILAR2_GATE_THRESHOLDS["g4_studiosym_macro_exact_min"]
        and min_song_mm >= PILAR2_GATE_THRESHOLDS["g4_studiosym_min_song_majmin_min"]
        and float(ms_hsmm["spurious_changes_per_min"]) <= PILAR2_GATE_THRESHOLDS["g4_studiosym_max_spurious_per_min"]
    )
    assert g4_b_resolved is True

    gates_b = evaluate_pilar2_g1_g5_gates(
        p1_comp_mean=p1_b,
        p2_comp=p2_b,
        p1_mean_p3_majmin=p3_p1_b,
        p2_lpo_p3_majmin=p3_p2_b,
        g4_passed_flag=g4_b_resolved,
        wilcoxon_res=sum_07b["wilcoxon_vs_04b3"],
    )
    assert gates_b["G1_p1_comp_passed"] is True
    assert gates_b["G2_p2_comp_passed"] is True
    assert gates_b["G3_p3_zeroshot_passed"] is True
    assert gates_b["G4_heldout_passed"] is True
    assert gates_b["G5_wilcoxon_no_degradation"] is True
    assert gates_b["all_evaluated_passed"] is True

    # 3. Verify evaluate_heldout_multistem_songs fails G4 cleanly on low MajMin / high spurious predictions
    import train.kaggle.dispatch_pilar2 as dp

    heldout_dir = tmp_path / "heldout_g4_fail"
    build_pilar2_heldout_eval(heldout_dir, seed=20260799, scale=0.002, num_workers=1)
    priors = {
        "num_states": 133, "d_max": 16, "p_tail": 0.92,
        "log_init": [float(-np.log(133.0))] * 133,
        "log_trans": [float(-np.log(132.0))] * (133 * 133),
        "log_dur": [float(-np.log(16.0))] * (133 * 16),
    }
    # Force alternating wrong states every frame -> low MajMin + high spurious_changes_per_min
    monkeypatch.setattr(
        dp,
        "_infer_and_decode_heldout_clip",
        lambda model, feat, *args, **kwargs: (
            [i % 12 for i in range(int(feat.shape[0]))],
            [i % 12 for i in range(int(feat.shape[0]))],
            [i % 12 for i in range(int(feat.shape[0]))],
            [i % 12 for i in range(int(feat.shape[0]))],
        ),
    )
    ms_bad = evaluate_heldout_multistem_songs(
        FretCraftNetTiny(lookahead=15, use_aux_chroma=False).eval(),
        heldout_dir, np.zeros(144, np.float32), np.ones(144, np.float32), priors, lookahead=15, device=torch.device("cpu"),
    )
    assert ms_bad["gates"]["macro_majmin_ge_090"] is False
    assert ms_bad["gates"]["min_song_majmin_ge_085"] is False
    assert ms_bad["gates"]["spurious_per_min_le_10"] is False
    assert ms_bad["gates"]["all_g4_passed"] is False

    # 4. Verify 07B safe-stop preserves G4_heldout_passed = None ONLY when stopped before p2_lpo_fold_00
    import train.trainer as tr

    monkeypatch.setenv("FRETCRAFT_PILAR2_SKIP_HF_UPLOAD", "1")
    monkeypatch.setenv("FRETCRAFT_PILAR2_RUN_IDS", "fold_00")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    mini = create_synthetic_mini_shard(
        tmp_path / "mini_ss_07b", num_train_clips=2, num_val_clips=1, num_test_clips=2,
        num_synth_clips=1, num_masked_gt_clips=0, frames_per_clip=44, window_name="hybrid_asym_vqt",
    )
    bundle = tmp_path / "bundle_ss_07b"
    (bundle / "shared").mkdir(parents=True, exist_ok=True)
    (bundle / "shared" / "split_manifest.json").write_bytes(mini["manifest_path"].read_bytes())
    (bundle / "git_commit.txt").write_text("safestop07b\n", encoding="utf-8")
    monkeypatch.setattr(
        tr, "run_parallel_t4x2",
        lambda **kwargs: [{"run_id": "fold_00", "protocol": "P1_LOPO", "fold_id": "fold_00", "epochs_completed": 2, "run_completed": False, "safe_stopped": True, "final_full_eval": {}}],
    )
    ss_07b = run_07b_pilar2_studiosym_6fold(
        bundle_dir=bundle, shards_dir=mini["shards_dir"], labels_dir=mini["labels_dir"],
        out_dir=tmp_path / "out_ss_07b", hf_guard_info={"blocked": False, "hf_secret_source": "dry_run"},
        pilar2_shards_root=tmp_path / "p2_ss_07b", work_root=tmp_path / "work_ss_07b",
        pilar2_scale=0.002, shard_workers=1, synthetic_dry_run=True,
    )
    assert ss_07b["heldout_eval_summary"]["skipped_safe_stopped"] is True
    assert ss_07b["gates_g1_g5"]["G4_heldout_passed"] is None


def test_07a_07b_retrain_configs_cleanroom_and_kaggle_quota(monkeypatch: pytest.MonkeyPatch) -> None:
    """R2 AC #3: Verifies 07A+07B retrain configs, zero forbidden Track B datasets, and <= 19h T4x2 budget."""
    import dataclasses

    monkeypatch.delenv("FRETCRAFT_PILAR2_RUN_REV", raising=False)
    monkeypatch.delenv("FRETCRAFT_PILAR2_RUN_IDS", raising=False)

    cfgs_a = build_pilar2_configs("07A_PILAR2_ACOUSTICPRO_6FOLD", extra_train_shard_dirs=["/tmp/part_a"])
    cfgs_b = build_pilar2_configs("07B_PILAR2_STUDIOSYM_6FOLD", extra_train_shard_dirs=["/tmp/part_a", "/tmp/part_b"])
    assert len(cfgs_a) == 7 and len(cfgs_b) == 7

    forbidden_tokens = ("BTC-ISMIR19", "DEMAND", "MIT-IR", "GP_ACE", "GP_MIT", "GP_SLR28", "TONE3000")
    for cfg_list, exp_la, exp_prefix in (
        (cfgs_a, 2, "phase07_pilar2_v13/acousticpro_v2/"),
        (cfgs_b, 15, "phase07_pilar2_v13/studiosym_v2/"),
    ):
        for c in cfg_list:
            assert c.track == "B"
            assert c.lookahead == exp_la
            assert c.window_name == "hybrid_asym_vqt"
            assert abs(c.logit_adjust_tau - 0.0) < 1e-6
            assert abs(c.sus_strict_weight - 1.0) < 1e-6
            assert c.mask_guitarset_aug_quality is True
            assert c.teacher_logits_cache_path is None
            assert str(c.hf_run_prefix).startswith(exp_prefix)
            blob = json.dumps(dataclasses.asdict(c)).upper()
            for tok in forbidden_tokens:
                assert tok not in blob, f"Forbidden Track B dataset token {tok} found in config {c.run_id}"

    # Verify Pilar 2 Track B cleanroom modules reference ZERO forbidden external datasets
    for rel in (
        "train/data/pilar2_cleanroom_engine.py",
        "train/distill/pilar2_loss.py",
        "train/kaggle/dispatch_pilar2.py",
    ):
        txt = (ROOT / rel).read_text(encoding="utf-8").upper()
        for tok in forbidden_tokens:
            assert tok not in txt, f"Forbidden Track B dataset token {tok} found in {rel}"

    # Verify observed Kaggle T4x2 runtimes fit within remaining ~19 GPU-hr quota with >= 8h safety buffer
    reports_dir = ROOT / "docs" / "paper" / "03_eval_reports"
    h_07a = float(json.loads((reports_dir / "phase07a_acousticpro_summary.json").read_text(encoding="utf-8"))["wall_hours_total"])
    h_07b = float(json.loads((reports_dir / "phase07b_studiosym_summary.json").read_text(encoding="utf-8"))["wall_hours_total"])
    total_gpu_hours = h_07a + h_07b
    assert 4.0 <= h_07a <= 5.5
    assert 5.5 <= h_07b <= 7.5
    assert total_gpu_hours <= 19.0, f"07A+07B ({total_gpu_hours:.2f}h) exceeds 19h weekly T4x2 quota"
    assert (19.0 - total_gpu_hours) >= 8.0, f"Insufficient buffer below 19h quota: {19.0 - total_gpu_hours:.2f}h"


@pytest.mark.parametrize(
    "repo_id,path_in_repo",
    [
        (HF_PUBLIC_ONNX_REPO, None),
        (HF_PUBLIC_ONNX_REPO, ""),
        (HF_PUBLIC_ONNX_REPO, "."),
        (HF_PUBLIC_ONNX_REPO, "/"),
        (HF_PUBLIC_ONNX_REPO, ".."),
        (HF_PUBLIC_ONNX_REPO, "v1.2"),
        (HF_PUBLIC_ONNX_REPO, "/v1.3/acousticpro"),
        (HF_PUBLIC_ONNX_REPO, "v1.3/acousticpro/"),
        (HF_PUBLIC_ONNX_REPO, "v1.3/../v1.2"),
        (HF_PUBLIC_ONNX_REPO, "v1.3/other"),
        ("Jamaludinnnnm/fretcraft-onnx-track-a-research", "v1.3/acousticpro"),
        ("other/repo", "v1.3/studiosym"),
    ],
)
def test_v13_hf_target_validation_rejects_root_and_invalid_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, repo_id: str, path_in_repo: str | None
) -> None:
    """R3 AC #1: Root v1.2 overwrite & invalid paths must fail BEFORE any HfApi call."""
    assert validate_v13_hf_target(HF_PUBLIC_ONNX_REPO, "v1.3/acousticpro") == "v1.3/acousticpro"
    assert validate_v13_hf_target(HF_PUBLIC_ONNX_REPO, "v1.3/studiosym") == "v1.3/studiosym"

    with pytest.raises(ValueError):
        validate_v13_hf_target(repo_id, path_in_repo)

    cdn_dir = tmp_path / "cdn"
    cdn_dir.mkdir()
    (cdn_dir / "model-manifest.json").write_text("{}", encoding="utf-8")

    # Block huggingface_hub completely so any premature HfApi call fails immediately
    hf_called = {"n": 0}

    class _BoomHfApi:
        def __init__(self, *args: object, **kwargs: object) -> None:
            hf_called["n"] += 1
            raise AssertionError("HfApi must not be instantiated when validation fails")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", _BoomHfApi)
    with pytest.raises(ValueError):
        upload_cdn_bundle_to_hf(
            cdn_dir, repo_id, "test", token="dummy", path_in_repo=path_in_repo, forbid_root_overwrite=True
        )
    assert hf_called["n"] == 0


def test_upload_cdn_bundle_rejects_25mib_artifact_before_hf_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R3 AC #1: Any artifact >= 25 MiB (26,214,400 B) is rejected before touching HfApi."""
    assert MAX_CLOUDFLARE_ARTIFACT_BYTES == 25 * 1024 * 1024
    cdn_dir = tmp_path / "cdn_big"
    cdn_dir.mkdir()
    # Exact 25 MiB file must be rejected (strictly < 25 MiB required)
    big_file = cdn_dir / "oversized.onnx"
    with big_file.open("wb") as fh:
        fh.seek(MAX_CLOUDFLARE_ARTIFACT_BYTES - 1)
        fh.write(b"\x00")
    assert big_file.stat().st_size == MAX_CLOUDFLARE_ARTIFACT_BYTES

    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub,
        "HfApi",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("HfApi must not be called for >=25 MiB file")),
    )
    with pytest.raises(ValueError, match="26214400"):
        upload_cdn_bundle_to_hf(
            cdn_dir, HF_PUBLIC_ONNX_REPO, "test", token="dummy",
            path_in_repo="v1.3/acousticpro", forbid_root_overwrite=True,
        )


def test_07c_dry_run_and_atomic_g6_upload_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R3 AC #1: Verifies 07C dry_run=True (0 uploads) and atomic G6 gate blocking partial uploads."""
    import train.export.export_onnx as eo
    import train.kaggle.dispatch_pilar2 as dp

    mini = create_synthetic_mini_shard(
        tmp_path / "mini_07c_gate", num_train_clips=2, num_val_clips=1, num_test_clips=2,
        num_synth_clips=1, num_masked_gt_clips=0, frames_per_clip=44, window_name="hybrid_asym_vqt",
    )
    bundle = tmp_path / "bundle_07c"
    (bundle / "shared").mkdir(parents=True, exist_ok=True)
    (bundle / "shared" / "split_manifest.json").write_bytes(mini["manifest_path"].read_bytes())
    (bundle / "shared" / "chord_vocab.json").write_bytes((ROOT / "shared" / "chord_vocab.json").read_bytes())
    (bundle / "git_commit.txt").write_text("gate07c123\n", encoding="utf-8")

    ckpt_a, ckpt_b = tmp_path / "ckpt_ap", tmp_path / "ckpt_ss"
    save_checkpoint_safetensors(FretCraftNetTiny(lookahead=2, use_aux_chroma=True).eval(), {"status": "ok"}, ckpt_a)
    save_checkpoint_safetensors(FretCraftNetTiny(lookahead=15, use_aux_chroma=True).eval(), {"status": "ok"}, ckpt_b)

    # Lightweight deterministic stubs for ONNX export/parity so gate semantics run fast & offline
    def _fake_export(model, out_path, **kwargs):
        Path(out_path).write_bytes(b"ONNX_FP32_STUB")
        return Path(out_path)

    def _fake_fp16(fp32_p, out_path):
        Path(out_path).write_bytes(b"ONNX_FP16_STUB")
        return Path(out_path)

    def _fake_int8(fp32_p, out_path):
        Path(out_path).write_bytes(b"ONNX_INT8_STUB")
        return Path(out_path)

    def _fake_bench(onnx_path, n_iters=16):
        return {"cpu_infer_p50_ms": 5.0, "cpu_infer_p95_ms": 7.0, "cpu_rtf_p50": 0.1077}

    parity_mode = {"fail_studiosym": False}

    def _fake_parity(pt_model, onnx_paths, p2_ds, p3_ds, priors_p2, manifest_obj, batch_size=256):
        is_ss = int(getattr(pt_model, "lookahead", 2)) == 15
        top1 = 0.90 if (is_ss and parity_mode["fail_studiosym"]) else 0.995
        return {
            "parity_vs_pytorch": {
                "int8": {
                    "onnx_audit": {"size_mb": 1.38, "wasm_compatible": True, "forbidden_int8_ops_present": []},
                    "top1_agreement": {"min_head_agreement": top1},
                    "delta_majmin_pp": {"max_delta_pp": 0.02},
                }
            },
            "variants": {},
        }

    upload_calls: list[dict[str, object]] = []

    def _fake_upload(cdn_dir, repo_id, commit_message, token=None, path_in_repo=None, *, forbid_root_overwrite=False, max_artifact_bytes=MAX_CLOUDFLARE_ARTIFACT_BYTES):
        assert forbid_root_overwrite is True
        validate_v13_hf_target(repo_id, path_in_repo)
        upload_calls.append({"repo_id": repo_id, "path_in_repo": path_in_repo, "forbid_root_overwrite": forbid_root_overwrite})
        return {"repo_id": repo_id, "path_in_repo": path_in_repo, "commit_sha": "a" * 40, "private": False}

    def _fake_audit(onnx_path):
        p = Path(onnx_path)
        sz = p.stat().st_size
        return {
            "sha256": "0" * 64,
            "size_bytes": sz,
            "size_mb": round(sz / (1024.0 * 1024.0), 4),
            "opset": 17,
            "wasm_compatible": True,
            "matmul_int_nodes": 12 if "int8" in p.name else 0,
            "forbidden_int8_ops_present": [],
        }

    monkeypatch.setattr(eo, "export_fp32_onnx", _fake_export)
    monkeypatch.setattr(eo, "convert_onnx_fp32_to_fp16_weights", _fake_fp16)
    monkeypatch.setattr(eo, "quantize_onnx_matmul_only_int8", _fake_int8)
    monkeypatch.setattr(eo, "audit_onnx_graph", _fake_audit)
    monkeypatch.setattr(eo, "evaluate_onnx_vs_pytorch_parity", _fake_parity)
    monkeypatch.setattr(eo, "upload_cdn_bundle_to_hf", _fake_upload)
    monkeypatch.setattr(dp, "_benchmark_ort_cpu_latency", _fake_bench)

    # 1. dry_run=True: zero HF uploads even when upload_to_hf=True and all G6 pass
    rep_dry = run_07c_export_pilar2_onnx_and_gates(
        bundle_dir=bundle, shards_dir=mini["shards_dir"], labels_dir=mini["labels_dir"],
        out_dir=tmp_path / "out_dry", hf_guard_info={"blocked": False}, work_root=tmp_path / "w_dry",
        local_ckpt_sources={"acousticpro": ckpt_a, "studiosym": ckpt_b},
        upload_to_hf=True, synthetic_dry_run=True, dry_run=True,
    )
    assert upload_calls == []
    assert rep_dry["dry_run"] is True
    assert rep_dry["v12_root_preserved"] is True
    assert rep_dry["all_g6_gates_passed"] is True
    for k, sub in (("acousticpro", "v1.3/acousticpro"), ("studiosym", "v1.3/studiosym")):
        assert rep_dry["variants"][k]["path_in_repo"] == sub
        assert rep_dry["variants"][k]["hf_release"]["uploaded"] is False
        assert rep_dry["variants"][k]["hf_release"]["status"] == "dry_run"
        assert rep_dry["variants"][k]["g6_gates"]["all_files_lt_25mib"] is True

    # 2. Atomic G6 gate: acousticpro passes G6, studiosym fails G6 -> NEITHER variant uploads!
    parity_mode["fail_studiosym"] = True
    rep_blk = run_07c_export_pilar2_onnx_and_gates(
        bundle_dir=bundle, shards_dir=mini["shards_dir"], labels_dir=mini["labels_dir"],
        out_dir=tmp_path / "out_blk", hf_guard_info={"blocked": False}, work_root=tmp_path / "w_blk",
        local_ckpt_sources={"acousticpro": ckpt_a, "studiosym": ckpt_b},
        upload_to_hf=True, synthetic_dry_run=True, dry_run=False,
    )
    assert upload_calls == []
    assert rep_blk["all_g6_gates_passed"] is False
    assert rep_blk["variants"]["acousticpro"]["g6_gates"]["all_g6_passed"] is True
    assert rep_blk["variants"]["studiosym"]["g6_gates"]["all_g6_passed"] is False
    for k in ("acousticpro", "studiosym"):
        assert rep_blk["variants"][k]["hf_release"]["uploaded"] is False
        assert rep_blk["variants"][k]["hf_release"]["status"] == "blocked_g6_failed"

    # 3. Both pass G6 + upload_to_hf=True + dry_run=False -> uploads strictly to v1.3/* with forbid_root_overwrite=True
    parity_mode["fail_studiosym"] = False
    rep_up = run_07c_export_pilar2_onnx_and_gates(
        bundle_dir=bundle, shards_dir=mini["shards_dir"], labels_dir=mini["labels_dir"],
        out_dir=tmp_path / "out_up", hf_guard_info={"blocked": False}, work_root=tmp_path / "w_up",
        local_ckpt_sources={"acousticpro": ckpt_a, "studiosym": ckpt_b},
        upload_to_hf=True, synthetic_dry_run=True, dry_run=False,
    )
    assert rep_up["all_g6_gates_passed"] is True
    assert [c["path_in_repo"] for c in upload_calls] == ["v1.3/acousticpro", "v1.3/studiosym"]
    assert all(c["repo_id"] == HF_PUBLIC_ONNX_REPO and c["forbid_root_overwrite"] is True for c in upload_calls)


def test_g6_directional_degradation_and_abs_divergence_gate() -> None:
    """Verifies G6 requires BOTH directional degradation <= 0.10 pp AND RFC-0005 |delta| < 1.00 pp (fail-closed)."""
    # 1. Observed 07C v1.3-acousticpro INT8: +0.2427 pp improvement, 0.0000 pp degradation, |delta|=0.2427 < 1.0 -> PASS
    assert evaluate_g6_delta_majmin_gate({"max_delta_pp": 0.2427, "max_degradation_pp": 0.0}) == (True, True, True)
    # 2. Observed 07C v1.3-studiosym INT8: -0.0504 pp degradation <= 0.10, |delta|=0.0504 < 1.0 -> PASS
    assert evaluate_g6_delta_majmin_gate({"max_delta_pp": 0.0504, "max_degradation_pp": 0.0504}) == (True, True, True)
    # 3. Genuine degradation > 0.10 pp -> FAIL
    assert evaluate_g6_delta_majmin_gate({"max_delta_pp": 0.11, "max_degradation_pp": 0.11}) == (False, False, True)
    # 4. Large unsigned divergence >= 1.00 pp even without drop -> FAIL (RFC-0005 cap preserved)
    assert evaluate_g6_delta_majmin_gate({"max_delta_pp": 1.00, "max_degradation_pp": 0.0}) == (False, True, False)
    assert evaluate_g6_delta_majmin_gate({"max_delta_pp": 1.05, "max_degradation_pp": 0.0}) == (False, True, False)
    # 5. Legacy caller omitting max_degradation_pp falls back conservatively to max_delta_pp
    assert evaluate_g6_delta_majmin_gate({"max_delta_pp": 0.15}) == (False, False, True)
    assert evaluate_g6_delta_majmin_gate({"max_delta_pp": 0.08}) == (True, True, True)
    # 6. Non-finite / missing / negative values fail closed
    assert evaluate_g6_delta_majmin_gate(None) == (False, False, False)
    assert evaluate_g6_delta_majmin_gate({"max_delta_pp": float("nan"), "max_degradation_pp": 0.0}) == (False, True, False)
    assert evaluate_g6_delta_majmin_gate({"max_delta_pp": 0.05, "max_degradation_pp": float("inf")}) == (False, False, True)
    assert evaluate_g6_delta_majmin_gate({"max_delta_pp": -0.01, "max_degradation_pp": 0.0}) == (False, True, False)


def test_archived_07c_parity_report_matches_published_v13_cdn_pins() -> None:
    """Verifies archived 07C parity report matches `shared/model_cdn_pins.json` published v1.3 pins 1:1."""
    rep_p = ROOT / "docs" / "paper" / "03_eval_reports" / "phase07c_pilar2_onnx_parity_report.json"
    pins_p = ROOT / "shared" / "model_cdn_pins.json"
    assert rep_p.is_file() and pins_p.is_file()

    rep = json.loads(rep_p.read_text(encoding="utf-8"))
    pins = json.loads(pins_p.read_text(encoding="utf-8"))
    assert rep["all_g6_gates_passed"] is True
    assert rep["v12_root_preserved"] is True
    assert rep["hardware"]["device_used"] == "cpu"
    assert rep["hardware"]["gpu_hours_used"] == 0.0

    # v1.2 root tracks remain untouched
    assert pins["tracks"]["B"]["hf_commit_sha"] == "a8a69a343e156ddd2557442330c398e3bf5876c1"
    assert pins["tracks"]["A"]["hf_commit_sha"] == "bedfe78af0c5e07bc000164e74250a17b5a4e177"

    v13 = pins["v13_dual_models"]
    assert v13["status"] == "published"
    assert v13["schema_version"] == "1.3.0"
    assert v13["v12_root_preserved"] is True

    for rkey, pkey, exp_la in (
        ("acousticpro", "v1.3-acousticpro", 2),
        ("studiosym", "v1.3-studiosym", 15),
    ):
        rv = rep["variants"][rkey]
        pv = v13["variants"][pkey]
        assert rv["g6_gates"]["all_g6_passed"] is True
        assert rv["hf_release"]["uploaded"] is True
        assert pv["hf_commit_sha"] == rv["hf_release"]["commit_sha"]
        assert pv["dsp_contract"]["lookahead"] == exp_la
        assert pv["dsp_contract"]["target_frame_index"] == 31 - exp_la
        for prec, fname in (("int8", "fretnet-int8.onnx"), ("fp16", "fretnet-fp16.onnx"), ("fp32", "fretnet-fp32.onnx")):
            assert pv["files"][fname]["sha256"] == rv["models"][prec]["sha256"]
            assert pv["files"][fname]["size_bytes"] == rv["models"][prec]["size_bytes"]
            assert pv["files"][fname]["size_bytes"] < MAX_CLOUDFLARE_ARTIFACT_BYTES
            assert pv["files"][fname]["url"].startswith(
                f"https://huggingface.co/{HF_PUBLIC_ONNX_REPO}/resolve/{pv['hf_commit_sha']}/{pv['hf_subfolder']}/"
            )


@pytest.mark.parametrize(
    "bad_rev",
    [
        "../v1",
        "../../phase04b3",
        "v2/nested",
        "v2\\nested",
        "v2 with space",
        "-v2",
        "_v2",
    ],
)
def test_pilar2_run_rev_and_hf_base_slug_validation(
    monkeypatch: pytest.MonkeyPatch, bad_rev: str
) -> None:
    """Gate-2 regression: rejects traversal/malformed revision slugs & invalid variants while normalizing V1/V2."""
    monkeypatch.setenv("FRETCRAFT_PILAR2_RUN_REV", bad_rev)
    with pytest.raises(ValueError):
        resolve_pilar2_run_rev()
    with pytest.raises(ValueError):
        resolve_pilar2_hf_base("acousticpro")
    with pytest.raises(ValueError):
        resolve_pilar2_hf_base("acousticpro", rev=bad_rev)

    monkeypatch.delenv("FRETCRAFT_PILAR2_RUN_REV", raising=False)
    for bad_variant in ("invalid", "../acousticpro", "", 123):  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            resolve_pilar2_hf_base(bad_variant)  # type: ignore[arg-type]

    # Normalization: "V1" -> legacy prefix, " V2 " -> _v2 prefix
    assert resolve_pilar2_hf_base("acousticpro", rev="V1") == "phase07_pilar2_v13/acousticpro"
    assert resolve_pilar2_hf_base("studiosym", rev="V1") == "phase07_pilar2_v13/studiosym"
    assert resolve_pilar2_hf_base("acousticpro", rev=" V2 ") == "phase07_pilar2_v13/acousticpro_v2"
    assert resolve_pilar2_hf_base("studiosym", rev=" V2 ") == "phase07_pilar2_v13/studiosym_v2"
    monkeypatch.setenv("FRETCRAFT_PILAR2_RUN_REV", " V1 ")
    assert resolve_pilar2_run_rev() == "v1"
    assert resolve_pilar2_hf_base("acousticpro") == "phase07_pilar2_v13/acousticpro"


def test_pilar2_gates_nan_inf_none_and_falsy_zero_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate-2 regression: NaN/Inf/None/falsy-0 gate inputs and NaN order-independence in multistem G4."""
    # 1. evaluate_g3_p3_zeroshot with NaN/Inf must fail cleanly & remain strict-JSON serializable
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        g3_ok, g3_det = evaluate_g3_p3_zeroshot(bad_val, 0.65)
        assert g3_ok is False
        assert g3_det["p1_mean_p3_majmin"] is None
        assert g3_det["p1_mean_passed"] is False
        assert g3_det["p2_lpo_passed"] is True
        json.dumps(g3_det, allow_nan=False)

    # 2. evaluate_pilar2_g1_g5_gates with None metrics & falsy-zero G4 must not raise TypeError and must fail G4
    gates_edge = evaluate_pilar2_g1_g5_gates(
        p1_comp_mean={"majmin": None, "sevenths": None},
        p2_comp={"majmin": None},
        p1_mean_p3_majmin=0.65,
        p2_lpo_p3_majmin=0.65,
        g4_passed_flag=0,  # type: ignore[arg-type]
        wilcoxon_res={},
    )
    assert gates_edge["G1_p1_comp_passed"] is False
    assert gates_edge["G2_p2_comp_passed"] is False
    assert gates_edge["G3_p3_zeroshot_passed"] is True
    assert gates_edge["G4_heldout_passed"] is False
    assert gates_edge["G5_wilcoxon_no_degradation"] is False
    assert gates_edge["all_evaluated_passed"] is False

    # 3. evaluate_heldout_multistem_songs: NaN majmin on song #2 after 0.95 on song #1 MUST fail min_song_majmin_ge_085
    import train.eval.audit_gate as ag
    import train.kaggle.dispatch_pilar2 as dp

    heldout_dir = tmp_path / "heldout_nan_order"
    build_pilar2_heldout_eval(heldout_dir, seed=20260799, scale=0.002, num_workers=1)
    priors = {
        "num_states": 133, "d_max": 16, "p_tail": 0.92,
        "log_init": [float(-np.log(133.0))] * 133,
        "log_trans": [float(-np.log(132.0))] * (133 * 133),
        "log_dur": [float(-np.log(16.0))] * (133 * 16),
    }
    monkeypatch.setattr(
        dp,
        "_infer_and_decode_heldout_clip",
        lambda model, feat, *args, **kwargs: (
            [0] * int(feat.shape[0]),
            [0] * int(feat.shape[0]),
            [0] * int(feat.shape[0]),
            [0] * int(feat.shape[0]),
        ),
    )
    # evaluate_track is called twice per song (raw, then hsmm): song 0 -> 0.95, song 1 -> NaN, songs 2..3 -> 0.99
    call_idx = {"n": 0}
    song_majmins = [0.95, float("nan"), 0.99, 0.99]

    def _fake_eval_track(*args: object, **kwargs: object) -> dict[str, float]:
        s_idx = (call_idx["n"] // 2) % len(song_majmins)
        call_idx["n"] += 1
        mm = song_majmins[s_idx]
        return {
            "root": 0.99,
            "majmin": mm,
            "mirex": 0.99,
            "triads": 0.99,
            "sevenths": 0.99,
            "spurious_changes_per_min": 0.0,
        }

    monkeypatch.setattr(ag, "evaluate_track", _fake_eval_track)
    ms_nan = evaluate_heldout_multistem_songs(
        FretCraftNetTiny(lookahead=15, use_aux_chroma=False).eval(),
        heldout_dir, np.zeros(144, np.float32), np.ones(144, np.float32), priors,
        lookahead=15, device=torch.device("cpu"),
    )
    assert ms_nan["gates"]["min_song_majmin_ge_085"] is False
    assert ms_nan["gates"]["macro_majmin_ge_090"] is False
    assert ms_nan["gates"]["all_g4_passed"] is False
