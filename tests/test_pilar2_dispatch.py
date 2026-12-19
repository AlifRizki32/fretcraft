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
from train.kaggle.dispatch_pilar2 import (
    ALLOWED_V13_SUBFOLDERS,
    HF_PUBLIC_ONNX_REPO,
    PILAR2_MODES,
    build_pilar2_configs,
    dispatch_pilar2_mode,
    evaluate_heldout_g4_acousticpro,
    evaluate_heldout_multistem_songs,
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
    assert mode_txt == "07B_PILAR2_STUDIOSYM_6FOLD"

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


def test_pilar2_configs_enforce_t4x2_and_lookahead_contracts() -> None:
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
        assert abs(c.sus_strict_weight - 0.15) < 1e-6
        assert str(c.hf_run_prefix).startswith("phase07_pilar2_v13/acousticpro/")
        assert c.extra_train_shard_dirs == ("/tmp/p_a",)

    for c in cfgs_b:
        assert c.lookahead == 15
        assert c.use_aux_chroma is True
        assert c.use_pilar2_loss is True
        assert c.num_workers == 0
        assert c.keep_local_weights is False
        assert abs(c.logit_adjust_tau - 0.0) < 1e-6
        assert abs(c.sus_strict_weight - 0.15) < 1e-6
        assert str(c.hf_run_prefix).startswith("phase07_pilar2_v13/studiosym/")
        assert c.extra_train_shard_dirs == ("/tmp/p_a", "/tmp/p_b")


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
    assert "all_g4_passed" in g4_res["gates"]

    m_la15 = FretCraftNetTiny(lookahead=15, use_aux_chroma=False).eval()
    ms_res = evaluate_heldout_multistem_songs(
        m_la15, heldout_dir, mean, std, priors, lookahead=15, device=torch.device("cpu"), batch_size=64
    )
    assert ms_res["num_songs"] == 4
    assert ms_res["lookahead"] == 15
    assert "mode_b_hsmm" in ms_res["macro_mean"]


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
