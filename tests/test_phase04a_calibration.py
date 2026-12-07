"""Unit & parity tests for Tahap 04A calibration helpers (0 Kaggle GPU hrs, 0 local datasets)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from train.data.shard_dataset import (  # noqa: E402
    IGNORE_INDEX,
    NO_CHORD_PC,
    NO_CHORD_STATE,
    FretCraftShardDataset,
    augment_and_normalize_batch_gpu,
    create_synthetic_mini_shard,
    gain_jitter_log1p,
    micro_detune_log1p,
    normalize_fold_last,
    transpose_cqt_and_labels,
)
from train.eval.decoder_priors import build_hsmm_from_priors, estimate_guitarset_train_priors  # noqa: E402
from train.kaggle.gpu_trainer.runner_entry import require_hf_token_write_guard  # noqa: E402
from train.models.fretcraft_net import (  # noqa: E402
    FretCraftNetTiny,
    calibrate_temperatures,
    evaluate_head_eces,
)
from train.trainer import evaluate_split_full_decoders  # noqa: E402


def test_gpu_augment_matches_cpu_strict_order_and_epoch_stride(tmp_path: Path) -> None:
    """Verifies GPU vectorized norm/rotation parity and rotating stride coverage."""
    bundle = create_synthetic_mini_shard(
        tmp_path / "gaug_shard",
        num_train_clips=2,
        num_val_clips=1,
        num_test_clips=1,
        num_synth_clips=1,
        num_masked_gt_clips=0,
        frames_per_clip=32,
    )
    ds_raw = FretCraftShardDataset(
        shards_dir=bundle["shards_dir"],
        labels_dir=bundle["labels_dir"],
        split_manifest=bundle["split_manifest"],
        norm_stats=bundle["norm_stats"],
        frame_stride=2,
        augment=False,
        apply_norm=False,
        synthetic_dry_run=True,
    )
    ds_norm = FretCraftShardDataset(
        shards_dir=bundle["shards_dir"],
        labels_dir=bundle["labels_dir"],
        split_manifest=bundle["split_manifest"],
        norm_stats=bundle["norm_stats"],
        frame_stride=2,
        augment=False,
        apply_norm=True,
        synthetic_dry_run=True,
        shared_buffers=ds_raw.export_shared_buffers(),
    )

    # Stride phases 0 and 1 cover all frames without overlap
    ds_raw.set_epoch_stride_phase(0)
    s0 = set(ds_raw.samples)
    ds_raw.set_epoch_stride_phase(1)
    s1 = set(ds_raw.samples)
    assert s0.isdisjoint(s1)
    assert len(s0) + len(s1) == sum(int(c["student_num_frames"]) for c in ds_raw.clips)
    ds_raw.set_epoch_stride_phase(0)

    # No-augment normalization parity: GPU helper == CPU normalize_fold_last
    items_raw = [ds_raw[i] for i in range(4)]
    batch_raw = {k: torch.stack([b[k] for b in items_raw], dim=0) for k in items_raw[0]}
    items_cpu = [ds_norm[i] for i in range(4)]
    batch_cpu = {k: torch.stack([b[k] for b in items_cpu], dim=0) for k in items_cpu[0]}
    out_no_aug = augment_and_normalize_batch_gpu(
        batch_raw,
        torch.from_numpy(ds_raw.norm_mean),
        torch.from_numpy(ds_raw.norm_std),
        augment=False,
    )
    assert torch.max(torch.abs(out_no_aug["x"] - batch_cpu["x"])).item() < 1e-5

    # Augmented output invariants (finite, pitch rotated cleanly, N/-100 invariant)
    gen = torch.Generator().manual_seed(7)
    out_aug = augment_and_normalize_batch_gpu(
        batch_raw,
        torch.from_numpy(ds_raw.norm_mean),
        torch.from_numpy(ds_raw.norm_std),
        augment=True,
        seed_generator=gen,
    )
    assert torch.isfinite(out_aug["x"]).all()
    assert out_aug["x"].shape == batch_raw["x"].shape
    assert torch.all((out_aug["root"] == NO_CHORD_PC) | (out_aug["root"] == IGNORE_INDEX) | ((out_aug["root"] >= 0) & (out_aug["root"] < 12)))
    assert torch.all((out_aug["state_133"] == NO_CHORD_STATE) | (out_aug["state_133"] == IGNORE_INDEX) | ((out_aug["state_133"] >= 0) & (out_aug["state_133"] < 132)))
    assert torch.allclose(out_aug["teacher_root_probs"].sum(dim=-1), torch.ones(4), atol=1e-5)

    # Spot-check CPU reference equivalence for detune+gain+norm
    cpu_ref = normalize_fold_last(
        gain_jitter_log1p(micro_detune_log1p(transpose_cqt_and_labels(batch_raw["x"][0].numpy(), 0, 0, 0)["x_log1p"], 0.0), 0.0),
        ds_raw.norm_mean,
        ds_raw.norm_std,
    )
    assert np.max(np.abs(cpu_ref - out_no_aug["x"][0].numpy())) < 1e-5


def test_ece_calibration_and_full_decoder_sweep(tmp_path: Path) -> None:
    """Verifies Temperature Scaling lowers overconfident ECE and evaluates Raw/Live(1,2,4)/HSMM."""
    torch.manual_seed(11)
    model = FretCraftNetTiny(lookahead=2)
    logits_dict = {
        "root_logits": torch.tensor([[6.5] + [-3.0] * 12, [-3.0, 6.5] + [-3.0] * 11] * 8, dtype=torch.float32),
        "quality_logits": torch.tensor([[6.5] + [-3.0] * 11, [-3.0, 6.5] + [-3.0] * 10] * 8, dtype=torch.float32),
        "bass_logits": torch.tensor([[6.5] + [-3.0] * 12, [-3.0, 6.5] + [-3.0] * 11] * 8, dtype=torch.float32),
        "boundary_logits": torch.tensor([6.0, -6.0] * 8, dtype=torch.float32),
    }
    # Deliberately introduce ~25% noise so high-confidence logits are overconfident -> T > 1 lowers ECE
    r_t = torch.tensor([0, 1] * 8, dtype=torch.long)
    r_t[0] = 2
    r_t[4] = 3
    q_t = torch.tensor([0, 1] * 8, dtype=torch.long)
    q_t[1] = 2
    q_t[5] = 3
    targets_dict = {
        "root": r_t,
        "quality": q_t,
        "bass": r_t.clone(),
        "boundary": torch.tensor([0.0, 0.0] + [1.0, 0.0] * 7, dtype=torch.float32),
    }
    ece_before = evaluate_head_eces(logits_dict, targets_dict, temps=None, n_bins=10)
    temps = calibrate_temperatures(model, logits_dict, targets_dict, steps=60)
    ece_after = evaluate_head_eces(logits_dict, targets_dict, temps=temps, n_bins=10)
    assert ece_after["state_133"] <= ece_before["state_133"]

    bundle = create_synthetic_mini_shard(tmp_path / "dec_shard", num_train_clips=2, num_val_clips=1, num_test_clips=2, frames_per_clip=36)
    test_ds = FretCraftShardDataset(
        shards_dir=bundle["shards_dir"],
        labels_dir=bundle["labels_dir"],
        split_manifest=bundle["split_manifest"],
        norm_stats=bundle["norm_stats"],
        split="test",
        synthetic_dry_run=True,
    )
    priors = estimate_guitarset_train_priors(bundle["shards_index"], test_ds.labels, bundle["split_manifest"], fold_id="fold_00")
    hsmm = build_hsmm_from_priors(priors)
    res = evaluate_split_full_decoders(model, test_ds, hsmm=hsmm, device=torch.device("cpu"), live_lags=(1, 2, 4))
    assert set(res["decoders"].keys()) == {"mode_a_raw", "live_lv1", "live_lv2", "live_lv4", "mode_b_hsmm"}
    assert "spurious_changes_reduction" in res["decoders"]["mode_b_hsmm"]["fragmentation_reduction"]["all"]


def test_hf_write_guard_blocks_when_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies HF write guard stops immediately with exit=2 and writes hf_guard_blocked.json."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("FRETCRAFT_HF_SECRET_SOURCE", "missing")
    with pytest.raises(SystemExit) as exc:
        require_hf_token_write_guard(out_dir=tmp_path)
    assert exc.value.code == 2
    blk = json.loads((tmp_path / "hf_guard_blocked.json").read_text(encoding="utf-8"))
    assert blk["blocked"] is True
    assert "johndoee32/fretcraft-gpu-trainer/edit" in blk["editor_url"]


def test_phase04a_trainer_full_eval_and_zero_local_weights_dir(tmp_path: Path) -> None:
    """Runs 1-step synthetic train with `gpu_augment=True`, `run_final_full_eval=True`, `keep_local_weights=False`."""
    from train.trainer import TrainConfig, train_single_run

    bundle = create_synthetic_mini_shard(
        tmp_path / "p4a_shard",
        num_train_clips=2,
        num_val_clips=1,
        num_test_clips=2,
        num_synth_clips=1,
        num_masked_gt_clips=0,
        frames_per_clip=40,
    )
    out_dir = tmp_path / "out_logs_only"
    cfg = TrainConfig(
        run_id="test_p4a_sw05",
        track="B",
        epochs=1,
        warmup_epochs=1,
        batch_size=32,
        synth_loss_weight=0.5,
        frame_stride=2,
        random_stride_phase=True,
        gpu_augment=True,
        run_final_full_eval=True,
        keep_local_weights=False,
        synthetic_dry_run=True,
        max_steps_per_epoch=2,
    )
    res = train_single_run(
        cfg,
        shards_dir=bundle["shards_dir"],
        labels_dir=bundle["labels_dir"],
        manifest_path=bundle["manifest_path"],
        norm_stats_path=bundle["norm_stats_path"],
        out_dir=out_dir,
    )
    assert res["final_full_eval"]["calibrated_temperatures"] is not None
    assert "test_ece_after" in res["final_full_eval"]
    assert "mode_b_hsmm" in res["final_full_eval"]["test_decoders"]
    # out_dir must contain ONLY JSON/JSONL logs, zero .safetensors/.pt weights
    assert not list(out_dir.glob("*.safetensors"))
    assert not list(out_dir.glob("*.pt"))
    assert (out_dir / "audit_report.json").exists()
    assert (out_dir / "metrics.jsonl").exists()


def test_vectorized_getitems_parity_and_hf_412_retry_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies `__getitems__` matches item-by-item `__getitem__` and HF backup survives HTTP 412 race."""
    import huggingface_hub
    from train.data.shard_dataset import fast_batch_collate
    from train.trainer import backup_state_to_hf_private

    bundle = create_synthetic_mini_shard(tmp_path / "vec_shard", num_train_clips=2, num_synth_clips=1, frames_per_clip=40)
    ds = FretCraftShardDataset(
        shards_dir=bundle["shards_dir"],
        labels_dir=bundle["labels_dir"],
        split_manifest=bundle["split_manifest"],
        norm_stats=bundle["norm_stats"],
        synth_loss_weight=0.5,
        augment=False,
        apply_norm=False,
        synthetic_dry_run=True,
    )
    idxs = [0, 1, 19, 38, 39, 40, 79]
    vec_batch = fast_batch_collate(ds.__getitems__(idxs))
    ref_items = [ds[i] for i in idxs]
    for key in ("x", "root", "quality", "bass", "boundary", "boundary_valid", "state_133", "sample_weight"):
        ref_t = torch.stack([it[key] for it in ref_items], dim=0)
        assert torch.allclose(vec_batch[key], ref_t, atol=1e-6), f"Mismatch in {key}"

    # Simulate concurrent 412 Precondition Failed on attempt 1 -> succeeds on attempt 2
    wdir = tmp_path / "hf_mock"
    wdir.mkdir()
    (wdir / "fretcraft_pipeline_state.json").write_text("{}", encoding="utf-8")
    (wdir / "metrics.jsonl").write_text("{}\n", encoding="utf-8")
    calls = {"n": 0}

    class DummyApi:
        def __init__(self, token: str) -> None:
            self.token = token

        def upload_folder(self, **kwargs: object) -> None:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("412 Precondition Failed: A commit has happened since")

    monkeypatch.setenv("HF_TOKEN", "dummy_test_tok")
    monkeypatch.setattr(huggingface_hub, "HfApi", DummyApi)
    res = backup_state_to_hf_private(wdir, "Jamaludinnnnm/fretcraft-checkpoints", "phase04a_calibrate/fold_00_sw1.0", max_retries=4, backoff_base=0.01)
    assert res["uploaded"] is True
    assert res["attempts"] == 2
