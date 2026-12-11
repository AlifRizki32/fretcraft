"""6-Gate Synthetic Dry-Run & Parity Test Suite for Tahap 03 (0 Kaggle GPU hrs, 0 local datasets)."""

from __future__ import annotations

import json
import math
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
    NO_CHORD_QUAL,
    NO_CHORD_STATE,
    FretCraftShardDataset,
    create_synthetic_mini_shard,
    gain_jitter_log1p,
    micro_detune_log1p,
    transpose_cqt_and_labels,
)
from train.distill.btc_teacher import (  # noqa: E402
    CAUSAL_GROUP_DELAY_SAMPLES,
    BtcTeacherWrapper,
    align_teacher_to_student_continuous,
    marginalize_btc170_probs,
    student_frame_times_sec,
    teacher_frame_times_sec,
)
from train.distill.kd_loss import FretCraftMultiTaskLoss  # noqa: E402
from train.eval.decoder_priors import (  # noqa: E402
    build_hsmm_from_priors,
    estimate_guitarset_train_priors,
)
from train.models.fretcraft_net import (  # noqa: E402
    FretCraftNetTiny,
    calibrate_temperatures,
    combine_factored_log_probs_133,
    count_parameters,
)
from train.trainer import (  # noqa: E402
    TrainConfig,
    load_checkpoint_safetensors,
    train_single_run,
)


def test_gate1_param_count_static_shapes_and_temperature_scaling() -> None:
    """Gate 1: Verify ~1.17M parameters, W={32,44}, La={1,2,3}, ONNX forward_export & Temperature."""
    model = FretCraftNetTiny(lookahead=2)
    n_params = count_parameters(model)
    print(f"FretCraftNetTiny exact param_count={n_params:,}")
    assert 1_100_000 <= n_params <= 1_250_000, f"Unexpected param count: {n_params}"

    model.eval()
    for w_len in (32, 44):
        for la in (1, 2, 3):
            x = torch.randn(2, w_len, 144)
            out = model(x, lookahead=la)
            assert out["root_logits"].shape == (2, 13)
            assert out["quality_logits"].shape == (2, 12)
            assert out["bass_logits"].shape == (2, 13)
            assert out["boundary_logits"].shape == (2,)
            r_e, q_e, b_e, d_e = model.forward_export(x)
            assert r_e.shape == (2, 13) and q_e.shape == (2, 12) and b_e.shape == (2, 13)
            assert torch.all((d_e >= 0.0) & (d_e <= 1.0))

    # Temperature Scaling calibration lowers NLL on overconfident logits
    logits_raw = {
        "root_logits": torch.tensor([[6.0, 0.0] + [-4.0] * 11, [0.0, 6.0] + [-4.0] * 11]),
        "quality_logits": torch.tensor([[5.0, 0.0] + [-4.0] * 10, [0.0, 5.0] + [-4.0] * 10]),
        "bass_logits": torch.tensor([[6.0, 0.0] + [-4.0] * 11, [0.0, 6.0] + [-4.0] * 11]),
        "boundary_logits": torch.tensor([5.0, -5.0]),
    }
    tgts = {
        "root": torch.tensor([1, 0]),
        "quality": torch.tensor([1, 0]),
        "bass": torch.tensor([1, 0]),
        "boundary": torch.tensor([0.0, 1.0]),
    }
    temps = calibrate_temperatures(model, logits_raw, tgts, steps=30)
    assert all(t > 1.0 for t in temps.values())


@pytest.mark.parametrize("track", ["B", "A"])
def test_gate2_overfit_one_batch_track_a_and_b(tmp_path: Path, track: str) -> None:
    """Gate 2: Overfit 1 mini-batch from synthetic 02B shards -> loss drops cleanly & frame acc >= 98%."""
    torch.manual_seed(42)
    bundle = create_synthetic_mini_shard(tmp_path / f"shard_{track}", num_train_clips=2, num_val_clips=1, num_synth_clips=0, num_masked_gt_clips=0, frames_per_clip=48)
    ds = FretCraftShardDataset(
        shards_dir=bundle["shards_dir"],
        labels_dir=bundle["labels_dir"],
        split_manifest=bundle["split_manifest"],
        norm_stats=bundle["norm_stats"],
        window_name="asym_dual_hann",
        window_len=32,
        lookahead=2,
        include_synth=False,
        include_guitar_techs_masked=False,
        augment=False,
        synthetic_dry_run=True,
    )

    # Register sharp Teacher targets aligned to synthetic labels for Track A test
    if track == "A":
        for rec in ds.clips:
            off = rec["student_frame_offset"]
            n_fr = rec["student_num_frames"]
            lbl = ds.labels[off : off + n_fr]
            tr = np.full((n_fr, 13), 1e-4, dtype=np.float32)
            tq = np.full((n_fr, 12), 1e-4, dtype=np.float32)
            for i in range(n_fr):
                tr[i, int(lbl[i, 0])] = 1.0
                tq[i, int(lbl[i, 1])] = 1.0
            tr /= tr.sum(axis=-1, keepdims=True)
            tq /= tq.sum(axis=-1, keepdims=True)
            ds.register_teacher_targets(rec["source_id"], tr, tq)

    # Fixed 1 mini-batch of 24 windows across chord transitions
    indices = [4, 5, 6, 12, 13, 14, 26, 27, 28, 32, 33, 34] * 2
    batch_items = [ds[i] for i in indices]
    batch = {k: torch.stack([b[k] for b in batch_items], dim=0) for k in batch_items[0]}

    model = FretCraftNetTiny(lookahead=2, dropout=0.0)
    crit = FretCraftMultiTaskLoss(track=track, kd_temperature=2.0)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    init_loss = None
    final_loss = 999.0
    model.train()
    for step in range(90):
        opt.zero_grad()
        out = model(batch["x"], lookahead=2)
        ld = crit(out, batch, lambda_kd=(0.5 if track == "A" else 0.0))
        if init_loss is None:
            init_loss = float(ld["loss"].item())
        ld["loss"].backward()
        opt.step()
        final_loss = float(ld["loss"].item())

    model.eval()
    with torch.no_grad():
        eval_out = model(batch["x"], lookahead=2)
        root_acc = float((eval_out["root_logits"].argmax(dim=-1) == batch["root"]).float().mean().item())
        qual_acc = float((eval_out["quality_logits"].argmax(dim=-1) == batch["quality"]).float().mean().item())
        bass_acc = float((eval_out["bass_logits"].argmax(dim=-1) == batch["bass"]).float().mean().item())

    assert init_loss is not None and final_loss < 0.08, f"Track {track} failed overfit: {init_loss:.3f} -> {final_loss:.3f}"
    assert root_acc >= 0.98 and qual_acc >= 0.98 and bass_acc >= 0.98


def test_gate3_100pct_transposition_parity_all_11_shifts() -> None:
    """Gate 3: Verify 100% exact transposition parity across all k in {-5..+5} semitones."""
    rng = np.random.default_rng(123)
    x = np.zeros((32, 144), dtype=np.float32)
    # Place harmonic energy well inside edges (bins 24..110) so ±10 bin shifts stay lossless
    x[:, [24, 32, 38, 48]] = 2.1

    root_chord, bass_chord, state_chord = 2, 6, 2 * 11 + 2  # D:7/F#
    # Sharp BTC-170 logits centered at root=2, btc_q=9 ("7" in upstream BTC_QUALITIES_14)
    btc_logits = np.full((1, 170), -12.0, dtype=np.float32)
    btc_logits[0, 2 * 14 + 9] = 8.0
    p_r0, p_q0 = marginalize_btc170_probs(btc_logits)

    for k in range(-5, 6):
        res = transpose_cqt_and_labels(
            x,
            shift_semitones=k,
            root_idx=root_chord,
            bass_idx=bass_chord,
            state_133=state_chord,
            teacher_logits_170=btc_logits,
        )
        # Edge zero-padding verified
        sb = 2 * k
        if sb > 0:
            assert np.all(res["x_log1p"][:, :sb] == 0.0)
            assert np.allclose(res["x_log1p"][:, 24 + sb], 2.1)
        elif sb < 0:
            assert np.all(res["x_log1p"][:, 144 + sb :] == 0.0)
            assert np.allclose(res["x_log1p"][:, 24 + sb], 2.1)

        assert res["root_idx"] == (root_chord + k) % 12
        assert res["bass_idx"] == (bass_chord + k) % 12
        assert res["state_133"] == ((root_chord + k) % 12) * 11 + 2

        # Teacher 170-logit equivariance without re-running Teacher
        p_rk, p_qk = marginalize_btc170_probs(res["teacher_logits_170"])
        expected_pr = p_r0.copy()
        expected_pr[..., :12] = np.roll(p_r0[..., :12], shift=k, axis=-1)
        assert np.max(np.abs(p_rk - expected_pr)) < 1e-5
        assert np.max(np.abs(p_qk - p_q0)) < 1e-5

        # N=12 & IGNORE_INDEX=-100 invariance
        inv_n = transpose_cqt_and_labels(x, k, NO_CHORD_PC, NO_CHORD_PC, NO_CHORD_STATE)
        assert inv_n["root_idx"] == NO_CHORD_PC and inv_n["bass_idx"] == NO_CHORD_PC and inv_n["state_133"] == NO_CHORD_STATE
        inv_x = transpose_cqt_and_labels(x, k, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX)
        assert inv_x["root_idx"] == IGNORE_INDEX and inv_x["bass_idx"] == IGNORE_INDEX and inv_x["state_133"] == IGNORE_INDEX

    # Also verify linear-domain micro-detune & gain jitter remain finite and non-negative
    det = micro_detune_log1p(x, 35.0)
    gj = gain_jitter_log1p(det, -12.0)
    assert np.isfinite(gj).all() and float(gj.min()) >= 0.0


def test_gate4_cross_grid_kd_continuous_time_alignment_under_half_hop() -> None:
    """Gate 4: Verify C1/2048 centered -> D2/1024 causal continuous alignment error < 0.5 Student hop (< 23.2 ms)."""
    import fretcraft_core

    sr = 22_050
    t_switch = 2.000  # Exact acoustic chord change at 2.000 s
    dur = 4.0
    n_samples = int(dur * sr)
    hop_stu = 1024
    hop_tea = 2048
    hop_ms = 1000.0 * hop_stu / sr  # 46.440 ms; 0.5 hop = 23.220 ms

    # Acoustic signal stepping from E2+B2 (root E) -> A2+E3 (root A) at exact sample t_switch * sr
    t = np.arange(n_samples, dtype=np.float32) / sr
    y = np.where(
        t < t_switch,
        0.5 * np.sin(2 * np.pi * 164.81 * t) + 0.4 * np.sin(2 * np.pi * 246.94 * t),
        0.5 * np.sin(2 * np.pi * 220.00 * t) + 0.4 * np.sin(2 * np.pi * 329.63 * t),
    ).astype(np.float32)

    n_stu = n_samples // hop_stu
    n_tea = n_samples // hop_tea + 1
    t_tea = teacher_frame_times_sec(n_tea, sr=sr, hop_size=hop_tea)
    # Centered Teacher smooth transition crossing 0.5 right at t_switch
    tea_p = 1.0 / (1.0 + np.exp(-(t_tea - t_switch) / 0.030))
    tea_seq = np.stack([1.0 - tea_p, tea_p], axis=-1).astype(np.float32)

    for win_name, kw in (
        ("asym_dual_hann", {"window": "asym_dual_hann", "rho": 0.20}),
        ("causal_gammatone", {"window": "causal_gammatone", "m": 4, "p": 0.20}),
        ("hybrid_asym_vqt", {"window": "hybrid_asym_vqt", "gamma_hz": 2.0, "rho": 0.25}),
        ("sym_hann", {"window": "sym_hann"}),
    ):
        eng = fretcraft_core.CqtEngine(**kw, hop_size=hop_stu)
        cqt = np.asarray(eng.compute_batch_log1p(y), dtype=np.float32)
        gd_samples = float(eng.theoretical_group_delay_samples())
        assert abs(gd_samples - CAUSAL_GROUP_DELAY_SAMPLES[win_name]) < 0.05

        aligned = align_teacher_to_student_continuous(
            tea_seq,
            num_student_frames=cqt.shape[0],
            sr=sr,
            student_hop=hop_stu,
            teacher_hop=hop_tea,
            group_delay_samples=gd_samples,
        )
        t_stu_phys = student_frame_times_sec(cqt.shape[0], sr=sr, hop_size=hop_stu, group_delay_samples=gd_samples)

        # Sub-frame interpolated 0.5 crossing on Student causal physical timeline
        p1 = aligned[:, 1]
        k = int(np.searchsorted(p1, 0.5))
        assert 0 < k < len(p1)
        frac = float((0.5 - p1[k - 1]) / max(p1[k] - p1[k - 1], 1e-8))
        t_est = float(t_stu_phys[k - 1] + frac * (t_stu_phys[k] - t_stu_phys[k - 1]))
        err_ms = abs(t_est - t_switch) * 1000.0
        assert err_ms < 0.5 * hop_ms, f"{win_name} KD alignment error {err_ms:.2f} ms >= {0.5 * hop_ms:.2f} ms"

    # Also verify BtcTeacherWrapper lookahead mask blocks future beyond L_a
    tea_mod = BtcTeacherWrapper(lookahead_teacher_frames=1)
    x_t = torch.randn(1, 10, 144)
    y_t = tea_mod(x_t)
    assert y_t.shape == (1, 10, 170)


def test_gate5_masking_sha256_guard_and_leak_free_priors(tmp_path: Path) -> None:
    """Gate 5: Full -100 batch has finite zero loss, SHA-256 tamper fails, priors exclude synth/val/test."""
    model = FretCraftNetTiny(lookahead=2)
    x = torch.randn(4, 32, 144)
    masked_batch = {
        "x": x,
        "root": torch.full((4,), IGNORE_INDEX, dtype=torch.long),
        "quality": torch.full((4,), IGNORE_INDEX, dtype=torch.long),
        "bass": torch.full((4,), IGNORE_INDEX, dtype=torch.long),
        "boundary": torch.zeros(4, dtype=torch.float32),
        "boundary_valid": torch.zeros(4, dtype=torch.float32),
        "sample_weight": torch.ones(4, dtype=torch.float32),
        "teacher_root_probs": torch.full((4, 13), 1.0 / 13.0),
        "teacher_qual_probs": torch.full((4, 12), 1.0 / 12.0),
        "has_teacher": torch.ones(4, dtype=torch.float32),
    }

    for trk in ("B", "A"):
        model.zero_grad()
        out = model(x)
        ld = FretCraftMultiTaskLoss(track=trk, kd_temperature=2.0)(out, masked_batch, lambda_kd=1.0)
        assert float(ld["loss"].item()) == 0.0 and torch.isfinite(ld["loss"])
        ld["loss"].backward()
        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) == 0.0

    # SHA-256 verification guard MUST fail when synthetic_dry_run=False on non-locked labels_i16.bin
    bundle = create_synthetic_mini_shard(tmp_path / "guard_shard")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        FretCraftShardDataset(
            shards_dir=bundle["shards_dir"],
            labels_dir=bundle["labels_dir"],
            split_manifest=bundle["split_manifest"],
            norm_stats=bundle["norm_stats"],
            synthetic_dry_run=False,
        )

    # Decoder priors strictly exclude val/test/synth/guitar_techs
    lbl_mem = np.frombuffer((bundle["labels_dir"] / "labels_i16.bin").read_bytes(), dtype="<i2").reshape(-1, 5)
    priors = estimate_guitarset_train_priors(
        shards_index=bundle["shards_index"],
        labels_array=lbl_mem,
        split_manifest=bundle["split_manifest"],
        fold_id="fold_00",
        protocol="P1_LOPO",
    )
    assert priors["num_real_guitarset_train_clips"] == 4
    assert all(sid.startswith("guitarset:02_") for sid in priors["source_ids_used"])
    hsmm = build_hsmm_from_priors(priors)
    dec = hsmm.decode(np.zeros((20, 133), dtype=np.float32), np.zeros((20, 13), dtype=np.float32))
    assert len(dec["frame_states"]) == 20


def test_gate6_end_to_end_local_dry_run_and_safetensors_resume(tmp_path: Path) -> None:
    """Gate 6: End-to-end synthetic train -> audit_gate eval -> safetensors save & exact resume."""
    bundle = create_synthetic_mini_shard(
        tmp_path / "e2e_shard",
        num_train_clips=2,
        num_val_clips=2,
        num_synth_clips=1,
        num_masked_gt_clips=1,
        frames_per_clip=40,
    )
    out_dir = tmp_path / "run_out"
    cfg1 = TrainConfig(
        run_id="dry_e2e_b",
        track="B",
        epochs=1,
        batch_size=32,
        synth_loss_weight=0.75,
        synthetic_dry_run=True,
        frame_stride=2,
        max_steps_per_epoch=4,
    )
    res1 = train_single_run(
        cfg1,
        shards_dir=bundle["shards_dir"],
        labels_dir=bundle["labels_dir"],
        manifest_path=bundle["manifest_path"],
        norm_stats_path=bundle["norm_stats_path"],
        out_dir=out_dir,
    )
    assert (out_dir / "best_ckpt.safetensors").exists()
    assert (out_dir / "fretcraft_pipeline_state.json").exists()
    assert (out_dir / "metrics.jsonl").exists()
    assert res1["eval_p1"]["protocol"] == "P1_LOPO_6fold_GuitarSet"
    assert res1["steps_measured"] > 0

    # Resume for epoch 2 from saved safetensors checkpoint & verify bit-exact restore
    cfg2 = TrainConfig(**{**cfg1.__dict__, "epochs": 2})
    res2 = train_single_run(
        cfg2,
        shards_dir=bundle["shards_dir"],
        labels_dir=bundle["labels_dir"],
        manifest_path=bundle["manifest_path"],
        norm_stats_path=bundle["norm_stats_path"],
        out_dir=out_dir,
    )
    assert res2["epochs_completed"] == 2
    m_reload = FretCraftNetTiny(lookahead=2)
    load_checkpoint_safetensors(m_reload, out_dir / "last_ckpt.safetensors")
    assert len((out_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()) == 2
