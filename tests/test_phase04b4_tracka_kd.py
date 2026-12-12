"""Unit & E2E tests for Tahap 04B-4 (`BTC-ISMIR19` domain/vocab alignment, Track A KD isolation, & `04B4_TRACKA_KD_6FOLD_AND_ABLATION`)."""

from __future__ import annotations

import csv
import json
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
    BTC_N_INDEX,
    BTC_QUALITIES_14,
    BTC_X_INDEX,
    btc170_idx_to_harte,
    build_btc170_marginal_matrices,
    convert_log1p_cqt_to_btc_log_domain,
    load_btc_ismir19_teacher_track_a,
)
from train.distill.kd_loss import FretCraftMultiTaskLoss  # noqa: E402
from train.kaggle.dispatch_gpu import (  # noqa: E402
    build_configs_for_mode,
    run_04b4_tracka_kd_6fold_and_ablation,
)


def _build_synthetic_04b4_bundle(base_dir: Path, frames_per_clip: int = 48) -> dict[str, Any]:
    """Builds minimal synthetic bundle/shards/labels matching 04B-4 schema (Track A + 6 folds + P2 + P3 + qual='5')."""
    mini = create_synthetic_mini_shard(
        base_dir / "mini",
        window_name="hybrid_asym_vqt",
        num_train_clips=2,
        num_val_clips=1,
        num_test_clips=1,
        num_synth_clips=1,
        num_masked_gt_clips=1,
        frames_per_clip=frames_per_clip,
    )
    shards_dir = mini["shards_dir"]
    sh_idx = json.loads((shards_dir / "shards_index.json").read_text(encoding="utf-8"))
    manifest = json.loads(mini["manifest_path"].read_text(encoding="utf-8"))
    ns = json.loads(mini["norm_stats_path"].read_text(encoding="utf-8"))

    vqt_bytes = (shards_dir / "student_hybrid_asym_vqt_fp16.bin").read_bytes()
    (shards_dir / "student_asym_dual_hann_fp16.bin").write_bytes(vqt_bytes)

    first_clip = sh_idx["clips"][0]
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
            "teacher_frame_offset": int(first_clip.get("teacher_frame_offset", 0)),
            "teacher_num_frames": int(first_clip.get("teacher_num_frames", frames_per_clip // 2)),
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

    # Inject quality='5' frames into test clip so power5_diagnostics_comp has non-zero support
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
    (bundle_dir / "git_commit.txt").write_text("dryrun_04b4\n", encoding="utf-8")
    return {
        "bundle_dir": bundle_dir,
        "shards_dir": shards_dir,
        "labels_dir": mini["labels_dir"],
    }


def test_btc_log1p_to_log_domain_conversion_and_upstream_vocab_alignment() -> None:
    """Verifies exact `log1p(|CQT|) -> (ln(|CQT|+1e-6)-mean)/std` math and upstream BTC-ISMIR19 170-class layout."""
    rng = np.random.default_rng(7)
    raw_abs_cqt = rng.uniform(0.0, 25.0, size=(32, 144)).astype(np.float64)
    stored_log1p = np.log1p(raw_abs_cqt).astype(np.float16)

    mean = np.linspace(-2.5, -1.0, 144, dtype=np.float32)
    std = np.linspace(0.8, 1.5, 144, dtype=np.float32)

    expected = (np.log(raw_abs_cqt + 1e-6) - mean) / std
    actual = convert_log1p_cqt_to_btc_log_domain(stored_log1p, mean=mean, std=std)
    assert actual.dtype == np.float32
    assert np.allclose(actual, expected, atol=2e-2)  # fp16 round-trip tolerance on raw_abs_cqt

    # Upstream `jayg996/BTC-ISMIR19` vocab order: min(0), maj(1), ..., maj7(8), 7(9), ..., X(168), N(169)
    assert BTC_QUALITIES_14[0] == "min"
    assert BTC_QUALITIES_14[1] == "maj"
    assert BTC_QUALITIES_14[8] == "maj7"
    assert BTC_QUALITIES_14[9] == "7"
    assert BTC_X_INDEX == 168
    assert BTC_N_INDEX == 169
    assert btc170_idx_to_harte(0) == "C:min"
    assert btc170_idx_to_harte(1) == "C"
    assert btc170_idx_to_harte(14 + 9) == "C#:7"
    assert btc170_idx_to_harte(168) == "X"
    assert btc170_idx_to_harte(169) == "N"

    m_root, m_qual = build_btc170_marginal_matrices()
    assert m_root[168].sum() == pytest.approx(0.0)
    assert m_qual[168].sum() == pytest.approx(0.0)
    assert m_root[169, 12] == pytest.approx(1.0)
    assert m_qual[169, 11] == pytest.approx(1.0)
    assert m_qual[0, 1] == pytest.approx(1.0)  # BTC idx 0 -> C:min -> Harte qual 'min' (idx 1)
    assert m_qual[1, 0] == pytest.approx(1.0)  # BTC idx 1 -> C:maj -> Harte qual 'maj' (idx 0)


def test_kd_loss_excludes_power5_bass_boundary_slash_and_ignore_index() -> None:
    """Verifies KD gradient is masked on qual='5', slash chords, -100 frames, and never hits bass/boundary heads."""
    crit = FretCraftMultiTaskLoss(
        track="A",
        kd_temperature=2.0,
        kd_on_unlabeled=False,
        quality_class_weights={"5": 1.35},
    )
    bsz = 6
    # Sample 0: quality='5' (idx 10), non-slash
    # Sample 1: slash chord (root=0 C, bass=4 E, qual=0 maj)
    # Sample 2: Guitar-TECHS unlabeled frame (root=-100, quality=-100, bass=-100)
    # Sample 3: clean GuitarSet maj chord (should receive root & qual KD grad)
    root_t = torch.tensor([0, 0, IGNORE_INDEX, 2, IGNORE_INDEX, 4], dtype=torch.long)
    qual_t = torch.tensor([10, 0, IGNORE_INDEX, 0, IGNORE_INDEX, 1], dtype=torch.long)
    bass_t = torch.tensor([0, 4, IGNORE_INDEX, 2, IGNORE_INDEX, 4], dtype=torch.long)
    bnd_t = torch.zeros(bsz, dtype=torch.float32)
    bnd_valid = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 1.0], dtype=torch.float32)

    tea_r = torch.softmax(torch.randn(bsz, 13), dim=-1).requires_grad_(True)
    tea_q = torch.softmax(torch.randn(bsz, 12), dim=-1).requires_grad_(True)
    has_tea = torch.ones(bsz, dtype=torch.bool)

    outputs = {
        "root_logits": torch.randn(bsz, 13, requires_grad=True),
        "quality_logits": torch.randn(bsz, 12, requires_grad=True),
        "bass_logits": torch.randn(bsz, 13, requires_grad=True),
        "boundary_logits": torch.randn(bsz, requires_grad=True),
    }
    batch = {
        "root": root_t,
        "quality": qual_t,
        "bass": bass_t,
        "boundary": bnd_t,
        "boundary_valid": bnd_valid,
        "teacher_root_probs": tea_r,
        "teacher_qual_probs": tea_q,
        "has_teacher": has_tea,
    }

    res = crit(outputs, batch, lambda_kd=1.0)
    res["loss_kd"].backward()

    # Teacher quality grad: MUST be 0 on power5 (0), slash (1), and -100 (2, 4); non-zero on clean (3, 5)
    assert torch.allclose(tea_q.grad[0], torch.zeros_like(tea_q.grad[0]))
    assert torch.allclose(tea_q.grad[1], torch.zeros_like(tea_q.grad[1]))
    assert torch.allclose(tea_q.grad[2], torch.zeros_like(tea_q.grad[2]))
    assert torch.allclose(tea_q.grad[4], torch.zeros_like(tea_q.grad[4]))
    assert torch.abs(tea_q.grad[3]).sum().item() > 0.0
    assert torch.abs(tea_q.grad[5]).sum().item() > 0.0

    # Teacher root grad: MUST be 0 on -100 (2, 4), non-zero on labeled frames (0, 1, 3, 5)
    assert torch.allclose(tea_r.grad[2], torch.zeros_like(tea_r.grad[2]))
    assert torch.allclose(tea_r.grad[4], torch.zeros_like(tea_r.grad[4]))
    assert torch.abs(tea_r.grad[0]).sum().item() > 0.0
    assert torch.abs(tea_r.grad[3]).sum().item() > 0.0

    # Bass and boundary heads NEVER receive gradients from loss_kd
    assert outputs["bass_logits"].grad is None or torch.allclose(
        outputs["bass_logits"].grad, torch.zeros_like(outputs["bass_logits"])
    )
    assert outputs["boundary_logits"].grad is None or torch.allclose(
        outputs["boundary_logits"].grad, torch.zeros_like(outputs["boundary_logits"])
    )

    # Pure masked batch gives exact zero loss
    outputs_zero = {k: v.detach().clone() for k, v in outputs.items()}
    batch_all_masked = {
        "root": torch.full((bsz,), IGNORE_INDEX, dtype=torch.long),
        "quality": torch.full((bsz,), IGNORE_INDEX, dtype=torch.long),
        "bass": torch.full((bsz,), IGNORE_INDEX, dtype=torch.long),
        "boundary": torch.zeros(bsz, dtype=torch.float32),
        "boundary_valid": torch.zeros(bsz, dtype=torch.float32),
        "teacher_root_probs": tea_r.detach(),
        "teacher_qual_probs": tea_q.detach(),
        "has_teacher": has_tea,
    }
    res_masked = crit(outputs_zero, batch_all_masked, lambda_kd=1.0)
    assert float(res_masked["loss_hard"].item()) == pytest.approx(0.0)
    assert float(res_masked["loss_kd"].item()) == pytest.approx(0.0)
    assert float(res_masked["loss"].item()) == pytest.approx(0.0)


def test_vectorized_getitems_with_teacher_targets_parity(tmp_path: Path) -> None:
    """Verifies `__getitems__` matches `__getitem__` bit-for-bit when Track A soft teacher buffers are attached."""
    mini = create_synthetic_mini_shard(
        tmp_path / "mini_vec",
        window_name="hybrid_asym_vqt",
        num_train_clips=2,
        num_val_clips=1,
        num_test_clips=1,
        num_synth_clips=1,
        num_masked_gt_clips=1,
        frames_per_clip=48,
    )
    ds = FretCraftShardDataset(
        shards_dir=mini["shards_dir"],
        labels_dir=mini["labels_dir"],
        split_manifest=json.loads(mini["manifest_path"].read_text(encoding="utf-8")),
        norm_stats=json.loads(mini["norm_stats_path"].read_text(encoding="utf-8")),
        window_name="hybrid_asym_vqt",
        protocol="P1_LOPO",
        fold_id="fold_00",
        split="train",
        window_len=32,
        lookahead=2,
        frame_stride=1,
        augment=False,
        preload_ram=True,
        synthetic_dry_run=True,
    )
    rng = np.random.default_rng(123)
    assert len(ds.clips) >= 2
    first_rec = ds.clips[0]
    nf = int(first_rec["student_num_frames"])
    pr = rng.dirichlet(np.ones(13), size=nf).astype(np.float16).astype(np.float32)
    pq = rng.dirichlet(np.ones(12), size=nf).astype(np.float16).astype(np.float32)
    ds.register_teacher_targets(str(first_rec["source_id"]), pr, pq)

    idxs = [0, 3, len(ds) // 2, len(ds) - 1]
    single_items = [ds[i] for i in idxs]
    batched = ds.__getitems__(idxs)

    for req_k in ("teacher_root_probs", "teacher_qual_probs", "has_teacher"):
        assert req_k in batched
    assert float(batched["has_teacher"][0].item()) == 1.0
    assert float(batched["has_teacher"][-1].item()) == 0.0
    for key, v0 in single_items[0].items():
        if isinstance(v0, torch.Tensor):
            stacked = torch.stack([it[key] for it in single_items], dim=0)
            if key in ("teacher_root_probs", "teacher_qual_probs"):
                assert torch.allclose(batched[key], stacked, atol=1e-3), f"Mismatch in vectorized __getitems__ for key={key!r}"
            else:
                assert torch.equal(batched[key], stacked), f"Mismatch in vectorized __getitems__ for key={key!r}"


def test_04b4_sanity_gate_halts_and_e2e_synthetic_tracka_kd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verifies (1) 65% sanity gate halts before KD training, and (2) full 11-config 04B4 E2E writes strictly 5 files."""
    cfgs = build_configs_for_mode("04B4_TRACKA_KD_6FOLD_AND_ABLATION")
    assert len(cfgs) == 11
    assert cfgs[0].kd_temperature == pytest.approx(2.0)
    assert cfgs[7].run_id == "kd_temp_t10_fold05" and cfgs[7].kd_temperature == pytest.approx(1.0)
    assert cfgs[8].run_id == "kd_temp_t40_fold05" and cfgs[8].kd_temperature == pytest.approx(4.0)
    for c in cfgs:
        assert c.track == "A"
        assert c.window_name == "hybrid_asym_vqt"
        assert c.window_len == 32
        assert c.lookahead == 2
        assert c.synth_loss_weight == pytest.approx(0.5)
        assert c.quality_class_weights == {"5": 1.35}
        assert c.kd_lambda_start == pytest.approx(0.5)
        assert c.kd_lambda_end == pytest.approx(0.1)
        assert c.kd_on_unlabeled is False
        assert tuple(c.live_lags) == (0, 1, 2, 4, 8)
        assert c.num_workers == 0
        assert c.keep_local_weights is False

    b = _build_synthetic_04b4_bundle(tmp_path / "sim")

    # (1) Sanity Gate Halt test: offline random BTC fallback yields < 65% -> MUST halt before training
    import train.distill.btc_teacher as btc_mod

    orig_loader = btc_mod.load_btc_ismir19_teacher_track_a
    monkeypatch.setattr(
        btc_mod,
        "load_btc_ismir19_teacher_track_a",
        lambda **kw: orig_loader(
            cache_dir=kw.get("cache_dir"),
            device=kw.get("device", "cpu"),
            allow_download=False,
            allow_fallback=True,
        ),
    )

    halt_out = tmp_path / "kaggle_working_halt"
    halt_res = run_04b4_tracka_kd_6fold_and_ablation(
        bundle_dir=b["bundle_dir"],
        shards_dir=b["shards_dir"],
        labels_dir=b["labels_dir"],
        out_dir=halt_out,
        hf_guard_info={"blocked": False, "hf_user": "dryrun", "hf_role": "write"},
        work_root=tmp_path / "work_halt",
        config_overrides={"synthetic_dry_run": False, "enable_hf_backup": False},
        bypass_sanity_gate=False,
    )
    assert halt_res["halted_before_kd_training"] is True
    assert (halt_out / "phase04b4_btc_raw_baseline.json").is_file()
    assert not (halt_out / "phase04b4_tracka_kd_summary.json").exists()
    raw_halt_json = json.loads((halt_out / "phase04b4_btc_raw_baseline.json").read_text(encoding="utf-8"))
    assert raw_halt_json["sanity_gate_passed"] is False
    assert raw_halt_json["halted_before_kd_training"] is True

    # (2) Full E2E synthetic run across all 11 configs (6-fold + P2 + temp ablation)
    out_dir = tmp_path / "kaggle_working_e2e"
    summary = run_04b4_tracka_kd_6fold_and_ablation(
        bundle_dir=b["bundle_dir"],
        shards_dir=b["shards_dir"],
        labels_dir=b["labels_dir"],
        out_dir=out_dir,
        hf_guard_info={"blocked": False, "hf_user": "dryrun", "hf_role": "write"},
        work_root=tmp_path / "work_e2e",
        config_overrides={
            "epochs": 1,
            "warmup_epochs": 1,
            "batch_size": 16,
            "eval_batch_size": 32,
            "max_steps_per_epoch": 1,
            "enable_hf_backup": False,
            "synthetic_dry_run": True,
        },
        bypass_sanity_gate=False,
        force_parallel_subprocesses=True,
    )

    assert len(summary["p1_lopo_6fold"]["mode_b_hsmm"]["per_fold"]) == 6
    assert summary["p2_lpo"]["run_id"] == "p2_lpo_fold_00"
    assert summary["p3_zero_shot"]["p1_6fold_mean_std"]["mode_b_hsmm"]["mean"]["eval_duration_sec"] > 0.0
    assert len(summary["p1_comp_per_track_scores"]["mode_a_raw"]) >= 6
    assert len(summary["p1_comp_per_track_scores"]["mode_b_hsmm"]) >= 6
    for dec_key in ("mode_a_raw", "live_lv0", "live_lv1", "live_lv2", "live_lv4", "live_lv8", "mode_b_hsmm"):
        assert dec_key in summary["p1_lopo_6fold"]

    expected_files = {
        "phase04b4_btc_raw_baseline.json",
        "phase04b4_tracka_kd_summary.json",
        "phase04b4_tracka_kd_p1_table.csv",
        "phase04b4_tracka_kd_epoch_metrics.csv",
        "phase04b4_kd_temp_ablation.csv",
    }
    actual_files = {p.name for p in out_dir.iterdir() if p.is_file()}
    assert actual_files == expected_files
    assert not list(out_dir.rglob("*.safetensors"))
    assert not list(out_dir.rglob("*.pt"))
    assert not list(out_dir.rglob("*.npy"))

    with (out_dir / "phase04b4_kd_temp_ablation.csv").open("r", encoding="utf-8") as f:
        temp_rows = list(csv.DictReader(f))
    temps_present = {float(r["kd_temperature"]) for r in temp_rows}
    assert temps_present == {1.0, 2.0, 4.0}


def test_btc_raw_baseline_handles_overhanging_teacher_frames_and_masked_ref_labels() -> None:
    """Regression test: overhanging teacher frames (>= tot_dur) + `-100` ref frames must not raise ValueError."""
    from train.distill.btc_teacher import evaluate_btc_raw_baseline

    s_fr = 64  # tot_dur = 64 * 1024 / 22050 = 2.97215s
    t_fr = 34  # frames 32 & 33 start at >= tot_dur (center=True overhang!)
    logits = np.full((t_fr, 170), -10.0, dtype=np.float16)
    logits[:32, 1] = 10.0   # C:maj on valid frames
    logits[32, 0] = 10.0    # C:min starting exactly at tot_dur (32*2048 == 64*1024) -> previously crashed mir_eval!
    logits[33, 14] = 10.0   # C#:min beyond tot_dur

    labels = np.zeros((s_fr, 5), dtype=np.int16)
    labels[:, 0] = 0        # C
    labels[:, 1] = 0        # maj
    labels[:, 2] = 0        # bass C
    labels[:, 3] = 0        # C:maj (state 0)
    labels[0, 4] = 1
    # Inject IGNORE_INDEX (-100) masked frames in ref
    labels[10:14, 0] = -100
    labels[10:14, 1] = -100
    labels[10:14, 2] = -100
    labels[10:14, 3] = -100

    sid = "guitarset:00_Overhang_comp"
    shards_index = {
        "total_student_frames": s_fr,
        "clips": [
            {
                "source_id": sid,
                "parent_source_id": sid,
                "corpus": "guitarset",
                "style": "comp",
                "student_frame_offset": 0,
                "student_num_frames": s_fr,
                "teacher_frame_offset": 0,
                "teacher_num_frames": t_fr,
            }
        ],
    }
    split_manifest = {
        "protocols": {
            "P1_LOPO": {"fold_00": {"train": [], "val": [], "test": [sid]}},
            "P2_LPO": {},
            "P3_ZeroShot": {},
        },
        "clips": {sid: {"source_id": sid, "corpus": "guitarset"}},
    }

    res = evaluate_btc_raw_baseline(
        logits_170_fp16=logits,
        shards_index=shards_index,
        labels_array=labels,
        split_manifest=split_manifest,
        sanity_min_majmin=0.65,
    )
    assert res["p1_comp_direct_majmin"] == pytest.approx(1.0)
    assert res["p1_comp_marginalized_majmin"] == pytest.approx(1.0)
    assert res["sanity_gate_passed"] is True


def test_stat_tests_phase045_and_fig4_generation(tmp_path: Path) -> None:
    """Verifies Holm-Bonferroni / Wilcoxon math, `phase045_stat_tests.json`, and `fig4` rendering."""
    from train.eval.generate_paper_figures import generate_fig4
    from train.eval.stat_tests_phase045 import holm_bonferroni_adjust, paired_wilcoxon_summary

    adj = holm_bonferroni_adjust([0.04, 0.005, 0.02])
    assert adj == [0.04, 0.015, 0.04]

    x = np.array([0.70, 0.72, 0.75, 0.78, 0.80, 0.74, 0.76, 0.79], dtype=np.float64)
    y = x + 0.04
    w_res = paired_wilcoxon_summary(x, y)
    assert w_res["wins_cand"] == 8
    assert w_res["losses_cand"] == 0
    assert w_res["delta_mean"] == pytest.approx(0.04)
    assert w_res["p_wilcoxon"] < 0.02
    assert w_res["rank_biserial_r"] == pytest.approx(1.0)

    stat_json = ROOT / "docs" / "paper" / "04_ablation_and_onnx" / "phase045_stat_tests.json"
    assert stat_json.is_file()
    rep = json.loads(stat_json.read_text(encoding="utf-8"))
    for key in (
        "mode_a_raw_vs_mode_b_hsmm_tracka_per_track",
        "trackb_asym_vs_trackb_vqt_per_fold",
        "trackb_vqt_vs_tracka_kd_per_fold",
        "btc_raw_direct_vs_tracka_kd_hsmm_per_track",
    ):
        assert key in rep["comparisons"]
        assert "majmin" in rep["comparisons"][key]["metrics"]

    png_p, pdf_p = generate_fig4(out_dir=tmp_path / "figs")
    assert png_p.is_file() and png_p.stat().st_size > 20_000
    assert pdf_p.is_file() and pdf_p.stat().st_size > 5_000
