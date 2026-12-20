"""Comprehensive unit tests for Pilar 2 (`v1.3-AcousticPro L_a=2` + `v1.3-StudioSym L_a=15`) training & export core."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest
import torch
from safetensors.torch import save_file as safetensors_save_file

from train.data.shard_dataset import (
    AUG_QUAL_IDX,
    IGNORE_INDEX,
    NUM_CQT_BINS,
    FretCraftShardDataset,
    augment_and_normalize_batch_gpu,
    create_synthetic_mini_shard,
    derive_clean_chroma_12,
    sha256_file,
)
from train.distill.pilar2_loss import Pilar2AcousticProLoss
from train.export.export_onnx import (
    audit_onnx_graph,
    build_cdn_bundle_dir,
    export_fp32_onnx,
    load_checkpoint_for_export,
    quantize_onnx_matmul_only_int8,
)
from train.models.fretcraft_net import FretCraftNetTiny, count_parameters
from train.trainer import TrainConfig, save_checkpoint_safetensors, train_single_run

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_EXPORTED_PARAMS = 1_169_643


def _write_extra_pilar2_shard(out_dir: Path, n_clips: int = 2, frames_per_clip: int = 40) -> Path:
    """Creates a tiny cleanroom Pilar 2 binary shard matching `@acoustic-lab`'s canonical `[N, 5]` layout."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(777)
    total = n_clips * frames_per_clip
    feats = rng.uniform(0.0, 1.5, size=(total, NUM_CQT_BINS)).astype("<f2")
    labels = np.zeros((total, 5), dtype="<i2")
    chroma = np.zeros((total, 12), dtype="<f2")

    # Clip 0: C:aug (r=0, q=7), Clip 1: F:sus2 (r=5, q=8)
    clip_specs = [(0, 7, 0), (5, 8, 5)]
    clips: list[dict[str, Any]] = []
    for ci in range(n_clips):
        r, q, b = clip_specs[ci % len(clip_specs)]
        off = ci * frames_per_clip
        labels[off : off + frames_per_clip, 0] = r
        labels[off : off + frames_per_clip, 1] = q
        labels[off : off + frames_per_clip, 2] = b
        labels[off : off + frames_per_clip, 3] = r * 11 + q
        labels[off, 4] = 1
        c_arr, _ = derive_clean_chroma_12(
            np.full(frames_per_clip, r, dtype=np.int64),
            np.full(frames_per_clip, q, dtype=np.int64),
        )
        chroma[off : off + frames_per_clip] = c_arr
        clips.append(
            {
                "clip_id": f"pilar2_extra_{ci:03d}",
                "source_id": f"pilar2_extra_{ci:03d}",
                "parent_source_id": f"pilar2_extra_{ci:03d}",
                "corpus": "pilar2_acousticpro",
                "start_frame": off,
                "student_frame_offset": off,
                "num_frames": frames_per_clip,
                "student_num_frames": frames_per_clip,
                "quality_tag": "aug" if q == 7 else "sus2",
                "has_bleed": False,
                "is_multistem": False,
            }
        )

    (out_dir / "features_fp16.bin").write_bytes(feats.tobytes())
    (out_dir / "labels_i16.bin").write_bytes(labels.tobytes())
    (out_dir / "aux_chroma_fp16.bin").write_bytes(chroma.tobytes())
    man = {
        "name": "pilar2_tiny_test",
        "seed": 777,
        "total_frames": total,
        "num_clips": n_clips,
        "features_file": "features_fp16.bin",
        "labels_file": "labels_i16.bin",
        "aux_chroma_file": "aux_chroma_fp16.bin",
        "clips": clips,
    }
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
    return out_dir


def _inject_guitarset_aug_frames(shard_info: dict[str, Any]) -> int:
    """Marks the first 12 frames of the first GuitarSet train clip as `aug` (q=7) on disk before dataset load."""
    shards_dir = Path(shard_info["shards_dir"])
    manifest = json.loads(Path(shard_info["manifest_path"]).read_text(encoding="utf-8"))
    train_parents = set(manifest["protocols"]["P1_LOPO"]["fold_00"]["train"])
    idx = json.loads((shards_dir / "shards_index.json").read_text(encoding="utf-8"))
    lbl_path = shards_dir / idx["labels_file"]
    tot = int(idx["total_student_frames"])
    lbl = np.frombuffer(lbl_path.read_bytes(), dtype="<i2").reshape(tot, 5).copy()

    injected = 0
    for rec in idx["clips"]:
        if rec["corpus"] == "guitarset" and rec.get("parent_source_id", rec["source_id"]) in train_parents:
            off = int(rec["student_frame_offset"])
            n = min(12, int(rec["student_num_frames"]))
            lbl[off : off + n, 0] = 2  # D root
            lbl[off : off + n, 1] = AUG_QUAL_IDX  # aug
            lbl[off : off + n, 2] = 2  # D bass
            lbl[off : off + n, 3] = 2 * 11 + AUG_QUAL_IDX
            injected += n
            break
    assert injected == 12
    lbl_path.write_bytes(lbl.tobytes())
    return injected


# ---------------------------------------------------------------------------
# 1. FretCraftNetTiny aux_chroma_head + strict export stripping + ONNX parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lookahead", [2, 15])
def test_aux_chroma_model_strip_and_onnx_export_parity(tmp_path: Path, lookahead: int) -> None:
    torch.manual_seed(123 + lookahead)
    base_model = FretCraftNetTiny(lookahead=lookahead, use_aux_chroma=False)
    assert count_parameters(base_model) == EXPECTED_EXPORTED_PARAMS

    train_model = FretCraftNetTiny(lookahead=lookahead, use_aux_chroma=True)
    assert train_model.aux_chroma_head is not None
    assert count_parameters(train_model) == EXPECTED_EXPORTED_PARAMS + (128 * 12 + 12)

    x = torch.randn(3, 32, 144, dtype=torch.float32)
    out_train = train_model(x, lookahead=lookahead, apply_temperature=False)
    assert "chroma_logits" in out_train
    assert out_train["chroma_logits"].shape == (3, 12)

    # forward_export must return strictly 4 outputs and ignore aux_chroma_head
    r_exp, q_exp, b_exp, p_exp = train_model.forward_export(x)
    assert r_exp.shape == (3, 13)
    assert q_exp.shape == (3, 12)
    assert b_exp.shape == (3, 13)
    assert p_exp.shape == (3,)

    # Save checkpoint WITH aux_chroma_head.* and verify load_checkpoint_for_export strips it cleanly
    ckpt_dir = tmp_path / f"ckpt_la{lookahead}"
    save_checkpoint_safetensors(train_model, {"lookahead": lookahead}, ckpt_dir, ckpt_name="best_ckpt.safetensors")
    loaded, _ = load_checkpoint_for_export(ckpt_dir / "best_ckpt.safetensors", lookahead=lookahead)
    assert loaded.aux_chroma_head is None
    assert count_parameters(loaded) == EXPECTED_EXPORTED_PARAMS

    # Unexpected non-aux key must STILL fail strict=True!
    bad_ckpt = ckpt_dir / "bad_ckpt.safetensors"
    bad_state = {k: v.detach().cpu().contiguous() for k, v in train_model.state_dict().items()}
    bad_state["rogue_unexpected_head.weight"] = torch.zeros(4, 4)
    safetensors_save_file(bad_state, str(bad_ckpt))
    with pytest.raises(RuntimeError):
        load_checkpoint_for_export(bad_ckpt, lookahead=lookahead)

    # Export real FP32 + MatMul-only INT8 ONNX & verify ORT parity + manifest lookahead
    onnx_fp32 = export_fp32_onnx(loaded, tmp_path / f"m_la{lookahead}_fp32.onnx", window_len=32, opset=17)
    onnx_int8 = quantize_onnx_matmul_only_int8(onnx_fp32, tmp_path / f"m_la{lookahead}_int8.onnx")
    aud = audit_onnx_graph(onnx_int8)
    assert aud["wasm_compatible"] is True
    assert aud["size_mb"] < 3.0

    sess = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"cqt_window": x.numpy()})
    with torch.no_grad():
        pt_out = loaded.forward_export(x)
    for o_np, p_t in zip(ort_out, pt_out):
        np.testing.assert_allclose(o_np, p_t.numpy(), atol=1e-4, rtol=1e-4)

    # Verify build_cdn_bundle_dir emits dynamic lookahead & symmetric metadata
    cdn_dir = tmp_path / f"cdn_la{lookahead}"
    manifest = build_cdn_bundle_dir(
        cdn_dir=cdn_dir,
        track="B",
        repo_id="Jamaludinnnnm/fretcraft-onnx",
        source_ckpt_prefix=f"phase07_pilar2_v13/test_la{lookahead}",
        onnx_paths={"fp32": onnx_fp32, "int8": onnx_int8},
        chord_vocab_path=ROOT / "shared" / "chord_vocab.json",
        norm_stats_p2_hybrid_vqt={"mean": [0.0] * 144, "std": [1.0] * 144},
        priors_p2={"num_states": 133, "d_max": 64, "p_tail": 0.92, "log_init": [0.0], "log_trans": [0.0], "log_dur": [0.0]},
        calibrated_temps={"root": 1.0, "quality": 1.0, "bass": 1.0, "boundary": 1.0},
        parity_report={"parity_vs_pytorch": {}, "variants": {}},
        lookahead=lookahead,
        model_variant="v1.3-StudioSym" if lookahead == 15 else "v1.3-AcousticPro",
    )
    assert manifest["dsp_contract"]["lookahead"] == lookahead
    assert manifest["dsp_contract"]["target_frame_index"] == 32 - 1 - lookahead
    assert manifest["dsp_contract"]["offline_symmetric"] is (lookahead >= 8)


# ---------------------------------------------------------------------------
# 2. Pilar2AcousticProLoss: FP32, PCS Equivalence, Menon tau, Masking
# ---------------------------------------------------------------------------


def test_pilar2_loss_pcs_invariance_menon_and_guitarset_masking() -> None:
    torch.manual_seed(99)
    priors = np.array([0.40, 0.25, 0.08, 0.06, 0.06, 0.02, 0.02, 0.01, 0.02, 0.02, 0.03, 0.03], dtype=np.float32)
    crit = Pilar2AcousticProLoss(quality_priors=priors, logit_adjust_tau=1.0, aux_chroma_weight=0.25)
    crit_no_la = Pilar2AcousticProLoss(quality_priors=priors, logit_adjust_tau=0.0, aux_chroma_weight=0.25)

    # Random logits in FP16 to verify strict FP32 internal casting
    r_log = torch.randn(1, 13, dtype=torch.float16)
    q_log = torch.randn(1, 12, dtype=torch.float16)
    b_log = torch.randn(1, 13, dtype=torch.float16)
    d_log = torch.randn(1, dtype=torch.float16)
    c_log = torch.randn(1, 12, dtype=torch.float16)
    outs = {"root_logits": r_log, "quality_logits": q_log, "bass_logits": b_log, "boundary_logits": d_log, "chroma_logits": c_log}

    def _batch(r: int, q: int, b: int = 0) -> dict[str, torch.Tensor]:
        c_arr, cv = derive_clean_chroma_12(np.array([r]), np.array([q]))
        return {
            "root": torch.tensor([r], dtype=torch.long),
            "quality": torch.tensor([q], dtype=torch.long),
            "bass": torch.tensor([b], dtype=torch.long),
            "boundary": torch.tensor([0.0], dtype=torch.float32),
            "boundary_valid": torch.tensor([1.0 if r != IGNORE_INDEX else 0.0], dtype=torch.float32),
            "sample_weight": torch.tensor([1.0], dtype=torch.float32),
            "aux_chroma": torch.from_numpy(c_arr.astype(np.float32)),
            "aux_chroma_valid": torch.tensor([1.0 if cv[0] else 0.0], dtype=torch.float32),
        }

    # (a) PCS Equivalence: C:aug == E:aug == G#:aug
    crit.train()
    l_c_aug = crit(outs, _batch(0, 7, 0))["loss_pcs"].item()
    l_e_aug = crit(outs, _batch(4, 7, 0))["loss_pcs"].item()
    l_gs_aug = crit(outs, _batch(8, 7, 0))["loss_pcs"].item()
    assert np.isfinite(l_c_aug)
    assert abs(l_c_aug - l_e_aug) < 1e-5
    assert abs(l_c_aug - l_gs_aug) < 1e-5

    # (b) PCS Equivalence: Csus4 (r=0,q=9) == Fsus2 (r=5,q=8), and Dsus2 (r=2,q=8) == Asus4 (r=9,q=9)
    l_csus4 = crit(outs, _batch(0, 9, 0))["loss_pcs"].item()
    l_fsus2 = crit(outs, _batch(5, 8, 0))["loss_pcs"].item()
    assert abs(l_csus4 - l_fsus2) < 1e-5

    l_dsus2 = crit(outs, _batch(2, 8, 0))["loss_pcs"].item()
    l_asus4 = crit(outs, _batch(9, 9, 0))["loss_pcs"].item()
    assert abs(l_dsus2 - l_asus4) < 1e-5

    # (b2) Sus2/Sus4 tie-breaker (`sus_strict_weight=0.15`): `loss_chord` distinguishes Csus4 vs Fsus2
    # while `aug` remains 100% pure PCS-invariant!
    crit_sus = Pilar2AcousticProLoss(quality_priors=priors, logit_adjust_tau=0.0, sus_strict_weight=0.15)
    outs_csus4 = {
        "root_logits": torch.tensor([[6.0] + [-3.0] * 12], dtype=torch.float32),  # strong C
        "quality_logits": torch.tensor([[-3.0] * 9 + [6.0, -3.0, -3.0]], dtype=torch.float32),  # strong sus4
        "bass_logits": torch.zeros(1, 13, dtype=torch.float32),
        "boundary_logits": torch.zeros(1, dtype=torch.float32),
        "chroma_logits": torch.zeros(1, 12, dtype=torch.float32),
    }
    lc_true_csus4 = crit_sus(outs_csus4, _batch(0, 9, 0))["loss_chord"].item()
    lc_flip_fsus2 = crit_sus(outs_csus4, _batch(5, 8, 0))["loss_chord"].item()
    assert lc_true_csus4 < lc_flip_fsus2 - 1.0  # strict 0.15 tie-breaker rewards true Csus4 over Fsus2
    crit_pure_pcs = Pilar2AcousticProLoss(quality_priors=priors, logit_adjust_tau=0.0, sus_strict_weight=0.0)
    assert abs(
        crit_pure_pcs(outs_csus4, _batch(0, 9, 0))["loss_chord"].item()
        - crit_pure_pcs(outs_csus4, _batch(5, 8, 0))["loss_chord"].item()
    ) < 1e-5
    # Aug stays pure PCS even with sus_strict_weight=0.15
    assert abs(
        crit_sus(outs_csus4, _batch(0, 7, 0))["loss_chord"].item()
        - crit_sus(outs_csus4, _batch(4, 7, 0))["loss_chord"].item()
    ) < 1e-5

    # (c) Menon Logit Adjustment: active ONLY in .train(), disabled in .eval()
    crit.train()
    train_dim = crit(outs, _batch(0, 6, 0))["loss_qual"].item()
    no_la_dim = crit_no_la(outs, _batch(0, 6, 0))["loss_qual"].item()
    assert abs(train_dim - no_la_dim) > 1e-2  # rare dim class adjusted in train

    crit.eval()
    eval_dim = crit(outs, _batch(0, 6, 0))["loss_qual"].item()
    assert abs(eval_dim - no_la_dim) < 1e-6  # exact 0 prior adjustment in eval!

    # (d) GuitarSet aug masked frame (root=2, qual=-100, bass=2): root & bass get grad, qual & chroma get 0 grad
    crit.train()
    rl = torch.randn(2, 13, requires_grad=True)
    ql = torch.randn(2, 12, requires_grad=True)
    bl = torch.randn(2, 13, requires_grad=True)
    dl = torch.randn(2, requires_grad=True)
    cl = torch.randn(2, 12, requires_grad=True)
    b_mask = {
        "root": torch.tensor([2, 5], dtype=torch.long),
        "quality": torch.tensor([IGNORE_INDEX, IGNORE_INDEX], dtype=torch.long),
        "bass": torch.tensor([2, 5], dtype=torch.long),
        "boundary": torch.tensor([0.0, 1.0], dtype=torch.float32),
        "boundary_valid": torch.tensor([1.0, 1.0], dtype=torch.float32),
        "sample_weight": torch.tensor([1.0, 1.0], dtype=torch.float32),
        "aux_chroma": torch.zeros(2, 12, dtype=torch.float32),
        "aux_chroma_valid": torch.tensor([0.0, 0.0], dtype=torch.float32),
    }
    res_m = crit({"root_logits": rl, "quality_logits": ql, "bass_logits": bl, "boundary_logits": dl, "chroma_logits": cl}, b_mask)
    assert torch.isfinite(res_m["loss"])
    res_m["loss"].backward()
    assert float(rl.grad.abs().sum()) > 0.0
    assert float(bl.grad.abs().sum()) > 0.0
    assert float(ql.grad.abs().sum()) == 0.0
    assert float(cl.grad.abs().sum()) == 0.0

    # (e) Fully masked batch (-100 everywhere) produces finite 0.0 loss and 0.0 grads
    rl2 = torch.randn(2, 13, requires_grad=True)
    ql2 = torch.randn(2, 12, requires_grad=True)
    bl2 = torch.randn(2, 13, requires_grad=True)
    dl2 = torch.randn(2, requires_grad=True)
    cl2 = torch.randn(2, 12, requires_grad=True)
    b_all_ign = {
        "root": torch.tensor([IGNORE_INDEX, IGNORE_INDEX], dtype=torch.long),
        "quality": torch.tensor([IGNORE_INDEX, IGNORE_INDEX], dtype=torch.long),
        "bass": torch.tensor([IGNORE_INDEX, IGNORE_INDEX], dtype=torch.long),
        "boundary": torch.tensor([0.0, 0.0], dtype=torch.float32),
        "boundary_valid": torch.tensor([0.0, 0.0], dtype=torch.float32),
        "sample_weight": torch.tensor([1.0, 1.0], dtype=torch.float32),
        "aux_chroma": torch.zeros(2, 12, dtype=torch.float32),
        "aux_chroma_valid": torch.tensor([0.0, 0.0], dtype=torch.float32),
    }
    res_ign = crit({"root_logits": rl2, "quality_logits": ql2, "bass_logits": bl2, "boundary_logits": dl2, "chroma_logits": cl2}, b_all_ign)
    assert float(res_ign["loss"].item()) == 0.0
    res_ign["loss"].backward()
    assert torch.isfinite(rl2.grad).all() and float(rl2.grad.abs().sum()) == 0.0


def test_pilar2_loss_and_trainconfig_v13_defaults() -> None:
    crit = Pilar2AcousticProLoss()
    assert abs(crit.sus_strict_weight - 1.0) < 1e-6
    assert abs(crit.logit_adjust_tau - 0.0) < 1e-6
    assert abs(crit.bass_weight - 0.7) < 1e-6
    assert abs(crit.boundary_weight - 0.35) < 1e-6
    assert abs(crit.aux_chroma_weight - 0.25) < 1e-6

    cfg = TrainConfig()
    assert abs(cfg.logit_adjust_tau - 0.0) < 1e-6
    assert abs(cfg.sus_strict_weight - 1.0) < 1e-6
    # Base TrainConfig keeps Pilar 2 optional flags off so legacy Stage 04B configs stay unaffected
    assert cfg.mask_guitarset_aug_quality is False


@pytest.mark.parametrize("sus_strict_weight", [0.0, 0.15, 1.0])
@pytest.mark.parametrize("logit_adjust_tau", [0.0, 1.0])
def test_pilar2_loss_sus_strict_and_tau_grid(sus_strict_weight: float, logit_adjust_tau: float) -> None:
    import torch.nn.functional as F

    torch.manual_seed(2026)
    priors = np.array([0.40, 0.25, 0.08, 0.06, 0.06, 0.02, 0.02, 0.01, 0.02, 0.02, 0.03, 0.03], dtype=np.float32)
    crit = Pilar2AcousticProLoss(
        quality_priors=priors,
        logit_adjust_tau=logit_adjust_tau,
        sus_strict_weight=sus_strict_weight,
        aux_chroma_weight=0.25,
    )

    # Mixed batch covering maj, sus2, sus4, aug, N, and GuitarSet masked aug (quality=-100)
    roots_np = np.array([0, 5, 0, 0, 12, 2], dtype=np.int64)
    quals_np = np.array([0, 8, 9, 7, 11, IGNORE_INDEX], dtype=np.int64)
    basses_np = np.array([0, 5, 0, 0, 12, 2], dtype=np.int64)
    c_arr, cv = derive_clean_chroma_12(roots_np, np.where(quals_np == IGNORE_INDEX, 0, quals_np))
    cv = cv & (quals_np != IGNORE_INDEX)
    batch_mixed = {
        "root": torch.from_numpy(roots_np),
        "quality": torch.from_numpy(quals_np),
        "bass": torch.from_numpy(basses_np),
        "boundary": torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32),
        "boundary_valid": torch.ones(6, dtype=torch.float32),
        "sample_weight": torch.tensor([1.0, 0.65, 0.65, 0.65, 0.65, 1.0], dtype=torch.float32),
        "aux_chroma": torch.from_numpy(c_arr.astype(np.float32)),
        "aux_chroma_valid": torch.from_numpy(cv.astype(np.float32)),
    }

    for is_train in (True, False):
        crit.train(is_train)
        outs_m = {
            "root_logits": torch.randn(6, 13, requires_grad=is_train),
            "quality_logits": torch.randn(6, 12, requires_grad=is_train),
            "bass_logits": torch.randn(6, 13, requires_grad=is_train),
            "boundary_logits": torch.randn(6, requires_grad=is_train),
            "chroma_logits": torch.randn(6, 12, requires_grad=is_train),
        }
        res = crit(outs_m, batch_mixed)
        for k, v in res.items():
            assert torch.isfinite(v), f"Non-finite {k} for sus={sus_strict_weight}, tau={logit_adjust_tau}, train={is_train}"
        if is_train:
            res["loss"].backward()
            for name, t in outs_m.items():
                assert t.grad is not None and torch.isfinite(t.grad).all(), f"Non-finite grad on {name}"

    # Single-sample exactness checks on Csus4 (0,9) vs Fsus2 (5,8) and C:aug (0,7) vs E:aug (4,7)
    crit.eval()
    r_log = torch.tensor([[5.5] + [-2.0] * 12], dtype=torch.float32)  # strong C
    q_log = torch.tensor([[-2.0] * 9 + [5.5, -2.0, -2.0]], dtype=torch.float32)  # strong sus4
    outs_1 = {
        "root_logits": r_log,
        "quality_logits": q_log,
        "bass_logits": torch.zeros(1, 13),
        "boundary_logits": torch.zeros(1),
        "chroma_logits": torch.zeros(1, 12),
    }

    def _one(r: int, q: int) -> dict[str, torch.Tensor]:
        ca, _ = derive_clean_chroma_12(np.array([r]), np.array([q]))
        return {
            "root": torch.tensor([r], dtype=torch.long),
            "quality": torch.tensor([q], dtype=torch.long),
            "bass": torch.tensor([r], dtype=torch.long),
            "boundary": torch.tensor([0.0]),
            "boundary_valid": torch.tensor([1.0]),
            "sample_weight": torch.tensor([1.0]),
            "aux_chroma": torch.from_numpy(ca.astype(np.float32)),
            "aux_chroma_valid": torch.tensor([1.0]),
        }

    res_csus4 = crit(outs_1, _one(0, 9))
    res_fsus2 = crit(outs_1, _one(5, 8))
    # Diagnostic loss_pcs ALWAYS stays PCS-invariant between Csus4 and Fsus2
    assert abs(res_csus4["loss_pcs"].item() - res_fsus2["loss_pcs"].item()) < 1e-5

    expected_strict_csus4 = (
        F.cross_entropy(r_log, torch.tensor([0])) + F.cross_entropy(q_log, torch.tensor([9]))
    ).item()
    expected_strict_fsus2 = (
        F.cross_entropy(r_log, torch.tensor([5])) + F.cross_entropy(q_log, torch.tensor([8]))
    ).item()

    if sus_strict_weight >= 1.0:
        assert abs(res_csus4["loss_chord"].item() - expected_strict_csus4) < 1e-5
        assert abs(res_fsus2["loss_chord"].item() - expected_strict_fsus2) < 1e-5
        assert res_csus4["loss_chord"].item() < res_fsus2["loss_chord"].item() - 10.0
    elif sus_strict_weight == 0.0:
        assert abs(res_csus4["loss_chord"].item() - res_csus4["loss_pcs"].item()) < 1e-5
        assert abs(res_csus4["loss_chord"].item() - res_fsus2["loss_chord"].item()) < 1e-5
    else:
        exp_blend = (1.0 - sus_strict_weight) * res_fsus2["loss_pcs"].item() + sus_strict_weight * expected_strict_fsus2
        assert abs(res_fsus2["loss_chord"].item() - exp_blend) < 1e-5

    # Aug ALWAYS remains 100% pure 3-fold PCS regardless of sus_strict_weight
    l_aug_c = crit(outs_1, _one(0, 7))["loss_chord"].item()
    l_aug_e = crit(outs_1, _one(4, 7))["loss_chord"].item()
    l_aug_gs = crit(outs_1, _one(8, 7))["loss_chord"].item()
    assert abs(l_aug_c - l_aug_e) < 1e-5
    assert abs(l_aug_c - l_aug_gs) < 1e-5


@pytest.mark.parametrize(
    "priors,prior_floor",
    [
        ([0.0] * 12, 0.0),
        ([1.0] + [0.0] * 11, 0.0),
        ([float("nan")] * 12, 0.0),
        ([-1.0] * 12, 0.0),
    ],
)
def test_pilar2_loss_degenerate_quality_priors_and_zero_floor_finite(
    priors: list[float], prior_floor: float
) -> None:
    """Gate-2 regression: degenerate priors & prior_floor=0.0 must never produce NaN/Inf log_pi_q or grads."""
    torch.manual_seed(314)
    crit = Pilar2AcousticProLoss(
        quality_priors=priors,
        logit_adjust_tau=1.0,
        prior_floor=prior_floor,
        aux_chroma_weight=0.25,
    )
    assert crit.log_pi_q is not None
    assert torch.isfinite(crit.log_pi_q).all(), f"Non-finite log_pi_q: {crit.log_pi_q}"

    crit.train()
    outs = {
        "root_logits": torch.randn(4, 13, requires_grad=True),
        "quality_logits": torch.randn(4, 12, requires_grad=True),
        "bass_logits": torch.randn(4, 13, requires_grad=True),
        "boundary_logits": torch.randn(4, requires_grad=True),
        "chroma_logits": torch.randn(4, 12, requires_grad=True),
    }
    roots = np.array([0, 4, 7, 12], dtype=np.int64)
    quals = np.array([0, 7, 9, 11], dtype=np.int64)
    c_arr, cv = derive_clean_chroma_12(roots, quals)
    batch = {
        "root": torch.from_numpy(roots),
        "quality": torch.from_numpy(quals),
        "bass": torch.from_numpy(roots),
        "boundary": torch.tensor([0.0, 1.0, 0.0, 1.0], dtype=torch.float32),
        "boundary_valid": torch.ones(4, dtype=torch.float32),
        "sample_weight": torch.ones(4, dtype=torch.float32),
        "aux_chroma": torch.from_numpy(c_arr.astype(np.float32)),
        "aux_chroma_valid": torch.from_numpy(cv.astype(np.float32)),
    }
    res = crit(outs, batch)
    for k, v in res.items():
        assert torch.isfinite(v), f"Non-finite {k}={v} for priors={priors}, floor={prior_floor}"
    res["loss"].backward()
    for name, t in outs.items():
        assert t.grad is not None and torch.isfinite(t.grad).all(), f"Non-finite grad on {name}"


# ---------------------------------------------------------------------------
# 3. Shard Dataset: L_a=15, RAM-only aug masking, extra train shards, chroma roll
# ---------------------------------------------------------------------------


def test_shard_dataset_pilar2_isolation_masking_la15_and_chroma_roll(tmp_path: Path) -> None:
    mini = create_synthetic_mini_shard(tmp_path / "mini_02b", frames_per_clip=48, window_name="hybrid_asym_vqt")
    _inject_guitarset_aug_frames(mini)
    lbl_file = Path(mini["shards_dir"]) / "labels_i16.bin"
    sha_before = sha256_file(lbl_file)

    extra_dir = _write_extra_pilar2_shard(tmp_path / "pilar2_part_a", n_clips=2, frames_per_clip=40)
    manifest = json.loads(Path(mini["manifest_path"]).read_text(encoding="utf-8"))
    norm_stats = json.loads(Path(mini["norm_stats_path"]).read_text(encoding="utf-8"))

    train_ds = FretCraftShardDataset(
        shards_dir=mini["shards_dir"],
        labels_dir=mini["shards_dir"],
        split_manifest=manifest,
        norm_stats=norm_stats,
        window_name="hybrid_asym_vqt",
        protocol="P1_LOPO",
        fold_id="fold_00",
        split="train",
        window_len=32,
        lookahead=15,
        include_synth=True,
        include_guitar_techs_masked=True,
        synth_loss_weight=0.5,
        augment=False,
        apply_norm=False,
        synthetic_dry_run=True,
        mask_guitarset_aug_quality=True,
        extra_train_shard_dirs=[extra_dir],
        pilar2_loss_weight=0.65,
    )
    # Disk labels_i16.bin MUST be 100% untouched
    assert sha256_file(lbl_file) == sha_before
    assert train_ds.target_local_idx == 16  # 32 - 1 - 15
    assert train_ds.guitarset_aug_masked_frames == 12
    assert train_ds.extra_train_frames == 80

    # Check BOTH __getitem__ and vectorized __getitems__ on GuitarSet masked aug frames (first 12 samples)
    item0 = train_ds[0]
    assert int(item0["root"].item()) == 2
    assert int(item0["quality"].item()) == IGNORE_INDEX
    assert float(item0["aux_chroma_valid"].item()) == 0.0

    vec_batch = train_ds.__getitems__([0, 1, len(train_ds) - 80, len(train_ds) - 1])
    assert int(vec_batch["quality"][0].item()) == IGNORE_INDEX
    assert float(vec_batch["aux_chroma_valid"][0].item()) == 0.0
    # Extra Pilar 2 C:aug clip is NOT masked and carries pilar2_loss_weight=0.65
    assert int(vec_batch["root"][2].item()) == 0
    assert int(vec_batch["quality"][2].item()) == AUG_QUAL_IDX
    assert float(vec_batch["aux_chroma_valid"][2].item()) == 1.0
    assert abs(float(vec_batch["sample_weight"][2].item()) - 0.65) < 1e-5
    # Verify exact C:aug chroma [C=0, E=4, G#=8]
    expected_c_aug = np.zeros(12, dtype=np.float32)
    expected_c_aug[[0, 4, 8]] = 1.0
    np.testing.assert_allclose(vec_batch["aux_chroma"][2].numpy(), expected_c_aug, atol=1e-4)

    # Verify L_a=15 window places target frame at local index 16
    target_feat_expected = np.asarray(
        train_ds.features[train_ds._sample_clip_offsets[20] + train_ds._sample_local_frames[20]], dtype=np.float32
    )
    np.testing.assert_allclose(train_ds[20]["x"][16].numpy(), target_feat_expected, atol=1e-4)

    # Verify val split sharing buffers NEVER leaks extra shards or masking
    shared_buf = train_ds.export_shared_buffers()
    val_ds = FretCraftShardDataset(
        shards_dir=mini["shards_dir"],
        labels_dir=mini["shards_dir"],
        split_manifest=manifest,
        norm_stats=norm_stats,
        window_name="hybrid_asym_vqt",
        protocol="P1_LOPO",
        fold_id="fold_00",
        split="val",
        window_len=32,
        lookahead=15,
        include_synth=False,
        augment=False,
        synthetic_dry_run=True,
        shared_buffers=shared_buf,
        extra_train_shard_dirs=[extra_dir],  # must be strictly ignored on val!
        mask_guitarset_aug_quality=True,     # must be strictly ignored on val!
    )
    assert val_ds.extra_train_frames == 0
    assert val_ds.guitarset_aug_masked_frames == 0
    assert all(not c.get("_is_pilar2_extra", False) for c in val_ds.clips)

    # Verify train quality priors sum to 1.0, strictly > 0, no NaN
    q_priors = train_ds.compute_train_quality_priors(prior_floor=1e-5, weighted=True)
    assert q_priors.shape == (12,)
    assert abs(float(q_priors.sum()) - 1.0) < 1e-5
    assert bool((q_priors >= 1e-5).all())

    # Verify GPU batch augmentation rotates aux_chroma cyclically in exact lockstep with root!
    g_batch = train_ds.__getitems__([len(train_ds) - 80, len(train_ds) - 79, len(train_ds) - 1])
    mean_t = torch.from_numpy(train_ds.norm_mean)
    std_t = torch.from_numpy(train_ds.norm_std)
    gen = torch.Generator().manual_seed(2026)
    aug_out = augment_and_normalize_batch_gpu(g_batch, mean_t, std_t, augment=True, seed_generator=gen)
    for bi in range(3):
        r_new = int(aug_out["root"][bi].item())
        q_new = int(aug_out["quality"][bi].item())
        exp_c, _ = derive_clean_chroma_12(np.array([r_new]), np.array([q_new]))
        np.testing.assert_allclose(aug_out["aux_chroma"][bi].numpy(), exp_c[0].astype(np.float32), atol=1e-4)


# ---------------------------------------------------------------------------
# 4. Trainer Pilar 2 end-to-end mini-run + NaN skip guard
# ---------------------------------------------------------------------------


def test_trainer_pilar2_end_to_end_and_nan_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mini = create_synthetic_mini_shard(tmp_path / "mini_tr", frames_per_clip=48, window_name="hybrid_asym_vqt")
    _inject_guitarset_aug_frames(mini)
    extra_dir = _write_extra_pilar2_shard(tmp_path / "pilar2_ex", n_clips=2, frames_per_clip=36)

    out_ok = tmp_path / "out_ok"
    cfg = TrainConfig(
        run_id="pilar2_unit_sym_la15",
        track="B",
        window_name="hybrid_asym_vqt",
        window_len=32,
        lookahead=15,
        protocol="P1_LOPO",
        fold_id="fold_00",
        epochs=1,
        warmup_epochs=1,
        batch_size=16,
        eval_batch_size=32,
        max_steps_per_epoch=2,
        gpu_augment=True,
        keep_local_weights=False,
        synthetic_dry_run=True,
        use_aux_chroma=True,
        use_pilar2_loss=True,
        logit_adjust_tau=1.0,
        mask_guitarset_aug_quality=True,
        extra_train_shard_dirs=(str(extra_dir),),
        pilar2_loss_weight=0.65,
        aux_chroma_weight=0.25,
    )
    rep = train_single_run(
        cfg=cfg,
        shards_dir=Path(mini["shards_dir"]),
        labels_dir=Path(mini["shards_dir"]),
        manifest_path=Path(mini["manifest_path"]),
        norm_stats_path=Path(mini["norm_stats_path"]),
        out_dir=out_ok,
    )
    assert rep["exported_param_count"] == EXPECTED_EXPORTED_PARAMS
    assert rep["use_aux_chroma"] is True
    assert rep["use_pilar2_loss"] is True
    assert rep["non_finite_steps"] == 0
    assert rep["pilar2_config"]["guitarset_aug_masked_frames"] == 12
    assert rep["pilar2_config"]["extra_train_frames"] == 72
    assert len(rep["pilar2_config"]["train_quality_priors"]) == 12
    assert not list(out_ok.rglob("*.safetensors"))  # keep_local_weights=False enforced

    # Test NaN skip guard: inject NaN loss on step 0 and confirm clean skip without weight corruption
    orig_fwd = Pilar2AcousticProLoss.forward
    calls = {"n": 0}

    def _nan_once(self: Pilar2AcousticProLoss, outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], lambda_kd: float = 0.0) -> dict[str, torch.Tensor]:
        res = orig_fwd(self, outputs, batch, lambda_kd=lambda_kd)
        if self.training and calls["n"] == 0:
            calls["n"] += 1
            res = dict(res)
            res["loss"] = res["loss"] * float("nan")
            return res
        calls["n"] += 1
        return res

    monkeypatch.setattr(Pilar2AcousticProLoss, "forward", _nan_once)
    out_nan = tmp_path / "out_nan"
    cfg_nan = TrainConfig(
        run_id="pilar2_unit_nan_guard",
        track="B",
        window_name="hybrid_asym_vqt",
        window_len=32,
        lookahead=2,
        protocol="P1_LOPO",
        fold_id="fold_00",
        epochs=1,
        warmup_epochs=1,
        batch_size=16,
        eval_batch_size=32,
        max_steps_per_epoch=2,
        gpu_augment=True,
        keep_local_weights=True,
        synthetic_dry_run=True,
        use_aux_chroma=True,
        use_pilar2_loss=True,
        mask_guitarset_aug_quality=True,
    )
    rep_nan = train_single_run(
        cfg=cfg_nan,
        shards_dir=Path(mini["shards_dir"]),
        labels_dir=Path(mini["shards_dir"]),
        manifest_path=Path(mini["manifest_path"]),
        norm_stats_path=Path(mini["norm_stats_path"]),
        out_dir=out_nan,
    )
    assert rep_nan["non_finite_steps"] == 1
    assert np.isfinite(rep_nan["best_score"])
    # Verify saved checkpoint weights remain 100% finite
    loaded_m, _ = load_checkpoint_for_export(out_nan / "last_ckpt.safetensors", lookahead=2)
    for p in loaded_m.parameters():
        assert torch.isfinite(p).all()
