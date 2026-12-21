"""Stage 05 ONNX Opset 17 exporter, MatMul-only INT8 quantizer, real-data parity check, and HF Public CDN bundler.

Enforces strict Dual-Track license separation:
- Track B (Cleanroom Production, MIT weights, free of BTC-ISMIR19): `Jamaludinnnnm/fretcraft-onnx`
- Track A (Research / Non-Commercial Demo, CC BY-NC-SA 4.0): `Jamaludinnnnm/fretcraft-onnx-track-a-research`
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.data.shard_dataset import slice_causal_window
from train.eval.decoder_priors import build_hsmm_from_priors
from train.models.fretcraft_net import (
    FretCraftNetTiny,
    combine_factored_log_probs_133,
)

# Cloudflare Pages artifact size cap (strictly < 25 MiB) & v1.3 HF subfolder whitelist
MAX_CLOUDFLARE_ARTIFACT_BYTES: int = 25 * 1024 * 1024
ALLOWED_V13_SUBFOLDERS: tuple[str, ...] = ("v1.3/acousticpro", "v1.3/studiosym")
_V13_HF_PUBLIC_ONNX_REPO: str = "Jamaludinnnnm/fretcraft-onnx"

# Operators forbidden in standard onnxruntime-web WASM backend (or indicative of full Conv/Norm INT8 quantization)
FORBIDDEN_INT8_OPS = {"ConvInteger", "QLinearConv", "QLinearGemm"}
SUPPORTED_WASM_OPS = {
    "Add",
    "BatchNormalization",
    "Cast",
    "Clip",
    "Concat",
    "Constant",
    "ConstantOfShape",
    "Conv",
    "Cos",
    "Div",
    "DynamicQuantizeLinear",
    "Equal",
    "Erf",
    "Expand",
    "Flatten",
    "Gather",
    "Gemm",
    "Identity",
    "LayerNormalization",
    "MatMul",
    "MatMulInteger",
    "Mul",
    "Neg",
    "Pad",
    "Pow",
    "Range",
    "ReduceMean",
    "Reshape",
    "Shape",
    "Sigmoid",
    "Sin",
    "Slice",
    "Softmax",
    "Split",
    "Sqrt",
    "Squeeze",
    "Sub",
    "Transpose",
    "Unsqueeze",
    "Where",
}


class FretCraftExportWrapper(nn.Module):
    """Wraps `FretCraftNetTiny` to export static calibrated `(root, quality, bass, boundary_prob)` tensors."""

    def __init__(self, model: FretCraftNetTiny) -> None:
        super().__init__()
        self.model = model
        self.model.eval()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.model.forward_export(x)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_checkpoint_for_export(
    ckpt_path: Path,
    audit_json_path: Path | None = None,
    lookahead: int = 2,
) -> tuple[FretCraftNetTiny, dict[str, float]]:
    """Loads `FretCraftNetTiny` weights + calibrated temperatures strictly onto CPU `eval()` mode.

    Strips training-only `aux_chroma_head.*` tensors (if present from Pilar 2 training) BEFORE
    `strict=True` loading so the exported model has exact `1,169,643` parameters and 0 missing/unexpected keys.
    """
    from safetensors.torch import load_file

    model = FretCraftNetTiny(lookahead=int(lookahead), use_aux_chroma=False)
    raw_state = load_file(str(ckpt_path), device="cpu")
    state_dict = {k: v for k, v in raw_state.items() if not k.startswith("aux_chroma_head.")}
    model.load_state_dict(state_dict, strict=True)

    temps: dict[str, float] = {
        "root": float(model.temp_root.item()),
        "quality": float(model.temp_quality.item()),
        "bass": float(model.temp_bass.item()),
        "boundary": float(model.temp_boundary.item()),
    }
    if audit_json_path is not None and audit_json_path.exists():
        audit_obj = json.loads(audit_json_path.read_text(encoding="utf-8"))
        cal = (
            audit_obj.get("final_full_eval", {}).get("calibrated_temperatures")
            or audit_obj.get("calibrated_temperatures")
            or {}
        )
        with torch.no_grad():
            for head in ("root", "quality", "bass", "boundary"):
                if head in cal and cal[head] is not None:
                    val = max(0.05, float(cal[head]))
                    getattr(model, f"temp_{head}").fill_(val)
                    temps[head] = round(val, 6)

    model.cpu()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, temps


def export_fp32_onnx(
    model: FretCraftNetTiny,
    out_path: Path,
    window_len: int = 32,
    opset: int = 17,
) -> Path:
    """Exports `FretCraftNetTiny` (with baked-in Temperature Scaling) to ONNX Opset 17 FP32."""
    import onnx

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = FretCraftExportWrapper(model).cpu().eval()
    dummy = torch.zeros(1, int(window_len), 144, dtype=torch.float32)

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": int(opset),
        "do_constant_folding": True,
        "input_names": ["cqt_window"],
        "output_names": ["root_logits", "quality_logits", "bass_logits", "boundary_prob"],
        "dynamic_axes": {
            "cqt_window": {0: "batch"},
            "root_logits": {0: "batch"},
            "quality_logits": {0: "batch"},
            "bass_logits": {0: "batch"},
            "boundary_prob": {0: "batch"},
        },
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    with torch.no_grad():
        torch.onnx.export(wrapper, dummy, str(out_path), **export_kwargs)

    onnx.checker.check_model(str(out_path))
    return out_path


def convert_onnx_fp32_to_fp16_weights(fp32_path: Path, fp16_path: Path) -> Path:
    """Converts heavy 2D+ weight initializers (`Conv`/`MatMul`/`Gemm`) to IEEE FP16 with `Cast->FLOAT` guards.

    Zero dependency on external `onnxconverter_common`; keeps LayerNorm/BatchNorm & IO tensors in FP32 for
    universal `onnxruntime-web` WASM + CPU compatibility while cutting weight footprint nearly in half.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(fp32_path))
    graph = model.graph
    target_ops = {"Conv", "MatMul", "Gemm"}
    weight_consumers: set[str] = set()
    for node in graph.node:
        if node.op_type in target_ops:
            for inp_name in node.input[1:]:
                if inp_name:
                    weight_consumers.add(inp_name)

    new_initializers = []
    cast_nodes = []
    for init in graph.initializer:
        arr = numpy_helper.to_array(init)
        if (
            init.data_type == TensorProto.FLOAT
            and init.name in weight_consumers
            and arr.ndim >= 2
            and arr.size >= 64
        ):
            f16_name = f"{init.name}__fp16"
            f16_tensor = numpy_helper.from_array(arr.astype(np.float16), name=f16_name)
            new_initializers.append(f16_tensor)
            cast_nodes.append(
                helper.make_node(
                    "Cast",
                    inputs=[f16_name],
                    outputs=[init.name],
                    to=TensorProto.FLOAT,
                    name=f"CastWeight_{len(cast_nodes)}_{init.name.replace('.', '_')[:40]}",
                )
            )
        else:
            new_initializers.append(init)

    del graph.initializer[:]
    graph.initializer.extend(new_initializers)
    existing_nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(cast_nodes)
    graph.node.extend(existing_nodes)

    fp16_path = Path(fp16_path)
    fp16_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(fp16_path))
    onnx.checker.check_model(str(fp16_path))
    return fp16_path


def quantize_onnx_matmul_only_int8(fp32_path: Path, int8_path: Path) -> Path:
    """Applies dynamic `MatMul`-only INT8 weight quantization (leaves Conv, LayerNorm, & heads in FP32)."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    fp32_path = Path(fp32_path)
    int8_path = Path(int8_path)
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    inferred_tmp = int8_path.with_suffix(".inferred.tmp.onnx")
    try:
        onnx.shape_inference.infer_shapes_path(str(fp32_path), str(inferred_tmp))
        src_for_quant = inferred_tmp
    except Exception:
        src_for_quant = fp32_path

    try:
        quantize_dynamic(
            model_input=str(src_for_quant),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
            op_types_to_quantize=["MatMul"],
            extra_options={"MatMulConstBOnly": True},
        )
    finally:
        if inferred_tmp.exists():
            inferred_tmp.unlink()

    onnx.checker.check_model(str(int8_path))
    return int8_path


def audit_onnx_graph(onnx_path: Path) -> dict[str, Any]:
    """Audits file size, op histogram, WASM safety, and MatMul-only INT8 constraints."""
    import onnx

    onnx_path = Path(onnx_path)
    onnx.checker.check_model(str(onnx_path))
    model = onnx.load(str(onnx_path))
    op_counts: dict[str, int] = {}
    unsupported: set[str] = set()
    for node in model.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
        if node.op_type not in SUPPORTED_WASM_OPS:
            unsupported.add(node.op_type)

    size_bytes = int(onnx_path.stat().st_size)
    size_mb = round(size_bytes / (1024.0 * 1024.0), 4)
    forbidden_present = sorted(set(op_counts.keys()) & FORBIDDEN_INT8_OPS)
    return {
        "file": onnx_path.name,
        "sha256": sha256_file(onnx_path),
        "size_bytes": size_bytes,
        "size_mb": size_mb,
        "opset": int(model.opset_import[0].version) if model.opset_import else 0,
        "total_nodes": sum(op_counts.values()),
        "op_counts": dict(sorted(op_counts.items())),
        "matmul_int_nodes": int(op_counts.get("MatMulInteger", 0)),
        "forbidden_int8_ops_present": forbidden_present,
        "unsupported_wasm_ops": sorted(unsupported),
        "wasm_compatible": len(unsupported) == 0,
    }


def _build_windows_for_clip(
    clip_feat: np.ndarray,
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    window_len: int,
    lookahead: int,
) -> np.ndarray:
    n_fr = int(clip_feat.shape[0])
    wins = np.stack(
        [slice_causal_window(clip_feat, fi, window_len, lookahead) for fi in range(n_fr)],
        axis=0,
    )
    return ((wins - norm_mean) / norm_std).astype(np.float32)


def _infer_pytorch_clip(
    model: FretCraftNetTiny,
    windows: np.ndarray,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r_list, q_list, b_list, p_list = [], [], [], []
    n_fr = int(windows.shape[0])
    with torch.no_grad():
        for s0 in range(0, n_fr, batch_size):
            xb = torch.from_numpy(windows[s0 : s0 + batch_size])
            ro, qo, bo, bp = model.forward_export(xb)
            r_list.append(ro.numpy())
            q_list.append(qo.numpy())
            b_list.append(bo.numpy())
            p_list.append(bp.numpy())
    return (
        np.concatenate(r_list, axis=0),
        np.concatenate(q_list, axis=0),
        np.concatenate(b_list, axis=0),
        np.concatenate(p_list, axis=0),
    )


def _infer_ort_clip(
    sess: Any,
    windows: np.ndarray,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    inp_name = sess.get_inputs()[0].name
    r_list, q_list, b_list, p_list = [], [], [], []
    n_fr = int(windows.shape[0])
    for s0 in range(0, n_fr, batch_size):
        ro, qo, bo, bp = sess.run(None, {inp_name: np.ascontiguousarray(windows[s0 : s0 + batch_size], dtype=np.float32)})
        r_list.append(ro)
        q_list.append(qo)
        b_list.append(bo)
        p_list.append(bp)
    return (
        np.concatenate(r_list, axis=0),
        np.concatenate(q_list, axis=0),
        np.concatenate(b_list, axis=0),
        np.concatenate(p_list, axis=0),
    )


def _decode_and_score_clip(
    root_logits: np.ndarray,
    qual_logits: np.ndarray,
    bass_logits: np.ndarray,
    bnd_prob: np.ndarray,
    ref_iv: np.ndarray,
    ref_lbl: list[str],
    tot_dur: float,
    hsmm: Any,
    p_stay: float,
) -> dict[str, dict[str, float]]:
    from train.eval.audit_gate import evaluate_track, frames_to_harte_intervals
    from train.trainer import NO_CHORD_STATE, decode_live_viterbi_clip

    r_t = torch.from_numpy(np.asarray(root_logits, dtype=np.float32))
    q_t = torch.from_numpy(np.asarray(qual_logits, dtype=np.float32))
    log_133 = combine_factored_log_probs_133(r_t, q_t).numpy().astype(np.float32)
    b_t = torch.from_numpy(np.asarray(bass_logits, dtype=np.float32))
    log_bass = F.log_softmax(b_t, dim=-1).numpy().astype(np.float32)
    bnd = np.asarray(bnd_prob, dtype=np.float32).reshape(-1)

    # Mode A (Raw Argmax)
    raw_states = np.argmax(log_133, axis=-1).tolist()
    arg_bass = np.argmax(log_bass, axis=-1).tolist()
    raw_basses = [12 if int(s) == NO_CHORD_STATE else int(b) for s, b in zip(raw_states, arg_bass)]
    raw_iv, raw_lbl = frames_to_harte_intervals(raw_states, raw_basses, total_duration_sec=tot_dur)

    # Live Viterbi (L_v = 2)
    lv2_states, lv2_basses = decode_live_viterbi_clip(log_133, log_bass, bnd, lag=2, self_transition_max=p_stay)
    lv2_iv, lv2_lbl = frames_to_harte_intervals(lv2_states, lv2_basses, total_duration_sec=tot_dur)

    # Mode B (FactoredHsmm)
    dec = hsmm.decode(
        np.ascontiguousarray(log_133, dtype=np.float32),
        np.ascontiguousarray(log_bass, dtype=np.float32),
    )
    hs_states = dec["frame_states"]
    hs_basses = list(arg_bass)
    for seg in dec["segments"]:
        s_start = int(seg["start_frame"])
        s_dur = int(seg["duration"])
        seg_st = int(seg["state"])
        seg_b = 12 if (seg_st == NO_CHORD_STATE or seg.get("bass") is None) else int(seg["bass"])
        for fi in range(s_start, min(s_start + s_dur, len(hs_basses))):
            hs_basses[fi] = seg_b
    hs_basses = [12 if int(st) == NO_CHORD_STATE else int(b) for st, b in zip(hs_states, hs_basses)]
    hs_iv, hs_lbl = frames_to_harte_intervals(list(hs_states), hs_basses, total_duration_sec=tot_dur)

    return {
        "mode_a_raw": dict(evaluate_track(ref_iv, ref_lbl, raw_iv, raw_lbl)),
        "live_lv2": dict(evaluate_track(ref_iv, ref_lbl, lv2_iv, lv2_lbl)),
        "mode_b_hsmm": dict(evaluate_track(ref_iv, ref_lbl, hs_iv, hs_lbl)),
    }


def _cos_sim_sum_and_count(a: np.ndarray, b: np.ndarray) -> tuple[float, int]:
    na = np.linalg.norm(a, axis=-1)
    nb = np.linalg.norm(b, axis=-1)
    denom = np.maximum(na * nb, 1e-12)
    cs = np.sum(a * b, axis=-1) / denom
    return float(np.sum(cs)), int(cs.shape[0])


def evaluate_onnx_vs_pytorch_parity(
    pytorch_model: FretCraftNetTiny,
    onnx_paths: dict[str, Path],
    p2_test_ds: Any,
    p3_test_ds: Any | None,
    priors_p2: dict[str, Any],
    split_manifest: dict[str, Any],
    batch_size: int = 256,
) -> dict[str, Any]:
    """Runs CPU-safe real-data parity verification (P2 `comp`/`solo` + P3 774 clips) vs PyTorch FP32."""
    import onnxruntime as ort
    from train.eval.audit_gate import aggregate_track_scores, parse_harte_label
    from train.trainer import NO_CHORD_STATE, _labels_to_ref_harte_intervals

    pytorch_model = pytorch_model.cpu().eval()
    hsmm = build_hsmm_from_priors(priors_p2)
    p_stay = float(priors_p2.get("p_tail", 0.92))
    manifest_clips = split_manifest.get("clips", {})

    sessions: dict[str, Any] = {}
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    for v_key, onnx_p in onnx_paths.items():
        sessions[v_key] = ort.InferenceSession(str(onnx_p), sess_options=so, providers=["CPUExecutionProvider"])

    variants = ["pytorch_fp32"] + list(onnx_paths.keys())
    decoders = ("mode_a_raw", "live_lv2", "mode_b_hsmm")

    p2_buckets: dict[str, dict[str, dict[str, list[dict[str, float]]]]] = {
        vk: {dk: {"comp": [], "solo": []} for dk in decoders} for vk in variants
    }
    p3_buckets: dict[str, dict[str, list[dict[str, float]]]] = {
        vk: {dk: [] for dk in decoders} for vk in variants
    }
    agree_stats: dict[str, dict[str, float]] = {
        vk: {
            "total_frames": 0,
            "root_match": 0,
            "quality_match": 0,
            "bass_match": 0,
            "state133_match": 0,
            "max_abs_diff": 0.0,
            "cos_sum_root": 0.0,
            "cos_sum_qual": 0.0,
            "cos_sum_bass": 0.0,
        }
        for vk in onnx_paths
    }

    def _run_dataset(ds: Any, is_p3: bool) -> None:
        if ds is None:
            return
        for rec in ds.clips:
            off = int(rec["student_frame_offset"])
            n_fr = int(rec["student_num_frames"])
            if n_fr <= 0:
                continue
            clip_feat = np.asarray(ds.features[off : off + n_fr], dtype=np.float32)
            wins = _build_windows_for_clip(
                clip_feat, ds.norm_mean, ds.norm_std, ds.window_len, ds.lookahead
            )

            if is_p3:
                psid = rec.get("parent_source_id", rec["source_id"])
                raw_lbl = manifest_clips.get(psid, {}).get("chord_label") or rec.get("chord_label")
                if not raw_lbl:
                    continue
                parsed = parse_harte_label(str(raw_lbl))
                tot_dur = float(n_fr) * 1024.0 / 22_050.0
                ref_iv = np.array([[0.0, tot_dur]], dtype=np.float64)
                ref_lbl = [str(parsed["raw_harte"])]
                bkt = "all"
            else:
                clip_lbl = np.asarray(ds.labels[off : off + n_fr], dtype=np.int64)
                ref_iv, ref_lbl = _labels_to_ref_harte_intervals(clip_lbl)
                tot_dur = float(ref_iv.max())
                bkt = "solo" if rec.get("style", "comp") == "solo" else "comp"

            pt_r, pt_q, pt_b, pt_p = _infer_pytorch_clip(pytorch_model, wins, batch_size=batch_size)
            pt_l133 = combine_factored_log_probs_133(torch.from_numpy(pt_r), torch.from_numpy(pt_q)).numpy()
            pt_r_top = np.argmax(pt_r, axis=-1)
            pt_q_top = np.argmax(pt_q, axis=-1)
            pt_b_top = np.argmax(pt_b, axis=-1)
            pt_s_top = np.argmax(pt_l133, axis=-1)

            pt_scores = _decode_and_score_clip(pt_r, pt_q, pt_b, pt_p, ref_iv, ref_lbl, tot_dur, hsmm, p_stay)
            for dk in decoders:
                if is_p3:
                    p3_buckets["pytorch_fp32"][dk].append(pt_scores[dk])
                else:
                    p2_buckets["pytorch_fp32"][dk][bkt].append(pt_scores[dk])

            for vk, sess in sessions.items():
                or_r, or_q, or_b, or_p = _infer_ort_clip(sess, wins, batch_size=batch_size)
                or_l133 = combine_factored_log_probs_133(torch.from_numpy(or_r), torch.from_numpy(or_q)).numpy()

                st = agree_stats[vk]
                st["total_frames"] += n_fr
                st["root_match"] += int(np.sum(np.argmax(or_r, axis=-1) == pt_r_top))
                st["quality_match"] += int(np.sum(np.argmax(or_q, axis=-1) == pt_q_top))
                st["bass_match"] += int(np.sum(np.argmax(or_b, axis=-1) == pt_b_top))
                st["state133_match"] += int(np.sum(np.argmax(or_l133, axis=-1) == pt_s_top))
                max_d = max(
                    float(np.max(np.abs(or_r - pt_r))),
                    float(np.max(np.abs(or_q - pt_q))),
                    float(np.max(np.abs(or_b - pt_b))),
                    float(np.max(np.abs(or_p - pt_p))),
                )
                st["max_abs_diff"] = max(st["max_abs_diff"], max_d)
                st["cos_sum_root"] += _cos_sim_sum_and_count(or_r, pt_r)[0]
                st["cos_sum_qual"] += _cos_sim_sum_and_count(or_q, pt_q)[0]
                st["cos_sum_bass"] += _cos_sim_sum_and_count(or_b, pt_b)[0]

                or_scores = _decode_and_score_clip(or_r, or_q, or_b, or_p, ref_iv, ref_lbl, tot_dur, hsmm, p_stay)
                for dk in decoders:
                    if is_p3:
                        p3_buckets[vk][dk].append(or_scores[dk])
                    else:
                        p2_buckets[vk][dk][bkt].append(or_scores[dk])

    _run_dataset(p2_test_ds, is_p3=False)
    _run_dataset(p3_test_ds, is_p3=True)

    summary_variants: dict[str, Any] = {}
    for vk in variants:
        v_obj: dict[str, Any] = {"p2": {}, "p3": {}}
        for dk in decoders:
            p2_c = aggregate_track_scores(p2_buckets[vk][dk]["comp"]) if p2_buckets[vk][dk]["comp"] else {}
            p2_s = aggregate_track_scores(p2_buckets[vk][dk]["solo"]) if p2_buckets[vk][dk]["solo"] else {}
            v_obj["p2"][dk] = {"comp": p2_c, "solo": p2_s}
            if p3_buckets[vk][dk]:
                v_obj["p3"][dk] = aggregate_track_scores(p3_buckets[vk][dk])
        summary_variants[vk] = v_obj

    pt_p2_hsmm_maj = float(summary_variants["pytorch_fp32"]["p2"]["mode_b_hsmm"]["comp"].get("majmin", 0.0))
    pt_p2_lv2_maj = float(summary_variants["pytorch_fp32"]["p2"]["live_lv2"]["comp"].get("majmin", 0.0))
    pt_p3_hsmm_maj = float(summary_variants["pytorch_fp32"]["p3"].get("mode_b_hsmm", {}).get("majmin", 0.0))

    parity_vs_pytorch: dict[str, Any] = {}
    for vk, onnx_p in onnx_paths.items():
        st = agree_stats[vk]
        tot_f = max(int(st["total_frames"]), 1)
        r_agr = st["root_match"] / tot_f
        q_agr = st["quality_match"] / tot_f
        b_agr = st["bass_match"] / tot_f
        s_agr = st["state133_match"] / tot_f
        min_agr = min(r_agr, q_agr, b_agr, s_agr)

        v_p2_hsmm_maj = float(summary_variants[vk]["p2"]["mode_b_hsmm"]["comp"].get("majmin", 0.0))
        v_p2_lv2_maj = float(summary_variants[vk]["p2"]["live_lv2"]["comp"].get("majmin", 0.0))
        v_p3_hsmm_maj = float(summary_variants[vk]["p3"].get("mode_b_hsmm", {}).get("majmin", 0.0))

        s_p2_hsmm_pp = (v_p2_hsmm_maj - pt_p2_hsmm_maj) * 100.0
        s_p2_lv2_pp = (v_p2_lv2_maj - pt_p2_lv2_maj) * 100.0
        s_p3_hsmm_pp = (v_p3_hsmm_maj - pt_p3_hsmm_maj) * 100.0
        d_p2_hsmm_pp = abs(s_p2_hsmm_pp)
        d_p2_lv2_pp = abs(s_p2_lv2_pp)
        d_p3_hsmm_pp = abs(s_p3_hsmm_pp)
        max_delta_majmin_pp = max(d_p2_hsmm_pp, d_p2_lv2_pp, d_p3_hsmm_pp)
        max_degradation_pp = max(0.0, -s_p2_hsmm_pp, -s_p2_lv2_pp, -s_p3_hsmm_pp)

        graph_audit = audit_onnx_graph(onnx_p)
        size_ok = float(graph_audit["size_mb"]) < 8.0
        agr_ok = min_agr >= 0.96
        maj_ok = max_delta_majmin_pp < 1.0

        parity_vs_pytorch[vk] = {
            "total_frames_checked": int(st["total_frames"]),
            "top1_agreement": {
                "root": round(r_agr, 6),
                "quality": round(q_agr, 6),
                "bass": round(b_agr, 6),
                "state_133": round(s_agr, 6),
                "min_head_agreement": round(min_agr, 6),
            },
            "logit_diff": {
                "max_abs_diff": round(float(st["max_abs_diff"]), 6),
                "mean_cosine_similarity_root": round(st["cos_sum_root"] / tot_f, 6),
                "mean_cosine_similarity_quality": round(st["cos_sum_qual"] / tot_f, 6),
                "mean_cosine_similarity_bass": round(st["cos_sum_bass"] / tot_f, 6),
            },
            "delta_majmin_pp": {
                "p2_comp_mode_b_hsmm_pp": round(d_p2_hsmm_pp, 4),
                "p2_comp_live_lv2_pp": round(d_p2_lv2_pp, 4),
                "p3_mode_b_hsmm_pp": round(d_p3_hsmm_pp, 4),
                "max_delta_pp": round(max_delta_majmin_pp, 4),
                "signed_p2_comp_mode_b_hsmm_pp": round(s_p2_hsmm_pp, 4),
                "signed_p2_comp_live_lv2_pp": round(s_p2_lv2_pp, 4),
                "signed_p3_mode_b_hsmm_pp": round(s_p3_hsmm_pp, 4),
                "max_degradation_pp": round(max_degradation_pp, 4),
            },
            "onnx_audit": graph_audit,
            "gates": {
                "size_lt_8mb": size_ok,
                "top1_agreement_ge_96pct": agr_ok,
                "delta_majmin_lt_1pp": maj_ok,
                "wasm_compatible": bool(graph_audit["wasm_compatible"]),
                "all_gates_passed": bool(size_ok and agr_ok and maj_ok and graph_audit["wasm_compatible"]),
            },
        }

    return {
        "variants": summary_variants,
        "parity_vs_pytorch": parity_vs_pytorch,
    }


def sanitize_priors_for_json(priors: dict[str, Any]) -> dict[str, Any]:
    """Replaces non-finite values (`-inf` diagonal in `log_trans`) with `-1e9` so strict `JSON.parse` passes."""
    clean = dict(priors)
    for key in ("log_init", "log_trans", "log_dur"):
        if key in clean:
            clean[key] = [
                round(float(x), 6) if (isinstance(x, (int, float)) and math.isfinite(float(x)) and float(x) > -1e8) else -1e9
                for x in clean[key]
            ]
    return clean


def _build_readme_card(track: str, repo_id: str, manifest: dict[str, Any]) -> str:
    models = manifest["models"]
    dsp = manifest.get("dsp_contract", {})
    la = int(dsp.get("lookahead", 2))
    w_len = int(dsp.get("window_len", 32))
    mode_tag = "symmetric offline File Studio" if bool(dsp.get("offline_symmetric", False)) else "causal"
    size_lines = "\n".join(
        f"- `{v['filename']}`: **{v['size_mb']:.3f} MB** (`sha256: {v['sha256']}`)"
        for v in models.values()
    )
    if track.upper() == "B":
        return f"""---
license: mit
tags:
  - audio
  - music-information-retrieval
  - guitar-chord-recognition
  - onnx
  - web-audio
---

# FretCraft-Net Tiny (Track B — Cleanroom Production Release)

**Hugging Face CDN Repository:** `{repo_id}`  
**Architecture:** `FretCraftNetTiny` (`1,169,643` parameters, 2D Depthwise-Separable Conv + 4-Layer Macaron Conformer with explicit `MatMul` MHSA)  
**Front-End DSP Contract:** `hybrid_asym_vqt` (`sr=22050`, `hop=1024` / `46.44 ms`, `144` bins, `gamma=2.0`, `rho=0.25`, `W={w_len}`, `L_a={la}`, `{mode_tag}`, `group_delay_ms=63.823 ms`)

## Model Files
{size_lines}

## License & Cleanroom Provenance (`MIT`)
- **Zero `BTC-ISMIR19` Dependency:** Track B was trained strictly from scratch without knowledge distillation from `BTC-ISMIR19` or any `CC BY-NC-SA` / copyright-restricted pretrained teacher.
- **Permissive Training Corpora & SoundFonts:** GuitarSet (`CC BY 4.0`), Guitar-TECHS (`CC BY 4.0`), EGSet12 (`CC BY 4.0`), EGFxSet (`CC BY 4.0`), Slakh2100 (`CC BY 4.0`), SPDMX/PDMX (`CC BY 4.0` + `MIT`), MUSAN (`CC BY 4.0`), FSD50K (`CC0-1.0` subset), PaRIRset (`CC0-1.0` `d1/d2/d3/test` whitelist), AIR v1.4 (`MIT`), Karoryfer & FreePats SFZ (`CC0-1.0`), `MuseScore_General.sf3` (`MIT`).
- **Transparent RIR Disclosure (`docs/licenses/AUDIT.md`):** During Stage 02B shard curation (`seed=42`), the `OpenSLR SLR28 real_rirs_isotropic_noises` subsample (`40` random real RIRs out of `360` total RIR pool entries) included `18` `RWCP_*` (`5.00%` of RIR pool), `10` `RVB2014_*` (`2.78%`), and `12` `air_*` (`3.33%`) impulse responses. `RWCP` carries historical research non-commercial terms; optional commercial-strict RIR sterilization can re-synthesize Stage 02B excluding `RWCP_*` if strict commercial indemnity is required.
"""
    return f"""---
license: cc-by-nc-sa-4.0
tags:
  - audio
  - music-information-retrieval
  - guitar-chord-recognition
  - knowledge-distillation
  - onnx
---

# FretCraft-Net Tiny (Track A — Research / Non-Commercial Demo Release)

**Hugging Face CDN Repository:** `{repo_id}`  
**License:** **`CC BY-NC-SA 4.0`** (Non-Commercial / ShareAlike Research Distribution)  
**Teacher Attribution:** Cross-Grid Knowledge Distillation (`T = 1.0`, cosine `lambda: 0.5 -> 0.1`) from [`jayg996/BTC-ISMIR19`](https://github.com/jayg996/BTC-ISMIR19) (Park et al., ISMIR 2019; teacher weights non-cleanroom copyright-restricted audio).  
**Front-End DSP Contract:** `hybrid_asym_vqt` (`sr=22050`, `hop=1024`, `144` bins, `gamma=2.0`, `rho=0.25`, `W=32`, `L_a=2`, `group_delay_ms=63.823 ms`)

## Model Files
{size_lines}

## Intended Use & Attribution
- Provided exclusively for **academic research, reproducibility, and non-commercial demonstrations** under `CC BY-NC-SA 4.0` alongside the P1 6-fold benchmark winner (`T = 1.0`, passing `4/6` locked `audit_gate.py` checks: `Root 86.28%`, `MajMin 82.03%`, `Sevenths 76.39%`, `FragRed 91.04%`).
- For permissive commercial/public production deployments free of `BTC-ISMIR19`, use Track B (`Jamaludinnnnm/fretcraft-onnx`).
"""


def build_cdn_bundle_dir(
    cdn_dir: Path,
    track: str,
    repo_id: str,
    source_ckpt_prefix: str,
    onnx_paths: dict[str, Path],
    chord_vocab_path: Path,
    norm_stats_p2_hybrid_vqt: dict[str, Any],
    priors_p2: dict[str, Any],
    calibrated_temps: dict[str, float],
    parity_report: dict[str, Any],
    benchmark_meta: dict[str, Any] | None = None,
    lookahead: int = 2,
    window_len: int = 32,
    live_viterbi_lag_default: int | None = None,
    offline_symmetric: bool | None = None,
    model_variant: str | None = None,
) -> dict[str, Any]:
    """Packages self-contained ONNX, chord_vocab.json, model-manifest.json (strict JSON), and README.md."""
    cdn_dir = Path(cdn_dir)
    if cdn_dir.exists():
        shutil.rmtree(cdn_dir)
    cdn_dir.mkdir(parents=True, exist_ok=True)

    models_manifest: dict[str, Any] = {}
    name_map = {"fp32": "fretnet-fp32.onnx", "fp16": "fretnet-fp16.onnx", "int8": "fretnet-int8.onnx"}
    for key in ("int8", "fp16", "fp32"):
        if key not in onnx_paths:
            continue
        src = Path(onnx_paths[key])
        sz_mb = src.stat().st_size / (1024.0 * 1024.0)
        if key == "fp32" and sz_mb >= 6.0:
            continue
        dst_name = name_map[key]
        dst = cdn_dir / dst_name
        shutil.copy2(src, dst)
        audit = audit_onnx_graph(dst)
        models_manifest[key] = {
            "filename": dst_name,
            "sha256": audit["sha256"],
            "size_bytes": audit["size_bytes"],
            "size_mb": audit["size_mb"],
            "opset": audit["opset"],
            "wasm_compatible": audit["wasm_compatible"],
            "matmul_int_nodes": audit["matmul_int_nodes"],
            "forbidden_int8_ops_present": audit["forbidden_int8_ops_present"],
        }

    shutil.copy2(chord_vocab_path, cdn_dir / "chord_vocab.json")
    vocab_sha = sha256_file(cdn_dir / "chord_vocab.json")

    priors_clean = sanitize_priors_for_json(priors_p2)
    is_track_b = track.upper() == "B"
    la = int(lookahead)
    w_len = int(window_len)
    is_sym = bool(offline_symmetric) if offline_symmetric is not None else (la >= 8)
    hop_ms_exact = 1024.0 / 22_050.0 * 1000.0
    group_delay_ms = 63.823
    lv_default = (0 if is_sym else 2) if live_viterbi_lag_default is None else int(live_viterbi_lag_default)
    alg_latency_ms = round(group_delay_ms + (la + lv_default) * hop_ms_exact, 2)

    dsp_contract: dict[str, Any] = {
        "window_name": "hybrid_asym_vqt",
        "sample_rate_hz": 22_050,
        "hop_size_samples": 1024,
        "hop_ms": round(hop_ms_exact, 4),
        "num_cqt_bins": 144,
        "bins_per_octave": 24,
        "fmin_hz": 32.70319566,
        "vqt_gamma": 2.0,
        "asymmetry_rho": 0.25,
        "window_len": w_len,
        "lookahead": la,
        "target_frame_index": w_len - 1 - la,
        "offline_symmetric": is_sym,
        "live_viterbi_lag_default": lv_default,
        "group_delay_ms": group_delay_ms,
        "algorithmic_latency_lv2_ms": alg_latency_ms,
        "temperature_baked_in_onnx": True,
    }
    if is_sym:
        dsp_contract["offline_lookahead_ms"] = round(la * hop_ms_exact, 2)

    manifest = {
        "schema_version": "1.3.0" if model_variant else "1.2.0",
        "model_id": repo_id,
        "model_variant": model_variant,
        "track": track.upper(),
        "license": "MIT" if is_track_b else "CC-BY-NC-SA-4.0",
        "btc_free": bool(is_track_b),
        "source_checkpoint": f"Jamaludinnnnm/fretcraft-checkpoints/{source_ckpt_prefix}/best_ckpt.safetensors",
        "dsp_contract": dsp_contract,
        "calibrated_temperatures": {k: round(float(v), 6) for k, v in calibrated_temps.items()},
        "norm_stats": {
            "protocol": "P2_LPO",
            "fold_id": "fold_00",
            "window_name": "hybrid_asym_vqt",
            "num_bins": 144,
            "mean": [round(float(x), 6) for x in norm_stats_p2_hybrid_vqt["mean"]],
            "std": [round(float(x), 6) for x in norm_stats_p2_hybrid_vqt["std"]],
        },
        "decoder_priors": priors_clean,
        "chord_vocab_sha256": vocab_sha,
        "models": models_manifest,
        "parity_summary": parity_report.get("parity_vs_pytorch", {}),
        "decoder_metrics": parity_report.get("variants", {}),
        "benchmark": benchmark_meta or {},
    }

    manifest_text = json.dumps(manifest, indent=2, allow_nan=False) + "\n"
    (cdn_dir / "model-manifest.json").write_text(manifest_text, encoding="utf-8")
    (cdn_dir / "README.md").write_text(_build_readme_card(track, repo_id, manifest), encoding="utf-8")
    return manifest


def validate_v13_hf_target(repo_id: str, path_in_repo: str | None) -> str:
    """Validates HF repo_id and subfolder for v1.3 uploads; raises ValueError on any root/invalid path."""
    if not isinstance(repo_id, str) or repo_id != _V13_HF_PUBLIC_ONNX_REPO:
        raise ValueError(
            f"Invalid v1.3 HF target repo_id={repo_id!r}; expected exact {_V13_HF_PUBLIC_ONNX_REPO!r}."
        )
    if not isinstance(path_in_repo, str) or path_in_repo not in ALLOWED_V13_SUBFOLDERS:
        raise ValueError(
            f"Invalid v1.3 HF path_in_repo={path_in_repo!r}; must be exact member of "
            f"{ALLOWED_V13_SUBFOLDERS} (root v1.2 overwrite forbidden)."
        )
    return path_in_repo


def upload_cdn_bundle_to_hf(
    cdn_dir: Path,
    repo_id: str,
    commit_message: str,
    token: str | None = None,
    path_in_repo: str | None = None,
    *,
    forbid_root_overwrite: bool = False,
    max_artifact_bytes: int = MAX_CLOUDFLARE_ARTIFACT_BYTES,
) -> dict[str, Any]:
    """Publishes CDN directory to public HF repo (`private=False`) and returns exact 40-char commit hash."""
    if forbid_root_overwrite:
        sub = validate_v13_hf_target(repo_id, path_in_repo)
    else:
        sub = (path_in_repo or "").strip().strip("/")

    limit_bytes = int(max_artifact_bytes)
    if limit_bytes <= 0:
        raise ValueError(f"max_artifact_bytes must be positive, got {limit_bytes}")
    cdn_path = Path(cdn_dir)
    if not cdn_path.is_dir():
        raise FileNotFoundError(f"CDN bundle directory does not exist: {cdn_path}")
    for fpath in sorted(cdn_path.rglob("*")):
        if not fpath.is_file():
            continue
        fsize = fpath.stat().st_size
        if fsize >= limit_bytes:
            raise ValueError(
                f"Artifact {fpath.relative_to(cdn_path).as_posix()!r} is {fsize} bytes "
                f"(>= {limit_bytes} byte cap; must be strictly < {limit_bytes} bytes)."
            )

    from huggingface_hub import HfApi

    tok = (token or os.environ.get("HF_TOKEN", "")).strip()
    if not tok:
        raise RuntimeError("HF_TOKEN is required to upload public ONNX CDN bundle.")
    api = HfApi(token=tok)
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    upload_kwargs: dict[str, Any] = {
        "folder_path": str(cdn_path),
        "repo_id": repo_id,
        "repo_type": "model",
        "commit_message": commit_message,
    }
    if sub:
        upload_kwargs["path_in_repo"] = sub
    commit_info = api.upload_folder(**upload_kwargs)
    commit_sha = str(getattr(commit_info, "oid", "") or "")
    if len(commit_sha) != 40:
        info = api.repo_info(repo_id=repo_id, repo_type="model")
        commit_sha = str(getattr(info, "sha", "") or "")
    url_base = f"https://huggingface.co/{repo_id}/resolve/{commit_sha}" + (f"/{sub}" if sub else "")
    return {
        "repo_id": repo_id,
        "path_in_repo": sub or None,
        "private": False,
        "commit_sha": commit_sha,
        "manifest_url": f"{url_base}/model-manifest.json",
        "int8_url": f"{url_base}/fretnet-int8.onnx",
        "fp16_url": f"{url_base}/fretnet-fp16.onnx",
        "vocab_url": f"{url_base}/chord_vocab.json",
    }
