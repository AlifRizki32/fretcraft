"""Unit & E2E tests for Tahap 05 (`export_onnx.py` Opset 17, MatMul-only INT8 < 8 MB, & `05_EXPORT_ONNX_AND_PARITY`)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tests.test_phase04b4_tracka_kd import _build_synthetic_04b4_bundle  # noqa: E402
from train.export.export_onnx import (  # noqa: E402
    audit_onnx_graph,
    build_cdn_bundle_dir,
    convert_onnx_fp32_to_fp16_weights,
    export_fp32_onnx,
    quantize_onnx_matmul_only_int8,
)
from train.kaggle.dispatch_gpu import run_05_export_onnx_and_parity  # noqa: E402
from train.models.fretcraft_net import FretCraftNetTiny, combine_factored_log_probs_133  # noqa: E402
from train.trainer import save_checkpoint_safetensors  # noqa: E402


def test_onnx_opset17_fp16_matmul_int8_and_rust_decoder_compat(tmp_path: Path) -> None:
    """Verifies Opset 17 export, baked-in Temperature Scaling, MatMul-INT8 < 8 MB, and Rust decoder compatibility."""
    import fretcraft_core

    model = FretCraftNetTiny(lookahead=2)
    with torch.no_grad():
        model.temp_root.fill_(1.25)
        model.temp_quality.fill_(0.85)
        model.temp_bass.fill_(1.10)
        model.temp_boundary.fill_(0.90)
    model.eval()

    fp32_p = export_fp32_onnx(model, tmp_path / "fretnet-fp32.onnx", window_len=32, opset=17)
    fp16_p = convert_onnx_fp32_to_fp16_weights(fp32_p, tmp_path / "fretnet-fp16.onnx")
    int8_p = quantize_onnx_matmul_only_int8(fp32_p, tmp_path / "fretnet-int8.onnx")

    a_fp32 = audit_onnx_graph(fp32_p)
    a_fp16 = audit_onnx_graph(fp16_p)
    a_int8 = audit_onnx_graph(int8_p)

    assert a_fp32["opset"] == 17 and a_fp32["wasm_compatible"]
    assert a_fp16["opset"] == 17 and a_fp16["wasm_compatible"]
    assert a_fp16["size_mb"] < a_fp32["size_mb"]
    assert a_int8["opset"] == 17 and a_int8["wasm_compatible"]
    assert a_int8["size_mb"] < 8.0
    assert a_int8["matmul_int_nodes"] > 0
    assert a_int8["forbidden_int8_ops_present"] == []

    # Check exact numerical match of FP32 ONNX vs PyTorch forward_export (including Temperature Scaling)
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((10, 32, 144)).astype(np.float32)
    with torch.no_grad():
        pt_r, pt_q, pt_b, pt_p = [t.numpy() for t in model.forward_export(torch.from_numpy(x_np))]

    sess32 = ort.InferenceSession(str(fp32_p), providers=["CPUExecutionProvider"])
    or_r, or_q, or_b, or_p = sess32.run(None, {"cqt_window": x_np})
    assert np.allclose(or_r, pt_r, atol=1e-4)
    assert np.allclose(or_q, pt_q, atol=1e-4)
    assert np.allclose(or_b, pt_b, atol=1e-4)
    assert np.allclose(or_p, pt_p, atol=1e-5)

    # Check ORT INT8 outputs feed directly into Rust LiveDecoder & FactoredHsmm
    sess8 = ort.InferenceSession(str(int8_p), providers=["CPUExecutionProvider"])
    r8, q8, b8, p8 = sess8.run(None, {"cqt_window": x_np})
    log_133 = combine_factored_log_probs_133(torch.from_numpy(r8), torch.from_numpy(q8)).numpy().astype(np.float32)
    log_bass = torch.nn.functional.log_softmax(torch.from_numpy(b8), dim=-1).numpy().astype(np.float32)
    bnd_p = np.asarray(p8, dtype=np.float32).reshape(-1)

    live_dec = fretcraft_core.LiveDecoder(lag=2, self_transition_min=0.2, self_transition_max=0.92)
    committed = []
    for t in range(x_np.shape[0]):
        step_res = live_dec.step(np.ascontiguousarray(log_133[t]), np.ascontiguousarray(log_bass[t]), float(bnd_p[t]))
        if step_res.get("committed") is not None:
            committed.append(step_res["committed"])
    committed.extend(live_dec.flush())
    assert len(committed) == x_np.shape[0]

    hsmm = fretcraft_core.FactoredHsmm.default_guitar()
    dec = hsmm.decode(log_133, log_bass)
    assert len(dec["frame_states"]) == x_np.shape[0] and len(dec["segments"]) >= 1


def test_cdn_manifest_strict_json_and_dual_track_readme(tmp_path: Path) -> None:
    """Verifies strict `allow_nan=False` manifest JSON and cleanroom Track B vs NC-SA Track A README disclosures."""
    model = FretCraftNetTiny(lookahead=2)
    fp32_p = export_fp32_onnx(model, tmp_path / "src" / "fretnet-fp32.onnx", window_len=32, opset=17)
    int8_p = quantize_onnx_matmul_only_int8(fp32_p, tmp_path / "src" / "fretnet-int8.onnx")

    priors = {
        "schema_version": "1.2.0",
        "num_states": 133,
        "d_max": 64,
        "p_tail": 0.92,
        "log_init": [-4.89] * 133,
        "log_trans": [float("-inf") if (i % 134 == 0) else -4.89 for i in range(133 * 133)],
        "log_dur": [-4.15] * (133 * 64),
    }
    norm_stats = {"mean": [0.0] * 144, "std": [1.0] * 144}
    temps = {"root": 1.0, "quality": 1.0, "bass": 1.0, "boundary": 1.0}
    parity = {"parity_vs_pytorch": {}, "variants": {}}

    cdn_b = build_cdn_bundle_dir(
        cdn_dir=tmp_path / "cdn_b",
        track="B",
        repo_id="Jamaludinnnnm/fretcraft-onnx",
        source_ckpt_prefix="phase04b3_trackb_vqt/p2_lpo_fold_00",
        onnx_paths={"fp32": fp32_p, "int8": int8_p},
        chord_vocab_path=ROOT / "shared" / "chord_vocab.json",
        norm_stats_p2_hybrid_vqt=norm_stats,
        priors_p2=priors,
        calibrated_temps=temps,
        parity_report=parity,
    )
    assert cdn_b["btc_free"] is True and cdn_b["license"] == "MIT"
    parsed_b = json.loads((tmp_path / "cdn_b" / "model-manifest.json").read_text(encoding="utf-8"))
    json.dumps(parsed_b, allow_nan=False)
    readme_b = (tmp_path / "cdn_b" / "README.md").read_text(encoding="utf-8")
    assert "RWCP" in readme_b and "BTC-ISMIR19" in readme_b

    cdn_a = build_cdn_bundle_dir(
        cdn_dir=tmp_path / "cdn_a",
        track="A",
        repo_id="Jamaludinnnnm/fretcraft-onnx-track-a-research",
        source_ckpt_prefix="phase04b5_tracka_kd_t1/p2_lpo_fold_00",
        onnx_paths={"fp32": fp32_p, "int8": int8_p},
        chord_vocab_path=ROOT / "shared" / "chord_vocab.json",
        norm_stats_p2_hybrid_vqt=norm_stats,
        priors_p2=priors,
        calibrated_temps=temps,
        parity_report=parity,
    )
    assert cdn_a["btc_free"] is False and cdn_a["license"] == "CC-BY-NC-SA-4.0"
    readme_a = (tmp_path / "cdn_a" / "README.md").read_text(encoding="utf-8")
    assert "CC BY-NC-SA 4.0" in readme_a and "BTC-ISMIR19" in readme_a


def test_05_export_onnx_and_parity_cpu_e2e_synthetic(tmp_path: Path) -> None:
    """Verifies CPU-safe `run_05_export_onnx_and_parity` writes strictly 2 light reports and 0 weight files."""
    b = _build_synthetic_04b4_bundle(tmp_path / "sim_05", frames_per_clip=48)
    (b["bundle_dir"] / "shared" / "chord_vocab.json").write_bytes((ROOT / "shared" / "chord_vocab.json").read_bytes())

    ckpt_srcs: dict[str, Path] = {}
    for tr in ("B", "A"):
        ck_dir = tmp_path / f"ckpt_{tr}"
        m = FretCraftNetTiny(lookahead=2)
        save_checkpoint_safetensors(m, {"run_id": "p2_lpo_fold_00", "status": "completed"}, ck_dir, ckpt_name="best_ckpt.safetensors")
        (ck_dir / "audit_report.json").write_text(
            json.dumps({"final_full_eval": {"calibrated_temperatures": {"root": 1.1, "quality": 0.9, "bass": 1.05, "boundary": 0.85}}}),
            encoding="utf-8",
        )
        ckpt_srcs[tr] = ck_dir

    out_dir = tmp_path / "kaggle_working_05"
    rep = run_05_export_onnx_and_parity(
        bundle_dir=b["bundle_dir"],
        shards_dir=b["shards_dir"],
        labels_dir=b["labels_dir"],
        out_dir=out_dir,
        hf_guard_info={"blocked": False, "hf_user": "dryrun", "hf_role": "write"},
        work_root=tmp_path / "work_05",
        local_ckpt_sources=ckpt_srcs,
        upload_to_hf=False,
        synthetic_dry_run=True,
        batch_size=32,
    )

    assert rep["stage"] == "05_EXPORT_ONNX_AND_PARITY"
    assert rep["hardware"]["device_used"] == "cpu"
    assert set(rep["tracks"].keys()) == {"B", "A"}
    for tr in ("B", "A"):
        int8_p = rep["tracks"][tr]["parity"]["parity_vs_pytorch"]["int8"]
        assert int8_p["onnx_audit"]["size_mb"] < 8.0
        assert int8_p["top1_agreement"]["state_133"] >= 0.90

    out_files = {p.name for p in out_dir.iterdir() if p.is_file()}
    assert out_files == {"phase05_onnx_parity_report.json", "phase05_onnx_benchmark.csv"}
    assert not list(out_dir.rglob("*.onnx"))
    assert not list(out_dir.rglob("*.safetensors"))
    assert not list(out_dir.rglob("*.pt"))

    with (out_dir / "phase05_onnx_benchmark.csv").open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 8  # 2 tracks x (pytorch_fp32 + fp32 + fp16 + int8)


def test_phase05_cdn_pins_rfc0005_and_fig5_artifacts(tmp_path: Path) -> None:
    """Verifies `shared/model_cdn_pins.json`, `RFC-0005`, `phase05_local_cpu_bench.json`, & `fig5` generation."""
    from train.eval.generate_paper_figures import generate_fig5

    pins_p = ROOT / "shared" / "model_cdn_pins.json"
    rfc_p = ROOT / "docs" / "decisions" / "RFC-0005-winning-model-onnx-quantization-and-hf-cdn-pins.md"
    parity_p = ROOT / "docs" / "paper" / "04_ablation_and_onnx" / "phase05_onnx_parity_report.json"
    bench_p = ROOT / "docs" / "paper" / "04_ablation_and_onnx" / "phase05_local_cpu_bench.json"

    assert pins_p.is_file() and rfc_p.is_file() and parity_p.is_file() and bench_p.is_file()

    pins = json.loads(pins_p.read_text(encoding="utf-8"))
    par = json.loads(parity_p.read_text(encoding="utf-8"))
    bench = json.loads(bench_p.read_text(encoding="utf-8"))
    assert pins["locked_stage2_unchanged"] is True
    assert pins["default_production_track"] == "B"
    assert pins["winning_dsp_contract"]["window_name"] == "hybrid_asym_vqt"

    for tr_key, exp_btc_free in (("B", True), ("A", False)):
        t_pin = pins["tracks"][tr_key]
        assert t_pin["btc_free"] is exp_btc_free
        assert len(t_pin["hf_commit_sha"]) == 40
        assert t_pin["hf_commit_sha"] == par["tracks"][tr_key]["hf_release"]["commit_sha"]
        assert t_pin["files"]["fretnet-int8.onnx"]["sha256"] == par["tracks"][tr_key]["models"]["int8"]["sha256"]
        assert t_pin["files"]["fretnet-int8.onnx"]["size_mb"] < 8.0
        assert bench["tracks"][tr_key]["anonymous_cdn_verification"]["fretnet-int8.onnx"]["http_status"] == 200
        assert bench["tracks"][tr_key]["anonymous_cdn_verification"]["fretnet-int8.onnx"]["sha256_verified"] is True
        assert bench["tracks"][tr_key]["local_cpu_benchmark"]["int8"]["realtime_budget_ok_p95"] is True

    png_p, pdf_p = generate_fig5(out_dir=tmp_path / "figs_05")
    assert png_p.is_file() and png_p.stat().st_size > 20_000
    assert pdf_p.is_file() and pdf_p.stat().st_size > 5_000
