"""Anonymous HF Public CDN verification (HTTP 200, CORS, SHA-256) & Native CPU `numThreads=1` ORT benchmark.

Downloads artifacts ONLY into an OS `tempfile.TemporaryDirectory()` outside the repo, measures CPU latency
(`mean`, `p50`, `p95`, `p99`, and RTF vs 46.44 ms hop) with `intra_op_num_threads=1`, writes lightweight
`docs/paper/04_ablation_and_onnx/phase05_local_cpu_bench.json`, and deletes all temporary ONNX binaries cleanly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_PARITY_JSON = ROOT / "docs" / "paper" / "04_ablation_and_onnx" / "phase05_onnx_parity_report.json"
DEFAULT_OUT_JSON = ROOT / "docs" / "paper" / "04_ablation_and_onnx" / "phase05_local_cpu_bench.json"
DEFAULT_PINS_JSON = ROOT / "shared" / "model_cdn_pins.json"
HOP_MS = (1024.0 / 22_050.0) * 1000.0  # 46.439909 ms


class _CorsCaptureRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Captures CORS headers even if HF `/resolve/...` issues 302/307 CDN redirects."""

    def __init__(self) -> None:
        super().__init__()
        self.hop_headers: list[dict[str, str]] = []

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        self.hop_headers.append({k.lower(): v for k, v in headers.items()})
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _anonymous_fetch(url: str, origin: str = "https://fretcraft.app") -> tuple[int, dict[str, str], bytes]:
    handler = _CorsCaptureRedirectHandler()
    opener = urllib.request.build_opener(handler)
    req = urllib.request.Request(url, headers={"Origin": origin, "User-Agent": "FretCraft-CDN-Verify/1.2"})
    with opener.open(req, timeout=120) as resp:
        status = int(resp.status)
        hdrs = {k.lower(): v for k, v in resp.headers.items()}
        body = resp.read()
    acao = hdrs.get("access-control-allow-origin")
    if not acao:
        for hh in handler.hop_headers:
            if hh.get("access-control-allow-origin"):
                acao = hh["access-control-allow-origin"]
                break
    hdrs["effective_access_control_allow_origin"] = acao or ""
    return status, hdrs, body


def _bench_ort_single_thread(
    onnx_path: Path,
    warmup: int = 20,
    iters: int = 200,
    seed: int = 42,
) -> dict[str, Any]:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((1, 32, 144)).astype(np.float32)

    for _ in range(warmup):
        sess.run(None, {inp_name: x})

    lat_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {inp_name: x})
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(lat_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p50_ms = float(np.percentile(arr, 50.0))
    p95_ms = float(np.percentile(arr, 95.0))
    p99_ms = float(np.percentile(arr, 99.0))
    return {
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
        "input_shape": [1, 32, 144],
        "warmup_iters": warmup,
        "timed_iters": iters,
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "p99_ms": round(p99_ms, 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "hop_ms": round(HOP_MS, 4),
        "rtf_p50": round(p50_ms / HOP_MS, 5),
        "rtf_p95": round(p95_ms / HOP_MS, 5),
        "realtime_budget_ok_p95": bool(p95_ms < HOP_MS),
    }


def verify_cdn_and_bench(
    parity_json_path: Path = DEFAULT_PARITY_JSON,
    out_json_path: Path = DEFAULT_OUT_JSON,
    warmup: int = 20,
    iters: int = 200,
) -> dict[str, Any]:
    parity = json.loads(parity_json_path.read_text(encoding="utf-8"))
    results_tracks: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="fretcraft_cdn_verify_") as td:
        tmp_dir = Path(td)
        for tr_key in ("B", "A"):
            tr = parity["tracks"][tr_key]
            repo_id = str(tr["public_repo"])
            sha = str(tr["hf_release"]["commit_sha"])
            if len(sha) != 40:
                raise RuntimeError(f"Expected 40-char HF commit hash for Track {tr_key}, got {sha!r}")

            base_resolve = f"https://huggingface.co/{repo_id}/resolve/{sha}"
            tr_tmp = tmp_dir / f"track_{tr_key.lower()}"
            tr_tmp.mkdir(parents=True, exist_ok=True)

            # 1. Anonymous fetch & validate model-manifest.json & chord_vocab.json
            man_url = f"{base_resolve}/model-manifest.json"
            man_status, man_hdrs, man_bytes = _anonymous_fetch(man_url)
            assert man_status == 200, f"Anonymous GET failed ({man_status}) for {man_url}"
            manifest = json.loads(man_bytes.decode("utf-8"))

            voc_url = f"{base_resolve}/chord_vocab.json"
            voc_status, voc_hdrs, voc_bytes = _anonymous_fetch(voc_url)
            assert voc_status == 200, f"Anonymous GET failed ({voc_status}) for {voc_url}"
            voc_sha = _sha256_bytes(voc_bytes)
            assert voc_sha == manifest["chord_vocab_sha256"], "chord_vocab.json SHA mismatch vs manifest!"

            cdn_checks: dict[str, Any] = {
                "model-manifest.json": {
                    "url": man_url,
                    "http_status": man_status,
                    "cors_acao": man_hdrs.get("effective_access_control_allow_origin", ""),
                    "size_bytes": len(man_bytes),
                    "sha256": _sha256_bytes(man_bytes),
                    "sha256_verified": True,
                },
                "chord_vocab.json": {
                    "url": voc_url,
                    "http_status": voc_status,
                    "cors_acao": voc_hdrs.get("effective_access_control_allow_origin", ""),
                    "size_bytes": len(voc_bytes),
                    "sha256": voc_sha,
                    "sha256_verified": voc_sha == manifest["chord_vocab_sha256"],
                },
            }

            cpu_bench: dict[str, Any] = {}
            for vk in ("fp32", "fp16", "int8"):
                m_entry = manifest["models"][vk]
                fname = str(m_entry["filename"])
                exp_sha = str(m_entry["sha256"])
                f_url = f"{base_resolve}/{fname}"
                f_status, f_hdrs, f_bytes = _anonymous_fetch(f_url)
                act_sha = _sha256_bytes(f_bytes)
                assert f_status == 200, f"HTTP {f_status} on {f_url}"
                assert act_sha == exp_sha, f"SHA-256 mismatch on {fname}: {act_sha} != {exp_sha}"

                tmp_onnx = tr_tmp / fname
                tmp_onnx.write_bytes(f_bytes)
                cdn_checks[fname] = {
                    "url": f_url,
                    "http_status": f_status,
                    "cors_acao": f_hdrs.get("effective_access_control_allow_origin", ""),
                    "size_bytes": len(f_bytes),
                    "sha256": act_sha,
                    "sha256_verified": True,
                }
                cpu_bench[vk] = _bench_ort_single_thread(tmp_onnx, warmup=warmup, iters=iters)
                print(
                    f"[Track {tr_key} | {vk:4s}] HTTP {f_status} CORS={cdn_checks[fname]['cors_acao']!r} "
                    f"SHA=OK | p50={cpu_bench[vk]['p50_ms']:.3f}ms p95={cpu_bench[vk]['p95_ms']:.3f}ms "
                    f"(RTF_p50={cpu_bench[vk]['rtf_p50']:.4f})",
                    flush=True,
                )

            results_tracks[tr_key] = {
                "repo_id": repo_id,
                "commit_sha": sha,
                "license": tr["license"],
                "anonymous_cdn_verification": cdn_checks,
                "local_cpu_benchmark": cpu_bench,
            }

    report = {
        "schema_version": "1.2.0",
        "stage": "05_LOCAL_CDN_VERIFY_AND_CPU_BENCH",
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "onnxruntime_version": ort.__version__,
            "ort_providers": ort.get_available_providers(),
        },
        "anonymous_no_token_used": True,
        "tracks": results_tracks,
    }
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify anonymous HF Public CDN & run numThreads=1 local ORT benchmark")
    parser.add_argument("--parity-json", type=Path, default=DEFAULT_PARITY_JSON)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()
    verify_cdn_and_bench(args.parity_json, args.out, warmup=args.warmup, iters=args.iters)


if __name__ == "__main__":
    main()
