"""Central GPU Dispatcher for `johndoee32/fretcraft-gpu-trainer` (Tahap 04 — T4x2 Resumable).

Created in Tahap 03 (DRY-RUN ONLY in Tahap 03).
Routes `kaggle_stage_mode.txt` modes (`CHECK_ENV_AND_SECRET`, `04_TRAIN_TRACK_B`,
`04_TRAIN_TRACK_A`, `04_ABLATION_WINDOWS`, `04_PARETO_GRID`) to lightweight verification
or `train.trainer.run_parallel_t4x2`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

from train.distill.btc_teacher import CAUSAL_GROUP_DELAY_SAMPLES

if TYPE_CHECKING:
    from train.trainer import TrainConfig

HF_CHECKPOINT_REPO = "Jamaludinnnnm/fretcraft-checkpoints"
KERNEL_EDITOR_URL = "https://www.kaggle.com/code/johndoee32/fretcraft-gpu-trainer/edit"
LOCKED_LABELS_PERFORMED_SHA256 = "0cd9fbadb6f16762da59d821953cd017a502faa07d3590664d739dc65f8528d5"
SAMPLE_RATE_HZ = 22_050.0
HOP_SIZE_SAMPLES = 1024.0
HOP_MS = (HOP_SIZE_SAMPLES / SAMPLE_RATE_HZ) * 1000.0
EXPECTED_SHARD_FILES = (
    "shards_index.json",
    "student_sym_hann_fp16.bin",
    "student_asym_dual_hann_fp16.bin",
    "student_causal_gammatone_fp16.bin",
    "student_hybrid_asym_vqt_fp16.bin",
    "track_a_teacher_c1_2048_fp16.bin",
    "norm_stats.json",
)


def find_mounted_dir(
    filename: str,
    required_sibling: str | None = None,
    forbidden_sibling: str | None = None,
    path_contains: str | None = None,
) -> Path:
    root = Path("/kaggle/input")
    for p in sorted(root.rglob(filename)):
        parent = p.parent
        if required_sibling is not None and not (parent / required_sibling).exists():
            continue
        if forbidden_sibling is not None and (parent / forbidden_sibling).exists():
            continue
        if path_contains is not None and path_contains.lower() not in str(parent).lower():
            continue
        return parent
    raise FileNotFoundError(
        f"Could not locate {filename} under {root} "
        f"(required={required_sibling}, forbidden={forbidden_sibling}, contains={path_contains})"
    )


def find_labels_dir() -> Path:
    try:
        return find_mounted_dir(
            "labels_i16.bin",
            required_sibling="corpus_distribution_summary.csv",
            forbidden_sibling="shards_index.json",
            path_contains="fretcraft-02b-labels",
        )
    except FileNotFoundError:
        return find_mounted_dir(
            "labels_i16.bin",
            required_sibling="corpus_distribution_summary.csv",
            forbidden_sibling="shards_index.json",
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _probe_hf_token_no_leak(hf_token: str | None) -> dict[str, Any]:
    src = os.environ.get("FRETCRAFT_HF_SECRET_SOURCE", "env" if hf_token else "missing")
    err_hint = os.environ.get("FRETCRAFT_HF_SECRET_ERR", "")
    info: dict[str, Any] = {
        "hf_token_attached": bool(hf_token),
        "secret_source": src,
        "hf_user": None,
        "hf_checkpoint_repo": "Jamaludinnnnm/fretcraft-checkpoints",
        "hf_checkpoint_repo_accessible": False,
        "hf_checkpoint_repo_private": None,
    }
    if err_hint and not hf_token:
        info["secret_error_type"] = err_hint
    if not hf_token:
        return info

    headers = {"Authorization": f"Bearer {hf_token}"}
    try:
        req = urllib.request.Request("https://huggingface.co/api/whoami-v2", headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            who = json.loads(resp.read().decode("utf-8"))
        info["hf_user"] = who.get("name")
    except Exception as exc:
        info["hf_whoami_error"] = type(exc).__name__

    try:
        req_repo = urllib.request.Request(
            "https://huggingface.co/api/models/Jamaludinnnnm/fretcraft-checkpoints",
            headers=headers,
        )
        with urllib.request.urlopen(req_repo, timeout=15) as resp:
            repo = json.loads(resp.read().decode("utf-8"))
        info["hf_checkpoint_repo_accessible"] = True
        info["hf_checkpoint_repo_private"] = repo.get("private")
    except urllib.error.HTTPError as exc:
        info["hf_repo_error"] = f"HTTP_{exc.code}"
    except Exception as exc:
        info["hf_repo_error"] = type(exc).__name__
    return info


def run_check_env_and_secret(
    bundle_dir: Path,
    out_dir: Path,
    shards_dir: Path | None = None,
    labels_dir: Path | None = None,
) -> dict[str, Any]:
    bundle_checks = {
        rel: (bundle_dir / rel).exists()
        for rel in (
            "kaggle_stage_mode.txt",
            "git_commit.txt",
            "shared/split_manifest.json",
            "shared/LOCKS.json",
        )
    }
    missing_bundle = [k for k, ok in bundle_checks.items() if not ok]
    if missing_bundle:
        raise FileNotFoundError(f"Missing required bundle files under {bundle_dir}: {missing_bundle}")

    shards_dir = shards_dir or find_mounted_dir("shards_index.json", "student_asym_dual_hann_fp16.bin")
    labels_dir = labels_dir or find_labels_dir()
    print(f"Resolved shards_dir={shards_dir}", flush=True)
    print(f"Resolved labels_dir={labels_dir}", flush=True)

    shard_files = {
        fname: (shards_dir / fname).stat().st_size if (shards_dir / fname).exists() else None
        for fname in EXPECTED_SHARD_FILES
    }
    missing_shards = [k for k, sz in shard_files.items() if sz is None]
    if missing_shards:
        raise FileNotFoundError(f"Missing expected shard files under {shards_dir}: {missing_shards}")

    labels_path = labels_dir / "labels_i16.bin"
    csv_path = labels_dir / "corpus_distribution_summary.csv"
    if not labels_path.exists() or not csv_path.exists():
        raise FileNotFoundError(f"Missing labels artifacts under {labels_dir}")

    labels_sha256 = _sha256_file(labels_path)
    if labels_sha256 != LOCKED_LABELS_PERFORMED_SHA256:
        raise RuntimeError(
            f"labels_i16.bin SHA-256 mismatch: got {labels_sha256}, expected {LOCKED_LABELS_PERFORMED_SHA256}"
        )

    shards_idx = json.loads((shards_dir / "shards_index.json").read_text(encoding="utf-8"))
    torch_info: dict[str, Any] = {"installed": False}
    try:
        import torch  # type: ignore

        torch_info = {
            "installed": True,
            "version": str(torch.__version__),
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        }
    except Exception as exc:
        torch_info["error"] = type(exc).__name__

    hf_info = _probe_hf_token_no_leak(os.environ.get("HF_TOKEN", "").strip() or None)
    report: dict[str, Any] = {
        "mode": "CHECK_ENV_AND_SECRET",
        "git_commit": (bundle_dir / "git_commit.txt").read_text(encoding="utf-8").strip(),
        "bundle_dir": str(bundle_dir),
        "shards_dir": str(shards_dir),
        "labels_dir": str(labels_dir),
        "bundle_checks": bundle_checks,
        "shard_files_bytes": shard_files,
        "shards_num_clips": len(shards_idx.get("clips", [])),
        "labels_i16_bytes": labels_path.stat().st_size,
        "labels_i16_sha256": labels_sha256,
        "labels_sha256_verified": True,
        "torch": torch_info,
        "hf_secret": hf_info,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "env_secret_check.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def require_hf_token_write_guard(repo_id: str = HF_CHECKPOINT_REPO, out_dir: Path = Path("/kaggle/working")) -> dict[str, Any]:
    """Hard guard ensuring HF_TOKEN exists with write access before burning GPU compute."""
    tok = os.environ.get("HF_TOKEN", "").strip()
    src = os.environ.get("FRETCRAFT_HF_SECRET_SOURCE", "missing")
    block_reason: str | None = None
    hf_user: str | None = None
    hf_role: str | None = None
    repo_private: bool | None = None

    if not tok:
        block_reason = f"HF_TOKEN tidak ditemukan (source={src}, err={os.environ.get('FRETCRAFT_HF_SECRET_ERR', 'unset')})."
    else:
        headers = {"Authorization": f"Bearer {tok}"}
        try:
            with urllib.request.urlopen(
                urllib.request.Request("https://huggingface.co/api/whoami-v2", headers=headers), timeout=15
            ) as resp:
                who = json.loads(resp.read().decode("utf-8"))
            hf_user = who.get("name")
            hf_role = (who.get("auth") or {}).get("accessToken", {}).get("role")
            if hf_role == "read":
                block_reason = f"HF_TOKEN untuk akun '{hf_user}' hanya berizin 'read', bukan 'write'."
        except Exception as exc:
            block_reason = f"Gagal verifikasi HF_TOKEN ({type(exc).__name__})."

        if block_reason is None:
            try:
                with urllib.request.urlopen(
                    urllib.request.Request(f"https://huggingface.co/api/models/{repo_id}", headers=headers), timeout=15
                ) as resp:
                    repo = json.loads(resp.read().decode("utf-8"))
                repo_private = repo.get("private")
            except urllib.error.HTTPError as exc:
                block_reason = f"Repo HF Private '{repo_id}' gagal diakses (HTTP {exc.code})."
            except Exception as exc:
                block_reason = f"Gagal akses repo HF Private '{repo_id}' ({type(exc).__name__})."

        if block_reason is None:
            try:
                from huggingface_hub import HfApi  # type: ignore

                HfApi(token=tok).create_repo(
                    repo_id=repo_id,
                    repo_type="model",
                    private=(repo_id == HF_CHECKPOINT_REPO),
                    exist_ok=True,
                )
            except ImportError:
                pass
            except Exception as exc:
                block_reason = f"HF_TOKEN gagal uji izin write ke '{repo_id}' ({type(exc).__name__})."

    if block_reason is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "hf_guard_blocked.json").write_text(
            json.dumps(
                {
                    "blocked": True,
                    "reason": block_reason,
                    "hf_secret_source": src,
                    "hf_repo_id": repo_id,
                    "editor_url": KERNEL_EDITOR_URL,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"HALT GPU GUARD: {block_reason} | Editor: {KERNEL_EDITOR_URL}",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(2)

    return {
        "blocked": False,
        "hf_secret_source": src,
        "hf_user": hf_user,
        "hf_role": hf_role or "write",
        "hf_repo_id": repo_id,
        "hf_repo_private": repo_private,
    }


def ensure_gpu_runtime_deps(bundle_dir: Path, require_onnx: bool = False) -> None:
    """Installs missing Python evaluation/HF/ONNX deps and builds `fretcraft_core` PyO3 wheel once per session."""
    needed: list[str] = []
    deps: list[tuple[str, str]] = [
        ("mir_eval", "mir_eval>=0.8"),
        ("safetensors", "safetensors>=0.4"),
        ("huggingface_hub", "huggingface_hub>=0.25"),
        ("scipy", "scipy>=1.11"),
    ]
    if require_onnx:
        deps.extend(
            [
                ("onnx", "onnx>=1.16"),
                ("onnxruntime", "onnxruntime>=1.18"),
            ]
        )
    for mod, pkg in deps:
        try:
            __import__(mod)
        except ImportError:
            needed.append(pkg)
    if needed:
        print(f"Installing runtime deps: {needed}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *needed], check=True)

    try:
        import fretcraft_core  # type: ignore

        if int(fretcraft_core.NUM_CHORD_STATES) == 133:
            return
    except Exception:
        pass

    env = os.environ.copy()
    cargo_bin = Path.home() / ".cargo" / "bin"
    env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
    if shutil.which("cargo", path=env["PATH"]) is None:
        print("Installing minimal Rust toolchain for fretcraft_core...", flush=True)
        subprocess.run(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable",
            shell=True,
            env=env,
            check=True,
        )
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "maturin>=1.7"], env=env, check=True)

    code_tmp = Path("/tmp/code_04a")
    target_tmp = Path("/tmp/cargo_target_04a")
    wheels_tmp = Path("/tmp/wheels_04a")
    shutil.rmtree(code_tmp, ignore_errors=True)
    shutil.rmtree(target_tmp, ignore_errors=True)
    shutil.rmtree(wheels_tmp, ignore_errors=True)
    shutil.copytree(bundle_dir, code_tmp)
    wheels_tmp.mkdir(parents=True, exist_ok=True)
    env["CARGO_TARGET_DIR"] = str(target_tmp)
    try:
        subprocess.run(
            [
                "maturin",
                "build",
                "--release",
                "--manifest-path",
                str(code_tmp / "crates" / "fretcraft-py" / "Cargo.toml"),
                "--interpreter",
                sys.executable,
                "--out",
                str(wheels_tmp),
            ],
            env=env,
            check=True,
        )
        whl = sorted(wheels_tmp.glob("fretcraft_core-*.whl"))[-1]
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", str(whl)],
            env=env,
            check=True,
        )
        importlib.invalidate_caches()
        subprocess.run(
            [sys.executable, "-c", "import fretcraft_core; assert int(fretcraft_core.NUM_CHORD_STATES) == 133"],
            env=env,
            check=True,
        )
        import fretcraft_core  # type: ignore

        assert int(fretcraft_core.NUM_CHORD_STATES) == 133
        print(f"Built & installed fretcraft_core wheel: {whl.name}", flush=True)
    finally:
        shutil.rmtree(code_tmp, ignore_errors=True)
        shutil.rmtree(target_tmp, ignore_errors=True)
        shutil.rmtree(wheels_tmp, ignore_errors=True)


def _export_metrics_csv(metrics_jsonl: Path, csv_out: Path) -> None:
    if not metrics_jsonl.exists():
        return
    rows = [json.loads(ln) for ln in metrics_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not rows:
        return
    cols = list(rows[0].keys())
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _compact_decoder_view(dec_out: dict[str, Any], is_p3: bool = False) -> dict[str, Any]:
    keys = ("root", "majmin", "mirex", "triads", "sevenths", "spurious_changes_per_min", "est_changes_per_min", "eval_duration_sec", "num_tracks")
    if is_p3:
        out: dict[str, Any] = {}
        for mk, d in dec_out.items():
            row = {k: round(float(d[k]), 6) if isinstance(d.get(k), float) else d.get(k) for k in keys if k in d}
            if "spurious_changes_reduction_vs_raw" in d:
                row["spurious_changes_reduction_vs_raw"] = round(float(d["spurious_changes_reduction_vs_raw"]), 6)
            out[mk] = row
        return out

    out_p1: dict[str, Any] = {}
    for mk, p1 in dec_out.items():
        st_view: dict[str, Any] = {}
        for st in ("comp", "solo", "all"):
            m = p1["summary"][st]["mean"]
            st_view[st] = {k: round(float(m[k]), 6) for k in keys if k in m}
        frag = p1.get("fragmentation_reduction", {})
        out_p1[mk] = {
            **st_view,
            "fragmentation_reduction_comp": (
                round(float(frag["comp"]["spurious_changes_reduction"]), 6) if "comp" in frag else None
            ),
            "fragmentation_reduction_all": (
                round(float(frag["all"]["spurious_changes_reduction"]), 6) if "all" in frag else None
            ),
            "gate_check_comp": p1.get("gate_check"),
        }
    return out_p1


def run_04a_calibrate_fold0(
    bundle_dir: Path,
    shards_dir: Path,
    labels_dir: Path,
    out_dir: Path,
    hf_guard_info: dict[str, Any],
    work_root: Path | None = None,
    config_overrides: dict[str, Any] | None = None,
    force_parallel_subprocesses: bool = False,
) -> dict[str, Any]:
    import dataclasses
    import torch
    from train.trainer import run_parallel_t4x2

    t0 = time.monotonic()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]

    manifest_p = bundle_dir / "shared" / "split_manifest.json"
    norm_p = shards_dir / "norm_stats.json"
    if not norm_p.exists():
        norm_p = bundle_dir / "shared" / "norm_stats.json"

    configs = build_configs_for_mode("04A_CALIBRATE_FOLD0")
    if config_overrides:
        configs = [dataclasses.replace(c, **config_overrides) for c in configs]

    active_work = Path(work_root) if work_root is not None else (Path(tempfile.gettempdir()) / "fretcraft_04a_work")
    shutil.rmtree(active_work, ignore_errors=True)
    active_work.mkdir(parents=True, exist_ok=True)

    try:
        summaries = run_parallel_t4x2(
            configs=configs,
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            manifest_path=manifest_p,
            norm_stats_path=norm_p,
            out_root=active_work,
            force_parallel_subprocesses=force_parallel_subprocesses,
        )
        wall_sec = float(time.monotonic() - t0)

        out_dir.mkdir(parents=True, exist_ok=True)
        csv_map = {
            "fold_00_sw1.0": "phase04a_fold0_metrics_sw10.csv",
            "fold_00_sw0.5": "phase04a_fold0_metrics_sw05.csv",
        }
        runs_report: dict[str, Any] = {}
        for s in summaries:
            rid = str(s["run_id"])
            if rid in csv_map:
                _export_metrics_csv(active_work / rid / "metrics.jsonl", out_dir / csv_map[rid])
            fe = s.get("final_full_eval", {})
            runs_report[rid] = {
                "synth_loss_weight": s["synth_loss_weight"],
                "param_count": s["param_count"],
                "gpu_name": s.get("gpu_name"),
                "peak_vram_mb": s.get("peak_vram_mb"),
                "epochs_completed": s.get("epochs_completed"),
                "early_stopped": s.get("early_stopped"),
                "safe_stopped": s.get("safe_stopped"),
                "mean_epoch_sec": s.get("mean_epoch_sec"),
                "mean_step_ms": s.get("mean_step_ms"),
                "elapsed_sec": s.get("elapsed_sec"),
                "best_score": s.get("best_score"),
                "hf_prefix": s.get("hf_prefix"),
                "hf_backup": s.get("hf_backup"),
                "labels_sha256": s.get("labels_sha256"),
                "calibrated_temperatures": fe.get("calibrated_temperatures"),
                "val_ece_before": fe.get("val_ece_before"),
                "val_ece_after": fe.get("val_ece_after"),
                "test_ece_before": fe.get("test_ece_before"),
                "test_ece_after": fe.get("test_ece_after"),
                "test_fold0": _compact_decoder_view(fe.get("test_decoders", {}), is_p3=False),
                "p3_isolated_guitar_chords": _compact_decoder_view(fe.get("p3_isolated_guitar_chords", {}), is_p3=True),
            }

        def _score_tuple(rid: str) -> tuple[float, float, float]:
            r = runs_report[rid]
            hsmm_comp = r["test_fold0"].get("mode_b_hsmm", {}).get("comp", {})
            p3_hsmm = r["p3_isolated_guitar_chords"].get("mode_b_hsmm", {})
            return (
                float(hsmm_comp.get("majmin", 0.0)),
                float(hsmm_comp.get("sevenths", 0.0)),
                float(p3_hsmm.get("majmin", 0.0)),
            )

        winner_id = max(runs_report.keys(), key=_score_tuple)
        # Actual wall hours per fold/pair -> project Phase 04B (21 total runs across 11 T4x2 pairs or sequential)
        pair_wall_hours = wall_sec / 3600.0
        n_pairs_04b = 11  # 6 Track B (3 pairs) + 3 Window Ablation (2 pairs) + 6 Track A (3 pairs) + 1 P2 + 5 Pareto (3 pairs)
        elapsed_vals = [float(r["elapsed_sec"]) for r in runs_report.values()]
        single_run_hours = (sum(elapsed_vals) / max(len(elapsed_vals), 1)) / 3600.0
        est_wall_hours_04b = (n_pairs_04b * pair_wall_hours) if n_gpus >= 2 else (21 * single_run_hours)

        report = {
            "schema_version": "1.2.0",
            "stage": "04A_CALIBRATE_FOLD0",
            "git_commit": (bundle_dir / "git_commit.txt").read_text(encoding="utf-8").strip(),
            "hardware": {
                "cuda_device_count": n_gpus,
                "gpu_names": gpu_names,
                "parallel_t4x2_active": n_gpus >= 2,
                "torch_version": str(torch.__version__),
                "cuda_version": str(torch.version.cuda),
            },
            "hf_guard": hf_guard_info,
            "wall_sec_total": round(wall_sec, 2),
            "wall_hours_total": round(wall_sec / 3600.0, 4),
            "runs": runs_report,
            "winner_run_id": winner_id,
            "winner_synth_loss_weight": runs_report[winner_id]["synth_loss_weight"],
            "phase04b_real_projection": {
                "measured_pair_wall_hours": round(pair_wall_hours, 4),
                "measured_single_run_hours": round(single_run_hours, 4),
                "planned_04b_runs": 21,
                "planned_04b_t4x2_pairs": n_pairs_04b,
                "projected_04b_session_hours": round(est_wall_hours_04b, 2),
                "kaggle_weekly_gpu_quota_hours": 30.0,
                "fits_single_week_quota": bool(est_wall_hours_04b <= 30.0),
            },
        }
        (out_dir / "phase04a_fold0_calibration_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps({"stage": "04A", "winner": winner_id, "wall_sec": report["wall_sec_total"], "projected_04b_hours": report["phase04b_real_projection"]["projected_04b_session_hours"]}, indent=2), flush=True)
        return report
    finally:
        shutil.rmtree(active_work, ignore_errors=True)
        shutil.rmtree(Path(tempfile.gettempdir()) / "fretcraft_work", ignore_errors=True)


def run_04b1_trackb_6fold_and_p2(
    bundle_dir: Path,
    shards_dir: Path,
    labels_dir: Path,
    out_dir: Path,
    hf_guard_info: dict[str, Any],
    work_root: Path | None = None,
    config_overrides: dict[str, Any] | None = None,
    fold0_local_ckpt_dir: Path | None = None,
    force_parallel_subprocesses: bool = False,
) -> dict[str, Any]:
    """Tahap 04B-1: Re-eval `fold_00` + parallel `T4x2` training of `fold_01..fold_05` + `P2_LPO` + P3 fix."""
    import dataclasses
    import numpy as np
    import torch
    from train.eval.audit_gate import aggregate_track_scores, evaluate_p1_lopo
    from train.trainer import (
        TrainConfig,
        compute_quality_confusion_summary,
        reeval_existing_checkpoint,
        run_parallel_t4x2,
    )

    os.environ["FRETCRAFT_SESSION_START_UNIX"] = str(time.time())
    t0 = time.monotonic()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]

    manifest_p = bundle_dir / "shared" / "split_manifest.json"
    norm_p = shards_dir / "norm_stats.json"
    if not norm_p.exists():
        norm_p = bundle_dir / "shared" / "norm_stats.json"

    active_work = Path(work_root) if work_root is not None else (Path(tempfile.gettempdir()) / "fretcraft_04b1_work")
    shutil.rmtree(active_work, ignore_errors=True)
    active_work.mkdir(parents=True, exist_ok=True)

    # Langkah 0: Re-evaluate Phase 04A winning `fold_00_sw0.5` checkpoint without re-training
    f0_cfg = TrainConfig(
        run_id="fold_00",
        track="B",
        window_name="asym_dual_hann",
        window_len=32,
        lookahead=2,
        protocol="P1_LOPO",
        fold_id="fold_00",
        batch_size=256,
        eval_batch_size=512,
        synth_loss_weight=0.5,
        preload_ram=True,
        hf_repo_id=HF_CHECKPOINT_REPO,
        hf_run_prefix="phase04b1_trackb/fold_00",
        enable_hf_backup=True,
        run_final_full_eval=True,
        keep_local_weights=False,
        seed=42,
    )
    if config_overrides:
        allowed_f0 = {k: v for k, v in config_overrides.items() if hasattr(f0_cfg, k)}
        f0_cfg = dataclasses.replace(f0_cfg, **allowed_f0)

    try:
        print("=== TAHAP 04B-1 LANGKAH 0: Re-evaluasi fold_00_sw0.5 + Fix P3 ===", flush=True)
        fold0_summary = reeval_existing_checkpoint(
            cfg=f0_cfg,
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            manifest_path=manifest_p,
            norm_stats_path=norm_p,
            out_dir=active_work / "fold_00",
            source_hf_prefix="phase04a_calibrate/fold_00_sw0.5",
            local_source_dir=fold0_local_ckpt_dir,
        )

        # Langkah 1-3: 3 Parallel Pairs on T4x2 (`fold_01||fold_02`, `fold_03||fold_04`, `fold_05||p2_lpo_fold_00`)
        train_cfgs = build_configs_for_mode("04B1_TRACKB_6FOLD_AND_P2")
        if config_overrides:
            train_cfgs = [dataclasses.replace(c, **config_overrides) for c in train_cfgs]

        print("=== TAHAP 04B-1 LANGKAH 1-3: Training Paralel T4x2 (5 Fold P1 + P2 LPO) ===", flush=True)
        trained_summaries = run_parallel_t4x2(
            configs=train_cfgs,
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            manifest_path=manifest_p,
            norm_stats_path=norm_p,
            out_root=active_work,
            force_parallel_subprocesses=force_parallel_subprocesses,
        )
        all_summaries = [fold0_summary, *trained_summaries]
        wall_sec = float(time.monotonic() - t0)
        return _write_trackb_6fold_outputs(
            all_summaries=all_summaries,
            active_work=active_work,
            out_dir=out_dir,
            bundle_dir=bundle_dir,
            hf_guard_info=hf_guard_info,
            stage_name="04B1_TRACKB_6FOLD_AND_P2",
            locked_config={
                "track": "B",
                "window_name": "asym_dual_hann",
                "window_len": 32,
                "lookahead": 2,
                "synth_loss_weight": 0.5,
                "batch_size": 256,
                "lr": 1.5e-3,
                "frame_stride": 2,
                "random_stride_phase": True,
                "gpu_augment": True,
                "num_workers": 0,
            },
            wall_sec=wall_sec,
            n_gpus=n_gpus,
            gpu_names=gpu_names,
            summary_filename="phase04b1_trackb_summary.json",
            p1_table_filename="phase04b1_trackb_p1_table.csv",
            epoch_csv_filename="phase04b1_trackb_epoch_metrics.csv",
            include_power5_diag=False,
        )
    finally:
        shutil.rmtree(active_work, ignore_errors=True)
        shutil.rmtree(Path(tempfile.gettempdir()) / "fretcraft_work", ignore_errors=True)


def _write_trackb_6fold_outputs(
    all_summaries: list[dict[str, Any]],
    active_work: Path,
    out_dir: Path,
    bundle_dir: Path,
    hf_guard_info: dict[str, Any],
    stage_name: str,
    locked_config: dict[str, Any],
    wall_sec: float,
    n_gpus: int,
    gpu_names: list[str],
    summary_filename: str,
    p1_table_filename: str,
    epoch_csv_filename: str,
    include_power5_diag: bool = False,
    decoder_keys: tuple[str, ...] = ("mode_a_raw", "live_lv1", "live_lv2", "live_lv4", "mode_b_hsmm"),
    epoch_summaries: list[dict[str, Any]] | None = None,
    extra_summary_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Shared 6-fold P1 LOPO + P2 LPO + P3 Zero-Shot + 12x12 CM aggregator writing strictly 3 light files."""
    import numpy as np
    import torch
    from train.eval.audit_gate import aggregate_track_scores, evaluate_p1_lopo
    from train.trainer import compute_quality_confusion_summary

    out_dir.mkdir(parents=True, exist_ok=True)
    epoch_rows: list[dict[str, Any]] = []
    for s in (epoch_summaries if epoch_summaries is not None else all_summaries):
        rid = str(s["run_id"])
        m_path = active_work / rid / "metrics.jsonl"
        if m_path.exists():
            for ln in m_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                row = json.loads(ln)
                epoch_rows.append(
                    {
                        "run_id": rid,
                        "protocol": s.get("protocol", "P1_LOPO"),
                        "fold_id": s.get("fold_id", "fold_00"),
                        **row,
                    }
                )
    epoch_csv_path = out_dir / epoch_csv_filename
    if epoch_rows:
        cols: list[str] = []
        for r in epoch_rows:
            for k in r.keys():
                if k not in cols:
                    cols.append(k)
        with epoch_csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, restval="")
            w.writeheader()
            w.writerows(epoch_rows)

    p1_runs = [s for s in all_summaries if s.get("protocol", "P1_LOPO") == "P1_LOPO"]
    p2_runs = [s for s in all_summaries if s.get("protocol") == "P2_LPO"]

    p1_by_decoder: dict[str, Any] = {}
    raw_p1_tracks = {
        str(s["fold_id"]): s["final_full_eval"]["per_track_scores"]["mode_a_raw"]
        for s in p1_runs
        if s.get("final_full_eval", {}).get("per_track_scores", {}).get("mode_a_raw")
    }
    for mk in decoder_keys:
        fold_tracks = {
            str(s["fold_id"]): s["final_full_eval"]["per_track_scores"][mk]
            for s in p1_runs
            if s.get("final_full_eval", {}).get("per_track_scores", {}).get(mk)
        }
        if fold_tracks:
            p1_by_decoder[mk] = evaluate_p1_lopo(
                fold_tracks,
                raw_argmax_fold_scores=raw_p1_tracks if mk != "mode_a_raw" else None,
            )

    cm_12_agg: dict[str, Any] = {}
    for cm_key in ("mode_b_hsmm_comp", "mode_b_hsmm_all", "mode_a_raw_comp"):
        acc = np.zeros((12, 12), dtype=np.int64)
        for s in p1_runs:
            cm_obj = s.get("final_full_eval", {}).get("confusion_matrix_12x12", {}).get(cm_key)
            if cm_obj and "raw_counts" in cm_obj:
                acc += np.asarray(cm_obj["raw_counts"], dtype=np.int64)
        cm_12_agg[cm_key] = compute_quality_confusion_summary(acc)

    p2_summary: dict[str, Any] = {}
    if p2_runs:
        p2s = p2_runs[0]
        fe2 = p2s.get("final_full_eval", {})
        p2_summary = {
            "run_id": p2s["run_id"],
            "epochs_completed": p2s.get("epochs_completed"),
            "elapsed_sec": p2s.get("elapsed_sec"),
            "calibrated_temperatures": fe2.get("calibrated_temperatures"),
            "test_ece_before": fe2.get("test_ece_before"),
            "test_ece_after": fe2.get("test_ece_after"),
            "decoders": _compact_decoder_view(fe2.get("test_decoders", {}), is_p3=False),
        }

    p3_per_fold: dict[str, Any] = {}
    p3_6fold_mean_std: dict[str, Any] = {}
    p3_metrics_keys = (
        "root",
        "majmin",
        "mirex",
        "triads",
        "sevenths",
        "spurious_changes_per_min",
        "est_changes_per_min",
        "spurious_changes_reduction_vs_raw",
        "eval_duration_sec",
        "num_tracks",
    )
    for s in all_summaries:
        rid = str(s["run_id"])
        p3_d = s.get("final_full_eval", {}).get("p3_isolated_guitar_chords", {})
        if p3_d:
            p3_per_fold[rid] = _compact_decoder_view(p3_d, is_p3=True)
    for mk in decoder_keys:
        vals_list = [
            p3_per_fold[str(s["run_id"])][mk]
            for s in p1_runs
            if str(s["run_id"]) in p3_per_fold and mk in p3_per_fold[str(s["run_id"])]
        ]
        if vals_list:
            m_d, s_d = {}, {}
            for k in p3_metrics_keys:
                arr = np.array([float(v.get(k, 0.0)) for v in vals_list], dtype=np.float64)
                m_d[k] = round(float(np.mean(arr)), 6)
                s_d[k] = round(float(np.std(arr, ddof=1 if len(arr) > 1 else 0)), 6)
            p3_6fold_mean_std[mk] = {"mean": m_d, "std": s_d}

    table_rows: list[dict[str, Any]] = []
    t_cols = ("root", "majmin", "mirex", "triads", "sevenths", "tetrads", "spurious_changes_per_min", "est_changes_per_min")
    for mk, p1_res in p1_by_decoder.items():
        frag_map = p1_res.get("fragmentation_reduction", {})
        for st in ("comp", "solo", "all"):
            for fid, fvals in sorted(p1_res["per_fold"].items()):
                row = {"protocol": "P1_LOPO", "decoder": mk, "style": st, "fold": fid}
                for k in t_cols:
                    row[k] = round(float(fvals[st][k]), 6)
                raw_f = raw_p1_tracks.get(fid, {}).get(st, []) if mk != "mode_a_raw" else None
                if raw_f is not None:
                    raw_sp = max(float(aggregate_track_scores(raw_f)["spurious_changes_per_min"]), 1e-9)
                    row["frag_reduction_vs_mode_a"] = round(float(1.0 - fvals[st]["spurious_changes_per_min"] / raw_sp), 6)
                else:
                    row["frag_reduction_vs_mode_a"] = 0.0
                table_rows.append(row)
            for stat_name in ("mean", "std"):
                m_row = {"protocol": "P1_LOPO", "decoder": mk, "style": st, "fold": stat_name}
                for k in t_cols:
                    m_row[k] = round(float(p1_res["summary"][st][stat_name][k]), 6)
                m_row["frag_reduction_vs_mode_a"] = (
                    round(float(frag_map[st]["spurious_changes_reduction"]), 6)
                    if (stat_name == "mean" and st in frag_map)
                    else (0.0 if stat_name == "mean" else "")
                )
                table_rows.append(m_row)

    if p2_summary:
        for mk, p2_dec in p2_summary["decoders"].items():
            for st in ("comp", "solo", "all"):
                if st not in p2_dec:
                    continue
                row = {"protocol": "P2_LPO", "decoder": mk, "style": st, "fold": "p2_fold_00"}
                for k in t_cols:
                    row[k] = round(float(p2_dec[st].get(k, 0.0)), 6)
                row["frag_reduction_vs_mode_a"] = p2_dec.get(f"fragmentation_reduction_{st}", 0.0 if mk == "mode_a_raw" else "")
                table_rows.append(row)

    for mk, p3_stat in p3_6fold_mean_std.items():
        for stat_name in ("mean", "std"):
            row = {"protocol": "P3_ZeroShot", "decoder": mk, "style": "isolated", "fold": stat_name}
            for k in t_cols:
                row[k] = p3_stat[stat_name].get(k, 0.0)
            row["frag_reduction_vs_mode_a"] = p3_stat[stat_name].get("spurious_changes_reduction_vs_raw", 0.0)
            table_rows.append(row)

    p1_csv_path = out_dir / p1_table_filename
    if table_rows:
        t_fields = ["protocol", "decoder", "style", "fold", *t_cols, "frag_reduction_vs_mode_a"]
        with p1_csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=t_fields)
            w.writeheader()
            w.writerows(table_rows)

    per_run_tel: dict[str, Any] = {}
    for s in all_summaries:
        fe = s.get("final_full_eval", {})
        cm_d = _extract_cm_diagnostics(fe.get("confusion_matrix_12x12", {}).get("mode_b_hsmm_comp"))
        entry: dict[str, Any] = {
            "protocol": s.get("protocol"),
            "fold_id": s.get("fold_id"),
            "param_count": s.get("param_count"),
            "gpu_name": s.get("gpu_name"),
            "peak_vram_mb": s.get("peak_vram_mb"),
            "epochs_completed": s.get("epochs_completed"),
            "run_completed": s.get("run_completed"),
            "early_stopped": s.get("early_stopped"),
            "safe_stopped": s.get("safe_stopped"),
            "mean_epoch_sec": s.get("mean_epoch_sec"),
            "mean_step_ms": s.get("mean_step_ms"),
            "elapsed_sec": s.get("elapsed_sec"),
            "reused_from_hf_prefix": s.get("reused_from_hf_prefix"),
            "hf_prefix": s.get("hf_prefix"),
            "hf_backup": s.get("hf_backup"),
            "calibrated_temperatures": fe.get("calibrated_temperatures"),
            "val_ece_before": fe.get("val_ece_before"),
            "val_ece_after": fe.get("val_ece_after"),
            "test_ece_before": fe.get("test_ece_before"),
            "test_ece_after": fe.get("test_ece_after"),
        }
        if include_power5_diag:
            entry["power5_to_maj_rate"] = cm_d["power5_to_maj_rate"]
            entry["power5_support_frames"] = cm_d["power5_support_frames"]
            entry["power5_to_maj_frames"] = cm_d["power5_to_maj_frames"]
        per_run_tel[str(s["run_id"])] = entry

    summary_obj: dict[str, Any] = {
        "schema_version": "1.2.0",
        "stage": stage_name,
        "git_commit": (bundle_dir / "git_commit.txt").read_text(encoding="utf-8").strip(),
        "hardware": {
            "cuda_device_count": n_gpus,
            "gpu_names": gpu_names,
            "parallel_t4x2_active": n_gpus >= 2,
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
        },
        "hf_guard": hf_guard_info,
        "locked_config": locked_config,
        "wall_sec_total": round(wall_sec, 2),
        "wall_hours_total": round(wall_sec / 3600.0, 4),
        "per_run_telemetry": per_run_tel,
        "p1_lopo_6fold": p1_by_decoder,
        "p1_confusion_matrix_12x12": cm_12_agg,
        "p2_lpo": p2_summary,
        "p3_zero_shot": {
            "p1_6fold_mean_std": p3_6fold_mean_std,
            "per_run": p3_per_fold,
        },
    }
    if include_power5_diag:
        cm_global = _extract_cm_diagnostics(cm_12_agg.get("mode_b_hsmm_comp"))
        summary_obj["power5_diagnostics_comp"] = {
            "overall_power5_support_frames": cm_global["power5_support_frames"],
            "overall_power5_to_maj_frames": cm_global["power5_to_maj_frames"],
            "overall_power5_to_maj_rate": cm_global["power5_to_maj_rate"],
            "power5_f1_overall": cm_global["per_class_f1"].get("5"),
            "fold_02_power5_to_maj_rate": per_run_tel.get("fold_02", {}).get("power5_to_maj_rate"),
        }
    if extra_summary_fields:
        summary_obj.update(extra_summary_fields)

    (out_dir / summary_filename).write_text(
        json.dumps(summary_obj, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "stage": stage_name,
                "wall_hours": summary_obj["wall_hours_total"],
                "p1_hsmm_comp_gate_passed": p1_by_decoder.get("mode_b_hsmm", {}).get("gate_check", {}).get("passed"),
                "p1_hsmm_comp_majmin": p1_by_decoder.get("mode_b_hsmm", {}).get("summary", {}).get("comp", {}).get("mean", {}).get("majmin"),
                "p3_hsmm_majmin": p3_6fold_mean_std.get("mode_b_hsmm", {}).get("mean", {}).get("majmin"),
            },
            indent=2,
        ),
        flush=True,
    )
    return summary_obj


def run_04b3_trackb_hybrid_vqt_6fold(
    bundle_dir: Path,
    shards_dir: Path,
    labels_dir: Path,
    out_dir: Path,
    hf_guard_info: dict[str, Any],
    work_root: Path | None = None,
    config_overrides: dict[str, Any] | None = None,
    reused_local_ckpt_dirs: dict[str, Path] | None = None,
    force_parallel_subprocesses: bool = False,
) -> dict[str, Any]:
    """Tahap 04B-3: Jalur B Cleanroom 6-Fold (`hybrid_asym_vqt`, `W=32`, `L_a=2`, `quality_weights['5']=1.35`)."""
    import dataclasses
    import torch
    from train.trainer import TrainConfig, reeval_existing_checkpoint, run_parallel_t4x2

    os.environ["FRETCRAFT_SESSION_START_UNIX"] = str(time.time())
    t0 = time.monotonic()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]

    manifest_p = bundle_dir / "shared" / "split_manifest.json"
    norm_p = shards_dir / "norm_stats.json"
    if not norm_p.exists():
        norm_p = bundle_dir / "shared" / "norm_stats.json"

    active_work = Path(work_root) if work_root is not None else (Path(tempfile.gettempdir()) / "fretcraft_04b3_work")
    shutil.rmtree(active_work, ignore_errors=True)
    active_work.mkdir(parents=True, exist_ok=True)
    q_weights = {"5": 1.35}

    try:
        # Langkah 0: Re-evaluate Phase 04B-2 `hybrid_asym_vqt` (`fold_00` & `fold_05`) without re-training
        print("=== TAHAP 04B-3 LANGKAH 0: Re-evaluasi hybrid_asym_vqt (fold_00 & fold_05) dari 04B-2 ===", flush=True)
        reused_summaries: dict[str, dict[str, Any]] = {}
        hf_src_map = {
            "fold_00": "phase04b2_ablations/win_hybrid_asym_vqt_w32_la2_fold00",
            "fold_05": "phase04b2_ablations/win_hybrid_asym_vqt_w32_la2_fold05",
        }
        for fid, src_prefix in hf_src_map.items():
            r_cfg = TrainConfig(
                run_id=fid,
                track="B",
                window_name="hybrid_asym_vqt",
                window_len=32,
                lookahead=2,
                protocol="P1_LOPO",
                fold_id=fid,
                batch_size=256,
                eval_batch_size=512,
                synth_loss_weight=0.5,
                quality_class_weights=q_weights,
                preload_ram=True,
                live_lags=(1, 2, 4),
                hf_repo_id=HF_CHECKPOINT_REPO,
                hf_run_prefix=f"phase04b3_trackb_vqt/{fid}",
                enable_hf_backup=True,
                run_final_full_eval=True,
                keep_local_weights=False,
                seed=42,
            )
            if config_overrides:
                allowed = {k: v for k, v in config_overrides.items() if hasattr(r_cfg, k)}
                r_cfg = dataclasses.replace(r_cfg, **allowed)
            local_src = reused_local_ckpt_dirs.get(fid) if reused_local_ckpt_dirs else None
            reused_summaries[fid] = reeval_existing_checkpoint(
                cfg=r_cfg,
                shards_dir=shards_dir,
                labels_dir=labels_dir,
                manifest_path=manifest_p,
                norm_stats_path=norm_p,
                out_dir=active_work / fid,
                source_hf_prefix=src_prefix,
                local_source_dir=local_src,
            )

        # Langkah 1-3: Train `fold_01||fold_02`, `fold_03||fold_04`, `p2_lpo_fold_00`
        train_cfgs = build_configs_for_mode("04B3_TRACKB_HYBRID_VQT_6FOLD")
        if config_overrides:
            train_cfgs = [
                dataclasses.replace(c, **{k: v for k, v in config_overrides.items() if hasattr(c, k)})
                for c in train_cfgs
            ]
        print("=== TAHAP 04B-3 LANGKAH 1-3: Training hybrid_asym_vqt (4 Fold P1 + P2 LPO) + Quality-5 Weight ===", flush=True)
        trained_summaries = run_parallel_t4x2(
            configs=train_cfgs,
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            manifest_path=manifest_p,
            norm_stats_path=norm_p,
            out_root=active_work,
            force_parallel_subprocesses=force_parallel_subprocesses,
        )
        by_id = {str(s["run_id"]): s for s in trained_summaries}
        by_id["fold_00"] = reused_summaries["fold_00"]
        by_id["fold_05"] = reused_summaries["fold_05"]
        ordered_ids = ["fold_00", "fold_01", "fold_02", "fold_03", "fold_04", "fold_05", "p2_lpo_fold_00"]
        all_summaries = [by_id[rid] for rid in ordered_ids if rid in by_id]
        wall_sec = float(time.monotonic() - t0)

        return _write_trackb_6fold_outputs(
            all_summaries=all_summaries,
            active_work=active_work,
            out_dir=out_dir,
            bundle_dir=bundle_dir,
            hf_guard_info=hf_guard_info,
            stage_name="04B3_TRACKB_HYBRID_VQT_6FOLD",
            locked_config={
                "track": "B",
                "window_name": "hybrid_asym_vqt",
                "window_len": 32,
                "lookahead": 2,
                "synth_loss_weight": 0.5,
                "quality_class_weights": q_weights,
                "batch_size": 256,
                "lr": 1.5e-3,
                "frame_stride": 2,
                "random_stride_phase": True,
                "gpu_augment": True,
                "num_workers": 0,
            },
            wall_sec=wall_sec,
            n_gpus=n_gpus,
            gpu_names=gpu_names,
            summary_filename="phase04b3_trackb_vqt_summary.json",
            p1_table_filename="phase04b3_trackb_vqt_p1_table.csv",
            epoch_csv_filename="phase04b3_trackb_vqt_epoch_metrics.csv",
            include_power5_diag=True,
        )
    finally:
        shutil.rmtree(active_work, ignore_errors=True)
        shutil.rmtree(Path(tempfile.gettempdir()) / "fretcraft_work", ignore_errors=True)


def run_04b4_tracka_kd_6fold_and_ablation(
    bundle_dir: Path,
    shards_dir: Path,
    labels_dir: Path,
    out_dir: Path,
    hf_guard_info: dict[str, Any],
    work_root: Path | None = None,
    config_overrides: dict[str, Any] | None = None,
    bypass_sanity_gate: bool = False,
    force_parallel_subprocesses: bool = False,
) -> dict[str, Any]:
    """Tahap 04B-4 / 04.5: Baseline BTC-ISMIR19 Mentah + Sanity Gate (>=65%) + Jalur A Cross-Grid KD 6-Fold & Suhu Ablasi."""
    import dataclasses
    import gc
    import numpy as np
    import torch
    from train.distill.btc_teacher import (
        evaluate_btc_raw_baseline,
        extract_btc170_logits_cache_from_shard,
        load_btc_ismir19_teacher_track_a,
    )
    from train.trainer import run_parallel_t4x2

    os.environ["FRETCRAFT_SESSION_START_UNIX"] = str(time.time())
    t0 = time.monotonic()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]
    synth_mode = bool((config_overrides or {}).get("synthetic_dry_run", False))

    manifest_p = bundle_dir / "shared" / "split_manifest.json"
    norm_p = shards_dir / "norm_stats.json"
    if not norm_p.exists():
        norm_p = bundle_dir / "shared" / "norm_stats.json"

    active_work = Path(work_root) if work_root is not None else (Path(tempfile.gettempdir()) / "fretcraft_04b4_work")
    shutil.rmtree(active_work, ignore_errors=True)
    active_work.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Langkah 0: Official BTC-ISMIR19 extraction + Raw Baseline Evaluation + 65% Sanity Gate
        print("=== TAHAP 04B-4 LANGKAH 0: Ekstraksi BTC-ISMIR19 (170-kelas) & Evaluasi Baseline Mentah ===", flush=True)
        t_btc0 = time.monotonic()
        btc_dev = "cuda:0" if n_gpus > 0 else "cpu"
        teacher_bundle = load_btc_ismir19_teacher_track_a(
            cache_dir=active_work / "_btc_repo",
            device=btc_dev,
            allow_download=not synth_mode,
            allow_fallback=synth_mode,
        )
        cache_res = extract_btc170_logits_cache_from_shard(
            teacher_bundle=teacher_bundle,
            shards_dir=shards_dir,
            device=btc_dev,
            batch_windows=64,
            convert_from_log1p=True,
        )
        logits_170_fp16 = cache_res["logits_170_fp16"]
        print(
            f"[BTC-ISMIR19] extracted shape={tuple(logits_170_fp16.shape)} "
            f"ram={cache_res['ram_mb']}MB official={cache_res['is_official_btc']} source={cache_res['source']}",
            flush=True,
        )
        btc_npy_path = active_work / "btc170_logits_fp16.npy"
        np.save(btc_npy_path, logits_170_fp16)

        del teacher_bundle
        gc.collect()
        if n_gpus > 0:
            torch.cuda.empty_cache()

        shards_index = json.loads((shards_dir / "shards_index.json").read_text(encoding="utf-8"))
        manifest_obj = json.loads(manifest_p.read_text(encoding="utf-8"))
        lbl_path = Path(labels_dir) / "labels_i16.bin"
        if not lbl_path.exists():
            lbl_path = shards_dir / "labels_i16.bin"
        total_s_frames = int(shards_index["total_student_frames"])
        labels_mm = np.memmap(lbl_path, dtype="<i2", mode="r", shape=(total_s_frames, 5))

        btc_baseline = evaluate_btc_raw_baseline(
            logits_170_fp16=logits_170_fp16,
            shards_index=shards_index,
            labels_array=labels_mm,
            split_manifest=manifest_obj,
            sanity_min_majmin=0.65,
        )
        del labels_mm, logits_170_fp16
        gc.collect()

        btc_baseline["teacher_source"] = cache_res["source"]
        btc_baseline["is_official_btc"] = cache_res["is_official_btc"]
        btc_baseline["teacher_ram_mb"] = cache_res["ram_mb"]
        btc_baseline["converted_from_log1p"] = cache_res["converted_from_log1p"]
        btc_baseline["extract_and_eval_sec"] = round(float(time.monotonic() - t_btc0), 2)
        btc_baseline["halted_before_kd_training"] = False
        print(
            f"[BTC-ISMIR19] raw P1 comp MajMin: direct_170={btc_baseline['p1_comp_direct_majmin']*100:.2f}% "
            f"| marginalized_133={btc_baseline['p1_comp_marginalized_majmin']*100:.2f}% "
            f"| sanity_gate={btc_baseline['sanity_gate_passed']} ({btc_baseline['extract_and_eval_sec']}s)",
            flush=True,
        )

        raw_out_p = out_dir / "phase04b4_btc_raw_baseline.json"
        raw_out_p.write_text(json.dumps(btc_baseline, indent=2) + "\n", encoding="utf-8")

        if (not btc_baseline["sanity_gate_passed"]) and (not synth_mode) and (not bypass_sanity_gate):
            btc_baseline["halted_before_kd_training"] = True
            raw_out_p.write_text(json.dumps(btc_baseline, indent=2) + "\n", encoding="utf-8")
            print(
                "\n" + "=" * 72 + "\n"
                f"HALT SANITY GATE: BTC-ISMIR19 Raw P1 comp MajMin = {btc_baseline['p1_comp_direct_majmin']*100:.2f}% < 65.00%!\n"
                "Pelatihan 6-fold Track A KD dihentikan sebelum membakar GPU. Periksa phase04b4_btc_raw_baseline.json.\n"
                + "=" * 72,
                file=sys.stderr,
                flush=True,
            )
            return {"halted_before_kd_training": True, "btc_raw_baseline": btc_baseline}

        # Langkah 1-4: Full Track A 6-Fold + P2 + Mini-Ablation KD Temperature (T in {1.0, 2.0, 4.0})
        all_cfgs = build_configs_for_mode("04B4_TRACKA_KD_6FOLD_AND_ABLATION")
        overrides_clean = dict(config_overrides or {})
        overrides_clean["teacher_logits_cache_path"] = str(btc_npy_path)
        all_cfgs = [
            dataclasses.replace(c, **{k: v for k, v in overrides_clean.items() if hasattr(c, k)})
            for c in all_cfgs
        ]

        primary_batch = all_cfgs[:8]  # Pairs 1-4: fold_00..05 + p2_lpo_fold_00 + kd_temp_t10_fold05
        pair5_batch = all_cfgs[8:10]  # kd_temp_t40_fold05 || kd_temp_t10_fold00
        pair6_batch = all_cfgs[10:11]  # kd_temp_t40_fold00

        print("=== TAHAP 04B-4 LANGKAH 1-4: Training Jalur A Cross-Grid KD 6-Fold (T=2.0) + P2 + Mini-Ablasi T={1,4} ===", flush=True)
        run_results: list[dict[str, Any]] = run_parallel_t4x2(
            configs=primary_batch,
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            manifest_path=manifest_p,
            norm_stats_path=norm_p,
            out_root=active_work,
            force_parallel_subprocesses=force_parallel_subprocesses,
        )

        elapsed_min = (time.monotonic() - t0) / 60.0
        if synth_mode or elapsed_min < 600.0:
            run_results.extend(
                run_parallel_t4x2(
                    configs=pair5_batch,
                    shards_dir=shards_dir,
                    labels_dir=labels_dir,
                    manifest_path=manifest_p,
                    norm_stats_path=norm_p,
                    out_root=active_work,
                    force_parallel_subprocesses=force_parallel_subprocesses,
                )
            )
        elapsed_min = (time.monotonic() - t0) / 60.0
        if pair6_batch and (synth_mode or elapsed_min < 580.0):
            run_results.extend(
                run_parallel_t4x2(
                    configs=pair6_batch,
                    shards_dir=shards_dir,
                    labels_dir=labels_dir,
                    manifest_path=manifest_p,
                    norm_stats_path=norm_p,
                    out_root=active_work,
                    force_parallel_subprocesses=force_parallel_subprocesses,
                )
            )

        by_id = {str(s["run_id"]): s for s in run_results}
        main_ids = ["fold_00", "fold_01", "fold_02", "fold_03", "fold_04", "fold_05", "p2_lpo_fold_00"]
        main_summaries = [by_id[rid] for rid in main_ids if rid in by_id]

        # Extract per-track 180 comp scores for Wilcoxon / paired significance tests in Phase 04.5
        p1_comp_per_track: dict[str, list[dict[str, Any]]] = {"mode_a_raw": [], "mode_b_hsmm": []}
        for fid in ("fold_00", "fold_01", "fold_02", "fold_03", "fold_04", "fold_05"):
            s = by_id.get(fid)
            if not s:
                continue
            pts = s.get("final_full_eval", {}).get("per_track_scores", {})
            for dec_k in ("mode_a_raw", "mode_b_hsmm"):
                for tr in pts.get(dec_k, {}).get("comp", []):
                    p1_comp_per_track[dec_k].append(
                        {
                            "fold_id": fid,
                            "source_id": tr.get("source_id", ""),
                            "root": round(float(tr["root"]), 6),
                            "majmin": round(float(tr["majmin"]), 6),
                            "mirex": round(float(tr["mirex"]), 6),
                            "triads": round(float(tr["triads"]), 6),
                            "sevenths": round(float(tr["sevenths"]), 6),
                            "spurious_changes_per_min": round(float(tr["spurious_changes_per_min"]), 6),
                            "eval_duration_sec": round(float(tr["eval_duration_sec"]), 4),
                        }
                    )

        # Build KD Temperature Mini-Ablation table (T in {1.0, 2.0, 4.0} across fold_00 & fold_05)
        temp_run_map = {
            ("fold_00", 1.0): by_id.get("kd_temp_t10_fold00"),
            ("fold_00", 2.0): by_id.get("fold_00"),
            ("fold_00", 4.0): by_id.get("kd_temp_t40_fold00"),
            ("fold_05", 1.0): by_id.get("kd_temp_t10_fold05"),
            ("fold_05", 2.0): by_id.get("fold_05"),
            ("fold_05", 4.0): by_id.get("kd_temp_t40_fold05"),
        }
        temp_rows: list[dict[str, Any]] = []
        for (fid, t_val), s in sorted(temp_run_map.items(), key=lambda x: (x[0][1], x[0][0])):
            if not s:
                continue
            fe = s.get("final_full_eval", {})
            dec = _compact_decoder_view(fe.get("test_decoders", {}), is_p3=False)
            hsmm_c = dec.get("mode_b_hsmm", {}).get("comp", {})
            lv2_c = dec.get("live_lv2", {}).get("comp", {})
            p3_c = _compact_decoder_view(fe.get("p3_isolated_guitar_chords", {}), is_p3=True).get("mode_b_hsmm", {})
            cm_d = _extract_cm_diagnostics(fe.get("confusion_matrix_12x12", {}).get("mode_b_hsmm_comp"))
            temp_rows.append(
                {
                    "kd_temperature": t_val,
                    "fold_id": fid,
                    "run_id": s["run_id"],
                    "epochs_completed": s.get("epochs_completed"),
                    "elapsed_sec": s.get("elapsed_sec"),
                    "hsmm_comp_root": hsmm_c.get("root"),
                    "hsmm_comp_majmin": hsmm_c.get("majmin"),
                    "hsmm_comp_mirex": hsmm_c.get("mirex"),
                    "hsmm_comp_triads": hsmm_c.get("triads"),
                    "hsmm_comp_sevenths": hsmm_c.get("sevenths"),
                    "hsmm_comp_frag_red": dec.get("mode_b_hsmm", {}).get("fragmentation_reduction_comp"),
                    "live_lv2_comp_majmin": lv2_c.get("majmin"),
                    "p3_hsmm_majmin": p3_c.get("majmin"),
                    "test_ece_after_state133": (fe.get("test_ece_after") or {}).get("state_133"),
                    "power5_to_maj_rate": cm_d["power5_to_maj_rate"],
                }
            )
        for t_val in (1.0, 2.0, 4.0):
            sub = [r for r in temp_rows if abs(float(r["kd_temperature"]) - t_val) < 1e-6 and r["fold_id"] in ("fold_00", "fold_05")]
            if len(sub) >= 2:
                temp_rows.append(
                    {
                        "kd_temperature": t_val,
                        "fold_id": "mean_2fold",
                        "run_id": f"mean_T{t_val:g}",
                        "epochs_completed": round(sum(float(r["epochs_completed"] or 0) for r in sub) / len(sub), 2),
                        "elapsed_sec": round(sum(float(r["elapsed_sec"] or 0) for r in sub) / len(sub), 2),
                        "hsmm_comp_root": round(sum(float(r["hsmm_comp_root"] or 0) for r in sub) / len(sub), 6),
                        "hsmm_comp_majmin": round(sum(float(r["hsmm_comp_majmin"] or 0) for r in sub) / len(sub), 6),
                        "hsmm_comp_mirex": round(sum(float(r["hsmm_comp_mirex"] or 0) for r in sub) / len(sub), 6),
                        "hsmm_comp_triads": round(sum(float(r["hsmm_comp_triads"] or 0) for r in sub) / len(sub), 6),
                        "hsmm_comp_sevenths": round(sum(float(r["hsmm_comp_sevenths"] or 0) for r in sub) / len(sub), 6),
                        "hsmm_comp_frag_red": round(sum(float(r["hsmm_comp_frag_red"] or 0) for r in sub) / len(sub), 6),
                        "live_lv2_comp_majmin": round(sum(float(r["live_lv2_comp_majmin"] or 0) for r in sub) / len(sub), 6),
                        "p3_hsmm_majmin": round(sum(float(r["p3_hsmm_majmin"] or 0) for r in sub) / len(sub), 6),
                        "test_ece_after_state133": round(sum(float(r["test_ece_after_state133"] or 0) for r in sub) / len(sub), 6),
                        "power5_to_maj_rate": round(sum(float(r["power5_to_maj_rate"] or 0) for r in sub) / len(sub), 6),
                    }
                )

        temp_csv_p = out_dir / "phase04b4_kd_temp_ablation.csv"
        if temp_rows:
            t_cols = list(temp_rows[0].keys())
            with temp_csv_p.open("w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=t_cols)
                wr.writeheader()
                wr.writerows(temp_rows)

        extra_temp_tel = {
            rid: {
                "fold_id": by_id[rid].get("fold_id"),
                "kd_temperature": by_id[rid].get("kd_temperature"),
                "epochs_completed": by_id[rid].get("epochs_completed"),
                "elapsed_sec": by_id[rid].get("elapsed_sec"),
                "peak_vram_mb": by_id[rid].get("peak_vram_mb"),
                "hf_prefix": by_id[rid].get("hf_prefix"),
                "hf_backup": by_id[rid].get("hf_backup"),
            }
            for rid in ("kd_temp_t10_fold05", "kd_temp_t40_fold05", "kd_temp_t10_fold00", "kd_temp_t40_fold00")
            if rid in by_id
        }

        wall_sec = float(time.monotonic() - t0)
        return _write_trackb_6fold_outputs(
            all_summaries=main_summaries,
            active_work=active_work,
            out_dir=out_dir,
            bundle_dir=bundle_dir,
            hf_guard_info=hf_guard_info,
            stage_name="04B4_TRACKA_KD_6FOLD_AND_ABLATION",
            locked_config={
                "track": "A",
                "license": "CC BY-NC-SA 4.0 (Track A BTC-ISMIR19 Cross-Grid KD)",
                "window_name": "hybrid_asym_vqt",
                "window_len": 32,
                "lookahead": 2,
                "synth_loss_weight": 0.5,
                "quality_class_weights": {"5": 1.35},
                "kd_temperature_primary": 2.0,
                "kd_lambda_start": 0.5,
                "kd_lambda_end": 0.1,
                "kd_schedule": "cosine",
                "kd_on_unlabeled": False,
                "batch_size": 256,
                "lr": 1.5e-3,
                "frame_stride": 2,
                "random_stride_phase": True,
                "gpu_augment": True,
                "num_workers": 0,
            },
            wall_sec=wall_sec,
            n_gpus=n_gpus,
            gpu_names=gpu_names,
            summary_filename="phase04b4_tracka_kd_summary.json",
            p1_table_filename="phase04b4_tracka_kd_p1_table.csv",
            epoch_csv_filename="phase04b4_tracka_kd_epoch_metrics.csv",
            include_power5_diag=True,
            decoder_keys=("mode_a_raw", "live_lv0", "live_lv1", "live_lv2", "live_lv4", "live_lv8", "mode_b_hsmm"),
            epoch_summaries=run_results,
            extra_summary_fields={
                "license": "CC BY-NC-SA 4.0 (Track A BTC-ISMIR19 Cross-Grid KD)",
                "btc_raw_baseline_overview": {
                    "p1_comp_direct_majmin": btc_baseline["p1_comp_direct_majmin"],
                    "p1_comp_marginalized_majmin": btc_baseline["p1_comp_marginalized_majmin"],
                    "sanity_gate_passed": btc_baseline["sanity_gate_passed"],
                    "is_official_btc": btc_baseline["is_official_btc"],
                    "teacher_ram_mb": btc_baseline["teacher_ram_mb"],
                },
                "kd_temp_ablation": temp_rows,
                "temp_ablation_telemetry": extra_temp_tel,
                "p1_comp_per_track_scores": p1_comp_per_track,
            },
        )
    finally:
        shutil.rmtree(active_work, ignore_errors=True)
        shutil.rmtree(Path(tempfile.gettempdir()) / "fretcraft_work", ignore_errors=True)


def run_04b5_tracka_kd_t1_sprint(
    bundle_dir: Path,
    shards_dir: Path,
    labels_dir: Path,
    out_dir: Path,
    hf_guard_info: dict[str, Any],
    work_root: Path | None = None,
    config_overrides: dict[str, Any] | None = None,
    reused_local_ckpt_dirs: dict[str, Path] | None = None,
    force_parallel_subprocesses: bool = False,
) -> dict[str, Any]:
    """Tahap 04B-5: Jalur A Cross-Grid KD (`BTC-ISMIR19`, `T = 1.0`) 6-Fold Sprint + P2 LPO dengan reuse `fold_00` & `fold_05`."""
    import dataclasses
    import gc
    import numpy as np
    import torch
    from train.distill.btc_teacher import (
        extract_btc170_logits_cache_from_shard,
        load_btc_ismir19_teacher_track_a,
    )
    from train.trainer import TrainConfig, reeval_existing_checkpoint, run_parallel_t4x2

    os.environ["FRETCRAFT_SESSION_START_UNIX"] = str(time.time())
    t0 = time.monotonic()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]
    synth_mode = bool((config_overrides or {}).get("synthetic_dry_run", False))

    manifest_p = bundle_dir / "shared" / "split_manifest.json"
    norm_p = shards_dir / "norm_stats.json"
    if not norm_p.exists():
        norm_p = bundle_dir / "shared" / "norm_stats.json"

    active_work = Path(work_root) if work_root is not None else (Path(tempfile.gettempdir()) / "fretcraft_04b5_work")
    shutil.rmtree(active_work, ignore_errors=True)
    active_work.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        # Langkah 0a: Ekstraksi Cache Logit BTC-ISMIR19 (170-kelas) ke RAM/tmp
        print("=== TAHAP 04B-5 LANGKAH 0a: Ekstraksi Cache Logit BTC-ISMIR19 (`T=1.0` Sprint) ===", flush=True)
        t_btc0 = time.monotonic()
        btc_dev = "cuda:0" if n_gpus > 0 else "cpu"
        teacher_bundle = load_btc_ismir19_teacher_track_a(
            cache_dir=active_work / "_btc_repo",
            device=btc_dev,
            allow_download=not synth_mode,
            allow_fallback=synth_mode,
        )
        cache_res = extract_btc170_logits_cache_from_shard(
            teacher_bundle=teacher_bundle,
            shards_dir=shards_dir,
            device=btc_dev,
            batch_windows=64,
            convert_from_log1p=True,
        )
        logits_170_fp16 = cache_res["logits_170_fp16"]
        t_btc_sec = float(time.monotonic() - t_btc0)
        print(
            f"[BTC-ISMIR19] extracted shape={tuple(logits_170_fp16.shape)} "
            f"ram={cache_res['ram_mb']}MB official={cache_res['is_official_btc']} "
            f"source={cache_res['source']} ({t_btc_sec:.2f}s)",
            flush=True,
        )
        btc_npy_path = active_work / "btc170_logits_fp16.npy"
        np.save(btc_npy_path, logits_170_fp16)

        del teacher_bundle, logits_170_fp16
        gc.collect()
        if n_gpus > 0:
            torch.cuda.empty_cache()

        # Langkah 0b: Reuse & re-evaluasi checkpoint T=1.0 `fold_00` & `fold_05` dari Tahap 04B-4
        print("=== TAHAP 04B-5 LANGKAH 0b: Re-evaluasi T=1.0 `fold_00` & `fold_05` dari HF 04B-4 ===", flush=True)
        reuse_specs = (
            ("fold_00", "phase04b4_tracka_kd/kd_temp_t10_fold00"),
            ("fold_05", "phase04b4_tracka_kd/kd_temp_t10_fold05"),
        )
        q_weights = {"5": 1.35}
        reused_summaries: dict[str, dict[str, Any]] = {}
        for fid, src_prefix in reuse_specs:
            r_cfg = TrainConfig(
                run_id=fid,
                track="A",
                window_name="hybrid_asym_vqt",
                window_len=32,
                lookahead=2,
                protocol="P1_LOPO",
                fold_id=fid,
                epochs=30,
                warmup_epochs=3,
                early_stopping_patience=7,
                batch_size=256,
                lr=1.5e-3,
                weight_decay=1e-4,
                synth_loss_weight=0.5,
                quality_class_weights=dict(q_weights),
                include_synth=True,
                include_guitar_techs_masked=False,
                kd_lambda_start=0.5,
                kd_lambda_end=0.1,
                kd_temperature=1.0,
                kd_schedule="cosine",
                kd_on_unlabeled=False,
                augment_train=True,
                gpu_augment=True,
                preload_ram=True,
                frame_stride=2,
                random_stride_phase=True,
                num_workers=0,
                eval_batch_size=512,
                safe_stop_minutes=675.0,
                live_lags=(0, 1, 2, 4, 8),
                hf_repo_id=HF_CHECKPOINT_REPO,
                hf_run_prefix=f"phase04b5_tracka_kd_t1/{fid}",
                enable_hf_backup=True,
                run_final_full_eval=True,
                keep_local_weights=False,
                seed=42,
            )
            if config_overrides:
                allowed = {
                    k: v
                    for k, v in config_overrides.items()
                    if hasattr(r_cfg, k) and k != "teacher_logits_cache_path"
                }
                r_cfg = dataclasses.replace(r_cfg, **allowed)
            local_src = reused_local_ckpt_dirs.get(fid) if reused_local_ckpt_dirs else None
            reused_summaries[fid] = reeval_existing_checkpoint(
                cfg=r_cfg,
                shards_dir=shards_dir,
                labels_dir=labels_dir,
                manifest_path=manifest_p,
                norm_stats_path=norm_p,
                out_dir=active_work / fid,
                source_hf_prefix=src_prefix,
                local_source_dir=local_src,
            )

        # Langkah 1-3: Train sisa 4 Fold P1 (`fold_01..04`) + `P2_LPO/fold_00` pada `T = 1.0`
        print("=== TAHAP 04B-5 LANGKAH 1-3: Training Jalur A Cross-Grid KD (`T=1.0`, 4 Fold + P2 LPO) ===", flush=True)
        train_cfgs = build_configs_for_mode("04B5_TRACKA_KD_T1_SPRINT")
        overrides_clean = dict(config_overrides or {})
        overrides_clean["teacher_logits_cache_path"] = str(btc_npy_path)
        train_cfgs = [
            dataclasses.replace(c, **{k: v for k, v in overrides_clean.items() if hasattr(c, k)})
            for c in train_cfgs
        ]
        trained_summaries = run_parallel_t4x2(
            configs=train_cfgs,
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            manifest_path=manifest_p,
            norm_stats_path=norm_p,
            out_root=active_work,
            force_parallel_subprocesses=force_parallel_subprocesses,
        )

        by_id = {str(s["run_id"]): s for s in trained_summaries}
        by_id["fold_00"] = reused_summaries["fold_00"]
        by_id["fold_05"] = reused_summaries["fold_05"]
        ordered_ids = ["fold_00", "fold_01", "fold_02", "fold_03", "fold_04", "fold_05", "p2_lpo_fold_00"]
        all_summaries = [by_id[rid] for rid in ordered_ids if rid in by_id]

        # Ekstrak skor per-trek 180 comp (fold_00..fold_05) untuk uji Wilcoxon Tahap 04B-5
        p1_comp_per_track: dict[str, list[dict[str, Any]]] = {"mode_a_raw": [], "mode_b_hsmm": []}
        for fid in ("fold_00", "fold_01", "fold_02", "fold_03", "fold_04", "fold_05"):
            s = by_id.get(fid)
            if not s:
                continue
            pts = s.get("final_full_eval", {}).get("per_track_scores", {})
            for dec_k in ("mode_a_raw", "mode_b_hsmm"):
                for tr in pts.get(dec_k, {}).get("comp", []):
                    p1_comp_per_track[dec_k].append(
                        {
                            "fold_id": fid,
                            "source_id": tr.get("source_id", ""),
                            "root": round(float(tr["root"]), 6),
                            "majmin": round(float(tr["majmin"]), 6),
                            "mirex": round(float(tr["mirex"]), 6),
                            "triads": round(float(tr["triads"]), 6),
                            "sevenths": round(float(tr["sevenths"]), 6),
                            "spurious_changes_per_min": round(float(tr["spurious_changes_per_min"]), 6),
                            "eval_duration_sec": round(float(tr["eval_duration_sec"]), 4),
                        }
                    )

        wall_sec = float(time.monotonic() - t0)
        return _write_trackb_6fold_outputs(
            all_summaries=all_summaries,
            active_work=active_work,
            out_dir=out_dir,
            bundle_dir=bundle_dir,
            hf_guard_info=hf_guard_info,
            stage_name="04B5_TRACKA_KD_T1_SPRINT",
            locked_config={
                "track": "A",
                "license": "CC BY-NC-SA 4.0 (Track A BTC-ISMIR19 Cross-Grid KD, T=1.0)",
                "window_name": "hybrid_asym_vqt",
                "window_len": 32,
                "lookahead": 2,
                "synth_loss_weight": 0.5,
                "quality_class_weights": dict(q_weights),
                "kd_temperature": 1.0,
                "kd_lambda_start": 0.5,
                "kd_lambda_end": 0.1,
                "kd_schedule": "cosine",
                "kd_on_unlabeled": False,
                "batch_size": 256,
                "lr": 1.5e-3,
                "frame_stride": 2,
                "random_stride_phase": True,
                "gpu_augment": True,
                "num_workers": 0,
            },
            wall_sec=wall_sec,
            n_gpus=n_gpus,
            gpu_names=gpu_names,
            summary_filename="phase04b5_tracka_kd_t1_summary.json",
            p1_table_filename="phase04b5_tracka_kd_t1_p1_table.csv",
            epoch_csv_filename="phase04b5_tracka_kd_t1_epoch_metrics.csv",
            include_power5_diag=True,
            decoder_keys=("mode_a_raw", "live_lv0", "live_lv1", "live_lv2", "live_lv4", "live_lv8", "mode_b_hsmm"),
            extra_summary_fields={
                "license": "CC BY-NC-SA 4.0 (Track A BTC-ISMIR19 Cross-Grid KD, T=1.0)",
                "teacher_extraction": {
                    "is_official_btc": cache_res["is_official_btc"],
                    "source": cache_res["source"],
                    "ram_mb": cache_res["ram_mb"],
                    "converted_from_log1p": cache_res["converted_from_log1p"],
                    "extract_sec": round(t_btc_sec, 2),
                },
                "reused_from_04b4_t1": {fid: src_p for fid, src_p in reuse_specs},
                "p1_comp_per_track_scores": p1_comp_per_track,
            },
        )
    finally:
        shutil.rmtree(active_work, ignore_errors=True)
        shutil.rmtree(Path(tempfile.gettempdir()) / "fretcraft_work", ignore_errors=True)


def run_05_export_onnx_and_parity(
    bundle_dir: Path,
    shards_dir: Path,
    labels_dir: Path,
    out_dir: Path,
    hf_guard_info: dict[str, Any],
    work_root: Path | None = None,
    local_ckpt_sources: dict[str, Path] | None = None,
    upload_to_hf: bool = True,
    synthetic_dry_run: bool = False,
    batch_size: int = 256,
) -> dict[str, Any]:
    """Tahap 05 (CPU-safe, 0 jam GPU): Ekspor ONNX FP32/FP16/MatMul-INT8 (<8 MB), Paritas Real-Data, & Rilis HF CDN."""
    import numpy as np
    import torch
    from train.data.shard_dataset import FretCraftShardDataset, NUM_CQT_BINS
    from train.eval.decoder_priors import estimate_guitarset_train_priors
    from train.export.export_onnx import (
        build_cdn_bundle_dir,
        convert_onnx_fp32_to_fp16_weights,
        evaluate_onnx_vs_pytorch_parity,
        export_fp32_onnx,
        load_checkpoint_for_export,
        quantize_onnx_matmul_only_int8,
        upload_cdn_bundle_to_hf,
    )

    t0 = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    active_work = Path(work_root) if work_root is not None else (Path(tempfile.gettempdir()) / "fretcraft_05_work")
    shutil.rmtree(active_work, ignore_errors=True)
    active_work.mkdir(parents=True, exist_ok=True)

    cuda_avail = bool(torch.cuda.is_available())
    n_gpus = int(torch.cuda.device_count()) if cuda_avail else 0
    print(f"=== TAHAP 05: Ekspor ONNX & Verifikasi Paritas (device=cpu | cuda_available={cuda_avail}) ===", flush=True)

    try:
        manifest_p = bundle_dir / "shared" / "split_manifest.json"
        vocab_p = bundle_dir / "shared" / "chord_vocab.json"
        norm_p = shards_dir / "norm_stats.json"
        if not norm_p.exists():
            norm_p = bundle_dir / "shared" / "norm_stats.json"

        shards_index = json.loads((shards_dir / "shards_index.json").read_text(encoding="utf-8"))
        manifest_obj = json.loads(manifest_p.read_text(encoding="utf-8"))
        norm_obj = json.loads(norm_p.read_text(encoding="utf-8"))

        lbl_file = shards_index.get("labels_file", "labels_i16.bin")
        lbl_path = Path(labels_dir) / lbl_file
        if not lbl_path.exists():
            lbl_path = shards_dir / lbl_file
        lbl_sha = _sha256_file(lbl_path)
        if (not synthetic_dry_run) and (lbl_sha != LOCKED_LABELS_PERFORMED_SHA256):
            raise ValueError(
                f"labels_i16.bin SHA-256 mismatch: expected {LOCKED_LABELS_PERFORMED_SHA256}, got {lbl_sha}"
            )

        total_frames = int(shards_index["total_student_frames"])
        vqt_path = shards_dir / shards_index["student_files"]["hybrid_asym_vqt"]
        features_buf = np.frombuffer(vqt_path.read_bytes(), dtype="<f2").reshape(total_frames, NUM_CQT_BINS).copy()
        labels_buf = np.frombuffer(lbl_path.read_bytes(), dtype="<i2").reshape(total_frames, 5).copy()
        features_buf.setflags(write=False)
        labels_buf.setflags(write=False)
        shared_buf = {
            "shards_index": shards_index,
            "labels_sha256": lbl_sha,
            "features": features_buf,
            "labels": labels_buf,
        }

        priors_p2 = estimate_guitarset_train_priors(
            shards_index=shards_index,
            labels_array=labels_buf,
            split_manifest=manifest_obj,
            fold_id="fold_00",
            protocol="P2_LPO",
        )

        p2_test_ds = FretCraftShardDataset(
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            split_manifest=manifest_obj,
            norm_stats=norm_obj,
            window_name="hybrid_asym_vqt",
            protocol="P2_LPO",
            fold_id="fold_00",
            split="test",
            window_len=32,
            lookahead=2,
            include_synth=False,
            include_guitar_techs_masked=False,
            augment=False,
            preload_ram=True,
            synthetic_dry_run=synthetic_dry_run,
            shared_buffers=shared_buf,
        )
        p3_test_ds = None
        if manifest_obj.get("protocols", {}).get("P3_ZeroShot", {}).get("isolated_guitar_chords"):
            p3_test_ds = FretCraftShardDataset(
                shards_dir=shards_dir,
                labels_dir=labels_dir,
                split_manifest=manifest_obj,
                norm_stats=norm_obj,
                window_name="hybrid_asym_vqt",
                protocol="P3_ZeroShot",
                fold_id="p3",
                split="test",
                window_len=32,
                lookahead=2,
                include_synth=False,
                include_guitar_techs_masked=False,
                augment=False,
                preload_ram=True,
                synthetic_dry_run=synthetic_dry_run,
                norm_override=(p2_test_ds.norm_mean, p2_test_ds.norm_std),
                shared_buffers=shared_buf,
            )

        p2_norm_dict = (
            norm_obj.get("P2_LPO", {}).get("fold_00", {}).get("windows", {}).get("hybrid_asym_vqt")
            or {
                "mean": p2_test_ds.norm_mean.tolist(),
                "std": p2_test_ds.norm_std.tolist(),
            }
        )

        track_specs = [
            {
                "track": "B",
                "license": "MIT",
                "source_prefix": "phase04b3_trackb_vqt/p2_lpo_fold_00",
                "public_repo": "Jamaludinnnnm/fretcraft-onnx",
            },
            {
                "track": "A",
                "license": "CC-BY-NC-SA-4.0",
                "source_prefix": "phase04b5_tracka_kd_t1/p2_lpo_fold_00",
                "public_repo": "Jamaludinnnnm/fretcraft-onnx-track-a-research",
            },
        ]

        tracks_out: dict[str, Any] = {}
        bench_rows: list[dict[str, Any]] = []
        git_commit_p = bundle_dir / "git_commit.txt"
        git_commit = git_commit_p.read_text(encoding="utf-8").strip() if git_commit_p.exists() else "unknown"

        for spec in track_specs:
            tr = spec["track"]
            src_prefix = spec["source_prefix"]
            pub_repo = spec["public_repo"]
            tr_dir = active_work / f"track_{tr.lower()}"
            ckpt_dir = tr_dir / "ckpt"
            onnx_dir = tr_dir / "onnx"
            cdn_dir = tr_dir / "cdn"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            onnx_dir.mkdir(parents=True, exist_ok=True)

            if local_ckpt_sources and tr in local_ckpt_sources:
                src_local = Path(local_ckpt_sources[tr])
                ckpt_file = src_local / "best_ckpt.safetensors"
                audit_file = src_local / "audit_report.json"
            else:
                from huggingface_hub import hf_hub_download

                tok = os.environ.get("HF_TOKEN", "").strip() or None
                ckpt_file = Path(
                    hf_hub_download(
                        repo_id=HF_CHECKPOINT_REPO,
                        filename=f"{src_prefix}/best_ckpt.safetensors",
                        token=tok,
                        local_dir=str(ckpt_dir),
                    )
                )
                audit_file = Path(
                    hf_hub_download(
                        repo_id=HF_CHECKPOINT_REPO,
                        filename=f"{src_prefix}/audit_report.json",
                        token=tok,
                        local_dir=str(ckpt_dir),
                    )
                )

            print(f"[Stage 05 | Track {tr}] Loaded ckpt from {src_prefix} -> exporting FP32/FP16/MatMul-INT8...", flush=True)
            pt_model, temps = load_checkpoint_for_export(ckpt_file, audit_file if audit_file.exists() else None, lookahead=2)
            fp32_p = export_fp32_onnx(pt_model, onnx_dir / "fretnet-fp32.onnx", window_len=32, opset=17)
            fp16_p = convert_onnx_fp32_to_fp16_weights(fp32_p, onnx_dir / "fretnet-fp16.onnx")
            int8_p = quantize_onnx_matmul_only_int8(fp32_p, onnx_dir / "fretnet-int8.onnx")

            onnx_paths = {"fp32": fp32_p, "fp16": fp16_p, "int8": int8_p}
            parity = evaluate_onnx_vs_pytorch_parity(
                pytorch_model=pt_model,
                onnx_paths=onnx_paths,
                p2_test_ds=p2_test_ds,
                p3_test_ds=p3_test_ds,
                priors_p2=priors_p2,
                split_manifest=manifest_obj,
                batch_size=int(batch_size),
            )
            print(
                f"[Stage 05 | Track {tr}] INT8 size={parity['parity_vs_pytorch']['int8']['onnx_audit']['size_mb']:.3f}MB "
                f"| state133_agr={parity['parity_vs_pytorch']['int8']['top1_agreement']['state_133']*100:.2f}% "
                f"| max_dMaj={parity['parity_vs_pytorch']['int8']['delta_majmin_pp']['max_delta_pp']:.3f}pp "
                f"| gates={parity['parity_vs_pytorch']['int8']['gates']['all_gates_passed']}",
                flush=True,
            )

            cdn_manifest = build_cdn_bundle_dir(
                cdn_dir=cdn_dir,
                track=tr,
                repo_id=pub_repo,
                source_ckpt_prefix=src_prefix,
                onnx_paths=onnx_paths,
                chord_vocab_path=vocab_p,
                norm_stats_p2_hybrid_vqt=p2_norm_dict,
                priors_p2=priors_p2,
                calibrated_temps=temps,
                parity_report=parity,
                benchmark_meta={"exported_at_stage": "05_EXPORT_ONNX_AND_PARITY", "git_commit": git_commit},
            )

            hf_rel: dict[str, Any] = {"uploaded": False, "repo_id": pub_repo, "commit_sha": None}
            if upload_to_hf:
                hf_rel = upload_cdn_bundle_to_hf(
                    cdn_dir=cdn_dir,
                    repo_id=pub_repo,
                    commit_message=f"Release FretCraft-Net Tiny Track {tr} ONNX (Stage 05, commit {git_commit[:7]})",
                )
                hf_rel["uploaded"] = True
                print(f"[Stage 05 | Track {tr}] Uploaded public CDN {pub_repo} @ {hf_rel['commit_sha']}", flush=True)

            tracks_out[tr] = {
                "track": tr,
                "license": spec["license"],
                "public_repo": pub_repo,
                "source_ckpt_prefix": src_prefix,
                "calibrated_temperatures": temps,
                "models": cdn_manifest["models"],
                "parity": parity,
                "hf_release": hf_rel,
            }

            pt_var = parity["variants"]["pytorch_fp32"]
            bench_rows.append(
                {
                    "track": tr,
                    "license": spec["license"],
                    "variant": "pytorch_fp32",
                    "file": "best_ckpt.safetensors",
                    "size_mb": round(ckpt_file.stat().st_size / (1024.0 * 1024.0), 4),
                    "sha256": _sha256_file(ckpt_file),
                    "top1_root": 1.0,
                    "top1_quality": 1.0,
                    "top1_bass": 1.0,
                    "top1_state133": 1.0,
                    "max_abs_diff": 0.0,
                    "mean_cosine_quality": 1.0,
                    "p2_comp_hsmm_majmin": round(float(pt_var["p2"]["mode_b_hsmm"]["comp"].get("majmin", 0.0)), 6),
                    "p2_comp_lv2_majmin": round(float(pt_var["p2"]["live_lv2"]["comp"].get("majmin", 0.0)), 6),
                    "p3_hsmm_majmin": round(float(pt_var["p3"].get("mode_b_hsmm", {}).get("majmin", 0.0)), 6),
                    "max_delta_majmin_pp": 0.0,
                    "all_gates_passed": True,
                    "hf_commit_sha": hf_rel.get("commit_sha") or "",
                }
            )
            for vk in ("fp32", "fp16", "int8"):
                pv = parity["parity_vs_pytorch"][vk]
                vv = parity["variants"][vk]
                bench_rows.append(
                    {
                        "track": tr,
                        "license": spec["license"],
                        "variant": vk,
                        "file": pv["onnx_audit"]["file"],
                        "size_mb": pv["onnx_audit"]["size_mb"],
                        "sha256": pv["onnx_audit"]["sha256"],
                        "top1_root": pv["top1_agreement"]["root"],
                        "top1_quality": pv["top1_agreement"]["quality"],
                        "top1_bass": pv["top1_agreement"]["bass"],
                        "top1_state133": pv["top1_agreement"]["state_133"],
                        "max_abs_diff": pv["logit_diff"]["max_abs_diff"],
                        "mean_cosine_quality": pv["logit_diff"]["mean_cosine_similarity_quality"],
                        "p2_comp_hsmm_majmin": round(float(vv["p2"]["mode_b_hsmm"]["comp"].get("majmin", 0.0)), 6),
                        "p2_comp_lv2_majmin": round(float(vv["p2"]["live_lv2"]["comp"].get("majmin", 0.0)), 6),
                        "p3_hsmm_majmin": round(float(vv["p3"].get("mode_b_hsmm", {}).get("majmin", 0.0)), 6),
                        "max_delta_majmin_pp": pv["delta_majmin_pp"]["max_delta_pp"],
                        "all_gates_passed": pv["gates"]["all_gates_passed"],
                        "hf_commit_sha": hf_rel.get("commit_sha") or "",
                    }
                )

        all_ok = all(
            tracks_out[tr]["parity"]["parity_vs_pytorch"][vk]["gates"]["all_gates_passed"]
            for tr in ("B", "A")
            for vk in ("fp32", "fp16", "int8")
        )
        wall_sec = round(float(time.monotonic() - t0), 2)
        report = {
            "schema_version": "1.2.0",
            "stage": "05_EXPORT_ONNX_AND_PARITY",
            "git_commit": git_commit,
            "hardware": {
                "device_used": "cpu",
                "cuda_available": cuda_avail,
                "cuda_device_count": n_gpus,
            },
            "hf_guard": hf_guard_info,
            "labels_sha256": lbl_sha,
            "wall_sec_total": wall_sec,
            "all_gates_passed": all_ok,
            "tracks": tracks_out,
        }
        (out_dir / "phase05_onnx_parity_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        if bench_rows:
            cols = list(bench_rows[0].keys())
            with (out_dir / "phase05_onnx_benchmark.csv").open("w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=cols)
                wr.writeheader()
                wr.writerows(bench_rows)

        print(json.dumps({"stage": "05_EXPORT_ONNX_AND_PARITY", "wall_sec": wall_sec, "all_gates_passed": all_ok}, indent=2), flush=True)
        return report
    finally:
        shutil.rmtree(active_work, ignore_errors=True)
        shutil.rmtree(Path(tempfile.gettempdir()) / "fretcraft_work", ignore_errors=True)


def window_group_delay_ms(window_name: str) -> float:
    """Returns exact theoretical Rust causal group delay in milliseconds at 22,050 Hz."""
    if window_name not in CAUSAL_GROUP_DELAY_SAMPLES:
        raise ValueError(f"Unknown causal window {window_name!r}")
    return round((float(CAUSAL_GROUP_DELAY_SAMPLES[window_name]) / SAMPLE_RATE_HZ) * 1000.0, 2)


def algorithmic_latency_ms(window_name: str, lookahead: int, viterbi_lag: int) -> float:
    """Computes total algorithmic latency: `group_delay_ms(window) + (L_a + L_v) * 46.44 ms`."""
    gd_ms = float(CAUSAL_GROUP_DELAY_SAMPLES[window_name]) / SAMPLE_RATE_HZ * 1000.0
    return round(gd_ms + (int(lookahead) + int(viterbi_lag)) * HOP_MS, 2)


def _extract_cm_diagnostics(cm_obj: dict[str, Any] | None) -> dict[str, Any]:
    if not cm_obj:
        return {
            "overall_frame_acc": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "power5_support_frames": 0,
            "power5_to_maj_frames": 0,
            "power5_to_maj_rate": 0.0,
            "per_class_f1": {},
        }
    labels = list(cm_obj.get("labels", []))
    rc = cm_obj.get("raw_counts", [])
    per_cls = cm_obj.get("per_class", {})
    p5_sup = 0
    p5_to_maj = 0
    if "5" in labels and "maj" in labels and rc:
        i5, imaj = labels.index("5"), labels.index("maj")
        p5_sup = sum(int(x) for x in rc[i5])
        p5_to_maj = int(rc[i5][imaj])
    return {
        "overall_frame_acc": round(float(cm_obj.get("overall_frame_acc", 0.0)), 6),
        "macro_f1": round(float(cm_obj.get("macro_f1", 0.0)), 6),
        "weighted_f1": round(float(cm_obj.get("weighted_f1", 0.0)), 6),
        "power5_support_frames": p5_sup,
        "power5_to_maj_frames": p5_to_maj,
        "power5_to_maj_rate": round(float(p5_to_maj / p5_sup) if p5_sup > 0 else 0.0, 6),
        "per_class_f1": {str(k): round(float(v.get("f1", 0.0)), 6) for k, v in per_cls.items()},
    }


def _avg_metric_dicts(dicts: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in keys:
        vals = [float(d[k]) for d in dicts if d.get(k) is not None]
        if vals:
            out[k] = round(sum(vals) / len(vals), 6)
    return out


def run_04b2_window_and_pareto_ablation(
    bundle_dir: Path,
    shards_dir: Path,
    labels_dir: Path,
    out_dir: Path,
    hf_guard_info: dict[str, Any],
    work_root: Path | None = None,
    config_overrides: dict[str, Any] | None = None,
    baseline_local_ckpt_dirs: dict[str, Path] | None = None,
    force_parallel_subprocesses: bool = False,
) -> dict[str, Any]:
    """Tahap 04B-2: Re-eval 04B-1 baseline `(asym_dual_hann, W=32, L_a=2)` across `L_v in {0,1,2,4,8}`
    on `fold_00` & `fold_05`, plus 6 parallel `T4x2` pairs for 4 causal windows and `(W, L_a)` Pareto grid.
    """
    import dataclasses
    import torch
    from train.trainer import TrainConfig, reeval_existing_checkpoint, run_parallel_t4x2

    os.environ["FRETCRAFT_SESSION_START_UNIX"] = str(time.time())
    t0 = time.monotonic()
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]

    manifest_p = bundle_dir / "shared" / "split_manifest.json"
    norm_p = shards_dir / "norm_stats.json"
    if not norm_p.exists():
        norm_p = bundle_dir / "shared" / "norm_stats.json"

    active_work = Path(work_root) if work_root is not None else (Path(tempfile.gettempdir()) / "fretcraft_04b2_work")
    shutil.rmtree(active_work, ignore_errors=True)
    active_work.mkdir(parents=True, exist_ok=True)
    live_lags_04b2 = (0, 1, 2, 4, 8)

    try:
        # Langkah 0: Re-evaluate Phase 04B-1 baseline checkpoints (`fold_00`, `fold_05`) across L_v in {0,1,2,4,8}
        print("=== TAHAP 04B-2 LANGKAH 0: Re-evaluasi Baseline 04B-1 (fold_00 & fold_05) Lintas L_v={0,1,2,4,8} ===", flush=True)
        baseline_summaries: list[dict[str, Any]] = []
        for fid in ("fold_00", "fold_05"):
            b_cfg = TrainConfig(
                run_id=f"baseline_asym_w32_la2_{fid}",
                track="B",
                window_name="asym_dual_hann",
                window_len=32,
                lookahead=2,
                protocol="P1_LOPO",
                fold_id=fid,
                batch_size=256,
                eval_batch_size=512,
                synth_loss_weight=0.5,
                preload_ram=True,
                live_lags=live_lags_04b2,
                hf_repo_id=HF_CHECKPOINT_REPO,
                hf_run_prefix=f"phase04b2_ablations/baseline_asym_w32_la2_{fid}",
                enable_hf_backup=True,
                run_final_full_eval=True,
                keep_local_weights=False,
                seed=42,
            )
            if config_overrides:
                allowed = {k: v for k, v in config_overrides.items() if hasattr(b_cfg, k)}
                b_cfg = dataclasses.replace(b_cfg, **allowed)
            local_src = baseline_local_ckpt_dirs.get(fid) if baseline_local_ckpt_dirs else None
            baseline_summaries.append(
                reeval_existing_checkpoint(
                    cfg=b_cfg,
                    shards_dir=shards_dir,
                    labels_dir=labels_dir,
                    manifest_path=manifest_p,
                    norm_stats_path=norm_p,
                    out_dir=active_work / b_cfg.run_id,
                    source_hf_prefix=f"phase04b1_trackb/{fid}",
                    local_source_dir=local_src,
                )
            )

        # Langkah 1-6: 6 Parallel T4x2 Pairs (12 new training runs: 3 windows + 3 Pareto points x {fold_00, fold_05})
        train_cfgs = build_configs_for_mode("04B2_WINDOW_AND_PARETO_ABLATION")
        if config_overrides:
            train_cfgs = [
                dataclasses.replace(c, **{k: v for k, v in config_overrides.items() if hasattr(c, k)})
                for c in train_cfgs
            ]
        print("=== TAHAP 04B-2 LANGKAH 1-6: Training 6 Pasangan Paralel T4x2 (Ablasi Jendela + Grid Pareto) ===", flush=True)
        trained_summaries = run_parallel_t4x2(
            configs=train_cfgs,
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            manifest_path=manifest_p,
            norm_stats_path=norm_p,
            out_root=active_work,
            force_parallel_subprocesses=force_parallel_subprocesses,
        )
        all_summaries = [*baseline_summaries, *trained_summaries]
        wall_sec = float(time.monotonic() - t0)

        # Organize per-run structured view keyed by (window_name, window_len, lookahead, fold_id)
        per_variant: dict[tuple[str, int, int], dict[str, dict[str, Any]]] = {}
        per_run_tel: dict[str, Any] = {}
        for s in all_summaries:
            rid = str(s["run_id"])
            win = str(s.get("window_name", "asym_dual_hann"))
            wlen = int(s.get("window_len", 32))
            la = int(s.get("lookahead", 2))
            fid = str(s["fold_id"])
            fe = s.get("final_full_eval", {})
            cm_comp = _extract_cm_diagnostics(fe.get("confusion_matrix_12x12", {}).get("mode_b_hsmm_comp"))
            dec_compact = _compact_decoder_view(fe.get("test_decoders", {}), is_p3=False)
            p3_compact = _compact_decoder_view(fe.get("p3_isolated_guitar_chords", {}), is_p3=True)

            run_record = {
                "run_id": rid,
                "fold_id": fid,
                "window_name": win,
                "window_len": wlen,
                "lookahead": la,
                "group_delay_ms": window_group_delay_ms(win),
                "reused_from_hf_prefix": s.get("reused_from_hf_prefix"),
                "epochs_completed": s.get("epochs_completed"),
                "early_stopped": s.get("early_stopped"),
                "safe_stopped": s.get("safe_stopped"),
                "elapsed_sec": s.get("elapsed_sec"),
                "mean_epoch_sec": s.get("mean_epoch_sec"),
                "peak_vram_mb": s.get("peak_vram_mb"),
                "hf_prefix": s.get("hf_prefix"),
                "val_ece_before": fe.get("val_ece_before"),
                "val_ece_after": fe.get("val_ece_after"),
                "test_ece_before": fe.get("test_ece_before"),
                "test_ece_after": fe.get("test_ece_after"),
                "decoders": dec_compact,
                "p3_decoders": p3_compact,
                "cm_comp_mode_b": cm_comp,
            }
            per_variant.setdefault((win, wlen, la), {})[fid] = run_record
            per_run_tel[rid] = {
                "fold_id": fid,
                "window_name": win,
                "window_len": wlen,
                "lookahead": la,
                "reused_from_hf_prefix": s.get("reused_from_hf_prefix"),
                "epochs_completed": s.get("epochs_completed"),
                "run_completed": s.get("run_completed"),
                "early_stopped": s.get("early_stopped"),
                "safe_stopped": s.get("safe_stopped"),
                "peak_vram_mb": s.get("peak_vram_mb"),
                "mean_epoch_sec": s.get("mean_epoch_sec"),
                "elapsed_sec": s.get("elapsed_sec"),
                "hf_prefix": s.get("hf_prefix"),
                "hf_backup": s.get("hf_backup"),
                "test_ece_before_state133": (fe.get("test_ece_before") or {}).get("state_133"),
                "test_ece_after_state133": (fe.get("test_ece_after") or {}).get("state_133"),
                "power5_to_maj_rate": cm_comp["power5_to_maj_rate"],
            }

        out_dir.mkdir(parents=True, exist_ok=True)
        score_keys = ("root", "majmin", "mirex", "triads", "sevenths", "spurious_changes_per_min")

        # Sub-Experiment A: Causal Window Ablation (W=32, L_a=2 across all 4 causal windows)
        win_order = ("asym_dual_hann", "sym_hann", "causal_gammatone", "hybrid_asym_vqt")
        window_rows: list[dict[str, Any]] = []
        window_summary: dict[str, Any] = {}
        for win in win_order:
            folds_d = per_variant.get((win, 32, 2), {})
            if not folds_d:
                continue
            gd_ms = window_group_delay_ms(win)
            lat_lv2 = algorithmic_latency_ms(win, 2, 2)
            f00 = folds_d.get("fold_00", {})
            f05 = folds_d.get("fold_05", {})

            def _pull(r: dict[str, Any], dec_k: str, split_k: str, metric_k: str) -> float | None:
                d = r.get("decoders", {}).get(dec_k, {})
                if split_k == "root_top":
                    val = d.get(metric_k)
                else:
                    val = d.get(split_k, {}).get(metric_k)
                return round(float(val), 6) if val is not None else None

            hsmm_2fold = _avg_metric_dicts(
                [r.get("decoders", {}).get("mode_b_hsmm", {}).get("comp", {}) for r in (f00, f05) if r],
                score_keys,
            )
            solo_2fold = _avg_metric_dicts(
                [r.get("decoders", {}).get("mode_b_hsmm", {}).get("solo", {}) for r in (f00, f05) if r],
                score_keys,
            )
            lv2_2fold = _avg_metric_dicts(
                [r.get("decoders", {}).get("live_lv2", {}).get("comp", {}) for r in (f00, f05) if r],
                score_keys,
            )
            p3_hsmm_2fold = _avg_metric_dicts(
                [r.get("p3_decoders", {}).get("mode_b_hsmm", {}) for r in (f00, f05) if r],
                ("root", "majmin", "mirex", "triads", "sevenths", "spurious_changes_reduction_vs_raw"),
            )
            p5_sup = sum(int(r.get("cm_comp_mode_b", {}).get("power5_support_frames", 0)) for r in (f00, f05) if r)
            p5_maj = sum(int(r.get("cm_comp_mode_b", {}).get("power5_to_maj_frames", 0)) for r in (f00, f05) if r)
            p5_rate = round(float(p5_maj / p5_sup) if p5_sup > 0 else 0.0, 6)

            f1_keys = tuple(f00.get("cm_comp_mode_b", {}).get("per_class_f1", {}).keys())
            mean_f1 = _avg_metric_dicts(
                [r.get("cm_comp_mode_b", {}).get("per_class_f1", {}) for r in (f00, f05) if r],
                f1_keys,
            )
            window_summary[win] = {
                "window_name": win,
                "window_len": 32,
                "lookahead": 2,
                "group_delay_ms": gd_ms,
                "live_lv2_latency_ms": lat_lv2,
                "fold_00_hsmm_comp": f00.get("decoders", {}).get("mode_b_hsmm", {}).get("comp"),
                "fold_05_hsmm_comp": f05.get("decoders", {}).get("mode_b_hsmm", {}).get("comp"),
                "mean_2fold_hsmm_comp": hsmm_2fold,
                "mean_2fold_hsmm_solo": solo_2fold,
                "mean_2fold_live_lv2_comp": lv2_2fold,
                "mean_2fold_p3_hsmm": p3_hsmm_2fold,
                "power5_to_maj_rate_pooled": p5_rate,
                "fold_00_power5_to_maj_rate": f00.get("cm_comp_mode_b", {}).get("power5_to_maj_rate"),
                "fold_05_power5_to_maj_rate": f05.get("cm_comp_mode_b", {}).get("power5_to_maj_rate"),
                "mean_2fold_per_class_f1": mean_f1,
            }
            window_rows.append(
                {
                    "window_name": win,
                    "window_len": 32,
                    "lookahead": 2,
                    "group_delay_ms": gd_ms,
                    "live_lv2_latency_ms": lat_lv2,
                    "f00_hsmm_root": _pull(f00, "mode_b_hsmm", "comp", "root"),
                    "f00_hsmm_majmin": _pull(f00, "mode_b_hsmm", "comp", "majmin"),
                    "f00_hsmm_mirex": _pull(f00, "mode_b_hsmm", "comp", "mirex"),
                    "f00_hsmm_triads": _pull(f00, "mode_b_hsmm", "comp", "triads"),
                    "f00_hsmm_sevenths": _pull(f00, "mode_b_hsmm", "comp", "sevenths"),
                    "f05_hsmm_root": _pull(f05, "mode_b_hsmm", "comp", "root"),
                    "f05_hsmm_majmin": _pull(f05, "mode_b_hsmm", "comp", "majmin"),
                    "f05_hsmm_mirex": _pull(f05, "mode_b_hsmm", "comp", "mirex"),
                    "f05_hsmm_triads": _pull(f05, "mode_b_hsmm", "comp", "triads"),
                    "f05_hsmm_sevenths": _pull(f05, "mode_b_hsmm", "comp", "sevenths"),
                    "mean_hsmm_root": hsmm_2fold.get("root"),
                    "mean_hsmm_majmin": hsmm_2fold.get("majmin"),
                    "mean_hsmm_mirex": hsmm_2fold.get("mirex"),
                    "mean_hsmm_triads": hsmm_2fold.get("triads"),
                    "mean_hsmm_sevenths": hsmm_2fold.get("sevenths"),
                    "mean_live_lv2_majmin": lv2_2fold.get("majmin"),
                    "mean_hsmm_solo_majmin": solo_2fold.get("majmin"),
                    "mean_p3_hsmm_majmin": p3_hsmm_2fold.get("majmin"),
                    "power5_to_maj_rate_pooled": p5_rate,
                }
            )

        # Sub-Experiment B: Full Pareto Grid across all (window_name, W, L_a) x {mode_a_raw, live_lv0..8, mode_b_hsmm}
        variant_order = [
            ("asym_dual_hann", 32, 1),
            ("asym_dual_hann", 32, 2),
            ("asym_dual_hann", 44, 2),
            ("asym_dual_hann", 44, 3),
            ("sym_hann", 32, 2),
            ("causal_gammatone", 32, 2),
            ("hybrid_asym_vqt", 32, 2),
        ]
        decoder_specs: list[tuple[str, int | None]] = [
            ("mode_a_raw", 0),
            ("live_lv0", 0),
            ("live_lv1", 1),
            ("live_lv2", 2),
            ("live_lv4", 4),
            ("live_lv8", 8),
            ("mode_b_hsmm", None),
        ]
        pareto_rows: list[dict[str, Any]] = []
        for win, wlen, la in variant_order:
            folds_d = per_variant.get((win, wlen, la), {})
            if not folds_d:
                continue
            gd_ms = window_group_delay_ms(win)
            la_ms = round(la * HOP_MS, 2)
            f00 = folds_d.get("fold_00", {})
            f05 = folds_d.get("fold_05", {})
            p5_sup = sum(int(r.get("cm_comp_mode_b", {}).get("power5_support_frames", 0)) for r in (f00, f05) if r)
            p5_maj = sum(int(r.get("cm_comp_mode_b", {}).get("power5_to_maj_frames", 0)) for r in (f00, f05) if r)
            p5_rate = round(float(p5_maj / p5_sup) if p5_sup > 0 else 0.0, 6)

            for dec_k, lv in decoder_specs:
                comp_list = [r.get("decoders", {}).get(dec_k, {}).get("comp", {}) for r in (f00, f05) if r]
                if not any(comp_list):
                    continue
                mean_comp = _avg_metric_dicts([c for c in comp_list if c], score_keys)
                frag_vals = [
                    float(r["decoders"][dec_k]["fragmentation_reduction_comp"])
                    for r in (f00, f05)
                    if r and r.get("decoders", {}).get(dec_k, {}).get("fragmentation_reduction_comp") is not None
                ]
                mean_frag = round(sum(frag_vals) / len(frag_vals), 6) if frag_vals else (0.0 if dec_k == "mode_a_raw" else None)
                p3_list = [r.get("p3_decoders", {}).get(dec_k, {}) for r in (f00, f05) if r]
                mean_p3 = _avg_metric_dicts([p for p in p3_list if p], ("root", "majmin", "mirex", "triads", "sevenths"))
                lv_ms = round(float(lv) * HOP_MS, 2) if lv is not None else None
                tot_lat_ms = algorithmic_latency_ms(win, la, lv) if lv is not None else None

                f00_c = f00.get("decoders", {}).get(dec_k, {}).get("comp", {}) if f00 else {}
                f05_c = f05.get("decoders", {}).get(dec_k, {}).get("comp", {}) if f05 else {}
                pareto_rows.append(
                    {
                        "window_name": win,
                        "window_len": wlen,
                        "lookahead": la,
                        "decoder": dec_k,
                        "viterbi_lag": lv if lv is not None else "offline",
                        "group_delay_ms": gd_ms,
                        "lookahead_ms": la_ms,
                        "viterbi_lag_ms": lv_ms if lv_ms is not None else "offline",
                        "algorithmic_latency_ms": tot_lat_ms if tot_lat_ms is not None else "offline",
                        "f00_comp_majmin": f00_c.get("majmin"),
                        "f05_comp_majmin": f05_c.get("majmin"),
                        "mean_comp_root": mean_comp.get("root"),
                        "mean_comp_majmin": mean_comp.get("majmin"),
                        "mean_comp_mirex": mean_comp.get("mirex"),
                        "mean_comp_triads": mean_comp.get("triads"),
                        "mean_comp_sevenths": mean_comp.get("sevenths"),
                        "mean_comp_spur_per_min": mean_comp.get("spurious_changes_per_min"),
                        "mean_comp_frag_reduction": mean_frag,
                        "mean_p3_majmin": mean_p3.get("majmin"),
                        "power5_to_maj_rate_pooled": p5_rate,
                        "is_realtime": lv is not None,
                    }
                )

        # Compute non-dominated Pareto front among real-time (latency_ms, mean_comp_majmin) points
        rt_rows = [r for r in pareto_rows if r["is_realtime"] and r.get("mean_comp_majmin") is not None]
        for r in pareto_rows:
            if not r["is_realtime"] or r.get("mean_comp_majmin") is None:
                r["is_pareto_optimal_majmin"] = False
                continue
            lat_i = float(r["algorithmic_latency_ms"])
            acc_i = float(r["mean_comp_majmin"])
            dominated = any(
                (float(o["algorithmic_latency_ms"]) <= lat_i and float(o["mean_comp_majmin"]) >= acc_i)
                and (float(o["algorithmic_latency_ms"]) < lat_i or float(o["mean_comp_majmin"]) > acc_i)
                for o in rt_rows
            )
            r["is_pareto_optimal_majmin"] = not dominated

        best_win = max(
            window_summary.values(),
            key=lambda w: (
                float(w["mean_2fold_hsmm_comp"].get("majmin", 0.0)),
                float(w["mean_2fold_hsmm_comp"].get("triads", 0.0)),
                -float(w["group_delay_ms"]),
            ),
        )["window_name"]

        asym_variants = [
            (wlen, la)
            for (wname, wlen, la) in per_variant
            if wname == "asym_dual_hann"
        ]
        best_w_la = max(
            asym_variants,
            key=lambda wl: (
                float(
                    _avg_metric_dicts(
                        [per_variant[("asym_dual_hann", wl[0], wl[1])][f]["decoders"]["mode_b_hsmm"]["comp"] for f in ("fold_00", "fold_05") if f in per_variant[("asym_dual_hann", wl[0], wl[1])]],
                        ("majmin", "triads"),
                    ).get("majmin", 0.0)
                ),
                float(
                    _avg_metric_dicts(
                        [per_variant[("asym_dual_hann", wl[0], wl[1])][f]["decoders"]["mode_b_hsmm"]["comp"] for f in ("fold_00", "fold_05") if f in per_variant[("asym_dual_hann", wl[0], wl[1])]],
                        ("majmin", "triads"),
                    ).get("triads", 0.0)
                ),
            ),
        )

        # Write strictly 3 lightweight report files
        win_csv = out_dir / "phase04b2_window_ablation.csv"
        if window_rows:
            w_cols = list(window_rows[0].keys())
            with win_csv.open("w", newline="", encoding="utf-8") as fh:
                wr = csv.DictWriter(fh, fieldnames=w_cols)
                wr.writeheader()
                wr.writerows(window_rows)

        pareto_csv = out_dir / "phase04b2_pareto_grid.csv"
        if pareto_rows:
            p_cols = list(pareto_rows[0].keys())
            with pareto_csv.open("w", newline="", encoding="utf-8") as fh:
                pr = csv.DictWriter(fh, fieldnames=p_cols)
                pr.writeheader()
                pr.writerows(pareto_rows)

        summary_obj = {
            "schema_version": "1.2.0",
            "stage": "04B2_WINDOW_AND_PARETO_ABLATION",
            "git_commit": (bundle_dir / "git_commit.txt").read_text(encoding="utf-8").strip(),
            "hardware": {
                "cuda_device_count": n_gpus,
                "gpu_names": gpu_names,
                "parallel_t4x2_active": n_gpus >= 2,
                "torch_version": str(torch.__version__),
                "cuda_version": str(torch.version.cuda),
            },
            "hf_guard": hf_guard_info,
            "locked_config": {
                "track": "B",
                "synth_loss_weight": 0.5,
                "batch_size": 256,
                "lr": 1.5e-3,
                "frame_stride": 2,
                "random_stride_phase": True,
                "gpu_augment": True,
                "num_workers": 0,
                "live_lags": list(live_lags_04b2),
                "folds": ["fold_00", "fold_05"],
            },
            "wall_sec_total": round(wall_sec, 2),
            "wall_hours_total": round(wall_sec / 3600.0, 4),
            "per_run_telemetry": per_run_tel,
            "window_ablation": window_summary,
            "pareto_grid": pareto_rows,
            "recommendations": {
                "winner_window_by_2fold_hsmm": best_win,
                "winner_asym_w_la_by_2fold_hsmm": {"window_len": best_w_la[0], "lookahead": best_w_la[1]},
                "pareto_optimal_realtime_points": [
                    {
                        "window_name": r["window_name"],
                        "window_len": r["window_len"],
                        "lookahead": r["lookahead"],
                        "viterbi_lag": r["viterbi_lag"],
                        "algorithmic_latency_ms": r["algorithmic_latency_ms"],
                        "mean_comp_majmin": r["mean_comp_majmin"],
                        "mean_comp_triads": r["mean_comp_triads"],
                    }
                    for r in pareto_rows
                    if r.get("is_pareto_optimal_majmin")
                ],
            },
        }
        (out_dir / "phase04b2_ablation_summary.json").write_text(
            json.dumps(summary_obj, indent=2) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "stage": "04B2_WINDOW_AND_PARETO_ABLATION",
                    "wall_hours": summary_obj["wall_hours_total"],
                    "winner_window": best_win,
                    "winner_asym_w_la": best_w_la,
                    "pareto_points": len(pareto_rows),
                },
                indent=2,
            ),
            flush=True,
        )
        return summary_obj
    finally:
        shutil.rmtree(active_work, ignore_errors=True)
        shutil.rmtree(Path(tempfile.gettempdir()) / "fretcraft_work", ignore_errors=True)


def build_configs_for_mode(mode: str) -> list[TrainConfig]:
    from train.trainer import TrainConfig

    m = mode.strip().upper()
    if m == "04A_CALIBRATE_FOLD0":
        return [
            TrainConfig(
                run_id=f"fold_00_sw{sw}",
                track="B",
                window_name="asym_dual_hann",
                window_len=32,
                lookahead=2,
                protocol="P1_LOPO",
                fold_id="fold_00",
                epochs=30,
                warmup_epochs=3,
                early_stopping_patience=7,
                batch_size=256,
                lr=1.5e-3,
                weight_decay=1e-4,
                synth_loss_weight=sw,
                include_synth=True,
                include_guitar_techs_masked=False,
                augment_train=True,
                gpu_augment=True,
                preload_ram=True,
                frame_stride=2,
                random_stride_phase=True,
                num_workers=0,
                eval_batch_size=512,
                safe_stop_minutes=675.0,
                hf_repo_id=HF_CHECKPOINT_REPO,
                hf_run_prefix=f"phase04a_calibrate/fold_00_sw{sw}",
                enable_hf_backup=True,
                run_final_full_eval=True,
                keep_local_weights=False,
                seed=42,
            )
            for sw in (1.0, 0.5)
        ]
    if m == "04B1_TRACKB_6FOLD_AND_P2":
        pair_specs = [
            ("fold_01", "P1_LOPO", "fold_01"),
            ("fold_02", "P1_LOPO", "fold_02"),
            ("fold_03", "P1_LOPO", "fold_03"),
            ("fold_04", "P1_LOPO", "fold_04"),
            ("fold_05", "P1_LOPO", "fold_05"),
            ("p2_lpo_fold_00", "P2_LPO", "fold_00"),
        ]
        return [
            TrainConfig(
                run_id=rid,
                track="B",
                window_name="asym_dual_hann",
                window_len=32,
                lookahead=2,
                protocol=proto,
                fold_id=fid,
                epochs=30,
                warmup_epochs=3,
                early_stopping_patience=7,
                batch_size=256,
                lr=1.5e-3,
                weight_decay=1e-4,
                synth_loss_weight=0.5,
                include_synth=True,
                include_guitar_techs_masked=False,
                augment_train=True,
                gpu_augment=True,
                preload_ram=True,
                frame_stride=2,
                random_stride_phase=True,
                num_workers=0,
                eval_batch_size=512,
                safe_stop_minutes=675.0,
                hf_repo_id=HF_CHECKPOINT_REPO,
                hf_run_prefix=f"phase04b1_trackb/{rid}",
                enable_hf_backup=True,
                run_final_full_eval=True,
                keep_local_weights=False,
                seed=42,
            )
            for rid, proto, fid in pair_specs
        ]
    if m == "04B2_WINDOW_AND_PARETO_ABLATION":
        pair_specs = [
            # Sub-Experiment A: 3 remaining causal windows at W=32, L_a=2 (asym_dual_hann reused from 04B-1)
            ("win_sym_hann_w32_la2_fold00", "sym_hann", 32, 2, "fold_00"),
            ("win_sym_hann_w32_la2_fold05", "sym_hann", 32, 2, "fold_05"),
            ("win_causal_gammatone_w32_la2_fold00", "causal_gammatone", 32, 2, "fold_00"),
            ("win_causal_gammatone_w32_la2_fold05", "causal_gammatone", 32, 2, "fold_05"),
            ("win_hybrid_asym_vqt_w32_la2_fold00", "hybrid_asym_vqt", 32, 2, "fold_00"),
            ("win_hybrid_asym_vqt_w32_la2_fold05", "hybrid_asym_vqt", 32, 2, "fold_05"),
            # Sub-Experiment B: Context & lookahead Pareto grid on asym_dual_hann
            ("pareto_asym_w32_la1_fold00", "asym_dual_hann", 32, 1, "fold_00"),
            ("pareto_asym_w32_la1_fold05", "asym_dual_hann", 32, 1, "fold_05"),
            ("pareto_asym_w44_la2_fold00", "asym_dual_hann", 44, 2, "fold_00"),
            ("pareto_asym_w44_la2_fold05", "asym_dual_hann", 44, 2, "fold_05"),
            ("pareto_asym_w44_la3_fold00", "asym_dual_hann", 44, 3, "fold_00"),
            ("pareto_asym_w44_la3_fold05", "asym_dual_hann", 44, 3, "fold_05"),
        ]
        return [
            TrainConfig(
                run_id=rid,
                track="B",
                window_name=win,
                window_len=wlen,
                lookahead=la,
                protocol="P1_LOPO",
                fold_id=fid,
                epochs=30,
                warmup_epochs=3,
                early_stopping_patience=7,
                batch_size=256,
                lr=1.5e-3,
                weight_decay=1e-4,
                synth_loss_weight=0.5,
                include_synth=True,
                include_guitar_techs_masked=False,
                augment_train=True,
                gpu_augment=True,
                preload_ram=True,
                frame_stride=2,
                random_stride_phase=True,
                num_workers=0,
                eval_batch_size=512,
                safe_stop_minutes=675.0,
                live_lags=(0, 1, 2, 4, 8),
                hf_repo_id=HF_CHECKPOINT_REPO,
                hf_run_prefix=f"phase04b2_ablations/{rid}",
                enable_hf_backup=True,
                run_final_full_eval=True,
                keep_local_weights=False,
                seed=42,
            )
            for rid, win, wlen, la, fid in pair_specs
        ]
    if m == "04B3_TRACKB_HYBRID_VQT_6FOLD":
        pair_specs = [
            ("fold_01", "P1_LOPO", "fold_01"),
            ("fold_02", "P1_LOPO", "fold_02"),
            ("fold_03", "P1_LOPO", "fold_03"),
            ("fold_04", "P1_LOPO", "fold_04"),
            ("p2_lpo_fold_00", "P2_LPO", "fold_00"),
        ]
        return [
            TrainConfig(
                run_id=rid,
                track="B",
                window_name="hybrid_asym_vqt",
                window_len=32,
                lookahead=2,
                protocol=proto,
                fold_id=fid,
                epochs=30,
                warmup_epochs=3,
                early_stopping_patience=7,
                batch_size=256,
                lr=1.5e-3,
                weight_decay=1e-4,
                synth_loss_weight=0.5,
                quality_class_weights={"5": 1.35},
                include_synth=True,
                include_guitar_techs_masked=False,
                augment_train=True,
                gpu_augment=True,
                preload_ram=True,
                frame_stride=2,
                random_stride_phase=True,
                num_workers=0,
                eval_batch_size=512,
                safe_stop_minutes=675.0,
                live_lags=(1, 2, 4),
                hf_repo_id=HF_CHECKPOINT_REPO,
                hf_run_prefix=f"phase04b3_trackb_vqt/{rid}",
                enable_hf_backup=True,
                run_final_full_eval=True,
                keep_local_weights=False,
                seed=42,
            )
            for rid, proto, fid in pair_specs
        ]
    if m == "04B4_TRACKA_KD_6FOLD_AND_ABLATION":
        specs = [
            ("fold_00", "P1_LOPO", "fold_00", 2.0),
            ("fold_01", "P1_LOPO", "fold_01", 2.0),
            ("fold_02", "P1_LOPO", "fold_02", 2.0),
            ("fold_03", "P1_LOPO", "fold_03", 2.0),
            ("fold_04", "P1_LOPO", "fold_04", 2.0),
            ("fold_05", "P1_LOPO", "fold_05", 2.0),
            ("p2_lpo_fold_00", "P2_LPO", "fold_00", 2.0),
            ("kd_temp_t10_fold05", "P1_LOPO", "fold_05", 1.0),
            ("kd_temp_t40_fold05", "P1_LOPO", "fold_05", 4.0),
            ("kd_temp_t10_fold00", "P1_LOPO", "fold_00", 1.0),
            ("kd_temp_t40_fold00", "P1_LOPO", "fold_00", 4.0),
        ]
        return [
            TrainConfig(
                run_id=rid,
                track="A",
                window_name="hybrid_asym_vqt",
                window_len=32,
                lookahead=2,
                protocol=proto,
                fold_id=fid,
                epochs=30,
                warmup_epochs=3,
                early_stopping_patience=7,
                batch_size=256,
                lr=1.5e-3,
                weight_decay=1e-4,
                synth_loss_weight=0.5,
                quality_class_weights={"5": 1.35},
                include_synth=True,
                include_guitar_techs_masked=False,
                kd_lambda_start=0.5,
                kd_lambda_end=0.1,
                kd_temperature=temp,
                kd_schedule="cosine",
                kd_on_unlabeled=False,
                augment_train=True,
                gpu_augment=True,
                preload_ram=True,
                frame_stride=2,
                random_stride_phase=True,
                num_workers=0,
                eval_batch_size=512,
                safe_stop_minutes=675.0,
                live_lags=(0, 1, 2, 4, 8),
                hf_repo_id=HF_CHECKPOINT_REPO,
                hf_run_prefix=f"phase04b4_tracka_kd/{rid}",
                enable_hf_backup=True,
                run_final_full_eval=True,
                keep_local_weights=False,
                seed=42,
            )
            for rid, proto, fid, temp in specs
        ]
    if m == "04B5_TRACKA_KD_T1_SPRINT":
        specs_4b5 = [
            ("fold_01", "P1_LOPO", "fold_01"),
            ("fold_02", "P1_LOPO", "fold_02"),
            ("fold_03", "P1_LOPO", "fold_03"),
            ("fold_04", "P1_LOPO", "fold_04"),
            ("p2_lpo_fold_00", "P2_LPO", "fold_00"),
        ]
        return [
            TrainConfig(
                run_id=rid,
                track="A",
                window_name="hybrid_asym_vqt",
                window_len=32,
                lookahead=2,
                protocol=proto,
                fold_id=fid,
                epochs=30,
                warmup_epochs=3,
                early_stopping_patience=7,
                batch_size=256,
                lr=1.5e-3,
                weight_decay=1e-4,
                synth_loss_weight=0.5,
                quality_class_weights={"5": 1.35},
                include_synth=True,
                include_guitar_techs_masked=False,
                kd_lambda_start=0.5,
                kd_lambda_end=0.1,
                kd_temperature=1.0,
                kd_schedule="cosine",
                kd_on_unlabeled=False,
                augment_train=True,
                gpu_augment=True,
                preload_ram=True,
                frame_stride=2,
                random_stride_phase=True,
                num_workers=0,
                eval_batch_size=512,
                safe_stop_minutes=675.0,
                live_lags=(0, 1, 2, 4, 8),
                hf_repo_id=HF_CHECKPOINT_REPO,
                hf_run_prefix=f"phase04b5_tracka_kd_t1/{rid}",
                enable_hf_backup=True,
                run_final_full_eval=True,
                keep_local_weights=False,
                seed=42,
            )
            for rid, proto, fid in specs_4b5
        ]
    if m == "04_TRAIN_TRACK_B":
        return [
            TrainConfig(
                run_id=f"trackB_asym_w32_la2_fold{i:02d}",
                track="B",
                window_name="asym_dual_hann",
                window_len=32,
                lookahead=2,
                protocol="P1_LOPO",
                fold_id=f"fold_{i:02d}",
                enable_hf_backup=True,
            )
            for i in range(6)
        ]
    if m == "04_TRAIN_TRACK_A":
        return [
            TrainConfig(
                run_id=f"trackA_asym_w32_la2_fold{i:02d}",
                track="A",
                window_name="asym_dual_hann",
                window_len=32,
                lookahead=2,
                protocol="P1_LOPO",
                fold_id=f"fold_{i:02d}",
                enable_hf_backup=True,
            )
            for i in range(6)
        ]
    if m == "04_ABLATION_WINDOWS":
        return [
            TrainConfig(
                run_id=f"ablation_{win}_w32_la2_fold00",
                track="B",
                window_name=win,
                window_len=32,
                lookahead=2,
                protocol="P1_LOPO",
                fold_id="fold_00",
                enable_hf_backup=True,
            )
            for win in ("sym_hann", "asym_dual_hann", "causal_gammatone", "hybrid_asym_vqt")
        ]
    if m == "04_PARETO_GRID":
        return [
            TrainConfig(
                run_id=f"pareto_w{w}_la{la}_fold00",
                track="B",
                window_name="asym_dual_hann",
                window_len=w,
                lookahead=la,
                protocol="P1_LOPO",
                fold_id="fold_00",
                enable_hf_backup=True,
            )
            for w in (32, 44)
            for la in (1, 2, 3)
        ]
    raise ValueError(f"Unsupported GPU stage mode: {mode!r}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="FretCraft Kaggle T4x2 GPU Dispatcher")
    parser.add_argument("--mode", type=str, required=True)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"))
    args, extra = parser.parse_known_args(argv)

    sys.path.insert(0, str(args.bundle_dir))
    mode_u = args.mode.strip().upper()
    if mode_u in (
        "07A_PILAR2_ACOUSTICPRO_6FOLD",
        "07B_PILAR2_STUDIOSYM_6FOLD",
        "07C_EXPORT_PILAR2_ONNX_AND_GATES",
    ):
        if mode_u == "07C_EXPORT_PILAR2_ONNX_AND_GATES":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        from train.kaggle.dispatch_pilar2 import main as pilar2_main

        pilar2_main(
            [
                "--mode",
                args.mode,
                "--bundle-dir",
                str(args.bundle_dir),
                "--out-dir",
                str(args.out_dir),
                *extra,
            ]
        )
        return
    if mode_u == "CHECK_ENV_AND_SECRET":
        run_check_env_and_secret(bundle_dir=args.bundle_dir, out_dir=args.out_dir)
        return

    hf_guard_info = require_hf_token_write_guard(HF_CHECKPOINT_REPO, args.out_dir)
    ensure_gpu_runtime_deps(args.bundle_dir, require_onnx=(mode_u == "05_EXPORT_ONNX_AND_PARITY"))

    shards_dir = find_mounted_dir("shards_index.json", "student_asym_dual_hann_fp16.bin")
    labels_dir = find_labels_dir()
    if mode_u == "04A_CALIBRATE_FOLD0":
        run_04a_calibrate_fold0(
            bundle_dir=args.bundle_dir,
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            out_dir=args.out_dir,
            hf_guard_info=hf_guard_info,
        )
        return
    if mode_u == "04B1_TRACKB_6FOLD_AND_P2":
        run_04b1_trackb_6fold_and_p2(
            bundle_dir=args.bundle_dir,
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            out_dir=args.out_dir,
            hf_guard_info=hf_guard_info,
        )
        return
    if mode_u == "04B2_WINDOW_AND_PARETO_ABLATION":
        run_04b2_window_and_pareto_ablation(
            bundle_dir=args.bundle_dir,
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            out_dir=args.out_dir,
            hf_guard_info=hf_guard_info,
        )
        return
    if mode_u == "04B3_TRACKB_HYBRID_VQT_6FOLD":
        run_04b3_trackb_hybrid_vqt_6fold(
            bundle_dir=args.bundle_dir,
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            out_dir=args.out_dir,
            hf_guard_info=hf_guard_info,
        )
        return
    if mode_u == "04B4_TRACKA_KD_6FOLD_AND_ABLATION":
        run_04b4_tracka_kd_6fold_and_ablation(
            bundle_dir=args.bundle_dir,
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            out_dir=args.out_dir,
            hf_guard_info=hf_guard_info,
        )
        return
    if mode_u == "04B5_TRACKA_KD_T1_SPRINT":
        run_04b5_tracka_kd_t1_sprint(
            bundle_dir=args.bundle_dir,
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            out_dir=args.out_dir,
            hf_guard_info=hf_guard_info,
        )
        return
    if mode_u == "05_EXPORT_ONNX_AND_PARITY":
        run_05_export_onnx_and_parity(
            bundle_dir=args.bundle_dir,
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            out_dir=args.out_dir,
            hf_guard_info=hf_guard_info,
        )
        return

    from train.trainer import run_parallel_t4x2

    manifest_p = args.bundle_dir / "shared" / "split_manifest.json"
    norm_p = shards_dir / "norm_stats.json"
    if not norm_p.exists():
        norm_p = args.bundle_dir / "shared" / "norm_stats.json"

    configs = build_configs_for_mode(args.mode)
    run_parallel_t4x2(
        configs=configs,
        shards_dir=shards_dir,
        labels_dir=labels_dir,
        manifest_path=manifest_p,
        norm_stats_path=norm_p,
        out_root=args.out_dir,
    )


if __name__ == "__main__":
    main()
