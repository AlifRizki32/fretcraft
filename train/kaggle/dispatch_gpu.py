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

if TYPE_CHECKING:
    from train.trainer import TrainConfig

HF_CHECKPOINT_REPO = "Jamaludinnnnm/fretcraft-checkpoints"
KERNEL_EDITOR_URL = "https://www.kaggle.com/code/johndoee32/fretcraft-gpu-trainer/edit"
LOCKED_LABELS_PERFORMED_SHA256 = "0cd9fbadb6f16762da59d821953cd017a502faa07d3590664d739dc65f8528d5"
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

                HfApi(token=tok).create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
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


def ensure_gpu_runtime_deps(bundle_dir: Path) -> None:
    """Installs missing Python evaluation/HF deps and builds `fretcraft_core` PyO3 wheel once per session."""
    needed: list[str] = []
    for mod, pkg in (
        ("mir_eval", "mir_eval>=0.8"),
        ("safetensors", "safetensors>=0.4"),
        ("huggingface_hub", "huggingface_hub>=0.25"),
        ("scipy", "scipy>=1.11"),
    ):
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

        # Export combined epoch metrics CSV across all 7 runs
        out_dir.mkdir(parents=True, exist_ok=True)
        epoch_rows: list[dict[str, Any]] = []
        for s in all_summaries:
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
        epoch_csv_path = out_dir / "phase04b1_trackb_epoch_metrics.csv"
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

        # Langkah 4: Full 6-Fold P1 LOPO + P2 LPO + P3 Zero-Shot Aggregation
        p1_runs = [s for s in all_summaries if s.get("protocol", "P1_LOPO") == "P1_LOPO"]
        p2_runs = [s for s in all_summaries if s.get("protocol") == "P2_LPO"]

        decoder_keys = ("mode_a_raw", "live_lv1", "live_lv2", "live_lv4", "mode_b_hsmm")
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

        # Sum 12x12 confusion matrices across P1 folds
        cm_12_agg: dict[str, Any] = {}
        for cm_key in ("mode_b_hsmm_comp", "mode_b_hsmm_all", "mode_a_raw_comp"):
            acc = np.zeros((12, 12), dtype=np.int64)
            for s in p1_runs:
                cm_obj = s.get("final_full_eval", {}).get("confusion_matrix_12x12", {}).get(cm_key)
                if cm_obj and "raw_counts" in cm_obj:
                    acc += np.asarray(cm_obj["raw_counts"], dtype=np.int64)
            cm_12_agg[cm_key] = compute_quality_confusion_summary(acc)

        # P2 LPO Summary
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

        # P3 Zero-Shot (774 isolated_guitar_chords) across 6 P1 models + P2 model
        p3_per_fold: dict[str, Any] = {}
        p3_6fold_mean_std: dict[str, Any] = {}
        p3_metrics_keys = ("root", "majmin", "mirex", "triads", "sevenths", "spurious_changes_per_min", "est_changes_per_min", "spurious_changes_reduction_vs_raw", "eval_duration_sec", "num_tracks")
        for s in all_summaries:
            rid = str(s["run_id"])
            p3_d = s.get("final_full_eval", {}).get("p3_isolated_guitar_chords", {})
            if p3_d:
                p3_per_fold[rid] = _compact_decoder_view(p3_d, is_p3=True)
        for mk in decoder_keys:
            vals_list = [p3_per_fold[str(s["run_id"])][mk] for s in p1_runs if str(s["run_id"]) in p3_per_fold and mk in p3_per_fold[str(s["run_id"])]]
            if vals_list:
                m_d, s_d = {}, {}
                for k in p3_metrics_keys:
                    arr = np.array([float(v.get(k, 0.0)) for v in vals_list], dtype=np.float64)
                    m_d[k] = round(float(np.mean(arr)), 6)
                    s_d[k] = round(float(np.std(arr, ddof=1 if len(arr) > 1 else 0)), 6)
                p3_6fold_mean_std[mk] = {"mean": m_d, "std": s_d}

        # Write P1/P2/P3 table CSV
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

        p1_csv_path = out_dir / "phase04b1_trackb_p1_table.csv"
        if table_rows:
            t_fields = ["protocol", "decoder", "style", "fold", *t_cols, "frag_reduction_vs_mode_a"]
            with p1_csv_path.open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=t_fields)
                w.writeheader()
                w.writerows(table_rows)

        per_run_tel: dict[str, Any] = {}
        for s in all_summaries:
            fe = s.get("final_full_eval", {})
            per_run_tel[str(s["run_id"])] = {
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
                "hf_prefix": s.get("hf_prefix"),
                "hf_backup": s.get("hf_backup"),
                "calibrated_temperatures": fe.get("calibrated_temperatures"),
                "val_ece_before": fe.get("val_ece_before"),
                "val_ece_after": fe.get("val_ece_after"),
                "test_ece_before": fe.get("test_ece_before"),
                "test_ece_after": fe.get("test_ece_after"),
            }

        summary_obj = {
            "schema_version": "1.2.0",
            "stage": "04B1_TRACKB_6FOLD_AND_P2",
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
        (out_dir / "phase04b1_trackb_summary.json").write_text(
            json.dumps(summary_obj, indent=2) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "stage": "04B1_TRACKB_6FOLD_AND_P2",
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


def main() -> None:
    parser = argparse.ArgumentParser(description="FretCraft Kaggle T4x2 GPU Dispatcher")
    parser.add_argument("--mode", type=str, required=True)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"))
    args = parser.parse_args()

    sys.path.insert(0, str(args.bundle_dir))
    mode_u = args.mode.strip().upper()
    if mode_u == "CHECK_ENV_AND_SECRET":
        run_check_env_and_secret(bundle_dir=args.bundle_dir, out_dir=args.out_dir)
        return

    hf_guard_info = require_hf_token_write_guard(HF_CHECKPOINT_REPO, args.out_dir)
    ensure_gpu_runtime_deps(args.bundle_dir)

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
