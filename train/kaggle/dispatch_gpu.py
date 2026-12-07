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
