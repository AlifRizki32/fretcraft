"""Mandatory Pre-Cloud Finishing Gate (`AGENT_RULES.md` §12).

Blocks any Kaggle Cloud upload unless ALL 6 checks pass locally:
1. AST + bytecode compile across `python/`, `train/`, `scripts/`, `tests/`.
2. Stage-2 SHA-256 contract lock integrity (`scripts/verify_locks.py`).
3. Zero-Local-Dataset, Zero-Local-Weights, & Zero-Secret-Leak audit.
4. Cloud multi-GPU & Linux container static safety audit (`importlib.invalidate_caches`,
   `num_workers == 0` under `gpu_augment`, HF Hub `412` retry/backoff, and no automated
   `kaggle kernels push` against `gpu_trainer`).
5. Real 2-subprocess parallel `T4x2` end-to-end simulation of `run_04a_calibrate_fold0`
   on a temporary synthetic mini-shard (verifying JSON + 2 CSVs + 0 `.safetensors` in `out_dir`).
6. Bundle size `< 2048 KB` & `SECURITY_CHECK=PASS` (unless `--skip-bundle-dry-run` when called inside `build_code_bundle.py`).
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def check_1_ast_and_bytecode() -> int:
    count = 0
    with tempfile.TemporaryDirectory() as td:
        for folder in ("python", "train", "scripts", "tests"):
            base = ROOT / folder
            if not base.exists():
                continue
            for py in sorted(base.rglob("*.py")):
                if "__pycache__" in py.parts:
                    continue
                src = py.read_text(encoding="utf-8")
                ast.parse(src, filename=str(py))
                py_compile.compile(str(py), cfile=str(Path(td) / f"m_{count}.pyc"), doraise=True)
                count += 1
    print(f"[GATE 1/6 PASS] AST & bytecode compile clean across {count} Python modules.")
    return count


def check_2_stage2_locks() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_locks.py")],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or "LOCKS_VERIFIED=True" not in (proc.stdout or ""):
        raise RuntimeError(f"Stage-2 locks check failed:\n{proc.stdout}\n{proc.stderr}")
    print(f"[GATE 2/6 PASS] {proc.stdout.strip()}")


def check_3_zero_local_and_security() -> None:
    bad_exts = {
        ".wav", ".mp3", ".flac", ".jams", ".zip", ".tar", ".gz",
        ".bin", ".safetensors", ".pt", ".pth", ".ckpt", ".onnx", ".kaggle-partial",
    }
    skip_dirs = {".git", ".venv", "target", "node_modules", ".pytest_cache", "__pycache__", ".tools"}
    bad_items: list[str] = []
    secret_pats = [re.compile(r"KGAT_[A-Za-z0-9_-]{10,}"), re.compile(r"hf_[A-Za-z0-9]{15,}")]
    secret_hits: list[str] = []

    for p in ROOT.rglob("*"):
        if any(part in skip_dirs for part in p.parts):
            continue
        if p.is_dir() and p.name == "data_raw":
            bad_items.append(str(p) + "/")
            continue
        if not p.is_file():
            continue
        if p.suffix.lower() in bad_exts:
            bad_items.append(str(p))
        if p.suffix.lower() in {".py", ".rs", ".md", ".json", ".toml", ".txt", ".sh", ".yml", ".yaml"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if any(pat.search(txt) for pat in secret_pats):
                secret_hits.append(str(p))

    if bad_items:
        raise RuntimeError(f"Prohibited dataset/weight files found locally: {bad_items}")
    if secret_hits:
        raise RuntimeError(f"Potential secret token leak detected in: {secret_hits}")
    print("[GATE 3/6 PASS] ZERO_LOCAL_DATASET_VERIFIED=True & SECURITY_GATE_PASSED=True.")


def check_4_cloud_container_hazards() -> None:
    from train.kaggle import dispatch_gpu
    from train import trainer

    disp_src = inspect.getsource(dispatch_gpu.ensure_gpu_runtime_deps)
    if "invalidate_caches()" not in disp_src:
        raise RuntimeError("dispatch_gpu.ensure_gpu_runtime_deps missing importlib.invalidate_caches()!")

    for mode_chk, exp_n in (
        ("04A_CALIBRATE_FOLD0", 2),
        ("04B1_TRACKB_6FOLD_AND_P2", 6),
        ("04B2_WINDOW_AND_PARETO_ABLATION", 12),
        ("04B3_TRACKB_HYBRID_VQT_6FOLD", 5),
        ("04B4_TRACKA_KD_6FOLD_AND_ABLATION", 11),
        ("04B5_TRACKA_KD_T1_SPRINT", 5),
    ):
        cfgs = dispatch_gpu.build_configs_for_mode(mode_chk)
        if len(cfgs) != exp_n:
            raise RuntimeError(f"Expected {exp_n} configs for {mode_chk}, got {len(cfgs)}")
        for c in cfgs:
            if c.num_workers != 0:
                raise RuntimeError(f"Config {c.run_id} has num_workers={c.num_workers} (must be 0 to prevent /dev/shm Bus error)!")
            if not c.gpu_augment or not c.preload_ram:
                raise RuntimeError(f"Config {c.run_id} must set gpu_augment=True and preload_ram=True!")
            if c.keep_local_weights:
                raise RuntimeError(f"Config {c.run_id} must set keep_local_weights=False!")
            if mode_chk in (
                "04B1_TRACKB_6FOLD_AND_P2",
                "04B2_WINDOW_AND_PARETO_ABLATION",
                "04B3_TRACKB_HYBRID_VQT_6FOLD",
                "04B4_TRACKA_KD_6FOLD_AND_ABLATION",
                "04B5_TRACKA_KD_T1_SPRINT",
            ) and abs(c.synth_loss_weight - 0.5) > 1e-6:
                raise RuntimeError(f"Config {c.run_id} must lock winning synth_loss_weight=0.5, got {c.synth_loss_weight}")
            if mode_chk in ("04B2_WINDOW_AND_PARETO_ABLATION", "04B4_TRACKA_KD_6FOLD_AND_ABLATION", "04B5_TRACKA_KD_T1_SPRINT") and tuple(c.live_lags) != (0, 1, 2, 4, 8):
                raise RuntimeError(f"Config {c.run_id} must use live_lags=(0, 1, 2, 4, 8), got {c.live_lags}")
            if mode_chk in ("04B3_TRACKB_HYBRID_VQT_6FOLD", "04B4_TRACKA_KD_6FOLD_AND_ABLATION", "04B5_TRACKA_KD_T1_SPRINT"):
                if c.window_name != "hybrid_asym_vqt" or c.quality_class_weights != {"5": 1.35}:
                    raise RuntimeError(f"Config {c.run_id} must use hybrid_asym_vqt + quality_class_weights={{'5': 1.35}}, got {c.window_name}, {c.quality_class_weights}")
            if mode_chk in ("04B4_TRACKA_KD_6FOLD_AND_ABLATION", "04B5_TRACKA_KD_T1_SPRINT"):
                if c.track != "A" or abs(c.kd_lambda_start - 0.5) > 1e-6 or abs(c.kd_lambda_end - 0.1) > 1e-6 or c.kd_on_unlabeled:
                    raise RuntimeError(f"Config {c.run_id} invalid Track A KD contract: track={c.track}, lambda={c.kd_lambda_start}->{c.kd_lambda_end}, kd_on_unlabeled={c.kd_on_unlabeled}")
            if mode_chk == "04B5_TRACKA_KD_T1_SPRINT":
                if abs(c.kd_temperature - 1.0) > 1e-6 or not str(c.hf_run_prefix).startswith("phase04b5_tracka_kd_t1/"):
                    raise RuntimeError(f"Config {c.run_id} invalid 04B5 T=1.0 contract: T={c.kd_temperature}, prefix={c.hf_run_prefix}")

    bkp_src = inspect.getsource(trainer.backup_state_to_hf_private)
    if "max_retries" not in bkp_src or "stagger" not in bkp_src:
        raise RuntimeError("trainer.backup_state_to_hf_private missing staggered retry/backoff against HF 412 race!")

    # Ensure build_code_bundle.py never calls `kernels push`
    bcb_txt = (ROOT / "train" / "kaggle" / "build_code_bundle.py").read_text(encoding="utf-8")
    if re.search(r"kernels['\",\s]+push", bcb_txt):
        raise RuntimeError("build_code_bundle.py must NEVER call `kaggle kernels push` (wipes Web UI HF_TOKEN)!")

    # Enforce canonical package imports across active training/evaluation runtime modules
    # (prevents ModuleNotFoundError when runner_entry.py runs with PYTHONPATH=<bundle_dir> only)
    bare_stems = {
        "audit_gate", "decoder_priors", "shard_dataset", "fretcraft_net",
        "kd_loss", "trainer", "dispatch_gpu", "pcp_baseline",
        "synth_cleanroom", "btc_teacher", "generate_paper_figures", "export_onnx",
    }
    runtime_files = [
        ROOT / "train" / "kaggle" / "dispatch_gpu.py",
        ROOT / "train" / "trainer.py",
    ]
    for sub in ("data", "models", "distill", "eval", "export"):
        sub_dir = ROOT / "train" / sub
        if sub_dir.exists():
            runtime_files.extend(
                sorted(p for p in sub_dir.rglob("*.py") if "__pycache__" not in p.parts)
            )
    bare_hits: list[str] = []
    for rf in runtime_files:
        tree = ast.parse(rf.read_text(encoding="utf-8"), filename=str(rf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in bare_stems:
                        bare_hits.append(f"{rf.relative_to(ROOT)}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module.split(".")[0] in bare_stems:
                    bare_hits.append(f"{rf.relative_to(ROOT)}:{node.lineno}: from {node.module} import ...")
    if bare_hits:
        raise RuntimeError(
            "Bare local module imports detected in train runtime (must use canonical `train.*` / `python.*`):\n  "
            + "\n  ".join(bare_hits)
        )

    print("[GATE 4/6 PASS] Multi-GPU, canonical-import, & Linux container hazard checks passed (0 workers, cache invalidation, HF retry, no CLI kernel push).")


def check_5_two_subprocess_e2e_simulation() -> None:
    from train.data.shard_dataset import create_synthetic_mini_shard
    from train.kaggle.dispatch_gpu import run_04a_calibrate_fold0

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        mini = create_synthetic_mini_shard(
            tp / "mini_02b",
            num_train_clips=2,
            num_val_clips=1,
            num_test_clips=2,
            num_synth_clips=1,
            num_masked_gt_clips=0,
            frames_per_clip=36,
        )
        fake_bundle = tp / "bundle"
        (fake_bundle / "shared").mkdir(parents=True, exist_ok=True)
        shutil.copy2(mini["manifest_path"], fake_bundle / "shared" / "split_manifest.json")
        (fake_bundle / "git_commit.txt").write_text("finishing_gate_dryrun\n", encoding="utf-8")

        out_pub = tp / "kaggle_working"
        work_tmp = tp / "work_04a"

        report = run_04a_calibrate_fold0(
            bundle_dir=fake_bundle,
            shards_dir=mini["shards_dir"],
            labels_dir=mini["labels_dir"],
            out_dir=out_pub,
            hf_guard_info={"blocked": False, "hf_user": "dryrun_gate", "hf_role": "write"},
            work_root=work_tmp,
            config_overrides={
                "epochs": 2,
                "warmup_epochs": 1,
                "batch_size": 16,
                "eval_batch_size": 32,
                "max_steps_per_epoch": 2,
                "enable_hf_backup": False,
                "synthetic_dry_run": True,
            },
            force_parallel_subprocesses=True,
        )

        expected_files = {
            "phase04a_fold0_calibration_report.json",
            "phase04a_fold0_metrics_sw10.csv",
            "phase04a_fold0_metrics_sw05.csv",
        }
        actual_files = {p.name for p in out_pub.iterdir() if p.is_file()}
        if actual_files != expected_files:
            raise RuntimeError(f"Unexpected /kaggle/working artifacts: got {actual_files}, expected {expected_files}")
        if any(out_pub.rglob("*.safetensors")) or any(out_pub.rglob("*.pt")):
            raise RuntimeError("Found prohibited model weights inside /kaggle/working simulation output!")
        assert set(report["runs"].keys()) == {"fold_00_sw1.0", "fold_00_sw0.5"}
        assert report["winner_run_id"] in {"fold_00_sw1.0", "fold_00_sw0.5"}

        # Also validate 04B1_TRACKB_6FOLD_AND_P2 in a FRESH isolated child subprocess
        # with PYTHONPATH=<ROOT> only (exact mirror of Kaggle runner_entry.py env)
        from tests.test_phase04b1_trackb import _build_synthetic_04b1_bundle

        b4 = _build_synthetic_04b1_bundle(tp / "b4_sim")
        out_4b1 = tp / "kaggle_working_04b1"
        work_4b1 = tp / "work_04b1"
        child_script = (
            "import json, os, sys; from pathlib import Path\n"
            "from train.kaggle.dispatch_gpu import run_04b1_trackb_6fold_and_p2\n"
            "assert str(Path(os.environ['PYTHONPATH']) / 'train' / 'eval') not in sys.path\n"
            "sum_4b1 = run_04b1_trackb_6fold_and_p2(\n"
            f"    bundle_dir=Path({str(b4['bundle_dir'])!r}),\n"
            f"    shards_dir=Path({str(b4['shards_dir'])!r}),\n"
            f"    labels_dir=Path({str(b4['labels_dir'])!r}),\n"
            f"    out_dir=Path({str(out_4b1)!r}),\n"
            "    hf_guard_info={'blocked': False, 'hf_user': 'dryrun_gate', 'hf_role': 'write'},\n"
            f"    work_root=Path({str(work_4b1)!r}),\n"
            "    config_overrides={\n"
            "        'epochs': 1, 'warmup_epochs': 1, 'batch_size': 16, 'eval_batch_size': 32,\n"
            "        'max_steps_per_epoch': 2, 'enable_hf_backup': False, 'synthetic_dry_run': True,\n"
            "    },\n"
            f"    fold0_local_ckpt_dir=Path({str(b4['fold0_ckpt_dir'])!r}),\n"
            "    force_parallel_subprocesses=True,\n"
            ")\n"
            "assert len(sum_4b1['p1_lopo_6fold']['mode_b_hsmm']['per_fold']) == 6\n"
            "assert sum_4b1['p3_zero_shot']['p1_6fold_mean_std']['mode_b_hsmm']['mean']['eval_duration_sec'] > 0.0\n"
        )
        clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        clean_env["PYTHONPATH"] = str(ROOT)
        proc_4b1 = subprocess.run(
            [sys.executable, "-c", child_script],
            cwd=str(tp),
            env=clean_env,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc_4b1.returncode != 0:
            raise RuntimeError(
                f"Isolated clean-PYTHONPATH 04B1 subprocess failed (rc={proc_4b1.returncode}):\n"
                f"STDOUT:\n{proc_4b1.stdout}\nSTDERR:\n{proc_4b1.stderr}"
            )
        exp_4b1 = {
            "phase04b1_trackb_summary.json",
            "phase04b1_trackb_p1_table.csv",
            "phase04b1_trackb_epoch_metrics.csv",
        }
        act_4b1 = {p.name for p in out_4b1.iterdir() if p.is_file()}
        if act_4b1 != exp_4b1:
            raise RuntimeError(f"Unexpected 04B1 artifacts: got {act_4b1}, expected {exp_4b1}")
        if any(out_4b1.rglob("*.safetensors")) or any(out_4b1.rglob("*.pt")):
            raise RuntimeError("Found prohibited model weights inside 04B1 /kaggle/working simulation output!")

        # Also validate 04B2_WINDOW_AND_PARETO_ABLATION in a FRESH isolated child subprocess
        from tests.test_phase04b2_ablation import _build_synthetic_04b2_bundle

        b42 = _build_synthetic_04b2_bundle(tp / "b42_sim", frames_per_clip=48)
        out_4b2 = tp / "kaggle_working_04b2"
        work_4b2 = tp / "work_04b2"
        child_script_4b2 = (
            "import os, sys; from pathlib import Path\n"
            "from train.kaggle.dispatch_gpu import run_04b2_window_and_pareto_ablation\n"
            "assert str(Path(os.environ['PYTHONPATH']) / 'train' / 'eval') not in sys.path\n"
            "s42 = run_04b2_window_and_pareto_ablation(\n"
            f"    bundle_dir=Path({str(b42['bundle_dir'])!r}),\n"
            f"    shards_dir=Path({str(b42['shards_dir'])!r}),\n"
            f"    labels_dir=Path({str(b42['labels_dir'])!r}),\n"
            f"    out_dir=Path({str(out_4b2)!r}),\n"
            "    hf_guard_info={'blocked': False, 'hf_user': 'dryrun_gate', 'hf_role': 'write'},\n"
            f"    work_root=Path({str(work_4b2)!r}),\n"
            "    config_overrides={\n"
            "        'epochs': 1, 'warmup_epochs': 1, 'batch_size': 16, 'eval_batch_size': 32,\n"
            "        'max_steps_per_epoch': 1, 'enable_hf_backup': False, 'synthetic_dry_run': True,\n"
            "    },\n"
            f"    baseline_local_ckpt_dirs={{'fold_00': Path({str(b42['baseline_dirs']['fold_00'])!r}), 'fold_05': Path({str(b42['baseline_dirs']['fold_05'])!r})}},\n"
            "    force_parallel_subprocesses=True,\n"
            ")\n"
            "assert len(s42['window_ablation']) == 4\n"
            "assert len(s42['pareto_grid']) == 49\n"
        )
        proc_4b2 = subprocess.run(
            [sys.executable, "-c", child_script_4b2],
            cwd=str(tp),
            env=clean_env,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc_4b2.returncode != 0:
            raise RuntimeError(
                f"Isolated clean-PYTHONPATH 04B2 subprocess failed (rc={proc_4b2.returncode}):\n"
                f"STDOUT:\n{proc_4b2.stdout}\nSTDERR:\n{proc_4b2.stderr}"
            )
        exp_4b2 = {
            "phase04b2_ablation_summary.json",
            "phase04b2_window_ablation.csv",
            "phase04b2_pareto_grid.csv",
        }
        act_4b2 = {p.name for p in out_4b2.iterdir() if p.is_file()}
        if act_4b2 != exp_4b2:
            raise RuntimeError(f"Unexpected 04B2 artifacts: got {act_4b2}, expected {exp_4b2}")
        if any(out_4b2.rglob("*.safetensors")) or any(out_4b2.rglob("*.pt")):
            raise RuntimeError("Found prohibited model weights inside 04B2 /kaggle/working simulation output!")

        # Also validate 04B3_TRACKB_HYBRID_VQT_6FOLD in a FRESH isolated child subprocess
        from tests.test_phase04b3_trackb_vqt import _build_synthetic_04b3_bundle

        b43 = _build_synthetic_04b3_bundle(tp / "b43_sim", frames_per_clip=36)
        out_4b3 = tp / "kaggle_working_04b3"
        work_4b3 = tp / "work_04b3"
        child_script_4b3 = (
            "import os, sys; from pathlib import Path\n"
            "from train.kaggle.dispatch_gpu import run_04b3_trackb_hybrid_vqt_6fold\n"
            "assert str(Path(os.environ['PYTHONPATH']) / 'train' / 'eval') not in sys.path\n"
            "s43 = run_04b3_trackb_hybrid_vqt_6fold(\n"
            f"    bundle_dir=Path({str(b43['bundle_dir'])!r}),\n"
            f"    shards_dir=Path({str(b43['shards_dir'])!r}),\n"
            f"    labels_dir=Path({str(b43['labels_dir'])!r}),\n"
            f"    out_dir=Path({str(out_4b3)!r}),\n"
            "    hf_guard_info={'blocked': False, 'hf_user': 'dryrun_gate', 'hf_role': 'write'},\n"
            f"    work_root=Path({str(work_4b3)!r}),\n"
            "    config_overrides={\n"
            "        'epochs': 1, 'warmup_epochs': 1, 'batch_size': 16, 'eval_batch_size': 32,\n"
            "        'max_steps_per_epoch': 1, 'enable_hf_backup': False, 'synthetic_dry_run': True,\n"
            "    },\n"
            f"    reused_local_ckpt_dirs={{'fold_00': Path({str(b43['reused_dirs']['fold_00'])!r}), 'fold_05': Path({str(b43['reused_dirs']['fold_05'])!r})}},\n"
            "    force_parallel_subprocesses=True,\n"
            ")\n"
            "assert len(s43['p1_lopo_6fold']['mode_b_hsmm']['per_fold']) == 6\n"
            "assert s43['p3_zero_shot']['p1_6fold_mean_std']['mode_b_hsmm']['mean']['eval_duration_sec'] > 0.0\n"
        )
        proc_4b3 = subprocess.run(
            [sys.executable, "-c", child_script_4b3],
            cwd=str(tp),
            env=clean_env,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc_4b3.returncode != 0:
            raise RuntimeError(
                f"Isolated clean-PYTHONPATH 04B3 subprocess failed (rc={proc_4b3.returncode}):\n"
                f"STDOUT:\n{proc_4b3.stdout}\nSTDERR:\n{proc_4b3.stderr}"
            )
        exp_4b3 = {
            "phase04b3_trackb_vqt_summary.json",
            "phase04b3_trackb_vqt_p1_table.csv",
            "phase04b3_trackb_vqt_epoch_metrics.csv",
        }
        act_4b3 = {p.name for p in out_4b3.iterdir() if p.is_file()}
        if act_4b3 != exp_4b3:
            raise RuntimeError(f"Unexpected 04B3 artifacts: got {act_4b3}, expected {exp_4b3}")
        if any(out_4b3.rglob("*.safetensors")) or any(out_4b3.rglob("*.pt")):
            raise RuntimeError("Found prohibited model weights inside 04B3 /kaggle/working simulation output!")

        # Also validate 04B4_TRACKA_KD_6FOLD_AND_ABLATION in a FRESH isolated child subprocess
        from tests.test_phase04b4_tracka_kd import _build_synthetic_04b4_bundle

        b44 = _build_synthetic_04b4_bundle(tp / "b44_sim", frames_per_clip=48)
        out_4b4 = tp / "kaggle_working_04b4"
        work_4b4 = tp / "work_04b4"
        child_script_4b4 = (
            "import os, sys; from pathlib import Path\n"
            "from train.kaggle.dispatch_gpu import run_04b4_tracka_kd_6fold_and_ablation\n"
            "assert str(Path(os.environ['PYTHONPATH']) / 'train' / 'eval') not in sys.path\n"
            "s44 = run_04b4_tracka_kd_6fold_and_ablation(\n"
            f"    bundle_dir=Path({str(b44['bundle_dir'])!r}),\n"
            f"    shards_dir=Path({str(b44['shards_dir'])!r}),\n"
            f"    labels_dir=Path({str(b44['labels_dir'])!r}),\n"
            f"    out_dir=Path({str(out_4b4)!r}),\n"
            "    hf_guard_info={'blocked': False, 'hf_user': 'dryrun_gate', 'hf_role': 'write'},\n"
            f"    work_root=Path({str(work_4b4)!r}),\n"
            "    config_overrides={\n"
            "        'epochs': 1, 'warmup_epochs': 1, 'batch_size': 16, 'eval_batch_size': 32,\n"
            "        'max_steps_per_epoch': 1, 'enable_hf_backup': False, 'synthetic_dry_run': True,\n"
            "    },\n"
            "    bypass_sanity_gate=False,\n"
            "    force_parallel_subprocesses=True,\n"
            ")\n"
            "assert len(s44['p1_lopo_6fold']['mode_b_hsmm']['per_fold']) == 6\n"
            "assert s44['p3_zero_shot']['p1_6fold_mean_std']['mode_b_hsmm']['mean']['eval_duration_sec'] > 0.0\n"
            "assert len(s44['p1_comp_per_track_scores']['mode_b_hsmm']) >= 6\n"
        )
        proc_4b4 = subprocess.run(
            [sys.executable, "-c", child_script_4b4],
            cwd=str(tp),
            env=clean_env,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc_4b4.returncode != 0:
            raise RuntimeError(
                f"Isolated clean-PYTHONPATH 04B4 subprocess failed (rc={proc_4b4.returncode}):\n"
                f"STDOUT:\n{proc_4b4.stdout}\nSTDERR:\n{proc_4b4.stderr}"
            )
        exp_4b4 = {
            "phase04b4_btc_raw_baseline.json",
            "phase04b4_tracka_kd_summary.json",
            "phase04b4_tracka_kd_p1_table.csv",
            "phase04b4_tracka_kd_epoch_metrics.csv",
            "phase04b4_kd_temp_ablation.csv",
        }
        act_4b4 = {p.name for p in out_4b4.iterdir() if p.is_file()}
        if act_4b4 != exp_4b4:
            raise RuntimeError(f"Unexpected 04B4 artifacts: got {act_4b4}, expected {exp_4b4}")
        if any(out_4b4.rglob("*.safetensors")) or any(out_4b4.rglob("*.pt")) or any(out_4b4.rglob("*.npy")):
            raise RuntimeError("Found prohibited model weights/npy inside 04B4 /kaggle/working simulation output!")

        # Also validate 04B5_TRACKA_KD_T1_SPRINT in a FRESH isolated child subprocess
        from tests.test_phase04b5_tracka_kd_t1 import _build_synthetic_04b5_bundle

        b45 = _build_synthetic_04b5_bundle(tp / "b45_sim", frames_per_clip=48)
        out_4b5 = tp / "kaggle_working_04b5"
        work_4b5 = tp / "work_04b5"
        child_script_4b5 = (
            "import os, sys; from pathlib import Path\n"
            "from train.kaggle.dispatch_gpu import run_04b5_tracka_kd_t1_sprint\n"
            "assert str(Path(os.environ['PYTHONPATH']) / 'train' / 'eval') not in sys.path\n"
            "s45 = run_04b5_tracka_kd_t1_sprint(\n"
            f"    bundle_dir=Path({str(b45['bundle_dir'])!r}),\n"
            f"    shards_dir=Path({str(b45['shards_dir'])!r}),\n"
            f"    labels_dir=Path({str(b45['labels_dir'])!r}),\n"
            f"    out_dir=Path({str(out_4b5)!r}),\n"
            "    hf_guard_info={'blocked': False, 'hf_user': 'dryrun_gate', 'hf_role': 'write'},\n"
            f"    work_root=Path({str(work_4b5)!r}),\n"
            "    config_overrides={\n"
            "        'epochs': 1, 'warmup_epochs': 1, 'batch_size': 16, 'eval_batch_size': 32,\n"
            "        'max_steps_per_epoch': 1, 'enable_hf_backup': False, 'synthetic_dry_run': True,\n"
            "    },\n"
            f"    reused_local_ckpt_dirs={{'fold_00': Path({str(b45['reused_dirs']['fold_00'])!r}), 'fold_05': Path({str(b45['reused_dirs']['fold_05'])!r})}},\n"
            "    force_parallel_subprocesses=True,\n"
            ")\n"
            "assert len(s45['p1_lopo_6fold']['mode_b_hsmm']['per_fold']) == 6\n"
            "assert s45['p3_zero_shot']['p1_6fold_mean_std']['mode_b_hsmm']['mean']['eval_duration_sec'] > 0.0\n"
            "assert {r['fold_id'] for r in s45['p1_comp_per_track_scores']['mode_b_hsmm']} == {'fold_00', 'fold_01', 'fold_02', 'fold_03', 'fold_04', 'fold_05'}\n"
        )
        proc_4b5 = subprocess.run(
            [sys.executable, "-c", child_script_4b5],
            cwd=str(tp),
            env=clean_env,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc_4b5.returncode != 0:
            raise RuntimeError(
                f"Isolated clean-PYTHONPATH 04B5 subprocess failed (rc={proc_4b5.returncode}):\n"
                f"STDOUT:\n{proc_4b5.stdout}\nSTDERR:\n{proc_4b5.stderr}"
            )
        exp_4b5 = {
            "phase04b5_tracka_kd_t1_summary.json",
            "phase04b5_tracka_kd_t1_p1_table.csv",
            "phase04b5_tracka_kd_t1_epoch_metrics.csv",
        }
        act_4b5 = {p.name for p in out_4b5.iterdir() if p.is_file()}
        if act_4b5 != exp_4b5:
            raise RuntimeError(f"Unexpected 04B5 artifacts: got {act_4b5}, expected {exp_4b5}")
        if any(out_4b5.rglob("*.safetensors")) or any(out_4b5.rglob("*.pt")) or any(out_4b5.rglob("*.npy")):
            raise RuntimeError("Found prohibited model weights/npy inside 04B5 /kaggle/working simulation output!")

        # Also validate 05_EXPORT_ONNX_AND_PARITY (CPU-safe) in a FRESH isolated child subprocess
        b05 = _build_synthetic_04b4_bundle(tp / "b05_sim", frames_per_clip=48)
        (b05["bundle_dir"] / "shared" / "chord_vocab.json").write_bytes((ROOT / "shared" / "chord_vocab.json").read_bytes())
        ckpt_b05: dict[str, str] = {}
        from train.models.fretcraft_net import FretCraftNetTiny
        from train.trainer import save_checkpoint_safetensors

        for tr in ("B", "A"):
            ckd = tp / f"ckpt05_{tr}"
            m05 = FretCraftNetTiny(lookahead=2)
            save_checkpoint_safetensors(m05, {"run_id": "p2_lpo_fold_00", "status": "completed"}, ckd, ckpt_name="best_ckpt.safetensors")
            (ckd / "audit_report.json").write_text('{"final_full_eval":{"calibrated_temperatures":{"root":1.0,"quality":1.0,"bass":1.0,"boundary":1.0}}}', encoding="utf-8")
            ckpt_b05[tr] = str(ckd)

        out_05 = tp / "kaggle_working_05"
        work_05 = tp / "work_05"
        child_script_05 = (
            "import os, sys; from pathlib import Path\n"
            "from train.kaggle.dispatch_gpu import run_05_export_onnx_and_parity\n"
            "assert str(Path(os.environ['PYTHONPATH']) / 'train' / 'export') not in sys.path\n"
            "rep05 = run_05_export_onnx_and_parity(\n"
            f"    bundle_dir=Path({str(b05['bundle_dir'])!r}),\n"
            f"    shards_dir=Path({str(b05['shards_dir'])!r}),\n"
            f"    labels_dir=Path({str(b05['labels_dir'])!r}),\n"
            f"    out_dir=Path({str(out_05)!r}),\n"
            "    hf_guard_info={'blocked': False, 'hf_user': 'dryrun_gate', 'hf_role': 'write'},\n"
            f"    work_root=Path({str(work_05)!r}),\n"
            f"    local_ckpt_sources={{'B': Path({ckpt_b05['B']!r}), 'A': Path({ckpt_b05['A']!r})}},\n"
            "    upload_to_hf=False,\n"
            "    synthetic_dry_run=True,\n"
            "    batch_size=32,\n"
            ")\n"
            "assert rep05['hardware']['device_used'] == 'cpu'\n"
            "assert rep05['tracks']['B']['parity']['parity_vs_pytorch']['int8']['onnx_audit']['size_mb'] < 8.0\n"
            "assert rep05['tracks']['A']['parity']['parity_vs_pytorch']['int8']['onnx_audit']['size_mb'] < 8.0\n"
        )
        proc_05 = subprocess.run(
            [sys.executable, "-c", child_script_05],
            cwd=str(tp),
            env=clean_env,
            text=True,
            capture_output=True,
            check=False,
        )
        if proc_05.returncode != 0:
            raise RuntimeError(
                f"Isolated clean-PYTHONPATH 05 subprocess failed (rc={proc_05.returncode}):\n"
                f"STDOUT:\n{proc_05.stdout}\nSTDERR:\n{proc_05.stderr}"
            )
        exp_05 = {"phase05_onnx_parity_report.json", "phase05_onnx_benchmark.csv"}
        act_05 = {p.name for p in out_05.iterdir() if p.is_file()}
        if act_05 != exp_05:
            raise RuntimeError(f"Unexpected 05 artifacts: got {act_05}, expected {exp_05}")
        if any(out_05.rglob("*.onnx")) or any(out_05.rglob("*.safetensors")) or any(out_05.rglob("*.pt")):
            raise RuntimeError("Found prohibited model weights/onnx inside 05 /kaggle/working simulation output!")
    print("[GATE 5/6 PASS] 2-subprocess parallel T4x2 + isolated clean-PYTHONPATH simulations (04A..04B5 & 05) completed cleanly (0 weights leaked).")


def check_6_bundle_dry_run() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "train" / "kaggle" / "build_code_bundle.py"), "--dry-run"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or "SECURITY_CHECK=PASS" not in (proc.stdout or ""):
        raise RuntimeError(f"Code bundle dry-run failed:\n{proc.stdout}\n{proc.stderr}")
    print(f"[GATE 6/6 PASS] {proc.stdout.strip()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Mandatory Pre-Cloud Finishing Gate")
    parser.add_argument("--skip-bundle-dry-run", action="store_true")
    args = parser.parse_args()

    check_1_ast_and_bytecode()
    check_2_stage2_locks()
    check_3_zero_local_and_security()
    check_4_cloud_container_hazards()
    check_5_two_subprocess_e2e_simulation()
    if not args.skip_bundle_dry_run:
        check_6_bundle_dry_run()
    print("PRE_CLOUD_FINISHING_GATE=ALL_PASSED")


if __name__ == "__main__":
    main()
