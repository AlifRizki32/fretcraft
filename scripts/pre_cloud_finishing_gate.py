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

    for mode_chk, exp_n in (("04A_CALIBRATE_FOLD0", 2), ("04B1_TRACKB_6FOLD_AND_P2", 6)):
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
            if mode_chk == "04B1_TRACKB_6FOLD_AND_P2" and abs(c.synth_loss_weight - 0.5) > 1e-6:
                raise RuntimeError(f"Config {c.run_id} must lock winning synth_loss_weight=0.5, got {c.synth_loss_weight}")

    bkp_src = inspect.getsource(trainer.backup_state_to_hf_private)
    if "max_retries" not in bkp_src or "stagger" not in bkp_src:
        raise RuntimeError("trainer.backup_state_to_hf_private missing staggered retry/backoff against HF 412 race!")

    # Ensure build_code_bundle.py never calls `kernels push`
    bcb_txt = (ROOT / "train" / "kaggle" / "build_code_bundle.py").read_text(encoding="utf-8")
    if re.search(r"kernels['\",\s]+push", bcb_txt):
        raise RuntimeError("build_code_bundle.py must NEVER call `kaggle kernels push` (wipes Web UI HF_TOKEN)!")

    print("[GATE 4/6 PASS] Multi-GPU & Linux container hazard checks passed (0 workers, cache invalidation, HF retry, no CLI kernel push).")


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

        # Also validate 04B1_TRACKB_6FOLD_AND_P2 2-subprocess parallel pairs + fold_00 reeval + P3 chord_label fix
        from tests.test_phase04b1_trackb import _build_synthetic_04b1_bundle
        from train.kaggle.dispatch_gpu import run_04b1_trackb_6fold_and_p2

        b4 = _build_synthetic_04b1_bundle(tp / "b4_sim")
        out_4b1 = tp / "kaggle_working_04b1"
        sum_4b1 = run_04b1_trackb_6fold_and_p2(
            bundle_dir=b4["bundle_dir"],
            shards_dir=b4["shards_dir"],
            labels_dir=b4["labels_dir"],
            out_dir=out_4b1,
            hf_guard_info={"blocked": False, "hf_user": "dryrun_gate", "hf_role": "write"},
            work_root=tp / "work_04b1",
            config_overrides={
                "epochs": 1,
                "warmup_epochs": 1,
                "batch_size": 16,
                "eval_batch_size": 32,
                "max_steps_per_epoch": 2,
                "enable_hf_backup": False,
                "synthetic_dry_run": True,
            },
            fold0_local_ckpt_dir=b4["fold0_ckpt_dir"],
            force_parallel_subprocesses=True,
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
        assert len(sum_4b1["p1_lopo_6fold"]["mode_b_hsmm"]["per_fold"]) == 6
    print("[GATE 5/6 PASS] 2-subprocess parallel T4x2 dispatcher simulations (04A & 04B1) completed cleanly (0 weights leaked).")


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
