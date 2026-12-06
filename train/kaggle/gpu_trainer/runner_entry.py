"""Thin Bootstrap Runner for `johndoee32/fretcraft-gpu-trainer` (Tahap 04 T4x2 Cloud Runner)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def find_code_bundle() -> Path:
    root = Path("/kaggle/input")
    for p in root.rglob("kaggle_stage_mode.txt"):
        parent = p.parent
        if (parent / "train" / "kaggle" / "dispatch_gpu.py").exists():
            return parent
    raise FileNotFoundError(f"Could not locate fretcraft-code-bundle under {root}")


def inject_hf_secret_silently() -> None:
    if os.environ.get("HF_TOKEN"):
        return
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        tok = UserSecretsClient().get_secret("HF_TOKEN")
        if tok:
            os.environ["HF_TOKEN"] = tok
    except Exception:
        pass


def main() -> None:
    inject_hf_secret_silently()
    bundle = find_code_bundle()
    mode = (bundle / "kaggle_stage_mode.txt").read_text(encoding="utf-8").strip()
    dispatcher = bundle / "train" / "kaggle" / "dispatch_gpu.py"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(bundle)
    proc = subprocess.run(
        [sys.executable, "-u", str(dispatcher), "--mode", mode, "--bundle-dir", str(bundle), "--out-dir", "/kaggle/working"],
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
