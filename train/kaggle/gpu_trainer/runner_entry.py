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


def inject_hf_secret_silently() -> str:
    if os.environ.get("HF_TOKEN"):
        os.environ["FRETCRAFT_HF_SECRET_SOURCE"] = "env"
        return "env"
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        tok = UserSecretsClient().get_secret("HF_TOKEN")
        if tok and str(tok).strip():
            os.environ["HF_TOKEN"] = str(tok).strip()
            os.environ["FRETCRAFT_HF_SECRET_SOURCE"] = "kaggle_secrets"
            return "kaggle_secrets"
        os.environ["FRETCRAFT_HF_SECRET_SOURCE"] = "missing"
        os.environ["FRETCRAFT_HF_SECRET_ERR"] = "EmptySecret"
    except Exception as exc:
        os.environ["FRETCRAFT_HF_SECRET_SOURCE"] = "missing"
        os.environ["FRETCRAFT_HF_SECRET_ERR"] = type(exc).__name__
    return "missing"


def main() -> None:
    secret_src = inject_hf_secret_silently()
    bundle = find_code_bundle()
    mode = (bundle / "kaggle_stage_mode.txt").read_text(encoding="utf-8").strip()
    dispatcher = bundle / "train" / "kaggle" / "dispatch_gpu.py"
    print(f"GPU Thin Runner located bundle={bundle} | stage_mode={mode} | hf_secret_source={secret_src}", flush=True)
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
