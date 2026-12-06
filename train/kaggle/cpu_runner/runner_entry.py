"""Ultra-thin Kaggle CPU Runner entrypoint (`johndoee32/fretcraft-cpu-runner`).

Locates `johndoee32/fretcraft-code-bundle` in `/kaggle/input`, reads `kaggle_stage_mode.txt`,
and delegates execution to `train/kaggle/dispatch_cpu.py`.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def find_bundle_dir() -> Path:
    root = Path("/kaggle/input")
    for candidate in root.rglob("kaggle_stage_mode.txt"):
        parent = candidate.parent
        if (parent / "Cargo.toml").exists() and (parent / "train" / "kaggle" / "dispatch_cpu.py").exists():
            return parent
    raise FileNotFoundError(f"Could not locate fretcraft-code-bundle under {root}")


def main() -> None:
    bundle_dir = find_bundle_dir()
    mode = (bundle_dir / "kaggle_stage_mode.txt").read_text(encoding="utf-8").strip()
    dispatcher = bundle_dir / "train" / "kaggle" / "dispatch_cpu.py"
    print(f"Thin Runner located bundle={bundle_dir} | stage_mode={mode}", flush=True)
    proc = subprocess.run(
        [
            sys.executable,
            "-u",
            str(dispatcher),
            "--mode",
            mode,
            "--bundle-dir",
            str(bundle_dir),
            "--out-dir",
            "/kaggle/working",
        ],
        check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
