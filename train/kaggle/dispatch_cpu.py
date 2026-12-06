"""Central CPU Dispatcher for `johndoee32/fretcraft-cpu-runner` (RFC-0003).

Reads `--mode` (from `kaggle_stage_mode.txt` in `johndoee32/fretcraft-code-bundle`) and routes execution:
- `02A_ANALYZE`: Audits `EGSet12` (.gp/.jams), runs silence-aware `fpcalc` dedupe + `train_aux`
  quarantine, builds `split_manifest.json`, and evaluates GuitarSet P1 Classical PCP Baseline.
- `02B_SHARDS`: Reserved for Tahap 02B (SFZ/SF3 synthesis, offline pedalboard/RIR/noise augmentation,
  and raw FP16 `log1p` CQT shard extraction).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="FretCraft CPU Runner Dispatcher")
    parser.add_argument("--mode", type=str, required=True, help="Stage mode from kaggle_stage_mode.txt")
    parser.add_argument("--bundle-dir", type=Path, required=True, help="Mounted fretcraft-code-bundle path")
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"))
    args = parser.parse_args()

    mode = args.mode.strip().upper()
    print(f"=== FretCraft CPU Dispatcher | mode={mode} | bundle={args.bundle_dir} ===", flush=True)

    if mode == "02A_ANALYZE":
        stage_script = args.bundle_dir / "train" / "kaggle" / "stages" / "stage_02a_analyze.py"
        proc = subprocess.run(
            [
                sys.executable,
                "-u",
                str(stage_script),
                "--bundle-dir",
                str(args.bundle_dir),
                "--out-dir",
                str(args.out_dir),
            ],
            check=False,
        )
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)
    elif mode == "02B_SHARDS":
        stage_script = args.bundle_dir / "train" / "kaggle" / "shards_02b" / "build_02b_shards.py"
        proc = subprocess.run(
            [
                sys.executable,
                "-u",
                str(stage_script),
                "--bundle-dir",
                str(args.bundle_dir),
                "--out-dir",
                str(args.out_dir),
            ],
            check=False,
        )
        if proc.returncode != 0:
            raise SystemExit(proc.returncode)
    else:
        raise ValueError(f"Unknown kaggle_stage_mode: {mode!r}")


if __name__ == "__main__":
    main()
