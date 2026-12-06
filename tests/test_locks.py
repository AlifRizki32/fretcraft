"""Tests for `scripts/verify_locks.py` and tamper detection."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "verify_locks.py"


def test_verify_locks_passes_on_clean_repo() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "LOCKS_VERIFIED=True" in proc.stdout


def test_verify_locks_fails_nonzero_on_tamper(tmp_path: Path) -> None:
    # Copy Stage-1 files & LOCKS.json to isolated tmp_path and flip 1 byte
    for rel in [
        "shared/LOCKS.json",
        "shared/golden_vectors/gv_batch.json",
        "shared/golden_vectors/gv_stream.json",
        "shared/golden_vectors/gv_resample.json",
        "shared/golden_vectors/gv_decoder.json",
        "docs/decisions/RFC-0001-core-dsp-and-parity-contract.md",
        "docs/decisions/RFC-0002-chord-vocab-133-alignment.md",
        "docs/decisions/RFC-0003-five-zone-kaggle-orchestration-and-corpus-audit.md",
    ]:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)

    tampered = tmp_path / "shared/golden_vectors/gv_decoder.json"
    tampered.write_text(tampered.read_text(encoding="utf-8") + " ", encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--root",
            str(tmp_path),
            "--locks-path",
            str(tmp_path / "shared/LOCKS.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "SHA-256 mismatch" in proc.stderr
