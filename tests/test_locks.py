"""Tests for `scripts/verify_locks.py` (Stage-1 & Full Stage-2 `02B`) and tamper detection."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "verify_locks.py"
LOCKS_JSON = ROOT / "shared" / "LOCKS.json"


def test_verify_locks_passes_on_clean_repo_stage2() -> None:
    locks = json.loads(LOCKS_JSON.read_text(encoding="utf-8"))
    assert locks["locked_stage"] == "02B"
    pending = [k for k, v in locks["artifacts"].items() if v.get("status") != "locked"]
    assert pending == [], f"Stage-2 LOCKS must have 0 pending artifacts, found: {pending}"
    assert "docs/decisions/RFC-0004-phase02b-cleanroom-shards-and-stage2-locks.md" in locks["artifacts"]
    assert "shared/norm_stats.json" in locks["artifacts"]

    proc = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "LOCKS_VERIFIED=True" in proc.stdout
    assert "stage=02B" in proc.stdout
    assert "0 pending" in proc.stdout


def test_verify_locks_fails_nonzero_on_tamper(tmp_path: Path) -> None:
    locks = json.loads(LOCKS_JSON.read_text(encoding="utf-8"))
    files_to_copy = ["shared/LOCKS.json"] + list(locks["artifacts"].keys())
    for rel in files_to_copy:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)

    for rel_tamper in ("shared/golden_vectors/gv_decoder.json", "shared/norm_stats.json"):
        tampered = tmp_path / rel_tamper
        orig_txt = tampered.read_text(encoding="utf-8")
        tampered.write_text(orig_txt + " ", encoding="utf-8")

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
        tampered.write_text(orig_txt, encoding="utf-8")
