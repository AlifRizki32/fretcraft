"""Lock registry writer & verifier for `shared/LOCKS.json`.

Usage:
    python scripts/verify_locks.py          # Verify locked Stage-1 (and Stage-2 when present) hashes
    python scripts/verify_locks.py --write  # Recompute Stage-1 hashes and write shared/LOCKS.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
LOCKS_PATH = ROOT / "shared" / "LOCKS.json"

STAGE_1_FILES = [
    "shared/golden_vectors/gv_batch.json",
    "shared/golden_vectors/gv_stream.json",
    "shared/golden_vectors/gv_resample.json",
    "shared/golden_vectors/gv_decoder.json",
    "docs/decisions/RFC-0001-core-dsp-and-parity-contract.md",
    "docs/decisions/RFC-0002-chord-vocab-133-alignment.md",
    "docs/decisions/RFC-0003-five-zone-kaggle-orchestration-and-corpus-audit.md",
]

STAGE_2_FILES = [
    "shared/chord_vocab.json",
    "shared/split_manifest.json",
    "shared/norm_stats.json",
    "train/eval/audit_gate.py",
    "docs/paper/tables/baseline_pcp.csv",
    "docs/decisions/RFC-0004-phase02b-cleanroom-shards-and-stage2-locks.md",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_locks(root: Path = ROOT, stage: int = 1) -> dict:
    artifacts: dict[str, dict] = {}
    for rel in STAGE_1_FILES:
        p = root / rel
        if not p.exists():
            raise FileNotFoundError(f"missing Stage-1 artifact: {rel}")
        artifacts[rel] = {
            "stage": "01B",
            "status": "locked",
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    for rel in STAGE_2_FILES:
        p = root / rel
        if stage >= 2:
            if not p.exists():
                raise FileNotFoundError(f"missing Stage-2 artifact: {rel}")
            artifacts[rel] = {
                "stage": "02",
                "status": "locked",
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        else:
            artifacts[rel] = {
                "stage": "02",
                "status": "pending_stage_02",
                "size_bytes": None,
                "sha256": None,
            }

    return {
        "schema_version": "1.2.0",
        "locked_stage": "02B" if stage >= 2 else "01B",
        "core_contract": {
            "sample_rate_hz": 22050,
            "hop_size": 1024,
            "num_octaves": 6,
            "bins_per_octave": 24,
            "num_cqt_bins": 144,
            "f_min_d2_hz": 73.41619197935188,
            "fft_size": 512,
            "resampler": "rubato::SincFixedIn(sinc_len=64)",
            "hiir_order": 7,
            "hiir_stopband_db": 82.0,
            "causal_windows": [
                "sym_hann",
                "asym_dual_hann(rho=0.20)",
                "causal_gammatone(m=4,p=0.20)",
                "hybrid_asym_vqt(gamma_hz=2.0,rho=0.25)",
            ],
            "vqt_gamma_strict_max_exclusive_hz": 3.0,
            "output_scale": "raw_log1p_no_fold_norm",
            "tuning_max_freq_hz": 1200.0,
            "tuning_ema_half_life_sec": 2.0,
            "tuning_confidence_gate_z": 0.55,
            "tuning_compensation": "lanczos3_6tap_linear_magnitude_nonnegative",
            "num_chord_states": 133,
            "num_bass_classes": 13,
            "hsmm_d_max": 64,
            "hsmm_p_tail": 0.92,
            "allowed_viterbi_lags": [0, 1, 2, 4, 8],
            "voicing_scale_mm": 648.0,
            "voicing_tunings": ["eadgbe", "drop_d", "eb_standard", "dadgad", "open_g"],
            "voicing_auto_capo_range": [0, 7],
            "golden_vectors_v2_counts": {
                "batch": 200,
                "stream": 50,
                "resample": 20,
                "decoder": 30,
                "total": 300,
            },
            "parity_tolerance_max_abs_diff": 1e-4,
        },
        "artifacts": artifacts,
    }


def verify_locks(locks_path: Path = LOCKS_PATH, root: Path = ROOT) -> tuple[bool, list[str], dict[str, Any]]:
    errors: list[str] = []
    if not locks_path.exists():
        return False, [f"LOCKS file not found: {locks_path}"], {}
    data = json.loads(locks_path.read_text(encoding="utf-8"))
    locked_stage = str(data.get("locked_stage", "01B"))
    artifacts = data.get("artifacts", {})
    if not artifacts:
        return False, ["LOCKS.json contains no artifacts"], {}

    verified_count = 0
    pending_count = 0
    for rel, meta in artifacts.items():
        status = meta.get("status")
        if status == "pending_stage_02":
            pending_count += 1
            if locked_stage == "02B":
                errors.append(f"Stage-2 LOCKS cannot contain pending_stage_02 entry: {rel}")
            continue
        p = root / rel
        if not p.exists():
            errors.append(f"missing locked file: {rel}")
            continue
        actual_hash = sha256_file(p)
        expected_hash = meta.get("sha256")
        if actual_hash != expected_hash:
            errors.append(
                f"SHA-256 mismatch for {rel}: expected {expected_hash}, got {actual_hash}"
            )
        else:
            verified_count += 1
    meta_out = {"locked_stage": locked_stage, "verified": verified_count, "pending": pending_count}
    return len(errors) == 0, errors, meta_out


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify or write shared/LOCKS.json")
    parser.add_argument("--write", action="store_true", help="Write shared/LOCKS.json")
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1, help="Lock stage (1=Stage-01B, 2=Full Stage-02)")
    parser.add_argument("--locks-path", type=Path, default=LOCKS_PATH)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()

    if args.write:
        payload = build_locks(args.root, stage=args.stage)
        args.locks_path.parent.mkdir(parents=True, exist_ok=True)
        args.locks_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote Stage-{args.stage} lock manifest to {args.locks_path}")
        return 0

    ok, errors, meta = verify_locks(args.locks_path, args.root)
    if not ok:
        for e in errors:
            print(f"LOCK_ERROR: {e}", file=sys.stderr)
        return 1
    print(
        f"LOCKS_VERIFIED=True (stage={meta['locked_stage']}, "
        f"all {meta['verified']} SHA-256 digests match, {meta['pending']} pending)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
