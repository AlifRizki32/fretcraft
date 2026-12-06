"""Central GPU Dispatcher for `johndoee32/fretcraft-gpu-trainer` (Tahap 04 — T4x2 Resumable).

Created in Tahap 03 (DRY-RUN ONLY in Tahap 03).
Routes `kaggle_stage_mode.txt` modes (`CHECK_ENV_AND_SECRET`, `04_TRAIN_TRACK_B`,
`04_TRAIN_TRACK_A`, `04_ABLATION_WINDOWS`, `04_PARETO_GRID`) to lightweight verification
or `train.trainer.run_parallel_t4x2`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from train.trainer import TrainConfig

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


def build_configs_for_mode(mode: str) -> list[TrainConfig]:
    from train.trainer import TrainConfig

    m = mode.strip().upper()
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
    if args.mode.strip().upper() == "CHECK_ENV_AND_SECRET":
        run_check_env_and_secret(bundle_dir=args.bundle_dir, out_dir=args.out_dir)
        return

    from train.trainer import run_parallel_t4x2

    shards_dir = find_mounted_dir("shards_index.json", "student_asym_dual_hann_fp16.bin")
    labels_dir = find_labels_dir()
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
