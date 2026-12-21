"""Stage 07 Pilar 2 Kaggle Dispatcher (`v1.3-AcousticPro L_a=2` + `v1.3-StudioSym L_a=15`).

Imported lazily by `train/kaggle/gpu_trainer/runner_entry.py` (keeping `dispatch_gpu.py` untouched).
Modes:
- `07A_PILAR2_ACOUSTICPRO_6FOLD` (T4x2): Part A (6.0 h) + Held-Out Eval -> 6-fold P1 + P2 (`L_a=2`) -> G1-G5 eval.
- `07B_PILAR2_STUDIOSYM_6FOLD` (T4x2): Part A + Part B (6.0 h) + Held-Out Eval -> 6-fold P1 + P2 (`L_a=15`) -> 4-song eval.
- `07C_EXPORT_PILAR2_ONNX_AND_GATES` (CPU, 0.0 GPU-hrs): Pulls both `p2_lpo_fold_00` ckpts, strips `aux_chroma_head.*`,
  exports FP32/FP16/MatMul-INT8 (`< 2 MB`), verifies P2/P3 parity (`Top-1 >= 98.9%`, `dMajMin <= 0.10 pp`, CPU RTF < 1.0),
  uploads strictly to `Jamaludinnnnm/fretcraft-onnx` under `v1.3/{acousticpro,studiosym}` (never overwriting root `v1.2`).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import importlib
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from train.kaggle.dispatch_gpu import (
    HF_CHECKPOINT_REPO,
    HOP_MS,
    LOCKED_LABELS_PERFORMED_SHA256,
    _compact_decoder_view,
    _extract_cm_diagnostics,
    _sha256_file,
    ensure_gpu_runtime_deps,
    find_labels_dir,
    find_mounted_dir,
    require_hf_token_write_guard,
)

PILAR2_MODES: tuple[str, ...] = (
    "07A_PILAR2_ACOUSTICPRO_6FOLD",
    "07B_PILAR2_STUDIOSYM_6FOLD",
    "07C_EXPORT_PILAR2_ONNX_AND_GATES",
)
HF_PUBLIC_ONNX_REPO = "Jamaludinnnnm/fretcraft-onnx"
ALLOWED_V13_SUBFOLDERS: tuple[str, ...] = ("v1.3/acousticpro", "v1.3/studiosym")
DEFAULT_PILAR2_RUN_REV: str = "v2"
MAX_CLOUDFLARE_ARTIFACT_BYTES: int = 25 * 1024 * 1024
_PILAR2_RUN_REV_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")

# Verbatim Stage 04B-3 Track B v1.2 (`hybrid_asym_vqt`, L_a=2) 6-fold P1 `comp` HSMM baseline
BASELINE_04B3_P1_COMP_PER_FOLD: dict[str, dict[str, float]] = {
    "fold_00": {"root": 0.896934, "majmin": 0.866423, "mirex": 0.836640, "triads": 0.777495, "sevenths": 0.779844},
    "fold_01": {"root": 0.856155, "majmin": 0.782861, "mirex": 0.813129, "triads": 0.709615, "sevenths": 0.692272},
    "fold_02": {"root": 0.954696, "majmin": 0.821970, "mirex": 0.734202, "triads": 0.545584, "sevenths": 0.792898},
    "fold_03": {"root": 0.803478, "majmin": 0.782642, "mirex": 0.815542, "triads": 0.702598, "sevenths": 0.727159},
    "fold_04": {"root": 0.854070, "majmin": 0.807336, "mirex": 0.824086, "triads": 0.676819, "sevenths": 0.749260},
    "fold_05": {"root": 0.750140, "majmin": 0.737476, "mirex": 0.759979, "triads": 0.671277, "sevenths": 0.690020},
}

PILAR2_GATE_THRESHOLDS: dict[str, float] = {
    # Locked RFC-0014 §6 thresholds (100% preserved verbatim)
    "g1_p1_comp_majmin_min": 0.7898,
    "g1_p1_comp_sevenths_min": 0.7286,
    "g2_p2_comp_majmin_min": 0.7675,
    "g3_p3_majmin_min": 0.6322,
    "g4_min_quality_family_acc": 0.90,
    "g4_max_wrong_rate": 0.02,
    "g4_triad_bleed_le_m9_purity": 0.98,
    "g6_int8_max_size_mb": 2.0,
    "g6_min_top1_agreement": 0.989,
    "g6_max_delta_majmin_pp": 0.10,
    "g6_max_abs_divergence_pp": 1.0,
    "g6_max_cpu_rtf_p50": 1.0,
    # Additive v1.3 thresholds (apples-to-apples G3, 07B G4 multistem, N diagnostic, 25 MiB cap)
    "g3_p1_mean_p3_majmin_min": 0.6160,
    "g3_p2_lpo_p3_majmin_min": 0.6322,
    "g4_n_cleanroom_fp_max": 0.10,
    "g4_studiosym_macro_majmin_min": 0.90,
    "g4_studiosym_macro_exact_min": 0.85,
    "g4_studiosym_min_song_majmin_min": 0.85,
    "g4_studiosym_max_spurious_per_min": 10.0,
    "g6_max_artifact_bytes": MAX_CLOUDFLARE_ARTIFACT_BYTES,
}
CORE_WILCOXON_METRICS: tuple[str, ...] = ("root", "majmin", "mirex", "triads", "sevenths")
NO_CHORD_STATE = 132


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else float(default)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else int(default)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return bool(default) if not raw else raw in ("1", "true", "yes", "on")


def _finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _normalize_pilar2_run_rev(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"Invalid Pilar 2 run revision type: {raw!r} (expected str)")
    norm = raw.strip().lower()
    if not _PILAR2_RUN_REV_RE.fullmatch(norm):
        raise ValueError(
            f"Invalid Pilar 2 run revision {raw!r}; must match {_PILAR2_RUN_REV_RE.pattern!r} "
            "(lowercase alphanumeric/underscore/hyphen slug, no slashes, spaces, or '..')."
        )
    return norm


def resolve_pilar2_run_rev() -> str:
    """Resolves and validates the active Pilar 2 HF checkpoint run revision (`v2` default; `v1` for archived runs)."""
    raw = os.environ.get("FRETCRAFT_PILAR2_RUN_REV", "")
    if not raw.strip():
        return _normalize_pilar2_run_rev(DEFAULT_PILAR2_RUN_REV)
    return _normalize_pilar2_run_rev(raw)


def resolve_pilar2_hf_base(variant: str, rev: str | None = None) -> str:
    """Returns revision-isolated HF Private checkpoint prefix base for `acousticpro` or `studiosym`."""
    if not isinstance(variant, str):
        raise ValueError(f"Unsupported Pilar 2 variant: {variant!r} (expected 'acousticpro' or 'studiosym')")
    v = variant.strip().lower()
    if v not in ("acousticpro", "studiosym"):
        raise ValueError(f"Unsupported Pilar 2 variant: {variant!r} (expected 'acousticpro' or 'studiosym')")
    r = resolve_pilar2_run_rev() if rev is None else _normalize_pilar2_run_rev(rev)
    if r == "v1":
        return f"phase07_pilar2_v13/{v}"
    return f"phase07_pilar2_v13/{v}_{r}"


def evaluate_g3_p3_zeroshot(
    p1_mean_p3_majmin: float | None,
    p2_lpo_p3_majmin: float | None,
) -> tuple[bool, dict[str, Any]]:
    """Apples-to-apples Gate G3 evaluator matching P1 mean -> v1.2 P1 (0.6160) and P2 LPO -> v1.2 P2 (0.6322)."""
    p1_thr = float(PILAR2_GATE_THRESHOLDS["g3_p1_mean_p3_majmin_min"])
    p2_thr = float(PILAR2_GATE_THRESHOLDS["g3_p2_lpo_p3_majmin_min"])

    p1_val: float | None = None
    p1_ok: bool | None = None
    if p1_mean_p3_majmin is not None:
        v1 = _finite_float(p1_mean_p3_majmin)
        if v1 is None:
            p1_val = None
            p1_ok = False
        else:
            p1_val = round(v1, 6)
            p1_ok = bool(v1 >= p1_thr)

    p2_val: float | None = None
    p2_ok: bool | None = None
    if p2_lpo_p3_majmin is not None:
        v2 = _finite_float(p2_lpo_p3_majmin)
        if v2 is None:
            p2_val = None
            p2_ok = False
        else:
            p2_val = round(v2, 6)
            p2_ok = bool(v2 >= p2_thr)

    checked = [ok for ok in (p1_ok, p2_ok) if ok is not None]
    passed = bool(checked) and all(checked)
    details: dict[str, Any] = {
        "p1_mean_p3_majmin": p1_val,
        "p1_mean_threshold": p1_thr,
        "p1_mean_passed": p1_ok,
        "p2_lpo_p3_majmin": p2_val,
        "p2_lpo_threshold": p2_thr,
        "p2_lpo_passed": p2_ok,
    }
    return passed, details


def evaluate_g6_delta_majmin_gate(delta_majmin: dict[str, Any] | None) -> tuple[bool, bool, bool]:
    """Evaluates G6 quantization accuracy parity: directional drop <= 0.10 pp AND RFC-0005 unsigned |delta| < 1.00 pp.

    Fail-closed on missing/non-finite fields; falls back to `max_delta_pp` when legacy callers omit `max_degradation_pp`.
    Returns `(combined_ok, degradation_le_0_10pp, abs_divergence_lt_1_00pp)`.
    """
    d = delta_majmin or {}
    max_abs = _finite_float(d.get("max_delta_pp"))
    raw_deg = d.get("max_degradation_pp")
    max_deg = max_abs if raw_deg is None else _finite_float(raw_deg)
    deg_ok = bool(max_deg is not None and max_deg >= 0.0 and max_deg <= PILAR2_GATE_THRESHOLDS["g6_max_delta_majmin_pp"])
    div_ok = bool(max_abs is not None and max_abs >= 0.0 and max_abs < PILAR2_GATE_THRESHOLDS["g6_max_abs_divergence_pp"])
    return bool(deg_ok and div_ok), deg_ok, div_ok


def evaluate_pilar2_g1_g5_gates(
    p1_comp_mean: dict[str, Any],
    p2_comp: dict[str, Any],
    p1_mean_p3_majmin: float | None,
    p2_lpo_p3_majmin: float | None,
    g4_passed_flag: bool | None,
    wilcoxon_res: dict[str, Any],
) -> dict[str, Any]:
    """Pure evaluator for RFC-0014 G1-G5 gates preserving exact legacy keys + additive `g3_details`."""
    p1_c = p1_comp_mean or {}
    p2_c = p2_comp or {}
    w_res = wilcoxon_res or {}
    p1_mm = _finite_float(p1_c.get("majmin"))
    p1_sev = _finite_float(p1_c.get("sevenths"))
    p2_mm = _finite_float(p2_c.get("majmin"))
    g1_ok = (
        p1_mm is not None
        and p1_mm >= PILAR2_GATE_THRESHOLDS["g1_p1_comp_majmin_min"]
        and p1_sev is not None
        and p1_sev >= PILAR2_GATE_THRESHOLDS["g1_p1_comp_sevenths_min"]
    )
    g2_ok = p2_mm is not None and p2_mm >= PILAR2_GATE_THRESHOLDS["g2_p2_comp_majmin_min"]
    g3_ok, g3_details = evaluate_g3_p3_zeroshot(p1_mean_p3_majmin, p2_lpo_p3_majmin)
    g4_norm: bool | None = None if g4_passed_flag is None else bool(g4_passed_flag)
    g5_ok = bool(w_res.get("g5_no_significant_degradation", False))
    return {
        "G1_p1_comp_passed": bool(g1_ok),
        "G2_p2_comp_passed": bool(g2_ok),
        "G3_p3_zeroshot_passed": bool(g3_ok),
        "g3_details": g3_details,
        "G4_heldout_passed": g4_norm,
        "G5_wilcoxon_no_degradation": bool(g5_ok),
        "all_evaluated_passed": bool(g1_ok and g2_ok and g3_ok and g5_ok and (g4_norm is None or bool(g4_norm))),
    }


def _default_pilar2_shards_root() -> Path:
    env_dir = os.environ.get("FRETCRAFT_PILAR2_SHARDS_DIR", "").strip()
    return Path(env_dir) if env_dir else (Path(tempfile.gettempdir()) / "pilar2_shards")


def _fretcraft_core_ready() -> bool:
    try:
        import fretcraft_core  # type: ignore

        return (
            int(fretcraft_core.NUM_CHORD_STATES) == 133
            and hasattr(fretcraft_core, "CqtEngine")
            and hasattr(fretcraft_core, "VoicingSolver")
        )
    except Exception:
        return False


def _compute_wheel_cache_tag(bundle_dir: Path) -> str:
    h = hashlib.sha256()
    for rel in ("Cargo.lock", "crates/fretcraft-core/Cargo.toml", "crates/fretcraft-py/Cargo.toml"):
        p = bundle_dir / rel
        if p.exists():
            h.update(p.read_bytes())
    for sub in ("crates/fretcraft-core/src", "crates/fretcraft-py/src"):
        d = bundle_dir / sub
        if d.exists():
            for f in sorted(d.rglob("*.rs")):
                h.update(f.name.encode("utf-8"))
                h.update(f.read_bytes())
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    arch = platform.machine().lower() or "x86_64"
    return f"fretcraft_core_{py_tag}_{sys.platform}_{arch}_{h.hexdigest()[:12]}"


def _hf_wheel_cache_relpath(cache_tag: str, wheel_basename: str) -> str:
    """Returns a PEP 427-valid HF cache path under `wheels/{cache_tag}/` preserving maturin's wheel basename."""
    base = Path(wheel_basename).name
    if not base.endswith(".whl") or len(base[:-4].split("-")) not in (5, 6):
        raise ValueError(f"Invalid PEP 427 wheel filename: {base!r}")
    return f"wheels/{cache_tag}/{base}"


def ensure_fretcraft_core(bundle_dir: Path, require_onnx: bool = False) -> None:
    """Ensures runtime deps + `fretcraft_core` (`CqtEngine`, `VoicingSolver`) with HF Private wheel cache + rustup/maturin fallback."""
    deps = [("mir_eval", "mir_eval>=0.8"), ("safetensors", "safetensors>=0.4"), ("huggingface_hub", "huggingface_hub>=0.25"), ("scipy", "scipy>=1.11")]
    if require_onnx:
        deps.extend([("onnx", "onnx>=1.16"), ("onnxruntime", "onnxruntime>=1.18")])
    missing = [pkg for mod, pkg in deps if importlib.util.find_spec(mod) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
    if _fretcraft_core_ready():
        return

    tok = os.environ.get("HF_TOKEN", "").strip()
    cache_tag = _compute_wheel_cache_tag(bundle_dir)
    hf_wheel_prefix = f"wheels/{cache_tag}/"

    # Fast path (Session 2/3): try prebuilt matching PEP 427 wheel from HF Private cache (~1s)
    if tok and not _env_bool("FRETCRAFT_PILAR2_SKIP_HF_UPLOAD", False):
        try:
            from huggingface_hub import HfApi, hf_hub_download

            repo_files = HfApi(token=tok).list_repo_files(repo_id=HF_CHECKPOINT_REPO, repo_type="model")
            cached_whls = sorted(f for f in repo_files if f.startswith(hf_wheel_prefix) and f.endswith(".whl"))
            if cached_whls:
                hf_wheel_rel = cached_whls[-1]
                with tempfile.TemporaryDirectory() as td:
                    whl_p = Path(hf_hub_download(repo_id=HF_CHECKPOINT_REPO, filename=hf_wheel_rel, token=tok, local_dir=td))
                    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", str(whl_p)], check=True)
                    importlib.invalidate_caches()
                    if _fretcraft_core_ready():
                        print(f"Installed cached fretcraft_core wheel from HF Private: {hf_wheel_rel}", flush=True)
                        return
        except Exception:
            pass

    # Fallback (Session 1): auto-install minimal rustup + maturin if cargo missing, build wheel, cache to HF Private
    env = os.environ.copy()
    cargo_bin = Path.home() / ".cargo" / "bin"
    env["PATH"] = f"{cargo_bin}:{env.get('PATH', '')}"
    if shutil.which("cargo", path=env["PATH"]) is None:
        print("Installing minimal Rust toolchain (rustup) for fretcraft_core...", flush=True)
        subprocess.run(
            "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable",
            shell=True, env=env, check=True,
        )
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "maturin>=1.7"], env=env, check=True)

    code_tmp = Path(tempfile.gettempdir()) / "code_pilar2_rust"
    target_tmp = Path(tempfile.gettempdir()) / "cargo_target_pilar2"
    wheels_tmp = Path(tempfile.gettempdir()) / "wheels_pilar2"
    for p in (code_tmp, target_tmp, wheels_tmp):
        shutil.rmtree(p, ignore_errors=True)
    shutil.copytree(bundle_dir, code_tmp)
    wheels_tmp.mkdir(parents=True, exist_ok=True)
    env["CARGO_TARGET_DIR"] = str(target_tmp)
    try:
        subprocess.run(
            ["maturin", "build", "--release", "--manifest-path", str(code_tmp / "crates" / "fretcraft-py" / "Cargo.toml"),
             "--interpreter", sys.executable, "--out", str(wheels_tmp)],
            env=env, check=True,
        )
        whl = sorted(wheels_tmp.glob("fretcraft_core-*.whl"))[-1]
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", str(whl)], env=env, check=True)
        importlib.invalidate_caches()
        if not _fretcraft_core_ready():
            ensure_gpu_runtime_deps(bundle_dir, require_onnx=require_onnx)
        if not _fretcraft_core_ready():
            raise RuntimeError("fretcraft_core failed verification after maturin build")
        if tok and not _env_bool("FRETCRAFT_PILAR2_SKIP_HF_UPLOAD", False):
            try:
                from huggingface_hub import HfApi

                hf_wheel_rel = _hf_wheel_cache_relpath(cache_tag, whl.name)
                HfApi(token=tok).upload_file(
                    path_or_fileobj=str(whl), path_in_repo=hf_wheel_rel, repo_id=HF_CHECKPOINT_REPO,
                    repo_type="model", commit_message=f"Cache {cache_tag} wheel for Stage 07",
                )
                print(f"Cached built fretcraft_core wheel to HF Private: {hf_wheel_rel}", flush=True)
            except Exception as exc:
                print(f"[WARN] Non-fatal wheel cache upload skipped: {type(exc).__name__}", flush=True)
    finally:
        for p in (code_tmp, target_tmp, wheels_tmp):
            shutil.rmtree(p, ignore_errors=True)


def _verify_locked_labels_sha256(labels_dir: Path, shards_dir: Path, synthetic_dry_run: bool = False) -> str:
    lbl_path = Path(labels_dir) / "labels_i16.bin"
    if not lbl_path.exists():
        lbl_path = Path(shards_dir) / "labels_i16.bin"
    if not lbl_path.exists():
        raise FileNotFoundError(f"Missing labels_i16.bin in {labels_dir} or {shards_dir}")
    sha = _sha256_file(lbl_path)
    if (not synthetic_dry_run) and (sha != LOCKED_LABELS_PERFORMED_SHA256):
        raise RuntimeError(f"LOCKED_LABELS_PERFORMED_SHA256 mismatch: got {sha}, expected {LOCKED_LABELS_PERFORMED_SHA256}")
    return sha


def build_pilar2_configs(
    mode: str,
    extra_train_shard_dirs: list[str] | tuple[str, ...] = (),
    max_epochs: int | None = None,
    enable_hf_backup: bool | None = None,
    run_ids_filter: set[str] | None = None,
) -> list[Any]:
    """Builds the 7 locked `TrainConfig` runs (6 P1_LOPO folds + P2_LPO) for Stage 07A or 07B."""
    from train.trainer import TrainConfig

    m = mode.strip().upper()
    if m == "07A_PILAR2_ACOUSTICPRO_6FOLD":
        lookahead, hf_base, live_lags = 2, resolve_pilar2_hf_base("acousticpro"), (0, 1, 2, 4, 8)
    elif m == "07B_PILAR2_STUDIOSYM_6FOLD":
        lookahead, hf_base, live_lags = 15, resolve_pilar2_hf_base("studiosym"), (2,)
    else:
        raise ValueError(f"build_pilar2_configs expects 07A or 07B, got {mode!r}")

    epochs = int(max_epochs) if max_epochs is not None else _env_int("FRETCRAFT_PILAR2_MAX_EPOCHS", 30)
    warmup = min(3, max(1, epochs - 1)) if epochs > 1 else 1
    hf_backup_on = (not _env_bool("FRETCRAFT_PILAR2_SKIP_HF_UPLOAD", False)) if enable_hf_backup is None else bool(enable_hf_backup)
    max_steps_raw = os.environ.get("FRETCRAFT_PILAR2_MAX_STEPS", "").strip()
    max_steps = int(max_steps_raw) if max_steps_raw else None
    env_filter = os.environ.get("FRETCRAFT_PILAR2_RUN_IDS", "").strip()
    active_filter = run_ids_filter if run_ids_filter is not None else ({x.strip() for x in env_filter.split(",") if x.strip()} if env_filter else None)

    specs = [(f"fold_{i:02d}", "P1_LOPO", f"fold_{i:02d}") for i in range(6)] + [("p2_lpo_fold_00", "P2_LPO", "fold_00")]
    extra_dirs = tuple(str(d) for d in extra_train_shard_dirs)
    return [
        TrainConfig(
            run_id=rid, track="B", window_name="hybrid_asym_vqt", window_len=32, lookahead=lookahead,
            protocol=proto, fold_id=fid, epochs=epochs, warmup_epochs=warmup, early_stopping_patience=7,
            batch_size=256, lr=1.5e-3, weight_decay=1e-4, synth_loss_weight=0.5, include_synth=True,
            include_guitar_techs_masked=False, augment_train=True, gpu_augment=True, preload_ram=True,
            frame_stride=2, random_stride_phase=True, num_workers=0, eval_batch_size=512,
            safe_stop_minutes=675.0, live_lags=live_lags, hf_repo_id=HF_CHECKPOINT_REPO,
            hf_run_prefix=f"{hf_base}/{rid}", enable_hf_backup=hf_backup_on, run_final_full_eval=True,
            keep_local_weights=False, max_steps_per_epoch=max_steps, seed=42, use_aux_chroma=True,
            use_pilar2_loss=True, logit_adjust_tau=0.0, sus_strict_weight=1.0, mask_guitarset_aug_quality=True,
            extra_train_shard_dirs=extra_dirs, pilar2_loss_weight=0.65, aux_chroma_weight=0.25,
        )
        for rid, proto, fid in specs
        if active_filter is None or rid in active_filter
    ]


def _holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    adj, prev_max = [1.0] * m, 0.0
    for rank, (idx, p_val) in enumerate(sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])):
        prev_max = max(prev_max, min(1.0, p_val * (m - rank)))
        adj[idx] = round(float(prev_max), 8)
    return adj


def _paired_wilcoxon_vec(x_base: Any, y_cand: Any) -> dict[str, Any]:
    import numpy as np
    from scipy import stats

    xb, yc = np.asarray(x_base, dtype=np.float64), np.asarray(y_cand, dtype=np.float64)
    diff, tol = yc - xb, 1e-12
    nz = diff[np.abs(diff) > tol]
    if nz.size == 0:
        w_stat, p_val = 0.0, 1.0
    else:
        res = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
        w_stat, p_val = float(res.statistic), float(res.pvalue)
    return {
        "n": int(diff.size), "mean_base": round(float(np.mean(xb)), 6), "mean_cand": round(float(np.mean(yc)), 6),
        "delta_mean": round(float(np.mean(diff)), 6), "delta_median": round(float(np.median(diff)), 6),
        "wins_cand": int(np.sum(diff > tol)), "ties": int(np.sum(np.abs(diff) <= tol)),
        "losses_cand": int(np.sum(diff < -tol)), "wilcoxon_stat": round(w_stat, 4), "p_wilcoxon": float(p_val),
    }


def compute_paired_wilcoxon_vs_04b3(
    p1_by_decoder: dict[str, Any],
    per_track_comp_rows: list[dict[str, Any]],
    try_hf_per_track: bool = True,
) -> dict[str, Any]:
    """Paired Wilcoxon (+ Holm-Bonferroni) vs Stage 04B-3 Track B v1.2 baseline."""
    import numpy as np

    base_map: dict[tuple[str, str], dict[str, Any]] = {}
    if try_hf_per_track and os.environ.get("HF_TOKEN", "").strip():
        try:
            from huggingface_hub import hf_hub_download

            tok = os.environ["HF_TOKEN"].strip()
            with tempfile.TemporaryDirectory() as td:
                for i in range(6):
                    fid = f"fold_{i:02d}"
                    p = Path(hf_hub_download(repo_id=HF_CHECKPOINT_REPO, filename=f"phase04b3_trackb_vqt/{fid}/audit_report.json", token=tok, local_dir=td))
                    rows = json.loads(p.read_text(encoding="utf-8")).get("final_full_eval", {}).get("per_track_scores", {}).get("mode_b_hsmm", {}).get("comp", [])
                    for r in rows:
                        if r.get("source_id"):
                            base_map[(fid, str(r["source_id"]))] = r
        except Exception:
            base_map = {}

    cand_map = {(str(r["fold_id"]), str(r["source_id"])): r for r in per_track_comp_rows if r.get("source_id")}
    common_tracks = sorted(set(base_map) & set(cand_map))
    if len(common_tracks) >= 12:
        pairing = "per_track_comp"
        b_vecs = {m: np.array([float(base_map[k][m]) for k in common_tracks]) for m in CORE_WILCOXON_METRICS}
        c_vecs = {m: np.array([float(cand_map[k][m]) for k in common_tracks]) for m in CORE_WILCOXON_METRICS}
    else:
        pairing = "per_fold_comp"
        pf_cand = p1_by_decoder.get("mode_b_hsmm", {}).get("per_fold", {})
        common_folds = sorted(set(BASELINE_04B3_P1_COMP_PER_FOLD) & set(pf_cand))
        if not common_folds:
            return {"pairing_unit": "unavailable", "metrics": {}, "g5_no_significant_degradation": False}
        b_vecs = {m: np.array([float(BASELINE_04B3_P1_COMP_PER_FOLD[f][m]) for f in common_folds]) for m in CORE_WILCOXON_METRICS}
        c_vecs = {m: np.array([float(pf_cand[f]["comp"][m]) for f in common_folds]) for m in CORE_WILCOXON_METRICS}

    metrics_out = {m: _paired_wilcoxon_vec(b_vecs[m], c_vecs[m]) for m in CORE_WILCOXON_METRICS}
    p_holm = _holm_bonferroni([metrics_out[m]["p_wilcoxon"] for m in CORE_WILCOXON_METRICS])
    sig_deg = []
    for m, ph in zip(CORE_WILCOXON_METRICS, p_holm):
        metrics_out[m]["p_holm"] = ph
        if metrics_out[m]["delta_mean"] < 0.0 and ph < 0.05:
            sig_deg.append(m)
    return {
        "baseline_label": "04B3_TRACKB_HYBRID_VQT_v1.2", "pairing_unit": pairing,
        "n_pairs": int(len(next(iter(b_vecs.values())))), "metrics": metrics_out,
        "significant_degradations": sig_deg, "g5_no_significant_degradation": len(sig_deg) == 0,
    }


def _pcs_equiv_match(pred_state: int, true_state: int) -> bool:
    if pred_state == true_state:
        return True
    if not (0 <= pred_state < NO_CHORD_STATE and 0 <= true_state < NO_CHORD_STATE):
        return False
    pr, pq, tr, tq = pred_state // 11, pred_state % 11, true_state // 11, true_state % 11
    return (
        (pq == 7 and tq == 7 and (pr % 4) == (tr % 4))
        or (pq == 8 and tq == 9 and ((pr + 7) % 12) == tr)
        or (pq == 9 and tq == 8 and ((pr + 5) % 12) == tr)
    )


def _infer_and_decode_heldout_clip(
    model: Any, clip_feat: Any, norm_mean: Any, norm_std: Any, lookahead: int, hsmm: Any, device: Any, batch_size: int = 256
) -> tuple[list[int], list[int], list[int], list[int]]:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from train.data.shard_dataset import slice_causal_window
    from train.models.fretcraft_net import combine_factored_log_probs_133

    n_fr = int(clip_feat.shape[0])
    wins = np.stack([slice_causal_window(clip_feat, fi, 32, lookahead) for fi in range(n_fr)], axis=0)
    wins_norm = ((wins - norm_mean) / norm_std).astype(np.float32)

    r_l, q_l, b_l = [], [], []
    with torch.no_grad():
        for s0 in range(0, n_fr, batch_size):
            ro, qo, bo, _ = model.forward_export(torch.from_numpy(wins_norm[s0 : s0 + batch_size]).to(device))
            r_l.append(ro.cpu().numpy())
            q_l.append(qo.cpu().numpy())
            b_l.append(bo.cpu().numpy())
    r_all, q_all, b_all = np.concatenate(r_l, 0), np.concatenate(q_l, 0), np.concatenate(b_l, 0)
    log_133 = combine_factored_log_probs_133(torch.from_numpy(r_all), torch.from_numpy(q_all)).numpy().astype(np.float32)
    log_bass = F.log_softmax(torch.from_numpy(b_all), dim=-1).numpy().astype(np.float32)

    raw_states = [int(x) for x in np.argmax(log_133, axis=-1)]
    arg_bass = [int(x) for x in np.argmax(log_bass, axis=-1)]
    raw_basses = [12 if st == NO_CHORD_STATE else b for st, b in zip(raw_states, arg_bass)]

    dec = hsmm.decode(np.ascontiguousarray(log_133, np.float32), np.ascontiguousarray(log_bass, np.float32))
    hs_states, hs_basses = [int(x) for x in dec["frame_states"]], list(arg_bass)
    for seg in dec["segments"]:
        s0, dur, st = int(seg["start_frame"]), int(seg["duration"]), int(seg["state"])
        sb = 12 if (st == NO_CHORD_STATE or seg.get("bass") is None) else int(seg["bass"])
        for fi in range(s0, min(s0 + dur, len(hs_basses))):
            hs_basses[fi] = sb
    hs_basses = [12 if st == NO_CHORD_STATE else b for st, b in zip(hs_states, hs_basses)]
    return raw_states, raw_basses, hs_states, hs_basses


def evaluate_heldout_g4_acousticpro(
    model: Any, heldout_dir: Path, norm_mean: Any, norm_std: Any, priors_p2: dict[str, Any],
    lookahead: int = 2, device: Any = None, batch_size: int = 256,
) -> dict[str, Any]:
    """Automated RFC-0013 Gate G4 evaluation on held-out `g4_acousticpro` (11 qualities + N + triad-bleed)."""
    import numpy as np
    import torch
    from train.data.pilar2_cleanroom_engine import load_pilar2_shard
    from train.eval.audit_gate import evaluate_track, frames_to_harte_intervals
    from train.eval.decoder_priors import build_hsmm_from_priors
    from train.trainer import _labels_to_ref_harte_intervals

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, hsmm = model.to(dev).eval(), build_hsmm_from_priors(priors_p2)
    feats, labels, _, manifest = load_pilar2_shard(heldout_dir, mmap=False)
    per_quality: dict[str, dict[str, Any]] = {}
    bleed_by_db: dict[str, dict[str, Any]] = {}
    n_stats: dict[str, Any] = {}
    tot_act = tot_ok = tot_wrong = le_m9_act = le_m9_pure = 0

    for rec in manifest.get("clips", []):
        if rec.get("subset") != "g4_acousticpro":
            continue
        off = int(rec.get("start_frame", rec.get("student_frame_offset", 0)))
        n_fr = int(rec.get("num_frames", rec.get("student_num_frames", 0)))
        if n_fr <= 0:
            continue
        c_feat = np.asarray(feats[off : off + n_fr], dtype=np.float32)
        c_lbl = np.asarray(labels[off : off + n_fr], dtype=np.int64)
        true_st = [int(x) for x in c_lbl[:, 3]]
        ref_iv, ref_lbl = _labels_to_ref_harte_intervals(c_lbl)
        raw_st, _, hs_st, hs_b = _infer_and_decode_heldout_clip(model, c_feat, norm_mean, norm_std, lookahead, hsmm, dev, batch_size)
        hs_iv, hs_lbl = frames_to_harte_intervals(hs_st, hs_b, total_duration_sec=float(ref_iv.max()))
        mir = dict(evaluate_track(ref_iv, ref_lbl, hs_iv, hs_lbl))

        q_tag, has_bleed, bleed_db = str(rec.get("quality_tag", "unknown")), bool(rec.get("has_bleed", False)), rec.get("bleed_db")
        if q_tag == "N" and not has_bleed:
            n_tot = max(1, len(true_st))
            n_ok = sum(1 for p in hs_st if p == NO_CHORD_STATE)
            n_acc = n_ok / n_tot
            n_fp = 1.0 - n_acc
            raw_n_ok = sum(1 for p in raw_st if p == NO_CHORD_STATE)
            raw_n_acc = raw_n_ok / n_tot
            raw_n_fp = 1.0 - raw_n_acc
            n_fp_max = float(PILAR2_GATE_THRESHOLDS["g4_n_cleanroom_fp_max"])
            n_stats = {
                "clip_id": rec.get("clip_id"),
                "total_frames": len(true_st),
                "n_accuracy": round(n_acc, 6),
                "false_positive_rate": round(n_fp, 6),
                "raw_n_accuracy": round(raw_n_acc, 6),
                "raw_false_positive_rate": round(raw_n_fp, 6),
                "raw_fp_le_10pct": bool(raw_n_fp <= n_fp_max),
                "hsmm_fp_le_10pct": bool(n_fp <= n_fp_max),
            }
            continue

        pairs = [(p, t) for p, t in zip(hs_st, true_st) if 0 <= t < NO_CHORD_STATE]
        n_act = len(pairs)
        s_ok = sum(1 for p, t in pairs if p == t)
        p_ok = sum(1 for p, t in pairs if _pcs_equiv_match(p, t))
        wrong = sum(1 for p, t in pairs if p != NO_CHORD_STATE and not _pcs_equiv_match(p, t))
        entry = {
            "clip_id": rec.get("clip_id"), "active_frames": n_act,
            "strict_state_acc": round(s_ok / max(1, n_act), 6), "pcs_equiv_acc": round(p_ok / max(1, n_act), 6),
            "wrong_rate": round(wrong / max(1, n_act), 6),
            **{k: round(float(mir.get(k, 0.0)), 6) for k in ("root", "majmin", "mirex", "sevenths")},
        }
        if has_bleed and bleed_db is not None:
            b_val = float(bleed_db)
            bleed_by_db[f"{int(round(b_val))}dB"] = {**entry, "bleed_db": b_val, "triad_purity": entry["strict_state_acc"], "hijack_rate": entry["wrong_rate"]}
            if b_val <= -9.0:
                le_m9_act += n_act
                le_m9_pure += s_ok
        else:
            per_quality[q_tag] = entry
            tot_act += n_act
            tot_ok += p_ok
            tot_wrong += wrong

    q_accs = [_finite_float(v.get("pcs_equiv_acc")) for v in per_quality.values()]
    all_q_finite = bool(per_quality) and all(v is not None for v in q_accs)
    min_q = min(v for v in q_accs if v is not None) if all_q_finite else 0.0
    mean_q = tot_ok / max(1, tot_act) if tot_act else 0.0
    ov_wrong = tot_wrong / max(1, tot_act) if tot_act else 1.0
    le_m9_pur = le_m9_pure / max(1, le_m9_act) if le_m9_act else 0.0
    gates = {
        "min_quality_family_acc_ge_90pct": bool(all_q_finite and min_q >= PILAR2_GATE_THRESHOLDS["g4_min_quality_family_acc"]),
        "overall_wrong_rate_le_2pct": bool(math.isfinite(ov_wrong) and ov_wrong <= PILAR2_GATE_THRESHOLDS["g4_max_wrong_rate"]),
        "triad_bleed_le_m9_purity_ge_98pct": bool(math.isfinite(le_m9_pur) and le_m9_pur >= PILAR2_GATE_THRESHOLDS["g4_triad_bleed_le_m9_purity"]),
    }
    gates["all_g4_passed"] = all(gates.values())
    return {
        "subset": "g4_acousticpro", "lookahead": int(lookahead), "num_quality_families": len(per_quality),
        "min_quality_family_pcs_acc": round(min_q, 6), "mean_quality_family_pcs_acc": round(mean_q, 6),
        "overall_wrong_rate": round(ov_wrong, 6), "triad_bleed_le_m9_purity": round(le_m9_pur, 6),
        "n_cleanroom": n_stats, "per_quality": per_quality, "triad_bleed_by_db": bleed_by_db, "gates": gates,
    }


def evaluate_heldout_multistem_songs(
    model: Any, heldout_dir: Path, norm_mean: Any, norm_std: Any, priors_p2: dict[str, Any],
    lookahead: int = 15, device: Any = None, batch_size: int = 256,
) -> dict[str, Any]:
    """Evaluates the 4 held-out continuous multi-stem songs (`g4_multistem_songs`) with raw + HSMM."""
    import numpy as np
    import torch
    from train.data.pilar2_cleanroom_engine import load_pilar2_shard
    from train.eval.audit_gate import evaluate_track, frames_to_harte_intervals
    from train.eval.decoder_priors import build_hsmm_from_priors
    from train.trainer import _labels_to_ref_harte_intervals

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, hsmm = model.to(dev).eval(), build_hsmm_from_priors(priors_p2)
    feats, labels, _, manifest = load_pilar2_shard(heldout_dir, mmap=False)
    mkeys = ("exact_state_acc", "root", "majmin", "mirex", "triads", "sevenths", "spurious_changes_per_min")
    per_song: dict[str, dict[str, Any]] = {}

    for rec in manifest.get("clips", []):
        if rec.get("subset") != "g4_multistem_songs":
            continue
        cid = str(rec.get("clip_id", "unknown_song"))
        off = int(rec.get("start_frame", rec.get("student_frame_offset", 0)))
        n_fr = int(rec.get("num_frames", rec.get("student_num_frames", 0)))
        if n_fr <= 0:
            continue
        c_feat = np.asarray(feats[off : off + n_fr], dtype=np.float32)
        c_lbl = np.asarray(labels[off : off + n_fr], dtype=np.int64)
        true_st = [int(x) for x in c_lbl[:, 3]]
        ref_iv, ref_lbl = _labels_to_ref_harte_intervals(c_lbl)
        tot_dur = float(ref_iv.max())
        raw_st, raw_b, hs_st, hs_b = _infer_and_decode_heldout_clip(model, c_feat, norm_mean, norm_std, lookahead, hsmm, dev, batch_size)
        raw_m = dict(evaluate_track(ref_iv, ref_lbl, *frames_to_harte_intervals(raw_st, raw_b, total_duration_sec=tot_dur)))
        hs_m = dict(evaluate_track(ref_iv, ref_lbl, *frames_to_harte_intervals(hs_st, hs_b, total_duration_sec=tot_dur)))
        valid = [i for i, t in enumerate(true_st) if 0 <= t <= NO_CHORD_STATE]
        per_song[cid] = {
            "num_frames": n_fr, "duration_sec": round(tot_dur, 2),
            "mode_a_raw": {"exact_state_acc": round(sum(raw_st[i] == true_st[i] for i in valid) / max(1, len(valid)), 6), **{k: round(float(raw_m.get(k, 0.0)), 6) for k in mkeys[1:]}},
            "mode_b_hsmm": {"exact_state_acc": round(sum(hs_st[i] == true_st[i] for i in valid) / max(1, len(valid)), 6), **{k: round(float(hs_m.get(k, 0.0)), 6) for k in mkeys[1:]}},
        }
    macro = {dk: ({k: round(float(np.mean([s[dk][k] for s in per_song.values()])), 6) for k in mkeys} if per_song else {}) for dk in ("mode_a_raw", "mode_b_hsmm")}
    hsmm_macro = macro.get("mode_b_hsmm", {})
    has_songs = len(per_song) > 0
    song_majmins = [_finite_float(s.get("mode_b_hsmm", {}).get("majmin")) for s in per_song.values()]
    all_songs_finite = has_songs and all(v is not None for v in song_majmins)
    min_song_mm = min(v for v in song_majmins if v is not None) if all_songs_finite else None
    macro_mm = _finite_float(hsmm_macro.get("majmin"))
    macro_exact = _finite_float(hsmm_macro.get("exact_state_acc"))
    macro_spur = _finite_float(hsmm_macro.get("spurious_changes_per_min"))
    gates = {
        "macro_majmin_ge_090": bool(has_songs and macro_mm is not None and macro_mm >= PILAR2_GATE_THRESHOLDS["g4_studiosym_macro_majmin_min"]),
        "macro_exact_ge_085": bool(has_songs and macro_exact is not None and macro_exact >= PILAR2_GATE_THRESHOLDS["g4_studiosym_macro_exact_min"]),
        "min_song_majmin_ge_085": bool(all_songs_finite and min_song_mm is not None and min_song_mm >= PILAR2_GATE_THRESHOLDS["g4_studiosym_min_song_majmin_min"]),
        "spurious_per_min_le_10": bool(has_songs and macro_spur is not None and macro_spur <= PILAR2_GATE_THRESHOLDS["g4_studiosym_max_spurious_per_min"]),
    }
    gates["all_g4_passed"] = all(gates.values())
    return {"subset": "g4_multistem_songs", "lookahead": int(lookahead), "num_songs": len(per_song), "macro_mean": macro, "per_song": per_song, "gates": gates}


def _resolve_p2_checkpoint_for_eval(active_work: Path, hf_prefix: str, local_ckpt_dir: Path | None = None) -> tuple[Path, Path | None]:
    cands = ([Path(local_ckpt_dir)] if local_ckpt_dir else []) + [
        active_work / "p2_lpo_fold_00", Path(tempfile.gettempdir()) / "fretcraft_work" / "p2_lpo_fold_00",
        active_work / "fold_00", Path(tempfile.gettempdir()) / "fretcraft_work" / "fold_00",
    ]
    for cdir in cands:
        ckpt = cdir / "best_ckpt.safetensors"
        if ckpt.exists():
            aud = cdir / "audit_report.json"
            return ckpt, (aud if aud.exists() else None)
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise FileNotFoundError(f"Missing local best_ckpt.safetensors for {hf_prefix} and HF_TOKEN is unset.")
    from huggingface_hub import hf_hub_download

    dl_dir = active_work / "_hf_eval_ckpt"
    dl_dir.mkdir(parents=True, exist_ok=True)
    ckpt = Path(hf_hub_download(repo_id=HF_CHECKPOINT_REPO, filename=f"{hf_prefix}/best_ckpt.safetensors", token=tok, local_dir=str(dl_dir)))
    try:
        aud: Path | None = Path(hf_hub_download(repo_id=HF_CHECKPOINT_REPO, filename=f"{hf_prefix}/audit_report.json", token=tok, local_dir=str(dl_dir)))
    except Exception:
        aud = None
    return ckpt, aud


def _extract_per_track_comp_rows(all_summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = ("root", "majmin", "mirex", "triads", "sevenths", "tetrads", "spurious_changes_per_min", "est_changes_per_min", "eval_duration_sec")
    rows: list[dict[str, Any]] = []
    for s in all_summaries:
        if s.get("protocol", "P1_LOPO") != "P1_LOPO":
            continue
        fid = str(s.get("fold_id", "fold_00"))
        for t in s.get("final_full_eval", {}).get("per_track_scores", {}).get("mode_b_hsmm", {}).get("comp", []):
            rows.append({"fold_id": fid, "source_id": str(t.get("source_id", "")), **{k: round(float(t[k]), 6) if isinstance(t.get(k), (int, float)) else t.get(k) for k in keys if k in t}})
    return rows


def _aggregate_pilar2_6fold_and_write(
    *, stage_name: str, file_prefix: str, all_summaries: list[dict[str, Any]], active_work: Path, out_dir: Path,
    bundle_dir: Path, hf_guard_info: dict[str, Any], locked_config: dict[str, Any], wall_sec: float,
    n_gpus: int, gpu_names: list[str], decoder_keys: tuple[str, ...], extra_eval_filename: str,
    extra_eval_payload: dict[str, Any], g4_passed_flag: bool | None, try_hf_wilcoxon: bool,
) -> dict[str, Any]:
    """Aggregates 6-fold P1 + P2 + P3 + per-track comp + Wilcoxon + held-out eval into 4 light files (< 5 MB)."""
    import numpy as np
    import torch
    from train.eval.audit_gate import evaluate_p1_lopo
    from train.trainer import compute_quality_confusion_summary

    out_dir.mkdir(parents=True, exist_ok=True)
    epoch_rows: list[dict[str, Any]] = []
    for s in all_summaries:
        rid, m_path = str(s["run_id"]), active_work / str(s["run_id"]) / "metrics.jsonl"
        if m_path.exists():
            for ln in m_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    epoch_rows.append({"run_id": rid, "protocol": s.get("protocol", "P1_LOPO"), "fold_id": s.get("fold_id", "fold_00"), **json.loads(ln)})
    epoch_csv = out_dir / f"{file_prefix}_epoch_metrics.csv"
    if epoch_rows:
        cols = list(dict.fromkeys(k for r in epoch_rows for k in r))
        with epoch_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, restval="")
            w.writeheader()
            w.writerows(epoch_rows)
    else:
        epoch_csv.write_text("run_id,protocol,fold_id,epoch\n", encoding="utf-8")

    p1_runs = [s for s in all_summaries if s.get("protocol", "P1_LOPO") == "P1_LOPO"]
    p2_runs = [s for s in all_summaries if s.get("protocol") == "P2_LPO"]
    raw_p1 = {str(s["fold_id"]): s["final_full_eval"]["per_track_scores"]["mode_a_raw"] for s in p1_runs if s.get("final_full_eval", {}).get("per_track_scores", {}).get("mode_a_raw")}
    p1_by_dec: dict[str, Any] = {}
    for mk in decoder_keys:
        ft = {str(s["fold_id"]): s["final_full_eval"]["per_track_scores"][mk] for s in p1_runs if s.get("final_full_eval", {}).get("per_track_scores", {}).get(mk)}
        if ft:
            p1_by_dec[mk] = evaluate_p1_lopo(ft, raw_argmax_fold_scores=raw_p1 if mk != "mode_a_raw" else None)

    cm_12 = {}
    for cm_key in ("mode_b_hsmm_comp", "mode_b_hsmm_all", "mode_a_raw_comp"):
        acc = np.zeros((12, 12), dtype=np.int64)
        for s in p1_runs:
            cm_obj = s.get("final_full_eval", {}).get("confusion_matrix_12x12", {}).get(cm_key)
            if cm_obj and "raw_counts" in cm_obj:
                acc += np.asarray(cm_obj["raw_counts"], dtype=np.int64)
        cm_12[cm_key] = compute_quality_confusion_summary(acc)

    p2_summary: dict[str, Any] = {}
    if p2_runs:
        p2s, fe2 = p2_runs[0], p2_runs[0].get("final_full_eval", {})
        p2_summary = {
            "run_id": p2s["run_id"], "epochs_completed": p2s.get("epochs_completed"), "elapsed_sec": p2s.get("elapsed_sec"),
            "calibrated_temperatures": fe2.get("calibrated_temperatures"), "test_ece_before": fe2.get("test_ece_before"),
            "test_ece_after": fe2.get("test_ece_after"), "decoders": _compact_decoder_view(fe2.get("test_decoders", {}), is_p3=False),
        }

    p3_keys = ("root", "majmin", "mirex", "triads", "sevenths", "spurious_changes_per_min", "num_tracks")
    p3_per_fold = {str(s["run_id"]): _compact_decoder_view(s["final_full_eval"]["p3_isolated_guitar_chords"], is_p3=True) for s in all_summaries if s.get("final_full_eval", {}).get("p3_isolated_guitar_chords")}
    p3_mean_std: dict[str, Any] = {}
    for mk in decoder_keys:
        vals = [p3_per_fold[str(s["run_id"])][mk] for s in p1_runs if str(s["run_id"]) in p3_per_fold and mk in p3_per_fold[str(s["run_id"])]]
        if vals:
            p3_mean_std[mk] = {
                "mean": {k: round(float(np.mean([float(v.get(k, 0.0)) for v in vals])), 6) for k in p3_keys},
                "std": {k: round(float(np.std([float(v.get(k, 0.0)) for v in vals], ddof=1 if len(vals) > 1 else 0)), 6) for k in p3_keys},
            }

    per_track_rows = _extract_per_track_comp_rows(all_summaries)
    (out_dir / f"{file_prefix}_per_track_comp.json").write_text(
        json.dumps({"schema_version": "1.3.0", "stage": stage_name, "decoder": "mode_b_hsmm", "style": "comp", "num_tracks": len(per_track_rows), "tracks": per_track_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    wilcoxon_res = compute_paired_wilcoxon_vs_04b3(p1_by_dec, per_track_rows, try_hf_per_track=try_hf_wilcoxon)
    (out_dir / extra_eval_filename).write_text(json.dumps(extra_eval_payload, indent=2) + "\n", encoding="utf-8")

    p1_comp = p1_by_dec.get("mode_b_hsmm", {}).get("summary", {}).get("comp", {}).get("mean", {})
    p2_comp = p2_summary.get("decoders", {}).get("mode_b_hsmm", {}).get("comp", {})
    p3_hsmm = p3_mean_std.get("mode_b_hsmm", {}).get("mean", {})
    p1_mean_p3_majmin = p3_hsmm.get("majmin") if "majmin" in p3_hsmm else None
    p2_p3_hsmm = p3_per_fold.get("p2_lpo_fold_00", {}).get("mode_b_hsmm", {})
    p2_lpo_p3_majmin = p2_p3_hsmm.get("majmin") if "majmin" in p2_p3_hsmm else None
    gates = evaluate_pilar2_g1_g5_gates(
        p1_comp_mean=p1_comp,
        p2_comp=p2_comp,
        p1_mean_p3_majmin=p1_mean_p3_majmin,
        p2_lpo_p3_majmin=p2_lpo_p3_majmin,
        g4_passed_flag=g4_passed_flag,
        wilcoxon_res=wilcoxon_res,
    )

    per_run_tel = {}
    for s in all_summaries:
        fe = s.get("final_full_eval", {})
        cm_d = _extract_cm_diagnostics(fe.get("confusion_matrix_12x12", {}).get("mode_b_hsmm_comp"))
        per_run_tel[str(s["run_id"])] = {
            "protocol": s.get("protocol"), "fold_id": s.get("fold_id"), "param_count": s.get("param_count"),
            "exported_param_count": s.get("exported_param_count"), "epochs_completed": s.get("epochs_completed"),
            "run_completed": s.get("run_completed"), "early_stopped": s.get("early_stopped"), "safe_stopped": s.get("safe_stopped"),
            "non_finite_steps": s.get("non_finite_steps", 0), "elapsed_sec": s.get("elapsed_sec"),
            "hf_prefix": s.get("hf_prefix"), "hf_backup": s.get("hf_backup"),
            "calibrated_temperatures": fe.get("calibrated_temperatures"), "power5_to_maj_rate": cm_d["power5_to_maj_rate"],
        }

    git_p = bundle_dir / "git_commit.txt"
    summary_obj = {
        "schema_version": "1.3.0", "stage": stage_name, "git_commit": git_p.read_text(encoding="utf-8").strip() if git_p.exists() else "unknown",
        "hardware": {"cuda_device_count": n_gpus, "gpu_names": gpu_names, "parallel_t4x2_active": n_gpus >= 2, "torch_version": str(torch.__version__)},
        "hf_guard": hf_guard_info, "locked_config": locked_config,
        "wall_sec_total": round(wall_sec, 2), "wall_hours_total": round(wall_sec / 3600.0, 4),
        "per_run_telemetry": per_run_tel, "p1_lopo_6fold": p1_by_dec, "p1_confusion_matrix_12x12": cm_12,
        "p2_lpo": p2_summary, "p3_zero_shot": {"p1_6fold_mean_std": p3_mean_std, "per_run": p3_per_fold},
        "wilcoxon_vs_04b3": wilcoxon_res, "heldout_eval_file": extra_eval_filename,
        "heldout_eval_summary": extra_eval_payload, "gates_g1_g5": gates,
    }
    (out_dir / f"{file_prefix}_summary.json").write_text(json.dumps(summary_obj, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"stage": stage_name, "wall_hours": summary_obj["wall_hours_total"], "p1_majmin": p1_comp.get("majmin"), "gates_g1_g5": gates}, indent=2), flush=True)
    return summary_obj


def _run_07_training_stage(
    *, mode: str, bundle_dir: Path, shards_dir: Path, labels_dir: Path, out_dir: Path, hf_guard_info: dict[str, Any],
    pilar2_shards_root: Path | None = None, work_root: Path | None = None, config_overrides: dict[str, Any] | None = None,
    pilar2_scale: float | None = None, shard_workers: int | None = None, synthetic_dry_run: bool = False,
    force_parallel_subprocesses: bool = False,
) -> dict[str, Any]:
    """Shared T4x2 runner for `07A_PILAR2_ACOUSTICPRO_6FOLD` and `07B_PILAR2_STUDIOSYM_6FOLD`."""
    import numpy as np
    import torch
    from train.data.pilar2_cleanroom_engine import build_pilar2_heldout_eval, build_pilar2_part_a_acousticpro, build_pilar2_part_b_studiosym
    from train.eval.decoder_priors import estimate_guitarset_train_priors
    from train.export.export_onnx import load_checkpoint_for_export
    from train.trainer import run_parallel_t4x2

    is_07b = mode.strip().upper() == "07B_PILAR2_STUDIOSYM_6FOLD"
    lookahead, variant = (15, "studiosym") if is_07b else (2, "acousticpro")
    file_prefix = "phase07b_studiosym" if is_07b else "phase07a_acousticpro"
    extra_eval_file = f"{file_prefix}_multistem_eval.json" if is_07b else f"{file_prefix}_g4_eval.json"
    dec_keys: tuple[str, ...] = ("mode_a_raw", "live_lv2", "mode_b_hsmm") if is_07b else ("mode_a_raw", "live_lv1", "live_lv2", "live_lv4", "mode_b_hsmm")

    os.environ["FRETCRAFT_SESSION_START_UNIX"] = str(time.time())
    t0 = time.monotonic()
    lbl_sha = _verify_locked_labels_sha256(labels_dir, shards_dir, synthetic_dry_run=synthetic_dry_run)
    scale = float(pilar2_scale) if pilar2_scale is not None else _env_float("FRETCRAFT_PILAR2_SCALE", 1.0)
    workers = int(shard_workers) if shard_workers is not None else _env_int("FRETCRAFT_PILAR2_NUM_WORKERS", 4)
    shards_root = Path(pilar2_shards_root) if pilar2_shards_root is not None else _default_pilar2_shards_root()
    shards_root.mkdir(parents=True, exist_ok=True)

    part_a_dir, heldout_dir = shards_root / "part_a_acousticpro", shards_root / "heldout_eval"
    print(f"=== {mode}: Building Part A (scale={scale}, workers={workers}) -> {part_a_dir} ===", flush=True)
    part_a_man = build_pilar2_part_a_acousticpro(part_a_dir, seed=20260701, scale=scale, num_workers=workers)
    extra_dirs, shard_stats = [str(part_a_dir)], {"part_a_frames": int(part_a_man["total_frames"])}
    if is_07b:
        part_b_dir = shards_root / "part_b_studiosym"
        print(f"=== {mode}: Building Part B (scale={scale}, workers={workers}) -> {part_b_dir} ===", flush=True)
        part_b_man = build_pilar2_part_b_studiosym(part_b_dir, seed=20260702, scale=scale, num_workers=workers)
        extra_dirs.append(str(part_b_dir))
        shard_stats["part_b_frames"] = int(part_b_man["total_frames"])
    print(f"=== {mode}: Building Held-Out Eval (scale={scale}, workers={workers}) -> {heldout_dir} ===", flush=True)
    heldout_man = build_pilar2_heldout_eval(heldout_dir, seed=20260799, scale=scale, num_workers=workers)
    shard_stats["heldout_frames"] = int(heldout_man["total_frames"])

    manifest_p = bundle_dir / "shared" / "split_manifest.json"
    norm_p = shards_dir / "norm_stats.json" if (shards_dir / "norm_stats.json").exists() else (bundle_dir / "shared" / "norm_stats.json")
    active_work = Path(work_root) if work_root is not None else (Path(tempfile.gettempdir()) / f"fretcraft_{file_prefix}_work")
    shutil.rmtree(active_work, ignore_errors=True)
    active_work.mkdir(parents=True, exist_ok=True)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)] if n_gpus > 0 else ["cpu"]

    try:
        cfgs = build_pilar2_configs(mode, extra_train_shard_dirs=extra_dirs)
        if config_overrides:
            cfgs = [dataclasses.replace(c, **{k: v for k, v in config_overrides.items() if hasattr(c, k)}) for c in cfgs]
        if synthetic_dry_run:
            cfgs = [dataclasses.replace(c, synthetic_dry_run=True) for c in cfgs]

        all_summaries = run_parallel_t4x2(
            configs=cfgs, shards_dir=shards_dir, labels_dir=labels_dir, manifest_path=manifest_p,
            norm_stats_path=norm_p, out_root=active_work, force_parallel_subprocesses=force_parallel_subprocesses,
        )

        shards_index = json.loads((shards_dir / "shards_index.json").read_text(encoding="utf-8"))
        manifest_obj = json.loads(manifest_p.read_text(encoding="utf-8"))
        norm_obj = json.loads(norm_p.read_text(encoding="utf-8"))
        lbl_path = Path(labels_dir) / shards_index.get("labels_file", "labels_i16.bin")
        if not lbl_path.exists():
            lbl_path = shards_dir / shards_index.get("labels_file", "labels_i16.bin")
        labels_buf = np.frombuffer(lbl_path.read_bytes(), dtype="<i2").reshape(int(shards_index["total_student_frames"]), 5)
        priors_p2 = estimate_guitarset_train_priors(shards_index=shards_index, labels_array=labels_buf, split_manifest=manifest_obj, fold_id="fold_00", protocol="P2_LPO")
        p2_norm = norm_obj.get("P2_LPO", {}).get("fold_00", {}).get("windows", {}).get("hybrid_asym_vqt") or norm_obj.get("P1_LOPO", {}).get("fold_00", {}).get("windows", {}).get("hybrid_asym_vqt")
        norm_mean = np.asarray(p2_norm["mean"], dtype=np.float32)
        norm_std = np.maximum(np.asarray(p2_norm["std"], dtype=np.float32), 1e-6)

        run_rev = resolve_pilar2_run_rev()
        hf_base = resolve_pilar2_hf_base(variant, rev=run_rev)
        any_safe_stopped = any(bool(s.get("safe_stopped")) for s in all_summaries)
        ckpt_resolved: tuple[Path, Path | None] | None = None
        try:
            ckpt_resolved = _resolve_p2_checkpoint_for_eval(active_work, f"{hf_base}/p2_lpo_fold_00")
        except Exception as exc:
            if not any_safe_stopped:
                raise
            print(f"[SAFE-STOP] Skipping held-out eval ({type(exc).__name__}); preserving completed folds.", flush=True)

        if ckpt_resolved is None:
            heldout_res: dict[str, Any] = {
                "skipped_safe_stopped": True,
                "reason": "Session hit safe-stop before p2_lpo_fold_00 checkpoint was saved; resume next session.",
            }
            g4_passed: bool | None = None
        else:
            ckpt_file, aud_file = ckpt_resolved
            eval_model, _ = load_checkpoint_for_export(ckpt_file, aud_file, lookahead=lookahead)
            eval_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if is_07b:
                heldout_res = evaluate_heldout_multistem_songs(eval_model, heldout_dir, norm_mean, norm_std, priors_p2, lookahead=15, device=eval_dev)
                g4_passed = bool(heldout_res.get("gates", {}).get("all_g4_passed", False))
            else:
                heldout_res = evaluate_heldout_g4_acousticpro(eval_model, heldout_dir, norm_mean, norm_std, priors_p2, lookahead=2, device=eval_dev)
                g4_passed = bool(heldout_res.get("gates", {}).get("all_g4_passed", False))

        locked_cfg = {
            "track": "B", "window_name": "hybrid_asym_vqt", "window_len": 32, "lookahead": lookahead, "target_pos": 31 - lookahead,
            "pilar2_run_rev": run_rev, "hf_run_prefix_base": hf_base,
            "use_aux_chroma": True, "use_pilar2_loss": True, "mask_guitarset_aug_quality": True,
            "logit_adjust_tau": float(cfgs[0].logit_adjust_tau) if cfgs else 0.0,
            "sus_strict_weight": float(cfgs[0].sus_strict_weight) if cfgs else 1.0,
            "synth_loss_weight": 0.5, "pilar2_loss_weight": 0.65, "aux_chroma_weight": 0.25, "labels_sha256": lbl_sha,
            "pilar2_scale": scale, "pilar2_shards": shard_stats,
        }
        return _aggregate_pilar2_6fold_and_write(
            stage_name=mode, file_prefix=file_prefix, all_summaries=all_summaries, active_work=active_work,
            out_dir=Path(out_dir), bundle_dir=bundle_dir, hf_guard_info=hf_guard_info, locked_config=locked_cfg,
            wall_sec=float(time.monotonic() - t0), n_gpus=n_gpus, gpu_names=gpu_names, decoder_keys=dec_keys,
            extra_eval_filename=extra_eval_file, extra_eval_payload=heldout_res, g4_passed_flag=g4_passed,
            try_hf_wilcoxon=not (synthetic_dry_run or _env_bool("FRETCRAFT_PILAR2_SKIP_HF_UPLOAD", False)),
        )
    finally:
        shutil.rmtree(active_work, ignore_errors=True)
        shutil.rmtree(Path(tempfile.gettempdir()) / "fretcraft_work", ignore_errors=True)


def run_07a_pilar2_acousticpro_6fold(bundle_dir: Path, shards_dir: Path, labels_dir: Path, out_dir: Path, hf_guard_info: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return _run_07_training_stage(mode="07A_PILAR2_ACOUSTICPRO_6FOLD", bundle_dir=bundle_dir, shards_dir=shards_dir, labels_dir=labels_dir, out_dir=out_dir, hf_guard_info=hf_guard_info, **kwargs)


def run_07b_pilar2_studiosym_6fold(bundle_dir: Path, shards_dir: Path, labels_dir: Path, out_dir: Path, hf_guard_info: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    return _run_07_training_stage(mode="07B_PILAR2_STUDIOSYM_6FOLD", bundle_dir=bundle_dir, shards_dir=shards_dir, labels_dir=labels_dir, out_dir=out_dir, hf_guard_info=hf_guard_info, **kwargs)


def _benchmark_ort_cpu_latency(onnx_path: Path, n_iters: int = 48) -> dict[str, float]:
    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads, so.inter_op_num_threads = 1, 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    inp_name, dummy = sess.get_inputs()[0].name, np.zeros((1, 32, 144), dtype=np.float32)
    for _ in range(4):
        sess.run(None, {inp_name: dummy})
    lat = []
    for _ in range(max(8, int(n_iters))):
        t0 = time.perf_counter()
        sess.run(None, {inp_name: dummy})
        lat.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(lat, dtype=np.float64)
    p50, p95 = float(np.percentile(arr, 50)), float(np.percentile(arr, 95))
    return {"cpu_infer_p50_ms": round(p50, 3), "cpu_infer_p95_ms": round(p95, 3), "cpu_rtf_p50": round(p50 / HOP_MS, 4)}


def run_07c_export_pilar2_onnx_and_gates(
    bundle_dir: Path, shards_dir: Path, labels_dir: Path, out_dir: Path, hf_guard_info: dict[str, Any],
    work_root: Path | None = None, local_ckpt_sources: dict[str, Path] | None = None,
    upload_to_hf: bool | None = None, synthetic_dry_run: bool = False, batch_size: int = 256,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stage 07C (CPU-only, 0.0 GPU-hrs): Exports both v1.3 ONNX variants, checks G6 parity, uploads to `v1.3/*`."""
    import numpy as np
    import torch
    from train.data.shard_dataset import FretCraftShardDataset, NUM_CQT_BINS
    from train.eval.decoder_priors import estimate_guitarset_train_priors
    from train.export.export_onnx import (
        build_cdn_bundle_dir, convert_onnx_fp32_to_fp16_weights, evaluate_onnx_vs_pytorch_parity,
        export_fp32_onnx, load_checkpoint_for_export, quantize_onnx_matmul_only_int8,
        upload_cdn_bundle_to_hf, validate_v13_hf_target,
    )

    t0 = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    active_work = Path(work_root) if work_root is not None else (Path(tempfile.gettempdir()) / "fretcraft_07c_work")
    shutil.rmtree(active_work, ignore_errors=True)
    active_work.mkdir(parents=True, exist_ok=True)
    requested_upload = (not _env_bool("FRETCRAFT_PILAR2_SKIP_HF_UPLOAD", False)) if upload_to_hf is None else bool(upload_to_hf)
    do_upload = False if dry_run else requested_upload
    run_rev = resolve_pilar2_run_rev()
    cuda_avail = bool(torch.cuda.is_available())
    print(f"=== 07C_EXPORT_PILAR2_ONNX_AND_GATES (device=cpu | rev={run_rev} | dry_run={bool(dry_run)} | cuda_available={cuda_avail}) ===", flush=True)

    try:
        manifest_p, vocab_p = bundle_dir / "shared" / "split_manifest.json", bundle_dir / "shared" / "chord_vocab.json"
        norm_p = shards_dir / "norm_stats.json" if (shards_dir / "norm_stats.json").exists() else (bundle_dir / "shared" / "norm_stats.json")
        shards_index = json.loads((shards_dir / "shards_index.json").read_text(encoding="utf-8"))
        manifest_obj, norm_obj = json.loads(manifest_p.read_text(encoding="utf-8")), json.loads(norm_p.read_text(encoding="utf-8"))
        lbl_sha = _verify_locked_labels_sha256(labels_dir, shards_dir, synthetic_dry_run=synthetic_dry_run)

        lbl_path = Path(labels_dir) / shards_index.get("labels_file", "labels_i16.bin")
        if not lbl_path.exists():
            lbl_path = shards_dir / shards_index.get("labels_file", "labels_i16.bin")
        tot_f = int(shards_index["total_student_frames"])
        feat_buf = np.frombuffer((shards_dir / shards_index["student_files"]["hybrid_asym_vqt"]).read_bytes(), "<f2").reshape(tot_f, NUM_CQT_BINS).copy()
        lbl_buf = np.frombuffer(lbl_path.read_bytes(), "<i2").reshape(tot_f, 5).copy()
        feat_buf.setflags(write=False)
        lbl_buf.setflags(write=False)
        shared_buf = {"shards_index": shards_index, "labels_sha256": lbl_sha, "features": feat_buf, "labels": lbl_buf}
        priors_p2 = estimate_guitarset_train_priors(shards_index=shards_index, labels_array=lbl_buf, split_manifest=manifest_obj, fold_id="fold_00", protocol="P2_LPO")
        has_p3 = bool(manifest_obj.get("protocols", {}).get("P3_ZeroShot", {}).get("isolated_guitar_chords"))
        git_p = bundle_dir / "git_commit.txt"
        git_commit = git_p.read_text(encoding="utf-8").strip() if git_p.exists() else "unknown"

        ap_base = resolve_pilar2_hf_base("acousticpro", rev=run_rev)
        ss_base = resolve_pilar2_hf_base("studiosym", rev=run_rev)
        ap_src_pref = os.environ.get("FRETCRAFT_07C_ACOUSTICPRO_PREFIX", "").strip() or f"{ap_base}/p2_lpo_fold_00"
        ss_src_pref = os.environ.get("FRETCRAFT_07C_STUDIOSYM_PREFIX", "").strip() or f"{ss_base}/p2_lpo_fold_00"
        specs = [
            ("acousticpro", "v1.3-acousticpro", ap_src_pref, 2, False, "v1.3/acousticpro"),
            ("studiosym", "v1.3-studiosym", ss_src_pref, 15, True, "v1.3/studiosym"),
        ]
        max_bytes = int(PILAR2_GATE_THRESHOLDS["g6_max_artifact_bytes"])
        variants_out: dict[str, Any] = {}
        staged_uploads: list[tuple[str, str, str, Path]] = []
        for vkey, mvar, src_pref, la, is_sym, sub_repo in specs:
            validated_sub = validate_v13_hf_target(HF_PUBLIC_ONNX_REPO, sub_repo)
            p2_ds = FretCraftShardDataset(
                shards_dir=shards_dir, labels_dir=labels_dir, split_manifest=manifest_obj, norm_stats=norm_obj,
                window_name="hybrid_asym_vqt", protocol="P2_LPO", fold_id="fold_00", split="test", window_len=32,
                lookahead=la, include_synth=False, include_guitar_techs_masked=False, augment=False,
                preload_ram=True, synthetic_dry_run=synthetic_dry_run, shared_buffers=shared_buf,
            )
            p3_ds = (
                FretCraftShardDataset(
                    shards_dir=shards_dir, labels_dir=labels_dir, split_manifest=manifest_obj, norm_stats=norm_obj,
                    window_name="hybrid_asym_vqt", protocol="P3_ZeroShot", fold_id="p3", split="test", window_len=32,
                    lookahead=la, include_synth=False, include_guitar_techs_masked=False, augment=False, preload_ram=True,
                    synthetic_dry_run=synthetic_dry_run, norm_override=(p2_ds.norm_mean, p2_ds.norm_std), shared_buffers=shared_buf,
                )
                if has_p3 else None
            )
            p2_norm = norm_obj.get("P2_LPO", {}).get("fold_00", {}).get("windows", {}).get("hybrid_asym_vqt") or {"mean": p2_ds.norm_mean.tolist(), "std": p2_ds.norm_std.tolist()}
            v_dir = active_work / vkey
            ckpt_dir, onnx_dir, cdn_dir = v_dir / "ckpt", v_dir / "onnx", v_dir / "cdn"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            onnx_dir.mkdir(parents=True, exist_ok=True)

            if local_ckpt_sources and vkey in local_ckpt_sources:
                ckpt_f, aud_f = Path(local_ckpt_sources[vkey]) / "best_ckpt.safetensors", Path(local_ckpt_sources[vkey]) / "audit_report.json"
            else:
                from huggingface_hub import hf_hub_download

                tok = os.environ.get("HF_TOKEN", "").strip() or None
                ckpt_f = Path(hf_hub_download(repo_id=HF_CHECKPOINT_REPO, filename=f"{src_pref}/best_ckpt.safetensors", token=tok, local_dir=str(ckpt_dir)))
                aud_f = Path(hf_hub_download(repo_id=HF_CHECKPOINT_REPO, filename=f"{src_pref}/audit_report.json", token=tok, local_dir=str(ckpt_dir)))

            pt_model, temps = load_checkpoint_for_export(ckpt_f, aud_f if aud_f.exists() else None, lookahead=la)
            fp32_p = export_fp32_onnx(pt_model, onnx_dir / "fretnet-fp32.onnx", window_len=32, opset=17)
            fp16_p = convert_onnx_fp32_to_fp16_weights(fp32_p, onnx_dir / "fretnet-fp16.onnx")
            int8_p = quantize_onnx_matmul_only_int8(fp32_p, onnx_dir / "fretnet-int8.onnx")
            onnx_paths = {"fp32": fp32_p, "fp16": fp16_p, "int8": int8_p}

            parity = evaluate_onnx_vs_pytorch_parity(pt_model, onnx_paths, p2_ds, p3_ds, priors_p2, manifest_obj, batch_size=int(batch_size))
            cpu_bench = {vk: _benchmark_ort_cpu_latency(p, n_iters=16 if synthetic_dry_run else 48) for vk, p in onnx_paths.items()}
            pi8 = parity["parity_vs_pytorch"]["int8"]
            i8_size = _finite_float(pi8["onnx_audit"].get("size_mb"))
            i8_top1 = _finite_float(pi8["top1_agreement"].get("min_head_agreement"))
            i8_dmm_ok, i8_deg_ok, i8_div_ok = evaluate_g6_delta_majmin_gate(pi8.get("delta_majmin_pp"))
            i8_rtf = _finite_float(cpu_bench["int8"].get("cpu_rtf_p50"))
            g6: dict[str, bool] = {
                "int8_size_lt_2mb": bool(i8_size is not None and i8_size < PILAR2_GATE_THRESHOLDS["g6_int8_max_size_mb"]),
                "top1_agreement_ge_98_9pct": bool(i8_top1 is not None and i8_top1 >= PILAR2_GATE_THRESHOLDS["g6_min_top1_agreement"]),
                "delta_majmin_le_0_10pp": i8_dmm_ok,
                "max_degradation_le_0_10pp": i8_deg_ok,
                "abs_divergence_lt_1_00pp": i8_div_ok,
                "cpu_rtf_p50_lt_1_0": bool(i8_rtf is not None and i8_rtf < PILAR2_GATE_THRESHOLDS["g6_max_cpu_rtf_p50"]),
                "wasm_compatible": bool(pi8["onnx_audit"]["wasm_compatible"]) and len(pi8["onnx_audit"]["forbidden_int8_ops_present"]) == 0,
                "all_files_lt_25mib": all(p.stat().st_size < max_bytes for p in (*onnx_paths.values(), vocab_p) if p.exists()),
            }
            g6["all_g6_passed"] = all(g6.values())

            cdn_man = build_cdn_bundle_dir(
                cdn_dir=cdn_dir, track="B", repo_id=HF_PUBLIC_ONNX_REPO, source_ckpt_prefix=src_pref,
                onnx_paths=onnx_paths, chord_vocab_path=vocab_p, norm_stats_p2_hybrid_vqt=p2_norm,
                priors_p2=priors_p2, calibrated_temps=temps, parity_report=parity,
                benchmark_meta={"exported_at_stage": "07C_EXPORT_PILAR2_ONNX_AND_GATES", "git_commit": git_commit, "pilar2_run_rev": run_rev, "cpu_latency": cpu_bench, "g6_gates": g6},
                lookahead=la, window_len=32, offline_symmetric=is_sym, model_variant=mvar,
            )
            cdn_files_lt_25mib = all(f.stat().st_size < max_bytes for f in cdn_dir.rglob("*") if f.is_file())
            if not cdn_files_lt_25mib:
                g6["all_files_lt_25mib"] = False
                g6["all_g6_passed"] = False

            hf_rel: dict[str, Any] = {
                "uploaded": False,
                "status": "dry_run" if dry_run else ("skipped_upload_disabled" if not do_upload else "pending_g6_gate"),
                "repo_id": HF_PUBLIC_ONNX_REPO,
                "path_in_repo": validated_sub,
                "commit_sha": None,
            }
            staged_uploads.append((vkey, mvar, validated_sub, cdn_dir))
            variants_out[vkey] = {
                "model_variant": mvar, "lookahead": la, "offline_symmetric": is_sym, "source_ckpt_prefix": src_pref,
                "path_in_repo": validated_sub, "calibrated_temperatures": temps, "models": cdn_man["models"],
                "cpu_latency": cpu_bench, "parity": parity, "g6_gates": g6, "hf_release": hf_rel,
            }

        # Atomic all-variants G6 upload gate: never publish partial v1.3 release if either variant fails G6
        all_ok = all(v["g6_gates"]["all_g6_passed"] for v in variants_out.values())
        if (not dry_run) and do_upload:
            if all_ok:
                for vkey, mvar, validated_sub, cdn_dir in staged_uploads:
                    hf_rel = upload_cdn_bundle_to_hf(
                        cdn_dir,
                        HF_PUBLIC_ONNX_REPO,
                        f"Publish {mvar} ONNX under {validated_sub} (Stage 07C, {git_commit[:7]})",
                        path_in_repo=validated_sub,
                        forbid_root_overwrite=True,
                    )
                    hf_rel["uploaded"] = True
                    hf_rel["status"] = "uploaded"
                    variants_out[vkey]["hf_release"] = hf_rel
            else:
                for vkey, _, _, _ in staged_uploads:
                    variants_out[vkey]["hf_release"]["uploaded"] = False
                    variants_out[vkey]["hf_release"]["status"] = "blocked_g6_failed"

        report = {
            "schema_version": "1.3.0", "stage": "07C_EXPORT_PILAR2_ONNX_AND_GATES", "git_commit": git_commit,
            "pilar2_run_rev": run_rev,
            "hf_run_prefix_base": {"acousticpro": ap_base, "studiosym": ss_base},
            "dry_run": bool(dry_run),
            "hardware": {"device_used": "cpu", "cuda_available": cuda_avail, "gpu_hours_used": 0.0},
            "hf_guard": hf_guard_info, "labels_sha256": lbl_sha, "wall_sec_total": round(float(time.monotonic() - t0), 2),
            "v12_root_preserved": True, "all_g6_gates_passed": all_ok, "variants": variants_out,
        }
        (out_dir / "phase07c_pilar2_onnx_parity_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"stage": "07C_EXPORT_PILAR2_ONNX_AND_GATES", "wall_sec": report["wall_sec_total"], "all_g6_gates_passed": all_ok, "dry_run": bool(dry_run)}, indent=2), flush=True)
        return report
    finally:
        shutil.rmtree(active_work, ignore_errors=True)
        shutil.rmtree(Path(tempfile.gettempdir()) / "fretcraft_work", ignore_errors=True)


def dispatch_pilar2_mode(
    mode: str, bundle_dir: Path, out_dir: Path = Path("/kaggle/working"), shards_dir: Path | None = None,
    labels_dir: Path | None = None, skip_deps_install: bool = False, synthetic_dry_run: bool = False,
) -> dict[str, Any]:
    """Top-level router for Stage 07 Pilar 2 modes (`07A`, `07B`, `07C`)."""
    mode_u = mode.strip().upper()
    if mode_u not in PILAR2_MODES:
        raise ValueError(f"Unsupported Pilar 2 stage mode: {mode!r} (expected one of {PILAR2_MODES})")
    if mode_u == "07C_EXPORT_PILAR2_ONNX_AND_GATES":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if _env_bool("FRETCRAFT_PILAR2_SKIP_HF_UPLOAD", False):
        hf_guard_info: dict[str, Any] = {"blocked": False, "hf_secret_source": "skipped_dry_run", "hf_repo_id": HF_CHECKPOINT_REPO}
    else:
        hf_guard_info = require_hf_token_write_guard(HF_CHECKPOINT_REPO, out_dir)
        if mode_u == "07C_EXPORT_PILAR2_ONNX_AND_GATES":
            hf_guard_info["hf_public_onnx_repo_verified"] = not bool(require_hf_token_write_guard(HF_PUBLIC_ONNX_REPO, out_dir).get("blocked", True))
    if not skip_deps_install:
        ensure_fretcraft_core(bundle_dir, require_onnx=(mode_u == "07C_EXPORT_PILAR2_ONNX_AND_GATES"))
    resolved_shards = shards_dir or find_mounted_dir("shards_index.json", "student_hybrid_asym_vqt_fp16.bin")
    resolved_labels = labels_dir or find_labels_dir()
    kwargs = {"bundle_dir": bundle_dir, "shards_dir": resolved_shards, "labels_dir": resolved_labels, "out_dir": out_dir, "hf_guard_info": hf_guard_info, "synthetic_dry_run": synthetic_dry_run}
    if mode_u == "07A_PILAR2_ACOUSTICPRO_6FOLD":
        return run_07a_pilar2_acousticpro_6fold(**kwargs)
    if mode_u == "07B_PILAR2_STUDIOSYM_6FOLD":
        return run_07b_pilar2_studiosym_6fold(**kwargs)
    return run_07c_export_pilar2_onnx_and_gates(**kwargs)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="FretCraft Stage 07 Pilar 2 Kaggle Dispatcher")
    parser.add_argument("--mode", type=str, required=True)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--shards-dir", type=Path, default=None)
    parser.add_argument("--labels-dir", type=Path, default=None)
    parser.add_argument("--skip-deps-install", action="store_true")
    parser.add_argument("--synthetic-dry-run", action="store_true")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.bundle_dir))
    dispatch_pilar2_mode(args.mode, args.bundle_dir, args.out_dir, args.shards_dir, args.labels_dir, args.skip_deps_install, args.synthetic_dry_run)


if __name__ == "__main__":
    main()
