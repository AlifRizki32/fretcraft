"""Resumable FretCraft Trainer with HF Private Auto-Backup, 675-min Safe-Stop, & Parallel T4x2 (Tahap 03/04).

Features:
- Dual-track governance: Track B (`MIT`/`Apache-2.0`, cleanroom hard labels) vs Track A (`CC BY-NC-SA 4.0`,
  continuous-time cross-grid KD).
- AMP FP16 on CUDA (`torch.amp`), clean FP32 fallback on CPU local dry-run.
- Checkpoint & state persistence via `safetensors` (`best_ckpt.safetensors`, `last_ckpt.safetensors`,
  `fretcraft_pipeline_state.json`, `metrics.jsonl`) + automatic upload/resume to HF Private
  (`Jamaludinnnnm/fretcraft-checkpoints`).
- Clean 675-minute safe-stop before Kaggle's 12-hour session cap.
- Independent 2-GPU `T4x2` parallel runner (`cuda:0` + `cuda:1`) with sequential fallback on 1 GPU / CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file as safetensors_load_file
from safetensors.torch import save_file as safetensors_save_file
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.eval.audit_gate import (  # noqa: E402
    QUALITY_NAMES_12,
    evaluate_p1_lopo,
    evaluate_track,
    frames_to_harte_intervals,
    parse_harte_label,
    state_bass_to_harte,
)
from train.data.shard_dataset import (  # noqa: E402
    IGNORE_INDEX,
    NO_CHORD_STATE,
    FretCraftShardDataset,
    augment_and_normalize_batch_gpu,
    fast_batch_collate,
    slice_causal_window,
)
from train.distill.kd_loss import FretCraftMultiTaskLoss, kd_lambda_schedule  # noqa: E402
from train.distill.pilar2_loss import Pilar2AcousticProLoss  # noqa: E402
from train.eval.decoder_priors import build_hsmm_from_priors, estimate_guitarset_train_priors  # noqa: E402
from train.models.fretcraft_net import (  # noqa: E402
    FretCraftNetTiny,
    calibrate_temperatures,
    combine_factored_log_probs_133,
    count_parameters,
    evaluate_head_eces,
)


@dataclass
class TrainConfig:
    """Configuration for one FretCraft training & evaluation run."""

    run_id: str = "track_b_asym_w32_la2_fold00"
    track: str = "B"
    window_name: str = "asym_dual_hann"
    window_len: int = 32
    lookahead: int = 2
    protocol: str = "P1_LOPO"
    fold_id: str = "fold_00"
    epochs: int = 30
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    synth_loss_weight: float = 1.0
    include_synth: bool = True
    include_guitar_techs_masked: bool = True
    kd_lambda_start: float = 0.8
    kd_lambda_end: float = 0.2
    kd_temperature: float = 2.0
    kd_on_unlabeled: bool = False
    augment_train: bool = True
    preload_ram: bool = True
    frame_stride: int = 1
    safe_stop_minutes: float = 675.0
    hf_repo_id: str = "Jamaludinnnnm/fretcraft-checkpoints"
    hf_run_prefix: str | None = None
    enable_hf_backup: bool = False
    warmup_epochs: int = 3
    early_stopping_patience: int = 7
    gpu_augment: bool = False
    random_stride_phase: bool = False
    eval_batch_size: int = 512
    run_final_full_eval: bool = False
    keep_local_weights: bool = True
    synthetic_dry_run: bool = False
    num_workers: int = 0
    max_steps_per_epoch: int | None = None
    live_lags: tuple[int, ...] = (1, 2, 4)
    quality_class_weights: dict[str, float] | None = None
    teacher_logits_cache_path: str | None = None
    kd_schedule: str = "cosine"
    seed: int = 42
    # Pilar 2 (`v1.3-AcousticPro` & `v1.3-StudioSym`) optional upgrades (all off by default)
    use_aux_chroma: bool = False
    use_pilar2_loss: bool = False
    logit_adjust_tau: float = 0.0
    sus_strict_weight: float = 1.0
    mask_guitarset_aug_quality: bool = False
    extra_train_shard_dirs: tuple[str, ...] = ()
    pilar2_loss_weight: float = 0.65
    aux_chroma_weight: float = 0.25

    def __post_init__(self) -> None:
        self.live_lags = tuple(int(x) for x in self.live_lags)
        self.extra_train_shard_dirs = tuple(str(x) for x in (self.extra_train_shard_dirs or ()))


def save_checkpoint_safetensors(
    model: FretCraftNetTiny,
    state_meta: dict[str, Any],
    out_dir: Path,
    ckpt_name: str = "best_ckpt.safetensors",
    optimizer: torch.optim.Optimizer | None = None,
) -> Path:
    """Saves model weights in `.safetensors` and pipeline metadata in `fretcraft_pipeline_state.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / ckpt_name
    tensors = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    safetensors_save_file(tensors, str(ckpt_path))
    if optimizer is not None:
        torch.save(optimizer.state_dict(), str(out_dir / "optimizer_state.pt"))
    state_path = out_dir / "fretcraft_pipeline_state.json"
    state_path.write_text(json.dumps(state_meta, indent=2) + "\n", encoding="utf-8")
    return ckpt_path


def load_checkpoint_safetensors(model: FretCraftNetTiny, ckpt_path: Path, map_location: str = "cpu") -> None:
    """Restores exact `FretCraftNetTiny` weights from `.safetensors`."""
    state = safetensors_load_file(str(ckpt_path), device=map_location)
    model.load_state_dict(state, strict=True)


def backup_state_to_hf_private(
    work_dir: Path,
    hf_repo_id: str,
    run_prefix: str,
    max_retries: int = 6,
    backoff_base: float = 1.2,
) -> dict[str, Any]:
    """Uploads state, safetensors checkpoint, and metrics to HF Private with staggered multi-GPU retry (`HF_TOKEN` never logged)."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        return {"uploaded": False, "reason": "HF_TOKEN not set"}
    from huggingface_hub import HfApi

    allow = [
        fn
        for fn in (
            "fretcraft_pipeline_state.json",
            "best_ckpt.safetensors",
            "last_ckpt.safetensors",
            "metrics.jsonl",
            "audit_report.json",
        )
        if (work_dir / fn).exists()
    ]
    if not allow:
        return {"uploaded": False, "reason": "no checkpoint/state files found"}

    # Stagger concurrent cuda:0 & cuda:1 workers pushing to the same HF repo to avoid HTTP 412 race
    stagger = (hashlib.md5(run_prefix.encode("utf-8")).digest()[0] / 255.0) * min(backoff_base, 1.5)
    if stagger > 0.0:
        time.sleep(stagger)

    api = HfApi(token=token)
    last_err = ""
    for attempt in range(1, max(1, int(max_retries)) + 1):
        try:
            api.upload_folder(
                folder_path=str(work_dir),
                path_in_repo=run_prefix,
                repo_id=hf_repo_id,
                repo_type="model",
                allow_patterns=allow,
                commit_message=f"Sync {run_prefix} ({len(allow)} files)",
            )
            return {
                "uploaded": True,
                "repo_id": hf_repo_id,
                "prefix": run_prefix,
                "files": allow,
                "attempts": attempt,
            }
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {str(exc)[:160]}"
            if attempt < max_retries:
                delay = backoff_base * (1.8 ** (attempt - 1)) + random.uniform(0.05, max(0.2, backoff_base * 0.5))
                time.sleep(delay)
    print(f"[WARN] HF backup failed after {max_retries} attempts for {run_prefix}: {last_err}", flush=True)
    return {"uploaded": False, "reason": last_err, "attempts": max_retries}


def restore_state_from_hf_private(work_dir: Path, hf_repo_id: str, run_prefix: str) -> dict[str, Any]:
    """Restores checkpoint & pipeline state from HF Private if local files are absent."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token or (work_dir / "fretcraft_pipeline_state.json").exists():
        return {"restored": False, "reason": "local_present_or_no_token"}
    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi(token=token)
        repo_files = set(api.list_repo_files(repo_id=hf_repo_id, repo_type="model"))
        if f"{run_prefix}/fretcraft_pipeline_state.json" not in repo_files:
            return {"restored": False, "reason": "not_found_on_hf"}
        work_dir.mkdir(parents=True, exist_ok=True)
        restored: list[str] = []
        for fn in (
            "fretcraft_pipeline_state.json",
            "last_ckpt.safetensors",
            "best_ckpt.safetensors",
            "metrics.jsonl",
        ):
            rpath = f"{run_prefix}/{fn}"
            if rpath in repo_files:
                local_dl = hf_hub_download(
                    repo_id=hf_repo_id,
                    filename=rpath,
                    repo_type="model",
                    token=token,
                    local_dir=str(work_dir / "_hf_dl"),
                )
                target = work_dir / fn
                target.write_bytes(Path(local_dl).read_bytes())
                restored.append(fn)
        return {"restored": bool(restored), "files": restored}
    except Exception as exc:
        return {"restored": False, "reason": type(exc).__name__}


def try_restore_completed_fold_from_hf(
    work_dir: Path,
    out_dir: Path,
    hf_repo_id: str,
    run_prefix: str,
) -> dict[str, Any] | None:
    """Returns pre-existing completed `audit_report.json` from HF Private so finished folds skip re-training."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        return None
    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi(token=token)
        repo_files = set(api.list_repo_files(repo_id=hf_repo_id, repo_type="model"))
        rep_key = f"{run_prefix}/audit_report.json"
        if rep_key not in repo_files:
            return None
        dl_dir = work_dir / "_hf_done"
        dl_dir.mkdir(parents=True, exist_ok=True)
        rep_p = hf_hub_download(repo_id=hf_repo_id, filename=rep_key, repo_type="model", token=token, local_dir=str(dl_dir))
        rep = json.loads(Path(rep_p).read_text(encoding="utf-8"))
        if not rep.get("run_completed", False) or not rep.get("p3_chord_label_fixed", False):
            return None
        fe = rep.get("final_full_eval", {})
        if not fe or "per_track_scores" not in fe:
            return None
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "audit_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        met_key = f"{run_prefix}/metrics.jsonl"
        if met_key in repo_files:
            met_p = hf_hub_download(repo_id=hf_repo_id, filename=met_key, repo_type="model", token=token, local_dir=str(dl_dir))
            (out_dir / "metrics.jsonl").write_text(Path(met_p).read_text(encoding="utf-8"), encoding="utf-8")
        print(f"[{rep.get('run_id', run_prefix)}] Restored COMPLETED run from HF Private ({run_prefix}), skipping re-train.", flush=True)
        return rep
    except Exception:
        return None


def compute_quality_confusion_summary(cm_counts: np.ndarray) -> dict[str, Any]:
    """Computes row-normalized 12x12 quality confusion matrix and per-class precision/recall/F1."""
    cm = np.asarray(cm_counts, dtype=np.int64)
    if cm.shape != (12, 12):
        raise ValueError(f"Expected (12, 12) confusion matrix, got {cm.shape}")
    row_sums = cm.sum(axis=1, keepdims=True)
    col_sums = cm.sum(axis=0)
    total = int(cm.sum())
    row_norm = np.where(row_sums > 0, cm.astype(np.float64) / np.maximum(row_sums, 1), 0.0)

    per_class: dict[str, dict[str, float | int]] = {}
    f1s: list[float] = []
    weights: list[int] = []
    for idx, name in enumerate(QUALITY_NAMES_12):
        tp = int(cm[idx, idx])
        supp = int(row_sums[idx, 0])
        pred_tot = int(col_sums[idx])
        prec = float(tp / pred_tot) if pred_tot > 0 else 0.0
        rec = float(tp / supp) if supp > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        per_class[name] = {
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "support_frames": supp,
            "pred_frames": pred_tot,
        }
        if supp > 0:
            f1s.append(f1)
            weights.append(supp)

    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    weighted_f1 = float(np.average(f1s, weights=weights)) if weights else 0.0
    overall_acc = float(np.trace(cm) / total) if total > 0 else 0.0
    return {
        "labels": list(QUALITY_NAMES_12),
        "total_frames": total,
        "overall_frame_acc": round(overall_acc, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "raw_counts": cm.tolist(),
        "row_normalized": [[round(float(v), 6) for v in row] for row in row_norm],
        "per_class": per_class,
    }


def _labels_to_ref_harte_intervals(
    clip_labels: np.ndarray,
    hop_size: int = 1024,
    sr: int = 22_050,
) -> tuple[np.ndarray, list[str]]:
    """Builds `(N, 2)` reference intervals & Harte labels directly from `(T, 5)` label rows (preserving `X`)."""
    t_len = int(clip_labels.shape[0])
    frame_sec = hop_size / float(sr)
    per_frame: list[str] = []
    for i in range(t_len):
        st = int(clip_labels[i, 3])
        bass = int(clip_labels[i, 2])
        if st == IGNORE_INDEX or st < 0 or st > NO_CHORD_STATE:
            per_frame.append("X")
        elif st == NO_CHORD_STATE:
            per_frame.append("N")
        else:
            per_frame.append(state_bass_to_harte(st, None if bass == IGNORE_INDEX else bass))

    ivs: list[list[float]] = []
    lbls: list[str] = []
    s0 = 0
    cur = per_frame[0]
    for i in range(1, t_len):
        if per_frame[i] != cur:
            ivs.append([s0 * frame_sec, i * frame_sec])
            lbls.append(cur)
            s0 = i
            cur = per_frame[i]
    ivs.append([s0 * frame_sec, t_len * frame_sec])
    lbls.append(cur)
    return np.array(ivs, dtype=np.float64), lbls


@torch.no_grad()
def evaluate_split_with_audit_gate(
    model: FretCraftNetTiny,
    dataset: FretCraftShardDataset,
    hsmm: Any | None,
    device: torch.device,
    batch_size: int = 256,
    criterion: FretCraftMultiTaskLoss | Pilar2AcousticProLoss | None = None,
) -> dict[str, Any]:
    """Runs causal/symmetric sliding-window inference on validation/test clips and scores via locked `audit_gate.py`."""
    model.eval()
    prev_crit_training = bool(criterion.training) if criterion is not None else False
    if criterion is not None:
        criterion.eval()
    by_style: dict[str, list[dict[str, float]]] = {"comp": [], "solo": []}
    raw_by_style: dict[str, list[dict[str, float]]] = {"comp": [], "solo": []}

    all_root_logits: list[torch.Tensor] = []
    all_qual_logits: list[torch.Tensor] = []
    all_bass_logits: list[torch.Tensor] = []
    all_bnd_logits: list[torch.Tensor] = []
    all_targets: dict[str, list[torch.Tensor]] = {"root": [], "quality": [], "bass": [], "boundary": []}
    val_losses: list[float] = []

    for rec in dataset.clips:
        off = int(rec["student_frame_offset"])
        n_fr = int(rec["student_num_frames"])
        if n_fr <= 0:
            continue
        clip_feat = np.asarray(dataset.features[off : off + n_fr], dtype=np.float32)
        clip_lbl = np.asarray(dataset.labels[off : off + n_fr], dtype=np.int64)

        windows = np.stack(
            [slice_causal_window(clip_feat, f_i, dataset.window_len, dataset.lookahead) for f_i in range(n_fr)],
            axis=0,
        )
        windows = ((windows - dataset.norm_mean) / dataset.norm_std).astype(np.float32)

        r_chunks, q_chunks, b_chunks, d_chunks = [], [], [], []
        for s0 in range(0, n_fr, batch_size):
            xb = torch.from_numpy(windows[s0 : s0 + batch_size]).to(device)
            out = model(xb, lookahead=dataset.lookahead, apply_temperature=False)
            r_chunks.append(out["root_logits"].cpu())
            q_chunks.append(out["quality_logits"].cpu())
            b_chunks.append(out["bass_logits"].cpu())
            d_chunks.append(out["boundary_logits"].cpu())

        r_log = torch.cat(r_chunks, dim=0)
        q_log = torch.cat(q_chunks, dim=0)
        b_log = torch.cat(b_chunks, dim=0)
        d_log = torch.cat(d_chunks, dim=0)

        t_root = torch.from_numpy(clip_lbl[:, 0]).long()
        t_qual = torch.from_numpy(clip_lbl[:, 1]).long()
        t_bass = torch.from_numpy(clip_lbl[:, 2]).long()
        t_bnd = torch.from_numpy(clip_lbl[:, 4].astype(np.float32))

        if criterion is not None:
            ld = criterion(
                {
                    "root_logits": r_log,
                    "quality_logits": q_log,
                    "bass_logits": b_log,
                    "boundary_logits": d_log,
                },
                {
                    "root": t_root,
                    "quality": t_qual,
                    "bass": t_bass,
                    "boundary": torch.clamp(t_bnd, min=0.0),
                    "boundary_valid": (t_root != IGNORE_INDEX).float(),
                    "sample_weight": torch.ones_like(t_bnd),
                    "teacher_root_probs": torch.full((n_fr, 13), 1.0 / 13.0),
                    "teacher_qual_probs": torch.full((n_fr, 12), 1.0 / 12.0),
                    "has_teacher": torch.zeros(n_fr, dtype=torch.float32),
                },
                lambda_kd=0.0,
            )
            val_losses.append(float(ld["loss"].item()))

        all_root_logits.append(r_log)
        all_qual_logits.append(q_log)
        all_bass_logits.append(b_log)
        all_bnd_logits.append(d_log)
        all_targets["root"].append(t_root)
        all_targets["quality"].append(t_qual)
        all_targets["bass"].append(t_bass)
        all_targets["boundary"].append(t_bnd)

        log_133 = combine_factored_log_probs_133(r_log, q_log).numpy().astype(np.float32)
        log_bass = F.log_softmax(b_log, dim=-1).numpy().astype(np.float32)

        argmax_basses = np.argmax(log_bass, axis=-1).tolist()
        raw_states = np.argmax(log_133, axis=-1).tolist()
        raw_basses = [
            12 if int(st) == NO_CHORD_STATE else int(b)
            for st, b in zip(raw_states, argmax_basses)
        ]
        if hsmm is not None:
            dec = hsmm.decode(log_133, log_bass)
            hsmm_states = dec["frame_states"]
            hsmm_basses = list(argmax_basses)
            for seg in dec["segments"]:
                s_start = int(seg["start_frame"])
                s_dur = int(seg["duration"])
                seg_st = int(seg["state"])
                seg_b = 12 if (seg_st == NO_CHORD_STATE or seg.get("bass") is None) else int(seg["bass"])
                for fi in range(s_start, min(s_start + s_dur, len(hsmm_basses))):
                    hsmm_basses[fi] = seg_b
            hsmm_basses = [
                12 if int(st) == NO_CHORD_STATE else int(b)
                for st, b in zip(hsmm_states, hsmm_basses)
            ]
        else:
            hsmm_states = raw_states
            hsmm_basses = list(raw_basses)

        ref_iv, ref_lbl = _labels_to_ref_harte_intervals(clip_lbl)
        tot_dur = float(ref_iv.max())
        style = rec.get("style", "comp")
        bkt = "solo" if style == "solo" else "comp"

        raw_iv, raw_lbl = frames_to_harte_intervals(raw_states, raw_basses, total_duration_sec=tot_dur)
        dec_iv, dec_lbl = frames_to_harte_intervals(hsmm_states, hsmm_basses, total_duration_sec=tot_dur)

        raw_by_style[bkt].append(dict(evaluate_track(ref_iv, ref_lbl, raw_iv, raw_lbl)))
        by_style[bkt].append(dict(evaluate_track(ref_iv, ref_lbl, dec_iv, dec_lbl)))

    eval_res = evaluate_p1_lopo(
        {dataset.fold_id: by_style},
        raw_argmax_fold_scores={dataset.fold_id: raw_by_style},
    )
    val_logits = {
        "root_logits": torch.cat(all_root_logits, dim=0),
        "quality_logits": torch.cat(all_qual_logits, dim=0),
        "bass_logits": torch.cat(all_bass_logits, dim=0),
        "boundary_logits": torch.cat(all_bnd_logits, dim=0),
    }
    val_targets = {k: torch.cat(v, dim=0) for k, v in all_targets.items()}
    if criterion is not None and prev_crit_training:
        criterion.train()
    return {
        "eval_p1": eval_res,
        "val_loss": float(np.mean(val_losses)) if val_losses else 0.0,
        "comp_majmin": float(eval_res["summary"]["comp"]["mean"]["majmin"]),
        "all_majmin": float(eval_res["summary"]["all"]["mean"]["majmin"]),
        "val_logits": val_logits,
        "val_targets": val_targets,
    }


def decode_live_viterbi_clip(
    log_133: np.ndarray,
    log_bass: np.ndarray,
    bnd_prob: np.ndarray,
    lag: int = 2,
    self_transition_max: float = 0.97,
) -> tuple[list[int], list[int]]:
    """Runs streaming Rust `LiveDecoder(lag=lag)` over a full clip and returns committed frame arrays."""
    import fretcraft_core

    dec = fretcraft_core.LiveDecoder(lag=int(lag), self_transition_min=0.20, self_transition_max=float(self_transition_max))
    n_fr = int(log_133.shape[0])
    out_states = [NO_CHORD_STATE] * n_fr
    out_basses = [12] * n_fr
    for t in range(n_fr):
        res = dec.step(
            np.ascontiguousarray(log_133[t], dtype=np.float32),
            np.ascontiguousarray(log_bass[t], dtype=np.float32),
            float(bnd_prob[t]),
        )
        comm = res.get("committed")
        if comm is not None:
            fi = int(comm["frame_index"])
            st = int(comm["state"])
            bs = 12 if (st == NO_CHORD_STATE or comm.get("bass") is None) else int(comm["bass"])
            out_states[fi] = st
            out_basses[fi] = bs
    for comm in dec.flush():
        fi = int(comm["frame_index"])
        st = int(comm["state"])
        bs = 12 if (st == NO_CHORD_STATE or comm.get("bass") is None) else int(comm["bass"])
        out_states[fi] = st
        out_basses[fi] = bs
    return out_states, out_basses


def _update_quality_cm(cm: np.ndarray, gt_states: np.ndarray, pred_states: list[int]) -> None:
    """Accumulates `(12, 12)` quality confusion counts across valid `0..132` frames."""
    for gt_raw, pr_raw in zip(gt_states, pred_states):
        gt_s = int(gt_raw)
        if gt_s == IGNORE_INDEX or gt_s < 0 or gt_s > NO_CHORD_STATE:
            continue
        pr_s = int(pr_raw)
        if pr_s < 0 or pr_s > NO_CHORD_STATE:
            continue
        gt_q = 11 if gt_s == NO_CHORD_STATE else (gt_s % 11)
        pr_q = 11 if pr_s == NO_CHORD_STATE else (pr_s % 11)
        cm[gt_q, pr_q] += 1


@torch.no_grad()
def evaluate_split_full_decoders(
    model: FretCraftNetTiny,
    dataset: FretCraftShardDataset,
    hsmm: Any | None,
    device: torch.device,
    live_lags: tuple[int, ...] = (1, 2, 4),
    live_self_max: float = 0.97,
    batch_size: int = 512,
    apply_temperature: bool = True,
    is_p3: bool = False,
    split_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluates Mode A (Raw Argmax), Live Viterbi (`L_v=1,2,4`), and Mode B (HSMM) in a single GPU pass."""
    from train.eval.audit_gate import aggregate_track_scores

    model.eval()
    mode_keys = ["mode_a_raw"] + [f"live_lv{int(lv)}" for lv in live_lags] + (["mode_b_hsmm"] if hsmm is not None else [])
    if is_p3:
        p3_scores: dict[str, list[dict[str, float]]] = {mk: [] for mk in mode_keys}
    else:
        style_scores: dict[str, dict[str, list[dict[str, float]]]] = {
            mk: {"comp": [], "solo": []} for mk in mode_keys
        }
    cm_raw_comp = np.zeros((12, 12), dtype=np.int64)
    cm_raw_all = np.zeros((12, 12), dtype=np.int64)
    cm_hsmm_comp = np.zeros((12, 12), dtype=np.int64)
    cm_hsmm_all = np.zeros((12, 12), dtype=np.int64)

    all_root_logits: list[torch.Tensor] = []
    all_qual_logits: list[torch.Tensor] = []
    all_bass_logits: list[torch.Tensor] = []
    all_bnd_logits: list[torch.Tensor] = []
    all_targets: dict[str, list[torch.Tensor]] = {"root": [], "quality": [], "bass": [], "boundary": []}
    manifest_clips = (split_manifest or {}).get("clips", {})

    for rec in dataset.clips:
        off = int(rec["student_frame_offset"])
        n_fr = int(rec["student_num_frames"])
        if n_fr <= 0:
            continue
        clip_feat = np.asarray(dataset.features[off : off + n_fr], dtype=np.float32)
        clip_lbl = np.asarray(dataset.labels[off : off + n_fr], dtype=np.int64)

        windows = np.stack(
            [slice_causal_window(clip_feat, f_i, dataset.window_len, dataset.lookahead) for f_i in range(n_fr)],
            axis=0,
        )
        windows = ((windows - dataset.norm_mean) / dataset.norm_std).astype(np.float32)

        r_raw_c, q_raw_c, b_raw_c, d_raw_c = [], [], [], []
        r_cal_c, q_cal_c, b_cal_c, d_cal_c = [], [], [], []
        for s0 in range(0, n_fr, batch_size):
            xb = torch.from_numpy(windows[s0 : s0 + batch_size]).to(device)
            out_raw = model(xb, lookahead=dataset.lookahead, apply_temperature=False)
            r_raw_c.append(out_raw["root_logits"].cpu())
            q_raw_c.append(out_raw["quality_logits"].cpu())
            b_raw_c.append(out_raw["bass_logits"].cpu())
            d_raw_c.append(out_raw["boundary_logits"].cpu())
            if apply_temperature:
                out_cal = model(xb, lookahead=dataset.lookahead, apply_temperature=True)
                r_cal_c.append(out_cal["root_logits"].cpu())
                q_cal_c.append(out_cal["quality_logits"].cpu())
                b_cal_c.append(out_cal["bass_logits"].cpu())
                d_cal_c.append(out_cal["boundary_logits"].cpu())

        r_raw = torch.cat(r_raw_c, dim=0)
        q_raw = torch.cat(q_raw_c, dim=0)
        b_raw = torch.cat(b_raw_c, dim=0)
        d_raw = torch.cat(d_raw_c, dim=0)
        all_root_logits.append(r_raw)
        all_qual_logits.append(q_raw)
        all_bass_logits.append(b_raw)
        all_bnd_logits.append(d_raw)

        r_use = torch.cat(r_cal_c, dim=0) if apply_temperature else r_raw
        q_use = torch.cat(q_cal_c, dim=0) if apply_temperature else q_raw
        b_use = torch.cat(b_cal_c, dim=0) if apply_temperature else b_raw
        d_use = torch.cat(d_cal_c, dim=0) if apply_temperature else d_raw

        log_133 = combine_factored_log_probs_133(r_use, q_use).numpy().astype(np.float32)
        log_bass = F.log_softmax(b_use, dim=-1).numpy().astype(np.float32)
        bnd_prob = torch.sigmoid(d_use).numpy().astype(np.float32)

        psid = rec.get("parent_source_id", rec["source_id"])
        raw_p3_chord = None
        if is_p3:
            raw_p3_chord = manifest_clips.get(psid, {}).get("chord_label") or rec.get("chord_label")

        if is_p3 and raw_p3_chord:
            parsed = parse_harte_label(str(raw_p3_chord))
            tot_dur = float(n_fr) * 1024.0 / 22_050.0
            ref_iv = np.array([[0.0, tot_dur]], dtype=np.float64)
            ref_lbl = [str(parsed["raw_harte"])]
            gt_states = np.full(n_fr, int(parsed["state_133"]), dtype=np.int64)
            all_targets["root"].append(torch.full((n_fr,), int(parsed["root_idx"]), dtype=torch.long))
            all_targets["quality"].append(torch.full((n_fr,), int(parsed["quality_idx"]), dtype=torch.long))
            all_targets["bass"].append(torch.full((n_fr,), int(parsed["bass_idx"]), dtype=torch.long))
            bnd_arr = np.zeros(n_fr, dtype=np.float32)
            if not parsed["is_masked"]:
                bnd_arr[0] = 1.0
            all_targets["boundary"].append(torch.from_numpy(bnd_arr))
        else:
            ref_iv, ref_lbl = _labels_to_ref_harte_intervals(clip_lbl)
            tot_dur = float(ref_iv.max())
            gt_states = clip_lbl[:, 3]
            all_targets["root"].append(torch.from_numpy(clip_lbl[:, 0]).long())
            all_targets["quality"].append(torch.from_numpy(clip_lbl[:, 1]).long())
            all_targets["bass"].append(torch.from_numpy(clip_lbl[:, 2]).long())
            all_targets["boundary"].append(torch.from_numpy(clip_lbl[:, 4].astype(np.float32)))

        bkt = "solo" if rec.get("style", "comp") == "solo" else "comp"

        argmax_basses = np.argmax(log_bass, axis=-1).tolist()
        raw_states = np.argmax(log_133, axis=-1).tolist()
        raw_basses = [12 if int(st) == NO_CHORD_STATE else int(b) for st, b in zip(raw_states, argmax_basses)]
        raw_iv, raw_lbl = frames_to_harte_intervals(raw_states, raw_basses, total_duration_sec=tot_dur)
        raw_sc = dict(evaluate_track(ref_iv, ref_lbl, raw_iv, raw_lbl))
        raw_sc["source_id"] = str(rec["source_id"])
        _update_quality_cm(cm_raw_all, gt_states, raw_states)
        if not is_p3 and bkt == "comp":
            _update_quality_cm(cm_raw_comp, gt_states, raw_states)
        if is_p3:
            p3_scores["mode_a_raw"].append(raw_sc)
        else:
            style_scores["mode_a_raw"][bkt].append(raw_sc)

        for lv in live_lags:
            lv_states, lv_basses = decode_live_viterbi_clip(
                log_133, log_bass, bnd_prob, lag=int(lv), self_transition_max=live_self_max
            )
            lv_iv, lv_lbl = frames_to_harte_intervals(lv_states, lv_basses, total_duration_sec=tot_dur)
            lv_sc = dict(evaluate_track(ref_iv, ref_lbl, lv_iv, lv_lbl))
            lv_sc["source_id"] = str(rec["source_id"])
            if is_p3:
                p3_scores[f"live_lv{int(lv)}"].append(lv_sc)
            else:
                style_scores[f"live_lv{int(lv)}"][bkt].append(lv_sc)

        if hsmm is not None:
            dec = hsmm.decode(log_133, log_bass)
            hsmm_states = dec["frame_states"]
            hsmm_basses = list(argmax_basses)
            for seg in dec["segments"]:
                s_start = int(seg["start_frame"])
                s_dur = int(seg["duration"])
                seg_st = int(seg["state"])
                seg_b = 12 if (seg_st == NO_CHORD_STATE or seg.get("bass") is None) else int(seg["bass"])
                for fi in range(s_start, min(s_start + s_dur, len(hsmm_basses))):
                    hsmm_basses[fi] = seg_b
            hsmm_basses = [12 if int(st) == NO_CHORD_STATE else int(b) for st, b in zip(hsmm_states, hsmm_basses)]
            dec_iv, dec_lbl = frames_to_harte_intervals(hsmm_states, hsmm_basses, total_duration_sec=tot_dur)
            dec_sc = dict(evaluate_track(ref_iv, ref_lbl, dec_iv, dec_lbl))
            dec_sc["source_id"] = str(rec["source_id"])
            _update_quality_cm(cm_hsmm_all, gt_states, hsmm_states)
            if not is_p3 and bkt == "comp":
                _update_quality_cm(cm_hsmm_comp, gt_states, hsmm_states)
            if is_p3:
                p3_scores["mode_b_hsmm"].append(dec_sc)
            else:
                style_scores["mode_b_hsmm"][bkt].append(dec_sc)

    logits_raw = {
        "root_logits": torch.cat(all_root_logits, dim=0),
        "quality_logits": torch.cat(all_qual_logits, dim=0),
        "bass_logits": torch.cat(all_bass_logits, dim=0),
        "boundary_logits": torch.cat(all_bnd_logits, dim=0),
    }
    targets_all = {k: torch.cat(v, dim=0) for k, v in all_targets.items()}

    decoders_out: dict[str, Any] = {}
    if is_p3:
        raw_agg = aggregate_track_scores(p3_scores["mode_a_raw"])
        raw_spur = max(float(raw_agg["spurious_changes_per_min"]), 1e-9)
        for mk in mode_keys:
            agg = aggregate_track_scores(p3_scores[mk])
            dec_spur = float(agg["spurious_changes_per_min"])
            agg["spurious_changes_reduction_vs_raw"] = float(1.0 - dec_spur / raw_spur)
            decoders_out[mk] = agg
    else:
        raw_fold = {dataset.fold_id: style_scores["mode_a_raw"]}
        for mk in mode_keys:
            decoders_out[mk] = evaluate_p1_lopo(
                {dataset.fold_id: style_scores[mk]},
                raw_argmax_fold_scores=raw_fold if mk != "mode_a_raw" else None,
            )

    cm_bundle = {
        "mode_b_hsmm_comp": compute_quality_confusion_summary(cm_hsmm_comp),
        "mode_b_hsmm_all": compute_quality_confusion_summary(cm_hsmm_all),
        "mode_a_raw_comp": compute_quality_confusion_summary(cm_raw_comp),
    }
    return {
        "decoders": decoders_out,
        "per_track_scores": p3_scores if is_p3 else style_scores,
        "confusion_matrix_12x12": cm_bundle,
        "logits_raw": logits_raw,
        "targets": targets_all,
    }


def train_single_run(
    cfg: TrainConfig,
    shards_dir: Path,
    labels_dir: Path | None,
    manifest_path: Path,
    norm_stats_path: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Executes one complete resumable training run (CPU local dry-run or GPU Kaggle T4)."""
    t_run_start = time.monotonic()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir if cfg.keep_local_weights else (Path(tempfile.gettempdir()) / "fretcraft_work" / cfg.run_id)
    work_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if use_amp else "cpu"
    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    hf_prefix = cfg.hf_run_prefix or f"runs/{cfg.run_id}"
    if cfg.enable_hf_backup:
        completed_rep = try_restore_completed_fold_from_hf(work_dir, out_dir, cfg.hf_repo_id, hf_prefix)
        if completed_rep is not None:
            return completed_rep
        restore_state_from_hf_private(work_dir, cfg.hf_repo_id, hf_prefix)

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    norm_stats = json.loads(Path(norm_stats_path).read_text(encoding="utf-8"))

    train_ds = FretCraftShardDataset(
        shards_dir=shards_dir,
        labels_dir=labels_dir,
        split_manifest=manifest,
        norm_stats=norm_stats,
        window_name=cfg.window_name,
        protocol=cfg.protocol,
        fold_id=cfg.fold_id,
        split="train",
        window_len=cfg.window_len,
        lookahead=cfg.lookahead,
        include_synth=cfg.include_synth,
        include_guitar_techs_masked=cfg.include_guitar_techs_masked,
        synth_loss_weight=cfg.synth_loss_weight,
        augment=(cfg.augment_train and not cfg.gpu_augment),
        preload_ram=cfg.preload_ram,
        frame_stride=cfg.frame_stride,
        synthetic_dry_run=cfg.synthetic_dry_run,
        seed=cfg.seed,
        apply_norm=not cfg.gpu_augment,
        mask_guitarset_aug_quality=cfg.mask_guitarset_aug_quality,
        extra_train_shard_dirs=cfg.extra_train_shard_dirs,
        pilar2_loss_weight=cfg.pilar2_loss_weight,
    )
    shared_buf = train_ds.export_shared_buffers()
    teacher_targets_attached = 0
    if cfg.track == "A" and cfg.teacher_logits_cache_path:
        tea_cache_p = Path(cfg.teacher_logits_cache_path)
        if tea_cache_p.exists():
            from train.distill.btc_teacher import attach_btc170_cache_to_dataset

            tea_mm = np.load(tea_cache_p, mmap_mode="r")
            teacher_targets_attached = attach_btc170_cache_to_dataset(
                train_ds,
                train_ds.shards_index,
                tea_mm,
                window_name=cfg.window_name,
                temperature=cfg.kd_temperature,
            )
            del tea_mm
    val_ds = FretCraftShardDataset(
        shards_dir=shards_dir,
        labels_dir=labels_dir,
        split_manifest=manifest,
        norm_stats=norm_stats,
        window_name=cfg.window_name,
        protocol=cfg.protocol,
        fold_id=cfg.fold_id,
        split="val",
        window_len=cfg.window_len,
        lookahead=cfg.lookahead,
        include_synth=False,
        include_guitar_techs_masked=False,
        augment=False,
        preload_ram=cfg.preload_ram,
        synthetic_dry_run=cfg.synthetic_dry_run,
        seed=cfg.seed,
        shared_buffers=shared_buf,
    )

    priors = estimate_guitarset_train_priors(
        shards_index=train_ds.shards_index,
        labels_array=train_ds.labels,
        split_manifest=manifest,
        fold_id=cfg.fold_id,
        protocol=cfg.protocol,
    )
    hsmm = build_hsmm_from_priors(priors)
    norm_mean_t = torch.from_numpy(train_ds.norm_mean).to(device)
    norm_std_t = torch.from_numpy(train_ds.norm_std).to(device)

    model = FretCraftNetTiny(lookahead=cfg.lookahead, use_aux_chroma=cfg.use_aux_chroma).to(device)
    param_count = count_parameters(model)
    exported_param_count = count_parameters(
        FretCraftNetTiny(lookahead=cfg.lookahead, use_aux_chroma=False)
    )
    train_quality_priors: list[float] | None = None
    criterion: FretCraftMultiTaskLoss | Pilar2AcousticProLoss
    if cfg.use_pilar2_loss:
        q_priors_np = train_ds.compute_train_quality_priors(prior_floor=1e-5, weighted=True)
        train_quality_priors = [round(float(x), 6) for x in q_priors_np.tolist()]
        criterion = Pilar2AcousticProLoss(
            quality_priors=q_priors_np,
            logit_adjust_tau=cfg.logit_adjust_tau,
            sus_strict_weight=cfg.sus_strict_weight,
            aux_chroma_weight=(cfg.aux_chroma_weight if cfg.use_aux_chroma else 0.0),
        ).to(device)
    else:
        criterion = FretCraftMultiTaskLoss(
            track=cfg.track,
            kd_temperature=cfg.kd_temperature,
            kd_on_unlabeled=cfg.kd_on_unlabeled,
            quality_class_weights=cfg.quality_class_weights,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    warmup_ep = max(0, int(cfg.warmup_epochs))
    total_ep = max(int(cfg.epochs), 1)

    def _lr_lambda(ep_idx: int) -> float:
        if warmup_ep > 0 and ep_idx < warmup_ep:
            return 0.1 + 0.9 * float(ep_idx + 1) / float(warmup_ep)
        rem = max(total_ep - warmup_ep, 1)
        progress = min(max(ep_idx - warmup_ep, 0) / float(rem), 1.0)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Auto-resume if state exists
    state_path = work_dir / "fretcraft_pipeline_state.json"
    start_epoch = 0
    best_score = -1.0
    no_improve_epochs = 0
    if state_path.exists() and (work_dir / "last_ckpt.safetensors").exists():
        prev_state = json.loads(state_path.read_text(encoding="utf-8"))
        load_checkpoint_safetensors(model, work_dir / "last_ckpt.safetensors", map_location=str(device))
        opt_p = work_dir / "optimizer_state.pt"
        if opt_p.exists():
            optimizer.load_state_dict(torch.load(opt_p, map_location=device, weights_only=True))
        start_epoch = int(prev_state.get("next_epoch", 0))
        best_score = float(prev_state.get("best_score", prev_state.get("best_all_majmin", -1.0)))
        no_improve_epochs = int(prev_state.get("no_improve_epochs", 0))

    for pg in optimizer.param_groups:
        pg.setdefault("initial_lr", cfg.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda, last_epoch=start_epoch - 1)

    aug_gen = torch.Generator(device=device)
    aug_gen.manual_seed(cfg.seed + start_epoch * 101)

    metrics_path = work_dir / "metrics.jsonl"
    step_times_ms: list[float] = []
    epoch_times_sec: list[float] = []
    safe_stopped = False
    early_stopped = False
    non_finite_steps = 0
    last_eval: dict[str, Any] = {}

    session_t0 = float(os.environ.get("FRETCRAFT_SESSION_START_UNIX") or time.time())
    for epoch in range(start_epoch, cfg.epochs):
        if ((time.monotonic() - t_run_start) / 60.0 >= cfg.safe_stop_minutes) or (
            (time.time() - session_t0) / 60.0 >= cfg.safe_stop_minutes
        ):
            safe_stopped = True
            break

        if cfg.random_stride_phase and cfg.frame_stride > 1:
            train_ds.set_epoch_stride_phase(epoch)

        effective_workers = 0 if (cfg.gpu_augment and cfg.preload_ram) else cfg.num_workers
        loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=effective_workers,
            pin_memory=(device.type == "cuda"),
            collate_fn=fast_batch_collate,
        )

        t_ep0 = time.monotonic()
        model.train()
        criterion.train()
        lam_kd = (
            kd_lambda_schedule(epoch, cfg.epochs, cfg.kd_lambda_start, cfg.kd_lambda_end, schedule=cfg.kd_schedule)
            if cfg.track == "A"
            else 0.0
        )

        ep_losses: list[float] = []
        for step_i, batch in enumerate(loader):
            if cfg.max_steps_per_epoch is not None and step_i >= cfg.max_steps_per_epoch:
                break
            t_s0 = time.perf_counter()
            batch_dev = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            if cfg.gpu_augment:
                batch_dev = augment_and_normalize_batch_gpu(
                    batch_dev, norm_mean_t, norm_std_t, augment=cfg.augment_train, seed_generator=aug_gen
                )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(batch_dev["x"], lookahead=cfg.lookahead, apply_temperature=False)
                if not cfg.use_pilar2_loss:
                    loss_dict = criterion(out, batch_dev, lambda_kd=lam_kd)
                    loss = loss_dict["loss"]
            if cfg.use_pilar2_loss:
                # Compute Pilar 2 PCS/logit-adjusted/chroma losses strictly outside FP16 autocast
                loss_dict = criterion(out, batch_dev, lambda_kd=lam_kd)
                loss = loss_dict["loss"]

            if not bool(torch.isfinite(loss).all()):
                non_finite_steps += 1
                optimizer.zero_grad(set_to_none=True)
                print(
                    f"[{cfg.run_id}] WARNING: non-finite loss at ep={epoch} step={step_i} "
                    f"(non_finite_steps={non_finite_steps}); skipping optimizer step.",
                    flush=True,
                )
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            step_times_ms.append((time.perf_counter() - t_s0) * 1000.0)
            ep_losses.append(float(loss.detach().item()))

        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        criterion.eval()
        last_eval = evaluate_split_with_audit_gate(
            model,
            val_ds,
            hsmm=hsmm,
            device=device,
            batch_size=cfg.eval_batch_size,
            criterion=criterion,
        )
        ep_sec = float(time.monotonic() - t_ep0)
        epoch_times_sec.append(ep_sec)

        val_comp = float(last_eval["comp_majmin"])
        val_all = float(last_eval["all_majmin"])
        comp_num_tracks = int(last_eval["eval_p1"]["per_fold"][val_ds.fold_id]["comp"].get("num_tracks", 0))
        sel_metric = val_comp if comp_num_tracks > 0 else val_all
        mean_loss = float(np.mean(ep_losses)) if ep_losses else 0.0

        rec_line = {
            "epoch": epoch,
            "lr": round(cur_lr, 8),
            "train_loss": round(mean_loss, 6),
            "val_loss": round(float(last_eval["val_loss"]), 6),
            "val_comp_majmin": round(val_comp, 6),
            "val_all_majmin": round(val_all, 6),
            "lambda_kd": round(lam_kd, 6),
            "non_finite_steps": int(non_finite_steps),
            "epoch_sec": round(ep_sec, 2),
            "elapsed_sec": round(time.monotonic() - t_run_start, 2),
        }
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec_line) + "\n")
        cur_vram = round(float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)), 1) if use_amp else 0.0
        print(
            f"[{cfg.run_id}] Epoch {epoch + 1:02d}/{cfg.epochs:02d} | loss={mean_loss:.4f} | "
            f"val_loss={float(last_eval['val_loss']):.4f} | val_comp_majmin={val_comp:.4f} | "
            f"ep_sec={ep_sec:.1f}s | vram={cur_vram:.1f}MB",
            flush=True,
        )

        is_new_best = sel_metric > best_score
        if is_new_best:
            best_score = sel_metric
            no_improve_epochs = 0
            calibrate_temperatures(model, last_eval["val_logits"], last_eval["val_targets"])
            best_state = {
                "run_id": cfg.run_id,
                "config": asdict(cfg),
                "param_count": param_count,
                "next_epoch": epoch + 1,
                "best_score": best_score,
                "best_all_majmin": val_all,
                "no_improve_epochs": no_improve_epochs,
                "safe_stopped": safe_stopped,
                "status": "in_progress" if epoch + 1 < cfg.epochs else "completed",
            }
            save_checkpoint_safetensors(model, best_state, work_dir, ckpt_name="best_ckpt.safetensors", optimizer=optimizer)
        else:
            no_improve_epochs += 1

        last_state = {
            "run_id": cfg.run_id,
            "config": asdict(cfg),
            "param_count": param_count,
            "next_epoch": epoch + 1,
            "best_score": best_score,
            "best_all_majmin": val_all,
            "no_improve_epochs": no_improve_epochs,
            "safe_stopped": safe_stopped,
            "status": "safe_stopped" if safe_stopped else ("completed" if epoch + 1 >= cfg.epochs else "in_progress"),
        }
        save_checkpoint_safetensors(model, last_state, work_dir, ckpt_name="last_ckpt.safetensors", optimizer=optimizer)
        if cfg.enable_hf_backup and is_new_best:
            backup_state_to_hf_private(work_dir, cfg.hf_repo_id, hf_prefix)

        if cfg.early_stopping_patience > 0 and no_improve_epochs >= cfg.early_stopping_patience:
            early_stopped = True
            break

    peak_vram_mb = round(float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)), 2) if use_amp else 0.0
    final_eval_bundle: dict[str, Any] = {}
    if cfg.run_final_full_eval and (work_dir / "best_ckpt.safetensors").exists():
        load_checkpoint_safetensors(model, work_dir / "best_ckpt.safetensors", map_location=str(device))
        val_best_eval = evaluate_split_with_audit_gate(
            model, val_ds, hsmm=hsmm, device=device, batch_size=cfg.eval_batch_size, criterion=criterion
        )
        val_ece_before = evaluate_head_eces(val_best_eval["val_logits"], val_best_eval["val_targets"], temps=None)
        fitted_temps = calibrate_temperatures(model, val_best_eval["val_logits"], val_best_eval["val_targets"])
        val_ece_after = evaluate_head_eces(val_best_eval["val_logits"], val_best_eval["val_targets"], temps=fitted_temps)

        # Persist calibrated temperatures into best_ckpt.safetensors
        cal_state = json.loads(state_path.read_text(encoding="utf-8"))
        cal_state["calibrated_temperatures"] = fitted_temps
        save_checkpoint_safetensors(model, cal_state, work_dir, ckpt_name="best_ckpt.safetensors", optimizer=optimizer)

        # Estimate self_transition_max from GuitarSet train priors (leak-free)
        p_stay = float(np.clip(1.0 - (1.0 / max(float(priors.get("p_tail", 0.92)) * 12.0, 2.0)), 0.85, 0.97))

        test_ds = FretCraftShardDataset(
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            split_manifest=manifest,
            norm_stats=norm_stats,
            window_name=cfg.window_name,
            protocol=cfg.protocol,
            fold_id=cfg.fold_id,
            split="test",
            window_len=cfg.window_len,
            lookahead=cfg.lookahead,
            include_synth=False,
            include_guitar_techs_masked=False,
            augment=False,
            preload_ram=cfg.preload_ram,
            synthetic_dry_run=cfg.synthetic_dry_run,
            seed=cfg.seed,
            shared_buffers=shared_buf,
        )
        test_res = evaluate_split_full_decoders(
            model,
            test_ds,
            hsmm=hsmm,
            device=device,
            live_lags=cfg.live_lags,
            live_self_max=p_stay,
            batch_size=cfg.eval_batch_size,
            apply_temperature=True,
            is_p3=False,
            split_manifest=manifest,
        )
        test_ece_before = evaluate_head_eces(test_res["logits_raw"], test_res["targets"], temps=None)
        test_ece_after = evaluate_head_eces(test_res["logits_raw"], test_res["targets"], temps=fitted_temps)

        p3_out: dict[str, Any] = {}
        p3_tracks: dict[str, Any] = {}
        if manifest.get("protocols", {}).get("P3_ZeroShot", {}).get("isolated_guitar_chords"):
            p3_ds = FretCraftShardDataset(
                shards_dir=shards_dir,
                labels_dir=labels_dir,
                split_manifest=manifest,
                norm_stats=norm_stats,
                window_name=cfg.window_name,
                protocol="P3_ZeroShot",
                fold_id="p3",
                split="test",
                window_len=cfg.window_len,
                lookahead=cfg.lookahead,
                include_synth=False,
                include_guitar_techs_masked=False,
                augment=False,
                preload_ram=cfg.preload_ram,
                synthetic_dry_run=cfg.synthetic_dry_run,
                seed=cfg.seed,
                norm_override=(train_ds.norm_mean, train_ds.norm_std),
                shared_buffers=shared_buf,
            )
            p3_res = evaluate_split_full_decoders(
                model,
                p3_ds,
                hsmm=hsmm,
                device=device,
                live_lags=cfg.live_lags,
                live_self_max=p_stay,
                batch_size=cfg.eval_batch_size,
                apply_temperature=True,
                is_p3=True,
                split_manifest=manifest,
            )
            p3_out = p3_res["decoders"]
            p3_tracks = p3_res["per_track_scores"]

        final_eval_bundle = {
            "calibrated_temperatures": fitted_temps,
            "val_ece_before": val_ece_before,
            "val_ece_after": val_ece_after,
            "test_ece_before": test_ece_before,
            "test_ece_after": test_ece_after,
            "test_decoders": test_res["decoders"],
            "per_track_scores": test_res["per_track_scores"],
            "confusion_matrix_12x12": test_res["confusion_matrix_12x12"],
            "p3_isolated_guitar_chords": p3_out,
            "p3_per_track_scores": p3_tracks,
        }

    summary = {
        "run_id": cfg.run_id,
        "protocol": cfg.protocol,
        "fold_id": cfg.fold_id,
        "track": cfg.track,
        "window_name": cfg.window_name,
        "window_len": int(cfg.window_len),
        "lookahead": int(cfg.lookahead),
        "live_lags": list(cfg.live_lags),
        "synth_loss_weight": cfg.synth_loss_weight,
        "quality_class_weights": cfg.quality_class_weights,
        "kd_temperature": float(cfg.kd_temperature) if cfg.track == "A" else None,
        "kd_lambda_start": float(cfg.kd_lambda_start) if cfg.track == "A" else 0.0,
        "kd_lambda_end": float(cfg.kd_lambda_end) if cfg.track == "A" else 0.0,
        "teacher_targets_attached": int(teacher_targets_attached),
        "license_track": "CC BY-NC-SA 4.0 (Track A BTC-ISMIR19 KD)" if cfg.track == "A" else "MIT/Apache-2.0 (Track B Cleanroom)",
        "param_count": param_count,
        "exported_param_count": exported_param_count,
        "use_aux_chroma": bool(cfg.use_aux_chroma),
        "use_pilar2_loss": bool(cfg.use_pilar2_loss),
        "pilar2_config": {
            "use_aux_chroma": bool(cfg.use_aux_chroma),
            "use_pilar2_loss": bool(cfg.use_pilar2_loss),
            "logit_adjust_tau": float(cfg.logit_adjust_tau),
            "sus_strict_weight": float(cfg.sus_strict_weight),
            "mask_guitarset_aug_quality": bool(cfg.mask_guitarset_aug_quality),
            "guitarset_aug_masked_frames": int(train_ds.guitarset_aug_masked_frames),
            "extra_train_shard_dirs": list(cfg.extra_train_shard_dirs),
            "extra_train_frames": int(train_ds.extra_train_frames),
            "pilar2_loss_weight": float(cfg.pilar2_loss_weight),
            "aux_chroma_weight": float(cfg.aux_chroma_weight),
            "train_quality_priors": train_quality_priors,
        },
        "non_finite_steps": int(non_finite_steps),
        "device": str(device),
        "gpu_name": gpu_name,
        "peak_vram_mb": peak_vram_mb,
        "epochs_completed": int(json.loads(state_path.read_text(encoding="utf-8"))["next_epoch"]) if state_path.exists() else 0,
        "run_completed": bool(not safe_stopped),
        "p3_chord_label_fixed": True,
        "safe_stopped": safe_stopped,
        "early_stopped": early_stopped,
        "best_score": best_score,
        "best_all_majmin": last_eval.get("all_majmin", best_score),
        "mean_epoch_sec": round(float(np.mean(epoch_times_sec)) if epoch_times_sec else 0.0, 2),
        "mean_step_ms": round(float(np.mean(step_times_ms)) if step_times_ms else 0.0, 3),
        "steps_measured": len(step_times_ms),
        "eval_p1": last_eval.get("eval_p1"),
        "final_full_eval": final_eval_bundle,
        "labels_sha256": train_ds.labels_sha256,
        "hf_prefix": hf_prefix,
        "elapsed_sec": round(time.monotonic() - t_run_start, 3),
    }
    (work_dir / "audit_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not cfg.keep_local_weights:
        # Mirror ONLY lightweight JSON/CSV logs to out_dir (zero .safetensors/.pt in out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("metrics.jsonl", "audit_report.json", "fretcraft_pipeline_state.json"):
            if (work_dir / fn).exists():
                (out_dir / fn).write_text((work_dir / fn).read_text(encoding="utf-8"), encoding="utf-8")

    if cfg.enable_hf_backup:
        summary["hf_backup"] = backup_state_to_hf_private(work_dir, cfg.hf_repo_id, hf_prefix)
        (out_dir / "audit_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def reeval_existing_checkpoint(
    cfg: TrainConfig,
    shards_dir: Path,
    labels_dir: Path | None,
    manifest_path: Path,
    norm_stats_path: Path,
    out_dir: Path,
    source_hf_prefix: str = "phase04a_calibrate/fold_00_sw0.5",
    local_source_dir: Path | None = None,
) -> dict[str, Any]:
    """Re-evaluates an already-trained checkpoint (`fold_00`) with full decoders, 12x12 CM, and fixed P3."""
    t_eval_start = time.monotonic()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir if cfg.keep_local_weights else (Path(tempfile.gettempdir()) / "fretcraft_work" / f"reeval_{cfg.run_id}")
    work_dir.mkdir(parents=True, exist_ok=True)

    target_prefix = cfg.hf_run_prefix or f"phase04b1_trackb/{cfg.run_id}"
    if cfg.enable_hf_backup:
        completed = try_restore_completed_fold_from_hf(work_dir, out_dir, cfg.hf_repo_id, target_prefix)
        if completed is not None:
            return completed

    if local_source_dir is not None:
        for fn in ("best_ckpt.safetensors", "last_ckpt.safetensors", "metrics.jsonl", "fretcraft_pipeline_state.json", "audit_report.json"):
            src_f = Path(local_source_dir) / fn
            if src_f.exists():
                (work_dir / fn).write_bytes(src_f.read_bytes())
    else:
        token = os.environ.get("HF_TOKEN", "").strip()
        if not token:
            raise RuntimeError("HF_TOKEN required to pull Phase 04A fold_00 checkpoint for re-evaluation")
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi(token=token)
        repo_files = set(api.list_repo_files(repo_id=cfg.hf_repo_id, repo_type="model"))
        for fn in ("best_ckpt.safetensors", "last_ckpt.safetensors", "metrics.jsonl", "fretcraft_pipeline_state.json", "audit_report.json"):
            rpath = f"{source_hf_prefix}/{fn}"
            if rpath in repo_files:
                dl = hf_hub_download(
                    repo_id=cfg.hf_repo_id,
                    filename=rpath,
                    repo_type="model",
                    token=token,
                    local_dir=str(work_dir / "_hf_src"),
                )
                (work_dir / fn).write_bytes(Path(dl).read_bytes())

    ckpt_path = work_dir / "best_ckpt.safetensors"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing best_ckpt.safetensors in {source_hf_prefix} / {local_source_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    gpu_name = torch.cuda.get_device_name(0) if use_amp else "cpu"
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    norm_stats = json.loads(Path(norm_stats_path).read_text(encoding="utf-8"))

    # Load validation first to share buffers without duplicating RAM
    val_ds = FretCraftShardDataset(
        shards_dir=shards_dir,
        labels_dir=labels_dir,
        split_manifest=manifest,
        norm_stats=norm_stats,
        window_name=cfg.window_name,
        protocol=cfg.protocol,
        fold_id=cfg.fold_id,
        split="val",
        window_len=cfg.window_len,
        lookahead=cfg.lookahead,
        include_synth=False,
        include_guitar_techs_masked=False,
        augment=False,
        preload_ram=cfg.preload_ram,
        synthetic_dry_run=cfg.synthetic_dry_run,
        seed=cfg.seed,
    )
    shared_buf = val_ds.export_shared_buffers()
    priors = estimate_guitarset_train_priors(
        shards_index=val_ds.shards_index,
        labels_array=val_ds.labels,
        split_manifest=manifest,
        fold_id=cfg.fold_id,
        protocol=cfg.protocol,
    )
    hsmm = build_hsmm_from_priors(priors)
    p_stay = float(np.clip(1.0 - (1.0 / max(float(priors.get("p_tail", 0.92)) * 12.0, 2.0)), 0.85, 0.97))

    model = FretCraftNetTiny(lookahead=cfg.lookahead, use_aux_chroma=cfg.use_aux_chroma).to(device)
    load_checkpoint_safetensors(model, ckpt_path, map_location=str(device))
    param_count = count_parameters(model)
    criterion = FretCraftMultiTaskLoss(
        track=cfg.track,
        kd_temperature=cfg.kd_temperature,
        quality_class_weights=cfg.quality_class_weights,
    )

    val_eval = evaluate_split_with_audit_gate(
        model, val_ds, hsmm=hsmm, device=device, batch_size=cfg.eval_batch_size, criterion=criterion
    )
    val_ece_before = evaluate_head_eces(val_eval["val_logits"], val_eval["val_targets"], temps=None)
    fitted_temps = calibrate_temperatures(model, val_eval["val_logits"], val_eval["val_targets"])
    val_ece_after = evaluate_head_eces(val_eval["val_logits"], val_eval["val_targets"], temps=fitted_temps)

    test_ds = FretCraftShardDataset(
        shards_dir=shards_dir,
        labels_dir=labels_dir,
        split_manifest=manifest,
        norm_stats=norm_stats,
        window_name=cfg.window_name,
        protocol=cfg.protocol,
        fold_id=cfg.fold_id,
        split="test",
        window_len=cfg.window_len,
        lookahead=cfg.lookahead,
        include_synth=False,
        include_guitar_techs_masked=False,
        augment=False,
        preload_ram=cfg.preload_ram,
        synthetic_dry_run=cfg.synthetic_dry_run,
        seed=cfg.seed,
        shared_buffers=shared_buf,
    )
    test_res = evaluate_split_full_decoders(
        model,
        test_ds,
        hsmm=hsmm,
        device=device,
        live_lags=cfg.live_lags,
        live_self_max=p_stay,
        batch_size=cfg.eval_batch_size,
        apply_temperature=True,
        is_p3=False,
        split_manifest=manifest,
    )
    test_ece_before = evaluate_head_eces(test_res["logits_raw"], test_res["targets"], temps=None)
    test_ece_after = evaluate_head_eces(test_res["logits_raw"], test_res["targets"], temps=fitted_temps)

    p3_out: dict[str, Any] = {}
    p3_tracks: dict[str, Any] = {}
    if manifest.get("protocols", {}).get("P3_ZeroShot", {}).get("isolated_guitar_chords"):
        p3_ds = FretCraftShardDataset(
            shards_dir=shards_dir,
            labels_dir=labels_dir,
            split_manifest=manifest,
            norm_stats=norm_stats,
            window_name=cfg.window_name,
            protocol="P3_ZeroShot",
            fold_id="p3",
            split="test",
            window_len=cfg.window_len,
            lookahead=cfg.lookahead,
            include_synth=False,
            include_guitar_techs_masked=False,
            augment=False,
            preload_ram=cfg.preload_ram,
            synthetic_dry_run=cfg.synthetic_dry_run,
            seed=cfg.seed,
            norm_override=(val_ds.norm_mean, val_ds.norm_std),
            shared_buffers=shared_buf,
        )
        p3_res = evaluate_split_full_decoders(
            model,
            p3_ds,
            hsmm=hsmm,
            device=device,
            live_lags=cfg.live_lags,
            live_self_max=p_stay,
            batch_size=cfg.eval_batch_size,
            apply_temperature=True,
            is_p3=True,
            split_manifest=manifest,
        )
        p3_out = p3_res["decoders"]
        p3_tracks = p3_res["per_track_scores"]

    prev_audit = json.loads((work_dir / "audit_report.json").read_text(encoding="utf-8")) if (work_dir / "audit_report.json").exists() else {}
    state_obj = json.loads((work_dir / "fretcraft_pipeline_state.json").read_text(encoding="utf-8")) if (work_dir / "fretcraft_pipeline_state.json").exists() else {}
    save_checkpoint_safetensors(model, {**state_obj, "run_id": cfg.run_id, "calibrated_temperatures": fitted_temps, "status": "completed"}, work_dir, ckpt_name="best_ckpt.safetensors")

    summary = {
        "run_id": cfg.run_id,
        "protocol": cfg.protocol,
        "fold_id": cfg.fold_id,
        "track": cfg.track,
        "window_name": cfg.window_name,
        "window_len": int(cfg.window_len),
        "lookahead": int(cfg.lookahead),
        "live_lags": list(cfg.live_lags),
        "synth_loss_weight": cfg.synth_loss_weight,
        "quality_class_weights": cfg.quality_class_weights,
        "reused_from_hf_prefix": source_hf_prefix,
        "param_count": param_count,
        "device": str(device),
        "gpu_name": gpu_name,
        "peak_vram_mb": prev_audit.get("peak_vram_mb", 0.0),
        "epochs_completed": int(prev_audit.get("epochs_completed", state_obj.get("next_epoch", 20))),
        "run_completed": True,
        "p3_chord_label_fixed": True,
        "safe_stopped": False,
        "early_stopped": bool(prev_audit.get("early_stopped", True)),
        "best_score": float(prev_audit.get("best_score", val_eval["comp_majmin"])),
        "best_all_majmin": float(val_eval["all_majmin"]),
        "mean_epoch_sec": float(prev_audit.get("mean_epoch_sec", 0.0)),
        "mean_step_ms": float(prev_audit.get("mean_step_ms", 0.0)),
        "steps_measured": int(prev_audit.get("steps_measured", 0)),
        "eval_p1": val_eval["eval_p1"],
        "final_full_eval": {
            "calibrated_temperatures": fitted_temps,
            "val_ece_before": val_ece_before,
            "val_ece_after": val_ece_after,
            "test_ece_before": test_ece_before,
            "test_ece_after": test_ece_after,
            "test_decoders": test_res["decoders"],
            "per_track_scores": test_res["per_track_scores"],
            "confusion_matrix_12x12": test_res["confusion_matrix_12x12"],
            "p3_isolated_guitar_chords": p3_out,
            "p3_per_track_scores": p3_tracks,
        },
        "labels_sha256": val_ds.labels_sha256,
        "hf_prefix": target_prefix,
        "elapsed_sec": round(time.monotonic() - t_eval_start, 3),
        "orig_train_elapsed_sec": float(prev_audit.get("elapsed_sec", 0.0)),
    }
    (work_dir / "audit_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("metrics.jsonl", "audit_report.json", "fretcraft_pipeline_state.json"):
        if (work_dir / fn).exists():
            (out_dir / fn).write_text((work_dir / fn).read_text(encoding="utf-8"), encoding="utf-8")

    if cfg.enable_hf_backup:
        summary["hf_backup"] = backup_state_to_hf_private(work_dir, cfg.hf_repo_id, target_prefix)
        (out_dir / "audit_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_parallel_t4x2(
    configs: list[TrainConfig],
    shards_dir: Path,
    labels_dir: Path | None,
    manifest_path: Path,
    norm_stats_path: Path,
    out_root: Path,
    force_parallel_subprocesses: bool = False,
) -> list[dict[str, Any]]:
    """Executes up to 2 independent training jobs concurrently across Kaggle `T4x2` GPUs (or sequential fallback)."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

    if (n_gpus < 2 and not force_parallel_subprocesses) or len(configs) <= 1:
        results: list[dict[str, Any]] = []
        for cfg in configs:
            results.append(
                train_single_run(
                    cfg, shards_dir, labels_dir, manifest_path, norm_stats_path, out_root / cfg.run_id
                )
            )
        return results

    # Concurrent 2x T4 process launcher (1 run per GPU: cuda:0 & cuda:1)
    all_results: list[dict[str, Any]] = []
    for i in range(0, len(configs), 2):
        pair = configs[i : i + 2]
        procs: list[tuple[TrainConfig, subprocess.Popen[str]]] = []
        for gpu_id, cfg in enumerate(pair):
            cfg_dir = out_root / cfg.run_id
            cfg_dir.mkdir(parents=True, exist_ok=True)
            cfg_json = cfg_dir / "run_config.json"
            cfg_json.write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id) if n_gpus >= 2 else ""
            env.setdefault("OMP_NUM_THREADS", "1")
            env.setdefault("MKL_NUM_THREADS", "1")
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--config-json",
                str(cfg_json),
                "--shards-dir",
                str(shards_dir),
                "--labels-dir",
                str(labels_dir or shards_dir),
                "--manifest",
                str(manifest_path),
                "--norm-stats",
                str(norm_stats_path),
                "--out-dir",
                str(cfg_dir),
            ]
            procs.append((cfg, subprocess.Popen(cmd, env=env)))
        for cfg, p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"GPU worker failed for {cfg.run_id} (exit={rc})")
            all_results.append(json.loads((out_root / cfg.run_id / "audit_report.json").read_text(encoding="utf-8")))
    return all_results


def main() -> None:
    parser = argparse.ArgumentParser(description="FretCraft Resumable Trainer Worker")
    parser.add_argument("--config-json", type=Path, required=True)
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--norm-stats", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    cfg_data = json.loads(args.config_json.read_text(encoding="utf-8"))
    cfg = TrainConfig(**cfg_data)
    res = train_single_run(cfg, args.shards_dir, args.labels_dir, args.manifest, args.norm_stats, args.out_dir)
    print(f"RUN_COMPLETE {cfg.run_id}: best_all_majmin={res['best_all_majmin']:.4f}")


if __name__ == "__main__":
    main()
