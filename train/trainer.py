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
import json
import math
import os
import random
import subprocess
import sys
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
if str(ROOT / "train" / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "train" / "eval"))

from audit_gate import (  # noqa: E402
    evaluate_p1_lopo,
    evaluate_track,
    frames_to_harte_intervals,
    state_bass_to_harte,
)
from train.data.shard_dataset import (  # noqa: E402
    IGNORE_INDEX,
    NO_CHORD_STATE,
    FretCraftShardDataset,
    slice_causal_window,
)
from train.distill.kd_loss import FretCraftMultiTaskLoss, kd_lambda_schedule  # noqa: E402
from train.eval.decoder_priors import build_hsmm_from_priors, estimate_guitarset_train_priors  # noqa: E402
from train.models.fretcraft_net import (  # noqa: E402
    FretCraftNetTiny,
    calibrate_temperatures,
    combine_factored_log_probs_133,
    count_parameters,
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
    enable_hf_backup: bool = False
    synthetic_dry_run: bool = False
    num_workers: int = 0
    max_steps_per_epoch: int | None = None
    seed: int = 42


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


def backup_state_to_hf_private(work_dir: Path, hf_repo_id: str, run_prefix: str) -> dict[str, Any]:
    """Uploads state, safetensors checkpoint, and metrics to HF Private (`HF_TOKEN` never logged)."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        return {"uploaded": False, "reason": "HF_TOKEN not set"}
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    uploaded: list[str] = []
    for fname in ("fretcraft_pipeline_state.json", "best_ckpt.safetensors", "metrics.jsonl", "audit_report.json"):
        fp = work_dir / fname
        if fp.exists():
            api.upload_file(
                path_or_fileobj=str(fp),
                path_in_repo=f"{run_prefix}/{fname}",
                repo_id=hf_repo_id,
                repo_type="model",
            )
            uploaded.append(fname)
    return {"uploaded": True, "repo_id": hf_repo_id, "prefix": run_prefix, "files": uploaded}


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
) -> dict[str, Any]:
    """Runs causal sliding-window inference on validation/test clips and scores via locked `audit_gate.py`."""
    model.eval()
    by_style: dict[str, list[dict[str, float]]] = {"comp": [], "solo": []}
    raw_by_style: dict[str, list[dict[str, float]]] = {"comp": [], "solo": []}

    all_root_logits: list[torch.Tensor] = []
    all_qual_logits: list[torch.Tensor] = []
    all_bass_logits: list[torch.Tensor] = []
    all_bnd_logits: list[torch.Tensor] = []
    all_targets: dict[str, list[torch.Tensor]] = {"root": [], "quality": [], "bass": [], "boundary": []}

    for rec in dataset.clips:
        off = int(rec["student_frame_offset"])
        n_fr = int(rec["student_num_frames"])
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

        all_root_logits.append(r_log)
        all_qual_logits.append(q_log)
        all_bass_logits.append(b_log)
        all_bnd_logits.append(d_log)
        all_targets["root"].append(torch.from_numpy(clip_lbl[:, 0]))
        all_targets["quality"].append(torch.from_numpy(clip_lbl[:, 1]))
        all_targets["bass"].append(torch.from_numpy(clip_lbl[:, 2]))
        all_targets["boundary"].append(torch.from_numpy(clip_lbl[:, 4].astype(np.float32)))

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
    return {
        "eval_p1": eval_res,
        "comp_majmin": float(eval_res["summary"]["comp"]["mean"]["majmin"]),
        "all_majmin": float(eval_res["summary"]["all"]["mean"]["majmin"]),
        "val_logits": val_logits,
        "val_targets": val_targets,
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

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
        augment=cfg.augment_train,
        preload_ram=cfg.preload_ram,
        frame_stride=cfg.frame_stride,
        synthetic_dry_run=cfg.synthetic_dry_run,
        seed=cfg.seed,
    )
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

    priors = estimate_guitarset_train_priors(
        shards_index=train_ds.shards_index,
        labels_array=train_ds.labels,
        split_manifest=manifest,
        fold_id=cfg.fold_id,
        protocol=cfg.protocol,
    )
    hsmm = build_hsmm_from_priors(priors)

    model = FretCraftNetTiny(lookahead=cfg.lookahead).to(device)
    param_count = count_parameters(model)
    criterion = FretCraftMultiTaskLoss(
        track=cfg.track,
        kd_temperature=cfg.kd_temperature,
        kd_on_unlabeled=cfg.kd_on_unlabeled,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Auto-resume if state exists
    state_path = out_dir / "fretcraft_pipeline_state.json"
    start_epoch = 0
    best_score = -1.0
    if state_path.exists() and (out_dir / "last_ckpt.safetensors").exists():
        prev_state = json.loads(state_path.read_text(encoding="utf-8"))
        load_checkpoint_safetensors(model, out_dir / "last_ckpt.safetensors", map_location=str(device))
        opt_p = out_dir / "optimizer_state.pt"
        if opt_p.exists():
            optimizer.load_state_dict(torch.load(opt_p, map_location=device, weights_only=True))
        start_epoch = int(prev_state.get("next_epoch", 0))
        best_score = float(prev_state.get("best_all_majmin", -1.0))

    loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    metrics_path = out_dir / "metrics.jsonl"
    step_times_ms: list[float] = []
    safe_stopped = False
    last_eval: dict[str, Any] = {}

    for epoch in range(start_epoch, cfg.epochs):
        if (time.monotonic() - t_run_start) / 60.0 >= cfg.safe_stop_minutes:
            safe_stopped = True
            break

        model.train()
        lam_kd = (
            kd_lambda_schedule(epoch, cfg.epochs, cfg.kd_lambda_start, cfg.kd_lambda_end)
            if cfg.track == "A"
            else 0.0
        )

        ep_losses: list[float] = []
        for step_i, batch in enumerate(loader):
            if cfg.max_steps_per_epoch is not None and step_i >= cfg.max_steps_per_epoch:
                break
            t_s0 = time.perf_counter()
            xb = batch["x"].to(device)
            batch_dev = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(xb, lookahead=cfg.lookahead, apply_temperature=False)
                loss_dict = criterion(out, batch_dev, lambda_kd=lam_kd)
                loss = loss_dict["loss"]

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            step_times_ms.append((time.perf_counter() - t_s0) * 1000.0)
            ep_losses.append(float(loss.detach().item()))

        scheduler.step()
        last_eval = evaluate_split_with_audit_gate(model, val_ds, hsmm=hsmm, device=device)
        val_score = float(last_eval["all_majmin"])
        mean_loss = float(np.mean(ep_losses)) if ep_losses else 0.0

        rec_line = {
            "epoch": epoch,
            "train_loss": round(mean_loss, 6),
            "val_comp_majmin": round(last_eval["comp_majmin"], 6),
            "val_all_majmin": round(val_score, 6),
            "lambda_kd": round(lam_kd, 6),
            "elapsed_sec": round(time.monotonic() - t_run_start, 2),
        }
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec_line) + "\n")

        if val_score >= best_score:
            best_score = val_score
            # Fit temperature scaling on validation logits before persisting best_ckpt
            calibrate_temperatures(model, last_eval["val_logits"], last_eval["val_targets"])
            best_state = {
                "run_id": cfg.run_id,
                "config": asdict(cfg),
                "param_count": param_count,
                "next_epoch": epoch + 1,
                "best_all_majmin": best_score,
                "safe_stopped": safe_stopped,
                "status": "in_progress" if epoch + 1 < cfg.epochs else "completed",
            }
            save_checkpoint_safetensors(model, best_state, out_dir, ckpt_name="best_ckpt.safetensors", optimizer=optimizer)

        last_state = {
            "run_id": cfg.run_id,
            "config": asdict(cfg),
            "param_count": param_count,
            "next_epoch": epoch + 1,
            "best_all_majmin": best_score,
            "safe_stopped": safe_stopped,
            "status": "safe_stopped" if safe_stopped else ("completed" if epoch + 1 >= cfg.epochs else "in_progress"),
        }
        save_checkpoint_safetensors(model, last_state, out_dir, ckpt_name="last_ckpt.safetensors", optimizer=optimizer)
        if cfg.enable_hf_backup:
            backup_state_to_hf_private(out_dir, cfg.hf_repo_id, f"runs/{cfg.run_id}")

    summary = {
        "run_id": cfg.run_id,
        "track": cfg.track,
        "param_count": param_count,
        "device": str(device),
        "epochs_completed": cfg.epochs if not safe_stopped else int(json.loads(state_path.read_text())["next_epoch"]),
        "safe_stopped": safe_stopped,
        "best_all_majmin": best_score,
        "mean_step_ms": round(float(np.mean(step_times_ms)) if step_times_ms else 0.0, 3),
        "steps_measured": len(step_times_ms),
        "eval_p1": last_eval.get("eval_p1"),
        "labels_sha256": train_ds.labels_sha256,
        "elapsed_sec": round(time.monotonic() - t_run_start, 3),
    }
    (out_dir / "audit_report.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if cfg.enable_hf_backup:
        backup_state_to_hf_private(out_dir, cfg.hf_repo_id, f"runs/{cfg.run_id}")
    return summary


def run_parallel_t4x2(
    configs: list[TrainConfig],
    shards_dir: Path,
    labels_dir: Path | None,
    manifest_path: Path,
    norm_stats_path: Path,
    out_root: Path,
) -> list[dict[str, Any]]:
    """Executes up to 2 independent training jobs concurrently across Kaggle `T4x2` GPUs (or sequential fallback)."""
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

    if n_gpus < 2 or len(configs) <= 1:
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
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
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
