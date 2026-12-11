"""Multi-task supervised + cross-grid Knowledge Distillation loss (Tahap 03).

Supports:
- **Track B Cleanroom (`track="B"`, `lambda_kd=0.0`)**: 100% hard-label multi-task loss
  (`Root 13` + `Quality 12` + `Bass 13` + `Boundary 1`) with `IGNORE_INDEX = -100` masking.
- **Track A Distillation (`track="A"`)**: adds `lambda(t) * T^2 * KL(Root, Quality)` while keeping
  `Bass`, `Boundary`, power-chord quality `"5"` (`qual_idx == 10`), and slash chords (`bass != root`)
  strictly hard-label-only (zero Teacher bias on `5`/bass/boundary).
- Guarantees `0.0` NaN/Inf even when an entire mini-batch has `IGNORE_INDEX = -100` (e.g. `Guitar-TECHS`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE_INDEX = -100
POWER5_QUAL_IDX = 10
QUALITY_NAMES_12: tuple[str, ...] = (
    "maj",
    "min",
    "7",
    "maj7",
    "min7",
    "hdim7",
    "dim",
    "aug",
    "sus2",
    "sus4",
    "5",
    "N",
)


def build_quality_weight_tensor(
    quality_class_weights: dict[str, float] | list[float] | tuple[float, ...] | None,
) -> torch.Tensor | None:
    """Converts per-quality loss weights into a length-12 float32 tensor matching `QUALITY_NAMES_12`."""
    if quality_class_weights is None:
        return None
    if isinstance(quality_class_weights, dict):
        w = torch.ones(len(QUALITY_NAMES_12), dtype=torch.float32)
        for q_name, q_val in quality_class_weights.items():
            if q_name not in QUALITY_NAMES_12:
                raise ValueError(f"Unknown quality label {q_name!r}; expected one of {QUALITY_NAMES_12}")
            val = float(q_val)
            if val <= 0.0:
                raise ValueError(f"Quality class weight for {q_name!r} must be > 0, got {val}")
            w[QUALITY_NAMES_12.index(q_name)] = val
        return w
    arr = [float(x) for x in quality_class_weights]
    if len(arr) != len(QUALITY_NAMES_12):
        raise ValueError(f"Expected 12 quality weights, got {len(arr)}")
    if any(x <= 0.0 for x in arr):
        raise ValueError(f"All quality class weights must be > 0, got {arr}")
    return torch.tensor(arr, dtype=torch.float32)


def kd_lambda_schedule(
    step_or_epoch: float,
    total_steps: float,
    lambda_start: float = 1.0,
    lambda_end: float = 0.2,
    schedule: str = "cosine",
) -> float:
    """Computes smooth decaying KD weight `lambda(t)` across training."""
    if total_steps <= 0 or lambda_start <= 0.0:
        return 0.0
    p = min(max(float(step_or_epoch) / float(total_steps), 0.0), 1.0)
    if schedule == "linear":
        return float(lambda_start + (lambda_end - lambda_start) * p)
    return float(lambda_end + 0.5 * (lambda_start - lambda_end) * (1.0 + math.cos(math.pi * p)))


def _masked_weighted_mean(values: torch.Tensor, valid_mask: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    w = torch.where(valid_mask, weights, torch.zeros_like(weights))
    denom = w.sum()
    if float(denom.detach().item()) <= 1e-8:
        # Preserve graph connectivity with zero gradient when entire batch is masked (-100)
        return values.sum() * 0.0
    return (torch.where(valid_mask, values, torch.zeros_like(values)) * w).sum() / denom


class FretCraftMultiTaskLoss(nn.Module):
    """Combined Multi-Task CE/BCE + optional Track A Knowledge Distillation loss."""

    def __init__(
        self,
        track: str = "B",
        kd_temperature: float = 2.0,
        kd_on_unlabeled: bool = False,
        boundary_pos_weight: float = 4.0,
        quality_class_weights: dict[str, float] | list[float] | tuple[float, ...] | None = None,
    ) -> None:
        super().__init__()
        if track not in ("A", "B"):
            raise ValueError(f"track must be 'A' or 'B', got {track!r}")
        if kd_temperature not in (1.0, 2.0, 4.0, 1, 2, 4):
            # Allow floats matching {1, 2, 4} cleanly
            raise ValueError(f"kd_temperature must be in {{1, 2, 4}}, got {kd_temperature}")
        self.track = track
        self.kd_temperature = float(kd_temperature)
        self.kd_on_unlabeled = bool(kd_on_unlabeled)
        self.boundary_pos_weight = float(boundary_pos_weight)
        self.register_buffer("qual_class_weight", build_quality_weight_tensor(quality_class_weights))

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        lambda_kd: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        root_logits = outputs["root_logits"]
        qual_logits = outputs["quality_logits"]
        bass_logits = outputs["bass_logits"]
        bnd_logits = outputs["boundary_logits"]

        root_t = batch["root"].long()
        qual_t = batch["quality"].long()
        bass_t = batch["bass"].long()
        bnd_t = batch["boundary"].float()
        bnd_valid = batch.get("boundary_valid", (root_t != IGNORE_INDEX).float()) > 0.5
        sw = batch.get("sample_weight", torch.ones_like(bnd_t)).float()

        # 1. Hard Multi-Task Losses (NaN-proof under full -100 masking)
        loss_root = _masked_weighted_mean(
            F.cross_entropy(root_logits, torch.where(root_t == IGNORE_INDEX, 0, root_t), reduction="none"),
            root_t != IGNORE_INDEX,
            sw,
        )
        q_weight = (
            self.qual_class_weight.to(device=qual_logits.device, dtype=qual_logits.dtype)
            if self.qual_class_weight is not None
            else None
        )
        loss_qual = _masked_weighted_mean(
            F.cross_entropy(
                qual_logits,
                torch.where(qual_t == IGNORE_INDEX, 0, qual_t),
                weight=q_weight,
                reduction="none",
            ),
            qual_t != IGNORE_INDEX,
            sw,
        )
        loss_bass = _masked_weighted_mean(
            F.cross_entropy(bass_logits, torch.where(bass_t == IGNORE_INDEX, 0, bass_t), reduction="none"),
            bass_t != IGNORE_INDEX,
            sw,
        )

        pos_w = torch.tensor(self.boundary_pos_weight, dtype=bnd_logits.dtype, device=bnd_logits.device)
        loss_bnd = _masked_weighted_mean(
            F.binary_cross_entropy_with_logits(bnd_logits, bnd_t, pos_weight=pos_w, reduction="none"),
            bnd_valid,
            sw,
        )

        loss_hard = loss_root + loss_qual + 0.7 * loss_bass + 0.35 * loss_bnd

        # 2. Optional Cross-Grid Knowledge Distillation (Track A ONLY, Root & Quality ONLY)
        loss_kd = loss_hard * 0.0
        eff_lambda = float(lambda_kd) if self.track == "A" else 0.0
        has_tea = batch.get("has_teacher", torch.zeros_like(bnd_t)) > 0.5

        if eff_lambda > 0.0 and bool(has_tea.any()):
            t = self.kd_temperature
            stu_log_r = F.log_softmax(root_logits / t, dim=-1)
            stu_log_q = F.log_softmax(qual_logits / t, dim=-1)
            tea_p_r = batch["teacher_root_probs"].float().clamp(min=1e-7)
            tea_p_q = batch["teacher_qual_probs"].float().clamp(min=1e-7)
            tea_p_r = tea_p_r / tea_p_r.sum(dim=-1, keepdim=True)
            tea_p_q = tea_p_q / tea_p_q.sum(dim=-1, keepdim=True)

            kl_r = F.kl_div(stu_log_r, tea_p_r, reduction="none").sum(dim=-1)
            kl_q = F.kl_div(stu_log_q, tea_p_q, reduction="none").sum(dim=-1)

            labeled_mask = root_t != IGNORE_INDEX
            kd_root_mask = has_tea if self.kd_on_unlabeled else (has_tea & labeled_mask)

            # Quality KD strictly excludes `"5"` power chords (not in BTC) and slash inversions (`bass != root`)
            is_power5 = qual_t == POWER5_QUAL_IDX
            is_slash = (root_t >= 0) & (root_t < 12) & (bass_t >= 0) & (bass_t < 12) & (bass_t != root_t)
            kd_qual_mask = kd_root_mask & (~is_power5) & (~is_slash)

            kd_r_val = _masked_weighted_mean(kl_r, kd_root_mask, sw)
            kd_q_val = _masked_weighted_mean(kl_q, kd_qual_mask, sw)
            loss_kd = eff_lambda * (t * t) * (kd_r_val + kd_q_val)

        total = loss_hard + loss_kd
        return {
            "loss": total,
            "loss_hard": loss_hard,
            "loss_kd": loss_kd,
            "loss_root": loss_root,
            "loss_qual": loss_qual,
            "loss_bass": loss_bass,
            "loss_bnd": loss_bnd,
        }
