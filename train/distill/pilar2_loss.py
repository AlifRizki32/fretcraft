"""Pilar 2 (`v1.3-AcousticPro` & `v1.3-StudioSym`) FP32 Multi-Task Loss (`RFC-0013` §8).

Implements four cleanroom training upgrades on top of the locked 133-state factored head:
1. **Strict FP32 loss arithmetic** (all logits cast via `.float()` before log-softmax / logsumexp /
   BCE) so AMP FP16 training on Kaggle T4 never overflows or produces NaNs.
2. **Pitch-Class-Set (PCS) Equivalence Cross-Entropy** on factored 133-state log-probabilities:
   - `Aug` (`q == 7`): marginal `-logsumexp` over `{s(r, aug), s((r+4)%12, aug), s((r+8)%12, aug)}`.
   - `Sus2` (`q == 8`): marginal `-logsumexp` over `{s(r, sus2), s((r+7)%12, sus4)}`.
   - `Sus4` (`q == 9`): marginal `-logsumexp` over `{s(r, sus4), s((r+5)%12, sus2)}`.
   - Standard factored `CE(root) + CE(quality)` on all other classes, strictly respecting
     `IGNORE_INDEX = -100` independently on `root` and `quality` (e.g., GuitarSet `aug` frames
     where `quality == -100` still supervise `root`, `bass`, and `boundary` cleanly).
   - `Bass` head always supervises the true ground-truth bass pitch class to break PCS symmetry.
3. **Menon Logit-Adjusted Quality Loss (`tau = 1.0`, Menon et al., ICLR 2021)**:
   - Adds `tau * log(pi_q)` to `quality_logits` strictly when `self.training` is `True`, where
     `pi_q` (`[12]`, floored at `1e-5`) is measured strictly on the active training fold.
   - Completely disabled in `.eval()` mode and absent from exported ONNX models.
4. **Auxiliary Clean-Chord Chroma BCE** (`0.7 * CE_bass + 0.35 * BCE_bnd + lambda_c * BCE_chroma`),
   masked automatically whenever `aux_chroma_valid == False` or `root`/`quality` is `-100`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.models.fretcraft_net import combine_factored_log_probs_133

IGNORE_INDEX = -100
NUM_QUALITIES_PITCH = 11
AUG_QUAL_IDX = 7
SUS2_QUAL_IDX = 8
SUS4_QUAL_IDX = 9


def _masked_weighted_mean(
    values: torch.Tensor, valid_mask: torch.Tensor, weights: torch.Tensor
) -> torch.Tensor:
    """Computes masked weighted mean in FP32 while keeping graph connectivity when 0 valid frames."""
    w = torch.where(valid_mask, weights, torch.zeros_like(weights))
    denom = w.sum()
    if float(denom.detach().item()) <= 1e-8:
        return values.sum() * 0.0
    return (torch.where(valid_mask, values, torch.zeros_like(values)) * w).sum() / denom


class Pilar2AcousticProLoss(nn.Module):
    """FP32 PCS-Equivalence + Menon Logit-Adjusted + Aux-Chroma Multi-Task Loss (`RFC-0013` §8)."""

    def __init__(
        self,
        quality_priors: Sequence[float] | np.ndarray | torch.Tensor | None = None,
        logit_adjust_tau: float = 0.0,
        sus_strict_weight: float = 1.0,
        bass_weight: float = 0.7,
        boundary_weight: float = 0.35,
        aux_chroma_weight: float = 0.25,
        boundary_pos_weight: float = 4.0,
        prior_floor: float = 1e-5,
    ) -> None:
        super().__init__()
        self.logit_adjust_tau = float(logit_adjust_tau)
        self.sus_strict_weight = float(max(0.0, min(1.0, sus_strict_weight)))
        self.bass_weight = float(bass_weight)
        self.boundary_weight = float(boundary_weight)
        self.aux_chroma_weight = float(aux_chroma_weight)
        self.boundary_pos_weight = float(boundary_pos_weight)
        self.prior_floor = float(prior_floor)

        if quality_priors is not None:
            pri = torch.as_tensor(quality_priors, dtype=torch.float32).flatten()
            if pri.numel() != 12:
                raise ValueError(f"Expected 12 quality priors, got shape {tuple(pri.shape)}")
            pri = torch.where(torch.isfinite(pri), pri, torch.zeros_like(pri)).clamp(min=0.0)
            pri_sum = pri.sum()
            if not bool(torch.isfinite(pri_sum)) or float(pri_sum.item()) <= 1e-12:
                pri = torch.full((12,), 1.0 / 12.0, dtype=torch.float32)
            else:
                pri = pri / pri_sum
            fl_raw = self.prior_floor if np.isfinite(self.prior_floor) else 0.0
            fl = min(max(fl_raw, 1e-12), 1.0 / 12.0)
            pri = (1.0 - 12.0 * fl) * pri + fl
            pri = pri / pri.sum()
            self.register_buffer("log_pi_q", torch.log(pri.clamp(min=1e-12)))
        else:
            self.register_buffer("log_pi_q", None)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        lambda_kd: float = 0.0,  # Accepted for drop-in Trainer parity (Track B cleanroom = 0.0)
    ) -> dict[str, torch.Tensor]:
        del lambda_kd
        # 1. Force strict FP32 math for numerical stability under AMP FP16
        root_logits = outputs["root_logits"].float()
        qual_logits_raw = outputs["quality_logits"].float()
        bass_logits = outputs["bass_logits"].float()
        bnd_logits = outputs["boundary_logits"].float()

        root_t = batch["root"].long()
        qual_t = batch["quality"].long()
        bass_t = batch["bass"].long()
        bnd_t = batch["boundary"].float()
        bnd_valid = batch.get("boundary_valid", (root_t != IGNORE_INDEX).float()) > 0.5
        sw = batch.get("sample_weight", torch.ones_like(bnd_t)).float()

        # 2. Menon Logit Adjustment strictly during training (`self.training == True`)
        if self.training and self.logit_adjust_tau > 0.0 and self.log_pi_q is not None:
            log_pi = self.log_pi_q.to(device=qual_logits_raw.device, dtype=torch.float32)
            qual_logits = qual_logits_raw + (self.logit_adjust_tau * log_pi).unsqueeze(0)
        else:
            qual_logits = qual_logits_raw

        # 3. Standard per-sample factored CE (safe against IGNORE_INDEX = -100)
        root_valid = root_t != IGNORE_INDEX
        qual_valid = qual_t != IGNORE_INDEX
        root_safe = torch.where(root_valid, root_t, torch.zeros_like(root_t))
        qual_safe = torch.where(qual_valid, qual_t, torch.zeros_like(qual_t))

        ce_root_vec = F.cross_entropy(root_logits, root_safe, reduction="none")
        ce_qual_vec = F.cross_entropy(qual_logits, qual_safe, reduction="none")

        # 4. Pitch-Class-Set (PCS) Equivalence CE on Aug x3 and Sus2(r) <-> Sus4((r+7)%12)
        pitched_root = (root_t >= 0) & (root_t < 12)
        aug_mask = pitched_root & (qual_t == AUG_QUAL_IDX)
        sus2_mask = pitched_root & (qual_t == SUS2_QUAL_IDX)
        sus4_mask = pitched_root & (qual_t == SUS4_QUAL_IDX)
        pcs_mask = aug_mask | sus2_mask | sus4_mask

        pcs_vec = torch.zeros_like(ce_root_vec)
        if bool(pcs_mask.any()):
            log_p133 = combine_factored_log_probs_133(root_logits, qual_logits)
            r_pitch = root_t.clamp(0, 11)

            if bool(aug_mask.any()):
                s_a0 = r_pitch * NUM_QUALITIES_PITCH + AUG_QUAL_IDX
                s_a1 = ((r_pitch + 4) % 12) * NUM_QUALITIES_PITCH + AUG_QUAL_IDX
                s_a2 = ((r_pitch + 8) % 12) * NUM_QUALITIES_PITCH + AUG_QUAL_IDX
                aug_lps = torch.stack(
                    [
                        log_p133.gather(1, s_a0.unsqueeze(1)).squeeze(1),
                        log_p133.gather(1, s_a1.unsqueeze(1)).squeeze(1),
                        log_p133.gather(1, s_a2.unsqueeze(1)).squeeze(1),
                    ],
                    dim=-1,
                )
                pcs_vec = torch.where(aug_mask, -torch.logsumexp(aug_lps, dim=-1), pcs_vec)

            if bool(sus2_mask.any()):
                s_s2_0 = r_pitch * NUM_QUALITIES_PITCH + SUS2_QUAL_IDX
                s_s2_1 = ((r_pitch + 7) % 12) * NUM_QUALITIES_PITCH + SUS4_QUAL_IDX
                sus2_lps = torch.stack(
                    [
                        log_p133.gather(1, s_s2_0.unsqueeze(1)).squeeze(1),
                        log_p133.gather(1, s_s2_1.unsqueeze(1)).squeeze(1),
                    ],
                    dim=-1,
                )
                pcs_vec = torch.where(sus2_mask, -torch.logsumexp(sus2_lps, dim=-1), pcs_vec)

            if bool(sus4_mask.any()):
                s_s4_0 = r_pitch * NUM_QUALITIES_PITCH + SUS4_QUAL_IDX
                s_s4_1 = ((r_pitch + 5) % 12) * NUM_QUALITIES_PITCH + SUS2_QUAL_IDX
                sus4_lps = torch.stack(
                    [
                        log_p133.gather(1, s_s4_0.unsqueeze(1)).squeeze(1),
                        log_p133.gather(1, s_s4_1.unsqueeze(1)).squeeze(1),
                    ],
                    dim=-1,
                )
                pcs_vec = torch.where(sus4_mask, -torch.logsumexp(sus4_lps, dim=-1), pcs_vec)

        std_root_mask = root_valid & (~pcs_mask)
        std_qual_mask = qual_valid & (~pcs_mask)
        std_chord_vec = (
            torch.where(std_root_mask, ce_root_vec, torch.zeros_like(ce_root_vec))
            + torch.where(std_qual_mask, ce_qual_vec, torch.zeros_like(ce_qual_vec))
        )
        # Sus2/Sus4 strict factored CE (default 1.0) or convex PCS blend; Aug ALWAYS remains 100% pure 3-fold PCS
        sus_mask = sus2_mask | sus4_mask
        if bool(sus_mask.any()) and self.sus_strict_weight > 0.0:
            sus_strict_vec = ce_root_vec + ce_qual_vec
            if self.sus_strict_weight >= 1.0:
                pcs_chord_vec = torch.where(sus_mask, sus_strict_vec, pcs_vec)
            else:
                sus_blend_vec = (1.0 - self.sus_strict_weight) * pcs_vec + self.sus_strict_weight * sus_strict_vec
                pcs_chord_vec = torch.where(sus_mask, sus_blend_vec, pcs_vec)
        else:
            pcs_chord_vec = pcs_vec
        per_sample_chord = torch.where(pcs_mask, pcs_chord_vec, std_chord_vec)
        chord_valid = root_valid | qual_valid
        loss_chord = _masked_weighted_mean(per_sample_chord, chord_valid, sw)

        # Diagnostic sub-losses (no double-counting in `total`)
        loss_root = _masked_weighted_mean(ce_root_vec, std_root_mask, sw)
        loss_qual = _masked_weighted_mean(ce_qual_vec, std_qual_mask, sw)
        loss_pcs = _masked_weighted_mean(pcs_vec, pcs_mask, sw)

        # 5. Bass & Boundary losses (always strictly supervising true bass/boundary)
        bass_valid = bass_t != IGNORE_INDEX
        bass_safe = torch.where(bass_valid, bass_t, torch.zeros_like(bass_t))
        loss_bass = _masked_weighted_mean(
            F.cross_entropy(bass_logits, bass_safe, reduction="none"),
            bass_valid,
            sw,
        )

        pos_w = torch.tensor(self.boundary_pos_weight, dtype=torch.float32, device=bnd_logits.device)
        loss_bnd = _masked_weighted_mean(
            F.binary_cross_entropy_with_logits(bnd_logits, bnd_t, pos_weight=pos_w, reduction="none"),
            bnd_valid,
            sw,
        )

        # 6. Training-only Auxiliary 12-dim Clean-Chord Chroma BCE
        loss_chroma = loss_chord * 0.0
        if (
            self.aux_chroma_weight > 0.0
            and "chroma_logits" in outputs
            and "aux_chroma" in batch
        ):
            chroma_logits = outputs["chroma_logits"].float()
            chroma_t = batch["aux_chroma"].float().clamp(0.0, 1.0)
            default_c_valid = (root_valid & qual_valid).float()
            chroma_valid = (batch.get("aux_chroma_valid", default_c_valid) > 0.5) & root_valid & qual_valid
            bce_c = F.binary_cross_entropy_with_logits(chroma_logits, chroma_t, reduction="none").mean(dim=-1)
            loss_chroma = _masked_weighted_mean(bce_c, chroma_valid, sw)

        loss_hard = (
            loss_chord
            + self.bass_weight * loss_bass
            + self.boundary_weight * loss_bnd
            + self.aux_chroma_weight * loss_chroma
        )
        loss_kd = loss_hard * 0.0

        return {
            "loss": loss_hard,
            "loss_hard": loss_hard,
            "loss_kd": loss_kd,
            "loss_chord": loss_chord,
            "loss_root": loss_root,
            "loss_qual": loss_qual,
            "loss_pcs": loss_pcs,
            "loss_bass": loss_bass,
            "loss_bnd": loss_bnd,
            "loss_chroma": loss_chroma,
        }
