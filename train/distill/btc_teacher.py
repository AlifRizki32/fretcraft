"""BTC-ISMIR19 Teacher marginalization (170 -> Root 13 & Quality 12) & continuous-time KD alignment.

Track A ONLY (`CC BY-NC-SA 4.0` if trained with external BTC-ISMIR19 weights).
Track B Cleanroom (`MIT`/`Apache-2.0`) NEVER loads external BTC weights and sets `lambda_kd = 0.0`.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BTC_ROOTS: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
BTC_QUALITIES_14: tuple[str, ...] = (
    "maj",
    "min",
    "dim",
    "aug",
    "min6",
    "maj6",
    "min7",
    "minmaj7",
    "7",
    "maj7",
    "dim7",
    "hdim7",
    "sus2",
    "sus4",
)

FRETCRAFT_QUALITIES_12: tuple[str, ...] = (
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

# Exact mapping aligned 100% with `shared/chord_vocab.json` (`oov_quality_mapping`)
BTC_TO_FRETCRAFT_QUAL: dict[str, str] = {
    "maj": "maj",
    "min": "min",
    "dim": "dim",
    "aug": "aug",
    "min6": "min",
    "maj6": "maj",
    "min7": "min7",
    "minmaj7": "min",
    "7": "7",
    "maj7": "maj7",
    "dim7": "dim",
    "hdim7": "hdim7",
    "sus2": "sus2",
    "sus4": "sus4",
}

# Verified `fretcraft-core` theoretical causal group delays in 22,050 Hz samples (`cqt.rs`)
CAUSAL_GROUP_DELAY_SAMPLES: dict[str, float] = {
    "sym_hann": 5183.291,
    "asym_dual_hann": 2143.291,
    "causal_gammatone": 2143.291,
    "hybrid_asym_vqt": 1407.291,
}


def build_btc170_marginal_matrices() -> tuple[np.ndarray, np.ndarray]:
    """Builds exact `(170, 13)` Root and `(170, 12)` Quality probability marginalization matrices."""
    mat_root = np.zeros((170, 13), dtype=np.float32)
    mat_qual = np.zeros((170, 12), dtype=np.float32)
    for r_idx in range(12):
        for q_btc_idx, q_btc_name in enumerate(BTC_QUALITIES_14):
            btc_idx = r_idx * 14 + q_btc_idx
            mat_root[btc_idx, r_idx] = 1.0
            fc_q_name = BTC_TO_FRETCRAFT_QUAL[q_btc_name]
            fc_q_idx = FRETCRAFT_QUALITIES_12.index(fc_q_name)
            mat_qual[btc_idx, fc_q_idx] = 1.0

    # Index 168 = N; Index 169 = X (unknown -> excluded from Teacher probability mass)
    mat_root[168, 12] = 1.0
    mat_qual[168, 11] = 1.0
    return mat_root, mat_qual


BTC170_TO_ROOT13, BTC170_TO_QUAL12 = build_btc170_marginal_matrices()


def marginalize_btc170_probs(
    logits_170: np.ndarray | torch.Tensor, temperature: float = 1.0
) -> tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]:
    """Marginalizes BTC 170-class logits into FretCraft `(Root 13, Quality 12)` probability distributions."""
    t = max(float(temperature), 1e-4)
    if isinstance(logits_170, torch.Tensor):
        probs = F.softmax(logits_170.float() / t, dim=-1)
        m_r = torch.as_tensor(BTC170_TO_ROOT13, dtype=probs.dtype, device=probs.device)
        m_q = torch.as_tensor(BTC170_TO_QUAL12, dtype=probs.dtype, device=probs.device)
        # Zero out X (index 169) via matrix column sums and renormalize cleanly
        p_r = torch.matmul(probs, m_r)
        p_q = torch.matmul(probs, m_q)
        p_r = p_r / p_r.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        p_q = p_q / p_q.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return p_r, p_q

    arr = np.asarray(logits_170, dtype=np.float32) / np.float32(t)
    arr = arr - np.max(arr, axis=-1, keepdims=True)
    exp = np.exp(arr)
    probs = exp / np.maximum(np.sum(exp, axis=-1, keepdims=True), 1e-8)
    p_r = probs @ BTC170_TO_ROOT13
    p_q = probs @ BTC170_TO_QUAL12
    p_r = p_r / np.maximum(np.sum(p_r, axis=-1, keepdims=True), 1e-8)
    p_q = p_q / np.maximum(np.sum(p_q, axis=-1, keepdims=True), 1e-8)
    return p_r.astype(np.float32), p_q.astype(np.float32)


def student_frame_times_sec(
    num_frames: int,
    sr: int = 22_050,
    hop_size: int = 1024,
    group_delay_samples: float = 2143.291,
) -> np.ndarray:
    """Acoustic peak timestamps (sec) for causal Student CQT frames (`crates/fretcraft-core/src/cqt.rs`)."""
    edge_samples = (np.arange(num_frames, dtype=np.float64) + 1.0) * hop_size - 1.0
    return (edge_samples - float(group_delay_samples)) / float(sr)


def teacher_frame_times_sec(
    num_frames: int,
    sr: int = 22_050,
    hop_size: int = 2048,
) -> np.ndarray:
    """Centered acoustic timestamps (sec) for Teacher `librosa.cqt(..., hop_length=2048, center=True)`."""
    return (np.arange(num_frames, dtype=np.float64) * hop_size) / float(sr)


def align_teacher_to_student_continuous(
    teacher_seq: np.ndarray,
    num_student_frames: int,
    sr: int = 22_050,
    student_hop: int = 1024,
    teacher_hop: int = 2048,
    group_delay_samples: float | str = 2143.291,
    lookahead_frames: int = 0,
) -> np.ndarray:
    """Linearly interpolates Teacher `(T_tea, C)` features/logits/probs onto Student continuous time grid.

    Maps physical time `t_student(f)` (accounting for causal window `group_delay_samples`) onto
    `t_teacher(k)` WITHOUT naive integer index doubling `n // 2` (eliminating lag/phase bias).
    """
    seq = np.asarray(teacher_seq, dtype=np.float32)
    if seq.ndim != 2 or seq.shape[0] == 0:
        raise ValueError(f"Expected 2D non-empty teacher_seq, got {seq.shape}")

    gd = (
        CAUSAL_GROUP_DELAY_SAMPLES[group_delay_samples]
        if isinstance(group_delay_samples, str)
        else float(group_delay_samples)
    )
    # Note: Window supervision target sits at `t_target` inside a window ending at `t_target + lookahead`.
    # The Student feature emission at `f = t_target` itself carries group delay `gd`.
    _ = int(lookahead_frames)  # Target time corresponds to acoustic frame `f`
    t_stu = student_frame_times_sec(num_student_frames, sr=sr, hop_size=student_hop, group_delay_samples=gd)
    t_tea = teacher_frame_times_sec(seq.shape[0], sr=sr, hop_size=teacher_hop)

    if seq.shape[0] == 1:
        return np.repeat(seq, num_student_frames, axis=0)

    # Continuous fractional position inside Teacher grid
    dt_tea = float(teacher_hop) / float(sr)
    pos = np.clip((t_stu - t_tea[0]) / dt_tea, 0.0, float(seq.shape[0] - 1))
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, seq.shape[0] - 1)
    w = (pos - i0.astype(np.float64)).astype(np.float32)[:, None]
    out = (1.0 - w) * seq[i0] + w * seq[i1]
    return np.ascontiguousarray(out, dtype=np.float32)


def build_teacher_lookahead_mask(seq_len: int, lookahead_teacher_frames: int) -> torch.Tensor:
    """Builds boolean attention mask (`True` = masked/forbidden) for `Teacher-LA` ablations (Tahap 04.5)."""
    idx = torch.arange(seq_len)
    # Query at position i can attend to keys j <= i + lookahead_teacher_frames
    return idx.unsqueeze(0) > (idx.unsqueeze(1) + int(lookahead_teacher_frames))


class BtcTeacherWrapper(nn.Module):
    """Lightweight MIT-cleanroom interface for BTC-ISMIR19 / Teacher-LA distillation in Track A."""

    def __init__(
        self,
        num_cqt_bins: int = 144,
        d_model: int = 128,
        n_heads: int = 4,
        num_layers: int = 2,
        lookahead_teacher_frames: int | None = None,
    ) -> None:
        super().__init__()
        self.lookahead_teacher_frames = lookahead_teacher_frames
        self.in_proj = nn.Linear(num_cqt_bins, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=256, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.head_170 = nn.Linear(d_model, 170)

    def forward(self, x_teacher_cqt: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x_teacher_cqt)
        mask = None
        if self.lookahead_teacher_frames is not None:
            mask = build_teacher_lookahead_mask(h.shape[1], self.lookahead_teacher_frames).to(h.device)
        h = self.encoder(h, mask=mask)
        return self.head_170(h)

    def load_external_weights_track_a(self, ckpt_path: str) -> None:
        """Loads external BTC checkpoint weights strictly for Track A (`CC BY-NC-SA 4.0`) only."""
        state: dict[str, Any] = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        self.load_state_dict(state, strict=False)
