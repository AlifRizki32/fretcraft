"""FretCraftNet-Tiny Student Architecture (`~1.17M` params, ONNX opset 17 & MatMul-INT8 friendly).

Pipeline:
1. 2D Depthwise-Separable Conv Frontend (`144` CQT bins -> `18` compressed freq groups x `64` ch)
2. Frequency Projection (`Linear(1152, 128)` + `LayerNorm`) + static sinusoidal positional encoding
3. 4-Layer Macaron Conformer (`d_model=128`, `d_ff=256`, `n_heads=4`, `kernel_size=15`) with explicit
   `MatMul` MHSA (`Linear` + `torch.matmul`) for clean ONNX opset 17 export and `MatMul`-only INT8
   quantization in Tahap 05
4. Multi-Task Structured Head at causal target index `target_pos = W - 1 - L_a`:
   `Root (13)`, `Quality (12)`, `Bass (13)`, `Boundary (1)` with post-hoc scalar Temperature Scaling.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DepthwiseSeparableConv2d(nn.Module):
    """2D Depthwise-Separable Conv block with BatchNorm2d + SiLU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: tuple[int, int] = (1, 1),
        residual: bool = False,
    ) -> None:
        super().__init__()
        self.residual = residual and (in_channels == out_channels) and (stride == (1, 1))
        self.dw = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.pw = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.dw(x)))
        out = self.act(self.bn2(self.pw(out)))
        if self.residual:
            out = out + x
        return out


class ConformerFeedForward(nn.Module):
    """Half-step Macaron Feed-Forward Network."""

    def __init__(self, d_model: int = 128, d_ff: int = 256, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff)
        self.act = nn.SiLU()
        self.drop1 = nn.Dropout(dropout)
        self.w2 = nn.Linear(d_ff, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.drop1(self.act(self.w1(h)))
        return self.drop2(self.w2(h))


class StaticSelfAttention(nn.Module):
    """Explicit MatMul Multi-Head Self-Attention (no dynamic KV cache, ONNX opset 17 & INT8 safe)."""

    def __init__(self, d_model: int = 128, n_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        probs = self.attn_drop(F.softmax(scores, dim=-1))
        ctx = torch.matmul(probs, v)
        ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_drop(self.out_proj(ctx))


class ConformerConvModule(nn.Module):
    """Conformer 1D depthwise temporal convolution module (`kernel_size=15`)."""

    def __init__(self, d_model: int = 128, kernel_size: int = 15, dropout: float = 0.1) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd for symmetric padding")
        self.norm = nn.LayerNorm(d_model)
        self.pw_in = nn.Linear(d_model, 2 * d_model)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model,
            bias=True,
        )
        self.bn = nn.BatchNorm1d(d_model)
        self.act = nn.SiLU()
        self.pw_out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        a, b = self.pw_in(h).chunk(2, dim=-1)
        h = a * torch.sigmoid(b)  # GLU
        h = h.transpose(1, 2)  # (B, D, W)
        h = self.act(self.bn(self.dw(h)))
        h = h.transpose(1, 2)  # (B, W, D)
        return self.drop(self.pw_out(h))


class MacaronConformerLayer(nn.Module):
    """Single Macaron-style Conformer block (FFN/2 -> MHSA -> Conv -> FFN/2 -> LayerNorm)."""

    def __init__(
        self,
        d_model: int = 128,
        d_ff: int = 256,
        n_heads: int = 4,
        conv_kernel_size: int = 15,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.ffn1 = ConformerFeedForward(d_model, d_ff, dropout)
        self.mhsa = StaticSelfAttention(d_model, n_heads, dropout)
        self.conv = ConformerConvModule(d_model, conv_kernel_size, dropout)
        self.ffn2 = ConformerFeedForward(d_model, d_ff, dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        x = x + self.mhsa(x)
        x = x + self.conv(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)


def _build_sinusoidal_pe(max_len: int, d_model: int) -> torch.Tensor:
    pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(1, max_len, d_model, dtype=torch.float32)
    pe[0, :, 0::2] = torch.sin(pos * div)
    pe[0, :, 1::2] = torch.cos(pos * div)
    return pe


class FretCraftNetTiny(nn.Module):
    """~1.17M parameter Student chord model for browser WASM + ONNX Runtime Web."""

    def __init__(
        self,
        num_cqt_bins: int = 144,
        d_model: int = 128,
        d_ff: int = 256,
        n_heads: int = 4,
        num_layers: int = 4,
        conv_kernel_size: int = 15,
        dropout: float = 0.1,
        lookahead: int = 2,
        max_window_len: int = 64,
        use_aux_chroma: bool = False,
    ) -> None:
        super().__init__()
        if num_cqt_bins != 144:
            raise ValueError(f"Expected 144 CQT bins, got {num_cqt_bins}")
        self.d_model = d_model
        self.lookahead = int(lookahead)
        self.use_aux_chroma = bool(use_aux_chroma)

        # 2D Depthwise-Separable Conv Frontend: 144 -> 72 -> 36 -> 18 bins x 64 channels
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=(1, 2), padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        self.ds1 = DepthwiseSeparableConv2d(32, 64, stride=(1, 2), residual=False)
        self.ds2 = DepthwiseSeparableConv2d(64, 64, stride=(1, 2), residual=False)
        self.ds3 = DepthwiseSeparableConv2d(64, 64, stride=(1, 1), residual=True)

        self.freq_proj = nn.Sequential(
            nn.Linear(64 * 18, d_model),
            nn.LayerNorm(d_model),
        )
        self.register_buffer("pos_enc", _build_sinusoidal_pe(max_window_len, d_model), persistent=False)

        self.conformer = nn.ModuleList(
            [
                MacaronConformerLayer(
                    d_model=d_model,
                    d_ff=d_ff,
                    n_heads=n_heads,
                    conv_kernel_size=conv_kernel_size,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        # Multi-Task Structured Head
        self.root_head = nn.Linear(d_model, 13)
        self.quality_head = nn.Linear(d_model, 12)
        self.bass_head = nn.Linear(d_model, 13)
        self.boundary_head = nn.Linear(d_model, 1)
        # Optional training-only 12-dim clean-chord chroma regularizer (dropped before ONNX export)
        self.aux_chroma_head: nn.Linear | None = nn.Linear(d_model, 12) if self.use_aux_chroma else None

        # Post-hoc scalar Temperature Scaling parameters (1 per head; zero inference overhead when exported)
        self.temp_root = nn.Parameter(torch.ones(1), requires_grad=False)
        self.temp_quality = nn.Parameter(torch.ones(1), requires_grad=False)
        self.temp_bass = nn.Parameter(torch.ones(1), requires_grad=False)
        self.temp_boundary = nn.Parameter(torch.ones(1), requires_grad=False)

    def encode_sequence(self, x: torch.Tensor) -> torch.Tensor:
        """Encodes `(B, W, 144)` normalized log-CQT windows -> `(B, W, d_model)`."""
        bsz, seq_len, _ = x.shape
        h = self.stem(x.unsqueeze(1))
        h = self.ds1(h)
        h = self.ds2(h)
        h = self.ds3(h)  # (B, 64, W, 18)
        h = h.permute(0, 2, 1, 3).contiguous().view(bsz, seq_len, 64 * 18)
        h = self.freq_proj(h) + self.pos_enc[:, :seq_len, :]
        for layer in self.conformer:
            h = layer(h)
        return h

    def forward(
        self,
        x: torch.Tensor,
        lookahead: int | None = None,
        apply_temperature: bool = False,
        include_aux: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Runs target prediction at index `W - 1 - L_a` (causal `L_a=2` or symmetric `L_a=15`)."""
        seq_len = x.shape[1]
        la = self.lookahead if lookahead is None else int(lookahead)
        target_pos = seq_len - 1 - la
        if target_pos < 0 or target_pos >= seq_len:
            raise ValueError(f"Invalid lookahead={la} for window_len={seq_len}")

        seq_emb = self.encode_sequence(x)
        h_target = seq_emb[:, target_pos, :]  # (B, d_model)

        root_logits = self.root_head(h_target)
        qual_logits = self.quality_head(h_target)
        bass_logits = self.bass_head(h_target)
        bnd_logits = self.boundary_head(h_target).squeeze(-1)

        if apply_temperature:
            root_logits = root_logits / self.temp_root.clamp(min=0.05)
            qual_logits = qual_logits / self.temp_quality.clamp(min=0.05)
            bass_logits = bass_logits / self.temp_bass.clamp(min=0.05)
            bnd_logits = bnd_logits / self.temp_boundary.clamp(min=0.05)

        out: dict[str, torch.Tensor] = {
            "root_logits": root_logits,
            "quality_logits": qual_logits,
            "bass_logits": bass_logits,
            "boundary_logits": bnd_logits,
        }
        if include_aux and self.aux_chroma_head is not None:
            out["chroma_logits"] = self.aux_chroma_head(h_target)
        return out

    def forward_export(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Static ONNX opset 17 export entry returning `(root_logits, qual_logits, bass_logits, boundary_prob)`."""
        out = self.forward(x, lookahead=self.lookahead, apply_temperature=True, include_aux=False)
        return (
            out["root_logits"],
            out["quality_logits"],
            out["bass_logits"],
            torch.sigmoid(out["boundary_logits"]),
        )


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Returns exact parameter count matching ONNX weights (all registered params or trainable only)."""
    return sum(p.numel() for p in model.parameters() if (not trainable_only or p.requires_grad))


def combine_factored_log_probs_133(
    root_logits: torch.Tensor, quality_logits: torch.Tensor
) -> torch.Tensor:
    """Converts factored `(B, 13)` Root & `(B, 12)` Quality logits into `(B, 133)` chord log-probs.

    Matches `crates/fretcraft-core/src/viterbi.rs` indexing:
    - states `0..131`: `state = root * 11 + quality`, score = `logP(root) + logP(quality)`
    - state `132` (`N`): score = `0.5 * (logP(root=N) + logP(quality=N))` (re-normalized via log_softmax).
    """
    log_r = F.log_softmax(root_logits, dim=-1)
    log_q = F.log_softmax(quality_logits, dim=-1)
    chord_grid = (log_r[:, :12].unsqueeze(-1) + log_q[:, :11].unsqueeze(-2)).reshape(-1, 132)
    n_score = 0.5 * (log_r[:, 12:13] + log_q[:, 11:12])
    raw_133 = torch.cat([chord_grid, n_score], dim=-1)
    return F.log_softmax(raw_133, dim=-1)


def calibrate_temperatures(
    model: FretCraftNetTiny,
    val_logits: dict[str, torch.Tensor],
    val_targets: dict[str, torch.Tensor],
    ignore_index: int = -100,
    lr: float = 0.05,
    steps: int = 80,
) -> dict[str, float]:
    """Fits post-hoc scalar Temperature Scaling on frozen validation logits (1 scalar per head)."""
    fitted: dict[str, float] = {}
    head_specs = [
        ("root", model.temp_root, val_logits["root_logits"], val_targets["root"], "ce"),
        ("quality", model.temp_quality, val_logits["quality_logits"], val_targets["quality"], "ce"),
        ("bass", model.temp_bass, val_logits["bass_logits"], val_targets["bass"], "ce"),
        ("boundary", model.temp_boundary, val_logits["boundary_logits"], val_targets["boundary"], "bce"),
    ]
    for name, buf, logits, tgt, kind in head_specs:
        logits_d = logits.detach().float()
        if kind == "ce":
            valid = tgt != ignore_index
            if not bool(valid.any()):
                fitted[name] = 1.0
                continue
            l_use = logits_d[valid]
            t_use = tgt[valid].long()
        else:
            valid = tgt >= 0.0
            if not bool(valid.any()):
                fitted[name] = 1.0
                continue
            l_use = logits_d[valid]
            t_use = tgt[valid].float()

        log_temp = torch.zeros(1, dtype=torch.float32, device=logits_d.device, requires_grad=True)
        opt = torch.optim.Adam([log_temp], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            temp = torch.exp(log_temp).clamp(0.1, 10.0)
            loss = (
                F.cross_entropy(l_use / temp, t_use)
                if kind == "ce"
                else F.binary_cross_entropy_with_logits(l_use / temp, t_use)
            )
            loss.backward()
            opt.step()
        val_t = float(torch.exp(log_temp.detach()).clamp(0.1, 10.0).item())
        with torch.no_grad():
            buf.fill_(val_t)
        fitted[name] = round(val_t, 5)
    return fitted


def compute_multiclass_ece(
    logits: torch.Tensor,
    targets: torch.Tensor,
    n_bins: int = 15,
    ignore_index: int = -100,
) -> float:
    """Computes Expected Calibration Error (ECE) over non-ignored multiclass logits."""
    valid = targets != ignore_index
    if not bool(valid.any()):
        return 0.0
    probs = F.softmax(logits[valid].detach().float(), dim=-1)
    confs, preds = probs.max(dim=-1)
    accs = (preds == targets[valid].long()).float()
    total = float(accs.numel())
    ece = 0.0
    edges = torch.linspace(0.0, 1.0, n_bins + 1, device=probs.device)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (confs >= lo) & (confs <= hi if b == n_bins - 1 else confs < hi)
        cnt = int(in_bin.sum().item())
        if cnt > 0:
            ece += (cnt / total) * float(torch.abs(accs[in_bin].mean() - confs[in_bin].mean()).item())
    return float(ece)


def compute_binary_ece(
    logits: torch.Tensor,
    targets: torch.Tensor,
    n_bins: int = 15,
) -> float:
    """Computes Expected Calibration Error (ECE) for binary boundary head (`targets >= 0`)."""
    valid = targets >= 0.0
    if not bool(valid.any()):
        return 0.0
    p1 = torch.sigmoid(logits[valid].detach().float())
    confs = torch.maximum(p1, 1.0 - p1)
    preds = (p1 >= 0.5).float()
    accs = (preds == (targets[valid].float() >= 0.5).float()).float()
    total = float(accs.numel())
    ece = 0.0
    edges = torch.linspace(0.0, 1.0, n_bins + 1, device=p1.device)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (confs >= lo) & (confs <= hi if b == n_bins - 1 else confs < hi)
        cnt = int(in_bin.sum().item())
        if cnt > 0:
            ece += (cnt / total) * float(torch.abs(accs[in_bin].mean() - confs[in_bin].mean()).item())
    return float(ece)


def evaluate_head_eces(
    logits_dict: dict[str, torch.Tensor],
    targets_dict: dict[str, torch.Tensor],
    temps: dict[str, float] | None = None,
    n_bins: int = 15,
    ignore_index: int = -100,
) -> dict[str, float]:
    """Computes ECE per head (`root`, `quality`, `bass`, `boundary`) plus combined 133-state ECE."""
    t_r = max(float((temps or {}).get("root", 1.0)), 0.05)
    t_q = max(float((temps or {}).get("quality", 1.0)), 0.05)
    t_b = max(float((temps or {}).get("bass", 1.0)), 0.05)
    t_d = max(float((temps or {}).get("boundary", 1.0)), 0.05)

    r_log = logits_dict["root_logits"].detach().float() / t_r
    q_log = logits_dict["quality_logits"].detach().float() / t_q
    b_log = logits_dict["bass_logits"].detach().float() / t_b
    d_log = logits_dict["boundary_logits"].detach().float() / t_d

    r_tgt = targets_dict["root"].long()
    q_tgt = targets_dict["quality"].long()
    valid_133 = (r_tgt != ignore_index) & (q_tgt != ignore_index) & (r_tgt >= 0) & (q_tgt >= 0)
    state_tgt = torch.full_like(r_tgt, ignore_index)
    is_n = valid_133 & ((r_tgt == 12) | (q_tgt == 11))
    is_chord = valid_133 & (~is_n)
    state_tgt[is_n] = 132
    state_tgt[is_chord] = r_tgt[is_chord] * 11 + q_tgt[is_chord]
    log_133 = combine_factored_log_probs_133(r_log, q_log)

    return {
        "root": round(compute_multiclass_ece(r_log, r_tgt, n_bins=n_bins, ignore_index=ignore_index), 6),
        "quality": round(compute_multiclass_ece(q_log, q_tgt, n_bins=n_bins, ignore_index=ignore_index), 6),
        "bass": round(compute_multiclass_ece(b_log, targets_dict["bass"], n_bins=n_bins, ignore_index=ignore_index), 6),
        "boundary": round(compute_binary_ece(d_log, targets_dict["boundary"], n_bins=n_bins), 6),
        "state_133": round(compute_multiclass_ece(log_133, state_tgt, n_bins=n_bins, ignore_index=ignore_index), 6),
    }
