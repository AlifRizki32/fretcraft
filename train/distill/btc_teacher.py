"""BTC-ISMIR19 Teacher marginalization (170 -> Root 13 & Quality 12) & continuous-time KD alignment.

Track A ONLY (`CC BY-NC-SA 4.0` if trained with external BTC-ISMIR19 weights).
Track B Cleanroom (`MIT`/`Apache-2.0`) NEVER loads external BTC weights and sets `lambda_kd = 0.0`.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BTC_ROOTS: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
# Exact upstream `jayg996/BTC-ISMIR19/utils/mir_eval_modules.py` ordering (`quality_list`)
BTC_QUALITIES_14: tuple[str, ...] = (
    "min",
    "maj",
    "dim",
    "aug",
    "min6",
    "maj6",
    "min7",
    "minmaj7",
    "maj7",
    "7",
    "dim7",
    "hdim7",
    "sus2",
    "sus4",
)
BTC_X_INDEX = 168
BTC_N_INDEX = 169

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

    # Exact upstream `BTC-ISMIR19`: index 168 = X (unknown -> 0 mass), index 169 = N (no-chord)
    mat_root[BTC_N_INDEX, 12] = 1.0
    mat_qual[BTC_N_INDEX, 11] = 1.0
    return mat_root, mat_qual


def btc170_idx_to_harte(idx: int) -> str:
    """Maps a `0..169` BTC-ISMIR19 large-vocabulary class index directly to a Harte chord symbol."""
    i = int(idx)
    if i == BTC_N_INDEX:
        return "N"
    if i == BTC_X_INDEX or i < 0 or i > BTC_N_INDEX:
        return "X"
    root_name = BTC_ROOTS[i // 14]
    qual_name = BTC_QUALITIES_14[i % 14]
    if qual_name == "maj":
        return root_name
    return f"{root_name}:{qual_name}"


def convert_log1p_cqt_to_btc_log_domain(
    x_log1p: np.ndarray,
    mean: float | np.ndarray = 0.0,
    std: float | np.ndarray = 1.0,
) -> np.ndarray:
    """Converts `02B` shard `log1p(|CQT|)` features to exact `BTC-ISMIR19` `ln(|CQT| + 1e-6)` & Z-norm domain."""
    arr = np.asarray(x_log1p, dtype=np.float32)
    mag = np.maximum(np.expm1(np.clip(arr, 0.0, 20.0)), 0.0)
    log_cqt = np.log(mag + np.float32(1e-6))
    mean_arr = np.asarray(mean, dtype=np.float32)
    std_arr = np.maximum(np.asarray(std, dtype=np.float32), np.float32(1e-6))
    return ((log_cqt - mean_arr) / std_arr).astype(np.float32)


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


BTC_ISMIR19_REPO_URL = "https://github.com/jayg996/BTC-ISMIR19.git"
BTC_TIMESTEP = 108
BTC_NUM_CLASSES = 170


class _OfficialBtcLogitAdapter(nn.Module):
    """Wraps upstream `jayg996/BTC-ISMIR19` `BTC_model` to expose raw `(B, T, 170)` logits."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def forward(self, x_teacher_cqt: torch.Tensor) -> torch.Tensor:
        if hasattr(self.inner, "self_attn_layers") and hasattr(self.inner, "output_layer"):
            hidden, _ = self.inner.self_attn_layers(x_teacher_cqt)
            out_l = self.inner.output_layer
            if hasattr(out_l, "output_projection"):
                logits = out_l.output_projection(hidden)
            else:
                logits = out_l(hidden)
            if isinstance(logits, torch.Tensor) and logits.shape[-1] == BTC_NUM_CLASSES:
                return logits
        bsz, seq_len, _ = x_teacher_cqt.shape
        dummy_lbl = torch.zeros((bsz, seq_len), dtype=torch.long, device=x_teacher_cqt.device)
        out = self.inner(x_teacher_cqt, dummy_lbl)
        if isinstance(out, torch.Tensor) and out.shape[-1] == BTC_NUM_CLASSES:
            return out
        if isinstance(out, (tuple, list)):
            for item in out:
                if isinstance(item, torch.Tensor) and item.ndim == 3 and item.shape[-1] == BTC_NUM_CLASSES:
                    return item
        raise RuntimeError("Could not extract (B, T, 170) logits from official BTC_model")


def _patch_upstream_btc_repo_compat(repo_dir: Path) -> None:
    """Patches deprecated `np.float` and unsafe `yaml.load` inside cloned `BTC-ISMIR19` for Py3.11+/NumPy2."""
    tm_p = repo_dir / "utils" / "transformer_modules.py"
    if tm_p.exists():
        txt = tm_p.read_text(encoding="utf-8", errors="replace")
        patched = txt.replace("astype(np.float)", "astype(np.float64)")
        if patched != txt:
            tm_p.write_text(patched, encoding="utf-8")
    hp_p = repo_dir / "utils" / "hparams.py"
    if hp_p.exists():
        txt = hp_p.read_text(encoding="utf-8", errors="replace")
        patched = txt.replace("yaml.load(f)", "yaml.safe_load(f)")
        if patched != txt:
            hp_p.write_text(patched, encoding="utf-8")


def load_btc_ismir19_teacher_track_a(
    cache_dir: Path,
    device: str | torch.device = "cpu",
    allow_download: bool = True,
    allow_fallback: bool = True,
) -> dict[str, Any]:
    """Loads official `BTC-ISMIR19` large-vocab (170-class) Teacher for Track A (`CC BY-NC-SA 4.0`).

    On Kaggle GPU (`allow_download=True`), shallow-clones `jayg996/BTC-ISMIR19` if missing, patches
    NumPy 2.x / PyYAML 6.x compat inside the cloned cache dir, and loads `test/btc_model_large_voca.pt`
    plus checkpoint `(mean, std)` statistics.
    """
    cache_dir = Path(cache_dir)
    repo_dir = cache_dir / "BTC-ISMIR19"
    dev = torch.device(device)
    load_err: str | None = None

    if allow_download and not (repo_dir / "test" / "btc_model_large_voca.pt").exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(
                ["git", "clone", "--depth", "1", BTC_ISMIR19_REPO_URL, str(repo_dir)],
                check=True,
                capture_output=True,
                text=True,
            )
        except Exception as exc:
            load_err = f"git clone failed ({type(exc).__name__})"

    ckpt_p = repo_dir / "test" / "btc_model_large_voca.pt"
    cfg_p = repo_dir / "run_config.yaml"
    if ckpt_p.exists():
        added_path = False
        try:
            _patch_upstream_btc_repo_compat(repo_dir)
            if str(repo_dir) not in sys.path:
                sys.path.insert(0, str(repo_dir))
                added_path = True
            import yaml  # type: ignore
            from btc_model import BTC_model  # type: ignore

            raw_cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
            model_cfg = dict(raw_cfg["model"])
            model_cfg["num_chords"] = BTC_NUM_CLASSES
            model_cfg["probs_out"] = True

            ckpt = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
            raw_model = BTC_model(config=model_cfg)
            state_d = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
            raw_model.load_state_dict(state_d, strict=True)
            adapter = _OfficialBtcLogitAdapter(raw_model).to(dev).eval()
            with torch.no_grad():
                probe = adapter(torch.zeros((1, BTC_TIMESTEP, 144), dtype=torch.float32, device=dev))
            if tuple(probe.shape) != (1, BTC_TIMESTEP, BTC_NUM_CLASSES) or not torch.isfinite(probe).all():
                raise RuntimeError(f"Invalid BTC probe output shape/finite: {tuple(probe.shape)}")
            mean_raw = ckpt.get("mean", 0.0) if isinstance(ckpt, dict) else 0.0
            std_raw = ckpt.get("std", 1.0) if isinstance(ckpt, dict) else 1.0
            mean_arr = np.asarray(mean_raw.detach().cpu().numpy() if hasattr(mean_raw, "detach") else mean_raw, dtype=np.float32)
            std_arr = np.asarray(std_raw.detach().cpu().numpy() if hasattr(std_raw, "detach") else std_raw, dtype=np.float32)
            return {
                "model": adapter,
                "mean": mean_arr.tolist(),
                "std": np.maximum(std_arr, np.float32(1e-6)).tolist(),
                "timestep": int(model_cfg.get("timestep", BTC_TIMESTEP)),
                "is_official_btc": True,
                "source": str(ckpt_p),
                "license": "CC BY-NC-SA 4.0",
            }
        except Exception as exc:
            load_err = f"official BTC load failed ({type(exc).__name__}: {exc})"
        finally:
            if added_path and str(repo_dir) in sys.path:
                sys.path.remove(str(repo_dir))

    if not allow_fallback:
        raise RuntimeError(load_err or f"Missing BTC-ISMIR19 checkpoint at {ckpt_p}")

    fallback = BtcTeacherWrapper(num_cqt_bins=144).to(dev).eval()
    return {
        "model": fallback,
        "mean": 0.0,
        "std": 1.0,
        "timestep": BTC_TIMESTEP,
        "is_official_btc": False,
        "source": f"fallback_wrapper ({load_err or 'offline'})",
        "license": "MIT",
    }


@torch.no_grad()
def extract_btc170_logits_cache_from_shard(
    teacher_bundle: dict[str, Any],
    shards_dir: Path,
    device: str | torch.device = "cpu",
    batch_windows: int = 64,
    clip_source_ids: set[str] | None = None,
    convert_from_log1p: bool = True,
) -> dict[str, Any]:
    """Extracts FP16 170-class Teacher logits into RAM (~380 MB for 1.12M frames) from `track_a_teacher_c1_2048_fp16.bin`."""
    shards_dir = Path(shards_dir)
    shards_index = json.loads((shards_dir / "shards_index.json").read_text(encoding="utf-8"))
    total_t_frames = int(shards_index["total_teacher_frames"])
    t_fname = str(shards_index.get("track_a_isolated_teacher_file", "track_a_teacher_c1_2048_fp16.bin"))
    tea_mm = np.memmap(shards_dir / t_fname, dtype=np.float16, mode="r", shape=(total_t_frames, 144))

    logits_cache = np.zeros((total_t_frames, BTC_NUM_CLASSES), dtype=np.float16)
    model = teacher_bundle["model"]
    mean_v = np.asarray(teacher_bundle.get("mean", 0.0), dtype=np.float32)
    std_v = np.maximum(np.asarray(teacher_bundle.get("std", 1.0), dtype=np.float32), np.float32(1e-6))
    t_step = max(int(teacher_bundle.get("timestep", BTC_TIMESTEP)), 1)
    dev = torch.device(device)
    model.to(dev).eval()

    clips_extracted = 0
    win_buf: list[np.ndarray] = []
    meta_buf: list[tuple[int, int, int, int]] = []  # (t_off, orig_len, n_wins, valid_last)

    def _flush_windows() -> None:
        if not win_buf:
            return
        x_np = np.stack(win_buf, axis=0).astype(np.float32)
        x_t = torch.from_numpy(x_np).to(dev)
        # Run BTC-ISMIR19 in pure FP32 to avoid FP16 overflow in upstream Transformer LayerNorm
        with torch.amp.autocast("cuda", enabled=False):
            out_t = model(x_t)
        out_np = out_t.detach().cpu().to(torch.float16).numpy()
        row_cursor = 0
        for t_off, orig_len, n_wins, _ in meta_buf:
            seq_chunks = out_np[row_cursor : row_cursor + n_wins].reshape(n_wins * t_step, BTC_NUM_CLASSES)
            logits_cache[t_off : t_off + orig_len] = seq_chunks[:orig_len]
            row_cursor += n_wins
        win_buf.clear()
        meta_buf.clear()

    for rec in shards_index.get("clips", []):
        t_fr = int(rec.get("teacher_num_frames", 0))
        t_off = int(rec.get("teacher_frame_offset", 0))
        if t_fr <= 0:
            continue
        sid = str(rec.get("source_id", ""))
        psid = str(rec.get("parent_source_id", sid))
        if clip_source_ids is not None and (sid not in clip_source_ids and psid not in clip_source_ids):
            continue

        arr_raw = np.asarray(tea_mm[t_off : t_off + t_fr], dtype=np.float32)
        if convert_from_log1p:
            arr = convert_log1p_cqt_to_btc_log_domain(arr_raw, mean=mean_v, std=std_v)
        else:
            arr = ((arr_raw - mean_v) / std_v).astype(np.float32)
        n_wins = (t_fr + t_step - 1) // t_step
        padded = np.zeros((n_wins * t_step, 144), dtype=np.float32)
        padded[:t_fr] = arr
        for wi in range(n_wins):
            win_buf.append(padded[wi * t_step : (wi + 1) * t_step])
        meta_buf.append((t_off, t_fr, n_wins, t_fr))
        clips_extracted += 1
        if len(win_buf) >= int(batch_windows):
            _flush_windows()

    _flush_windows()
    del tea_mm
    return {
        "logits_170_fp16": logits_cache,
        "ram_mb": round(logits_cache.nbytes / (1024.0 * 1024.0), 2),
        "num_frames": total_t_frames,
        "clips_extracted": clips_extracted,
        "is_official_btc": bool(teacher_bundle.get("is_official_btc", False)),
        "source": str(teacher_bundle.get("source", "")),
        "converted_from_log1p": bool(convert_from_log1p),
    }


def _sanitize_intervals_to_duration(
    intervals: np.ndarray,
    labels: list[str],
    total_dur_sec: float,
    eps: float = 1e-6,
) -> tuple[np.ndarray, list[str]]:
    """Clamps intervals to `[0.0, total_dur_sec]`, merges adjacent duplicates, and drops non-positive spans."""
    dur = max(float(total_dur_sec), eps)
    iv_arr = np.asarray(intervals, dtype=np.float64)
    if iv_arr.ndim != 2 or iv_arr.shape[0] == 0 or len(labels) == 0:
        return np.array([[0.0, dur]], dtype=np.float64), ["N"]

    merged_iv: list[list[float]] = []
    merged_lbl: list[str] = []
    for row, lbl in zip(iv_arr, labels):
        s = max(0.0, min(float(row[0]), dur))
        e = max(0.0, min(float(row[1]), dur))
        if (e - s) <= eps:
            continue
        if merged_lbl and merged_lbl[-1] == lbl:
            merged_iv[-1][1] = e
        else:
            merged_iv.append([s, e])
            merged_lbl.append(str(lbl))

    if not merged_iv:
        return np.array([[0.0, dur]], dtype=np.float64), ["N"]

    merged_iv[0][0] = 0.0
    for idx in range(1, len(merged_iv)):
        merged_iv[idx][0] = merged_iv[idx - 1][1]
    merged_iv[-1][1] = dur
    while len(merged_iv) >= 2 and (merged_iv[-1][1] - merged_iv[-1][0]) <= eps:
        merged_iv.pop()
        merged_lbl.pop()
        merged_iv[-1][1] = dur
    return np.array(merged_iv, dtype=np.float64), merged_lbl


def _labels_to_ref_intervals_student(labels_clip: np.ndarray, total_dur_sec: float) -> tuple[np.ndarray, list[str]]:
    from train.eval.audit_gate import IGNORE_INDEX, NO_CHORD_STATE, state_bass_to_harte

    n_fr = int(labels_clip.shape[0])
    if n_fr <= 0:
        return _sanitize_intervals_to_duration(np.zeros((0, 2), dtype=np.float64), [], total_dur_sec)

    frame_sec = 1024.0 / 22_050.0
    per_frame: list[str] = []
    for i in range(n_fr):
        st = int(labels_clip[i, 3])
        bass = int(labels_clip[i, 2])
        if st == IGNORE_INDEX or st < 0 or st > NO_CHORD_STATE:
            per_frame.append("X")
        elif st == NO_CHORD_STATE:
            per_frame.append("N")
        else:
            per_frame.append(state_bass_to_harte(st, None if (bass == IGNORE_INDEX or bass < 0) else bass))

    ivs: list[list[float]] = []
    lbls: list[str] = []
    s0 = 0
    cur = per_frame[0]
    for i in range(1, n_fr):
        if per_frame[i] != cur:
            ivs.append([s0 * frame_sec, i * frame_sec])
            lbls.append(cur)
            s0 = i
            cur = per_frame[i]
    ivs.append([s0 * frame_sec, max(float(total_dur_sec), n_fr * frame_sec)])
    lbls.append(cur)
    return _sanitize_intervals_to_duration(np.array(ivs, dtype=np.float64), lbls, total_dur_sec)


def _teacher_seq_to_harte_intervals(
    logits_seq: np.ndarray,
    mode: str,
    total_dur_sec: float,
    hop_size: int = 2048,
    sample_rate: int = 22_050,
) -> tuple[np.ndarray, list[str]]:
    from train.eval.audit_gate import frames_to_harte_intervals

    n_fr = int(logits_seq.shape[0])
    if n_fr <= 0:
        return _sanitize_intervals_to_duration(np.zeros((0, 2), dtype=np.float64), [], total_dur_sec)

    if mode == "marginalized_133":
        p_r, p_q = marginalize_btc170_probs(logits_seq, temperature=1.0)
        r_pitch = np.log(np.maximum(p_r[:, :12], 1e-8))[:, :, None] + np.log(np.maximum(p_q[:, :11], 1e-8))[:, None, :]
        scores_132 = r_pitch.reshape(n_fr, 132)
        n_score = np.log(np.maximum(p_r[:, 12:13], 1e-8)) + np.log(np.maximum(p_q[:, 11:12], 1e-8))
        scores_133 = np.concatenate([scores_132, n_score], axis=-1)
        states = np.argmax(scores_133, axis=-1).tolist()
        basses = [12 if int(st) == 132 else int(int(st) // 11) for st in states]
        iv_m, lbl_m = frames_to_harte_intervals(
            states,
            basses,
            hop_size=hop_size,
            sample_rate=sample_rate,
            total_duration_sec=total_dur_sec,
        )
        return _sanitize_intervals_to_duration(iv_m, lbl_m, total_dur_sec)

    preds = np.argmax(logits_seq, axis=-1).tolist()
    labels_pf = [btc170_idx_to_harte(int(idx)) for idx in preds]
    frame_sec = hop_size / float(sample_rate)
    intervals: list[list[float]] = []
    labels: list[str] = []
    seg_start = 0
    cur = labels_pf[0] if labels_pf else "N"
    for i in range(1, n_fr):
        if labels_pf[i] != cur:
            intervals.append([seg_start * frame_sec, i * frame_sec])
            labels.append(cur)
            seg_start = i
            cur = labels_pf[i]
    end_sec = max(float(total_dur_sec), n_fr * frame_sec)
    intervals.append([seg_start * frame_sec, end_sec])
    labels.append(cur)
    return _sanitize_intervals_to_duration(np.array(intervals, dtype=np.float64), labels, total_dur_sec)


def evaluate_btc_raw_baseline(
    logits_170_fp16: np.ndarray,
    shards_index: dict[str, Any],
    labels_array: np.ndarray,
    split_manifest: dict[str, Any],
    sanity_min_majmin: float = 0.65,
) -> dict[str, Any]:
    """Evaluates raw BTC-ISMIR19 170-class Teacher baseline across P1 6-fold, P2 LPO, and P3 Zero-Shot."""
    from train.eval.audit_gate import aggregate_track_scores, evaluate_p1_lopo, evaluate_track, parse_harte_label

    clip_by_sid = {str(rec["source_id"]): rec for rec in shards_index.get("clips", [])}
    protos = split_manifest.get("protocols", {})
    manifest_clips = split_manifest.get("clips", {})

    def _eval_split(test_ids: list[str], is_p3: bool = False) -> dict[str, Any]:
        res_modes: dict[str, dict[str, list[dict[str, float]]]] = {
            "direct_170": {"comp": [], "solo": []} if not is_p3 else {"all": []},
            "marginalized_133": {"comp": [], "solo": []} if not is_p3 else {"all": []},
        }
        for sid in test_ids:
            rec = clip_by_sid.get(str(sid))
            if rec is None:
                continue
            t_off = int(rec.get("teacher_frame_offset", 0))
            t_fr = int(rec.get("teacher_num_frames", 0))
            s_off = int(rec.get("student_frame_offset", 0))
            s_fr = int(rec.get("student_num_frames", 0))
            if t_fr <= 0 or s_fr <= 0 or (t_off + t_fr) > int(logits_170_fp16.shape[0]):
                continue
            tot_dur = float(s_fr) * 1024.0 / 22_050.0
            if is_p3:
                raw_lbl = manifest_clips.get(sid, {}).get("chord_label") or rec.get("chord_label")
                if not raw_lbl:
                    continue
                parsed = parse_harte_label(str(raw_lbl))
                ref_iv = np.array([[0.0, tot_dur]], dtype=np.float64)
                ref_lbl = [str(parsed["raw_harte"])]
                bkt = "all"
            else:
                clip_lbl = np.asarray(labels_array[s_off : s_off + s_fr], dtype=np.int64)
                ref_iv, ref_lbl = _labels_to_ref_intervals_student(clip_lbl, tot_dur)
                bkt = "solo" if rec.get("style", "comp") == "solo" else "comp"

            t_logits = np.asarray(logits_170_fp16[t_off : t_off + t_fr], dtype=np.float32)
            for m_key in ("direct_170", "marginalized_133"):
                est_iv, est_lbl = _teacher_seq_to_harte_intervals(t_logits, mode=m_key, total_dur_sec=tot_dur)
                sc = dict(evaluate_track(ref_iv, ref_lbl, est_iv, est_lbl))
                sc["source_id"] = str(sid)
                res_modes[m_key][bkt].append(sc)
        return res_modes

    p1_fold_tracks: dict[str, dict[str, dict[str, list[dict[str, float]]]]] = {
        "direct_170": {},
        "marginalized_133": {},
    }
    p1_comp_tracks_direct: list[dict[str, Any]] = []
    for fid, fspec in sorted(protos.get("P1_LOPO", {}).items()):
        ev = _eval_split(list(fspec.get("test", [])), is_p3=False)
        for m_key in ("direct_170", "marginalized_133"):
            p1_fold_tracks[m_key][fid] = ev[m_key]
        for tr in ev["direct_170"]["comp"]:
            p1_comp_tracks_direct.append(
                {
                    "fold_id": fid,
                    "source_id": tr["source_id"],
                    "root": round(float(tr["root"]), 6),
                    "majmin": round(float(tr["majmin"]), 6),
                    "mirex": round(float(tr["mirex"]), 6),
                    "triads": round(float(tr["triads"]), 6),
                    "sevenths": round(float(tr["sevenths"]), 6),
                    "eval_duration_sec": round(float(tr["eval_duration_sec"]), 4),
                }
            )

    p1_res = {
        m_key: evaluate_p1_lopo(folds)
        for m_key, folds in p1_fold_tracks.items()
        if folds
    }

    p2_res: dict[str, Any] = {}
    if protos.get("P2_LPO", {}).get("test"):
        ev_p2 = _eval_split(list(protos["P2_LPO"]["test"]), is_p3=False)
        for m_key in ("direct_170", "marginalized_133"):
            c_t = ev_p2[m_key]["comp"]
            s_t = ev_p2[m_key]["solo"]
            p2_res[m_key] = {
                "comp": aggregate_track_scores(c_t),
                "solo": aggregate_track_scores(s_t),
                "all": aggregate_track_scores(c_t + s_t),
            }

    p3_res: dict[str, Any] = {}
    p3_ids = list(protos.get("P3_ZeroShot", {}).get("isolated_guitar_chords", []))
    if p3_ids:
        ev_p3 = _eval_split(p3_ids, is_p3=True)
        for m_key in ("direct_170", "marginalized_133"):
            p3_res[m_key] = aggregate_track_scores(ev_p3[m_key]["all"])

    comp_direct_majmin = float(
        p1_res.get("direct_170", {}).get("summary", {}).get("comp", {}).get("mean", {}).get("majmin", 0.0)
    )
    comp_marg_majmin = float(
        p1_res.get("marginalized_133", {}).get("summary", {}).get("comp", {}).get("mean", {}).get("majmin", 0.0)
    )
    return {
        "schema_version": "1.2.0",
        "license": "CC BY-NC-SA 4.0 (jayg996/BTC-ISMIR19)",
        "sanity_threshold_majmin": float(sanity_min_majmin),
        "p1_comp_direct_majmin": round(comp_direct_majmin, 6),
        "p1_comp_marginalized_majmin": round(comp_marg_majmin, 6),
        "sanity_gate_passed": bool(comp_direct_majmin >= float(sanity_min_majmin)),
        "p1_lopo_6fold": p1_res,
        "p2_lpo": p2_res,
        "p3_zero_shot": p3_res,
        "p1_comp_per_track_direct_170": p1_comp_tracks_direct,
    }


def attach_btc170_cache_to_dataset(
    dataset: Any,
    shards_index: dict[str, Any],
    logits_170_fp16: np.ndarray,
    window_name: str = "hybrid_asym_vqt",
    temperature: float = 2.0,
) -> int:
    """Continuously aligns cached Teacher FP16 logits to Student grid and attaches soft `(Root 13, Quality 12)` targets."""
    _ = shards_index
    attached = 0
    for rec in dataset.clips:
        t_fr = int(rec.get("teacher_num_frames", 0))
        t_off = int(rec.get("teacher_frame_offset", 0))
        s_fr = int(rec.get("student_num_frames", 0))
        if t_fr <= 0 or s_fr <= 0 or (t_off + t_fr) > int(logits_170_fp16.shape[0]):
            continue
        t_seq = np.asarray(logits_170_fp16[t_off : t_off + t_fr], dtype=np.float32)
        aligned = align_teacher_to_student_continuous(
            t_seq,
            num_student_frames=s_fr,
            group_delay_samples=window_name,
        )
        p_r, p_q = marginalize_btc170_probs(aligned, temperature=temperature)
        dataset.register_teacher_targets(str(rec["source_id"]), p_r, p_q)
        attached += 1
    return attached
