"""FP16 raw `log1p` Shard Dataset, stateless causal windowing, and strict online augmentation (Tahap 03).

Reads binary shards produced by `johndoee32/fretcraft-02b-shards` and authoritative `performed`
labels from `johndoee32/fretcraft-02b-labels`:
- Hard SHA-256 verification against `LOCKED_LABELS_PERFORMED_SHA256` (bypassed ONLY when
  `synthetic_dry_run=True`).
- Supports full RAM preloading (`~643 MB` FP16 per window) for zero Kaggle GPU I/O bottleneck.
- Enforces STRICT online augmentation order on un-normalized `log1p` features BEFORE per-fold
  normalization:
    1. Semitone transposition (`±5 st` = `±10 bins`) + simultaneous cyclic rotation of `Root`,
       `Bass`, and precomputed `BTC-170` Teacher logits (`N` and `-100` invariant).
    2. Vectorized sub-semitone micro-detuning (`±40 cents` = `±0.8 bins`) in linear `expm1` domain.
    3. Gain jitter (`-20..+6 dB`) in linear `expm1` domain.
    4. Active training-fold Z-normalization `(x - mean_fold) / std_fold` LAST.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

IGNORE_INDEX = -100
NO_CHORD_PC = 12
NO_CHORD_QUAL = 11
NO_CHORD_STATE = 132
AUG_QUAL_IDX = 7
NUM_CQT_BINS = 144
NUM_QUALITIES_PITCH = 11
BINS_PER_SEMITONE = 2  # 24 bpo
SUPPORTED_WINDOWS = (32, 44)
SUPPORTED_LOOKAHEADS = (1, 2, 3, 15, 16)

# Canonical 12-quality pitch-class interval templates matching `shared/chord_vocab.json`
QUALITY_INTERVALS_12: tuple[tuple[int, ...], ...] = (
    (0, 4, 7),       # 0: maj
    (0, 3, 7),       # 1: min
    (0, 4, 7, 10),   # 2: 7
    (0, 4, 7, 11),   # 3: maj7
    (0, 3, 7, 10),   # 4: min7
    (0, 3, 6, 10),   # 5: hdim7
    (0, 3, 6),       # 6: dim
    (0, 4, 8),       # 7: aug
    (0, 2, 7),       # 8: sus2
    (0, 5, 7),       # 9: sus4
    (0, 7),          # 10: 5
    (),              # 11: N
)


def _build_clean_chroma_lut() -> np.ndarray:
    """Builds `(13, 12, 12)` FP16 lookup table mapping `(root_idx, qual_idx)` -> binary 12-dim chroma."""
    lut = np.zeros((13, 12, 12), dtype=np.float16)
    for r in range(12):
        for q, intervals in enumerate(QUALITY_INTERVALS_12):
            if q == NO_CHORD_QUAL:
                continue
            for iv in intervals:
                lut[r, q, (r + iv) % 12] = np.float16(1.0)
    return lut


CLEAN_CHROMA_LUT: np.ndarray = _build_clean_chroma_lut()


def derive_clean_chroma_12(
    roots: np.ndarray, quals: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Derives clean-chord `(N, 12)` FP16 binary chroma and `(N,)` validity mask from `(root, qual)`."""
    r = np.asarray(roots, dtype=np.int64)
    q = np.asarray(quals, dtype=np.int64)
    valid = (r >= 0) & (r <= NO_CHORD_PC) & (q >= 0) & (q <= NO_CHORD_QUAL)
    r_safe = np.where(valid, r, 0)
    q_safe = np.where(valid, q, NO_CHORD_QUAL)
    chroma = CLEAN_CHROMA_LUT[r_safe, q_safe].copy()
    chroma[~valid] = np.float16(0.0)
    return chroma, valid

LOCKED_LABELS_PERFORMED_SHA256 = "0cd9fbadb6f16762da59d821953cd017a502faa07d3590664d739dc65f8528d5"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rotate_pitch_class(pc: np.ndarray | int, shift_semitones: int) -> np.ndarray | int:
    """Cyclically rotates pitch class `0..11` by `shift_semitones`, keeping `12` (`N`) & `-100` invariant."""
    if isinstance(pc, (int, np.integer)):
        v = int(pc)
        if v == IGNORE_INDEX or v == NO_CHORD_PC or v < 0 or v >= 12:
            return v
        return (v + shift_semitones) % 12

    arr = np.asarray(pc, dtype=np.int64).copy()
    valid = (arr >= 0) & (arr < 12)
    arr[valid] = (arr[valid] + int(shift_semitones)) % 12
    return arr


def rotate_state_133(state: np.ndarray | int, shift_semitones: int) -> np.ndarray | int:
    """Cyclically rotates `0..131` root component (`root * 11 + qual`), keeping `132` (`N`) & `-100` invariant."""
    if isinstance(state, (int, np.integer)):
        s = int(state)
        if s == IGNORE_INDEX or s == NO_CHORD_STATE or s < 0 or s >= 132:
            return s
        r = ((s // NUM_QUALITIES_PITCH) + shift_semitones) % 12
        q = s % NUM_QUALITIES_PITCH
        return r * NUM_QUALITIES_PITCH + q

    arr = np.asarray(state, dtype=np.int64).copy()
    valid = (arr >= 0) & (arr < 132)
    roots = ((arr[valid] // NUM_QUALITIES_PITCH) + int(shift_semitones)) % 12
    quals = arr[valid] % NUM_QUALITIES_PITCH
    arr[valid] = roots * NUM_QUALITIES_PITCH + quals
    return arr


def rotate_btc170_logits(logits_170: np.ndarray, shift_semitones: int) -> np.ndarray:
    """Cyclically rotates `(..., 170)` BTC-ISMIR19 logits along the 12 root blocks (14 qualities each).

    Assumes BTC 170-class layout: `[12 roots x 14 qualities (0..167), N (168), X (169)]` matching
    `jayg996/BTC-ISMIR19`.
    """
    arr = np.asarray(logits_170, dtype=np.float32).copy()
    if shift_semitones % 12 == 0:
        return arr
    if arr.shape[-1] != 170:
        raise ValueError(f"Expected 170-class BTC logits, got shape {arr.shape}")
    s = int(shift_semitones) % 12
    prefix = arr[..., :168].reshape(*arr.shape[:-1], 12, 14)
    rotated = np.roll(prefix, shift=s, axis=-2).reshape(*arr.shape[:-1], 168)
    arr[..., :168] = rotated
    return arr


def transpose_cqt_and_labels(
    x_log1p: np.ndarray,
    shift_semitones: int,
    root_idx: np.ndarray | int,
    bass_idx: np.ndarray | int,
    state_133: np.ndarray | int | None = None,
    teacher_logits_170: np.ndarray | None = None,
    teacher_root_logits_13: np.ndarray | None = None,
) -> dict[str, Any]:
    """Applies exact integer semitone shift (`2 * k` bins on 24-bpo CQT) with edge `0.0` padding."""
    x = np.asarray(x_log1p, dtype=np.float32)
    shift_bins = int(shift_semitones) * BINS_PER_SEMITONE
    if shift_bins == 0:
        x_out = x.copy()
    else:
        x_out = np.zeros_like(x, dtype=np.float32)
        if shift_bins > 0 and shift_bins < x.shape[-1]:
            x_out[..., shift_bins:] = x[..., : x.shape[-1] - shift_bins]
        elif shift_bins < 0 and (-shift_bins) < x.shape[-1]:
            k = -shift_bins
            x_out[..., : x.shape[-1] - k] = x[..., k:]

    r_out = rotate_pitch_class(root_idx, shift_semitones)
    b_out = rotate_pitch_class(bass_idx, shift_semitones)
    st_out = rotate_state_133(state_133, shift_semitones) if state_133 is not None else None

    t170_out = (
        rotate_btc170_logits(teacher_logits_170, shift_semitones)
        if teacher_logits_170 is not None
        else None
    )
    troot_out = None
    if teacher_root_logits_13 is not None:
        troot = np.asarray(teacher_root_logits_13, dtype=np.float32).copy()
        troot[..., :12] = np.roll(troot[..., :12], shift=int(shift_semitones) % 12, axis=-1)
        troot_out = troot

    return {
        "x_log1p": x_out,
        "root_idx": r_out,
        "bass_idx": b_out,
        "state_133": st_out,
        "teacher_logits_170": t170_out,
        "teacher_root_logits_13": troot_out,
    }


def micro_detune_log1p(x_log1p: np.ndarray, cents: float) -> np.ndarray:
    """Vectorized fractional sub-semitone shift (`±40 cents` = `±0.8 bins`) in linear `expm1` domain."""
    delta_bins = float(cents) / 50.0  # 1 bin = 50 cents on 24-bpo grid
    x = np.asarray(x_log1p, dtype=np.float32)
    if abs(delta_bins) < 1e-6:
        return x.copy()

    lin = np.expm1(np.maximum(x, 0.0))
    n_bins = lin.shape[-1]
    coords = np.arange(n_bins, dtype=np.float32) - np.float32(delta_bins)
    i0 = np.floor(coords).astype(np.int64)
    frac = (coords - i0.astype(np.float32)).astype(np.float32)
    i1 = i0 + 1

    valid0 = (i0 >= 0) & (i0 < n_bins)
    valid1 = (i1 >= 0) & (i1 < n_bins)
    idx0 = np.clip(i0, 0, n_bins - 1)
    idx1 = np.clip(i1, 0, n_bins - 1)

    v0 = np.where(valid0, lin[..., idx0], np.float32(0.0))
    v1 = np.where(valid1, lin[..., idx1], np.float32(0.0))
    shifted_lin = np.maximum((1.0 - frac) * v0 + frac * v1, np.float32(0.0))
    return np.log1p(shifted_lin).astype(np.float32)


def gain_jitter_log1p(x_log1p: np.ndarray, gain_db: float) -> np.ndarray:
    """Applies multiplicative amplitude gain `10**(gain_db/20)` in linear domain before normalization."""
    if abs(gain_db) < 1e-6:
        return np.asarray(x_log1p, dtype=np.float32).copy()
    x = np.asarray(x_log1p, dtype=np.float32)
    g = np.float32(10.0 ** (float(gain_db) / 20.0))
    lin = np.expm1(np.maximum(x, 0.0)) * g
    return np.log1p(np.maximum(lin, np.float32(0.0))).astype(np.float32)


def normalize_fold_last(x_log1p: np.ndarray, mean_144: np.ndarray, std_144: np.ndarray) -> np.ndarray:
    """Applies active training-fold Z-normalization strictly AFTER all online augmentations."""
    return ((np.asarray(x_log1p, dtype=np.float32) - mean_144) / std_144).astype(np.float32)


def slice_causal_window(
    clip_features_fp16: np.ndarray,
    target_frame: int,
    window_len: int,
    lookahead: int,
) -> np.ndarray:
    """Slices a `(W, 144)` stateless rolling window whose target sits at `W - 1 - lookahead`.

    Matches streaming WASM/Rust buffer semantics cleanly:
    - Past frames before index `0` are left-padded with silence (`0.0`).
    - Lookahead frames beyond `T - 1` (at file tail) are right-padded with silence (`0.0`).
    """
    t_total = int(clip_features_fp16.shape[0])
    start = target_frame - (window_len - 1 - lookahead)
    end = target_frame + lookahead + 1  # exclusive
    out = np.zeros((window_len, NUM_CQT_BINS), dtype=np.float32)
    src_s = max(0, start)
    src_e = min(t_total, end)
    if src_e > src_s:
        dst_s = src_s - start
        dst_e = dst_s + (src_e - src_s)
        out[dst_s:dst_e] = np.asarray(clip_features_fp16[src_s:src_e], dtype=np.float32)
    return out


def augment_and_normalize_batch_gpu(
    batch: dict[str, torch.Tensor],
    norm_mean: torch.Tensor,
    norm_std: torch.Tensor,
    augment: bool = True,
    seed_generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Vectorized batch-level online augmentation & final fold normalization on CPU or CUDA.

    Preserves the strict 4-step Tahap 03 invariant order on un-normalized `log1p` features:
      1. Integer semitone shift `k in [-5, +5]` (`2k` bins, zero-padded) + cyclic rotation of
         `root`, `bass`, `state_133`, and `teacher_root_probs` (`N=12/132` & `-100` invariant).
      2. Linear-domain sub-semitone micro-detuning (`±40 cents` = `±0.8 bins`).
      3. Linear-domain amplitude gain jitter (`-20..+6 dB`).
      4. Active training-fold Z-normalization `(x - norm_mean) / norm_std` strictly LAST.
    """
    x = batch["x"].float()
    root = batch["root"].clone()
    quality = batch["quality"]
    bass = batch["bass"].clone()
    state_133 = batch["state_133"].clone()
    t_root = batch["teacher_root_probs"].clone()
    aux_chroma = batch["aux_chroma"].float().clone() if "aux_chroma" in batch else None
    device = x.device
    bsz, _, n_bins = x.shape

    if augment and bsz > 0:
        shifts = torch.randint(-5, 6, (bsz,), generator=seed_generator, device=device)
        cents = (torch.rand((bsz,), generator=seed_generator, device=device) * 80.0) - 40.0
        gain_db = (torch.rand((bsz,), generator=seed_generator, device=device) * 26.0) - 20.0

        # 1. Integer semitone shift (2k bins) + cyclic pitch rotation
        shift_bins = shifts * BINS_PER_SEMITONE
        bin_idx = torch.arange(n_bins, device=device).unsqueeze(0) - shift_bins.unsqueeze(1)
        valid_b = (bin_idx >= 0) & (bin_idx < n_bins)
        safe_b = bin_idx.clamp(0, n_bins - 1).unsqueeze(1).expand(bsz, x.shape[1], n_bins)
        x = torch.gather(x, dim=-1, index=safe_b) * valid_b.unsqueeze(1).to(x.dtype)

        r_valid = (root >= 0) & (root < 12)
        root = torch.where(r_valid, (root + shifts) % 12, root)
        b_valid = (bass >= 0) & (bass < 12)
        bass = torch.where(b_valid, (bass + shifts) % 12, bass)
        s_valid = (state_133 >= 0) & (state_133 < 132)
        s_rot = ((state_133 // NUM_QUALITIES_PITCH) + shifts) % 12
        state_133 = torch.where(s_valid, s_rot * NUM_QUALITIES_PITCH + (state_133 % NUM_QUALITIES_PITCH), state_133)

        # Rotate Teacher root probabilities (first 12 entries; index 12 is N) & optional 12-dim aux_chroma
        pc_idx = (torch.arange(12, device=device).unsqueeze(0) - (shifts % 12).unsqueeze(1)) % 12
        t_root_12 = torch.gather(t_root[:, :12], dim=-1, index=pc_idx)
        t_root = torch.cat([t_root_12, t_root[:, 12:13]], dim=-1)
        if aux_chroma is not None:
            aux_chroma = torch.gather(aux_chroma, dim=-1, index=pc_idx)

        # 2. Vectorized fractional sub-semitone micro-detuning in linear `expm1` domain
        delta_bins = cents / 50.0
        lin = torch.expm1(torch.clamp(x, min=0.0))
        coords = torch.arange(n_bins, dtype=torch.float32, device=device).unsqueeze(0) - delta_bins.unsqueeze(1)
        i0 = torch.floor(coords).long()
        frac = (coords - i0.float()).unsqueeze(1)
        i1 = i0 + 1
        v0_mask = ((i0 >= 0) & (i0 < n_bins)).unsqueeze(1).to(lin.dtype)
        v1_mask = ((i1 >= 0) & (i1 < n_bins)).unsqueeze(1).to(lin.dtype)
        g0 = torch.gather(lin, dim=-1, index=i0.clamp(0, n_bins - 1).unsqueeze(1).expand(bsz, x.shape[1], n_bins)) * v0_mask
        g1 = torch.gather(lin, dim=-1, index=i1.clamp(0, n_bins - 1).unsqueeze(1).expand(bsz, x.shape[1], n_bins)) * v1_mask
        lin_det = torch.clamp((1.0 - frac) * g0 + frac * g1, min=0.0)

        # 3. Linear-domain amplitude gain jitter
        g_scale = torch.pow(torch.tensor(10.0, device=device, dtype=torch.float32), gain_db / 20.0).view(bsz, 1, 1)
        x = torch.log1p(torch.clamp(lin_det * g_scale, min=0.0))

    # 4. Active training-fold Z-normalization strictly LAST
    x = (x - norm_mean.view(1, 1, n_bins)) / norm_std.view(1, 1, n_bins)

    out = dict(batch)
    out["x"] = x
    out["root"] = root
    out["quality"] = quality
    out["bass"] = bass
    out["state_133"] = state_133
    out["teacher_root_probs"] = t_root
    if aux_chroma is not None:
        out["aux_chroma"] = aux_chroma
    return out


class FretCraftShardDataset(Dataset):
    """Memory-mapped or RAM-preloaded Tahap 02B shard dataset with leak-free fold filtering."""

    def __init__(
        self,
        shards_dir: Path,
        labels_dir: Path | None,
        split_manifest: dict[str, Any],
        norm_stats: dict[str, Any],
        window_name: str = "asym_dual_hann",
        protocol: str = "P1_LOPO",
        fold_id: str = "fold_00",
        split: str = "train",
        window_len: int = 32,
        lookahead: int = 2,
        include_synth: bool = True,
        include_guitar_techs_masked: bool = False,
        synth_loss_weight: float = 1.0,
        augment: bool = False,
        preload_ram: bool = True,
        frame_stride: int = 1,
        synthetic_dry_run: bool = False,
        seed: int = 42,
        apply_norm: bool = True,
        norm_override: tuple[np.ndarray, np.ndarray] | None = None,
        shared_buffers: dict[str, Any] | None = None,
        mask_guitarset_aug_quality: bool = False,
        extra_train_shard_dirs: list[str | Path] | tuple[str | Path, ...] | None = None,
        pilar2_loss_weight: float = 0.65,
    ) -> None:
        if window_len not in SUPPORTED_WINDOWS:
            raise ValueError(f"window_len must be in {SUPPORTED_WINDOWS}, got {window_len}")
        if lookahead not in SUPPORTED_LOOKAHEADS:
            raise ValueError(f"lookahead must be in {SUPPORTED_LOOKAHEADS}, got {lookahead}")

        self.shards_dir = Path(shards_dir)
        self.labels_dir = Path(labels_dir) if labels_dir is not None else self.shards_dir
        self.window_name = window_name
        self.protocol = protocol
        self.fold_id = fold_id
        self.split = split
        self.window_len = int(window_len)
        self.lookahead = int(lookahead)
        self.target_local_idx = self.window_len - 1 - self.lookahead
        self.synth_loss_weight = float(synth_loss_weight)
        self.pilar2_loss_weight = float(pilar2_loss_weight)
        self.mask_guitarset_aug_quality = bool(mask_guitarset_aug_quality and split == "train")
        self.augment = bool(augment and split == "train")
        self.apply_norm = bool(apply_norm)
        self.frame_stride = max(1, int(frame_stride))
        self.rng = random.Random(seed)
        self.guitarset_aug_masked_frames = 0
        self.extra_train_frames = 0

        if shared_buffers is not None:
            self.shards_index = shared_buffers["shards_index"]
            self.labels_sha256 = str(shared_buffers["labels_sha256"])
            self.features = shared_buffers["features"]
            self.labels = shared_buffers["labels"]
        else:
            index_path = self.shards_dir / "shards_index.json"
            if not index_path.exists():
                raise FileNotFoundError(f"Missing shards_index.json in {self.shards_dir}")
            self.shards_index = json.loads(index_path.read_text(encoding="utf-8"))

            # Hard SHA-256 verification on authoritative performed labels
            labels_path = self.labels_dir / self.shards_index["labels_file"]
            if not labels_path.exists():
                raise FileNotFoundError(f"Missing labels_i16.bin at {labels_path}")
            actual_sha = sha256_file(labels_path)
            if (not synthetic_dry_run) and (actual_sha != LOCKED_LABELS_PERFORMED_SHA256):
                raise ValueError(
                    f"labels_i16.bin SHA-256 mismatch: expected {LOCKED_LABELS_PERFORMED_SHA256}, "
                    f"got {actual_sha}. Mount johndoee32/fretcraft-02b-labels!"
                )
            self.labels_sha256 = actual_sha

            feat_fname = self.shards_index["student_files"][window_name]
            feat_path = self.shards_dir / feat_fname
            total_frames = int(self.shards_index["total_student_frames"])

            if preload_ram:
                self.features = np.frombuffer(feat_path.read_bytes(), dtype="<f2").reshape(total_frames, NUM_CQT_BINS).copy()
                self.labels = np.frombuffer(labels_path.read_bytes(), dtype="<i2").reshape(total_frames, 5).copy()
                self.features.setflags(write=False)
                self.labels.setflags(write=False)
            else:
                self.features = np.memmap(feat_path, dtype="<f2", mode="r", shape=(total_frames, NUM_CQT_BINS))
                self.labels = np.memmap(labels_path, dtype="<i2", mode="r", shape=(total_frames, 5))

        # Keep untouched base locked 02B buffers for zero-copy sharing with val/test/P3 splits
        self._base_features = self.features
        self._base_labels = self.labels
        self._base_shards_index = self.shards_index

        # Active training-fold normalization statistics (strictly NEVER val/test stats)
        if norm_override is not None:
            self.norm_mean = np.asarray(norm_override[0], dtype=np.float32)
            self.norm_std = np.maximum(np.asarray(norm_override[1], dtype=np.float32), np.float32(1e-4))
        else:
            if protocol in ("P1_LOPO", "P2_LPO"):
                stat_block = norm_stats[protocol][fold_id]["windows"][window_name]
            else:
                stat_block = norm_stats["cleanroom_all_train"]["windows"][window_name]
            self.norm_mean = np.asarray(stat_block["mean"], dtype=np.float32)
            self.norm_std = np.maximum(np.asarray(stat_block["std"], dtype=np.float32), np.float32(1e-4))

        # Determine eligible clips with strict anti-leakage verification
        self.clips = self._select_split_clips(
            split_manifest, protocol, fold_id, split, include_synth, include_guitar_techs_masked
        )

        # In-RAM effective labels & optional Pilar 2 clean-chord chroma (NEVER mutates locked disk files)
        self._labels_effective: np.ndarray = self.labels
        self._aux_chroma: np.ndarray | None = None
        self._aux_chroma_valid: np.ndarray | None = None
        extra_dirs = [Path(d) for d in (extra_train_shard_dirs or ()) if str(d).strip()]
        if self.split == "train":
            if self.mask_guitarset_aug_quality or extra_dirs:
                eff_lbl = np.array(self.labels, dtype=np.int16, copy=True)
            else:
                eff_lbl = self.labels

            if self.mask_guitarset_aug_quality:
                masked_cnt = 0
                for rec in self.clips:
                    if rec["corpus"] != "guitarset":
                        continue
                    off = int(rec["student_frame_offset"])
                    n_fr = int(rec["student_num_frames"])
                    sl = eff_lbl[off : off + n_fr]
                    is_aug = sl[:, 1] == AUG_QUAL_IDX
                    if bool(np.any(is_aug)):
                        masked_cnt += int(np.sum(is_aug))
                        sl[is_aug, 1] = IGNORE_INDEX
                        sl[is_aug, 3] = IGNORE_INDEX
                self.guitarset_aug_masked_frames = masked_cnt

            base_chroma, base_c_valid = derive_clean_chroma_12(eff_lbl[:, 0], eff_lbl[:, 1])

            if extra_dirs:
                feat_chunks: list[np.ndarray] = [np.asarray(self.features, dtype="<f2")]
                lbl_chunks: list[np.ndarray] = [eff_lbl]
                chroma_chunks: list[np.ndarray] = [base_chroma]
                cval_chunks: list[np.ndarray] = [base_c_valid]
                running_off = int(self.features.shape[0])

                for sdir in extra_dirs:
                    ex_feat, ex_lbl, ex_chroma, ex_cval, ex_clips = self._load_extra_train_shard(
                        sdir, base_offset=running_off
                    )
                    feat_chunks.append(ex_feat)
                    lbl_chunks.append(ex_lbl)
                    chroma_chunks.append(ex_chroma)
                    cval_chunks.append(ex_cval)
                    self.clips.extend(ex_clips)
                    running_off += int(ex_feat.shape[0])
                    self.extra_train_frames += int(ex_feat.shape[0])

                self.features = np.concatenate(feat_chunks, axis=0)
                self._labels_effective = np.concatenate(lbl_chunks, axis=0)
                self._aux_chroma = np.concatenate(chroma_chunks, axis=0)
                self._aux_chroma_valid = np.concatenate(cval_chunks, axis=0)
                self.features.setflags(write=False)
                self._labels_effective.setflags(write=False)
                self._aux_chroma.setflags(write=False)
                self._aux_chroma_valid.setflags(write=False)
            else:
                self._labels_effective = eff_lbl
                if self._labels_effective.flags.writeable:
                    self._labels_effective.setflags(write=False)
                self._aux_chroma = base_chroma
                self._aux_chroma_valid = base_c_valid
                self._aux_chroma.setflags(write=False)
                self._aux_chroma_valid.setflags(write=False)

        self.samples: list[tuple[int, int]] = []  # (clip_pos, local_frame_idx)
        self._sample_clip_offsets = np.zeros(0, dtype=np.int64)
        self._sample_clip_lens = np.zeros(0, dtype=np.int64)
        self._sample_local_frames = np.zeros(0, dtype=np.int64)
        self._sample_weights = np.zeros(0, dtype=np.float32)
        # Optional per-clip pre-aligned soft teacher root/qual probs (registered for Track A KD)
        self.teacher_soft_targets: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._clip_by_sid: dict[str, dict[str, Any]] = {str(c["source_id"]): c for c in self.clips}
        self._teacher_root_flat: np.ndarray | None = None
        self._teacher_qual_flat: np.ndarray | None = None
        self._teacher_valid_flat: np.ndarray | None = None
        self.set_epoch_stride_phase(0)

    @staticmethod
    def _load_extra_train_shard(
        shard_dir: Path, base_offset: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        """Loads a cleanroom Pilar 2 binary shard (`features_fp16.bin`, `labels_i16.bin`, `aux_chroma_fp16.bin`)."""
        manifest_path = shard_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing Pilar 2 shard manifest.json in {shard_dir}")
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        n_fr = int(man["total_frames"])
        if n_fr <= 0:
            raise ValueError(f"Pilar 2 shard {shard_dir} has total_frames={n_fr}")

        feat_file = shard_dir / str(man.get("features_file", "features_fp16.bin"))
        lbl_file = shard_dir / str(man.get("labels_file", "labels_i16.bin"))
        chroma_file = shard_dir / str(man.get("aux_chroma_file", "aux_chroma_fp16.bin"))

        ex_feat = np.frombuffer(feat_file.read_bytes(), dtype="<f2").reshape(n_fr, NUM_CQT_BINS).copy()
        raw_lbl = np.frombuffer(lbl_file.read_bytes(), dtype="<i2")
        if raw_lbl.size == n_fr * 5:
            ex_lbl = raw_lbl.reshape(n_fr, 5).copy()
        elif raw_lbl.size == n_fr * 4:
            # Defensive fallback for 4-column [root, qual, bass, bnd] shards
            lbl4 = raw_lbl.reshape(n_fr, 4)
            r0 = lbl4[:, 0].astype(np.int64)
            q0 = lbl4[:, 1].astype(np.int64)
            st = np.full(n_fr, IGNORE_INDEX, dtype=np.int16)
            is_n = (r0 == NO_CHORD_PC) | (q0 == NO_CHORD_QUAL)
            is_ch = (r0 >= 0) & (r0 < 12) & (q0 >= 0) & (q0 < NUM_QUALITIES_PITCH)
            st[is_n] = np.int16(NO_CHORD_STATE)
            st[is_ch] = (r0[is_ch] * NUM_QUALITIES_PITCH + q0[is_ch]).astype(np.int16)
            ex_lbl = np.stack([lbl4[:, 0], lbl4[:, 1], lbl4[:, 2], st, lbl4[:, 3]], axis=-1).astype(np.int16)
        else:
            raise ValueError(
                f"Unexpected labels_i16.bin element count {raw_lbl.size} for total_frames={n_fr} in {shard_dir}"
            )

        if chroma_file.exists():
            ex_chroma = np.frombuffer(chroma_file.read_bytes(), dtype="<f2").reshape(n_fr, 12).copy()
            ex_cval = (
                (ex_lbl[:, 0] != IGNORE_INDEX)
                & (ex_lbl[:, 1] != IGNORE_INDEX)
                & (ex_lbl[:, 0] >= 0)
                & (ex_lbl[:, 1] >= 0)
            )
        else:
            ex_chroma, ex_cval = derive_clean_chroma_12(ex_lbl[:, 0], ex_lbl[:, 1])

        ex_clips: list[dict[str, Any]] = []
        for idx, c in enumerate(man.get("clips", [])):
            c_start = int(c.get("start_frame", c.get("student_frame_offset", 0)))
            c_len = int(c.get("num_frames", c.get("student_num_frames", 0)))
            if c_len <= 0:
                continue
            sid = str(c.get("source_id") or c.get("clip_id") or f"{shard_dir.name}_clip_{idx:05d}")
            ex_clips.append(
                {
                    "source_id": sid,
                    "parent_source_id": str(c.get("parent_source_id", sid)),
                    "corpus": str(c.get("corpus", "pilar2_cleanroom")),
                    "student_frame_offset": int(base_offset + c_start),
                    "student_num_frames": c_len,
                    "is_augmented": False,
                    "style": "comp",
                    "_is_pilar2_extra": True,
                }
            )
        return ex_feat, ex_lbl, ex_chroma, ex_cval, ex_clips

    def export_shared_buffers(self) -> dict[str, Any]:
        """Exports untouched locked 02B read-only buffers for zero-copy reuse across val/test/P3 splits."""
        return {
            "shards_index": self._base_shards_index,
            "labels_sha256": self.labels_sha256,
            "features": self._base_features,
            "labels": self._base_labels,
        }

    def _clip_sample_weight(self, clip: dict[str, Any]) -> float:
        if clip.get("_is_pilar2_extra"):
            return self.pilar2_loss_weight
        if clip["corpus"] == "synth_cleanroom":
            return self.synth_loss_weight
        return 1.0

    def compute_train_quality_priors(
        self, prior_floor: float = 1e-5, weighted: bool = True
    ) -> np.ndarray:
        """Computes `[12]` empirical quality probabilities strictly from active training clips (zero leakage)."""
        counts = np.zeros(12, dtype=np.float64)
        for clip in self.clips:
            off = int(clip["student_frame_offset"])
            n_fr = int(clip["student_num_frames"])
            if n_fr <= 0:
                continue
            q_col = self._labels_effective[off : off + n_fr, 1]
            valid = (q_col >= 0) & (q_col < 12)
            if not bool(np.any(valid)):
                continue
            w = self._clip_sample_weight(clip) if weighted else 1.0
            bc = np.bincount(q_col[valid].astype(np.int64), minlength=12).astype(np.float64)
            counts += bc * float(w)
        total = float(counts.sum())
        if total <= 0.0:
            return np.full(12, 1.0 / 12.0, dtype=np.float32)
        raw = counts / total
        fl = min(max(float(prior_floor), 0.0), 1.0 / 12.0)
        probs = (1.0 - 12.0 * fl) * raw + fl
        probs = probs / float(probs.sum())
        return probs.astype(np.float32)

    def set_epoch_stride_phase(self, epoch: int) -> None:
        """Rotates strided starting offset `epoch % frame_stride` so all frames are covered across epochs."""
        phase = int(epoch) % self.frame_stride if self.frame_stride > 1 else 0
        samples: list[tuple[int, int]] = []
        c_offs: list[int] = []
        c_lens: list[int] = []
        f_locs: list[int] = []
        s_wgts: list[float] = []
        for ci, clip in enumerate(self.clips):
            off = int(clip["student_frame_offset"])
            n_fr = int(clip["student_num_frames"])
            wgt = self._clip_sample_weight(clip)
            start = phase if phase < n_fr else 0
            for f_i in range(start, n_fr, self.frame_stride):
                samples.append((ci, f_i))
                c_offs.append(off)
                c_lens.append(n_fr)
                f_locs.append(f_i)
                s_wgts.append(wgt)
        self.samples = samples
        self._sample_clip_offsets = np.asarray(c_offs, dtype=np.int64)
        self._sample_clip_lens = np.asarray(c_lens, dtype=np.int64)
        self._sample_local_frames = np.asarray(f_locs, dtype=np.int64)
        self._sample_weights = np.asarray(s_wgts, dtype=np.float32)

    def _select_split_clips(
        self,
        manifest: dict[str, Any],
        protocol: str,
        fold_id: str,
        split: str,
        include_synth: bool,
        include_guitar_techs_masked: bool,
    ) -> list[dict[str, Any]]:
        protos = manifest["protocols"]
        if protocol in ("P1_LOPO", "P2_LPO"):
            fspec = protos[protocol][fold_id] if protocol == "P1_LOPO" else protos["P2_LPO"]
            allowed_real_parents = set(fspec[split])
            forbidden_parents = set()
            for other_sp in ("train", "val", "test"):
                if other_sp != split:
                    forbidden_parents.update(fspec[other_sp])
        elif protocol == "P3_ZeroShot":
            if split != "test":
                raise ValueError("P3_ZeroShot only supports split='test'")
            allowed_real_parents = set(protos["P3_ZeroShot"]["isolated_guitar_chords"])
            forbidden_parents = set()
        else:
            raise ValueError(f"Unsupported protocol {protocol!r}")

        selected: list[dict[str, Any]] = []
        for rec in self.shards_index["clips"]:
            corpus = rec["corpus"]
            psid = rec.get("parent_source_id", rec["source_id"])
            is_aug = bool(rec.get("is_augmented", False))

            if corpus == "guitarset":
                assert psid not in forbidden_parents or psid not in allowed_real_parents
                if psid not in allowed_real_parents:
                    continue
                if split != "train" and is_aug:
                    continue
                selected.append(rec)
            elif corpus == "synth_cleanroom" and split == "train" and include_synth:
                selected.append(rec)
            elif corpus == "guitar_techs" and split == "train" and include_guitar_techs_masked:
                selected.append(rec)
            elif corpus == "isolated_guitar_chords" and protocol == "P3_ZeroShot" and psid in allowed_real_parents:
                selected.append(rec)

        return selected

    def register_teacher_targets(self, source_id: str, root_probs_13: np.ndarray, qual_probs_12: np.ndarray) -> None:
        """Attaches pre-aligned `(T_stu, 13)` & `(T_stu, 12)` Teacher probabilities for Track A."""
        pr = np.asarray(root_probs_13, dtype=np.float32)
        pq = np.asarray(qual_probs_12, dtype=np.float32)
        self.teacher_soft_targets[source_id] = (pr, pq)
        rec = self._clip_by_sid.get(str(source_id))
        if rec is not None:
            if self._teacher_root_flat is None:
                tot = max(int(self.features.shape[0]), 1)
                self._teacher_root_flat = np.full((tot, 13), np.float16(1.0 / 13.0), dtype=np.float16)
                self._teacher_qual_flat = np.full((tot, 12), np.float16(1.0 / 12.0), dtype=np.float16)
                self._teacher_valid_flat = np.zeros(tot, dtype=np.bool_)
            off = int(rec["student_frame_offset"])
            n_fr = min(int(rec["student_num_frames"]), int(pr.shape[0]), int(pq.shape[0]))
            if n_fr > 0 and self._teacher_root_flat is not None and self._teacher_qual_flat is not None and self._teacher_valid_flat is not None:
                self._teacher_root_flat[off : off + n_fr] = pr[:n_fr].astype(np.float16)
                self._teacher_qual_flat[off : off + n_fr] = pq[:n_fr].astype(np.float16)
                self._teacher_valid_flat[off : off + n_fr] = True

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        clip_idx, f_idx = self.samples[idx]
        rec = self.clips[clip_idx]
        off = int(rec["student_frame_offset"])
        n_fr = int(rec["student_num_frames"])

        clip_feat = self.features[off : off + n_fr]
        x_win = slice_causal_window(clip_feat, f_idx, self.window_len, self.lookahead)
        abs_idx = off + f_idx
        lbl_row = self._labels_effective[abs_idx]
        root_i = int(lbl_row[0])
        qual_i = int(lbl_row[1])
        bass_i = int(lbl_row[2])
        state_i = int(lbl_row[3])
        bnd_i = int(lbl_row[4])

        if self._aux_chroma is not None and self._aux_chroma_valid is not None:
            chroma_vec = np.asarray(self._aux_chroma[abs_idx], dtype=np.float32).copy()
            chroma_val = bool(self._aux_chroma_valid[abs_idx])
        else:
            c_arr, cv_arr = derive_clean_chroma_12(np.array([root_i]), np.array([qual_i]))
            chroma_vec = c_arr[0].astype(np.float32)
            chroma_val = bool(cv_arr[0])

        # Pre-aligned Teacher soft probabilities at target frame (optional)
        sid = rec["source_id"]
        if sid in self.teacher_soft_targets:
            tr_all, tq_all = self.teacher_soft_targets[sid]
            t_root = tr_all[f_idx].copy()
            t_qual = tq_all[f_idx].copy()
            has_teacher = True
        else:
            t_root = np.full(13, 1.0 / 13.0, dtype=np.float32)
            t_qual = np.full(12, 1.0 / 12.0, dtype=np.float32)
            has_teacher = False

        if self.augment:
            shift_st = self.rng.randint(-5, 5)
            cents = self.rng.uniform(-40.0, 40.0)
            gain_db = self.rng.uniform(-20.0, 6.0)

            trans = transpose_cqt_and_labels(
                x_win,
                shift_st,
                root_i,
                bass_i,
                state_133=state_i,
                teacher_root_logits_13=t_root if has_teacher else None,
            )
            x_win = trans["x_log1p"]
            root_i = int(trans["root_idx"])
            bass_i = int(trans["bass_idx"])
            state_i = int(trans["state_133"])
            if has_teacher and trans["teacher_root_logits_13"] is not None:
                t_root = trans["teacher_root_logits_13"]
            if shift_st % 12 != 0:
                chroma_vec = np.roll(chroma_vec, shift=int(shift_st) % 12).astype(np.float32)

            x_win = micro_detune_log1p(x_win, cents)
            x_win = gain_jitter_log1p(x_win, gain_db)

        x_out = normalize_fold_last(x_win, self.norm_mean, self.norm_std) if self.apply_norm else np.asarray(x_win, dtype=np.float32)
        weight = self._clip_sample_weight(rec)

        return {
            "x": torch.from_numpy(x_out),
            "root": torch.tensor(root_i, dtype=torch.long),
            "quality": torch.tensor(qual_i, dtype=torch.long),
            "bass": torch.tensor(bass_i, dtype=torch.long),
            "boundary": torch.tensor(float(max(0, bnd_i)), dtype=torch.float32),
            "boundary_valid": torch.tensor(1.0 if root_i != IGNORE_INDEX else 0.0, dtype=torch.float32),
            "state_133": torch.tensor(state_i, dtype=torch.long),
            "sample_weight": torch.tensor(weight, dtype=torch.float32),
            "teacher_root_probs": torch.from_numpy(t_root),
            "teacher_qual_probs": torch.from_numpy(t_qual),
            "has_teacher": torch.tensor(1.0 if has_teacher else 0.0, dtype=torch.float32),
            "aux_chroma": torch.from_numpy(chroma_vec),
            "aux_chroma_valid": torch.tensor(1.0 if chroma_val else 0.0, dtype=torch.float32),
        }

    def __getitems__(self, indices: list[int]) -> dict[str, torch.Tensor]:
        """Vectorized zero-fork batch gather from RAM (`num_workers=0`, `/dev/shm`-free)."""
        has_missing_flat = bool(self.teacher_soft_targets) and (self._teacher_valid_flat is None)
        if self.augment or has_missing_flat or not indices:
            return default_collate([self[int(i)] for i in indices])

        idx_np = np.asarray(indices, dtype=np.int64)
        bsz = int(idx_np.shape[0])
        offs = self._sample_clip_offsets[idx_np]
        lens = self._sample_clip_lens[idx_np]
        f_loc = self._sample_local_frames[idx_np]

        w_rel = np.arange(self.window_len, dtype=np.int64) - (self.window_len - 1 - self.lookahead)
        loc_mat = f_loc[:, None] + w_rel[None, :]  # (B, W)
        valid_mat = (loc_mat >= 0) & (loc_mat < lens[:, None])
        max_row = max(int(self.features.shape[0]) - 1, 0)
        glob_mat = np.clip(offs[:, None] + loc_mat, 0, max_row)

        gathered = np.asarray(self.features[glob_mat], dtype=np.float32)
        x_batch = np.where(valid_mat[..., None], gathered, np.float32(0.0)).astype(np.float32, copy=True)
        if self.apply_norm:
            x_batch = ((x_batch - self.norm_mean) / self.norm_std).astype(np.float32)

        abs_tgt = offs + f_loc
        lbl_batch = np.asarray(self._labels_effective[abs_tgt], dtype=np.int64)
        root_b = lbl_batch[:, 0].copy()
        qual_b = lbl_batch[:, 1].copy()
        bass_b = lbl_batch[:, 2].copy()
        state_b = lbl_batch[:, 3].copy()
        bnd_b = np.maximum(lbl_batch[:, 4], 0).astype(np.float32)
        bnd_val = (root_b != IGNORE_INDEX).astype(np.float32)
        wgt_b = self._sample_weights[idx_np].copy()

        if self._aux_chroma is not None and self._aux_chroma_valid is not None:
            chroma_b = np.asarray(self._aux_chroma[abs_tgt], dtype=np.float32).copy()
            cval_b = np.asarray(self._aux_chroma_valid[abs_tgt], dtype=np.float32).copy()
        else:
            c_arr, cv_arr = derive_clean_chroma_12(root_b, qual_b)
            chroma_b = c_arr.astype(np.float32)
            cval_b = cv_arr.astype(np.float32)

        if self._teacher_root_flat is not None and self._teacher_qual_flat is not None and self._teacher_valid_flat is not None:
            t_r_b = np.asarray(self._teacher_root_flat[abs_tgt], dtype=np.float32)
            t_q_b = np.asarray(self._teacher_qual_flat[abs_tgt], dtype=np.float32)
            h_t_b = np.asarray(self._teacher_valid_flat[abs_tgt], dtype=np.float32)
        else:
            t_r_b = np.full((bsz, 13), 1.0 / 13.0, dtype=np.float32)
            t_q_b = np.full((bsz, 12), 1.0 / 12.0, dtype=np.float32)
            h_t_b = np.zeros(bsz, dtype=np.float32)

        return {
            "x": torch.from_numpy(x_batch),
            "root": torch.from_numpy(root_b),
            "quality": torch.from_numpy(qual_b),
            "bass": torch.from_numpy(bass_b),
            "boundary": torch.from_numpy(bnd_b),
            "boundary_valid": torch.from_numpy(bnd_val),
            "state_133": torch.from_numpy(state_b),
            "sample_weight": torch.from_numpy(wgt_b),
            "teacher_root_probs": torch.from_numpy(t_r_b),
            "teacher_qual_probs": torch.from_numpy(t_q_b),
            "has_teacher": torch.from_numpy(h_t_b),
            "aux_chroma": torch.from_numpy(chroma_b),
            "aux_chroma_valid": torch.from_numpy(cval_b),
        }


def fast_batch_collate(batch: Any) -> dict[str, torch.Tensor]:
    """Passthrough collate when `Dataset.__getitems__` already returned a stacked batch dict."""
    if isinstance(batch, dict):
        return batch
    return default_collate(batch)


def create_synthetic_mini_shard(
    out_dir: Path,
    num_train_clips: int = 4,
    num_val_clips: int = 2,
    num_test_clips: int = 2,
    num_synth_clips: int = 2,
    num_masked_gt_clips: int = 1,
    frames_per_clip: int = 64,
    window_name: str = "asym_dual_hann",
    seed: int = 42,
) -> dict[str, Any]:
    """Creates a synthetic 02B-schema mini-shard in `out_dir` (`0` real audio) for tests & local dry-runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    total_frames = (
        num_train_clips + num_val_clips + num_test_clips + num_synth_clips + num_masked_gt_clips
    ) * frames_per_clip
    stu_arr = np.zeros((total_frames, NUM_CQT_BINS), dtype=np.float16)
    tea_arr = np.zeros((max(1, total_frames // 2), NUM_CQT_BINS), dtype=np.float16)
    lbl_arr = np.zeros((total_frames, 5), dtype=np.int16)

    clips_meta: list[dict[str, Any]] = []
    manifest_clips: dict[str, Any] = {}
    p1_train_ids: list[str] = []
    p1_val_ids: list[str] = []
    p1_test_ids: list[str] = []

    def _fill_harmonic_pattern(r_pc: int, q_idx: int, b_pc: int, n_fr: int) -> np.ndarray:
        q_ivs = {
            0: (0, 4, 7),
            1: (0, 3, 7),
            2: (0, 4, 7, 10),
            3: (0, 4, 7, 11),
            4: (0, 3, 7, 10),
            5: (0, 3, 6, 10),
            6: (0, 3, 6),
            7: (0, 4, 8),
            8: (0, 2, 7),
            9: (0, 5, 7),
            10: (0, 7),
        }
        mat = rng.uniform(0.02, 0.08, size=(n_fr, NUM_CQT_BINS)).astype(np.float32)
        if r_pc < 12 and q_idx < 11:
            # Bin 0 = D2 (pc 2) at 24 bpo
            bass_semi = (b_pc - 2) % 12
            if 0 <= bass_semi * 2 < NUM_CQT_BINS:
                mat[:, bass_semi * 2] += 1.6
            for iv in q_ivs[q_idx]:
                pc = (r_pc + iv) % 12
                for oct_i in (1, 2):
                    semi = oct_i * 12 + ((pc - 2) % 12)
                    b = semi * 2
                    if 0 <= b < NUM_CQT_BINS:
                        mat[:, b] += 1.4
        return np.log1p(mat).astype(np.float16)

    specs: list[tuple[str, str, str, str]] = []
    for i in range(num_train_clips):
        specs.append((f"guitarset:02_Syn{i}_comp", "guitarset", "02", "comp"))
    for i in range(num_val_clips):
        sp_style = "comp" if i % 2 == 0 else "solo"
        specs.append((f"guitarset:01_Syn{i}_{sp_style}", "guitarset", "01", sp_style))
    for i in range(num_test_clips):
        sp_style = "comp" if i % 2 == 0 else "solo"
        specs.append((f"guitarset:00_Syn{i}_{sp_style}", "guitarset", "00", sp_style))
    for i in range(num_synth_clips):
        specs.append((f"synth_cleanroom:harm_{i:04d}", "synth_cleanroom", "", "acoustic"))
    for i in range(num_masked_gt_clips):
        specs.append((f"guitar_techs:P1_Syn_{i}", "guitar_techs", "", "electric"))

    cur_off = 0
    t_off = 0
    for idx, (sid, corpus, player_id, style) in enumerate(specs):
        n_fr = frames_per_clip
        if corpus == "guitar_techs":
            stu_arr[cur_off : cur_off + n_fr] = np.log1p(
                rng.uniform(0.05, 0.5, size=(n_fr, NUM_CQT_BINS))
            ).astype(np.float16)
            lbl_arr[cur_off : cur_off + n_fr, :4] = IGNORE_INDEX
            lbl_arr[cur_off : cur_off + n_fr, 4] = 0
        else:
            half = n_fr // 2
            c1 = ((idx * 3) % 12, idx % 6, (idx * 3) % 12)
            c2 = ((idx * 3 + 7) % 12, (idx + 2) % 6, ((idx * 3 + 7 + 4) % 12))  # includes slash inversion
            stu_arr[cur_off : cur_off + half] = _fill_harmonic_pattern(*c1, half)
            stu_arr[cur_off + half : cur_off + n_fr] = _fill_harmonic_pattern(*c2, n_fr - half)

            for row_i, (rp, qp, bp) in ((slice(cur_off, cur_off + half), c1), (slice(cur_off + half, cur_off + n_fr), c2)):
                lbl_arr[row_i, 0] = rp
                lbl_arr[row_i, 1] = qp
                lbl_arr[row_i, 2] = bp
                lbl_arr[row_i, 3] = rp * NUM_QUALITIES_PITCH + qp
            lbl_arr[cur_off + half, 4] = 1

        t_fr = max(1, n_fr // 2)
        if t_off + t_fr <= tea_arr.shape[0]:
            tea_arr[t_off : t_off + t_fr] = stu_arr[cur_off : cur_off + n_fr : 2][:t_fr]

        clips_meta.append(
            {
                "source_id": sid,
                "parent_source_id": sid,
                "corpus": corpus,
                "style": style,
                "player_id": player_id or None,
                "progression_group": f"Syn{idx % 2}",
                "is_augmented": False,
                "aug_idx": 0,
                "student_frame_offset": cur_off,
                "student_num_frames": n_fr,
                "teacher_frame_offset": t_off,
                "teacher_num_frames": t_fr,
                "duration_sec": round(n_fr * 1024.0 / 22050.0, 4),
            }
        )
        manifest_clips[sid] = {
            "source_id": sid,
            "corpus": corpus,
            "player_id": player_id or None,
            "style": style,
            "progression_group": f"Syn{idx % 2}",
            "rel_path": f"synthetic/{sid}.wav",
            "pcm_22k_md5": hashlib.md5(sid.encode()).hexdigest(),
            "fpcalc_hash": hashlib.sha256(sid.encode()).hexdigest(),
        }
        if corpus == "guitarset":
            if player_id == "02":
                p1_train_ids.append(sid)
            elif player_id == "01":
                p1_val_ids.append(sid)
            elif player_id == "00":
                p1_test_ids.append(sid)

        cur_off += n_fr
        t_off += t_fr

    feat_fname = f"student_{window_name}_fp16.bin"
    (out_dir / feat_fname).write_bytes(stu_arr.tobytes())
    (out_dir / "track_a_teacher_c1_2048_fp16.bin").write_bytes(tea_arr.tobytes())
    (out_dir / "labels_i16.bin").write_bytes(lbl_arr.tobytes())

    shards_index = {
        "schema_version": "1.2.0",
        "stage": "02B_SYNTHETIC_DRY_RUN",
        "sample_rate_hz": 22050,
        "student_hop_size": 1024,
        "teacher_hop_size": 2048,
        "num_cqt_bins": NUM_CQT_BINS,
        "student_files": {window_name: feat_fname},
        "track_a_isolated_teacher_file": "track_a_teacher_c1_2048_fp16.bin",
        "labels_file": "labels_i16.bin",
        "total_clips": len(clips_meta),
        "total_student_frames": total_frames,
        "total_teacher_frames": int(tea_arr.shape[0]),
        "clips": clips_meta,
    }
    (out_dir / "shards_index.json").write_text(json.dumps(shards_index, indent=2), encoding="utf-8")

    # Compute exact fold mean/std from training rows
    train_mask = np.zeros(total_frames, dtype=bool)
    for rec in clips_meta:
        if rec["source_id"] in p1_train_ids or rec["corpus"] == "synth_cleanroom":
            s = rec["student_frame_offset"]
            train_mask[s : s + rec["student_num_frames"]] = True
    tr_vals = stu_arr[train_mask].astype(np.float32)
    mean_v = tr_vals.mean(axis=0).tolist()
    std_v = np.maximum(tr_vals.std(axis=0), 1e-2).tolist()

    split_manifest = {
        "schema_version": "1.2.0",
        "stage": "02A_SYNTHETIC",
        "protocols": {
            "P1_LOPO": {
                "fold_00": {
                    "test_player": "00",
                    "val_player": "01",
                    "train": p1_train_ids,
                    "val": p1_val_ids,
                    "test": p1_test_ids,
                }
            },
            "P2_LPO": {"train": p1_train_ids, "val": p1_val_ids, "test": p1_test_ids},
            "P3_ZeroShot": {"isolated_guitar_chords": [], "egset12": [], "p3_note_midi_aux": []},
            "train_aux": {"guitar_techs": [c["source_id"] for c in clips_meta if c["corpus"] == "guitar_techs"], "all": []},
        },
        "clips": manifest_clips,
    }
    norm_stats = {
        "schema_version": "1.2.0",
        "leakage_verified": True,
        "P1_LOPO": {
            "fold_00": {
                "windows": {
                    window_name: {"num_frames": int(tr_vals.shape[0]), "mean": mean_v, "std": std_v}
                }
            }
        },
        "P2_LPO": {
            "fold_00": {
                "windows": {
                    window_name: {"num_frames": int(tr_vals.shape[0]), "mean": mean_v, "std": std_v}
                }
            }
        },
        "cleanroom_all_train": {
            "windows": {
                window_name: {"num_frames": int(tr_vals.shape[0]), "mean": mean_v, "std": std_v}
            }
        },
    }
    manifest_p = out_dir / "split_manifest.json"
    norm_p = out_dir / "norm_stats.json"
    manifest_p.write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    norm_p.write_text(json.dumps(norm_stats, indent=2), encoding="utf-8")

    return {
        "shards_dir": out_dir,
        "labels_dir": out_dir,
        "manifest_path": manifest_p,
        "norm_stats_path": norm_p,
        "split_manifest": split_manifest,
        "norm_stats": norm_stats,
        "shards_index": shards_index,
        "labels_sha256": sha256_file(out_dir / "labels_i16.bin"),
    }
