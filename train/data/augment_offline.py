"""Isolated offline augmentation pipeline for FretCraft v1.2 (Tahap 02B).

STRICT LICENSE ISOLATION (`docs/licenses/AUDIT.md` & RFC-0004):
- This file is the **ONLY** module in the repository permitted to import `spotify/pedalboard`
  (`GPL-3.0`). Neither `crates/`, `python/`, `train/eval/`, `web/`, nor any runtime inference
  code imports this file or `pedalboard`.
- Enforces hard cleanroom RIR/noise whitelists:
  * `PaRIRset`: allows ONLY `d1_*`, `d2_*`, `d3_*`, and `test/*_test.wav`; BLOCKS `GP_ACE`, `GP_MIT`, `GP_SLR28`.
  * `AIR v1.4` (`MIT`), `OpenSLR SLR28` (`Apache-2.0`), `MUSAN noise/speech` (`CC BY 4.0`).
  * 0 `DEMAND`, 0 `MIT IR Survey`, 0 `TONE3000` bulk scrapes.
- Augmented copies are generated strictly for **training splits only** (`val` & `test` NEVER augmented).
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any

import numpy as np
from scipy import io as sp_io
from scipy import signal

try:
    import soundfile as sf  # type: ignore
except ImportError:  # pragma: no cover
    sf = None

try:
    import pedalboard  # type: ignore  # GPL-3.0 strictly isolated inside this offline module
except ImportError:  # pragma: no cover - not required in local synthetic test venv
    pedalboard = None

from train.data.synth_cleanroom import (
    IGNORE_INDEX,
    NO_CHORD_STATE,
    TARGET_SR,
    read_audio_mono_22k,
    render_midi_fluidsynth,
    write_wav_mono_f32,
)

BANNED_ASSET_PATTERNS: tuple[str, ...] = (
    "gp_ace",
    "gp_mit",
    "gp_slr28",
    "mit_ir",
    "ir_survey",
    "demand",
    "tone3000",
    "basic-pitch",
    "chordmini",
    "musdb18",
    "moisesdb",
    "medleydb",
    "idmt-smt",
)


def is_parirset_path_allowed(rel_path: str) -> bool:
    """Enforces `AUDIT.md` cleanroom whitelist for `enricguso/parirset`.

    Allows ONLY `test/*_test.wav` or WAVs tagged `_d1_`, `_d2_`, `_d3_`.
    Hard-blocks `GP_ACE`, `GP_MIT`, `GP_SLR28`, and any banned pattern.
    """
    norm = rel_path.replace("\\", "/").lstrip("./").lower()
    if any(b in norm for b in BANNED_ASSET_PATTERNS):
        return False
    if not norm.endswith(".wav"):
        return False
    if norm.startswith("test/") and norm.endswith("_test.wav"):
        return True
    return ("_d1_" in norm) or ("_d2_" in norm) or ("_d3_" in norm)


def assert_cleanroom_assets(paths: list[str | Path]) -> dict[str, int]:
    """Audits all RIR, noise, speech, and cabinet IR paths for zero blacklisted assets."""
    counts = {
        "total_checked": 0,
        "parirset_allowed": 0,
        "gp_mit_blocked_verified": 0,
        "gp_ace_blocked_verified": 0,
        "gp_slr28_blocked_verified": 0,
        "demand_count": 0,
        "mit_ir_survey_count": 0,
        "tone3000_count": 0,
    }
    for raw_p in paths:
        s = str(raw_p).replace("\\", "/").lower()
        counts["total_checked"] += 1
        for pat in BANNED_ASSET_PATTERNS:
            if pat in s:
                raise AssertionError(f"Forbidden non-cleanroom asset detected: {raw_p} (matched {pat})")
        if "parirset" in s:
            # Extract relative portion after parirset/
            rel = s.split("parirset/", 1)[-1]
            if not is_parirset_path_allowed(rel):
                raise AssertionError(f"Non-whitelisted PaRIRset file detected: {raw_p}")
            counts["parirset_allowed"] += 1
    return counts


def _design_peaking_biquad(fc_hz: float, gain_db: float, q: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Audio EQ Cookbook peaking EQ filter coefficients."""
    w0 = 2.0 * math.pi * fc_hz / sr
    alpha = math.sin(w0) / (2.0 * max(q, 0.1))
    a_lin = 10.0 ** (gain_db / 40.0)
    b0 = 1.0 + alpha * a_lin
    b1 = -2.0 * math.cos(w0)
    b2 = 1.0 - alpha * a_lin
    a0 = 1.0 + alpha / a_lin
    a1 = -2.0 * math.cos(w0)
    a2 = 1.0 - alpha / a_lin
    return np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64), np.array(
        [1.0, a1 / a0, a2 / a0], dtype=np.float64
    )


def generate_cleanroom_cabinet_irs(out_dir: Path, sr: int = TARGET_SR, seed: int = 42) -> list[Path]:
    """Generates 8 deterministic, physically-modeled minimum-phase CC0 guitar cabinet IR WAVs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    np_rng = np.random.default_rng(seed)

    # (filename, hpf_hz, resonance_hz, resonance_db, mid_dip_hz, mid_dip_db, pres_hz, pres_db, lpf_hz)
    voicings = [
        ("cab_1x12_open_clean.wav", 82.0, 115.0, 3.5, 420.0, -3.5, 2400.0, 4.0, 5200.0),
        ("cab_2x12_brit_chime.wav", 88.0, 125.0, 3.0, 500.0, -2.5, 2900.0, 5.5, 5600.0),
        ("cab_4x12_closed_rock.wav", 75.0, 105.0, 5.0, 380.0, -4.5, 2200.0, 4.5, 4600.0),
        ("cab_4x12_vintage_mid.wav", 85.0, 120.0, 3.5, 750.0, 3.0, 2100.0, 3.5, 4400.0),
        ("cab_1x10_tweed_crunch.wav", 105.0, 145.0, 4.0, 900.0, 2.5, 2600.0, 3.0, 4900.0),
        ("cab_2x12_jazz_warm.wav", 72.0, 110.0, 3.0, 620.0, 1.5, 1900.0, -2.0, 3900.0),
        ("cab_4x12_scooped_metal.wav", 70.0, 98.0, 5.5, 650.0, -6.5, 3100.0, 5.0, 4800.0),
        ("cab_1x12_offaxis_dark.wav", 80.0, 118.0, 3.0, 460.0, -3.0, 2000.0, -3.5, 3800.0),
    ]

    paths: list[Path] = []
    n_len = int(0.064 * sr)  # 64 ms tight speaker/mic IR
    for name, hpf, res_f, res_g, mid_f, mid_g, pres_f, pres_g, lpf in voicings:
        imp = np.zeros(n_len, dtype=np.float64)
        imp[0] = 1.0
        # Early cabinet/baffle reflections
        for tap_ms, amp in ((0.6, 0.24), (1.3, -0.18), (2.4, 0.11), (3.8, -0.06)):
            idx = int(round((tap_ms / 1000.0) * sr))
            if idx < n_len:
                imp[idx] += amp + float(np_rng.uniform(-0.02, 0.02))

        b_hp, a_hp = signal.butter(2, hpf / (sr / 2.0), btype="high")
        b_lp, a_lp = signal.butter(4, min(lpf, sr * 0.45) / (sr / 2.0), btype="low")
        b_r, a_r = _design_peaking_biquad(res_f, res_g, 2.2, sr)
        b_m, a_m = _design_peaking_biquad(mid_f, mid_g, 1.4, sr)
        b_p, a_p = _design_peaking_biquad(pres_f, pres_g, 1.8, sr)

        ir = imp
        for b, a in ((b_hp, a_hp), (b_r, a_r), (b_m, a_m), (b_p, a_p), (b_lp, a_lp)):
            ir = signal.lfilter(b, a, ir)

        ir *= np.hanning(n_len * 2)[n_len:]
        norm = float(np.sqrt(np.sum(ir**2) + 1e-12))
        ir_f32 = (ir / norm).astype(np.float32)

        p = out_dir / name
        write_wav_mono_f32(p, ir_f32, sr=sr)
        paths.append(p)
    return paths


def load_rir_pool(assets_dir: Path, resample_fn: Any | None = None, max_per_source: int = 120) -> dict[str, Any]:
    """Loads cleanroom RIRs from `PaRIRset` (whitelisted), `AIR v1.4` (`MIT`), and `SLR28` (`Apache-2.0`)."""
    rirs: list[np.ndarray] = []
    loaded_paths: list[str] = []

    def _add_rir_arr(arr: np.ndarray, orig_sr: int, src_path: Path) -> None:
        mono = np.ascontiguousarray(arr.astype(np.float32))
        if orig_sr != TARGET_SR:
            if resample_fn is not None and orig_sr in (22_050, 44_100, 48_000):
                mono = np.ascontiguousarray(resample_fn(int(orig_sr), mono), dtype=np.float32)
            else:
                g = math.gcd(int(orig_sr), TARGET_SR)
                mono = np.ascontiguousarray(
                    signal.resample_poly(mono, TARGET_SR // g, int(orig_sr) // g).astype(np.float32)
                )
        mono = mono[: int(1.2 * TARGET_SR)]
        # Trim leading silence before direct impulse peak
        if mono.size > 64:
            pk = int(np.argmax(np.abs(mono)))
            start = max(0, pk - 16)
            mono = mono[start:]
        energy = float(np.sqrt(np.sum(mono.astype(np.float64) ** 2) + 1e-12))
        if energy > 1e-6 and mono.size >= 32:
            rirs.append(np.ascontiguousarray((mono / energy).astype(np.float32)))
            loaded_paths.append(str(src_path))

    # 1. PaRIRset (strict whitelist)
    parir_dir = assets_dir / "parirset"
    if parir_dir.exists():
        parir_files = sorted(parir_dir.rglob("*.wav"))
        parir_allowed = [
            p for p in parir_files if is_parirset_path_allowed(p.relative_to(parir_dir).as_posix())
        ]
        for p in parir_allowed[:max_per_source]:
            try:
                _add_rir_arr(read_audio_mono_22k(p, resample_fn=resample_fn), TARGET_SR, p)
            except Exception:
                continue

    # 2. AIR v1.4 (.mat / .wav)
    air_dir = assets_dir / "air_v1_4"
    if air_dir.exists():
        air_mats = sorted(air_dir.rglob("*.mat"))
        loaded_air = 0
        for p in air_mats:
            if loaded_air >= max_per_source:
                break
            try:
                mat = sp_io.loadmat(str(p))
                h = mat.get("h_air")
                if h is None:
                    continue
                h_arr = np.asarray(h, dtype=np.float32).squeeze()
                if h_arr.ndim > 1:
                    h_arr = h_arr[:, 0]
                fs = 48_000
                info = mat.get("air_info")
                if info is not None and hasattr(info, "dtype") and info.dtype.names and "fs" in info.dtype.names:
                    fs = int(np.asarray(info["fs"][0, 0]).item())
                _add_rir_arr(h_arr, fs, p)
                loaded_air += 1
            except Exception:
                continue

    # 3. SLR28 simulated / real RIRs
    slr_dir = assets_dir / "slr28"
    if slr_dir.exists():
        slr_rirs = [
            p
            for p in sorted(slr_dir.rglob("*.wav"))
            if "pointsource_noises" not in p.as_posix().lower()
        ]
        for p in slr_rirs[:max_per_source]:
            try:
                _add_rir_arr(read_audio_mono_22k(p, resample_fn=resample_fn), TARGET_SR, p)
            except Exception:
                continue

    counts = assert_cleanroom_assets(loaded_paths)
    return {"rirs": rirs, "paths": loaded_paths, "audit": counts}


def apply_asymmetric_clipping(x: np.ndarray, drive: float = 3.0, bias: float = 0.12) -> np.ndarray:
    """Smooth asymmetric tube-style overdrive waveshaper (`CC0`)."""
    xf = np.asarray(x, dtype=np.float32)
    zero_off = np.tanh(np.float32(drive * bias))
    shaped = np.tanh(np.float32(drive) * (xf + np.float32(bias))) - zero_off
    return np.ascontiguousarray(shaped * np.float32(1.0 / max(np.max(np.abs(shaped)), 1.0)), dtype=np.float32)


def render_chord_aligned_backing(
    intervals: list[tuple[float, float, int, int, int]],
    duration_sec: float,
    bpm: float,
    sf3_path: Path,
    seed: int = 42,
    resample_fn: Any | None = None,
) -> np.ndarray:
    """Renders Bass + Drum accompaniment aligned strictly to the clip's chord progression & tempo."""
    rng = random.Random(seed)
    tpb = 480
    bass_prog = rng.choice([32, 33, 34, 35, 36])
    bass_evs: list[tuple[int, bytes]] = [(0, bytes([0xC0, bass_prog]))]
    drum_evs: list[tuple[int, bytes]] = []

    sec_per_beat = 60.0 / max(bpm, 50.0)
    beat_idx = 0
    for t0, t1, r_idx, q_idx, b_idx in intervals:
        if r_idx == 12 or q_idx == 11 or r_idx == IGNORE_INDEX or t1 - t0 < 0.15:
            continue
        target_pc = int(b_idx) if 0 <= int(b_idx) < 12 else int(r_idx)
        # Bass register E1 (28) .. Eb2 (39) or up to G2 (43)
        bass_midi = 28 + ((target_pc - 4) % 12)
        fifth_midi = bass_midi + 7 if bass_midi + 7 <= 47 else bass_midi - 5

        cur = float(t0)
        sub_idx = 0
        while cur < float(t1) - 0.10:
            step = sec_per_beat * rng.choice([0.5, 1.0])
            note_dur = min(step * 0.88, float(t1) - cur)
            pitch = bass_midi if (sub_idx % 2 == 0 or q_idx == 5) else fifth_midi
            tk0 = int(round(cur * (bpm / 60.0) * tpb))
            tk1 = max(tk0 + 24, int(round((cur + note_dur) * (bpm / 60.0) * tpb)))
            vel = rng.randint(76, 108)
            bass_evs.append((tk0, bytes([0x90, pitch & 0x7F, vel])))
            bass_evs.append((tk1, bytes([0x80, pitch & 0x7F, 0])))
            cur += step
            sub_idx += 1

    # Continuous tempo-aligned drums over non-silence span
    has_chord = any(r not in (12, IGNORE_INDEX) for _, _, r, _, _ in intervals)
    if has_chord:
        total_beats = max(1, int(math.floor(duration_sec / sec_per_beat)))
        for b in range(total_beats):
            tk0 = b * tpb
            # Channel 9 drums
            drum_evs.append((tk0, bytes([0x99, 36 if b % 2 == 0 else 38, rng.randint(72, 102)])))
            drum_evs.append((tk0 + 160, bytes([0x89, 36 if b % 2 == 0 else 38, 0])))
            for sub in (0, tpb // 2):
                drum_evs.append((tk0 + sub, bytes([0x99, 42, rng.randint(48, 78)])))
                drum_evs.append((tk0 + sub + 100, bytes([0x89, 42, 0])))
            beat_idx += 1

    return render_midi_fluidsynth(
        sf3_path,
        [bass_evs, drum_evs],
        duration_sec,
        tempo_bpm=bpm,
        ticks_per_beat=tpb,
        resample_fn=resample_fn,
    )


def _convolve_rir(pcm: np.ndarray, rir: np.ndarray, wet: float) -> np.ndarray:
    conv = signal.fftconvolve(pcm.astype(np.float64), rir.astype(np.float64), mode="full")[: pcm.size]
    conv_rms = float(np.sqrt(np.mean(conv**2) + 1e-12))
    dry_rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2) + 1e-12))
    if conv_rms > 1e-7 and dry_rms > 1e-7:
        conv *= dry_rms / conv_rms
    out = (1.0 - wet) * pcm + wet * conv.astype(np.float32)
    return np.ascontiguousarray(out.astype(np.float32))


def _mix_at_snr(signal_arr: np.ndarray, interferer_pool: list[np.ndarray], snr_db: float, rng: random.Random) -> np.ndarray:
    if not interferer_pool or signal_arr.size == 0:
        return signal_arr
    sig_rms = float(np.sqrt(np.mean(signal_arr.astype(np.float64) ** 2) + 1e-12))
    if sig_rms < 1e-6:
        return signal_arr
    buf = np.zeros(signal_arr.size, dtype=np.float32)
    pos = 0
    while pos < signal_arr.size:
        src = rng.choice(interferer_pool)
        if src.size < 16:
            break
        need = min(src.size, signal_arr.size - pos)
        start = 0 if src.size <= need else rng.randrange(0, src.size - need)
        buf[pos : pos + need] = src[start : start + need]
        pos += need
    buf_rms = float(np.sqrt(np.mean(buf.astype(np.float64) ** 2) + 1e-12))
    if buf_rms < 1e-7:
        return signal_arr
    desired_rms = sig_rms * (10.0 ** (-snr_db / 20.0))
    return np.ascontiguousarray((signal_arr + buf * np.float32(desired_rms / buf_rms)).astype(np.float32))


def augment_clip(
    pcm_22k: np.ndarray,
    clip_meta: dict[str, Any],
    aug_idx: int,
    curriculum_mode: str,
    rir_pool: list[np.ndarray],
    noise_pool: list[np.ndarray],
    speech_pool: list[np.ndarray],
    cab_ir_paths: list[Path],
    sf3_path: Path | None = None,
    resample_fn: Any | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Applies isolated offline `pedalboard` + cabinet IR + cleanroom RIR/noise + 70:30 full-band curriculum."""
    if pedalboard is None:
        raise RuntimeError("pedalboard is required for augment_clip (run inside Kaggle 02B worker)")

    rng = random.Random(f"{seed}:{clip_meta.get('source_id', '')}:{aug_idx}")
    y = np.ascontiguousarray(pcm_22k, dtype=np.float32)
    is_no_chord = bool(clip_meta.get("is_no_chord_clip", False))

    # 1. Tone & Pedalboard effects chain (GPL-3.0 strictly isolated here)
    effects: list[Any] = [
        pedalboard.HighpassFilter(cutoff_frequency_hz=rng.uniform(55.0, 95.0)),
        pedalboard.Compressor(threshold_db=rng.uniform(-24.0, -12.0), ratio=rng.uniform(2.0, 5.0)),
        pedalboard.LowShelfFilter(
            cutoff_frequency_hz=rng.uniform(110.0, 220.0),
            gain_db=rng.uniform(-4.0, 4.0),
        ),
        pedalboard.PeakFilter(
            cutoff_frequency_hz=rng.uniform(450.0, 1400.0),
            gain_db=rng.uniform(-4.0, 4.0),
            q=rng.uniform(0.7, 2.0),
        ),
        pedalboard.HighShelfFilter(
            cutoff_frequency_hz=rng.uniform(2800.0, 5200.0),
            gain_db=rng.uniform(-5.0, 4.0),
        ),
    ]

    style = str(clip_meta.get("style", "")).lower()
    use_electric_drive = (not is_no_chord) and (
        ("electric" in style and rng.random() < 0.55) or rng.random() < 0.16
    )
    if use_electric_drive:
        y = apply_asymmetric_clipping(y, drive=rng.uniform(2.0, 5.5), bias=rng.uniform(0.06, 0.20))
        effects.append(pedalboard.Distortion(drive_db=rng.uniform(6.0, 18.0)))
        if cab_ir_paths:
            cab_p = rng.choice(cab_ir_paths)
            effects.append(pedalboard.Convolution(str(cab_p), mix=rng.uniform(0.75, 1.0)))

    if (not is_no_chord) and rng.random() < 0.25:
        effects.append(
            pedalboard.Chorus(
                rate_hz=rng.uniform(0.4, 2.2),
                depth=rng.uniform(0.10, 0.35),
                mix=rng.uniform(0.15, 0.40),
            )
        )
    if (not is_no_chord) and rng.random() < 0.20:
        effects.append(
            pedalboard.Delay(
                delay_seconds=rng.uniform(0.08, 0.28),
                feedback=rng.uniform(0.10, 0.30),
                mix=rng.uniform(0.08, 0.25),
            )
        )

    board = pedalboard.Pedalboard(effects)
    y = np.ascontiguousarray(board(y, TARGET_SR).astype(np.float32))

    # 2. 70:30 Clean Solo vs Chord-Aligned Full-Band Curriculum (never add bass to No-Chord clips)
    if (not is_no_chord) and curriculum_mode == "full_band_30" and sf3_path is not None and sf3_path.exists():
        intervals = clip_meta.get("intervals", [])
        if intervals:
            backing = render_chord_aligned_backing(
                intervals=intervals,
                duration_sec=y.size / float(TARGET_SR),
                bpm=float(clip_meta.get("bpm", 110.0)),
                sf3_path=sf3_path,
                seed=rng.randrange(2**31 - 1),
                resample_fn=resample_fn,
            )
            g_rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-12))
            b_rms = float(np.sqrt(np.mean(backing.astype(np.float64) ** 2) + 1e-12))
            if g_rms > 1e-6 and b_rms > 1e-6:
                rel_db = rng.uniform(-10.0, -4.0)
                scale = (g_rms * (10.0 ** (rel_db / 20.0))) / b_rms
                y = np.ascontiguousarray((y + backing[: y.size] * np.float32(scale)).astype(np.float32))
        if speech_pool and rng.random() < 0.70:
            y = _mix_at_snr(y, speech_pool, snr_db=rng.uniform(0.0, 15.0), rng=rng)
    elif speech_pool and (not is_no_chord) and rng.random() < 0.15:
        y = _mix_at_snr(y, speech_pool, snr_db=rng.uniform(10.0, 20.0), rng=rng)

    # 3. Cleanroom RIR Convolution
    if rir_pool:
        rir = rng.choice(rir_pool)
        wet = rng.uniform(0.15, 0.65) if curriculum_mode == "clean_solo_70" else rng.uniform(0.10, 0.45)
        y = _convolve_rir(y, rir, wet=wet)

    # 4. Cleanroom Background Noise (MUSAN / SLR28)
    if noise_pool:
        snr_db = rng.uniform(10.0, 28.0) if not is_no_chord else rng.uniform(4.0, 16.0)
        y = _mix_at_snr(y, noise_pool, snr_db=snr_db, rng=rng)

    # 5. Safe Peak Normalization (-1 .. -6 dBFS)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 1e-6:
        target_peak = 10.0 ** (rng.uniform(-6.0, -1.0) / 20.0)
        y = np.ascontiguousarray((y * np.float32(target_peak / peak)).astype(np.float32))
    return y
