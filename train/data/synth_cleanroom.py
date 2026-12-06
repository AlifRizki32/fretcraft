"""Cleanroom guitar synthesis for FretCraft v1.2 (Tahap 02B).

Generates ~4.5 hours of clean `22,050 Hz` mono `float32` guitar & calibrated `N` (No-Chord)
audio clips using ONLY verified cleanroom assets:
- 5 CC0-1.0 SFZ instrument repositories (emilyguitar, shinyguitar, blackgreen,
  freepats spanish-classical-guitar, freepats electric-guitar-FSBS-clean)
- `MuseScore_General.sf3` (MIT) via `fluidsynth`
- Optional `sfizz_render` CLI if installed
- `fretcraft_core.VoicingSolver` across 5 tunings (`25-30%` alternate tunings)

Key empirical calibrations from Tahap 02A:
1. Injects explicit `N` (No-Chord) segments & dedicated `N` clips (~15.5% of synth duration ->
   ~9.5-11.2% of effective combined train duration, calibrating Live Mic `N` predictions).
2. Heavily upsamples the 5 rare GuitarSet qualities (`dim`, `aug`, `sus4`, `sus2`, `hdim7`),
   `5` power chords, and slash/inversion voicings (~30% of non-`5` chords).
3. All alternate tuning (`Drop-D`, `Eb Standard`, `DADGAD`, `Open G`) and capo voicings emit
   exact **concert-pitch** chord/bass labels derived from actual lowest sounding MIDI notes.
"""

from __future__ import annotations

import math
import random
import re
import shutil
import struct
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

try:
    import soundfile as sf  # type: ignore
except ImportError:  # pragma: no cover - optional locally, installed on Kaggle
    sf = None

TARGET_SR = 22_050
HOP_SIZE = 1024
NUM_CQT_BINS = 144
IGNORE_INDEX = -100
NO_CHORD_STATE = 132

ROOTS: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
QUALITIES: tuple[str, ...] = (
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
)
NUM_ROOTS_PITCH = 12
NUM_QUALITIES_PITCH = 11

# Exact open-string MIDI pitches matching `crates/fretcraft-core/src/voicing.rs`
TUNING_OPEN_MIDI: dict[str, tuple[int, int, int, int, int, int]] = {
    "eadgbe": (40, 45, 50, 55, 59, 64),
    "drop_d": (38, 45, 50, 55, 59, 64),
    "eb_standard": (39, 44, 49, 54, 58, 63),
    "dadgad": (38, 45, 50, 55, 57, 62),
    "open_g": (38, 43, 50, 55, 59, 62),
}

TUNING_WEIGHTS: list[tuple[str, float]] = [
    ("eadgbe", 0.72),
    ("drop_d", 0.08),
    ("eb_standard", 0.07),
    ("dadgad", 0.07),
    ("open_g", 0.06),
]

QUALITY_INTERVALS: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "hdim7": (0, 3, 6, 10),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "sus2": (0, 2, 7),
    "sus4": (0, 5, 7),
    "5": (0, 7),
}

# Rare-class calibrated sampling weights (prioritizes dim 0.15%, aug 0.29%, sus4 1.98%, sus2 2.19%, hdim7 2.57%, 5)
SYNTH_QUALITY_WEIGHTS: dict[str, float] = {
    "dim": 0.115,
    "aug": 0.115,
    "sus4": 0.105,
    "sus2": 0.105,
    "hdim7": 0.105,
    "5": 0.105,
    "maj": 0.075,
    "min": 0.075,
    "7": 0.070,
    "maj7": 0.065,
    "min7": 0.065,
}

REL_SEMITONE_TO_DEGREE: dict[int, str] = {
    0: "",
    1: "b2",
    2: "2",
    3: "b3",
    4: "3",
    5: "4",
    6: "b5",
    7: "5",
    8: "b6",
    9: "6",
    10: "b7",
    11: "7",
}

NOTE_NAME_TO_PC: dict[str, int] = {
    "c": 0,
    "c#": 1,
    "db": 1,
    "d": 2,
    "d#": 3,
    "eb": 3,
    "e": 4,
    "f": 5,
    "f#": 6,
    "gb": 6,
    "g": 7,
    "g#": 8,
    "ab": 8,
    "a": 9,
    "a#": 10,
    "bb": 10,
    "b": 11,
}


def encode_state(root_idx: int, quality_idx: int) -> int:
    """Encodes `(root_idx, quality_idx)` into `0..132` (`132` for No-Chord `N`)."""
    if root_idx == 12 or quality_idx == 11:
        return NO_CHORD_STATE
    return root_idx * NUM_QUALITIES_PITCH + quality_idx


def state_bass_to_harte(state_133: int, bass_idx: int) -> str:
    """Formats canonical `(state_133, bass_idx)` as Harte label string."""
    if state_133 == NO_CHORD_STATE or bass_idx == 12:
        return "N"
    r_idx = state_133 // NUM_QUALITIES_PITCH
    q_idx = state_133 % NUM_QUALITIES_PITCH
    base = f"{ROOTS[r_idx]}:{QUALITIES[q_idx]}"
    if bass_idx != r_idx and 0 <= bass_idx < 12:
        deg = REL_SEMITONE_TO_DEGREE[(bass_idx - r_idx) % 12]
        if deg:
            return f"{base}/{deg}"
    return base


def parse_sfz_note(val: str) -> int:
    """Parses SFZ note specifier (`60` or `c4` / `f#2`) to MIDI note number."""
    s = val.strip().lower()
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    m = re.fullmatch(r"([a-g][#b]?)(-?\d+)", s)
    if not m:
        raise ValueError(f"Invalid SFZ note value: {val!r}")
    pc = NOTE_NAME_TO_PC[m.group(1)]
    octave = int(m.group(2))
    return (octave + 1) * 12 + pc


def write_wav_mono_f32(path: Path, samples: np.ndarray, sr: int = TARGET_SR) -> None:
    """Writes mono 16-bit PCM WAV cleanly using stdlib `wave`."""
    arr = np.asarray(samples, dtype=np.float32)
    pcm_i16 = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm_i16.tobytes())


def read_audio_mono_22k(path: Path, resample_fn: Any | None = None) -> np.ndarray:
    """Loads `.wav`/`.flac`/`.ogg` mono `float32` at `22,050 Hz`."""
    mono: np.ndarray
    sr: int
    if sf is not None:
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=True)
            mono = np.ascontiguousarray(data.mean(axis=1), dtype=np.float32)
        except Exception:
            if path.suffix.lower() != ".wav":
                raise
            from scipy.io import wavfile

            sr, raw_arr = wavfile.read(str(path))
            arr = np.asarray(raw_arr)
            if np.issubdtype(arr.dtype, np.integer):
                max_val = float(np.iinfo(arr.dtype).max)
                arr_f = arr.astype(np.float32) / max_val
            else:
                arr_f = arr.astype(np.float32)
            mono = (
                np.ascontiguousarray(arr_f.mean(axis=1), dtype=np.float32)
                if arr_f.ndim > 1
                else np.ascontiguousarray(arr_f, dtype=np.float32)
            )
    else:
        with wave.open(str(path), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported sample width {sw} in {path}")
        mono = arr.reshape(-1, ch).mean(axis=1).astype(np.float32) if ch > 1 else np.ascontiguousarray(arr)

    if int(sr) == TARGET_SR:
        return mono
    if resample_fn is not None and int(sr) in (22_050, 44_100, 48_000):
        return np.ascontiguousarray(resample_fn(int(sr), mono), dtype=np.float32)
    g = math.gcd(int(sr), TARGET_SR)
    return np.ascontiguousarray(
        signal.resample_poly(mono, TARGET_SR // g, int(sr) // g).astype(np.float32)
    )


def _vlq(n: int) -> bytes:
    """Encodes non-negative integer as MIDI Variable Length Quantity."""
    buf = [n & 0x7F]
    n >>= 7
    while n:
        buf.append((n & 0x7F) | 0x80)
        n >>= 7
    buf.reverse()
    return bytes(buf)


def write_standard_midi_file(
    path: Path,
    tracks_events: list[list[tuple[int, bytes]]],
    ticks_per_beat: int = 480,
    tempo_bpm: float = 120.0,
) -> None:
    """Writes a valid Type-1 Standard MIDI File (`MThd` + `MTrk`) using stdlib only."""
    us_per_beat = int(round(60_000_000.0 / max(tempo_bpm, 20.0)))
    tempo_meta = bytes([0xFF, 0x51, 0x03]) + us_per_beat.to_bytes(3, "big")

    encoded_tracks: list[bytes] = []
    for idx, evs in enumerate(tracks_events):
        events = list(evs)
        if idx == 0:
            events.append((0, tempo_meta))
        events.sort(key=lambda x: x[0])
        body = bytearray()
        prev_t = 0
        for t_tick, msg in events:
            dt = max(0, int(t_tick) - prev_t)
            prev_t = max(prev_t, int(t_tick))
            body.extend(_vlq(dt))
            body.extend(msg)
        body.extend(_vlq(0))
        body.extend(b"\xFF\x2F\x00")
        encoded_tracks.append(b"MTrk" + struct.pack(">I", len(body)) + bytes(body))

    hdr = b"MThd" + struct.pack(">IHHH", 6, 1, len(encoded_tracks), ticks_per_beat)
    path.write_bytes(hdr + b"".join(encoded_tracks))


@dataclass
class SfzRegion:
    """Parsed SFZ multisample region."""

    sample_path: Path
    lokey: int
    hikey: int
    pitch_keycenter: int
    lovel: int
    hivel: int
    tune_cents: float
    volume_db: float
    release_sec: float


class SfzInstrument:
    """Lightweight parser & cached multisample renderer for CC0 `.sfz` instruments."""

    def __init__(
        self,
        name: str,
        sfz_path: Path,
        style: str = "acoustic",
        max_cached_samples: int = 96,
        resample_fn: Any | None = None,
    ) -> None:
        self.name = name
        self.sfz_path = sfz_path
        self.style = style
        self.max_cached_samples = max_cached_samples
        self.resample_fn = resample_fn
        self.regions: list[SfzRegion] = self._parse_sfz(sfz_path)
        self._pcm_cache: dict[Path, np.ndarray] = {}

    def _expand_lines(self, path: Path, depth: int = 0) -> list[str]:
        if depth > 4 or not path.exists():
            return []
        out: list[str] = []
        txt = path.read_text(encoding="utf-8", errors="ignore")
        for raw in txt.splitlines():
            line = raw.split("//", 1)[0].strip()
            if not line:
                continue
            inc = re.match(r'^#include\s+"([^"]+)"', line)
            if inc:
                inc_path = (path.parent / inc.group(1)).resolve()
                out.extend(self._expand_lines(inc_path, depth + 1))
            else:
                out.append(line)
        return out

    def _parse_sfz(self, sfz_path: Path) -> list[SfzRegion]:
        lines = self._expand_lines(sfz_path)
        token_re = re.compile(
            r"(<[a-z_]+>|default_path=[^\n]+|[a-z_]+=(?:[^\s<]+(?:\s+[^\s<=]+)*))",
            re.IGNORECASE,
        )
        # Simpler robust tokenization: split opcode headers cleanly while preserving sample paths with spaces
        text = "\n".join(lines)
        sections = re.split(r"(?=<(?:control|global|group|region|master)>)", text, flags=re.IGNORECASE)

        default_path = ""
        global_kv: dict[str, str] = {}
        group_kv: dict[str, str] = {}
        regions: list[SfzRegion] = []

        kv_pat = re.compile(r"([a-z_]+)=([^=\n]+?)(?=\s+[a-z_]+=|$)", re.IGNORECASE)

        def parse_block_kv(body: str) -> dict[str, str]:
            out: dict[str, str] = {}
            for line in body.splitlines():
                for m in kv_pat.finditer(line.strip()):
                    out[m.group(1).lower()] = m.group(2).strip().strip('"')
            return out

        for sec in sections:
            sec_s = sec.strip()
            if not sec_s:
                continue
            m_tag = re.match(r"^<([a-z_]+)>\s*(.*)$", sec_s, flags=re.IGNORECASE | re.DOTALL)
            if not m_tag:
                continue
            tag = m_tag.group(1).lower()
            body = m_tag.group(2)
            kv = parse_block_kv(body)
            if tag == "control":
                if "default_path" in kv:
                    default_path = kv["default_path"].replace("\\", "/")
            elif tag == "global":
                global_kv.update(kv)
            elif tag in ("master", "group"):
                group_kv = {**global_kv, **kv}
            elif tag == "region":
                merged = {**global_kv, **group_kv, **kv}
                sample_rel = merged.get("sample")
                if not sample_rel or sample_rel.startswith("*"):
                    continue
                sample_rel_norm = sample_rel.replace("\\", "/")
                cand = (sfz_path.parent / default_path / sample_rel_norm).resolve()
                if not cand.exists():
                    cand = (sfz_path.parent / sample_rel_norm).resolve()
                if not cand.exists():
                    continue
                # Skip pure finger noise / fret-squeak effect layers if non-pitched
                if any(tok in sample_rel_norm.lower() for tok in ("noise", "squeak", "release")) and (
                    "lokey" not in merged and "key" not in merged
                ):
                    continue
                try:
                    if "key" in merged:
                        k = parse_sfz_note(merged["key"])
                        lokey = hikey = pitch_kc = k
                    else:
                        lokey = parse_sfz_note(merged.get("lokey", "0"))
                        hikey = parse_sfz_note(merged.get("hikey", "127"))
                        pitch_kc = parse_sfz_note(merged.get("pitch_keycenter", str((lokey + hikey) // 2)))
                    lovel = int(float(merged.get("lovel", 0)))
                    hivel = int(float(merged.get("hivel", 127)))
                    tune = float(merged.get("tune", 0.0))
                    vol = float(merged.get("volume", 0.0))
                    rel = float(merged.get("ampeg_release", 0.22))
                except Exception:
                    continue
                regions.append(
                    SfzRegion(
                        sample_path=cand,
                        lokey=lokey,
                        hikey=hikey,
                        pitch_keycenter=pitch_kc,
                        lovel=lovel,
                        hivel=hivel,
                        tune_cents=tune,
                        volume_db=vol,
                        release_sec=max(0.05, min(rel, 1.5)),
                    )
                )
        return regions

    def _get_pcm(self, sample_path: Path) -> np.ndarray:
        if sample_path not in self._pcm_cache:
            if len(self._pcm_cache) >= self.max_cached_samples:
                # FIFO eviction keeps memory strictly bounded on Kaggle
                oldest = next(iter(self._pcm_cache))
                self._pcm_cache.pop(oldest, None)
            try:
                pcm = read_audio_mono_22k(sample_path, resample_fn=self.resample_fn)
                # Trim long silence tails (> 4.0s) to speed mixing
                pcm = pcm[: TARGET_SR * 4]
            except Exception as exc:
                print(f"[SFZ WARN] Skipping unreadable sample {sample_path.name}: {exc}", flush=True)
                pcm = np.zeros(0, dtype=np.float32)
            self._pcm_cache[sample_path] = pcm
        return self._pcm_cache[sample_path]

    def match_region(self, midi_note: int, velocity: int, rng: random.Random) -> SfzRegion | None:
        cands = [
            r
            for r in self.regions
            if r.lokey <= midi_note <= r.hikey and r.lovel <= velocity <= r.hivel
        ]
        if not cands and self.regions:
            # Nearest key fallback inside playable guitar range
            cands = sorted(self.regions, key=lambda r: abs(r.pitch_keycenter - midi_note))[:2]
        if not cands:
            return None
        return rng.choice(cands)

    def render_events(
        self,
        events: list[tuple[float, float, int, int]],
        duration_sec: float,
        rng: random.Random,
    ) -> np.ndarray:
        """Renders `(onset_sec, dur_sec, midi_note, velocity)` tuples to mono `f32` `22,050 Hz`."""
        n_total = max(1, int(round(duration_sec * TARGET_SR)))
        mix = np.zeros(n_total, dtype=np.float32)

        for onset_s, dur_s, midi_note, vel in events:
            reg = self.match_region(midi_note, vel, rng)
            if reg is None:
                continue
            src = self._get_pcm(reg.sample_path)
            if src.size < 16:
                alt_cands = [r for r in self.regions if r.lokey <= midi_note <= r.hikey and r.sample_path != reg.sample_path]
                for alt in alt_cands[:3]:
                    src = self._get_pcm(alt.sample_path)
                    if src.size >= 16:
                        reg = alt
                        break
            if src.size < 16:
                continue

            semis = float(midi_note - reg.pitch_keycenter) + reg.tune_cents / 100.0
            ratio = 2.0 ** (semis / 12.0)
            note_len = max(int(round((dur_s + reg.release_sec) * TARGET_SR)), 64)

            if abs(ratio - 1.0) < 1e-4:
                seg = src[:note_len].copy()
            else:
                out_indices = np.arange(min(note_len, int(len(src) / ratio)), dtype=np.float64) * ratio
                valid = out_indices < (len(src) - 1)
                idx = out_indices[valid]
                seg = np.interp(idx, np.arange(len(src), dtype=np.float64), src).astype(np.float32)

            if seg.size < 32:
                continue

            # Natural velocity & release envelope
            hold_n = max(16, min(seg.size, int(round(dur_s * TARGET_SR))))
            rel_n = min(seg.size - hold_n, int(round(reg.release_sec * TARGET_SR)))
            end_n = min(seg.size, hold_n + rel_n)
            seg = seg[:end_n].copy()
            fade_in = min(48, seg.size)
            seg[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
            if rel_n > 8 and end_n > hold_n:
                seg[hold_n:end_n] *= np.linspace(1.0, 0.0, end_n - hold_n, dtype=np.float32)
            elif seg.size > 64:
                seg[-64:] *= np.linspace(1.0, 0.0, 64, dtype=np.float32)

            gain = ((max(1, min(vel, 127)) / 127.0) ** 1.35) * (10.0 ** (reg.volume_db / 20.0)) * 0.38
            s0 = max(0, int(round(onset_s * TARGET_SR)))
            s1 = min(n_total, s0 + seg.size)
            if s1 > s0:
                mix[s0:s1] += seg[: s1 - s0] * np.float32(gain)

        peak = float(np.max(np.abs(mix))) if mix.size else 0.0
        if peak > 0.89:
            mix *= np.float32(0.89 / peak)
        return np.ascontiguousarray(mix, dtype=np.float32)


def discover_cleanroom_sfzs(assets_dir: Path, resample_fn: Any | None = None) -> list[SfzInstrument]:
    """Discovers verified CC0-1.0 SFZ guitar instruments under `assets_dir/sfz/`."""
    sfz_root = assets_dir / "sfz"
    if not sfz_root.exists():
        return []

    # Curated SFZ file preferences per CC0 repo
    preferred_patterns = [
        ("emily_clean", "emilyguitar", ["emily_clean.sfz", "emily_chords.sfz", "emily_basic.sfz"], "acoustic"),
        ("shiny_acoustic", "shinyguitar", ["Programs/acoustic.sfz", "Programs/acoustic_five.sfz"], "acoustic"),
        ("blackgreen_guitar", "blackgreen", [], "electric"),
        ("freepats_classical", "freepats_classical", [], "classical"),
        ("freepats_electric", "freepats_electric", [], "electric"),
    ]
    instruments: list[SfzInstrument] = []
    for inst_name, subdir_hint, pref_rels, style in preferred_patterns:
        cand_dirs = [d for d in sfz_root.iterdir() if d.is_dir() and subdir_hint in d.name.lower()]
        if not cand_dirs:
            continue
        base_d = cand_dirs[0]
        picked: Path | None = None
        for rel in pref_rels:
            matches = list(base_d.rglob(rel))
            if matches:
                picked = matches[0]
                break
        if picked is None:
            all_sfzs = sorted(base_d.rglob("*.sfz"))
            non_noise = [p for p in all_sfzs if "noise" not in p.stem.lower() and "fx" not in p.stem.lower()]
            if non_noise:
                picked = non_noise[0]
            elif all_sfzs:
                picked = all_sfzs[0]
        if picked is not None:
            inst = SfzInstrument(inst_name, picked, style=style, resample_fn=resample_fn)
            if inst.regions and inst._get_pcm(inst.regions[0].sample_path).size >= 64:
                instruments.append(inst)
            elif inst.regions:
                # Check up to 3 regions in case the first sample was invalid
                for r in inst.regions[1:4]:
                    if inst._get_pcm(r.sample_path).size >= 64:
                        instruments.append(inst)
                        break
    return instruments


def render_midi_fluidsynth(
    sf3_path: Path,
    tracks_events: list[list[tuple[int, bytes]]],
    duration_sec: float,
    tempo_bpm: float = 120.0,
    ticks_per_beat: int = 480,
    resample_fn: Any | None = None,
) -> np.ndarray:
    """Renders MIDI events using `fluidsynth` + `MuseScore_General.sf3` (`MIT`) to mono `22,050 Hz`."""
    if shutil.which("fluidsynth") is None:
        raise RuntimeError("fluidsynth binary not found in PATH")
    n_target = max(1, int(round(duration_sec * TARGET_SR)))
    with tempfile.TemporaryDirectory(prefix="fc_fs_") as tmp:
        tmp_d = Path(tmp)
        mid_path = tmp_d / "score.mid"
        wav_path = tmp_d / "out.wav"
        write_standard_midi_file(
            mid_path, tracks_events, ticks_per_beat=ticks_per_beat, tempo_bpm=tempo_bpm
        )
        proc = subprocess.run(
            [
                "fluidsynth",
                "-ni",
                "-F",
                str(wav_path),
                "-r",
                str(TARGET_SR),
                "-g",
                "0.85",
                str(sf3_path),
                str(mid_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not wav_path.exists():
            raise RuntimeError(f"fluidsynth render failed: {proc.stderr[:400]}")
        pcm = read_audio_mono_22k(wav_path, resample_fn=resample_fn)

    if pcm.size < n_target:
        out = np.zeros(n_target, dtype=np.float32)
        out[: pcm.size] = pcm
        return out
    return np.ascontiguousarray(pcm[:n_target], dtype=np.float32)


def voicing_to_midi_notes(
    frets: list[int] | tuple[int, ...], tuning: str, capo: int
) -> tuple[list[int], int]:
    """Converts capo-relative frets to sorted sounding MIDI notes and lowest sounding pitch class."""
    open_midi = TUNING_OPEN_MIDI[tuning]
    notes: list[int] = []
    for s_idx, f in enumerate(frets):
        if f is None or int(f) < 0:
            continue
        notes.append(int(open_midi[s_idx]) + int(capo) + int(f))
    notes.sort()
    bass_pc = notes[0] % 12 if notes else 12
    return notes, bass_pc


def _fallback_chord_midi(root_idx: int, quality_name: str, bass_idx: int) -> tuple[list[int], int]:
    """Fallback guitar-register chord MIDI notes if VoicingSolver has no candidate."""
    bass_midi = 40 + ((bass_idx - 4) % 12)  # E2..Eb3
    notes = [bass_midi]
    ivs = QUALITY_INTERVALS.get(quality_name, (0, 4, 7))
    for iv in ivs:
        pc = (root_idx + iv) % 12
        pitch = 48 + pc
        while pitch <= bass_midi + 2:
            pitch += 12
        notes.append(pitch)
    notes = sorted(set(notes))
    return notes, (notes[0] % 12)


def sample_voicing_notes(
    solver: Any,
    root_idx: int,
    quality_name: str,
    bass_req: int | None,
    tuning: str,
    capo: int,
    rng: random.Random,
) -> tuple[list[int], int, int]:
    """Selects a biomechanically valid guitar voicing and returns `(midi_notes, true_bass_idx, state_133)`."""
    q_idx = QUALITIES.index(quality_name)
    state_133 = encode_state(root_idx, q_idx)
    if solver is not None:
        profile = rng.choice(["beginner", "intermediate_advanced"])
        cands = solver.generate_candidates(
            state_133, bass=bass_req, tuning=tuning, capo=capo, profile=profile
        )
        if not cands and bass_req is not None:
            cands = solver.generate_candidates(
                state_133, bass=None, tuning=tuning, capo=capo, profile=profile
            )
        if cands:
            top_cands = cands[: min(5, len(cands))]
            chosen = rng.choice(top_cands)
            notes, true_bass = voicing_to_midi_notes(chosen["frets"], tuning, capo)
            if notes:
                return notes, true_bass, state_133
    notes, true_bass = _fallback_chord_midi(root_idx, quality_name, bass_req if bass_req is not None else root_idx)
    return notes, true_bass, state_133


def intervals_to_frame_labels(
    intervals: list[tuple[float, float, int, int, int]],
    n_frames: int,
    hop_size: int = HOP_SIZE,
    sr: int = TARGET_SR,
) -> np.ndarray:
    """Converts chord intervals `(t0, t1, root_idx, quality_idx, bass_idx)` to `(T, 5)` `int16`.

    Columns: `[root_idx, quality_idx, bass_idx, state_133, boundary]`.
    """
    arr = np.zeros((n_frames, 5), dtype=np.int16)
    arr[:, 0] = 12
    arr[:, 1] = 11
    arr[:, 2] = 12
    arr[:, 3] = NO_CHORD_STATE
    arr[:, 4] = 0

    times = (np.arange(n_frames, dtype=np.float64) + 0.5) * (hop_size / float(sr))
    for t0, t1, r_idx, q_idx, b_idx in intervals:
        if r_idx == 12 or q_idx == 11:
            r_eff, q_eff, b_eff, st = 12, 11, 12, NO_CHORD_STATE
        elif r_idx == IGNORE_INDEX or q_idx == IGNORE_INDEX:
            r_eff, q_eff, b_eff, st = IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX
        else:
            r_eff = int(r_idx)
            q_eff = int(q_idx)
            b_eff = int(b_idx) if 0 <= int(b_idx) < 12 else r_eff
            st = encode_state(r_eff, q_eff)
        mask = (times >= float(t0)) & (times < float(t1))
        arr[mask, 0] = r_eff
        arr[mask, 1] = q_eff
        arr[mask, 2] = b_eff
        arr[mask, 3] = st

    if n_frames > 1:
        changes = arr[1:, 3] != arr[:-1, 3]
        valid = (arr[1:, 3] != IGNORE_INDEX) & (arr[:-1, 3] != IGNORE_INDEX)
        arr[1:, 4] = np.where(changes & valid, 1, 0).astype(np.int16)
    return arr


def _build_chord_events(
    midi_notes: list[int],
    t0: float,
    t1: float,
    pattern: str,
    bpm: float,
    rng: random.Random,
) -> list[tuple[float, float, int, int]]:
    """Generates strums / arpeggios / power-chord palm-mute events inside `[t0, t1)`."""
    if not midi_notes:
        return []
    dur = max(0.2, t1 - t0)
    beat_sec = 60.0 / bpm
    events: list[tuple[float, float, int, int]] = []

    if pattern == "strum":
        step = max(beat_sec / rng.choice([1.0, 2.0]), 0.30)
        cur = t0
        down = True
        while cur < t1 - 0.10:
            hit_dur = min(step * rng.uniform(0.75, 1.05), t1 - cur)
            ordered = midi_notes if down else list(reversed(midi_notes))
            delay_step = rng.uniform(0.015, 0.035) / max(len(ordered) - 1, 1)
            base_vel = rng.randint(68, 112) if down else rng.randint(56, 98)
            for idx, n in enumerate(ordered):
                on = cur + idx * delay_step + rng.uniform(-0.005, 0.005)
                vel = max(42, min(124, base_vel + rng.randint(-8, 8)))
                events.append((max(t0, on), max(0.12, hit_dur - idx * delay_step), n, vel))
            cur += step
            down = not down
    elif pattern == "arpeggio":
        sub = beat_sec / 2.0
        arp_seq = midi_notes + list(reversed(midi_notes[1:-1])) if len(midi_notes) >= 3 else midi_notes
        cur = t0
        step_i = 0
        while cur < t1 - 0.08:
            n = arp_seq[step_i % len(arp_seq)]
            vel = rng.randint(58, 102)
            note_dur = min(sub * rng.uniform(1.1, 1.8), t1 - cur)
            events.append((max(t0, cur + rng.uniform(-0.006, 0.006)), max(0.12, note_dur), n, vel))
            cur += sub
            step_i += 1
    else:  # "power_eighth"
        sub = beat_sec / 2.0
        cur = t0
        idx = 0
        low_notes = midi_notes[: min(3, len(midi_notes))]
        while cur < t1 - 0.08:
            is_accent = (idx % 2) == 0
            note_dur = min(sub * (0.95 if is_accent else 0.55), t1 - cur)
            vel = rng.randint(92, 118) if is_accent else rng.randint(62, 86)
            for j, n in enumerate(low_notes):
                events.append((max(t0, cur + j * 0.006), max(0.08, note_dur), n, vel))
            cur += sub
            idx += 1
    return events


def _sample_chord_sequence(n_chords: int, rng: random.Random) -> list[tuple[int, str, int | None]]:
    """Generates harmonic & rare-class upsampled chord progression."""
    qualities = list(SYNTH_QUALITY_WEIGHTS.keys())
    weights = [SYNTH_QUALITY_WEIGHTS[q] for q in qualities]

    cur_root = rng.randrange(12)
    seq: list[tuple[int, str, int | None]] = []
    # Common guitar root motion intervals in semitones
    intervals = [0, 2, 3, 4, 5, 7, 8, 9, 10]
    for i in range(n_chords):
        if i > 0:
            cur_root = (cur_root + rng.choice(intervals)) % 12
        q = rng.choices(qualities, weights=weights, k=1)[0]
        bass_req: int | None = None
        if q != "5" and rng.random() < 0.30:
            tones = [iv for iv in QUALITY_INTERVALS[q] if iv != 0]
            if tones:
                bass_req = (cur_root + rng.choice(tones)) % 12
        seq.append((cur_root, q, bass_req))
    return seq


def _build_explicit_no_chord_pcm(
    n_samples: int,
    variant: str,
    rng: random.Random,
    sf3_path: Path | None,
    noise_pool: list[np.ndarray],
    speech_pool: list[np.ndarray],
    resample_fn: Any | None,
) -> np.ndarray:
    """Synthesizes clean `N` (No-Chord) audio: silence/room tone, percussive drums, or noise/speech."""
    dur_sec = n_samples / float(TARGET_SR)
    if variant == "percussion_sf3" and sf3_path is not None and sf3_path.exists() and shutil.which("fluidsynth"):
        bpm = rng.uniform(76.0, 140.0)
        beat_ticks = 480
        total_beats = int(math.ceil(dur_sec * bpm / 60.0))
        evs: list[tuple[int, bytes]] = []
        for b in range(total_beats):
            t0 = b * beat_ticks
            # Channel 9 (index 9 = 0x99/0x89) unpitched GM drums ONLY
            drum_kick = 36
            drum_snare = 38 if (b % 4 in (1, 3)) else None
            evs.append((t0, bytes([0x99, drum_kick, rng.randint(80, 110)])))
            evs.append((t0 + 180, bytes([0x89, drum_kick, 0])))
            if drum_snare is not None:
                evs.append((t0, bytes([0x99, drum_snare, rng.randint(75, 105)])))
                evs.append((t0 + 180, bytes([0x89, drum_snare, 0])))
            for sub in (0, beat_ticks // 2):
                hh = 42 if sub == 0 else rng.choice([42, 44, 51])
                evs.append((t0 + sub, bytes([0x99, hh, rng.randint(55, 88)])))
                evs.append((t0 + sub + 120, bytes([0x89, hh, 0])))
        return render_midi_fluidsynth(sf3_path, [evs], dur_sec, tempo_bpm=bpm, resample_fn=resample_fn)

    np_rng = np.random.default_rng(rng.randrange(2**31 - 1))
    if variant == "musan_speech" and speech_pool:
        base = np.zeros(n_samples, dtype=np.float32)
        pos = 0
        while pos < n_samples:
            src = rng.choice(speech_pool)
            need = min(src.size, n_samples - pos)
            start = 0 if src.size <= need else rng.randrange(0, src.size - need)
            base[pos : pos + need] = src[start : start + need]
            pos += need
        rms = float(np.sqrt(np.mean(base**2) + 1e-12))
        target_rms = 10.0 ** (rng.uniform(-24.0, -14.0) / 20.0)
        return np.ascontiguousarray((base * (target_rms / max(rms, 1e-6))).astype(np.float32))

    if variant == "musan_noise" and noise_pool:
        base = np.zeros(n_samples, dtype=np.float32)
        pos = 0
        while pos < n_samples:
            src = rng.choice(noise_pool)
            need = min(src.size, n_samples - pos)
            start = 0 if src.size <= need else rng.randrange(0, src.size - need)
            base[pos : pos + need] = src[start : start + need]
            pos += need
        rms = float(np.sqrt(np.mean(base**2) + 1e-12))
        target_rms = 10.0 ** (rng.uniform(-28.0, -16.0) / 20.0)
        return np.ascontiguousarray((base * (target_rms / max(rms, 1e-6))).astype(np.float32))

    if variant == "dead_clicks":
        # Short damped percussive string clicks with wide silence gaps (no harmonic pitch)
        out = np_rng.normal(0.0, 0.0015, size=n_samples).astype(np.float32)
        cur = rng.randint(2000, 8000)
        while cur < n_samples - 600:
            burst = np_rng.normal(0.0, 0.25, size=480).astype(np.float32)
            env = np.exp(-np.arange(480, dtype=np.float32) / 90.0)
            b, a = signal.butter(2, [400.0 / (TARGET_SR / 2), 2600.0 / (TARGET_SR / 2)], btype="band")
            click = signal.lfilter(b, a, burst * env).astype(np.float32)
            out[cur : cur + 480] += click * rng.uniform(0.3, 0.8)
            cur += rng.randint(4500, 14000)
        return np.ascontiguousarray(out, dtype=np.float32)

    # Low-level room tone / microphone pre-amp floor
    amp = 10.0 ** (rng.uniform(-55.0, -34.0) / 20.0)
    brown = np.cumsum(np_rng.normal(0.0, 1.0, size=n_samples)).astype(np.float32)
    brown -= float(np.mean(brown))
    b_hp, a_hp = signal.butter(2, 55.0 / (TARGET_SR / 2), btype="high")
    room = signal.lfilter(b_hp, a_hp, brown).astype(np.float32)
    rms = float(np.sqrt(np.mean(room**2) + 1e-12))
    return np.ascontiguousarray((room * (amp / max(rms, 1e-6))).astype(np.float32))


def generate_cleanroom_synth_corpus(
    assets_dir: Path,
    solver: Any | None = None,
    resample_fn: Any | None = None,
    noise_pool: list[np.ndarray] | None = None,
    speech_pool: list[np.ndarray] | None = None,
    n_harmonic_clips: int = 456,
    n_no_chord_clips: int = 84,
    seed: int = 42,
    use_fluidsynth_ratio: float = 0.20,
) -> list[dict[str, Any]]:
    """Synthesizes `~4.3-4.5 hours` of calibrated cleanroom clips with exact concert-pitch labels."""
    rng = random.Random(seed)
    noise_pool = noise_pool or []
    speech_pool = speech_pool or []
    sfz_insts = discover_cleanroom_sfzs(assets_dir, resample_fn=resample_fn)
    sf3_candidates = list(assets_dir.rglob("*.sf3"))
    sf3_path = sf3_candidates[0] if sf3_candidates else None
    has_fluidsynth = sf3_path is not None and shutil.which("fluidsynth") is not None

    if not sfz_insts and not has_fluidsynth:
        raise RuntimeError("No cleanroom SFZ instruments or fluidsynth+SF3 available for synthesis")

    tunings_names = [t for t, _ in TUNING_WEIGHTS]
    tunings_probs = [w for _, w in TUNING_WEIGHTS]
    gm_guitar_programs = [24, 25, 26, 27, 29, 30]

    clips: list[dict[str, Any]] = []

    # 1. Harmonic chord progression clips (~30s each -> ~3.80h)
    for idx in range(n_harmonic_clips):
        tuning = rng.choices(tunings_names, weights=tunings_probs, k=1)[0]
        capo = rng.choice([0, 0, 0, 0, 2, 3, 5])
        bpm = rng.uniform(76.0, 146.0)
        n_chords = rng.randint(8, 12)
        chord_specs = _sample_chord_sequence(n_chords, rng)

        lead_gap = rng.uniform(0.6, 1.4)
        tail_gap = rng.uniform(0.6, 1.2)
        cur_t = lead_gap
        intervals: list[tuple[float, float, int, int, int]] = [(0.0, lead_gap, 12, 11, 12)]
        audio_events: list[tuple[float, float, int, int]] = []
        pattern = rng.choices(["strum", "arpeggio", "power_eighth"], weights=[0.56, 0.24, 0.20], k=1)[0]
        dominant_quality = "maj"

        for ch_i, (r_idx, q_name, bass_req) in enumerate(chord_specs):
            dur_ch = rng.uniform(2.0, 3.6)
            t0 = cur_t
            t1 = t0 + dur_ch
            notes, true_bass, _ = sample_voicing_notes(solver, r_idx, q_name, bass_req, tuning, capo, rng)
            q_idx = QUALITIES.index(q_name)
            intervals.append((t0, t1, r_idx, q_idx, true_bass))
            if ch_i == 0:
                dominant_quality = q_name
            c_pat = "power_eighth" if q_name == "5" and rng.random() < 0.7 else pattern
            audio_events.extend(_build_chord_events(notes, t0, t1, c_pat, bpm, rng))
            cur_t = t1
            # Occasional short inter-chord breath/mute N gap (~0.25-0.45s) on 25% of progressions
            if ch_i + 1 < n_chords and rng.random() < 0.14:
                gap = rng.uniform(0.25, 0.45)
                intervals.append((cur_t, cur_t + gap, 12, 11, 12))
                cur_t += gap

        total_dur = cur_t + tail_gap
        intervals.append((cur_t, total_dur, 12, 11, 12))

        use_fs = has_fluidsynth and (not sfz_insts or rng.random() < use_fluidsynth_ratio)
        if use_fs:
            assert sf3_path is not None
            prog = rng.choice(gm_guitar_programs)
            style = "electric" if prog in (26, 27, 29, 30) else "acoustic"
            source_inst = f"MuseScore_General_gm{prog}"
            synth_backend = "fluidsynth"
            tpb = 480
            mid_evs: list[tuple[int, bytes]] = [(0, bytes([0xC0, prog]))]
            for on_s, d_s, note, vel in audio_events:
                tk0 = int(round(on_s * (bpm / 60.0) * tpb))
                tk1 = max(tk0 + 24, int(round((on_s + d_s) * (bpm / 60.0) * tpb)))
                mid_evs.append((tk0, bytes([0x90, note & 0x7F, max(1, min(vel, 127))])))
                mid_evs.append((tk1, bytes([0x80, note & 0x7F, 0])))
            pcm = render_midi_fluidsynth(
                sf3_path, [mid_evs], total_dur, tempo_bpm=bpm, ticks_per_beat=tpb, resample_fn=resample_fn
            )
        else:
            # Prefer electric SFZ more often for power chords
            elec_insts = [x for x in sfz_insts if x.style == "electric"]
            if dominant_quality == "5" and elec_insts and rng.random() < 0.7:
                inst = rng.choice(elec_insts)
            else:
                inst = rng.choice(sfz_insts)
            style = inst.style
            source_inst = inst.name
            synth_backend = "python_sfz_multisample_engine"
            pcm = inst.render_events(audio_events, total_dur, rng)

        n_frames = max(1, (pcm.size - 1) // HOP_SIZE + 1) if pcm.size > 0 else 1
        frame_labels = intervals_to_frame_labels(intervals, n_frames)
        sid = f"synth_cleanroom:harm_{idx:04d}"
        clips.append(
            {
                "source_id": sid,
                "parent_source_id": sid,
                "corpus": "synth_cleanroom",
                "is_no_chord_clip": False,
                "style": style,
                "tuning": tuning,
                "capo": capo,
                "bpm": round(bpm, 2),
                "synth_backend": synth_backend,
                "instrument": source_inst,
                "pcm_22k": pcm,
                "duration_sec": pcm.size / float(TARGET_SR),
                "intervals": intervals,
                "frame_labels": frame_labels,
            }
        )

    # 2. Dedicated explicit `N` (No-Chord) clips (~21.5s each -> ~0.50h)
    n_variants = ["room_tone", "musan_noise", "musan_speech", "percussion_sf3", "dead_clicks"]
    for idx in range(n_no_chord_clips):
        variant = n_variants[idx % len(n_variants)]
        dur_sec = rng.uniform(19.0, 24.0)
        n_samp = int(round(dur_sec * TARGET_SR))
        pcm = _build_explicit_no_chord_pcm(
            n_samp, variant, rng, sf3_path, noise_pool, speech_pool, resample_fn
        )
        n_frames = max(1, (pcm.size - 1) // HOP_SIZE + 1)
        intervals = [(0.0, pcm.size / float(TARGET_SR), 12, 11, 12)]
        frame_labels = intervals_to_frame_labels(intervals, n_frames)
        sid = f"synth_cleanroom:nochord_{idx:04d}"
        clips.append(
            {
                "source_id": sid,
                "parent_source_id": sid,
                "corpus": "synth_cleanroom",
                "is_no_chord_clip": True,
                "style": f"no_chord_{variant}",
                "tuning": "none",
                "capo": 0,
                "bpm": 120.0,
                "synth_backend": "fluidsynth" if variant == "percussion_sf3" else "cleanroom_n_generator",
                "instrument": variant,
                "pcm_22k": pcm,
                "duration_sec": pcm.size / float(TARGET_SR),
                "intervals": intervals,
                "frame_labels": frame_labels,
            }
        )

    return clips
