"""Kaggle CPU Kernel `johndoee32/fretcraft-02a-ingest` (Zona 3 Persistent Shard Ingest).

Runs ONCE on Kaggle CPU (`enable_gpu: false`, `0` GPU hours):
1. Builds `fretcraft_core` PyO3 wheel from mounted `johndoee32/fretcraft-code-bundle` (and saves
   the compiled Linux wheel in `/kaggle/working/wheels/` for instant downstream reuse).
2. Downloads ONLY the 4 cleanroom chord/note corpora (~1,282 clips, ~9.71 hours; NO `EGFxSet`
   per RFC-0003) into `/tmp/raw/`:
   - GuitarSet (`zenodo 3371780`: `annotation.zip` + `audio_mono-mic.zip`)
   - Guitar-TECHS (`zenodo 14963133`: `P1_chords.zip` + `P2_chords.zip` + `P3_music.zip`; blocks `7791968`)
   - EGSet12 (`zenodo 11406378`: 36 `.wav`/`.jams`/`.gp` files)
   - `severyn-k/isolated-guitar-chords` (HF): `snapshot_download(..., ignore_patterns=["Noise/*", "**/Noise/*", "*Noise*", "*noise*"], max_workers=8)`
3. Packs all non-WAV annotation/score files (`*.jams`, `*.gp*`, `*.mid*`, `*.csv`, `*.txt`, `*.md`)
   into `/kaggle/working/annotations.tar.gz`.
4. Resamples all 1,282 clips to `22,050 Hz` mono `f32` via `fretcraft_core.resample_batch` (4 workers),
   computes `pcm_22k_md5`, and writes flat binary shard `/kaggle/working/curated_pcm_f32.bin` +
   `/kaggle/working/curated_index.json` (~3.1 GB total << 20 GB Kaggle limit), then deletes `/tmp/raw/`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ["HF_HUB_DISABLE_XET"] = "1"
import numpy as np  # noqa: E402

SCRATCH_RAW = Path("/tmp/raw")
CODE_WORK = Path("/tmp/code_work")
CARGO_TARGET = Path("/tmp/cargo_target")
OUT_DIR = Path("/kaggle/working")
WHEELS_OUT = OUT_DIR / "wheels"

SUPPORTED_SRS = {22_050, 44_100, 48_000}
ANNOTATION_EXTS = {".jams", ".gp", ".gp3", ".gp4", ".gp5", ".gpx", ".mid", ".midi", ".csv", ".txt", ".md", ".lab"}

ZENODO_CORPORA: dict[str, dict[str, Any]] = {
    "guitarset": {
        "record_id": 3371780,
        "license": "CC BY 4.0",
        "files": [
            {"key": "annotation.zip", "md5": "b39b78e63d3446f2e54ddb7a54df9b10", "subdir": "annotation"},
            {"key": "audio_mono-mic.zip", "md5": "275966d6610ac34999b58426beb119c3", "subdir": "audio_mono-mic"},
        ],
        "excluded_files": [
            "audio_mono-pickup_mix.zip",
            "audio_hex-pickup_original.zip",
            "audio_hex-pickup_debleeded.zip",
        ],
    },
    "guitar_techs": {
        "record_id": 14963133,
        "license": "CC BY 4.0",
        "files": [
            {"key": "P1_chords.zip", "md5": "be9ef8bbdceb1912d565254e607a6d94", "subdir": "P1_chords"},
            {"key": "P2_chords.zip", "md5": "eb6f74dd19162237189281688ad7ad2e", "subdir": "P2_chords"},
            {"key": "P3_music.zip", "md5": "071ba80aecf00f4a31fbd167b3f22198", "subdir": "P3_music"},
        ],
        "excluded_files": [
            "P1_singlenotes.zip",
            "P2_singlenotes.zip",
            "P1_scales.zip",
            "P2_scales.zip",
            "P1_techniques.zip",
            "P2_techniques.zip",
        ],
    },
}


def run(cmd: list[str] | str, env: dict[str, str] | None = None, shell: bool = False) -> None:
    print(f"\n>>> RUN: {cmd}", flush=True)
    proc = subprocess.run(cmd, env=env, shell=shell, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit={proc.returncode}): {cmd}")


def find_code_bundle() -> Path:
    input_root = Path("/kaggle/input")
    matches = list(input_root.rglob("Cargo.toml"))
    workspace_roots = [
        m.parent for m in matches if (m.parent / "crates" / "fretcraft-py" / "Cargo.toml").exists()
    ]
    if not workspace_roots:
        raise FileNotFoundError(f"Could not find fretcraft-code-bundle in {input_root}")
    return workspace_roots[0]


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_verified(url: str, dest: Path, expected_md5: str, max_retries: int = 5) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, max_retries + 1):
        try:
            existing = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": "FretCraft-Ingest/1.2"}
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=180) as resp:
                status = getattr(resp, "status", 200)
                mode = "ab" if status == 206 and existing > 0 else "wb"
                with part.open(mode) as out:
                    while True:
                        buf = resp.read(1024 * 1024)
                        if not buf:
                            break
                        out.write(buf)
            part.replace(dest)
            actual = md5_file(dest)
            if actual != expected_md5:
                dest.unlink(missing_ok=True)
                raise ValueError(f"MD5 mismatch for {dest.name}: {actual} != {expected_md5}")
            return dest.stat().st_size
        except Exception as exc:
            if attempt == max_retries:
                raise RuntimeError(f"Download failed for {url}: {exc}") from exc
            time.sleep(2.0 * attempt)
    raise RuntimeError("unreachable")


def safe_extract_zip(zip_path: Path, target_dir: Path) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    cnt = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.infolist() if not m.is_dir() and "__MACOSX" not in m.filename]
        tops = {Path(m.filename).parts[0] for m in members if Path(m.filename).parts}
        strip_prefix = len(tops) == 1 and next(iter(tops)).lower() == target_dir.name.lower()
        for m in members:
            parts = Path(m.filename).parts
            if strip_prefix and len(parts) > 1:
                parts = parts[1:]
            if any(p in ("..", "") for p in parts):
                continue
            out = target_dir.joinpath(*parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m, "r") as s, out.open("wb") as d:
                shutil.copyfileobj(s, d)
            cnt += 1
    return cnt


def load_wav_mono_f32(path: Path) -> tuple[int, int, np.ndarray]:
    """Returns `(sample_rate, orig_channels, mono_float32)`."""
    with path.open("rb") as fh:
        riff = fh.read(12)
        if len(riff) < 12 or riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
            raise ValueError(f"not RIFF/WAVE: {path}")
        audio_fmt = None
        channels = 0
        sr = 0
        bits = 0
        data_bytes = b""
        while True:
            chdr = fh.read(8)
            if len(chdr) < 8:
                break
            cid, csz = struct.unpack("<4sI", chdr)
            payload = fh.read(csz)
            if csz % 2 == 1:
                fh.read(1)
            if cid == b"fmt ":
                audio_fmt, channels, sr, _br, _ba, bits = struct.unpack("<HHIIHH", payload[:16])
                if audio_fmt == 0xFFFE and len(payload) >= 26:
                    audio_fmt = struct.unpack("<H", payload[24:26])[0]
            elif cid == b"data":
                data_bytes = payload

    if audio_fmt == 3 and bits == 32:
        arr = np.frombuffer(data_bytes, dtype="<f4")
    elif audio_fmt == 1 and bits == 16:
        arr = np.frombuffer(data_bytes, dtype="<i2").astype(np.float32) / 32768.0
    elif audio_fmt == 1 and bits == 32:
        arr = np.frombuffer(data_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
    elif audio_fmt == 1 and bits == 24:
        raw = np.frombuffer(data_bytes, dtype=np.uint8)
        raw = raw[: (len(raw) // 3) * 3].reshape(-1, 3)
        u32 = (
            raw[:, 0].astype(np.uint32)
            | (raw[:, 1].astype(np.uint32) << 8)
            | (raw[:, 2].astype(np.uint32) << 16)
        )
        i32 = np.where(u32 & 0x800000, u32 | 0xFF000000, u32).view(np.int32)
        arr = i32.astype(np.float32) / 8388608.0
    elif audio_fmt == 1 and bits == 8:
        arr = (np.frombuffer(data_bytes, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"unsupported WAV fmt={audio_fmt} bits={bits} in {path}")

    usable = (len(arr) // channels) * channels
    arr = arr[:usable].reshape(-1, channels)
    mono = arr.mean(axis=1).astype(np.float32) if channels > 1 else np.ascontiguousarray(arr[:, 0], dtype=np.float32)
    return int(sr), int(channels), mono


def parse_isolated_chord_from_relpath(rel_path: str) -> str:
    parts = Path(rel_path).parts
    folder = parts[-2] if len(parts) >= 2 else Path(rel_path).stem.split("_")[0]
    if folder.endswith("m") and len(folder) >= 2:
        return f"{folder[:-1]}:min"
    return f"{folder}:maj"


def main() -> None:
    t_job_start = time.monotonic()
    env = os.environ.copy()
    env["HF_HUB_DISABLE_XET"] = "1"
    env["CARGO_TARGET_DIR"] = str(CARGO_TARGET)
    env["PYO3_PYTHON"] = sys.executable

    bundle_dir = find_code_bundle()
    git_commit = (
        (bundle_dir / "git_commit.txt").read_text(encoding="utf-8").strip()
        if (bundle_dir / "git_commit.txt").exists()
        else "unknown"
    )
    print(
        f"FretCraft 02A Ingest starting | bundle={bundle_dir} | commit={git_commit} | "
        f"cpus={os.cpu_count()} | CUDA={env.get('CUDA_VISIBLE_DEVICES', '<none>')}",
        flush=True,
    )

    try:
        # 1. Install minimal Rust + maturin + huggingface_hub and build fretcraft_core wheel
        cargo_bin = Path.home() / ".cargo" / "bin"
        env["PATH"] = f"{cargo_bin}:{env['PATH']}"
        if shutil.which("cargo", path=env["PATH"]) is None:
            run(
                "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable",
                env=env,
                shell=True,
            )
        run([sys.executable, "-m", "pip", "install", "-q", "maturin>=1.7", "huggingface_hub>=0.25"], env=env)

        if CODE_WORK.exists():
            shutil.rmtree(CODE_WORK)
        shutil.copytree(bundle_dir, CODE_WORK)
        WHEELS_OUT.mkdir(parents=True, exist_ok=True)
        run(
            [
                "maturin",
                "build",
                "--release",
                "--manifest-path",
                str(CODE_WORK / "crates" / "fretcraft-py" / "Cargo.toml"),
                "--interpreter",
                sys.executable,
                "--out",
                str(WHEELS_OUT),
            ],
            env=env,
        )
        wheels = sorted(WHEELS_OUT.glob("fretcraft_core-*.whl"))
        assert wheels, "No fretcraft_core wheel produced"
        run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", str(wheels[-1])], env=env)

        import fretcraft_core  # noqa: E402
        from huggingface_hub import snapshot_download  # noqa: E402

        assert fretcraft_core.NUM_CHORD_STATES == 133

        # 2. Download ONLY the 4 cleanroom corpora into /tmp/raw/ (NO EGFxSet per RFC-0003)
        if SCRATCH_RAW.exists():
            shutil.rmtree(SCRATCH_RAW)
        SCRATCH_RAW.mkdir(parents=True, exist_ok=True)

        corpora_audit: dict[str, Any] = {}
        for cname, spec in ZENODO_CORPORA.items():
            rid = int(spec["record_id"])
            assert rid != 7791968, "Blacklisted Zenodo ID 7791968"
            t_c0 = time.monotonic()
            c_dir = SCRATCH_RAW / cname
            c_dir.mkdir(parents=True, exist_ok=True)
            verified_files = []
            for fspec in spec["files"]:
                key = fspec["key"]
                url = f"https://zenodo.org/api/records/{rid}/files/{key}/content"
                zpath = c_dir / key
                print(f"[{cname}] Downloading {key} ...", flush=True)
                sz = download_verified(url, zpath, fspec["md5"])
                n_ext = safe_extract_zip(zpath, c_dir / fspec["subdir"])
                zpath.unlink(missing_ok=True)
                verified_files.append(
                    {"key": key, "md5": fspec["md5"], "archive_bytes": sz, "extracted_files": n_ext}
                )
            corpora_audit[cname] = {
                "record_id": rid,
                "license": spec["license"],
                "files_verified": verified_files,
                "excluded_files": spec["excluded_files"],
                "download_sec": round(time.monotonic() - t_c0, 2),
            }

        # EGSet12 (Zenodo 11406378)
        t_eg0 = time.monotonic()
        eg_dir = SCRATCH_RAW / "egset12"
        eg_dir.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(
            "https://zenodo.org/api/records/11406378", headers={"User-Agent": "FretCraft-Ingest/1.2"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            eg_meta = json.loads(resp.read().decode("utf-8"))
        eg_verified = 0
        eg_excluded = []
        for f in sorted(eg_meta.get("files", []), key=lambda x: x["key"]):
            key = f["key"]
            if not (key.endswith(".wav") or key.endswith(".jams") or key.endswith(".gp")):
                eg_excluded.append(key)
                continue
            exp_md5 = f["checksum"].replace("md5:", "")
            url = f"https://zenodo.org/api/records/11406378/files/{key}/content"
            download_verified(url, eg_dir / key, exp_md5)
            eg_verified += 1
        corpora_audit["egset12"] = {
            "record_id": 11406378,
            "license": "CC BY 4.0",
            "files_verified_count": eg_verified,
            "excluded_files": eg_excluded,
            "download_sec": round(time.monotonic() - t_eg0, 2),
        }

        # HF severyn-k/isolated-guitar-chords via snapshot_download(max_workers=8)
        t_hf0 = time.monotonic()
        iso_dir = SCRATCH_RAW / "isolated_guitar_chords"
        iso_dir.mkdir(parents=True, exist_ok=True)
        print("[isolated_guitar_chords] Running snapshot_download(max_workers=8) excluding Noise/ ...", flush=True)
        for attempt in range(1, 6):
            try:
                snapshot_download(
                    repo_id="severyn-k/isolated-guitar-chords",
                    repo_type="dataset",
                    local_dir=str(iso_dir),
                    ignore_patterns=["Noise/*", "**/Noise/*", "*Noise*", "*noise*"],
                    max_workers=8,
                )
                break
            except Exception as exc:
                if attempt == 5:
                    raise
                print(f"[isolated_guitar_chords] retry {attempt}/5 after: {exc}", flush=True)
                time.sleep(3.0 * attempt)
        hf_dl_sec = round(time.monotonic() - t_hf0, 2)
        print(f"[isolated_guitar_chords] snapshot_download completed in {hf_dl_sec:.2f}s!", flush=True)

        # Remove HF `.cache` metadata inside iso_dir and verify 0 Noise/ files
        shutil.rmtree(iso_dir / ".cache", ignore_errors=True)
        noise_hits = [
            p.relative_to(iso_dir).as_posix()
            for p in iso_dir.rglob("*")
            if p.is_file() and "noise" in p.relative_to(iso_dir).as_posix().lower()
        ]
        if noise_hits:
            raise RuntimeError(f"AMBER FILTER FAILURE: Noise files found: {noise_hits}")
        corpora_audit["isolated_guitar_chords"] = {
            "source": "https://huggingface.co/datasets/severyn-k/isolated-guitar-chords",
            "license": "CC BY 4.0 (Noise/ excluded, no rodriler mirror)",
            "noise_files_present": 0,
            "rodriler_merged": False,
            "download_sec": hf_dl_sec,
        }
        corpora_audit["egfxset_policy"] = {
            "included_in_acr_manifest": False,
            "reason": "RFC-0003: 8,970 clips are 100% single-note monophonic without chord annotations",
        }

        # 3. Pack all non-WAV annotation/score files into /kaggle/working/annotations.tar.gz
        ann_tar_path = OUT_DIR / "annotations.tar.gz"
        ann_count = 0
        with tarfile.open(ann_tar_path, "w:gz") as tf:
            for p in sorted(SCRATCH_RAW.rglob("*")):
                if not p.is_file() or p.suffix.lower() == ".wav":
                    continue
                if p.suffix.lower() in ANNOTATION_EXTS:
                    arcname = p.relative_to(SCRATCH_RAW).as_posix()
                    tf.add(p, arcname=arcname)
                    ann_count += 1
        print(f"Packed {ann_count} annotation/metadata files into {ann_tar_path.name}", flush=True)

        # 4. Collect ordered clip descriptors across the 4 corpora
        clip_specs: list[dict[str, Any]] = []
        gs_pat = re.compile(r"^(\d{2})_([A-Za-z]+\d)-(\d+)-([A-Ga-g#b]+)_(comp|solo)_mic$")
        for w in sorted((SCRATCH_RAW / "guitarset" / "audio_mono-mic").rglob("*.wav")):
            m = gs_pat.match(w.stem)
            if not m:
                raise ValueError(f"Unexpected GuitarSet filename: {w.name}")
            player_id, prog_group, tempo_bpm, key_str, style = m.groups()
            jams_stem = w.stem[: -len("_mic")]
            jams_candidates = list((SCRATCH_RAW / "guitarset" / "annotation").rglob(f"{jams_stem}.jams"))
            if not jams_candidates:
                raise FileNotFoundError(f"Missing JAMS for {jams_stem}")
            clip_specs.append(
                {
                    "source_id": f"guitarset:{jams_stem}",
                    "corpus": "guitarset",
                    "license": "CC BY 4.0",
                    "wav_path": w,
                    "rel_path": w.relative_to(SCRATCH_RAW).as_posix(),
                    "jams_rel_path": jams_candidates[0].relative_to(SCRATCH_RAW).as_posix(),
                    "player_id": player_id,
                    "progression_group": prog_group,
                    "tempo_bpm": int(tempo_bpm),
                    "key": key_str,
                    "style": style,
                }
            )

        for w in sorted((SCRATCH_RAW / "egset12").glob("*.wav")):
            tid = w.stem
            jp = SCRATCH_RAW / "egset12" / f"{tid}.jams"
            gp = SCRATCH_RAW / "egset12" / f"{tid}.gp"
            clip_specs.append(
                {
                    "source_id": f"egset12:{tid}",
                    "corpus": "egset12",
                    "license": "CC BY 4.0",
                    "wav_path": w,
                    "rel_path": w.relative_to(SCRATCH_RAW).as_posix(),
                    "jams_rel_path": jp.relative_to(SCRATCH_RAW).as_posix() if jp.exists() else None,
                    "gp_rel_path": gp.relative_to(SCRATCH_RAW).as_posix() if gp.exists() else None,
                }
            )

        for w in sorted(iso_dir.rglob("*.wav")):
            rel_sub = w.relative_to(iso_dir).as_posix()
            parts = Path(rel_sub).parts
            orig_split = parts[1] if len(parts) >= 2 else "unknown"
            clip_specs.append(
                {
                    "source_id": f"isolated_guitar_chords:{Path(rel_sub).with_suffix('').as_posix()}",
                    "corpus": "isolated_guitar_chords",
                    "license": "CC BY 4.0 (Noise/ excluded)",
                    "wav_path": w,
                    "rel_path": w.relative_to(SCRATCH_RAW).as_posix(),
                    "orig_split": orig_split,
                    "chord_label": parse_isolated_chord_from_relpath(rel_sub),
                }
            )

        gt_dir = SCRATCH_RAW / "guitar_techs"
        for w in sorted(gt_dir.rglob("*.wav")):
            rel_sub = w.relative_to(gt_dir).with_suffix("").as_posix()
            # Locate companion MIDI file if present next to audio or in parallel folder
            companion_mids = list(w.parent.glob(f"{w.stem}*.mid"))
            if not companion_mids and w.parent.parent != gt_dir:
                companion_mids = list(w.parent.parent.rglob(f"*{w.stem}*.mid"))
            clip_specs.append(
                {
                    "source_id": f"guitar_techs:{rel_sub}",
                    "corpus": "guitar_techs",
                    "license": "CC BY 4.0",
                    "wav_path": w,
                    "rel_path": w.relative_to(SCRATCH_RAW).as_posix(),
                    "subset": w.relative_to(gt_dir).parts[0],
                    "midi_rel_path": (
                        companion_mids[0].relative_to(SCRATCH_RAW).as_posix() if companion_mids else None
                    ),
                }
            )

        print(f"Resampling {len(clip_specs)} clips to 22,050 Hz f32 via resample.rs -> curated_pcm_f32.bin ...", flush=True)

        def _process_one(spec: dict[str, Any]) -> tuple[int, int, np.ndarray, str]:
            sr, ch, mono = load_wav_mono_f32(spec["wav_path"])
            if sr not in SUPPORTED_SRS:
                raise ValueError(f"Unsupported sample rate {sr} in {spec['rel_path']}")
            pcm_22k = np.ascontiguousarray(fretcraft_core.resample_batch(sr, mono), dtype="<f4")
            pcm_i16 = np.clip(np.round(pcm_22k * 32767.0), -32768, 32767).astype("<i2")
            md5_hex = hashlib.md5(pcm_i16.tobytes()).hexdigest()
            return sr, ch, pcm_22k, md5_hex

        bin_path = OUT_DIR / "curated_pcm_f32.bin"
        indexed_clips: list[dict[str, Any]] = []
        offset_samples = 0
        batch_sz = 48

        with bin_path.open("wb") as bin_fh, ThreadPoolExecutor(max_workers=4) as pool:
            for start in range(0, len(clip_specs), batch_sz):
                chunk = clip_specs[start : start + batch_sz]
                results = list(pool.map(_process_one, chunk))
                for spec, (sr, ch, pcm_22k, md5_hex) in zip(chunk, results):
                    n_samp = int(pcm_22k.shape[0])
                    bin_fh.write(pcm_22k.tobytes())
                    entry = {k: v for k, v in spec.items() if k != "wav_path"}
                    entry["orig_sample_rate_hz"] = sr
                    entry["orig_channels"] = ch
                    entry["offset_samples"] = offset_samples
                    entry["num_samples_22k"] = n_samp
                    entry["duration_22k_sec"] = round(n_samp / 22050.0, 6)
                    entry["pcm_22k_md5"] = md5_hex
                    indexed_clips.append(entry)
                    offset_samples += n_samp
                print(f"  resampled & sharded {min(start + batch_sz, len(clip_specs))}/{len(clip_specs)} clips", flush=True)

        # Summarize per-corpus counts & durations
        for cname in ("guitarset", "egset12", "isolated_guitar_chords", "guitar_techs"):
            c_clips = [c for c in indexed_clips if c["corpus"] == cname]
            tot_s = sum(c["duration_22k_sec"] for c in c_clips)
            srs: dict[str, int] = {}
            chs: dict[str, int] = {}
            for c in c_clips:
                srs[str(c["orig_sample_rate_hz"])] = srs.get(str(c["orig_sample_rate_hz"]), 0) + 1
                chs[str(c["orig_channels"])] = chs.get(str(c["orig_channels"]), 0) + 1
            corpora_audit[cname].update(
                {
                    "wav_count": len(c_clips),
                    "total_duration_sec": round(tot_s, 3),
                    "total_duration_hours": round(tot_s / 3600.0, 4),
                    "sample_rates": srs,
                    "channels": chs,
                }
            )

        total_dur_sec = sum(c["duration_22k_sec"] for c in indexed_clips)
        curated_index = {
            "schema_version": "1.2.0",
            "stage": "02A_INGEST",
            "git_commit": git_commit,
            "sample_rate_hz": 22050,
            "dtype": "float32_le",
            "resampler_contract": "fretcraft_core.resample_batch(rubato::SincFixedIn, sinc_len=64, 22050Hz)",
            "total_clips": len(indexed_clips),
            "total_samples_22k": offset_samples,
            "total_duration_sec": round(total_dur_sec, 3),
            "total_duration_hours": round(total_dur_sec / 3600.0, 4),
            "hf_snapshot_download_sec": hf_dl_sec,
            "ingest_elapsed_sec": round(time.monotonic() - t_job_start, 2),
            "corpora": corpora_audit,
            "clips": indexed_clips,
        }
        idx_path = OUT_DIR / "curated_index.json"
        idx_path.write_text(json.dumps(curated_index, indent=2) + "\n", encoding="utf-8")

    finally:
        for d in (SCRATCH_RAW, CODE_WORK, CARGO_TARGET):
            shutil.rmtree(d, ignore_errors=True)

    bin_gb = (OUT_DIR / "curated_pcm_f32.bin").stat().st_size / (1024**3)
    ann_mb = (OUT_DIR / "annotations.tar.gz").stat().st_size / (1024**2)
    idx_mb = (OUT_DIR / "curated_index.json").stat().st_size / (1024**2)
    print(
        f"INGEST_02A_COMPLETE | bin={bin_gb:.3f} GiB | annotations={ann_mb:.2f} MiB | "
        f"index={idx_mb:.2f} MiB | elapsed={time.monotonic()-t_job_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
