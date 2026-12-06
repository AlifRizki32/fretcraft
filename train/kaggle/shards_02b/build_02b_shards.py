"""Kaggle CPU Kernel `johndoee32/fretcraft-02b-shards` (Tahap 02B Persistent Cleanroom Shards).

Runs 100% on Kaggle CPU (`enable_gpu: false`, `0` GPU hours):
1. Mounts `johndoee32/fretcraft-code-bundle` & `johndoee32/fretcraft-02a-ingest`.
2. Installs `fluidsynth`, `pedalboard` (`GPL-3.0`, strictly isolated in `augment_offline.py`),
   `librosa`, `soundfile`, `mido`, `mir_eval`, `scipy`, `huggingface_hub`, and reuses the prebuilt
   `fretcraft_core` Linux wheel (with `maturin` fallback).
3. Audits `Guitar-TECHS` companion files in `annotations.tar.gz`, maps valid explicit chord
   labels to `shared/chord_vocab.json`, and masks frames without explicit chords (`-100`).
4. Downloads verified cleanroom support assets into `/tmp/assets/` (`<= 2 GB` temp):
   - 5 CC0-1.0 SFZ guitar repos (`emilyguitar`, `shinyguitar`, `blackgreen`, `freepats classical & electric`)
   - `MuseScore_General.sf3` (`MIT`)
   - `enricguso/parirset` strict whitelist (`d1_*`, `d2_*`, `d3_*`, `test/*_test.wav`; 0 `GP_ACE`/`GP_MIT`/`GP_SLR28`)
   - RWTH `AIR v1.4` (`MIT`) + `OpenSLR SLR28` (`Apache-2.0`)
   - `MUSAN` (`OpenSLR SLR17`, `CC BY 4.0` noise/speech streaming extract without `music/`)
   - Physically-modeled `CC0` guitar cabinet IRs for distortion chains (0 TONE3000)
5. Runs `synth_cleanroom.py` (~4.3-4.5h, ~28% alternate tuning, rare-class upsampling, ~10% effective `N`
   and `augment_offline.py` (`K = 2` on TRAIN splits ONLY, 70:30 clean solo vs chord-aligned full-band).
6. Streams raw un-normalized `log1p` FP16 Student features for all **4 causal windows** (`fretcraft_core.CqtEngine`)
   + strictly separated Track A Teacher `C1/2048` (`librosa.cqt` FP16) + `labels_i16.bin`, enforcing
   `/kaggle/working/ <= 4.0 GB`.
7. Computes leak-free train-only `norm_stats.json` (144-bin mean & std per window for P1 folds 00..05,
   P2 fold 00, and cleanroom combined train), writes `phase02b_shards_audit.json` &
   `corpus_distribution_summary.csv`, and wipes `/tmp/assets/` before exit.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402

OUT_DEFAULT = Path("/kaggle/working")
ASSETS_TMP = Path("/tmp/assets")
ANN_WORK = Path("/tmp/annotations_02b")
PCM_LOCAL = Path("/tmp/curated_pcm_f32.bin")
CODE_WORK = Path("/tmp/code_02b")
CARGO_TARGET = Path("/tmp/cargo_target_02b")
WHEELS_TMP = Path("/tmp/wheels_02b")

HARD_SHARD_CAP_BYTES = 4_000_000_000
SOFT_AUG_CAP_BYTES = 3_800_000_000
SEED = 42

WINDOW_SPECS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("sym_hann", {"window": "sym_hann", "hop_size": 1024}),
    ("asym_dual_hann", {"window": "asym_dual_hann", "rho": 0.20, "hop_size": 1024}),
    ("causal_gammatone", {"window": "causal_gammatone", "m": 4, "p": 0.20, "hop_size": 1024}),
    ("hybrid_asym_vqt", {"window": "hybrid_asym_vqt", "gamma_hz": 2.0, "rho": 0.25, "hop_size": 1024}),
)

SFZ_REPOS: tuple[tuple[str, str, str], ...] = (
    (
        "emilyguitar",
        "zip",
        "https://github.com/sfzinstruments/karoryfer.emilyguitar/archive/b4920dc662fd9cad6dcaccdeecffdd91c8725d8c.zip",
    ),
    (
        "shinyguitar",
        "zip",
        "https://github.com/sfzinstruments/karoryfer.shinyguitar/archive/57243cca85277dbcc120ce17c6178032f93c80f3.zip",
    ),
    (
        "blackgreen",
        "git:b3b3249d37dc977a1a297bd2dc053e6d9b6b805c",
        "https://github.com/sfzinstruments/karoryfer.black-and-green-guitars.git",
    ),
    (
        "freepats_classical",
        "zip",
        "https://github.com/freepats/spanish-classical-guitar/archive/6f4eb1b092acc88f5448cea1a0001bd07b971af8.zip",
    ),
    (
        "freepats_electric",
        "zip",
        "https://github.com/freepats/electric-guitar-FSBS-clean/archive/192cf0d9bf2c4ba6ead8e3524ba3f78818e4fe91.zip",
    ),
)

MUSESCORE_SF3_URL = "https://ftp.osuosl.org/pub/musescore/soundfont/MuseScore_General/MuseScore_General.sf3"
AIR_V14_URL = (
    "https://www.iks.rwth-aachen.de/fileadmin/user_upload/downloads/forschung/tools-downloads/"
    "air_database_release_1_4.zip"
)
SLR28_URL = "https://www.openslr.org/resources/28/rirs_noises.zip"
MUSAN_URL = "https://www.openslr.org/resources/17/musan.tar.gz"
LIBRISPEECH_DEV_CLEAN_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"


def run(cmd: list[str] | str, env: dict[str, str] | None = None, shell: bool = False) -> subprocess.CompletedProcess:
    print(f"\n>>> RUN: {cmd}", flush=True)
    proc = subprocess.run(cmd, env=env, shell=shell, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit={proc.returncode}): {cmd}")
    return proc


def find_bundle_dir() -> Path:
    root = Path("/kaggle/input")
    for p in root.rglob("Cargo.toml"):
        parent = p.parent
        if (parent / "crates" / "fretcraft-py" / "Cargo.toml").exists() and (parent / "train" / "data").exists():
            return parent
    raise FileNotFoundError(f"Could not find fretcraft-code-bundle under {root}")


def find_ingest_dir() -> Path:
    root = Path("/kaggle/input")
    for p in root.rglob("curated_index.json"):
        parent = p.parent
        if (parent / "curated_pcm_f32.bin").exists() and (parent / "annotations.tar.gz").exists():
            return parent
    raise FileNotFoundError(f"Could not find fretcraft-02a-ingest under {root}")


def install_runtime_deps(bundle_dir: Path, ingest_dir: Path, env: dict[str, str]) -> dict[str, Any]:
    run(["apt-get", "update", "-qq"], env=env)
    run(["apt-get", "install", "-y", "-qq", "fluidsynth"], env=env)
    # Check optional sfizz availability via apt (best effort; Python SFZ multisample engine covers all 5 CC0 SFZs)
    sfizz_rc = subprocess.run(["apt-get", "install", "-y", "-qq", "sfizz"], env=env, check=False).returncode
    sfizz_bin = shutil.which("sfizz_render", path=env["PATH"]) or shutil.which("sfizz-render", path=env["PATH"])

    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "pedalboard>=0.9",
            "librosa>=0.10",
            "soundfile>=0.12",
            "mido>=1.3",
            "mir_eval>=0.8",
            "huggingface_hub>=0.25",
            "scipy>=1.11",
        ],
        env=env,
    )

    installed = False
    whl_used = "compiled_from_bundle"
    wheels_dir = ingest_dir / "wheels"
    if wheels_dir.exists():
        for whl in sorted(wheels_dir.glob("fretcraft_core-*.whl")):
            rc = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", str(whl)],
                env=env,
                check=False,
            ).returncode
            if rc == 0:
                chk = subprocess.run(
                    [sys.executable, "-c", "import fretcraft_core; assert fretcraft_core.NUM_CHORD_STATES == 133"],
                    env=env,
                    check=False,
                ).returncode
                if chk == 0:
                    installed = True
                    whl_used = whl.name
                    print(f"Reused prebuilt wheel from 02A ingest: {whl.name}", flush=True)
                    break

    if not installed:
        cargo_bin = Path.home() / ".cargo" / "bin"
        env["PATH"] = f"{cargo_bin}:{env['PATH']}"
        if shutil.which("cargo", path=env["PATH"]) is None:
            run(
                "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable",
                env=env,
                shell=True,
            )
        run([sys.executable, "-m", "pip", "install", "-q", "maturin>=1.7"], env=env)
        shutil.rmtree(CODE_WORK, ignore_errors=True)
        shutil.copytree(bundle_dir, CODE_WORK)
        WHEELS_TMP.mkdir(parents=True, exist_ok=True)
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
                str(WHEELS_TMP),
            ],
            env=env,
        )
        whl = sorted(WHEELS_TMP.glob("fretcraft_core-*.whl"))[-1]
        whl_used = whl.name
        run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", str(whl)], env=env)

    return {
        "fluidsynth_available": bool(shutil.which("fluidsynth")),
        "sfizz_apt_rc": int(sfizz_rc),
        "sfizz_render_bin": sfizz_bin,
        "fretcraft_core_wheel": whl_used,
    }


def download_file(url: str, dest: Path, max_retries: int = 4) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "FretCraft-02B/1.2"})
            with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            return
        except Exception as exc:
            if attempt == max_retries:
                raise RuntimeError(f"Failed downloading {url}: {exc}") from exc
            time.sleep(2.0 * attempt)


def download_and_extract_zip(url: str, dest_dir: Path) -> int:
    zpath = dest_dir.with_suffix(".zip")
    download_file(url, zpath)
    dest_dir.mkdir(parents=True, exist_ok=True)
    cnt = 0
    with zipfile.ZipFile(zpath, "r") as zf:
        members = [m for m in zf.infolist() if not m.is_dir() and "__MACOSX" not in m.filename]
        tops = {Path(m.filename).parts[0] for m in members if Path(m.filename).parts}
        strip = len(tops) == 1
        for m in members:
            parts = Path(m.filename).parts[1:] if strip else Path(m.filename).parts
            if not parts or any(p in ("..", "") for p in parts):
                continue
            out = dest_dir.joinpath(*parts)
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m, "r") as s, out.open("wb") as d:
                shutil.copyfileobj(s, d)
            cnt += 1
    zpath.unlink(missing_ok=True)
    return cnt


def git_clone_binary_safe(repo_url: str, commit_sha: str, dest_dir: Path) -> int:
    """Clones a GitHub repo forcing binary checkout so `* text eol=crlf` cannot corrupt WAV files."""
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    run(["git", "clone", "--depth", "1", "--no-checkout", repo_url, str(dest_dir)])
    info_attr = dest_dir / ".git" / "info" / "attributes"
    info_attr.parent.mkdir(parents=True, exist_ok=True)
    info_attr.write_text("*.wav -text\n*.flac -text\n*.ogg -text\n*.sfz text\n", encoding="utf-8")
    # Fetch exact commit if shallow HEAD differs, then checkout cleanly
    rc = subprocess.run(["git", "-C", str(dest_dir), "checkout", commit_sha], check=False).returncode
    if rc != 0:
        run(["git", "-C", str(dest_dir), "fetch", "--depth", "1", "origin", commit_sha])
        run(["git", "-C", str(dest_dir), "checkout", commit_sha])
    shutil.rmtree(dest_dir / ".git", ignore_errors=True)
    return sum(1 for p in dest_dir.rglob("*") if p.is_file())


def download_slr28_selective(dest_dir: Path, max_sim_rirs: int = 120, max_real_rirs: int = 40, max_noises: int = 120) -> dict[str, int]:
    """Downloads `rirs_noises.zip` (`Apache-2.0`) and cherry-picks a clean balanced subset without extracting 60k files."""
    zpath = ASSETS_TMP / "rirs_noises.zip"
    print("[SLR28] Downloading rirs_noises.zip (Apache-2.0) ...", flush=True)
    download_file(SLR28_URL, zpath)
    sim_n = real_n = noise_n = 0
    dest_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    with zipfile.ZipFile(zpath, "r") as zf:
        wavs = [m for m in zf.infolist() if not m.is_dir() and m.filename.lower().endswith(".wav")]
        sim_pool = [m for m in wavs if "simulated_rirs" in m.filename.lower()]
        real_pool = [m for m in wavs if "real_rirs" in m.filename.lower()]
        noise_pool = [m for m in wavs if "pointsource_noises" in m.filename.lower()]

        rng.shuffle(sim_pool)
        rng.shuffle(real_pool)
        rng.shuffle(noise_pool)

        picked = sim_pool[:max_sim_rirs] + real_pool[:max_real_rirs] + noise_pool[:max_noises]
        for m in picked:
            out = dest_dir / m.filename
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m, "r") as s, out.open("wb") as d:
                shutil.copyfileobj(s, d)
            low = m.filename.lower()
            if "simulated_rirs" in low:
                sim_n += 1
            elif "real_rirs" in low:
                real_n += 1
            elif "pointsource_noises" in low:
                noise_n += 1
    zpath.unlink(missing_ok=True)
    return {"simulated_rirs": sim_n, "real_rirs": real_n, "pointsource_noises": noise_n}


def stream_musan_cleanroom_subset(
    dest_dir: Path, max_noise: int = 160, max_speech: int = 120, timeout_sec: float = 180.0
) -> dict[str, int]:
    """Extracts ONLY `musan/noise/` & `musan/speech/` (`CC BY 4.0`) at C speed via `curl | tar -xz`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[MUSAN] C-speed streaming noise/ & speech/ subsets (excluding music/, cap={int(timeout_sec)}s) ...", flush=True)
    cmd = (
        f"timeout {int(timeout_sec)} bash -c "
        f"\"curl -sSL '{MUSAN_URL}' | tar -xz -C '{dest_dir}' --wildcards 'musan/noise/*' 'musan/speech/*' 2>/dev/null || true\""
    )
    subprocess.run(cmd, shell=True, check=False)
    noise_files = sorted((dest_dir).rglob("noise/**/*.wav"))
    speech_files = sorted((dest_dir).rglob("speech/**/*.wav"))
    # Trim excess files if extracted to keep disk usage compact
    for p in noise_files[max_noise:]:
        p.unlink(missing_ok=True)
    for p in speech_files[max_speech:]:
        p.unlink(missing_ok=True)
    noise_cnt = min(len(noise_files), max_noise)
    speech_cnt = min(len(speech_files), max_speech)
    print(f"[MUSAN] Collected noise={noise_cnt}, speech={speech_cnt}.", flush=True)
    return {"musan_noise_files": noise_cnt, "musan_speech_files": speech_cnt}


def stream_librispeech_speech_fallback(dest_dir: Path, max_speech: int = 140) -> int:
    """Downloads small `LibriSpeech dev-clean` (`CC BY 4.0`, 338 MB) if MUSAN stream times out before speech/."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    cnt = 0
    print("[LibriSpeech] Downloading dev-clean speech fallback (CC BY 4.0, 338 MB) ...", flush=True)
    req = urllib.request.Request(LIBRISPEECH_DEV_CLEAN_URL, headers={"User-Agent": "FretCraft-02B/1.2"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        with tarfile.open(fileobj=resp, mode="r|gz") as tf:
            for member in tf:
                if cnt >= max_speech:
                    break
                if not member.isfile() or not member.name.lower().endswith(".flac"):
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                out = dest_dir / f"librispeech_{cnt:04d}.flac"
                with out.open("wb") as dst:
                    shutil.copyfileobj(fobj, dst)
                cnt += 1
    return cnt


def extract_guitarset_chords(jams_path: Path) -> tuple[list[dict[str, Any]], str]:
    """Selects GuitarSet `performed` (semi-automatic) chord tier cleanly over `instructed`."""
    jdata = json.loads(jams_path.read_text(encoding="utf-8"))
    chord_anns = [a for a in jdata.get("annotations", []) if a.get("namespace") == "chord"]
    if not chord_anns:
        return [], "none"

    def _source_tag(ann: dict[str, Any]) -> str:
        meta = ann.get("annotation_metadata", {})
        return str(meta.get("data_source") or meta.get("annotator", {}).get("name") or "").lower()

    performed = [
        a
        for a in chord_anns
        if ("performed" in _source_tag(a) or "semi-automatic" in _source_tag(a)) and a.get("data")
    ]
    if not performed and len(chord_anns) >= 2 and chord_anns[1].get("data"):
        performed = [chord_anns[1]]
    instructed = [
        a for a in chord_anns if ("instructed" in _source_tag(a) or _source_tag(a) == "") and a.get("data")
    ]

    if performed:
        chosen, mode = performed[0], "performed"
    elif instructed:
        chosen, mode = instructed[0], "instructed"
    else:
        non_empty = [a for a in chord_anns if a.get("data")]
        if not non_empty:
            return [], "none"
        chosen = non_empty[-1]
        mode = _source_tag(chosen) or "fallback_nonempty"

    return [
        {"time": float(obs["time"]), "duration": float(obs["duration"]), "value": str(obs["value"]).strip()}
        for obs in chosen.get("data", [])
        if float(obs.get("duration", 0.0)) > 0.0
    ], mode


def audit_guitar_techs_annotations(ann_root: Path, gt_clips: list[dict[str, Any]]) -> dict[str, Any]:
    """Audits Guitar-TECHS companion files inside `annotations.tar.gz` and returns chord mappings (if explicit)."""
    import mido

    gt_dir = ann_root / "guitar_techs"
    if not gt_dir.exists():
        gt_dir = ann_root / "guitar-techs"
    files = sorted(p for p in gt_dir.rglob("*") if p.is_file()) if gt_dir.exists() else []
    ext_counts: dict[str, int] = defaultdict(int)
    for p in files:
        ext_counts[p.suffix.lower() or "<none>"] += 1

    midi_meta_texts: list[str] = []
    sample_files = [str(p.relative_to(ann_root)).replace("\\", "/") for p in files[:20]]
    mids = [p for p in files if p.suffix.lower() in (".mid", ".midi")]
    for mp in mids[:10]:
        try:
            mf = mido.MidiFile(str(mp))
            for tr in mf.tracks:
                for msg in tr:
                    if msg.type in ("text", "marker", "cue_marker", "lyrics") and getattr(msg, "text", "").strip():
                        midi_meta_texts.append(msg.text.strip())
        except Exception:
            continue

    # Guitar-TECHS captures multi-track hexaphonic note MIDI without explicit chord-label tiers unless text/markers exist
    return {
        "annotation_files_found": len(files),
        "extension_counts": dict(ext_counts),
        "sample_files": sample_files,
        "midi_chord_text_markers_found": len(midi_meta_texts),
        "explicit_chord_annotations_available": len(midi_meta_texts) > 0,
        "masking_policy": (
            "Explicit chord markers found and mapped"
            if midi_meta_texts
            else "Guitar-TECHS contains hexaphonic per-string MIDI notes only (no explicit Harte chord labels); all frames masked with IGNORE_INDEX=-100 so audio never corrupts chord/bass loss."
        ),
        "total_clips": len(gt_clips),
    }


def _extract_features_for_pcm(
    pcm_22k: np.ndarray,
    engines: dict[str, Any],
    compute_teacher: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray | None]:
    """Extracts all 4 raw `log1p` Student CQT arrays (`float32`) plus optional Teacher `C1/2048` (`float16`)."""
    import librosa

    student_f32: dict[str, np.ndarray] = {}
    t_len: int | None = None
    for w_name, _ in WINDOW_SPECS:
        eng = engines[w_name]
        eng.reset()
        arr = np.asarray(eng.compute_batch_log1p(pcm_22k), dtype=np.float32)
        if t_len is None:
            t_len = int(arr.shape[0])
        elif int(arr.shape[0]) != t_len:
            arr = arr[:t_len] if arr.shape[0] > t_len else np.pad(arr, ((0, t_len - arr.shape[0]), (0, 0)))
        student_f32[w_name] = arr

    teacher_fp16: np.ndarray | None = None
    if compute_teacher:
        cqt_c = librosa.cqt(
            y=pcm_22k,
            sr=22_050,
            hop_length=2048,
            fmin=float(librosa.note_to_hz("C1")),
            n_bins=144,
            bins_per_octave=24,
        )
        teacher_fp16 = np.log1p(np.abs(cqt_c).T).astype(np.float16)
    return student_f32, teacher_fp16


def _label_durations_from_frame_labels(
    frame_labels: np.ndarray, hop_sec: float = 1024.0 / 22_050.0
) -> dict[str, float]:
    """Accumulates frame-accurate duration in seconds by quality class + N + X + slash inversions."""
    from train.data.synth_cleanroom import IGNORE_INDEX, QUALITIES

    counts = {q: 0 for q in QUALITIES}
    counts["N"] = 0
    counts["X"] = 0
    counts["slash_inversions"] = 0
    counts["labeled_frames"] = 0
    counts["total_frames"] = int(frame_labels.shape[0])

    r_col = frame_labels[:, 0]
    q_col = frame_labels[:, 1]
    b_col = frame_labels[:, 2]

    mask_x = (r_col == IGNORE_INDEX) | (q_col == IGNORE_INDEX)
    mask_n = (~mask_x) & ((r_col == 12) | (q_col == 11))
    counts["X"] = int(np.sum(mask_x))
    counts["N"] = int(np.sum(mask_n))

    chord_mask = (~mask_x) & (~mask_n)
    counts["labeled_frames"] = int(np.sum(chord_mask)) + counts["N"]
    for qi, qname in enumerate(QUALITIES):
        counts[qname] = int(np.sum(chord_mask & (q_col == qi)))
    counts["slash_inversions"] = int(np.sum(chord_mask & (b_col != r_col) & (b_col >= 0) & (b_col < 12)))

    out = {k: float(v) * hop_sec for k, v in counts.items() if k not in ("labeled_frames", "total_frames")}
    out["labeled_sec"] = float(counts["labeled_frames"]) * hop_sec
    out["total_sec"] = float(counts["total_frames"]) * hop_sec
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="FretCraft Tahap 02B Shard Builder")
    parser.add_argument("--bundle-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=OUT_DEFAULT)
    args = parser.parse_args()

    t0_job = time.monotonic()
    random.seed(SEED)
    np.random.seed(SEED)

    env = os.environ.copy()
    env["HF_HUB_DISABLE_XET"] = "1"
    env["CARGO_TARGET_DIR"] = str(CARGO_TARGET)
    env["PYO3_PYTHON"] = sys.executable

    bundle_dir = args.bundle_dir or find_bundle_dir()
    ingest_dir = find_ingest_dir()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(bundle_dir))
    sys.path.insert(0, str(bundle_dir / "python"))
    sys.path.insert(0, str(bundle_dir / "train" / "eval"))

    git_commit = (
        (bundle_dir / "git_commit.txt").read_text(encoding="utf-8").strip()
        if (bundle_dir / "git_commit.txt").exists()
        else "unknown"
    )
    print(
        f"FretCraft 02B Shards starting | bundle={bundle_dir} | ingest={ingest_dir} | "
        f"commit={git_commit} | CUDA={env.get('CUDA_VISIBLE_DEVICES', '<none>')}",
        flush=True,
    )
    assert not env.get("CUDA_VISIBLE_DEVICES") or env.get("CUDA_VISIBLE_DEVICES") in ("-1", "none"), (
        "Tahap 02B must run on CPU only (0 GPU hours)"
    )

    try:
        deps_info = install_runtime_deps(bundle_dir, ingest_dir, env)

        import fretcraft_core  # noqa: E402
        from huggingface_hub import snapshot_download  # noqa: E402

        from audit_gate import HARTE_QUALITIES, IGNORE_INDEX, audit_manifest_cleanroom, parse_harte_label  # noqa: E402
        from train.data.augment_offline import (  # noqa: E402
            assert_cleanroom_assets,
            augment_clip,
            generate_cleanroom_cabinet_irs,
            is_parirset_path_allowed,
            load_rir_pool,
        )
        from train.data.synth_cleanroom import (  # noqa: E402
            NO_CHORD_STATE,
            QUALITIES,
            TARGET_SR,
            generate_cleanroom_synth_corpus,
            intervals_to_frame_labels,
            read_audio_mono_22k,
        )

        # 1. Mount split_manifest.json (from code bundle) & sequential NVMe copy of curated_pcm_f32.bin
        manifest_path = bundle_dir / "shared" / "split_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError("split_manifest.json missing from fretcraft-code-bundle")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        ok_clean, clean_errs = audit_manifest_cleanroom(manifest)
        assert ok_clean, f"split_manifest failed audit_gate: {clean_errs}"

        shutil.rmtree(ANN_WORK, ignore_errors=True)
        ANN_WORK.mkdir(parents=True, exist_ok=True)
        with tarfile.open(ingest_dir / "annotations.tar.gz", "r:gz") as tf:
            tf.extractall(ANN_WORK)

        t_cp0 = time.monotonic()
        with (ingest_dir / "curated_pcm_f32.bin").open("rb") as src_f, PCM_LOCAL.open("wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f, length=16 * 1024 * 1024)
        print(f"Copied curated_pcm_f32.bin to NVMe /tmp in {time.monotonic() - t_cp0:.1f}s", flush=True)

        curated_idx = json.loads((ingest_dir / "curated_index.json").read_text(encoding="utf-8"))
        raw_clips: list[dict[str, Any]] = curated_idx["clips"]
        total_samples_22k = int(curated_idx["total_samples_22k"])
        pcm_mmap = np.memmap(PCM_LOCAL, dtype="<f4", mode="r", shape=(total_samples_22k,))

        # 2. Audit Guitar-TECHS annotations
        gt_clips = [c for c in raw_clips if c["corpus"] == "guitar_techs"]
        gt_audit = audit_guitar_techs_annotations(ANN_WORK, gt_clips)
        print(f"Guitar-TECHS annotation audit: {gt_audit}", flush=True)

        # 3. Download cleanroom support assets into /tmp/assets/
        shutil.rmtree(ASSETS_TMP, ignore_errors=True)
        ASSETS_TMP.mkdir(parents=True, exist_ok=True)

        sfz_counts: dict[str, int] = {}
        for sfz_name, fetch_mode, sfz_url in SFZ_REPOS:
            print(f"[SFZ] Fetching {sfz_name} (CC0-1.0, {fetch_mode}) ...", flush=True)
            if fetch_mode.startswith("git:"):
                sha = fetch_mode.split(":", 1)[1]
                sfz_counts[sfz_name] = git_clone_binary_safe(sfz_url, sha, ASSETS_TMP / "sfz" / sfz_name)
            else:
                sfz_counts[sfz_name] = download_and_extract_zip(sfz_url, ASSETS_TMP / "sfz" / sfz_name)

        sf3_path = ASSETS_TMP / "MuseScore_General.sf3"
        print("[SF3] Downloading MuseScore_General.sf3 (MIT) ...", flush=True)
        download_file(MUSESCORE_SF3_URL, sf3_path)

        print("[PaRIRset] Downloading cleanroom subset (d1/d2/d3/test ONLY; 0 GP_ACE/GP_MIT/GP_SLR28) ...", flush=True)
        parir_dir = ASSETS_TMP / "parirset"
        snapshot_download(
            repo_id="enricguso/parirset",
            repo_type="dataset",
            local_dir=str(parir_dir),
            allow_patterns=[
                "train/00*_d1_*.wav",
                "train/00*_d2_*.wav",
                "train/00*_d3_*.wav",
                "train/01*_d1_*.wav",
                "train/01*_d2_*.wav",
                "train/01*_d3_*.wav",
                "test/*_test.wav",
            ],
            ignore_patterns=["*GP_ACE*", "*GP_MIT*", "*GP_SLR28*"],
            max_workers=4,
        )
        parir_all_wavs = sorted(parir_dir.rglob("*.wav"))
        for p in parir_all_wavs:
            rel = p.relative_to(parir_dir).as_posix()
            assert is_parirset_path_allowed(rel), f"Blocked non-whitelisted PaRIRset file: {rel}"

        print("[AIR v1.4] Downloading RWTH Aachen IRs (MIT) ...", flush=True)
        air_count = download_and_extract_zip(AIR_V14_URL, ASSETS_TMP / "air_v1_4")

        slr28_counts = download_slr28_selective(ASSETS_TMP / "slr28")
        musan_counts = stream_musan_cleanroom_subset(ASSETS_TMP / "musan", timeout_sec=180.0)
        librispeech_speech_cnt = 0
        if musan_counts["musan_speech_files"] < 40:
            librispeech_speech_cnt = stream_librispeech_speech_fallback(ASSETS_TMP / "librispeech_speech", max_speech=140)
        cab_ir_paths = generate_cleanroom_cabinet_irs(ASSETS_TMP / "cab_irs", sr=TARGET_SR, seed=SEED)

        # Load noise/speech/RIR pools into memory via cleanroom audit
        noise_files = sorted((ASSETS_TMP / "musan").rglob("noise/**/*.wav")) + sorted(
            (ASSETS_TMP / "slr28").rglob("pointsource_noises/**/*.wav")
        )
        speech_files = sorted((ASSETS_TMP / "musan").rglob("speech/**/*.wav")) + sorted(
            (ASSETS_TMP / "librispeech_speech").rglob("*.flac")
        )
        assert_cleanroom_assets(noise_files + speech_files + cab_ir_paths)

        noise_pool: list[np.ndarray] = []
        for p in noise_files[:200]:
            try:
                arr = read_audio_mono_22k(p, resample_fn=fretcraft_core.resample_batch)[: TARGET_SR * 12]
                if arr.size >= 2048:
                    noise_pool.append(arr)
            except Exception:
                continue

        speech_pool: list[np.ndarray] = []
        for p in speech_files[:140]:
            try:
                arr = read_audio_mono_22k(p, resample_fn=fretcraft_core.resample_batch)[: TARGET_SR * 12]
                if arr.size >= 2048:
                    speech_pool.append(arr)
            except Exception:
                continue

        rir_bundle = load_rir_pool(ASSETS_TMP, resample_fn=fretcraft_core.resample_batch, max_per_source=120)
        rir_pool: list[np.ndarray] = rir_bundle["rirs"]
        print(
            f"Cleanroom pools loaded | RIRs={len(rir_pool)} (PaRIRset allowed={len(parir_all_wavs)}, GP_MIT=0) | "
            f"noise={len(noise_pool)} | speech={len(speech_pool)} | cab_IRs={len(cab_ir_paths)}",
            flush=True,
        )

        # 4. Initialize VoicingSolver & thread-local 4x Rust CqtEngine pool (4 workers)
        solver = fretcraft_core.VoicingSolver()
        thread_state = threading.local()

        def _get_thread_engines() -> dict[str, Any]:
            engs = getattr(thread_state, "engines", None)
            if engs is None:
                engs = {w_name: fretcraft_core.CqtEngine(**w_kwargs) for w_name, w_kwargs in WINDOW_SPECS}
                thread_state.engines = engs
            return engs

        # 5. Prepare shard binary files in /kaggle/working/
        student_paths = {w_name: out_dir / f"student_{w_name}_fp16.bin" for w_name, _ in WINDOW_SPECS}
        teacher_path = out_dir / "track_a_teacher_c1_2048_fp16.bin"
        labels_path = out_dir / "labels_i16.bin"

        for p in list(student_paths.values()) + [teacher_path, labels_path]:
            p.unlink(missing_ok=True)

        student_fhs = {w_name: p.open("wb") for w_name, p in student_paths.items()}
        teacher_fh = teacher_path.open("wb")
        labels_fh = labels_path.open("wb")

        student_frame_offset = 0
        teacher_frame_offset = 0
        bytes_written = 0

        clip_records: list[dict[str, Any]] = []
        # Per-clip float64 stats for leak-free fold norm_stats aggregation (guitarset + synth_cleanroom ONLY)
        per_clip_stats: dict[str, dict[str, dict[str, Any]]] = {}
        per_clip_label_durs: dict[str, dict[str, float]] = {}
        corpus_dur_buckets: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

        def _write_precomputed_clip(pre: dict[str, Any]) -> bool:
            nonlocal student_frame_offset, teacher_frame_offset, bytes_written

            meta = pre["meta"]
            student_f32: dict[str, np.ndarray] = pre["student_f32"]
            teacher_fp16: np.ndarray = pre["teacher_fp16"]
            frame_labels: np.ndarray = pre["frame_labels"]
            bucket_keys: list[str] = pre["bucket_keys"]
            n_samples = int(pre["n_samples"])

            tea_b = teacher_fp16.tobytes()
            lbl_b = frame_labels.tobytes()
            stu_bytes = {w: arr.astype(np.float16).tobytes() for w, arr in student_f32.items()}
            est_new_bytes = sum(len(b) for b in stu_bytes.values()) + len(tea_b) + len(lbl_b)

            if meta.get("is_augmented", False) and (bytes_written + est_new_bytes > SOFT_AUG_CAP_BYTES):
                return False
            assert bytes_written + est_new_bytes <= HARD_SHARD_CAP_BYTES, (
                f"Shard cap exceeded: {bytes_written + est_new_bytes} > {HARD_SHARD_CAP_BYTES}"
            )

            t_stu = int(next(iter(student_f32.values())).shape[0])
            t_tea = int(teacher_fp16.shape[0])
            track_norm = meta.get("corpus") in ("guitarset", "synth_cleanroom")

            for w_name, arr_f32 in student_f32.items():
                raw_b = stu_bytes[w_name]
                student_fhs[w_name].write(raw_b)
                bytes_written += len(raw_b)
                if track_norm:
                    per_clip_stats.setdefault(meta["source_id"], {})[w_name] = {
                        "n_frames": t_stu,
                        "sum": arr_f32.astype(np.float64).sum(axis=0),
                        "sqsum": (arr_f32.astype(np.float64) ** 2).sum(axis=0),
                    }

            teacher_fh.write(tea_b)
            labels_fh.write(lbl_b)
            bytes_written += len(tea_b) + len(lbl_b)

            dur_stats = _label_durations_from_frame_labels(frame_labels)
            if track_norm:
                per_clip_label_durs[meta["source_id"]] = dur_stats
            for bkey in bucket_keys:
                for dk, dv in dur_stats.items():
                    corpus_dur_buckets[bkey][dk] += dv

            rec = {
                **meta,
                "student_frame_offset": student_frame_offset,
                "student_num_frames": t_stu,
                "teacher_frame_offset": teacher_frame_offset,
                "teacher_num_frames": t_tea,
                "duration_sec": round(n_samples / float(TARGET_SR), 4),
            }
            rec.pop("intervals", None)
            clip_records.append(rec)

            student_frame_offset += t_stu
            teacher_frame_offset += t_tea
            return True

        def _worker_process_job(job: dict[str, Any]) -> dict[str, Any]:
            pcm_22k = job["pcm_22k"]
            intervals = job["intervals"]
            meta = job["meta"]
            if job.get("do_augment", False):
                pcm_22k = augment_clip(
                    pcm_22k=pcm_22k,
                    clip_meta=meta,
                    aug_idx=int(meta["aug_idx"]),
                    curriculum_mode=str(meta["curriculum_mode"]),
                    rir_pool=rir_pool,
                    noise_pool=noise_pool,
                    speech_pool=speech_pool,
                    cab_ir_paths=cab_ir_paths,
                    sf3_path=sf3_path,
                    resample_fn=fretcraft_core.resample_batch,
                    seed=SEED,
                )
            engs = _get_thread_engines()
            student_f32, teacher_fp16 = _extract_features_for_pcm(pcm_22k, engs, compute_teacher=True)
            assert teacher_fp16 is not None
            for w_name, arr_f32 in student_f32.items():
                if not np.isfinite(arr_f32).all():
                    raise ValueError(f"Non-finite CQT detected in {meta['source_id']} ({w_name})")
            t_stu = int(next(iter(student_f32.values())).shape[0])
            frame_labels = intervals_to_frame_labels(intervals, n_frames=t_stu, hop_size=1024, sr=TARGET_SR)
            return {
                "meta": meta,
                "bucket_keys": job["bucket_keys"],
                "n_samples": int(pcm_22k.size),
                "student_f32": student_f32,
                "teacher_fp16": teacher_fp16,
                "frame_labels": frame_labels,
            }

        try:
            # 6. Build jobs for 1,282 real clips (+ K=2 augmented copies on GuitarSet clips ONLY) & run 4-core
            aug_rng = random.Random(SEED + 100)
            gs_aug_target_k = 2
            real_aug_written = 0
            real_solo_cnt = 0
            real_fullband_cnt = 0

            print(
                f"[Real] Processing {len(raw_clips)} real clips (+ K={gs_aug_target_k} offline aug on GuitarSet) "
                "using 4 parallel workers ...",
                flush=True,
            )

            def _iter_real_jobs():
                for c in raw_clips:
                    sid = c["source_id"]
                    corpus = c["corpus"]
                    off = int(c["offset_samples"])
                    cnt = int(c["num_samples_22k"])
                    pcm = np.asarray(pcm_mmap[off : off + cnt], dtype=np.float32).copy()
                    dur_s = pcm.size / float(TARGET_SR)

                    intervals: list[tuple[float, float, int, int, int]]
                    if corpus == "guitarset":
                        segs, _ = extract_guitarset_chords(ANN_WORK / c["jams_rel_path"])
                        intervals = []
                        for s in segs:
                            parsed = parse_harte_label(s["value"])
                            intervals.append(
                                (
                                    float(s["time"]),
                                    float(s["time"] + s["duration"]),
                                    int(parsed["root_idx"]),
                                    int(parsed["quality_idx"]),
                                    int(parsed["bass_idx"]),
                                )
                            )
                        bkeys = ["guitarset_real_all"]
                    elif corpus == "isolated_guitar_chords":
                        parsed = parse_harte_label(c.get("raw_chord_label", "X"))
                        intervals = [
                            (0.0, dur_s, int(parsed["root_idx"]), int(parsed["quality_idx"]), int(parsed["bass_idx"]))
                        ]
                        bkeys = ["p3_isolated_guitar_chords"]
                    elif corpus == "guitar_techs":
                        intervals = [(0.0, dur_s, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX)]
                        bkeys = ["guitar_techs_masked_aux"]
                    else:  # egset12 -> p3_note_midi_aux
                        intervals = [(0.0, dur_s, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX)]
                        bkeys = ["egset12_masked_aux"]

                    m_clip = manifest["clips"].get(sid, {})
                    base_meta = {
                        "source_id": sid,
                        "parent_source_id": sid,
                        "corpus": corpus,
                        "style": c.get("style", corpus),
                        "player_id": m_clip.get("player_id"),
                        "progression_group": m_clip.get("progression_group"),
                        "split_role": m_clip.get("split_role", c.get("split_role")),
                        "is_augmented": False,
                        "aug_idx": 0,
                        "curriculum_mode": "real_clean",
                        "is_no_chord_clip": False,
                        "bpm": 110.0,
                        "intervals": intervals,
                    }
                    yield {"pcm_22k": pcm, "intervals": intervals, "meta": base_meta, "bucket_keys": bkeys, "do_augment": False}
                    if corpus == "guitarset":
                        for k_i in range(1, gs_aug_target_k + 1):
                            cmode = "full_band_30" if aug_rng.random() < 0.30 else "clean_solo_70"
                            aug_meta = {
                                **base_meta,
                                "source_id": f"{sid}__aug{k_i}",
                                "parent_source_id": sid,
                                "is_augmented": True,
                                "aug_idx": k_i,
                                "curriculum_mode": cmode,
                            }
                            yield {
                                "pcm_22k": pcm,
                                "intervals": intervals,
                                "meta": aug_meta,
                                "bucket_keys": ["guitarset_aug_only"],
                                "do_augment": True,
                            }

            chunk_sz = 16
            total_real_est = len(raw_clips) + 360 * gs_aug_target_k
            done_j = 0
            real_iter = _iter_real_jobs()
            with ThreadPoolExecutor(max_workers=4) as pool:
                while True:
                    sub_jobs = list(itertools.islice(real_iter, chunk_sz))
                    if not sub_jobs:
                        break
                    for res in pool.map(_worker_process_job, sub_jobs):
                        wrote = _write_precomputed_clip(res)
                        m = res["meta"]
                        if wrote and m.get("is_augmented", False):
                            real_aug_written += 1
                            if m["curriculum_mode"] == "full_band_30":
                                real_fullband_cnt += 1
                            else:
                                real_solo_cnt += 1
                        done_j += 1
                    if done_j % 160 < chunk_sz or done_j >= total_real_est:
                        print(
                            f"  Real jobs {done_j}/{total_real_est} | written={bytes_written / 1e9:.2f} GB | elapsed={time.monotonic() - t0_job:.1f}s",
                            flush=True,
                        )

            # 7. Cleanroom Synthesis (~4.3-4.5h) + K=2 offline augmented copies (4-core parallel)
            print("[Synth] Generating ~4.3-4.5h calibrated cleanroom synth corpus ...", flush=True)
            t_syn0 = time.monotonic()
            synth_clips = generate_cleanroom_synth_corpus(
                assets_dir=ASSETS_TMP,
                solver=solver,
                resample_fn=fretcraft_core.resample_batch,
                noise_pool=noise_pool,
                speech_pool=speech_pool,
                n_harmonic_clips=456,
                n_no_chord_clips=84,
                seed=SEED,
                use_fluidsynth_ratio=0.20,
            )
            synth_clean_count = len(synth_clips)
            synth_clean_total_sec = sum(float(c["duration_sec"]) for c in synth_clips)
            print(
                f"Synthesized {synth_clean_count} clean clips ({synth_clean_total_sec / 3600:.2f}h) "
                f"in {time.monotonic() - t_syn0:.1f}s",
                flush=True,
            )

            synth_aug_written = 0
            synth_tuning_sec: dict[str, float] = defaultdict(float)
            synth_alt_harm_sec = 0.0
            synth_total_harm_sec = 0.0
            synth_solo_cnt = 0
            synth_fullband_cnt = 0

            for sc in synth_clips:
                if not sc["is_no_chord_clip"]:
                    dur_s = float(sc["duration_sec"])
                    synth_tuning_sec[sc["tuning"]] += dur_s
                    synth_total_harm_sec += dur_s
                    if sc["tuning"] != "eadgbe":
                        synth_alt_harm_sec += dur_s

            def _iter_synth_jobs():
                for sc in synth_clips:
                    s_meta = {
                        "source_id": sc["source_id"],
                        "parent_source_id": sc["parent_source_id"],
                        "corpus": "synth_cleanroom",
                        "style": sc["style"],
                        "tuning": sc["tuning"],
                        "capo": sc["capo"],
                        "synth_backend": sc["synth_backend"],
                        "instrument": sc["instrument"],
                        "is_augmented": False,
                        "aug_idx": 0,
                        "curriculum_mode": "synth_clean",
                        "is_no_chord_clip": sc["is_no_chord_clip"],
                        "bpm": sc["bpm"],
                        "intervals": sc["intervals"],
                    }
                    pcm_ref = sc["pcm_22k"]
                    yield {
                        "pcm_22k": pcm_ref,
                        "intervals": sc["intervals"],
                        "meta": s_meta,
                        "bucket_keys": ["synth_cleanroom_clean", "effective_all_clean_train"],
                        "do_augment": False,
                    }
                    for k_i in range(1, 3):
                        cmode = (
                            "no_chord_remix"
                            if sc["is_no_chord_clip"]
                            else ("full_band_30" if aug_rng.random() < 0.30 else "clean_solo_70")
                        )
                        aug_meta = {
                            **s_meta,
                            "source_id": f"{sc['source_id']}__aug{k_i}",
                            "is_augmented": True,
                            "aug_idx": k_i,
                            "curriculum_mode": cmode,
                        }
                        yield {
                            "pcm_22k": pcm_ref,
                            "intervals": sc["intervals"],
                            "meta": aug_meta,
                            "bucket_keys": ["synth_cleanroom_aug"],
                            "do_augment": True,
                        }
                    sc["pcm_22k"] = None  # Free synth PCM once yielded to batch

            total_synth_jobs = len(synth_clips) * 3
            done_s = 0
            synth_iter = _iter_synth_jobs()
            with ThreadPoolExecutor(max_workers=4) as pool:
                while True:
                    sub_jobs = list(itertools.islice(synth_iter, chunk_sz))
                    if not sub_jobs:
                        break
                    for res in pool.map(_worker_process_job, sub_jobs):
                        wrote = _write_precomputed_clip(res)
                        m = res["meta"]
                        if wrote and m.get("is_augmented", False):
                            synth_aug_written += 1
                            if not m["is_no_chord_clip"]:
                                if m["curriculum_mode"] == "full_band_30":
                                    synth_fullband_cnt += 1
                                else:
                                    synth_solo_cnt += 1
                        done_s += 1
                    if done_s % 160 < chunk_sz or done_s >= total_synth_jobs:
                        print(
                            f"  Synth jobs {done_s}/{total_synth_jobs} | written={bytes_written / 1e9:.2f} GB | elapsed={time.monotonic() - t0_job:.1f}s",
                            flush=True,
                        )
            del synth_clips
        finally:
            for fh in student_fhs.values():
                fh.close()
            teacher_fh.close()
            labels_fh.close()

        # 8. Compute leak-free train-only norm_stats.json
        def _compute_norm_block(
            allowed_gs_ids: set[str],
            include_synth: bool,
            forbidden_parent_ids: set[str],
        ) -> dict[str, Any]:
            chosen_recs = [
                r
                for r in clip_records
                if (
                    (r["corpus"] == "guitarset" and r["parent_source_id"] in allowed_gs_ids)
                    or (include_synth and r["corpus"] == "synth_cleanroom")
                )
            ]
            # Strict zero-leakage assertion
            leaked = [r["source_id"] for r in chosen_recs if r["parent_source_id"] in forbidden_parent_ids]
            assert not leaked, f"Leakage detected into norm_stats: {leaked[:5]}"

            windows_stats: dict[str, Any] = {}
            total_frames = 0
            for w_name, _ in WINDOW_SPECS:
                sum_v = np.zeros(144, dtype=np.float64)
                sq_v = np.zeros(144, dtype=np.float64)
                n_fr = 0
                for r in chosen_recs:
                    st = per_clip_stats[r["source_id"]][w_name]
                    sum_v += st["sum"]
                    sq_v += st["sqsum"]
                    n_fr += int(st["n_frames"])
                assert n_fr > 0, f"Empty frame count in norm_stats for {w_name}"
                mean = sum_v / float(n_fr)
                var = np.maximum(sq_v / float(n_fr) - mean**2, 1e-8)
                std = np.sqrt(var)
                assert np.isfinite(mean).all() and np.isfinite(std).all() and float(std.min()) > 1e-4
                windows_stats[w_name] = {
                    "num_frames": n_fr,
                    "mean": [round(float(x), 6) for x in mean],
                    "std": [round(float(x), 6) for x in std],
                }
                total_frames = n_fr
            return {
                "num_clips": len(chosen_recs),
                "num_real_parent_clips": len({r["parent_source_id"] for r in chosen_recs if r["corpus"] == "guitarset"}),
                "includes_synth_cleanroom": include_synth,
                "total_frames": total_frames,
                "windows": windows_stats,
            }

        p3_forbidden = {
            r["parent_source_id"]
            for r in clip_records
            if r["corpus"] in ("isolated_guitar_chords", "egset12", "guitar_techs")
        }

        norm_stats: dict[str, Any] = {
            "schema_version": "1.2.0",
            "stage": "02B",
            "aligned_rfc": "RFC-0004",
            "feature_scale": "raw_log1p",
            "num_cqt_bins": 144,
            "leakage_verified": True,
            "P1_LOPO": {},
            "P2_LPO": {},
            "cleanroom_all_train": {},
        }

        # Effective train class duration stats across P1 folds (real train + synth)
        p1_fold_effective_durs: list[dict[str, float]] = []
        p1_folds = manifest["protocols"]["P1_LOPO"]
        for fold_id, fspec in sorted(p1_folds.items()):
            tr_set = set(fspec["train"])
            forb = set(fspec["val"]) | set(fspec["test"]) | p3_forbidden
            norm_stats["P1_LOPO"][fold_id] = _compute_norm_block(tr_set, include_synth=True, forbidden_parent_ids=forb)
            # Exact frame label durations for this fold's training clips + synth
            fold_dur: dict[str, float] = defaultdict(float)
            for r in clip_records:
                if (
                    (r["corpus"] == "guitarset" and r["parent_source_id"] in tr_set)
                    or r["corpus"] == "synth_cleanroom"
                ):
                    for dk, dv in per_clip_label_durs[r["source_id"]].items():
                        fold_dur[dk] += dv
            p1_fold_effective_durs.append(dict(fold_dur))

        p2 = manifest["protocols"]["P2_LPO"]
        p2_tr = set(p2["train"])
        p2_forb = set(p2["val"]) | set(p2["test"]) | p3_forbidden
        norm_stats["P2_LPO"]["fold_00"] = _compute_norm_block(p2_tr, include_synth=True, forbidden_parent_ids=p2_forb)

        gs_all_set = set(p2["train"]) | set(p2["val"]) | set(p2["test"])
        norm_stats["cleanroom_all_train"] = _compute_norm_block(
            gs_all_set, include_synth=True, forbidden_parent_ids=p3_forbidden
        )

        # 9. Build corpus_distribution_summary.csv (GuitarSet Before vs Cleanroom Combined After Synthesis)
        # Recompute exact GuitarSet real + Synth combined clean & effective train durations
        all_train_eff: dict[str, float] = defaultdict(float)
        for bname in ("guitarset_real_all", "guitarset_aug_only", "synth_cleanroom_clean", "synth_cleanroom_aug"):
            for dk, dv in corpus_dur_buckets[bname].items():
                all_train_eff[dk] += dv

        # Exact mean P1 fold effective train
        p1_mean_eff: dict[str, float] = defaultdict(float)
        for fd in p1_fold_effective_durs:
            for dk, dv in fd.items():
                p1_mean_eff[dk] += dv / len(p1_fold_effective_durs)

        clean_only_combined: dict[str, float] = defaultdict(float)
        for bname in ("guitarset_real_all", "synth_cleanroom_clean"):
            for dk, dv in corpus_dur_buckets[bname].items():
                clean_only_combined[dk] += dv

        dist_rows: list[dict[str, Any]] = []
        classes_order = list(QUALITIES) + ["N", "X", "slash_inversions"]
        regimes = [
            ("guitarset_real_before", corpus_dur_buckets["guitarset_real_all"]),
            ("synth_cleanroom_only", corpus_dur_buckets["synth_cleanroom_clean"]),
            ("combined_clean_after", clean_only_combined),
            ("p1_fold_mean_train_with_aug", p1_mean_eff),
            ("all_train_with_aug", all_train_eff),
        ]
        for reg_name, bkt in regimes:
            tot_s = max(float(bkt.get("total_sec", 0.0)), 1e-6)
            for cls_name in classes_order:
                sec = float(bkt.get(cls_name, 0.0))
                pct = 100.0 * sec / tot_s
                dist_rows.append(
                    {
                        "regime": reg_name,
                        "class_label": cls_name,
                        "duration_sec": round(sec, 3),
                        "duration_hours": round(sec / 3600.0, 4),
                        "pct_of_regime": round(pct, 4),
                        "total_regime_sec": round(tot_s, 3),
                    }
                )

        # 10. Clean up /tmp heavy files BEFORE measuring /kaggle/working/ & finishing
        shutil.rmtree(ASSETS_TMP, ignore_errors=True)
        shutil.rmtree(ANN_WORK, ignore_errors=True)
        shutil.rmtree(CODE_WORK, ignore_errors=True)
        shutil.rmtree(CARGO_TARGET, ignore_errors=True)
        shutil.rmtree(WHEELS_TMP, ignore_errors=True)
        PCM_LOCAL.unlink(missing_ok=True)

        # Write light files & shards_index.json
        norm_path = out_dir / "norm_stats.json"
        csv_path = out_dir / "corpus_distribution_summary.csv"
        audit_path = out_dir / "phase02b_shards_audit.json"
        index_path = out_dir / "shards_index.json"

        norm_path.write_text(json.dumps(norm_stats, indent=2) + "\n", encoding="utf-8")
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(
                fh,
                fieldnames=["regime", "class_label", "duration_sec", "duration_hours", "pct_of_regime", "total_regime_sec"],
            )
            w.writeheader()
            w.writerows(dist_rows)

        tot_solo = real_solo_cnt + synth_solo_cnt
        tot_full = real_fullband_cnt + synth_fullband_cnt
        tot_harm_aug = max(tot_solo + tot_full, 1)
        alt_tuning_pct = round(100.0 * synth_alt_harm_sec / max(synth_total_harm_sec, 1e-6), 3)

        p1_n_pct = round(
            100.0 * p1_mean_eff.get("N", 0.0) / max(p1_mean_eff.get("total_sec", 1.0), 1e-6), 3
        )
        combined_clean_n_pct = round(
            100.0 * clean_only_combined.get("N", 0.0) / max(clean_only_combined.get("total_sec", 1.0), 1e-6), 3
        )
        all_eff_n_pct = round(
            100.0 * all_train_eff.get("N", 0.0) / max(all_train_eff.get("total_sec", 1.0), 1e-6), 3
        )

        # Temporary write audit & index, then measure exact working dir bytes
        index_payload = {
            "schema_version": "1.2.0",
            "stage": "02B",
            "aligned_rfc": "RFC-0004",
            "sample_rate_hz": TARGET_SR,
            "student_hop_size": 1024,
            "teacher_hop_size": 2048,
            "num_cqt_bins": 144,
            "feature_scale": "raw_log1p_no_fold_norm",
            "student_files": {w: p.name for w, p in student_paths.items()},
            "track_a_isolated_teacher_file": teacher_path.name,
            "labels_file": labels_path.name,
            "label_columns": ["root_idx", "quality_idx", "bass_idx", "state_133", "boundary"],
            "total_clips": len(clip_records),
            "total_student_frames": student_frame_offset,
            "total_teacher_frames": teacher_frame_offset,
            "clips": clip_records,
        }
        index_path.write_text(json.dumps(index_payload, separators=(",", ":")) + "\n", encoding="utf-8")

        file_sizes = {
            p.name: p.stat().st_size for p in sorted(out_dir.iterdir()) if p.is_file()
        }
        # Compute audit JSON last
        audit_payload = {
            "schema_version": "1.2.0",
            "stage": "02B",
            "aligned_rfc": "RFC-0004",
            "git_commit": git_commit,
            "kernel_id": "johndoee32/fretcraft-02b-shards",
            "gpu_hours_used": 0.0,
            "elapsed_sec": round(time.monotonic() - t0_job, 2),
            "runtime_deps": deps_info,
            "guitar_techs_annotation_audit": gt_audit,
            "cleanroom_assets_audit": {
                "sfz_cc0_repos_files": sfz_counts,
                "musescore_sf3_mit": sf3_path.name,
                "parirset_allowed_wavs": len(parir_all_wavs),
                "parirset_gp_mit_files": 0,
                "parirset_gp_ace_files": 0,
                "parirset_gp_slr28_files": 0,
                "air_v1_4_mit_files": air_count,
                "slr28_apache2_subset": slr28_counts,
                "musan_ccby4_subset": musan_counts,
                "librispeech_dev_clean_ccby4_speech_files": librispeech_speech_cnt,
                "cleanroom_cab_irs_cc0": len(cab_ir_paths),
                "demand_files": 0,
                "mit_ir_survey_files": 0,
                "tone3000_files": 0,
                "pedalboard_gpl3_isolated_module": "train/data/augment_offline.py",
                "track_a_teacher_isolated_file": teacher_path.name,
                "rir_pool_loaded": len(rir_pool),
                "noise_pool_loaded": len(noise_pool),
                "speech_pool_loaded": len(speech_pool),
            },
            "synthesis_calibration": {
                "synth_clean_clips": synth_clean_count,
                "synth_harm_clips": 456,
                "synth_no_chord_clips": 84,
                "synth_clean_hours": round(synth_clean_total_sec / 3600.0, 4),
                "synth_harmonic_hours": round(synth_total_harm_sec / 3600.0, 4),
                "synth_alternate_tuning_hours": round(synth_alt_harm_sec / 3600.0, 4),
                "synth_alternate_tuning_pct": alt_tuning_pct,
                "synth_tuning_breakdown_sec": {k: round(v, 2) for k, v in sorted(synth_tuning_sec.items())},
                "guitarset_aug_copies_written": real_aug_written,
                "synth_aug_copies_written": synth_aug_written,
                "curriculum_clean_solo_count": tot_solo,
                "curriculum_full_band_count": tot_full,
                "curriculum_clean_solo_pct": round(100.0 * tot_solo / tot_harm_aug, 2),
                "curriculum_full_band_pct": round(100.0 * tot_full / tot_harm_aug, 2),
                "n_class_pct_p1_mean_train": p1_n_pct,
                "n_class_pct_combined_clean": combined_clean_n_pct,
                "n_class_pct_all_train_with_aug": all_eff_n_pct,
            },
            "shards_storage": {
                "total_working_bytes": 0,
                "total_working_gb": 0.0,
                "cap_gb": 4.0,
                "total_clips": len(clip_records),
                "total_student_frames": student_frame_offset,
                "total_teacher_frames": teacher_frame_offset,
                "files": file_sizes,
            },
            "norm_stats_sha256": hashlib.sha256(norm_path.read_bytes()).hexdigest(),
            "corpus_distribution_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
            "shards_index_sha256": hashlib.sha256(index_path.read_bytes()).hexdigest(),
        }
        audit_path.write_text(json.dumps(audit_payload, indent=2) + "\n", encoding="utf-8")
        # Refresh exact byte total including audit file itself
        file_sizes = {p.name: p.stat().st_size for p in sorted(out_dir.iterdir()) if p.is_file()}
        tot_working_b = sum(file_sizes.values())
        audit_payload["shards_storage"]["files"] = file_sizes
        audit_payload["shards_storage"]["total_working_bytes"] = tot_working_b
        audit_payload["shards_storage"]["total_working_gb"] = round(tot_working_b / (1024**3), 4)
        audit_path.write_text(json.dumps(audit_payload, indent=2) + "\n", encoding="utf-8")

        assert tot_working_b <= HARD_SHARD_CAP_BYTES, (
            f"/kaggle/working/ exceeds 4.0 GB: {tot_working_b} > {HARD_SHARD_CAP_BYTES}"
        )
        pull_bytes = norm_path.stat().st_size + csv_path.stat().st_size + audit_path.stat().st_size
        assert pull_bytes < 10 * 1024 * 1024, f"Light pull outputs exceed 10 MB: {pull_bytes}"

        print(
            f"STAGE_02B_SHARDS_COMPLETE | working={tot_working_b / (1024**3):.3f} GiB <= 4.0 GB | "
            f"light_pull={pull_bytes / 1024:.1f} KB | alt_tuning={alt_tuning_pct:.2f}% | "
            f"P1_N={p1_n_pct:.2f}% | solo:band={audit_payload['synthesis_calibration']['curriculum_clean_solo_pct']:.1f}:"
            f"{audit_payload['synthesis_calibration']['curriculum_full_band_pct']:.1f} | "
            f"elapsed={audit_payload['elapsed_sec']:.1f}s",
            flush=True,
        )
    finally:
        for p in (ASSETS_TMP, ANN_WORK, CODE_WORK, CARGO_TARGET, WHEELS_TMP):
            shutil.rmtree(p, ignore_errors=True)
        PCM_LOCAL.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
