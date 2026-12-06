"""Stage `02A_ANALYZE` executed inside `johndoee32/fretcraft-cpu-runner` (RFC-0003).

Mounts `johndoee32/fretcraft-02a-ingest` (`curated_pcm_f32.bin`, `curated_index.json`,
`annotations.tar.gz`) directly from `/kaggle/input` with ZERO re-downloads from Zenodo/HF:
1. Installs `libchromaprint-tools` (`fpcalc`), `mir_eval`, `jams`, `pyguitarpro`, and `fretcraft_core`.
2. Audits `EGSet12` (`.gp` via `pyguitarpro` + GP7/8 `score.gpif` XML vs `.jams`) and `Guitar-TECHS`.
3. Runs exact (`pcm_22k_md5`, `fpcalc_hash`) + silence-aware `fpcalc` near-duplicate detection
   (`< -45 dBFS` & constant subfingerprints masked, `min_overlap >= 32`, `coverage >= 0.50`,
   `max_ber <= 0.10`) with non-destructive `train_aux` quarantine.
4. Builds `split_manifest.json` (P1 6-fold LOPO, P2 LPO, P3 zero-shot, `train_aux`) and verifies
   `train ∩ val ∩ test == ∅`.
5. Evaluates official 6-fold GuitarSet P1 Classical PCP Baseline (`Mode A` vs `Mode B` vs `Live`).
6. Writes ONLY 4 lightweight files (< 10 MB total) to `/kaggle/working/`:
   `split_manifest.json`, `phase02a_corpus_audit.json`, `baseline_pcp.csv`, `baseline_pcp_p1.json`.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tarfile
import threading
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ANN_WORK = Path("/tmp/annotations_02a")
CODE_WORK = Path("/tmp/code_02a")
CARGO_TARGET = Path("/tmp/cargo_target_02a")
PCM_LOCAL = Path("/tmp/curated_pcm_f32.bin")
FP_TMP_DIR = Path("/tmp/fp_tmp_02a")

P2_TEST_PROGS = {"BN3", "Jazz3", "Rock3"}
P2_VAL_PROGS = {"Funk3", "SS3"}

SILENCE_DBFS_THRESHOLD = -45.0
NEAR_DUP_MIN_OVERLAP = 32
NEAR_DUP_MIN_COVERAGE = 0.50
NEAR_DUP_MAX_BER = 0.10
SEED = 42

EXPECTED_OUTPUTS = (
    "split_manifest.json",
    "phase02a_corpus_audit.json",
    "baseline_pcp.csv",
    "baseline_pcp_p1.json",
)


def run(cmd: list[str] | str, env: dict[str, str] | None = None, shell: bool = False) -> None:
    print(f"\n>>> RUN: {cmd}", flush=True)
    proc = subprocess.run(cmd, env=env, shell=shell, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit={proc.returncode}): {cmd}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def find_ingest_dir() -> Path:
    root = Path("/kaggle/input")
    for p in root.rglob("curated_index.json"):
        parent = p.parent
        if (parent / "curated_pcm_f32.bin").exists() and (parent / "annotations.tar.gz").exists():
            return parent
    raise FileNotFoundError(f"Could not find mounted fretcraft-02a-ingest artifacts under {root}")


def ensure_dependencies_and_fretcraft_core(bundle_dir: Path, ingest_dir: Path, env: dict[str, str]) -> None:
    if shutil.which("fpcalc", path=env["PATH"]) is None:
        run(["apt-get", "update", "-qq"], env=env)
        run(["apt-get", "install", "-y", "-qq", "libchromaprint-tools"], env=env)
    run(["fpcalc", "-version"], env=env)

    run([sys.executable, "-m", "pip", "install", "-q", "mir_eval>=0.8", "pyguitarpro"], env=env)
    # Optional `jams` package (JAMS JSON is parsed directly via stdlib `json`, install best-effort)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "jams"], env=env, check=False)

    # Reuse pre-built wheel from ingest output if ABI matches, else compile with maturin
    installed = False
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
                    print(f"Installed pre-built wheel from ingest: {whl.name}", flush=True)
                    installed = True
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
        tmp_whl = Path("/tmp/wheels_02a")
        tmp_whl.mkdir(parents=True, exist_ok=True)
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
                str(tmp_whl),
            ],
            env=env,
        )
        whls = sorted(tmp_whl.glob("fretcraft_core-*.whl"))
        run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", str(whls[-1])], env=env)


def write_wav_16bit_mono(path: Path, samples_f32: np.ndarray, sr: int = 22_050) -> None:
    pcm_i16 = np.clip(np.round(samples_f32 * 32767.0), -32768, 32767).astype("<i2")
    data_bytes = pcm_i16.tobytes()
    n_bytes = len(data_bytes)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + n_bytes,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sr,
        sr * 2,
        2,
        16,
        b"data",
        n_bytes,
    )
    path.write_bytes(header + data_bytes)


def compute_silence_aware_fpcalc(
    pcm_22k: np.ndarray, clip_idx: int
) -> tuple[str | None, int, list[tuple[int, int]]]:
    """Computes full `fpcalc_hash` plus silence-masked (`>= -45 dBFS`) non-constant `active_fp`."""
    FP_TMP_DIR.mkdir(parents=True, exist_ok=True)
    tid = threading.get_ident()
    tmp_wav = FP_TMP_DIR / f"fp02a_{tid}_{clip_idx % 8}.wav"
    try:
        # Cap fpcalc input at 180s (22050 * 180 samples) to keep temp WAV < 8 MB while exceeding fpcalc default 120s window
        max_fp_samples = 22_050 * 180
        fp_slice = pcm_22k[:max_fp_samples]
        write_wav_16bit_mono(tmp_wav, fp_slice, sr=22_050)
        proc = subprocess.run(
            ["fpcalc", "-raw", "-json", str(tmp_wav)],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        tmp_wav.unlink(missing_ok=True)

    if proc.returncode != 0 or not proc.stdout.strip():
        return None, 0, []
    data = json.loads(proc.stdout)
    raw_fp = [int(x) & 0xFFFFFFFF for x in data.get("fingerprint", [])]
    if not raw_fp:
        return None, 0, []

    fp_hash = hashlib.sha256(json.dumps(raw_fp).encode("utf-8")).hexdigest()

    # Chromaprint subfingerprint hop is ~0.1238095 s (~2730 samples at 22,050 Hz)
    step = 2730
    win = 5460
    n_total = int(pcm_22k.shape[0])
    active: list[tuple[int, int]] = []
    for k, val in enumerate(raw_fp):
        if val == 0:
            continue
        if k > 0 and val == raw_fp[k - 1]:
            continue
        s0 = min(k * step, max(n_total - 1, 0))
        s1 = min(s0 + win, n_total)
        seg = pcm_22k[s0:s1]
        if seg.size == 0:
            continue
        rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2) + 1e-18))
        dbfs = 20.0 * math.log10(max(rms, 1e-12))
        if dbfs < SILENCE_DBFS_THRESHOLD:
            continue
        active.append((k, val))

    return fp_hash, len(raw_fp), active


def find_silence_aware_near_dups(
    clip_ids: list[str],
    active_fps: dict[str, list[tuple[int, int]]],
) -> list[dict[str, Any]]:
    """Detects near-duplicates using RFC-0003 rules (`min_overlap>=32`, `coverage>=0.50`, `max_ber<=0.10`)."""
    bucket: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for sid in clip_ids:
        seq = active_fps.get(sid, [])
        if len(seq) < NEAR_DUP_MIN_OVERLAP:
            continue
        for k_frame, val in seq:
            bucket[val].append((sid, k_frame))

    pair_lags: dict[tuple[str, str], list[int]] = defaultdict(list)
    for hits in bucket.values():
        if len(hits) < 2 or len(hits) > 48:
            continue
        for i in range(len(hits)):
            sid_a, ka = hits[i]
            for j in range(i + 1, len(hits)):
                sid_b, kb = hits[j]
                if sid_a == sid_b:
                    continue
                if sid_a > sid_b:
                    pair_lags[(sid_b, sid_a)].append(ka - kb)
                else:
                    pair_lags[(sid_a, sid_b)].append(kb - ka)

    matches: list[dict[str, Any]] = []
    for (sid_a, sid_b), lags in pair_lags.items():
        if len(lags) < 4:
            continue
        seq_a = active_fps[sid_a]
        seq_b = active_fps[sid_b]
        min_active = min(len(seq_a), len(seq_b))
        if min_active < NEAR_DUP_MIN_OVERLAP:
            continue

        best_lag = max(set(lags), key=lags.count)
        map_b = dict(seq_b)
        aligned_pairs: list[tuple[int, int]] = []
        for ka, va in seq_a:
            target_kb = ka + best_lag
            if target_kb in map_b:
                aligned_pairs.append((va, map_b[target_kb]))

        overlap = len(aligned_pairs)
        if overlap < NEAR_DUP_MIN_OVERLAP:
            continue
        coverage = overlap / float(min_active)
        if coverage < NEAR_DUP_MIN_COVERAGE:
            continue

        bit_diffs = sum(((va ^ vb) & 0xFFFFFFFF).bit_count() for va, vb in aligned_pairs)
        ber = bit_diffs / (32.0 * overlap)
        if ber <= NEAR_DUP_MAX_BER:
            matches.append(
                {
                    "a": sid_a,
                    "b": sid_b,
                    "overlap_active_frames": overlap,
                    "coverage": round(coverage, 4),
                    "ber": round(ber, 4),
                }
            )
    return matches


def audit_egset12_gp_and_jams(ann_root: Path, eg_clips: list[dict[str, Any]]) -> dict[str, Any]:
    """Audits all 12 EGSet12 `.gp` & `.jams` files for explicit chord annotations per RFC-0003."""
    import guitarpro  # type: ignore

    per_track: list[dict[str, Any]] = []
    total_explicit_chords = 0
    tracks_with_time_aligned_chords = 0

    for c in eg_clips:
        sid = c["source_id"]
        jams_p = ann_root / c["jams_rel_path"] if c.get("jams_rel_path") else None
        gp_p = ann_root / c["gp_rel_path"] if c.get("gp_rel_path") else None

        jams_ns: list[str] = []
        jams_chord_count = 0
        jams_note_count = 0
        if jams_p and jams_p.exists():
            jdata = json.loads(jams_p.read_text(encoding="utf-8"))
            for ann in jdata.get("annotations", []):
                ns = str(ann.get("namespace"))
                jams_ns.append(ns)
                d = ann.get("data", [])
                if ns == "chord" and isinstance(d, list):
                    jams_chord_count += len(d)
                elif ns == "note_midi" and isinstance(d, list):
                    jams_note_count += len(d)

        gp_format = "missing"
        gp_chord_defs: list[str] = []
        gp_beat_chords: list[str] = []
        if gp_p and gp_p.exists():
            if zipfile.is_zipfile(gp_p):
                gp_format = "gp7_gpif_zip"
                with zipfile.ZipFile(gp_p, "r") as zf:
                    if "Content/score.gpif" in zf.namelist():
                        xml_bytes = zf.read("Content/score.gpif")
                        root_el = ET.fromstring(xml_bytes)
                        for ch_el in root_el.findall(".//Chords//Chord"):
                            nm = ch_el.findtext("Name")
                            if nm and nm.strip():
                                gp_chord_defs.append(nm.strip())
                        for prop_el in root_el.findall(".//Beat//Chord"):
                            if prop_el.text and prop_el.text.strip():
                                gp_beat_chords.append(prop_el.text.strip())
            else:
                try:
                    song = guitarpro.parse(str(gp_p))
                    gp_format = f"pyguitarpro_{song.version}"
                    for trk in song.tracks:
                        for meas in trk.measures:
                            for voice in meas.voices:
                                for beat in voice.beats:
                                    if beat.effect and beat.effect.chord and beat.effect.chord.name:
                                        gp_beat_chords.append(beat.effect.chord.name.strip())
                except Exception as exc:
                    gp_format = f"unparsed_binary:{type(exc).__name__}"

        time_aligned_cnt = jams_chord_count + len(gp_beat_chords)
        total_explicit_chords += time_aligned_cnt
        if time_aligned_cnt > 0:
            tracks_with_time_aligned_chords += 1
        per_track.append(
            {
                "source_id": sid,
                "jams_namespaces": sorted(set(jams_ns)),
                "jams_chord_segments": jams_chord_count,
                "jams_note_midi_events": jams_note_count,
                "gp_format": gp_format,
                "gp_diagram_defs": gp_chord_defs[:10],
                "gp_diagram_defs_count": len(gp_chord_defs),
                "gp_beat_chord_refs": gp_beat_chords[:10],
                "gp_beat_chord_refs_count": len(gp_beat_chords),
            }
        )

    # Require time-aligned chord coverage across at least half the tracks (>= 6/12) for mir_eval.chord
    assigned_role = "p3_chord_eval" if tracks_with_time_aligned_chords >= 6 else "p3_note_midi_aux"
    return {
        "tracks_audited": len(per_track),
        "tracks_with_time_aligned_chords": tracks_with_time_aligned_chords,
        "total_time_aligned_chord_refs": total_explicit_chords,
        "total_gp_diagram_defs": sum(t["gp_diagram_defs_count"] for t in per_track),
        "assigned_split_role": assigned_role,
        "decision_rfc_0003": (
            f"Time-aligned explicit chords found across {tracks_with_time_aligned_chords}/12 tracks"
            if assigned_role == "p3_chord_eval"
            else f"Only {tracks_with_time_aligned_chords}/12 tracks have time-aligned chord labels in .gp/.jams (JAMS contains 6-string note_midi tablature only); marked as p3_note_midi_aux without heuristic chord conversion per RFC-0003; severyn-k/isolated-guitar-chords (774 non-Noise clips) serves as primary P3 zero-shot chord hold-out."
        ),
        "per_track": per_track,
    }


def extract_guitarset_chords(jams_path: Path) -> tuple[list[dict[str, Any]], str]:
    jdata = json.loads(jams_path.read_text(encoding="utf-8"))
    chord_anns = [a for a in jdata.get("annotations", []) if a.get("namespace") == "chord"]
    if not chord_anns:
        raise ValueError(f"no chord namespace found in {jams_path}")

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
        chosen = non_empty[-1]
        mode = _source_tag(chosen) or "fallback_nonempty"

    segments = [
        {"time": float(obs["time"]), "duration": float(obs["duration"]), "value": str(obs["value"]).strip()}
        for obs in chosen["data"]
        if float(obs["duration"]) > 0.0
    ]
    return segments, mode


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 02A_ANALYZE on Kaggle CPU Runner")
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"))
    args = parser.parse_args()

    t_start = time.monotonic()
    random.seed(SEED)
    np.random.seed(SEED)

    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(CARGO_TARGET)
    env["PYO3_PYTHON"] = sys.executable

    ingest_dir = find_ingest_dir()
    git_commit = (
        (args.bundle_dir / "git_commit.txt").read_text(encoding="utf-8").strip()
        if (args.bundle_dir / "git_commit.txt").exists()
        else "unknown"
    )
    print(f"Stage 02A_ANALYZE | ingest={ingest_dir} | git_commit={git_commit}", flush=True)

    try:
        ensure_dependencies_and_fretcraft_core(args.bundle_dir, ingest_dir, env)

        sys.path.insert(0, str(args.bundle_dir / "python"))
        sys.path.insert(0, str(args.bundle_dir / "train" / "eval"))

        import fretcraft_core  # noqa: E402
        from audit_gate import (  # noqa: E402
            HARTE_QUALITIES,
            ROOTS,
            audit_manifest_cleanroom,
            evaluate_p1_lopo,
            evaluate_track,
            frames_to_harte_intervals,
            parse_harte_label,
        )
        from pcp_baseline import predict_chords_pcp_modes  # noqa: E402

        # 1. Extract annotations.tar.gz & copy curated_pcm_f32.bin sequentially from GCS-FUSE to local NVMe /tmp
        shutil.rmtree(ANN_WORK, ignore_errors=True)
        ANN_WORK.mkdir(parents=True, exist_ok=True)
        with tarfile.open(ingest_dir / "annotations.tar.gz", "r:gz") as tf:
            tf.extractall(ANN_WORK)

        t_cp0 = time.monotonic()
        with (ingest_dir / "curated_pcm_f32.bin").open("rb") as src_f, PCM_LOCAL.open("wb") as dst_f:
            shutil.copyfileobj(src_f, dst_f, length=16 * 1024 * 1024)
        print(f"Copied curated_pcm_f32.bin to local NVMe /tmp in {time.monotonic()-t_cp0:.1f}s", flush=True)

        curated_idx = json.loads((ingest_dir / "curated_index.json").read_text(encoding="utf-8"))
        raw_clips: list[dict[str, Any]] = curated_idx["clips"]
        total_samples = int(curated_idx["total_samples_22k"])
        pcm_mmap = np.memmap(PCM_LOCAL, dtype="<f4", mode="r", shape=(total_samples,))
        print(f"Mounted {len(raw_clips)} sharded clips ({total_samples} samples, 0 re-downloads).", flush=True)

        # 2. Audit EGSet12 (.gp vs .jams) & Guitar-TECHS subsets
        eg_clips_raw = [c for c in raw_clips if c["corpus"] == "egset12"]
        egset12_audit = audit_egset12_gp_and_jams(ANN_WORK, eg_clips_raw)
        print(
            f"EGSet12 audit: time_aligned_tracks={egset12_audit['tracks_with_time_aligned_chords']}/12 "
            f"(beat_refs={egset12_audit['total_time_aligned_chord_refs']}, diagram_defs={egset12_audit['total_gp_diagram_defs']}) "
            f"-> role={egset12_audit['assigned_split_role']}",
            flush=True,
        )

        gt_clips_raw = [c for c in raw_clips if c["corpus"] == "guitar_techs"]
        gt_by_subset: dict[str, dict[str, Any]] = {}
        for sub_name in sorted({c["subset"] for c in gt_clips_raw}):
            sub_cs = [c for c in gt_clips_raw if c["subset"] == sub_name]
            with_midi = sum(1 for c in sub_cs if c.get("midi_rel_path"))
            gt_by_subset[sub_name] = {
                "clip_count": len(sub_cs),
                "duration_hours": round(sum(c["duration_22k_sec"] for c in sub_cs) / 3600.0, 4),
                "clips_with_companion_midi": with_midi,
            }

        # 3. Run Chromaprint fpcalc + silence-aware active fingerprint extraction across all 1,282 clips
        print(f"Running silence-aware fpcalc (< {SILENCE_DBFS_THRESHOLD} dBFS masked) on {len(raw_clips)} clips ...", flush=True)

        def _fp_worker(idx_and_clip: tuple[int, dict[str, Any]]) -> tuple[str | None, int, list[tuple[int, int]]]:
            i, c = idx_and_clip
            off = int(c["offset_samples"])
            cnt = int(c["num_samples_22k"])
            arr = np.asarray(pcm_mmap[off : off + cnt], dtype=np.float32)
            return compute_silence_aware_fpcalc(arr, i)

        fp_out: list[tuple[str | None, int, list[tuple[int, int]]]] = []
        chunk_fp = 256
        with ThreadPoolExecutor(max_workers=4) as pool:
            for s_i in range(0, len(raw_clips), chunk_fp):
                batch_items = [(s_i + j, raw_clips[s_i + j]) for j in range(min(chunk_fp, len(raw_clips) - s_i))]
                fp_out.extend(pool.map(_fp_worker, batch_items))
                print(f"  fpcalc processed {len(fp_out)}/{len(raw_clips)} clips", flush=True)

        clips: dict[str, dict[str, Any]] = {}
        active_fps: dict[str, list[tuple[int, int]]] = {}
        md5_clusters: dict[str, list[str]] = defaultdict(list)
        fp_clusters: dict[str, list[str]] = defaultdict(list)

        gs_chord_cache: dict[str, list[dict[str, Any]]] = {}
        gs_ann_modes: dict[str, int] = defaultdict(int)

        for c, (fp_hash, fp_raw_len, act_seq) in zip(raw_clips, fp_out):
            sid = c["source_id"]
            entry = dict(c)
            entry["fpcalc_len"] = fp_raw_len
            entry["fpcalc_active_len"] = len(act_seq)
            entry["fpcalc_hash"] = fp_hash

            if c["corpus"] == "guitarset":
                segs, ann_mode = extract_guitarset_chords(ANN_WORK / c["jams_rel_path"])
                gs_chord_cache[sid] = segs
                gs_ann_modes[ann_mode] += 1
                entry["annotation_mode"] = ann_mode
                entry["num_chord_segments"] = len(segs)
            elif c["corpus"] == "egset12":
                entry["split_role"] = egset12_audit["assigned_split_role"]
            elif c["corpus"] == "isolated_guitar_chords":
                entry["split_role"] = "p3_chord_holdout"
            elif c["corpus"] == "guitar_techs":
                entry["split_role"] = "train_aux"

            clips[sid] = entry
            active_fps[sid] = act_seq
            md5_clusters[c["pcm_22k_md5"]].append(sid)
            if fp_hash:
                fp_clusters[fp_hash].append(sid)

        # 4. Exact + Silence-Aware Near-Duplicate Detection & Non-Destructive train_aux Quarantine
        near_matches = find_silence_aware_near_dups(list(clips.keys()), active_fps)
        eval_corpora = {"guitarset", "egset12", "isolated_guitar_chords"}

        quarantined_ids: set[str] = set()
        quarantine_records: list[dict[str, Any]] = []

        # Quarantine any train_aux clip colliding by exact PCM MD5 or exact fpcalc_hash with eval corpora
        for kind, clusters in (("exact_pcm_md5", md5_clusters), ("exact_fpcalc_hash", fp_clusters)):
            for digest, member_ids in clusters.items():
                if len(member_ids) < 2:
                    continue
                eval_members = [m for m in member_ids if clips[m]["corpus"] in eval_corpora]
                aux_members = [m for m in member_ids if clips[m]["corpus"] == "guitar_techs"]
                if eval_members and aux_members:
                    for am in aux_members:
                        quarantined_ids.add(am)
                        quarantine_records.append(
                            {
                                "quarantined_id": am,
                                "reason": kind,
                                "digest": digest,
                                "matched_eval_ids": eval_members,
                            }
                        )

        # Quarantine any train_aux clip colliding by silence-aware near-duplicate with eval corpora
        for m in near_matches:
            ca = clips[m["a"]]["corpus"]
            cb = clips[m["b"]]["corpus"]
            if ca == "guitar_techs" and cb in eval_corpora:
                quarantined_ids.add(m["a"])
                quarantine_records.append({"quarantined_id": m["a"], "reason": "silence_aware_fpcalc_near_dup", **m})
            elif cb == "guitar_techs" and ca in eval_corpora:
                quarantined_ids.add(m["b"])
                quarantine_records.append({"quarantined_id": m["b"], "reason": "silence_aware_fpcalc_near_dup", **m})

        for qid in quarantined_ids:
            clips[qid]["split_role"] = "quarantined_train_aux"

        # Check remaining cross-corpus duplicates among active clips after quarantine
        active_ids = [sid for sid in clips if sid not in quarantined_ids]
        rem_cross_pcm = [
            [m for m in ids if m not in quarantined_ids]
            for ids in md5_clusters.values()
            if len({clips[m]["corpus"] for m in ids if m not in quarantined_ids}) > 1
        ]
        rem_cross_fp = [
            [m for m in ids if m not in quarantined_ids]
            for ids in fp_clusters.values()
            if len({clips[m]["corpus"] for m in ids if m not in quarantined_ids}) > 1
        ]
        rem_cross_near = [
            m
            for m in near_matches
            if m["a"] not in quarantined_ids
            and m["b"] not in quarantined_ids
            and clips[m["a"]]["corpus"] != clips[m["b"]]["corpus"]
        ]
        print(
            f"Dedupe complete | total_near_pairs={len(near_matches)} | quarantined_train_aux={len(quarantined_ids)} | "
            f"remaining_cross_corpus_exact_pcm={len(rem_cross_pcm)} | remaining_cross_corpus_near={len(rem_cross_near)}",
            flush=True,
        )

        # 5. Construct P1, P2, P3, and active train_aux splits
        gs_ids = sorted(sid for sid, c in clips.items() if c["corpus"] == "guitarset")
        players = [f"{i:02d}" for i in range(6)]
        p1_lopo: dict[str, dict[str, Any]] = {}
        for fold_idx in range(6):
            test_p = players[fold_idx]
            val_p = players[(fold_idx + 1) % 6]
            p1_lopo[f"fold_{fold_idx:02d}"] = {
                "test_player": test_p,
                "val_player": val_p,
                "train": [s for s in gs_ids if clips[s]["player_id"] not in (test_p, val_p)],
                "val": [s for s in gs_ids if clips[s]["player_id"] == val_p],
                "test": [s for s in gs_ids if clips[s]["player_id"] == test_p],
            }

        p2_train = [
            s
            for s in gs_ids
            if clips[s]["progression_group"] not in P2_TEST_PROGS
            and clips[s]["progression_group"] not in P2_VAL_PROGS
        ]
        p2_val = [s for s in gs_ids if clips[s]["progression_group"] in P2_VAL_PROGS]
        p2_test = [s for s in gs_ids if clips[s]["progression_group"] in P2_TEST_PROGS]

        p3_iso = sorted(sid for sid, c in clips.items() if c["corpus"] == "isolated_guitar_chords")
        p3_eg12 = sorted(sid for sid, c in clips.items() if c["corpus"] == "egset12")
        active_aux_gt = sorted(
            sid for sid, c in clips.items() if c["corpus"] == "guitar_techs" and sid not in quarantined_ids
        )

        # 6. GuitarSet Class Duration Distribution (Root / Quality / Bass / hdim7 & rare classes)
        def _empty_dist() -> dict[str, Any]:
            return {
                "total_sec": 0.0,
                "roots_sec": {r: 0.0 for r in list(ROOTS) + ["N", "X"]},
                "mapped_qualities_sec": {q: 0.0 for q in list(HARTE_QUALITIES) + ["N", "X"]},
                "raw_qualities_sec": defaultdict(float),
                "bass_sec": {b: 0.0 for b in list(ROOTS) + ["N", "X"]},
                "root_position_sec": 0.0,
                "slash_inversion_sec": 0.0,
                "unexpected_x_labels": defaultdict(int),
            }

        dist_all = _empty_dist()
        dist_comp = _empty_dist()
        dist_solo = _empty_dist()

        for sid in gs_ids:
            style = clips[sid]["style"]
            target_bkt = dist_comp if style == "comp" else dist_solo
            for seg in gs_chord_cache[sid]:
                dur = float(seg["duration"])
                parsed = parse_harte_label(seg["value"])
                for bkt in (dist_all, target_bkt):
                    bkt["total_sec"] += dur
                    bkt["roots_sec"][parsed["root"]] += dur
                    bkt["mapped_qualities_sec"][parsed["quality"]] += dur
                    bkt["raw_qualities_sec"][parsed["raw_quality"]] += dur
                    bkt["bass_sec"][parsed["bass"]] += dur
                    if parsed["is_inversion"]:
                        bkt["slash_inversion_sec"] += dur
                    elif not parsed["is_no_chord"] and not parsed["is_masked"]:
                        bkt["root_position_sec"] += dur
                    if parsed["is_masked"]:
                        bkt["unexpected_x_labels"][seg["value"]] += 1

        def _finalize_dist(d: dict[str, Any]) -> dict[str, Any]:
            tot = max(d["total_sec"], 1e-6)
            non_n_sec = max(
                d["total_sec"] - d["mapped_qualities_sec"]["N"] - d["mapped_qualities_sec"]["X"], 1e-6
            )
            return {
                "total_sec": round(d["total_sec"], 3),
                "total_hours": round(d["total_sec"] / 3600.0, 4),
                "roots_sec": {k: round(v, 3) for k, v in d["roots_sec"].items()},
                "mapped_qualities_sec": {k: round(v, 3) for k, v in d["mapped_qualities_sec"].items()},
                "mapped_qualities_pct": {k: round(100.0 * v / tot, 3) for k, v in d["mapped_qualities_sec"].items()},
                "raw_qualities_sec": {
                    k: round(v, 3) for k, v in sorted(d["raw_qualities_sec"].items(), key=lambda kv: -kv[1])
                },
                "bass_sec": {k: round(v, 3) for k, v in d["bass_sec"].items()},
                "root_position_sec": round(d["root_position_sec"], 3),
                "slash_inversion_sec": round(d["slash_inversion_sec"], 3),
                "slash_inversion_pct_of_chords": round(100.0 * d["slash_inversion_sec"] / non_n_sec, 3),
                "rare_classes_sec": {
                    "hdim7": round(d["mapped_qualities_sec"]["hdim7"], 3),
                    "5": round(d["mapped_qualities_sec"]["5"], 3),
                    "sus2": round(d["mapped_qualities_sec"]["sus2"], 3),
                    "sus4": round(d["mapped_qualities_sec"]["sus4"], 3),
                    "aug": round(d["mapped_qualities_sec"]["aug"], 3),
                    "dim": round(d["mapped_qualities_sec"]["dim"], 3),
                    "slash_inversions": round(d["slash_inversion_sec"], 3),
                },
                "unexpected_x_labels": dict(d["unexpected_x_labels"]),
            }

        gs_class_dist = {
            "annotation_sources_count": dict(gs_ann_modes),
            "performed_proportion": round(gs_ann_modes.get("performed", 0) / max(len(gs_ids), 1), 4),
            "all": _finalize_dist(dist_all),
            "comp": _finalize_dist(dist_comp),
            "solo": _finalize_dist(dist_solo),
        }

        within_pcm_dups = [ids for ids in md5_clusters.values() if len(ids) > 1]
        within_fp_dups = [ids for ids in fp_clusters.values() if len(ids) > 1]
        within_near_dups = [
            m for m in near_matches if clips[m["a"]]["corpus"] == clips[m["b"]]["corpus"]
        ]

        dedupe_summary = {
            "policy_rfc": "RFC-0003",
            "silence_mask_dbfs": SILENCE_DBFS_THRESHOLD,
            "near_dup_min_overlap_frames": NEAR_DUP_MIN_OVERLAP,
            "near_dup_min_coverage": NEAR_DUP_MIN_COVERAGE,
            "near_dup_max_ber": NEAR_DUP_MAX_BER,
            "total_clips_indexed": len(clips),
            "active_clips_after_quarantine": len(active_ids),
            "unique_pcm_22k_md5": len(md5_clusters),
            "unique_fpcalc_hashes": len(fp_clusters),
            "within_corpus_exact_pcm_dup_clusters": len(within_pcm_dups),
            "within_corpus_exact_fpcalc_dup_clusters": len(within_fp_dups),
            "within_corpus_near_fpcalc_pairs": len(within_near_dups),
            "quarantined_train_aux_count": len(quarantined_ids),
            "quarantined_collisions": quarantine_records,
            "cross_corpus_exact_pcm_dups": rem_cross_pcm,
            "cross_corpus_exact_fpcalc_dups": rem_cross_fp,
            "cross_corpus_near_fpcalc_pairs": rem_cross_near,
        }

        p3_block: dict[str, Any] = {
            "primary_chord_holdout_corpus": "isolated_guitar_chords",
            "isolated_guitar_chords": p3_iso,
        }
        if egset12_audit["assigned_split_role"] == "p3_chord_eval":
            p3_block["egset12"] = p3_eg12
            p3_block["p3_note_midi_aux"] = []
        else:
            p3_block["egset12"] = []
            p3_block["p3_note_midi_aux"] = p3_eg12

        manifest = {
            "schema_version": "1.2.0",
            "stage": "02A",
            "aligned_rfc": "docs/decisions/RFC-0003-five-zone-kaggle-orchestration-and-corpus-audit.md",
            "ingest_source": "johndoee32/fretcraft-02a-ingest",
            "resampler_contract": curated_idx["resampler_contract"],
            "dedupe_summary": dedupe_summary,
            "egset12_audit_summary": {
                "assigned_split_role": egset12_audit["assigned_split_role"],
                "tracks_with_time_aligned_chords": egset12_audit["tracks_with_time_aligned_chords"],
                "total_time_aligned_chord_refs": egset12_audit["total_time_aligned_chord_refs"],
                "total_gp_diagram_defs": egset12_audit["total_gp_diagram_defs"],
            },
            "protocols": {
                "P1_LOPO": p1_lopo,
                "P2_LPO": {
                    "train_progression_groups": sorted(
                        {clips[s]["progression_group"] for s in gs_ids} - P2_TEST_PROGS - P2_VAL_PROGS
                    ),
                    "val_progression_groups": sorted(P2_VAL_PROGS),
                    "test_progression_groups": sorted(P2_TEST_PROGS),
                    "train": p2_train,
                    "val": p2_val,
                    "test": p2_test,
                },
                "P3_ZeroShot": p3_block,
                "train_aux": {
                    "guitar_techs": active_aux_gt,
                    "guitar_techs_chord_subsets": [
                        s for s in active_aux_gt if clips[s].get("subset") in ("P1_chords", "P2_chords")
                    ],
                    "quarantined_train_aux": sorted(quarantined_ids),
                    "all": active_aux_gt,
                },
            },
            "guitarset_class_distribution": gs_class_dist,
            "clips": clips,
        }

        # Hard cleanroom + post-quarantine zero-leakage gate
        ok_clean, clean_errors = audit_manifest_cleanroom(manifest)
        if not ok_clean:
            raise RuntimeError("Cleanroom manifest audit failed:\n" + "\n".join(clean_errors))
        if rem_cross_pcm or rem_cross_fp or rem_cross_near:
            raise RuntimeError(
                f"Post-quarantine cross-split leakage remains: pcm={rem_cross_pcm}, fp={rem_cross_fp}, near={rem_cross_near}"
            )

        args.out_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = args.out_dir / "split_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        corpus_audit = {
            "schema_version": "1.2.0",
            "stage": "02A",
            "aligned_rfc": "RFC-0003",
            "git_commit": git_commit,
            "ingest_source": "johndoee32/fretcraft-02a-ingest",
            "hf_snapshot_download_sec": curated_idx.get("hf_snapshot_download_sec"),
            "ingest_elapsed_sec": curated_idx.get("ingest_elapsed_sec"),
            "total_wav_files": curated_idx["total_clips"],
            "total_audio_duration_sec": curated_idx["total_duration_sec"],
            "total_audio_duration_hours": curated_idx["total_duration_hours"],
            "corpora": curated_idx["corpora"],
            "egset12_audit": egset12_audit,
            "guitar_techs_subsets": gt_by_subset,
            "dedupe_summary": dedupe_summary,
            "guitarset_class_distribution": gs_class_dist,
        }
        audit_path = args.out_dir / "phase02a_corpus_audit.json"
        audit_path.write_text(json.dumps(corpus_audit, indent=2) + "\n", encoding="utf-8")

        # 7. Official 6-fold GuitarSet P1 Classical PCP Baseline Evaluation (directly from 22,050 Hz f32 shard)
        print(f"Evaluating Official Classical PCP Baseline across {len(gs_ids)} GuitarSet tracks ...", flush=True)
        per_clip_scores: dict[str, dict[str, dict[str, float]]] = {
            "mode_a_raw_argmax": {},
            "mode_b_rust_hsmm": {},
            "mode_b_live_viterbi": {},
        }

        for idx, sid in enumerate(gs_ids, 1):
            c = clips[sid]
            off = int(c["offset_samples"])
            cnt = int(c["num_samples_22k"])
            pcm_22k = np.asarray(pcm_mmap[off : off + cnt], dtype=np.float32)
            segs = gs_chord_cache[sid]
            ref_iv = np.array([[s["time"], s["time"] + s["duration"]] for s in segs], dtype=np.float64)
            ref_lbl = [s["value"] for s in segs]
            total_dur = float(ref_iv.max())

            preds = predict_chords_pcp_modes(
                pcm_22k,
                input_sample_rate=22_050,
                window="asym_dual_hann",
                enable_tuning_compensation=True,
                live_lag=4,
            )
            for mode_key in ("mode_a_raw_argmax", "mode_b_rust_hsmm", "mode_b_live_viterbi"):
                est_iv, est_lbl = frames_to_harte_intervals(
                    preds[mode_key],
                    frame_basses=None,
                    hop_size=fretcraft_core.HOP_SIZE,
                    sample_rate=fretcraft_core.TARGET_SAMPLE_RATE,
                    total_duration_sec=total_dur,
                )
                per_clip_scores[mode_key][sid] = dict(evaluate_track(ref_iv, ref_lbl, est_iv, est_lbl))
            if idx % 90 == 0 or idx == len(gs_ids):
                print(f"  evaluated PCP on {idx}/{len(gs_ids)} GuitarSet tracks", flush=True)

        def _gather_folds(mode_key: str) -> dict[str, dict[str, list[dict[str, float]]]]:
            folds: dict[str, dict[str, list[dict[str, float]]]] = {}
            for fold_id, split in sorted(p1_lopo.items()):
                folds[fold_id] = {"comp": [], "solo": []}
                for sid in split["test"]:
                    folds[fold_id][clips[sid]["style"]].append(per_clip_scores[mode_key][sid])
            return folds

        raw_folds = _gather_folds("mode_a_raw_argmax")
        hsmm_folds = _gather_folds("mode_b_rust_hsmm")
        live_folds = _gather_folds("mode_b_live_viterbi")

        res_mode_a = evaluate_p1_lopo(raw_folds, raw_argmax_fold_scores=raw_folds)
        res_mode_b = evaluate_p1_lopo(hsmm_folds, raw_argmax_fold_scores=raw_folds)
        res_live = evaluate_p1_lopo(live_folds, raw_argmax_fold_scores=raw_folds)

        csv_out = args.out_dir / "baseline_pcp.csv"
        fieldnames = [
            "mode", "style", "fold", "root", "majmin", "mirex", "triads", "sevenths", "tetrads",
            "overseg", "underseg", "seg", "directional_hamming",
            "ref_changes_per_min", "est_changes_per_min", "spurious_changes_per_min", "frag_reduction_vs_mode_a",
        ]

        def _row(mode: str, style: str, fold_lbl: str, d: dict[str, float], frag: float | str = "") -> dict[str, Any]:
            return {
                "mode": mode,
                "style": style,
                "fold": fold_lbl,
                "root": f"{d['root']:.6f}",
                "majmin": f"{d['majmin']:.6f}",
                "mirex": f"{d['mirex']:.6f}",
                "triads": f"{d['triads']:.6f}",
                "sevenths": f"{d['sevenths']:.6f}",
                "tetrads": f"{d['tetrads']:.6f}",
                "overseg": f"{d['overseg']:.6f}",
                "underseg": f"{d['underseg']:.6f}",
                "seg": f"{d['seg']:.6f}",
                "directional_hamming": f"{d['directional_hamming']:.6f}",
                "ref_changes_per_min": f"{d['ref_changes_per_min']:.4f}",
                "est_changes_per_min": f"{d['est_changes_per_min']:.4f}",
                "spurious_changes_per_min": f"{d['spurious_changes_per_min']:.4f}",
                "frag_reduction_vs_mode_a": f"{frag:.6f}" if isinstance(frag, float) else frag,
            }

        with csv_out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for mode_lbl, res_obj in (
                ("mode_a_raw_argmax", res_mode_a),
                ("mode_b_rust_hsmm", res_mode_b),
                ("mode_b_live_viterbi", res_live),
            ):
                for st in ("comp", "solo", "all"):
                    for fold_id in sorted(res_obj["per_fold"].keys()):
                        d = res_obj["per_fold"][fold_id][st]
                        raw_spur = max(res_mode_a["per_fold"][fold_id][st]["spurious_changes_per_min"], 1e-9)
                        writer.writerow(_row(mode_lbl, st, fold_id, d, 1.0 - d["spurious_changes_per_min"] / raw_spur))
                    writer.writerow(
                        _row(
                            mode_lbl,
                            st,
                            "mean",
                            res_obj["summary"][st]["mean"],
                            res_obj["fragmentation_reduction"][st]["spurious_changes_reduction"],
                        )
                    )
                    writer.writerow(_row(mode_lbl, st, "std", res_obj["summary"][st]["std"], ""))

        locks_p = args.bundle_dir / "shared" / "LOCKS.json"
        vocab_p = args.bundle_dir / "shared" / "chord_vocab.json"
        pcp_json = {
            "schema_version": "1.2.0",
            "stage": "02A",
            "execution_env": "kaggle_cpu_runner",
            "baseline_name": "Classical_KS_PCP_CQT_AsymDualHann",
            "seed": SEED,
            "git_commit": git_commit,
            "locks_sha256": sha256_file(locks_p) if locks_p.exists() else None,
            "chord_vocab_sha256": sha256_file(vocab_p) if vocab_p.exists() else None,
            "split_manifest_sha256": sha256_file(manifest_path),
            "num_tracks_evaluated": len(gs_ids),
            "analyze_elapsed_sec": round(time.monotonic() - t_start, 2),
            "results": {
                "mode_a_raw_argmax": res_mode_a,
                "mode_b_rust_hsmm": res_mode_b,
                "mode_b_live_viterbi": res_live,
            },
        }
        (args.out_dir / "baseline_pcp_p1.json").write_text(
            json.dumps(pcp_json, indent=2) + "\n", encoding="utf-8"
        )

    finally:
        PCM_LOCAL.unlink(missing_ok=True)
        for d in (ANN_WORK, CODE_WORK, CARGO_TARGET, FP_TMP_DIR, Path("/tmp/wheels_02a")):
            shutil.rmtree(d, ignore_errors=True)
        for p in list(args.out_dir.iterdir()):
            if p.name not in EXPECTED_OUTPUTS:
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)

    total_b = 0
    for fn in EXPECTED_OUTPUTS:
        fp = args.out_dir / fn
        assert fp.exists(), f"Missing expected artifact: {fp}"
        sz = fp.stat().st_size
        total_b += sz
        print(f"  ARTIFACT {fn:32s} {sz / 1024:.1f} KB", flush=True)
    assert total_b < 10 * 1024 * 1024, f"Output size {total_b} exceeds 10 MB limit"
    print(f"STAGE_02A_ANALYZE_COMPLETE elapsed={time.monotonic()-t_start:.1f}s total_kb={total_b/1024:.1f}", flush=True)


if __name__ == "__main__":
    main()
