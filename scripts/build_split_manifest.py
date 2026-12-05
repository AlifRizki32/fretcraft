"""Builds `shared/split_manifest.json` with cleanroom dedupe (`resample.rs` PCM MD5 + `fpcalc`).

Portable across Kaggle Cloud (`/tmp/data_raw`) and evaluator tests (`rel_path` relative to `data_dir`).
Assigns canonical `source_id = "{korpus_asal}:{id_asli}"` across:
- P1 (6-fold LOPO GuitarSet): `comp` & `solo`, `performed` + `instructed` fallback
- P2 (Leave-Progression-Out GuitarSet): progression-disjoint groups
- P3 (Zero-shot hold-out): `EGSet12` + clean `severyn-k/isolated-guitar-chords` (no `Noise/`)
- `train_aux`: `Guitar-TECHS` (`P1_chords`, `P2_chords`, `P3_music`) + `EGFxSet`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train" / "eval"))

import fretcraft_core  # noqa: E402
from audit_gate import (  # noqa: E402
    HARTE_QUALITIES,
    ROOTS,
    audit_manifest_cleanroom,
    parse_harte_label,
)

P2_TEST_PROGS = {"BN3", "Jazz3", "Rock3"}
P2_VAL_PROGS = {"Funk3", "SS3"}
SUPPORTED_SRS = {22_050, 44_100, 48_000}


def load_wav_mono_f32(path: Path) -> tuple[int, np.ndarray]:
    """Loads WAV into `(sample_rate, mono_float32)` supporting 8/16/24/32-bit PCM & IEEE float."""
    with path.open("rb") as fh:
        riff = fh.read(12)
        if len(riff) < 12 or riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
            raise ValueError(f"not a RIFF/WAVE file: {path}")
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

    if sr == 0 or channels == 0 or bits == 0 or not data_bytes:
        raise ValueError(f"malformed WAV chunks in {path}")

    if audio_fmt == 3 and bits == 32:
        arr = np.frombuffer(data_bytes, dtype="<f4")
    elif audio_fmt == 1 and bits == 16:
        arr = np.frombuffer(data_bytes, dtype="<i2").astype(np.float32) / 32768.0
    elif audio_fmt == 1 and bits == 32:
        arr = np.frombuffer(data_bytes, dtype="<i4").astype(np.float32) / 2147483648.0
    elif audio_fmt == 1 and bits == 24:
        raw = np.frombuffer(data_bytes, dtype=np.uint8)
        n_samp = (len(raw) // 3) * 3
        raw = raw[:n_samp].reshape(-1, 3)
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
        raise ValueError(f"unsupported WAV format audio_fmt={audio_fmt} bits={bits} in {path}")

    usable = (len(arr) // channels) * channels
    arr = arr[:usable].reshape(-1, channels)
    mono = arr.mean(axis=1).astype(np.float32) if channels > 1 else np.ascontiguousarray(arr[:, 0], dtype=np.float32)
    return int(sr), mono


def compute_pcm_22k_md5(path: Path) -> tuple[int, float, int, str]:
    """Resamples via `fretcraft_core.resample_batch` (`rubato`) and hashes canonical 22.05k PCM."""
    sr, mono = load_wav_mono_f32(path)
    if sr not in SUPPORTED_SRS:
        raise ValueError(f"unsupported sample rate {sr} Hz in {path} (expected one of {sorted(SUPPORTED_SRS)})")
    pcm_22k = fretcraft_core.resample_batch(sr, mono)
    pcm_i16 = np.clip(np.round(pcm_22k * 32767.0), -32768, 32767).astype("<i2")
    md5_hex = hashlib.md5(pcm_i16.tobytes()).hexdigest()
    dur_sec = len(pcm_22k) / 22050.0
    return sr, float(dur_sec), len(pcm_22k), md5_hex


def compute_fpcalc_single(path: Path) -> tuple[float | None, list[int], str | None]:
    """Runs `fpcalc -raw -json` on one audio file."""
    proc = subprocess.run(
        ["fpcalc", "-raw", "-json", str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None, [], None
    data = json.loads(proc.stdout)
    dur = float(data["duration"]) if data.get("duration") is not None else None
    raw_fp = [int(x) for x in data.get("fingerprint", [])]
    if not raw_fp:
        return dur, [], None
    fp_hash = hashlib.sha256(json.dumps(raw_fp).encode("utf-8")).hexdigest()
    return dur, raw_fp, fp_hash


def find_near_duplicate_fpcalc_pairs(
    clip_ids: list[str],
    fp_arrays: dict[str, list[int]],
    max_ber: float = 0.15,
    min_overlap: int = 16,
) -> list[dict[str, Any]]:
    """Uses inverted index over exact 32-bit subfingerprints to shortlist & verify Chromaprint near-dups."""
    bucket: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for sid in clip_ids:
        arr = fp_arrays.get(sid, [])
        if len(arr) < min_overlap:
            continue
        for pos, val in enumerate(arr):
            bucket[val].append((sid, pos))

    pair_offsets: dict[tuple[str, str], list[int]] = defaultdict(list)
    for hits in bucket.values():
        if len(hits) < 2 or len(hits) > 64:
            continue
        for i in range(len(hits)):
            sid_a, pos_a = hits[i]
            for j in range(i + 1, len(hits)):
                sid_b, pos_b = hits[j]
                if sid_a == sid_b:
                    continue
                if sid_a > sid_b:
                    pair = (sid_b, sid_a)
                    off = pos_a - pos_b
                else:
                    pair = (sid_a, sid_b)
                    off = pos_b - pos_a
                pair_offsets[pair].append(off)

    matches: list[dict[str, Any]] = []
    for (sid_a, sid_b), offs in pair_offsets.items():
        if len(offs) < 2:
            continue
        a = fp_arrays[sid_a]
        b = fp_arrays[sid_b]
        best_off = max(set(offs), key=offs.count)
        start_a = max(0, -best_off)
        start_b = max(0, best_off)
        overlap = min(len(a) - start_a, len(b) - start_b)
        if overlap < min_overlap:
            continue
        bit_diffs = 0
        for k in range(overlap):
            bit_diffs += ((a[start_a + k] ^ b[start_b + k]) & 0xFFFFFFFF).bit_count()
        ber = bit_diffs / (32.0 * overlap)
        if ber <= max_ber:
            matches.append({"a": sid_a, "b": sid_b, "overlap": overlap, "ber": round(ber, 4)})
    return matches


def extract_guitarset_chords(jams_path: Path) -> tuple[list[dict[str, Any]], str]:
    """Extracts primary GuitarSet chord annotations (`performed` preferred, `instructed` fallback)."""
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
        if not non_empty:
            raise ValueError(f"all chord annotations empty in {jams_path}")
        chosen = non_empty[-1]
        mode = _source_tag(chosen) or "fallback_nonempty"

    segments: list[dict[str, Any]] = []
    for obs in chosen["data"]:
        t0 = float(obs["time"])
        dur = float(obs["duration"])
        val = str(obs["value"]).strip()
        if dur <= 0.0:
            continue
        segments.append({"time": t0, "duration": dur, "value": val})
    return segments, mode


def parse_isolated_chord_from_relpath(rel_path: str) -> str:
    """Converts `data/Test/A#m/A#m_...wav` -> valid Harte chord string (`A#:min`)."""
    parts = Path(rel_path).parts
    folder = parts[-2] if len(parts) >= 2 else Path(rel_path).stem.split("_")[0]
    if folder.endswith("m") and len(folder) >= 2:
        root_s = folder[:-1]
        return f"{root_s}:min"
    return f"{folder}:maj"


def build_manifest(data_dir: Path, manifest_out: Path, audit_out: Path | None = None) -> dict[str, Any]:
    records_raw: list[dict[str, Any]] = []

    # 1. GuitarSet (360 mono-mic WAVs + JAMS)
    gs_wav_dir = data_dir / "guitarset" / "audio_mono-mic"
    gs_ann_dir = data_dir / "guitarset" / "annotation"
    gs_wavs = sorted(gs_wav_dir.rglob("*.wav"))
    gs_pat = re.compile(r"^(\d{2})_([A-Za-z]+\d)-(\d+)-([A-Ga-g#b]+)_(comp|solo)_mic$")
    gs_ann_modes: dict[str, int] = defaultdict(int)
    for w in gs_wavs:
        stem = w.stem
        m = gs_pat.match(stem)
        if not m:
            raise ValueError(f"unexpected GuitarSet filename: {w.name}")
        player_id, prog_group, tempo_bpm, key_str, style = m.groups()
        jams_stem = stem[: -len("_mic")]
        jams_path = gs_ann_dir / f"{jams_stem}.jams"
        if not jams_path.exists():
            matches = list(gs_ann_dir.rglob(f"{jams_stem}.jams"))
            if not matches:
                raise FileNotFoundError(f"missing JAMS for GuitarSet track {stem}")
            jams_path = matches[0]
        chord_segs, ann_mode = extract_guitarset_chords(jams_path)
        gs_ann_modes[ann_mode] += 1
        records_raw.append(
            {
                "source_id": f"guitarset:{jams_stem}",
                "corpus": "guitarset",
                "license": "CC BY 4.0",
                "abs_path": w,
                "rel_path": w.relative_to(data_dir).as_posix(),
                "jams_rel_path": jams_path.relative_to(data_dir).as_posix(),
                "player_id": player_id,
                "progression_group": prog_group,
                "tempo_bpm": int(tempo_bpm),
                "key": key_str,
                "style": style,
                "annotation_mode": ann_mode,
                "chord_segments": chord_segs,
            }
        )

    # 2. EGSet12 (12 tracks, P3 zero-shot)
    eg12_dir = data_dir / "egset12"
    for w in sorted(eg12_dir.glob("*.wav")):
        tid = w.stem
        jams_p = eg12_dir / f"{tid}.jams"
        jdata = json.loads(jams_p.read_text(encoding="utf-8")) if jams_p.exists() else {}
        namespaces = sorted({str(a.get("namespace")) for a in jdata.get("annotations", [])})
        records_raw.append(
            {
                "source_id": f"egset12:{tid}",
                "corpus": "egset12",
                "license": "CC BY 4.0",
                "abs_path": w,
                "rel_path": w.relative_to(data_dir).as_posix(),
                "jams_rel_path": jams_p.relative_to(data_dir).as_posix() if jams_p.exists() else None,
                "jams_namespaces": namespaces,
                "split_role": "p3_test",
            }
        )

    # 3. severyn-k/isolated-guitar-chords (clean non-Noise, P3 zero-shot)
    iso_dir = data_dir / "isolated_guitar_chords"
    for w in sorted(iso_dir.rglob("*.wav")):
        rel_sub = w.relative_to(iso_dir).as_posix()
        if "noise" in rel_sub.lower():
            raise RuntimeError(f"AMBER FILTER FAILURE: Noise/ file encountered: {rel_sub}")
        parts = Path(rel_sub).parts
        orig_split = parts[1] if len(parts) >= 2 else "unknown"
        harte = parse_isolated_chord_from_relpath(rel_sub)
        records_raw.append(
            {
                "source_id": f"isolated_guitar_chords:{Path(rel_sub).with_suffix('').as_posix()}",
                "corpus": "isolated_guitar_chords",
                "license": "CC BY 4.0 (Noise/ excluded)",
                "abs_path": w,
                "rel_path": w.relative_to(data_dir).as_posix(),
                "orig_split": orig_split,
                "chord_label": harte,
                "split_role": "p3_test",
            }
        )

    # 4. Guitar-TECHS (P1_chords, P2_chords, P3_music -> train_aux)
    gt_dir = data_dir / "guitar_techs"
    for w in sorted(gt_dir.rglob("*.wav")):
        rel_sub = w.relative_to(gt_dir).with_suffix("").as_posix()
        records_raw.append(
            {
                "source_id": f"guitar_techs:{rel_sub}",
                "corpus": "guitar_techs",
                "license": "CC BY 4.0",
                "abs_path": w,
                "rel_path": w.relative_to(data_dir).as_posix(),
                "subset": w.relative_to(gt_dir).parts[0],
                "split_role": "train_aux",
            }
        )

    # 5. EGFxSet (clean pedals -> train_aux)
    egfx_dir = data_dir / "egfxset"
    for w in sorted(egfx_dir.rglob("*.wav")):
        rel_sub = w.relative_to(egfx_dir).with_suffix("").as_posix()
        records_raw.append(
            {
                "source_id": f"egfxset:{rel_sub}",
                "corpus": "egfxset",
                "license": "CC BY 4.0",
                "abs_path": w,
                "rel_path": w.relative_to(data_dir).as_posix(),
                "pedal": w.relative_to(egfx_dir).parts[0],
                "split_role": "train_aux",
            }
        )

    workers = max(4, min(os.cpu_count() or 4, 8))
    print(f"Fingerprinting {len(records_raw)} WAV files via resample.rs + fpcalc (workers={workers}) ...", flush=True)
    paths = [r["abs_path"] for r in records_raw]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        pcm_results = list(ex.map(compute_pcm_22k_md5, paths))
        print("Completed resample_batch PCM MD5 hashes; running fpcalc Chromaprint ...", flush=True)
        fp_results = list(ex.map(compute_fpcalc_single, paths))

    clips: dict[str, dict[str, Any]] = {}
    fp_arrays: dict[str, list[int]] = {}
    md5_clusters: dict[str, list[str]] = defaultdict(list)
    fp_clusters: dict[str, list[str]] = defaultdict(list)

    for rec, (sr, dur_sec, n_22k, pcm_md5), (fp_dur, raw_fp, fp_hash) in zip(
        records_raw, pcm_results, fp_results
    ):
        sid = rec["source_id"]
        if sid in clips:
            raise ValueError(f"duplicate source_id: {sid}")
        out = {k: v for k, v in rec.items() if k not in ("abs_path", "chord_segments")}
        out["orig_sample_rate_hz"] = sr
        out["duration_22k_sec"] = round(dur_sec, 4)
        out["num_samples_22k"] = n_22k
        out["pcm_22k_md5"] = pcm_md5
        out["fpcalc_duration_sec"] = round(fp_dur, 3) if fp_dur is not None else None
        out["fpcalc_len"] = len(raw_fp)
        out["fpcalc_hash"] = fp_hash
        if "chord_segments" in rec:
            out["num_chord_segments"] = len(rec["chord_segments"])
        clips[sid] = out
        if raw_fp:
            fp_arrays[sid] = raw_fp
        md5_clusters[pcm_md5].append(sid)
        if fp_hash:
            fp_clusters[fp_hash].append(sid)

    exact_pcm_dup_groups = [ids for ids in md5_clusters.values() if len(ids) > 1]
    exact_fp_dup_groups = [ids for ids in fp_clusters.values() if len(ids) > 1]
    near_fp_pairs = find_near_duplicate_fpcalc_pairs(list(clips.keys()), fp_arrays)
    cross_corpus_near = [
        p for p in near_fp_pairs if clips[p["a"]]["corpus"] != clips[p["b"]]["corpus"]
    ]
    cross_corpus_exact_pcm = [
        grp for grp in exact_pcm_dup_groups if len({clips[s]["corpus"] for s in grp}) > 1
    ]
    cross_corpus_exact_fp = [
        grp for grp in exact_fp_dup_groups if len({clips[s]["corpus"] for s in grp}) > 1
    ]

    # Build P1 (6-fold LOPO) & P2 (Leave-Progression-Out) on GuitarSet
    gs_records = [r for r in records_raw if r["corpus"] == "guitarset"]
    p1_lopo: dict[str, dict[str, Any]] = {}
    players = [f"{i:02d}" for i in range(6)]
    for fold_idx in range(6):
        test_p = players[fold_idx]
        val_p = players[(fold_idx + 1) % 6]
        train_ids = sorted(
            r["source_id"] for r in gs_records if r["player_id"] not in (test_p, val_p)
        )
        val_ids = sorted(r["source_id"] for r in gs_records if r["player_id"] == val_p)
        test_ids = sorted(r["source_id"] for r in gs_records if r["player_id"] == test_p)
        p1_lopo[f"fold_{fold_idx:02d}"] = {
            "test_player": test_p,
            "val_player": val_p,
            "train": train_ids,
            "val": val_ids,
            "test": test_ids,
        }

    p2_train = sorted(
        r["source_id"]
        for r in gs_records
        if r["progression_group"] not in P2_TEST_PROGS and r["progression_group"] not in P2_VAL_PROGS
    )
    p2_val = sorted(r["source_id"] for r in gs_records if r["progression_group"] in P2_VAL_PROGS)
    p2_test = sorted(r["source_id"] for r in gs_records if r["progression_group"] in P2_TEST_PROGS)

    p3_eg12 = sorted(sid for sid, c in clips.items() if c["corpus"] == "egset12")
    p3_iso = sorted(sid for sid, c in clips.items() if c["corpus"] == "isolated_guitar_chords")
    aux_gt = sorted(sid for sid, c in clips.items() if c["corpus"] == "guitar_techs")
    aux_egfx = sorted(sid for sid, c in clips.items() if c["corpus"] == "egfxset")

    # Compute exact GuitarSet class durations (Root / Quality / Bass / Raw Harte / comp vs solo)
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

    for r in gs_records:
        target_bucket = dist_comp if r["style"] == "comp" else dist_solo
        for seg in r["chord_segments"]:
            dur = float(seg["duration"])
            parsed = parse_harte_label(seg["value"])
            for bkt in (dist_all, target_bucket):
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
        non_n_chord_sec = max(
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
            "slash_inversion_pct_of_chords": round(100.0 * d["slash_inversion_sec"] / non_n_chord_sec, 3),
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
        "performed_proportion": round(gs_ann_modes.get("performed", 0) / max(len(gs_records), 1), 4),
        "all": _finalize_dist(dist_all),
        "comp": _finalize_dist(dist_comp),
        "solo": _finalize_dist(dist_solo),
    }

    manifest: dict[str, Any] = {
        "schema_version": "1.2.0",
        "stage": "02A",
        "path_base": "relative_to_data_dir",
        "resampler_contract": "fretcraft_core.resample_batch(rubato::SincFixedIn, sinc_len=64, 22050Hz)",
        "dedupe_summary": {
            "total_clips": len(clips),
            "unique_pcm_22k_md5": len(md5_clusters),
            "unique_fpcalc_hashes": len(fp_clusters),
            "within_corpus_exact_pcm_dup_clusters": len(exact_pcm_dup_groups),
            "within_corpus_exact_fpcalc_dup_clusters": len(exact_fp_dup_groups),
            "within_corpus_near_fpcalc_pairs": len(near_fp_pairs) - len(cross_corpus_near),
            "cross_corpus_exact_pcm_dups": cross_corpus_exact_pcm,
            "cross_corpus_exact_fpcalc_dups": cross_corpus_exact_fp,
            "cross_corpus_near_fpcalc_pairs": cross_corpus_near,
            "sample_within_corpus_pcm_clusters": exact_pcm_dup_groups[:10],
        },
        "protocols": {
            "P1_LOPO": p1_lopo,
            "P2_LPO": {
                "train_progression_groups": sorted(
                    {r["progression_group"] for r in gs_records} - P2_TEST_PROGS - P2_VAL_PROGS
                ),
                "val_progression_groups": sorted(P2_VAL_PROGS),
                "test_progression_groups": sorted(P2_TEST_PROGS),
                "train": p2_train,
                "val": p2_val,
                "test": p2_test,
            },
            "P3_ZeroShot": {
                "egset12": p3_eg12,
                "isolated_guitar_chords": p3_iso,
            },
            "train_aux": {
                "guitar_techs": aux_gt,
                "egfxset": aux_egfx,
                "all": sorted(aux_gt + aux_egfx),
            },
        },
        "guitarset_class_distribution": gs_class_dist,
        "clips": clips,
    }

    ok, audit_errors = audit_manifest_cleanroom(manifest)
    if not ok:
        raise RuntimeError("Cleanroom / split audit failed:\n" + "\n".join(audit_errors))
    if cross_corpus_near:
        raise RuntimeError(f"Cross-corpus Chromaprint near-duplicates detected: {cross_corpus_near[:5]}")

    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    # Keep file lightweight (< 6 MB) using compact JSON if pretty-printed exceeds budget
    pretty_text = json.dumps(manifest, indent=2) + "\n"
    if len(pretty_text.encode("utf-8")) <= 6 * 1024 * 1024:
        manifest_out.write_text(pretty_text, encoding="utf-8")
    else:
        manifest_out.write_text(json.dumps(manifest, separators=(",", ":")) + "\n", encoding="utf-8")

    if audit_out is not None and audit_out.exists():
        audit_log = json.loads(audit_out.read_text(encoding="utf-8"))
        audit_log["dedupe_summary"] = manifest["dedupe_summary"]
        audit_log["guitarset_annotation_sources"] = gs_class_dist["annotation_sources_count"]
        audit_log["guitarset_class_distribution"] = gs_class_dist
        audit_out.write_text(json.dumps(audit_log, indent=2) + "\n", encoding="utf-8")

    sz_mb = manifest_out.stat().st_size / (1024 * 1024)
    print(
        f"Wrote {manifest_out} ({sz_mb:.2f} MB) | clips={len(clips)} | "
        f"cross_corpus_dups=0 | audit_gate=PASS",
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build cleanroom split_manifest.json from cloud scratch audio")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("FRETCRAFT_DATA_RAW", "/tmp/data_raw")))
    parser.add_argument("--manifest-out", type=Path, default=Path("/kaggle/working/split_manifest.json"))
    parser.add_argument("--audit-out", type=Path, default=Path("/kaggle/working/phase02a_corpus_audit.json"))
    args = parser.parse_args()
    build_manifest(args.data_dir, args.manifest_out, args.audit_out)


if __name__ == "__main__":
    main()
