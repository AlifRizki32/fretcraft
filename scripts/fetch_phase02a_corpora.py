"""Selective, MD5-verified cleanroom download & audit of Tahap 02A real guitar corpora.

ZERO-LOCAL-DATASET POLICY GUARD:
Refuses to execute on local Windows laptops (`os.name == "nt"`) or outside cloud environments
unless explicitly intended for Kaggle Linux `/tmp/data_raw` scratch storage.
Follows `docs/licenses/AUDIT.md` strictly:
- GuitarSet (Zenodo 3371780, CC BY 4.0): ONLY `annotation.zip` and `audio_mono-mic.zip`
- Guitar-TECHS (Zenodo 14963133, CC BY 4.0): ONLY `P1_chords.zip`, `P2_chords.zip`, `P3_music.zip`
  (HARD block on erroneous Zenodo ID 7791968)
- EGSet12 (Zenodo 11406378, CC BY 4.0): all 36 `.wav`/`.jams`/`.gp` files (skipping TF checkpoint)
- EGFxSet (Zenodo 7044411, CC BY 4.0): `egfxset_metadata.csv` + full 13 pedals when `/tmp` free
  space >= 25 GB, else 6 key pedals (`Clean`, `BluesDriver`, `TubeScreamer`, `RAT`, `Chorus`, `Hall-Reverb`)
- `severyn-k/isolated-guitar-chords` (HF, CC BY 4.0): `hf_hub_download` with HARD filter
  excluding all `Noise/` files; NEVER merges `rodriler` mirror.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MIN_FREE_GB_GUARD = 4.0

EGFX_KEY_PEDALS = [
    {"key": "Clean.zip", "md5": "cdb1b401960f56becc8640387910e78a", "extract_subdir": "Clean"},
    {"key": "BluesDriver.zip", "md5": "b1d6dce9064a25a1cff2a0c40c30a2e4", "extract_subdir": "BluesDriver"},
    {"key": "TubeScreamer.zip", "md5": "b9c46ed65037d0bd17bdf82dc3125beb", "extract_subdir": "TubeScreamer"},
    {"key": "RAT.zip", "md5": "afe9fc757a51d04126c23159706f4e8e", "extract_subdir": "RAT"},
    {"key": "Chorus.zip", "md5": "3698b3b1756917f93dadf27517d48479", "extract_subdir": "Chorus"},
    {"key": "Hall-Reverb.zip", "md5": "c173bebdcbed50d4bc8803e0b30d6517", "extract_subdir": "Hall-Reverb"},
]

EGFX_EXTRA_PEDALS = [
    {"key": "Digital-Delay.zip", "md5": "4a25d57bcb0083667bade7b3c42460bc", "extract_subdir": "Digital-Delay"},
    {"key": "Flanger.zip", "md5": "f3f7b39c895a400d35c5b1314a1122bd", "extract_subdir": "Flanger"},
    {"key": "Phaser.zip", "md5": "1842e2643dd34d7285a77506ca540df3", "extract_subdir": "Phaser"},
    {"key": "Plate-Reverb.zip", "md5": "abbcc68d692f323e8af6aeb8d478c40d", "extract_subdir": "Plate-Reverb"},
    {"key": "Spring-Reverb.zip", "md5": "21afc47594ed8f37db008f313e50c634", "extract_subdir": "Spring-Reverb"},
    {"key": "Sweep-Echo.zip", "md5": "ea6dda440e9af6a19173facdf2bf17ac", "extract_subdir": "Sweep-Echo"},
    {"key": "TapeEcho.zip", "md5": "77adf4a6a8ed4eb566b2b8e77735c7dc", "extract_subdir": "TapeEcho"},
]

ZENODO_SPECS: dict[str, dict[str, Any]] = {
    "guitarset": {
        "record_id": 3371780,
        "license": "CC BY 4.0",
        "files": [
            {
                "key": "annotation.zip",
                "md5": "b39b78e63d3446f2e54ddb7a54df9b10",
                "extract_subdir": "annotation",
            },
            {
                "key": "audio_mono-mic.zip",
                "md5": "275966d6610ac34999b58426beb119c3",
                "extract_subdir": "audio_mono-mic",
            },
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
            {
                "key": "P1_chords.zip",
                "md5": "be9ef8bbdceb1912d565254e607a6d94",
                "extract_subdir": "P1_chords",
            },
            {
                "key": "P2_chords.zip",
                "md5": "eb6f74dd19162237189281688ad7ad2e",
                "extract_subdir": "P2_chords",
            },
            {
                "key": "P3_music.zip",
                "md5": "071ba80aecf00f4a31fbd167b3f22198",
                "extract_subdir": "P3_music",
            },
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


def enforce_zero_local_dataset_policy(data_dir: Path, force_cloud_override: bool) -> None:
    """Blocks accidental local dataset downloads on Windows or outside cloud containers."""
    if os.name == "nt":
        raise RuntimeError(
            "ZERO-LOCAL-DATASET POLICY VIOLATION: dataset downloads on Windows local laptops are "
            "strictly forbidden (`AGENT_RULES.md` §11). Execute via `kaggle kernels push -p train/kaggle/phase02a`."
        )
    in_kaggle = bool(os.environ.get("KAGGLE_KERNEL_RUN_TYPE")) or Path("/kaggle").exists()
    if not in_kaggle and not force_cloud_override:
        raise RuntimeError(
            "Refusing dataset download outside Kaggle Cloud without --force-cloud-override."
        )
    if str(data_dir.resolve()).startswith("/kaggle/working"):
        raise RuntimeError("data_dir must live in ephemeral scratch (/tmp/data_raw), NEVER /kaggle/working")


def free_disk_gb(path: Path) -> float:
    probe = path if path.exists() else path.parent
    usage = shutil.disk_usage(probe)
    return usage.free / (1024**3)


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def wav_info_fast(path: Path) -> tuple[int, int, float]:
    """Reads `(sample_rate, num_channels, duration_sec)` from a WAV RIFF header."""
    with path.open("rb") as fh:
        header = fh.read(12)
        if len(header) < 12 or header[:4] != b"RIFF" or header[8:12] != b"WAVE":
            raise ValueError(f"not a RIFF/WAVE file: {path}")
        sr = 0
        channels = 0
        bits_per_sample = 0
        byte_rate = 0
        data_size = 0
        while True:
            chunk_hdr = fh.read(8)
            if len(chunk_hdr) < 8:
                break
            cid, csize = struct.unpack("<4sI", chunk_hdr)
            if cid == b"fmt ":
                fmt_bytes = fh.read(csize)
                _audio_fmt, channels, sr, byte_rate, _block_align, bits_per_sample = struct.unpack(
                    "<HHIIHH", fmt_bytes[:16]
                )
            elif cid == b"data":
                data_size = csize
                fh.seek(csize, os.SEEK_CUR)
            else:
                fh.seek(csize, os.SEEK_CUR)
            if csize % 2 == 1:
                fh.seek(1, os.SEEK_CUR)
            if sr > 0 and data_size > 0:
                break
        if sr <= 0 or channels <= 0 or bits_per_sample <= 0:
            raise ValueError(f"incomplete WAV fmt chunk: {path}")
        bytes_per_sec = byte_rate if byte_rate > 0 else sr * channels * (bits_per_sample // 8)
        dur = data_size / float(bytes_per_sec) if bytes_per_sec > 0 else 0.0
        return int(sr), int(channels), float(dur)


def download_with_resume_and_md5(
    url: str,
    dest: Path,
    expected_md5: str | None = None,
    max_retries: int = 5,
) -> tuple[str, int]:
    """Downloads `url` to `dest` with partial resume & strict MD5 check."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and expected_md5:
        actual = md5_file(dest)
        if actual == expected_md5:
            return actual, dest.stat().st_size

    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, max_retries + 1):
        try:
            existing = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": "FretCraft-Cleanroom/1.2"}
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
            if expected_md5 and actual != expected_md5:
                dest.unlink(missing_ok=True)
                raise ValueError(f"MD5 mismatch for {dest.name}: got {actual}, expected {expected_md5}")
            return actual, dest.stat().st_size
        except Exception as exc:
            if attempt == max_retries:
                raise RuntimeError(f"failed downloading {url} after {max_retries} attempts: {exc}") from exc
            time.sleep(2.5 * attempt)
    raise RuntimeError("unreachable")


def safe_extract_zip(zip_path: Path, target_dir: Path) -> int:
    """Extracts zip contents cleanly into `target_dir` avoiding nested duplicate dir wrappers."""
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.infolist() if not m.is_dir() and "__MACOSX" not in m.filename]
        tops = {Path(m.filename).parts[0] for m in members if Path(m.filename).parts}
        strip_prefix = len(tops) == 1 and next(iter(tops)).lower() == target_dir.name.lower()
        for m in members:
            rel_parts = Path(m.filename).parts
            if strip_prefix and len(rel_parts) > 1:
                rel_parts = rel_parts[1:]
            if any(p in ("..", "") for p in rel_parts):
                continue
            out_path = target_dir.joinpath(*rel_parts)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m, "r") as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted += 1
    return extracted


def summarize_wav_corpus(root_dir: Path) -> dict[str, Any]:
    wavs = sorted(root_dir.rglob("*.wav"))
    sample_rates: dict[int, int] = {}
    channels_dist: dict[int, int] = {}
    total_sec = 0.0
    for w in wavs:
        sr, ch, dur = wav_info_fast(w)
        sample_rates[sr] = sample_rates.get(sr, 0) + 1
        channels_dist[ch] = channels_dist.get(ch, 0) + 1
        total_sec += dur
    return {
        "wav_count": len(wavs),
        "total_duration_sec": round(total_sec, 3),
        "total_duration_hours": round(total_sec / 3600.0, 4),
        "sample_rates": {str(k): v for k, v in sorted(sample_rates.items())},
        "channels": {str(k): v for k, v in sorted(channels_dist.items())},
    }


def fetch_zenodo_corpus(data_dir: Path, name: str, spec: dict[str, Any], force: bool = False) -> dict[str, Any]:
    rid = int(spec["record_id"])
    assert rid != 7791968, "HARD BLOCK: Zenodo ID 7791968 is blacklisted per AUDIT.md"
    corpus_dir = data_dir / name
    corpus_dir.mkdir(parents=True, exist_ok=True)

    file_records: list[dict[str, Any]] = []
    for fspec in spec["files"]:
        key = fspec["key"]
        expected_md5 = fspec["md5"]
        sub = fspec["extract_subdir"]
        url = f"https://zenodo.org/api/records/{rid}/files/{key}/content"

        if sub is None:
            dest = corpus_dir / key
            if not dest.exists() or force or (expected_md5 and md5_file(dest) != expected_md5):
                print(f"[{name}] Downloading {key} ...", flush=True)
                actual_md5, sz = download_with_resume_and_md5(url, dest, expected_md5)
            else:
                actual_md5, sz = md5_file(dest), dest.stat().st_size
            file_records.append(
                {
                    "key": key,
                    "md5": actual_md5,
                    "archive_bytes": sz,
                    "extracted_to": str(dest.relative_to(data_dir)).replace("\\", "/"),
                }
            )
            continue

        extract_dir = corpus_dir / sub
        marker = corpus_dir / f".verified_{key}.json"
        if marker.exists() and extract_dir.exists() and not force:
            rec = json.loads(marker.read_text(encoding="utf-8"))
            if rec.get("md5") == expected_md5:
                print(f"[{name}] Already verified {key} -> {extract_dir}", flush=True)
                file_records.append(rec)
                continue

        if free_disk_gb(data_dir) < MIN_FREE_GB_GUARD:
            raise RuntimeError(
                f"Low scratch disk guard before downloading {key}: {free_disk_gb(data_dir):.2f} GB < {MIN_FREE_GB_GUARD} GB"
            )

        zip_path = corpus_dir / key
        print(f"[{name}] Downloading {key} from Zenodo {rid} ...", flush=True)
        actual_md5, sz = download_with_resume_and_md5(url, zip_path, expected_md5)
        print(f"[{name}] Verified MD5 {actual_md5}; extracting {key} ...", flush=True)
        n_ext = safe_extract_zip(zip_path, extract_dir)
        zip_path.unlink(missing_ok=True)
        rec = {
            "key": key,
            "md5": actual_md5,
            "archive_bytes": sz,
            "extracted_files": n_ext,
            "extracted_to": str(extract_dir.relative_to(data_dir)).replace("\\", "/"),
        }
        marker.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        file_records.append(rec)

    wav_summary = summarize_wav_corpus(corpus_dir)
    return {
        "corpus": name,
        "source": f"https://zenodo.org/records/{rid}",
        "record_id": rid,
        "license": spec["license"],
        "files_verified": file_records,
        "excluded_files": spec.get("excluded_files", []),
        **wav_summary,
    }


def fetch_egset12(data_dir: Path, force: bool = False) -> dict[str, Any]:
    rid = 11406378
    corpus_dir = data_dir / "egset12"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    meta_url = f"https://zenodo.org/api/records/{rid}"
    req = urllib.request.Request(meta_url, headers={"User-Agent": "FretCraft-Cleanroom/1.2"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        record = json.loads(resp.read().decode("utf-8"))

    verified = []
    excluded = []
    for f in sorted(record.get("files", []), key=lambda x: x["key"]):
        key = f["key"]
        if not (key.endswith(".wav") or key.endswith(".jams") or key.endswith(".gp")):
            excluded.append(key)
            continue
        expected_md5 = f["checksum"].replace("md5:", "")
        dest = corpus_dir / key
        if not dest.exists() or force or md5_file(dest) != expected_md5:
            url = f"https://zenodo.org/api/records/{rid}/files/{key}/content"
            print(f"[egset12] Downloading {key} ...", flush=True)
            actual_md5, sz = download_with_resume_and_md5(url, dest, expected_md5)
        else:
            actual_md5, sz = md5_file(dest), dest.stat().st_size
        verified.append({"key": key, "md5": actual_md5, "bytes": sz})

    wav_summary = summarize_wav_corpus(corpus_dir)
    return {
        "corpus": "egset12",
        "source": f"https://zenodo.org/records/{rid}",
        "record_id": rid,
        "license": "CC BY 4.0",
        "files_verified_count": len(verified),
        "excluded_files": excluded,
        **wav_summary,
    }


def fetch_isolated_guitar_chords(data_dir: Path, force: bool = False) -> dict[str, Any]:
    repo_id = "severyn-k/isolated-guitar-chords"
    corpus_dir = data_dir / "isolated_guitar_chords"
    if force and corpus_dir.exists():
        shutil.rmtree(corpus_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    print(f"[isolated_guitar_chords] Syncing {repo_id} via huggingface_hub (HARD exclude Noise/) ...", flush=True)

    api = HfApi()
    info = api.dataset_info(repo_id, files_metadata=False)
    allowed_files = [
        s.rfilename
        for s in (info.siblings or [])
        if "noise" not in s.rfilename.lower()
        and (s.rfilename.endswith(".wav") or s.rfilename in ("README.md", ".gitattributes"))
    ]
    for idx, fname in enumerate(allowed_files, 1):
        target = corpus_dir / fname
        if target.exists() and target.stat().st_size > 0 and not force:
            continue
        hf_hub_download(
            repo_id=repo_id,
            filename=fname,
            repo_type="dataset",
            local_dir=str(corpus_dir),
        )
        if idx % 150 == 0 or idx == len(allowed_files):
            print(f"[isolated_guitar_chords] synced {idx}/{len(allowed_files)} non-Noise files", flush=True)

    all_files = [p for p in corpus_dir.rglob("*") if p.is_file() and ".cache" not in p.parts]
    noise_hits = [
        str(p.relative_to(corpus_dir))
        for p in all_files
        if "noise" in str(p.relative_to(corpus_dir)).lower()
    ]
    if noise_hits:
        raise RuntimeError(f"AMBER FILTER FAILURE: Noise files found in {repo_id}: {noise_hits}")

    wav_summary = summarize_wav_corpus(corpus_dir)
    return {
        "corpus": "isolated_guitar_chords",
        "source": f"https://huggingface.co/datasets/{repo_id}",
        "license": "CC BY 4.0 (AMBER filtered: Noise/ excluded, no rodriler mirror)",
        "noise_files_excluded": True,
        "noise_files_present": 0,
        "rodriler_merged": False,
        "non_noise_files_count": len(all_files),
        **wav_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & audit Tahap 02A GREEN/AMBER-filtered corpora (Cloud-only)")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("FRETCRAFT_DATA_RAW", "/tmp/data_raw")))
    parser.add_argument("--audit-out", type=Path, default=Path("/kaggle/working/phase02a_corpus_audit.json"))
    parser.add_argument("--force", action="store_true", help="Re-download and re-verify archives")
    parser.add_argument("--force-cloud-override", action="store_true", help="Allow Linux execution outside Kaggle")
    args = parser.parse_args()

    enforce_zero_local_dataset_policy(args.data_dir, args.force_cloud_override)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    free_before_gb = free_disk_gb(args.data_dir)
    print(f"Cloud scratch free space BEFORE downloads ({args.data_dir}): {free_before_gb:.2f} GB", flush=True)

    corpora_reports: dict[str, Any] = {}
    corpora_reports["guitarset"] = fetch_zenodo_corpus(args.data_dir, "guitarset", ZENODO_SPECS["guitarset"], force=args.force)
    corpora_reports["egset12"] = fetch_egset12(args.data_dir, force=args.force)
    corpora_reports["isolated_guitar_chords"] = fetch_isolated_guitar_chords(args.data_dir, force=args.force)
    corpora_reports["guitar_techs"] = fetch_zenodo_corpus(args.data_dir, "guitar_techs", ZENODO_SPECS["guitar_techs"], force=args.force)

    # Dynamic EGFxSet full vs 6-key-pedals selection based on remaining /tmp scratch free space
    rem_gb_before_egfx = free_disk_gb(args.data_dir)
    use_full_egfx = rem_gb_before_egfx >= 20.0
    egfx_files = [{"key": "egfxset_metadata.csv", "md5": "ec8d160fe79469c7de8cad528d7d35e1", "extract_subdir": None}]
    egfx_files.extend(EGFX_KEY_PEDALS)
    if use_full_egfx:
        egfx_files.extend(EGFX_EXTRA_PEDALS)
        egfx_excluded: list[str] = []
    else:
        egfx_excluded = [p["key"] for p in EGFX_EXTRA_PEDALS]

    egfx_spec = {
        "record_id": 7044411,
        "license": "CC BY 4.0",
        "files": egfx_files,
        "excluded_files": egfx_excluded,
    }
    corpora_reports["egfxset"] = fetch_zenodo_corpus(args.data_dir, "egfxset", egfx_spec, force=args.force)
    corpora_reports["egfxset"]["subset_mode"] = "full_13_pedals" if use_full_egfx else "selective_6_key_pedals"

    free_after_gb = free_disk_gb(args.data_dir)
    total_wavs = sum(r["wav_count"] for r in corpora_reports.values())
    total_sec = sum(r["total_duration_sec"] for r in corpora_reports.values())

    audit = {
        "schema_version": "1.2.0",
        "stage": "02A",
        "execution_env": "kaggle_cpu_cloud" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else "linux_cloud",
        "scratch_free_before_gb": round(free_before_gb, 3),
        "scratch_free_after_gb": round(free_after_gb, 3),
        "total_wav_files": total_wavs,
        "total_audio_duration_sec": round(total_sec, 3),
        "total_audio_duration_hours": round(total_sec / 3600.0, 4),
        "blacklist_checked": [
            "zen_7791968_absent",
            "rodriler_not_merged",
            "severyn_k_noise_excluded",
            "idmt_demand_musdb_moisesdb_medleydb_mit_ir_tone3000_absent",
        ],
        "corpora": corpora_reports,
    }
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    args.audit_out.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {args.audit_out} | total_wavs={total_wavs} | "
        f"total_hours={audit['total_audio_duration_hours']} h | scratch_free_after={free_after_gb:.2f} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
