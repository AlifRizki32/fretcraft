"""Builds and pushes the lightweight code bundle (`< 2 MB`) to `johndoee32/fretcraft-code-bundle`.

Follows RFC-0003 (Zero-Local-Dataset + Thin Runner/Dispatcher):
- Bundles ONLY `Cargo.toml`, `Cargo.lock`, `crates/{fretcraft-core,fretcraft-py}` sources,
  `python/`, `train/`, `shared/chord_vocab.json`, `shared/LOCKS.json`, `kaggle_stage_mode.txt`, and `git_commit.txt`.
- Browser-only `crates/fretcraft-wasm` and browser-only `fretcraft-core` modules
  (`two_stage.rs`, `live_smoother.rs`, `studio_decoder.rs`) are excluded from staged Kaggle bundles
  (staged `Cargo.toml` drops `fretcraft-wasm`; staged `crates/fretcraft-core/src/lib.rs` drops
  their `pub mod`/`pub use` entries).
- Rust `#[cfg(test)] mod tests` blocks are stripped from staged sources (cloud build never runs Rust unit tests).
- Scans strictly for zero secrets/tokens (`KGAT_`, `hf_`, `.env*`, `kaggle.json`) and zero audio/binaries.
- Pushes via `kaggle datasets version --dir-mode zip` (or `create --dir-mode zip` on first push).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
STAGE_DIR = ROOT / ".tools" / "code_bundle_stage"
DATASET_ID = "johndoee32/fretcraft-code-bundle"
DATASET_TITLE = "FretCraft Code Bundle"
MAX_BUNDLE_BYTES = 2 * 1024 * 1024  # Hard < 2 MB limit

FORBIDDEN_EXTS = {
    ".wav", ".mp3", ".ogg", ".flac", ".jams", ".zip", ".tar", ".gz",
    ".sf2", ".sf3", ".sfz", ".npz", ".npy", ".h5", ".parquet",
    ".pyd", ".so", ".dll", ".dylib", ".wasm", ".whl", ".pt", ".pth", ".onnx", ".bin", ".ckpt",
}
TOKEN_RE = re.compile(r"(KGAT_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,})")
SECRET_NAME_RE = re.compile(r"(\.env|kaggle\.json|secret|token)", re.I)
RUST_TEST_MOD_RE = re.compile(r"(?m)^#\[cfg\(test\)\]\r?\nmod tests \{[ \t]*\r?$")
PUB_USE_TWO_STAGE_RE = re.compile(r"(?ms)^pub use two_stage::\{.*?\};[ \t]*\r?\n")
PUB_USE_STUDIO_DECODER_RE = re.compile(r"(?ms)^pub use studio_decoder::\{.*?\};[ \t]*\r?\n")
BROWSER_ONLY_CORE_MODULES = ("two_stage.rs", "live_smoother.rs", "studio_decoder.rs")
EXCLUDE_LOCAL_ONLY_FILES = {
    "build_code_bundle.py",
    "generate_paper_figures.py",
    "stat_tests_phase045.py",
    "diagnose_player_variance.py",
    "verify_hf_cdn_and_bench.py",
    # Historical Stage 02A/02B CPU ingest/curation scripts (unused during GPU training & ONNX export)
    "build_02b_shards.py",
    "stage_02a_analyze.py",
    "ingest_02a_corpora.py",
    "relabel_02b_performed.py",
    "pcp_baseline.py",
}


def kaggle_exe() -> str:
    venv_k = ROOT / ".venv" / ("Scripts" if sys.platform == "win32" else "bin") / (
        "kaggle.exe" if sys.platform == "win32" else "kaggle"
    )
    return str(venv_k) if venv_k.exists() else "kaggle"


def git_head_sha() -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def strip_rust_cfg_test_module(text: str) -> str:
    """Strips a trailing rustfmt-indented `#[cfg(test)] mod tests { ... }` block if present."""
    match = RUST_TEST_MOD_RE.search(text)
    if not match:
        return text
    rest_lines = text[match.end() :].splitlines()
    non_blank = [i for i, line in enumerate(rest_lines) if line.strip() != ""]
    if not non_blank:
        return text
    last_idx = non_blank[-1]
    if rest_lines[last_idx].rstrip(" \t\r") != "}":
        return text
    for idx in non_blank[:-1]:
        if not rest_lines[idx][0].isspace():
            return text
    return text[: match.start()].rstrip() + "\n"


def copy_clean_tree(
    src_dir: Path,
    dst_dir: Path,
    allowed_exts: set[str],
    strip_rust_tests: bool = False,
) -> None:
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file():
            continue
        parts = set(p.parts)
        if {"__pycache__", "target", "pkg", "pkg-node", "pkg-web", ".pytest_cache"} & parts:
            continue
        if p.name in EXCLUDE_LOCAL_ONLY_FILES:
            continue
        if p.suffix.lower() not in allowed_exts and p.name not in ("Cargo.toml", "pyproject.toml"):
            continue
        rel = p.relative_to(src_dir)
        out = dst_dir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if strip_rust_tests and p.suffix.lower() == ".rs":
            with p.open("r", encoding="utf-8", newline="") as fh:
                raw = fh.read()
            cleaned = strip_rust_cfg_test_module(raw)
            with out.open("w", encoding="utf-8", newline="") as fh:
                fh.write(cleaned)
        else:
            shutil.copy2(p, out)


def stage_bundle(mode: str | None = None) -> tuple[Path, int]:
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Root Cargo workspace manifests (drop browser-only `crates/fretcraft-wasm` from staged Cargo.toml)
    for fname in ("Cargo.toml", "Cargo.lock"):
        shutil.copy2(ROOT / fname, STAGE_DIR / fname)
    staged_cargo = STAGE_DIR / "Cargo.toml"
    cargo_lines = staged_cargo.read_text(encoding="utf-8").splitlines(keepends=True)
    filtered_cargo = "".join(
        line for line in cargo_lines if '"crates/fretcraft-wasm"' not in line
    )
    assert "fretcraft-wasm" not in filtered_cargo, (
        "Staged Cargo.toml must not reference browser-only fretcraft-wasm"
    )
    with staged_cargo.open("w", encoding="utf-8", newline="") as fh:
        fh.write(filtered_cargo)

    # 2. Rust crates (source + manifests only; no Golden Vector tests/examples or browser wasm crate in cloud build)
    for crate in ("fretcraft-core", "fretcraft-py"):
        c_src = ROOT / "crates" / crate
        c_dst = STAGE_DIR / "crates" / crate
        c_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(c_src / "Cargo.toml", c_dst / "Cargo.toml")
        if (c_src / "pyproject.toml").exists():
            shutil.copy2(c_src / "pyproject.toml", c_dst / "pyproject.toml")
        copy_clean_tree(c_src / "src", c_dst / "src", {".rs"}, strip_rust_tests=True)

    # Drop browser-only modules (`two_stage.rs`, `live_smoother.rs`, `studio_decoder.rs`) from staged `fretcraft-core`
    core_src_dst = STAGE_DIR / "crates" / "fretcraft-core" / "src"
    for mod_fname in BROWSER_ONLY_CORE_MODULES:
        mod_path = core_src_dst / mod_fname
        if mod_path.exists():
            mod_path.unlink()
    staged_lib_rs = core_src_dst / "lib.rs"
    with staged_lib_rs.open("r", encoding="utf-8", newline="") as fh:
        lib_raw = fh.read()
    lib_clean = PUB_USE_TWO_STAGE_RE.sub("", lib_raw)
    lib_clean = PUB_USE_STUDIO_DECODER_RE.sub("", lib_clean)
    lib_clean = "".join(
        line
        for line in lib_clean.splitlines(keepends=True)
        if line.strip() not in ("pub mod two_stage;", "pub mod live_smoother;", "pub mod studio_decoder;")
    )
    assert (
        "two_stage" not in lib_clean
        and "live_smoother" not in lib_clean
        and "studio_decoder" not in lib_clean
    ), (
        "Staged fretcraft-core/src/lib.rs must not reference browser-only two_stage, live_smoother, or studio_decoder"
    )
    with staged_lib_rs.open("w", encoding="utf-8", newline="") as fh:
        fh.write(lib_clean)

    # 3. Python & train modules
    copy_clean_tree(ROOT / "python", STAGE_DIR / "python", {".py"})
    copy_clean_tree(ROOT / "train", STAGE_DIR / "train", {".py", ".json", ".txt"})

    # 4. Shared contracts (chord_vocab.json, LOCKS.json, and compacted split_manifest.json if present)
    (STAGE_DIR / "shared").mkdir(parents=True, exist_ok=True)
    for sf in ("chord_vocab.json", "LOCKS.json"):
        shutil.copy2(ROOT / "shared" / sf, STAGE_DIR / "shared" / sf)
    manifest_src = ROOT / "shared" / "split_manifest.json"
    if manifest_src.exists():
        manifest_obj = json.loads(manifest_src.read_text(encoding="utf-8"))
        (STAGE_DIR / "shared" / "split_manifest.json").write_text(
            json.dumps(manifest_obj, separators=(",", ":")),
            encoding="utf-8",
        )

    # 5. Stage mode & git commit pin
    stage_mode_file = ROOT / "train" / "kaggle" / "kaggle_stage_mode.txt"
    active_mode = (mode or stage_mode_file.read_text(encoding="utf-8")).strip()
    (STAGE_DIR / "kaggle_stage_mode.txt").write_text(active_mode + "\n", encoding="utf-8")
    (STAGE_DIR / "train" / "kaggle" / "kaggle_stage_mode.txt").write_text(
        active_mode + "\n", encoding="utf-8"
    )
    (STAGE_DIR / "git_commit.txt").write_text(git_head_sha() + "\n", encoding="utf-8")

    # 6. Security & size audit before writing dataset-metadata.json
    total_bytes = 0
    for f in STAGE_DIR.rglob("*"):
        if not f.is_file():
            continue
        assert not SECRET_NAME_RE.search(f.name), f"Forbidden secret filename in bundle: {f}"
        assert f.suffix.lower() not in FORBIDDEN_EXTS, f"Forbidden binary/audio ext in bundle: {f}"
        total_bytes += f.stat().st_size
        txt = f.read_text(encoding="utf-8", errors="ignore")
        assert not TOKEN_RE.search(txt), f"Active token pattern detected in bundle file: {f}"

    assert total_bytes < MAX_BUNDLE_BYTES, (
        f"Bundle size {total_bytes} B exceeds 2 MB limit ({MAX_BUNDLE_BYTES} B)"
    )

    meta = {
        "title": DATASET_TITLE,
        "id": DATASET_ID,
        "licenses": [{"name": "MIT"}],
    }
    (STAGE_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return STAGE_DIR, total_bytes


def dataset_exists() -> bool:
    proc = subprocess.run(
        [kaggle_exe(), "datasets", "status", DATASET_ID],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and "ready" in (proc.stdout or "").lower() or (
        proc.returncode == 0 and bool((proc.stdout or "").strip())
    )


def push_bundle(
    mode: str | None = None,
    message: str = "Update FretCraft code bundle",
    dry_run: bool = False,
    skip_finishing_gate: bool = False,
) -> None:
    try:
        stage_path, total_bytes = stage_bundle(mode=mode)
        active_mode = (stage_path / "kaggle_stage_mode.txt").read_text(encoding="utf-8").strip()
        print(
            f"Staged clean code bundle ({total_bytes / 1024:.1f} KB < 2048 KB) | "
            f"mode={active_mode} | SECURITY_CHECK=PASS"
        )
        if dry_run:
            return

        if not skip_finishing_gate:
            gate_script = ROOT / "scripts" / "pre_cloud_finishing_gate.py"
            print("Running mandatory Pre-Cloud Finishing Gate before Kaggle upload...", flush=True)
            gate_proc = subprocess.run(
                [sys.executable, str(gate_script), "--skip-bundle-dry-run"],
                cwd=ROOT,
                check=False,
            )
            if gate_proc.returncode != 0:
                raise RuntimeError("Pre-Cloud Finishing Gate FAILED! Aborting Kaggle code bundle upload.")

        exists = dataset_exists()
        if exists:
            cmd = [
                kaggle_exe(),
                "datasets",
                "version",
                "-p",
                str(stage_path),
                "-m",
                f"{message} (mode={active_mode})",
                "--dir-mode",
                "zip",
            ]
        else:
            cmd = [
                kaggle_exe(),
                "datasets",
                "create",
                "-p",
                str(stage_path),
                "--dir-mode",
                "zip",
            ]
        proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
        print(proc.stdout.strip())
        if proc.returncode != 0:
            # If status check raced or dataset already existed, retry with `version`
            if not exists and "already" in (proc.stdout + proc.stderr).lower():
                cmd_v = [
                    kaggle_exe(),
                    "datasets",
                    "version",
                    "-p",
                    str(stage_path),
                    "-m",
                    f"{message} (mode={active_mode})",
                    "--dir-mode",
                    "zip",
                ]
                proc = subprocess.run(cmd_v, text=True, capture_output=True, check=False)
                print(proc.stdout.strip())
            if proc.returncode != 0:
                raise RuntimeError(f"Kaggle dataset push failed: {proc.stdout}\n{proc.stderr}")
    finally:
        if STAGE_DIR.exists():
            shutil.rmtree(STAGE_DIR, ignore_errors=True)
        tools_dir = STAGE_DIR.parent
        if tools_dir.exists():
            try:
                tools_dir.rmdir()
            except OSError:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & push johndoee32/fretcraft-code-bundle")
    parser.add_argument("--mode", type=str, default=None, help="Override kaggle_stage_mode.txt")
    parser.add_argument("--message", type=str, default="Sync FretCraft code bundle")
    parser.add_argument("--dry-run", action="store_true", help="Stage and audit locally without uploading")
    parser.add_argument("--skip-finishing-gate", action="store_true", help="Bypass Pre-Cloud Finishing Gate (emergency only)")
    args = parser.parse_args()
    push_bundle(
        mode=args.mode,
        message=args.message,
        dry_run=args.dry_run,
        skip_finishing_gate=args.skip_finishing_gate,
    )


if __name__ == "__main__":
    main()
