"""Unit and staging tests for `train/kaggle/build_code_bundle.py` Rust test-module stripping."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUNDLE_SCRIPT = ROOT / "train" / "kaggle" / "build_code_bundle.py"


def _load_bundle_module():
    spec = importlib.util.spec_from_file_location("build_code_bundle", BUNDLE_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_strip_rust_cfg_test_module_strips_trailing_test_mod_with_brace_literal() -> None:
    mod = _load_bundle_module()
    src = (
        "pub fn keep_me() -> usize {\n"
        "    42\n"
        "}\n\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    use super::*;\n"
        "    #[test]\n"
        '    fn t() { let s = "{"; }\n'
        "}\n"
    )
    cleaned = mod.strip_rust_cfg_test_module(src)
    assert "mod tests" not in cleaned
    assert "pub fn keep_me()" in cleaned
    assert cleaned.endswith("}\n")


def test_strip_rust_cfg_test_module_keeps_file_when_item_follows_test_mod() -> None:
    mod = _load_bundle_module()
    src = (
        "pub fn before() {}\n\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    #[test]\n"
        "    fn t() {}\n"
        "}\n\n"
        "pub fn after() {}\n"
    )
    assert mod.strip_rust_cfg_test_module(src) == src


def test_stage_bundle_under_2mb_and_strips_staged_tests_without_touching_repo() -> None:
    mod = _load_bundle_module()
    stage_dir = mod.STAGE_DIR
    try:
        staged_path, total_bytes = mod.stage_bundle()
        assert staged_path == stage_dir
        assert total_bytes < mod.MAX_BUNDLE_BYTES, (
            f"Staged bundle {total_bytes} B must stay < {mod.MAX_BUNDLE_BYTES} B"
        )
        assert total_bytes <= mod.MAX_BUNDLE_BYTES - 48 * 1024, (
            f"Staged bundle {total_bytes} B must retain >= 48 KiB headroom below 2 MiB"
        )
        assert not (staged_path / "crates" / "fretcraft-wasm").exists(), (
            "Browser-only crates/fretcraft-wasm must be excluded from Kaggle bundle"
        )
        staged_cargo = (staged_path / "Cargo.toml").read_text(encoding="utf-8")
        assert "fretcraft-wasm" not in staged_cargo
        staged_core_src = staged_path / "crates" / "fretcraft-core" / "src"
        assert not (staged_core_src / "two_stage.rs").exists(), (
            "Browser-only two_stage.rs must be excluded from Kaggle bundle"
        )
        assert not (staged_core_src / "live_smoother.rs").exists(), (
            "Browser-only live_smoother.rs must be excluded from Kaggle bundle"
        )
        assert not (staged_core_src / "studio_decoder.rs").exists(), (
            "Browser-only studio_decoder.rs must be excluded from Kaggle bundle"
        )
        staged_lib = (staged_core_src / "lib.rs").read_text(encoding="utf-8")
        assert "two_stage" not in staged_lib
        assert "live_smoother" not in staged_lib
        assert "studio_decoder" not in staged_lib
        for excluded_script in (
            "build_02b_shards.py",
            "stage_02a_analyze.py",
            "ingest_02a_corpora.py",
            "relabel_02b_performed.py",
            "pcp_baseline.py",
        ):
            assert not list(staged_path.rglob(excluded_script)), (
                f"Historical script {excluded_script} must be excluded from Kaggle bundle"
            )

        staged_vit = (staged_core_src / "viterbi.rs").read_text(encoding="utf-8")
        assert "mod tests {" not in staged_vit
        assert "pub struct LiveDecoder" in staged_vit

        repo_vit = (ROOT / "crates" / "fretcraft-core" / "src" / "viterbi.rs").read_text(
            encoding="utf-8"
        )
        assert "mod tests {" in repo_vit

        repo_ts = (ROOT / "crates" / "fretcraft-core" / "src" / "two_stage.rs").read_text(
            encoding="utf-8"
        )
        assert "mod tests {" in repo_ts
    finally:
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
        tools_dir = stage_dir.parent
        if tools_dir.exists():
            try:
                tools_dir.rmdir()
            except OSError:
                pass
