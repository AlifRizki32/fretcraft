"""Tests for Stage 06A web studio build audit & Cloudflare Pages `< 25 MiB` contract."""

from __future__ import annotations

from pathlib import Path

from scripts.audit_web_dist import CLOUDFLARE_MAX_FILE_BYTES, audit_web_dist

ROOT = Path(__file__).resolve().parent.parent


def test_audit_web_dist_passes_cloudflare_pages_and_no_coop_coep() -> None:
    dist_dir = ROOT / "web" / "dist"
    assert dist_dir.exists(), "Run `pnpm --dir web run build` before testing dist audit"
    ok, report = audit_web_dist(dist_dir)
    assert ok, f"Cloudflare dist audit failed: {report['errors']}"
    assert report["oversized_files"] == []
    assert report["forbidden_artifacts"] == []
    assert report["coop_coep_disabled"] is True
    assert report["top5_largest_files"][0]["size_bytes"] < CLOUDFLARE_MAX_FILE_BYTES


def test_audit_web_dist_rejects_coop_coep_headers(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("<html></html>", encoding="utf-8")
    (tmp_path / "_redirects").write_text("/* /index.html 200\n", encoding="utf-8")
    (tmp_path / "_headers").write_text(
        "/*\n  Cross-Origin-Opener-Policy: same-origin\n  Cross-Origin-Embedder-Policy: require-corp\n",
        encoding="utf-8",
    )
    (tmp_path / "audio").mkdir()
    (tmp_path / "audio" / "pcm-capture-worklet.js").write_text("// worklet", encoding="utf-8")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "fretcraft_wasm_bg-test.wasm").write_bytes(b"\x00asm")
    (tmp_path / "assets" / "ort-wasm-simd-threaded-test.wasm").write_bytes(b"\x00asm")

    ok, report = audit_web_dist(tmp_path)
    assert not ok
    assert report["coop_coep_disabled"] is False
    assert any("COOP/COEP" in err for err in report["errors"])
