"""Cloudflare Pages `< 25 MiB` per-file audit & COOP/COEP-off verifier for `web/dist/`.

Usage:
    python scripts/audit_web_dist.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_DIR = ROOT / "web" / "dist"
CLOUDFLARE_MAX_FILE_BYTES = 25 * 1024 * 1024  # 25 MiB hard Cloudflare Pages per-file limit

FORBIDDEN_EXTS = {
    ".onnx",
    ".safetensors",
    ".pt",
    ".pth",
    ".bin",
    ".ckpt",
    ".wav",
    ".mp3",
    ".ogg",
    ".flac",
    ".sf2",
    ".sf3",
    ".sfz",
}

FORBIDDEN_COOP_COEP_RE = re.compile(
    r"^\s*(Cross-Origin-Opener-Policy|Cross-Origin-Embedder-Policy)\s*:",
    re.IGNORECASE | re.MULTILINE,
)


def audit_web_dist(dist_dir: Path = DIST_DIR) -> tuple[bool, dict]:
    errors: list[str] = []
    if not dist_dir.exists() or not dist_dir.is_dir():
        return False, {"errors": [f"web/dist directory not found: {dist_dir}"]}

    files: list[tuple[str, int]] = []
    total_bytes = 0
    oversized: list[dict] = []
    forbidden_found: list[str] = []

    for p in sorted(dist_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(dist_dir).as_posix()
        sz = p.stat().st_size
        total_bytes += sz
        files.append((rel, sz))

        if sz >= CLOUDFLARE_MAX_FILE_BYTES:
            oversized.append(
                {
                    "file": rel,
                    "size_bytes": sz,
                    "size_mib": round(sz / (1024 * 1024), 4),
                }
            )
            errors.append(
                f"File exceeds Cloudflare Pages 25 MiB limit: {rel} ({sz / (1024 * 1024):.2f} MiB)"
            )

        if p.suffix.lower() in FORBIDDEN_EXTS:
            forbidden_found.append(rel)
            errors.append(f"Forbidden binary/model/audio artifact leaked into web/dist/: {rel}")

    rel_set = {f[0] for f in files}
    required_exact = [
        "index.html",
        "_headers",
        "_redirects",
        "audio/pcm-capture-worklet.js",
    ]
    for req in required_exact:
        if req not in rel_set:
            errors.append(f"Missing required dist asset: {req}")

    if not any("fretcraft_wasm_bg" in rel and rel.endswith(".wasm") for rel in rel_set):
        errors.append("Missing compiled fretcraft_wasm_bg*.wasm asset in web/dist/")

    ort_wasms = [rel for rel in rel_set if "ort-wasm-simd-threaded" in rel and rel.endswith(".wasm")]
    if len(ort_wasms) != 1:
        errors.append(f"Expected exactly 1 ort-wasm-simd-threaded*.wasm asset in web/dist/, found {len(ort_wasms)}: {ort_wasms}")

    # Verify COOP/COEP headers are NOT forced on in _headers or index.html
    headers_path = dist_dir / "_headers"
    if headers_path.exists():
        hdr_text = headers_path.read_text(encoding="utf-8")
        if FORBIDDEN_COOP_COEP_RE.search(hdr_text):
            errors.append("COOP/COEP header is forbidden in web/dist/_headers (must stay OFF by default)")

    index_path = dist_dir / "index.html"
    if index_path.exists():
        html_text = index_path.read_text(encoding="utf-8")
        if re.search(r"Cross-Origin-(Opener|Embedder)-Policy", html_text, re.IGNORECASE):
            errors.append("COOP/COEP meta header found in web/dist/index.html")

    files_desc = sorted(files, key=lambda kv: kv[1], reverse=True)
    top5 = [
        {
            "file": rel,
            "size_bytes": sz,
            "size_mib": round(sz / (1024 * 1024), 4),
        }
        for rel, sz in files_desc[:5]
    ]

    report = {
        "dist_dir": str(dist_dir),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024 * 1024), 4),
        "max_allowed_file_mib": 25.0,
        "oversized_files": oversized,
        "forbidden_artifacts": forbidden_found,
        "coop_coep_disabled": not any("COOP/COEP" in e for e in errors),
        "top5_largest_files": top5,
        "passed": len(errors) == 0,
        "errors": errors,
    }
    return len(errors) == 0, report


def main() -> int:
    ok, report = audit_web_dist()
    print(json.dumps(report, indent=2))
    if not ok:
        print(f"CLOUDFLARE_DIST_AUDIT=FAIL ({len(report['errors'])} errors)", file=sys.stderr)
        return 1
    print(
        f"CLOUDFLARE_DIST_AUDIT=PASS (files={report['file_count']}, "
        f"total={report['total_mib']:.2f} MiB, max_file={report['top5_largest_files'][0]['size_mib']:.2f} MiB < 25 MiB, "
        f"COOP_COEP=OFF)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
