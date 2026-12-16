"""Documentation relative-link and benchmark JSON hygiene checks (Stage 06J / RFC-0012)."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MD_LINK_RE = re.compile(r"(?<!!)\[[^\]]+\]\(([^)]+)\)")


def _iter_doc_files() -> list[Path]:
    files: list[Path] = []
    exp_log = ROOT / "docs" / "paper" / "EXPERIMENT_LOG.md"
    if exp_log.exists():
        files.append(exp_log)
    files.extend(sorted((ROOT / "docs" / "decisions").glob("*.md")))
    files.extend(sorted((ROOT / "docs" / "paper" / "06_web_benchmark").glob("*.md")))
    return files


def test_markdown_relative_links_exist() -> None:
    broken: list[str] = []
    for md_path in _iter_doc_files():
        text = md_path.read_text(encoding="utf-8")
        # Strip fenced code blocks to avoid false positives on code examples
        cleaned = re.sub(r"```[\s\S]*?```", "", text)
        for match in MD_LINK_RE.finditer(cleaned):
            raw_target = match.group(1).strip()
            if raw_target.startswith("<") and raw_target.endswith(">"):
                raw_target = raw_target[1:-1].strip()
            # Drop optional title suffix: (path "title")
            target = raw_target.split()[0]
            if (
                not target
                or target.startswith("#")
                or target.startswith("http://")
                or target.startswith("https://")
                or target.startswith("mailto:")
            ):
                continue
            target_no_frag = target.split("#", 1)[0].split("?", 1)[0]
            if not target_no_frag:
                continue
            resolved = (md_path.parent / target_no_frag).resolve()
            if not resolved.exists():
                rel_md = md_path.relative_to(ROOT).as_posix()
                broken.append(f"{rel_md} -> {raw_target}")
    assert not broken, "Broken relative markdown links:\n" + "\n".join(broken)


def test_web_benchmark_jsons_parse_cleanly() -> None:
    bench_dir = ROOT / "docs" / "paper" / "06_web_benchmark"
    json_files = sorted(bench_dir.glob("*.json"))
    assert json_files, "Expected benchmark JSON files under docs/paper/06_web_benchmark"
    for jf in json_files:
        parsed = json.loads(jf.read_text(encoding="utf-8"))
        assert isinstance(parsed, (dict, list)), f"Unexpected JSON root in {jf.name}"
