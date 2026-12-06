"""Integration checks verifying cloud-pulled Tahap 02A artifacts (`split_manifest.json`, corpus audit, baseline PCP)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train" / "eval"))

from audit_gate import BLACKLIST_PATTERNS, audit_manifest_cleanroom  # noqa: E402


def test_split_manifest_cleanroom_disjoint_and_rfc0003_policies() -> None:
    manifest_path = ROOT / "shared" / "split_manifest.json"
    audit_path = ROOT / "docs" / "paper" / "logs" / "phase02a_corpus_audit.json"
    assert manifest_path.exists(), "shared/split_manifest.json missing"
    assert audit_path.exists(), "docs/paper/logs/phase02a_corpus_audit.json missing"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ok, errors = audit_manifest_cleanroom(manifest)
    assert ok, "Cleanroom audit failed:\n" + "\n".join(errors)

    # RFC-0003: EGFxSet excluded; post-quarantine cross-corpus leakage == 0
    corpora_present = {c["corpus"] for c in manifest["clips"].values()}
    assert "egfxset" not in corpora_present
    assert {"guitarset", "egset12", "isolated_guitar_chords", "guitar_techs"} <= corpora_present

    dedupe = manifest["dedupe_summary"]
    assert dedupe["silence_mask_dbfs"] == -45.0
    assert dedupe["near_dup_min_overlap_frames"] >= 32
    assert dedupe["near_dup_min_coverage"] >= 0.50
    assert dedupe["near_dup_max_ber"] <= 0.10
    assert dedupe["cross_corpus_exact_pcm_dups"] == []
    assert dedupe["cross_corpus_exact_fpcalc_dups"] == []
    assert dedupe["cross_corpus_near_fpcalc_pairs"] == []

    # Zero Noise/ & zero blacklist across all clips
    for sid, clip in manifest["clips"].items():
        rel_l = clip["rel_path"].lower().replace("\\", "/")
        assert "/noise/" not in f"/{rel_l}"
        for bad in BLACKLIST_PATTERNS:
            assert bad not in f"{sid.lower()} {rel_l}"

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["corpora"]["isolated_guitar_chords"]["noise_files_present"] == 0
    assert audit["corpora"]["isolated_guitar_chords"]["rodriler_merged"] is False
    assert "egset12_audit" in audit and audit["egset12_audit"]["tracks_audited"] == 12

    # GuitarSet distribution contains expected ~3h total, hdim7, and rare classes
    dist = manifest["guitarset_class_distribution"]["all"]
    assert 2.5 < dist["total_hours"] < 3.5
    rare = dist["rare_classes_sec"]
    assert rare["hdim7"] > 100.0
    for key in ("5", "sus2", "sus4", "aug", "dim", "slash_inversions"):
        assert key in rare and rare[key] >= 0.0
    assert dist["unexpected_x_labels"] == {}


def test_official_baseline_pcp_p1_outputs_exist_and_hsmm_reduces_fragmentation() -> None:
    csv_path = ROOT / "docs" / "paper" / "tables" / "baseline_pcp.csv"
    json_path = ROOT / "docs" / "paper" / "logs" / "baseline_pcp_p1.json"
    assert csv_path.exists()
    assert json_path.exists()

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3 * 3 * 8  # 3 modes x 3 styles x (6 folds + mean + std)

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["num_tracks_evaluated"] == 360
    assert report["git_commit"]
    assert report["locks_sha256"]

    mode_a = report["results"]["mode_a_raw_argmax"]
    mode_b = report["results"]["mode_b_rust_hsmm"]
    for st in ("comp", "solo", "all"):
        a_spur = mode_a["summary"][st]["mean"]["spurious_changes_per_min"]
        b_spur = mode_b["summary"][st]["mean"]["spurious_changes_per_min"]
        assert b_spur < a_spur, f"HSMM should reduce spurious changes in {st}: {b_spur} vs {a_spur}"
        assert mode_b["fragmentation_reduction"][st]["spurious_changes_reduction"] > 0.40
