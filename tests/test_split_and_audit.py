"""Integration checks verifying cloud-pulled Tahap 02A artifacts (`split_manifest.json`, corpus audit, baseline PCP)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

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


def test_phase02b_norm_stats_audit_csv_and_fig1() -> None:
    norm_path = ROOT / "shared" / "norm_stats.json"
    audit_path = ROOT / "docs" / "paper" / "logs" / "phase02b_shards_audit.json"
    csv_path = ROOT / "docs" / "paper" / "tables" / "corpus_distribution_summary.csv"
    fig_png = ROOT / "docs" / "paper" / "figs" / "fig1_corpus_distribution.png"
    fig_pdf = ROOT / "docs" / "paper" / "figs" / "fig1_corpus_distribution.pdf"

    for p in (norm_path, audit_path, csv_path, fig_png, fig_pdf):
        assert p.exists() and p.stat().st_size > 1000, f"Missing or tiny 02B artifact: {p}"

    ns = json.loads(norm_path.read_text(encoding="utf-8"))
    assert ns["leakage_verified"] is True
    assert ns["num_cqt_bins"] == 144
    expected_wins = {"sym_hann", "asym_dual_hann", "causal_gammatone", "hybrid_asym_vqt"}
    for fold_id, block in ns["P1_LOPO"].items():
        assert set(block["windows"].keys()) == expected_wins, fold_id
        for w, wdata in block["windows"].items():
            mean = np.array(wdata["mean"], dtype=np.float64)
            std = np.array(wdata["std"], dtype=np.float64)
            assert mean.shape == (144,) and std.shape == (144,)
            assert np.isfinite(mean).all() and np.isfinite(std).all() and float(std.min()) > 1e-4

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert audit["gpu_hours_used"] == 0.0
    assert audit["guitarset_annotation_mode"] == "performed"
    assert audit["guitarset_performed_clips_verified"] == 360
    assert audit["shards_storage"]["total_working_bytes"] <= 4_000_000_000

    clean_audit = audit["cleanroom_assets_audit"]
    assert clean_audit["parirset_gp_mit_files"] == 0
    assert clean_audit["parirset_gp_ace_files"] == 0
    assert clean_audit["parirset_gp_slr28_files"] == 0
    assert clean_audit["demand_files"] == 0
    assert clean_audit["mit_ir_survey_files"] == 0
    assert clean_audit["tone3000_files"] == 0

    cal = audit["synthesis_calibration"]
    assert 25.0 <= cal["synth_alternate_tuning_pct"] <= 30.0
    assert 65.0 <= cal["curriculum_clean_solo_pct"] <= 75.0

    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    lookup = {(r["regime"], r["class_label"]): float(r["pct_of_regime"]) for r in rows}
    # Authoritative performed GuitarSet tier verified
    assert lookup[("guitarset_real_before", "maj7")] > 5.0
    assert lookup[("guitarset_real_before", "min7")] > 5.0
    assert lookup[("guitarset_real_before", "5")] > 7.0
    assert lookup[("guitarset_real_before", "slash_inversions")] > 20.0
    assert lookup[("guitarset_real_before", "N")] == 0.0
    # Post-synthesis rare class upsampling & N calibration
    assert 8.0 <= lookup[("combined_clean_after", "N")] <= 14.0
    assert 8.0 <= lookup[("p1_fold_mean_train_with_aug", "N")] <= 14.0
    for rare in ("dim", "aug", "sus2", "sus4", "hdim7"):
        assert lookup[("p1_fold_mean_train_with_aug", rare)] > lookup[("guitarset_real_before", rare)]
