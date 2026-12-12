"""Paired statistical significance tests & Holm-Bonferroni corrections for Phase 04.5 (`T4x2` ablations & Track A vs Track B).

Reads exclusively lightweight JSON evaluation reports (0 audio/checkpoint dependency):
  - `docs/paper/03_eval_reports/phase04b1_trackb_summary.json`
  - `docs/paper/03_eval_reports/phase04b3_trackb_vqt_summary.json`
  - `docs/paper/03_eval_reports/phase04b4_btc_raw_baseline.json`
  - `docs/paper/03_eval_reports/phase04b4_tracka_kd_summary.json`

Outputs:
  - `docs/paper/04_ablation_and_onnx/phase045_stat_tests.json`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_04B1 = ROOT / "docs" / "paper" / "03_eval_reports" / "phase04b1_trackb_summary.json"
DEFAULT_04B3 = ROOT / "docs" / "paper" / "03_eval_reports" / "phase04b3_trackb_vqt_summary.json"
DEFAULT_BTC_RAW = ROOT / "docs" / "paper" / "03_eval_reports" / "phase04b4_btc_raw_baseline.json"
DEFAULT_04B4 = ROOT / "docs" / "paper" / "03_eval_reports" / "phase04b4_tracka_kd_summary.json"
DEFAULT_04B5 = ROOT / "docs" / "paper" / "03_eval_reports" / "phase04b5_tracka_kd_t1_summary.json"
DEFAULT_OUT = ROOT / "docs" / "paper" / "04_ablation_and_onnx" / "phase045_stat_tests.json"

CORE_METRICS: tuple[str, ...] = ("root", "majmin", "mirex", "triads", "sevenths")


def holm_bonferroni_adjust(p_values: list[float]) -> list[float]:
    """Computes step-down Holm-Bonferroni adjusted p-values clamped to `[0.0, 1.0]`."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adjusted = [1.0] * m
    prev_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        factor = m - rank
        val = max(prev_max, min(1.0, p_val * factor))
        prev_max = val
        adjusted[orig_idx] = round(float(val), 8)
    return adjusted


def paired_wilcoxon_summary(x_base: np.ndarray, y_cand: np.ndarray) -> dict[str, Any]:
    """Runs two-sided paired Wilcoxon signed-rank + paired t-test + effect sizes (`d_z`, rank-biserial `r`)."""
    xb = np.asarray(x_base, dtype=np.float64)
    yc = np.asarray(y_cand, dtype=np.float64)
    if xb.shape != yc.shape or xb.ndim != 1 or xb.size == 0:
        raise ValueError(f"Expected matching non-empty 1D arrays, got {xb.shape} and {yc.shape}")

    diff = yc - xb
    n = int(diff.size)
    mean_b = float(np.mean(xb))
    mean_c = float(np.mean(yc))
    delta_mean = float(np.mean(diff))
    delta_median = float(np.median(diff))
    std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0

    tol = 1e-12
    wins = int(np.sum(diff > tol))
    losses = int(np.sum(diff < -tol))
    ties = int(n - wins - losses)

    nz_mask = np.abs(diff) > tol
    diff_nz = diff[nz_mask]
    n_nz = int(diff_nz.size)
    if n_nz == 0:
        w_stat = 0.0
        p_wilcox = 1.0
        rb_r = 0.0
    else:
        w_res = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
        w_stat = float(w_res.statistic)
        p_wilcox = float(w_res.pvalue)
        ranks = stats.rankdata(np.abs(diff_nz), method="average")
        w_plus = float(np.sum(ranks[diff_nz > 0]))
        w_minus = float(np.sum(ranks[diff_nz < 0]))
        denom = float(n_nz * (n_nz + 1) / 2.0)
        rb_r = float((w_plus - w_minus) / denom) if denom > 0 else 0.0

    if n > 1 and std_diff > tol:
        t_res = stats.ttest_rel(yc, xb, alternative="two-sided")
        p_ttest = float(t_res.pvalue)
        cohens_dz = float(delta_mean / std_diff)
    else:
        p_ttest = 1.0 if abs(delta_mean) <= tol else 0.0
        cohens_dz = 0.0

    return {
        "n": n,
        "n_non_zero": n_nz,
        "mean_base": round(mean_b, 6),
        "mean_cand": round(mean_c, 6),
        "delta_mean": round(delta_mean, 6),
        "delta_median": round(delta_median, 6),
        "std_diff": round(std_diff, 6),
        "wins_cand": wins,
        "ties": ties,
        "losses_cand": losses,
        "wilcoxon_stat": round(w_stat, 4),
        "p_wilcoxon": float(p_wilcox),
        "p_ttest": float(p_ttest),
        "cohens_dz": round(cohens_dz, 4),
        "rank_biserial_r": round(rb_r, 4),
    }


def _align_per_track(
    base_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    b_map = {(str(r["fold_id"]), str(r["source_id"])): r for r in base_rows}
    c_map = {(str(r["fold_id"]), str(r["source_id"])): r for r in cand_rows}
    common_keys = sorted(set(b_map.keys()) & set(c_map.keys()))
    if not common_keys:
        raise ValueError("No matching (fold_id, source_id) tracks found between baseline and candidate")
    b_arrs = {m: np.array([float(b_map[k][m]) for k in common_keys], dtype=np.float64) for m in CORE_METRICS}
    c_arrs = {m: np.array([float(c_map[k][m]) for k in common_keys], dtype=np.float64) for m in CORE_METRICS}
    return b_arrs, c_arrs


def _align_per_fold(
    summary_base: dict[str, Any],
    summary_cand: dict[str, Any],
    decoder: str = "mode_b_hsmm",
    style: str = "comp",
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    pf_b = summary_base["p1_lopo_6fold"][decoder]["per_fold"]
    pf_c = summary_cand["p1_lopo_6fold"][decoder]["per_fold"]
    folds = sorted(set(pf_b.keys()) & set(pf_c.keys()))
    if len(folds) != 6:
        raise ValueError(f"Expected 6 common folds, found {folds}")
    b_arrs = {m: np.array([float(pf_b[f][style][m]) for f in folds], dtype=np.float64) for m in CORE_METRICS}
    c_arrs = {m: np.array([float(pf_c[f][style][m]) for f in folds], dtype=np.float64) for m in CORE_METRICS}
    return b_arrs, c_arrs


def _run_family(
    family_name: str,
    description: str,
    base_label: str,
    cand_label: str,
    pairing_unit: str,
    b_arrs: dict[str, np.ndarray],
    c_arrs: dict[str, np.ndarray],
) -> dict[str, Any]:
    raw_results: dict[str, dict[str, Any]] = {}
    p_vals_w: list[float] = []
    p_vals_t: list[float] = []
    for metric in CORE_METRICS:
        res = paired_wilcoxon_summary(b_arrs[metric], c_arrs[metric])
        raw_results[metric] = res
        p_vals_w.append(float(res["p_wilcoxon"]))
        p_vals_t.append(float(res["p_ttest"]))

    adj_w = holm_bonferroni_adjust(p_vals_w)
    adj_t = holm_bonferroni_adjust(p_vals_t)
    for idx, metric in enumerate(CORE_METRICS):
        raw_results[metric]["p_holm_family"] = adj_w[idx]
        raw_results[metric]["p_ttest_holm_family"] = adj_t[idx]
        raw_results[metric]["significant_holm_0_05"] = bool(adj_w[idx] < 0.05)

    return {
        "family": family_name,
        "description": description,
        "baseline": base_label,
        "candidate": cand_label,
        "pairing_unit": pairing_unit,
        "metrics": raw_results,
    }


def run_phase045_stat_tests(
    path_04b1: Path = DEFAULT_04B1,
    path_04b3: Path = DEFAULT_04B3,
    path_btc_raw: Path = DEFAULT_BTC_RAW,
    path_04b4: Path = DEFAULT_04B4,
    path_04b5: Path = DEFAULT_04B5,
    out_path: Path = DEFAULT_OUT,
) -> dict[str, Any]:
    """Computes paired Wilcoxon + t-test + Holm-Bonferroni report across Phase 04B/04.5 comparisons."""
    s04b1 = json.loads(path_04b1.read_text(encoding="utf-8"))
    s04b3 = json.loads(path_04b3.read_text(encoding="utf-8"))
    sbtc = json.loads(path_btc_raw.read_text(encoding="utf-8"))
    s04b4 = json.loads(path_04b4.read_text(encoding="utf-8"))
    s04b5 = json.loads(path_04b5.read_text(encoding="utf-8")) if path_04b5.exists() else None

    families: list[dict[str, Any]] = []

    # 1. Mode A Raw vs Mode B HSMM (Track A KD P1 comp, n=180 tracks)
    b1, c1 = _align_per_track(
        s04b4["p1_comp_per_track_scores"]["mode_a_raw"],
        s04b4["p1_comp_per_track_scores"]["mode_b_hsmm"],
    )
    families.append(
        _run_family(
            "mode_a_raw_vs_mode_b_hsmm_tracka_per_track",
            "Track A KD (hybrid_asym_vqt): Raw Frame Argmax (Mode A) vs Factored HSMM (Mode B)",
            "Mode A Raw (Track A KD)",
            "Mode B HSMM (Track A KD)",
            "per_track_p1_comp",
            b1,
            c1,
        )
    )

    # 2. Track B asym_dual_hann (04B-1) vs Track B hybrid_asym_vqt (04B-3), n=6 LOPO folds
    b2, c2 = _align_per_fold(s04b1, s04b3, decoder="mode_b_hsmm", style="comp")
    families.append(
        _run_family(
            "trackb_asym_vs_trackb_vqt_per_fold",
            "Track B Cleanroom (Mode B HSMM): asym_dual_hann (04B-1) vs hybrid_asym_vqt (04B-3)",
            "Track B asym_dual_hann",
            "Track B hybrid_asym_vqt",
            "per_fold_lopo_p1_comp",
            b2,
            c2,
        )
    )

    # 3. Track B hybrid_asym_vqt (04B-3) vs Track A KD hybrid_asym_vqt (04B-4), n=6 LOPO folds
    b3, c3 = _align_per_fold(s04b3, s04b4, decoder="mode_b_hsmm", style="comp")
    families.append(
        _run_family(
            "trackb_vqt_vs_tracka_kd_per_fold",
            "hybrid_asym_vqt (Mode B HSMM): Track B Cleanroom (04B-3) vs Track A BTC-ISMIR19 KD (04B-4)",
            "Track B hybrid_asym_vqt",
            "Track A KD hybrid_asym_vqt",
            "per_fold_lopo_p1_comp",
            b3,
            c3,
        )
    )

    # 4. Raw BTC-ISMIR19 (170-cls) vs Distilled Track A KD Student (Mode B HSMM), n=180 tracks
    if sbtc.get("p1_comp_per_track_direct_170"):
        b4, c4 = _align_per_track(
            sbtc["p1_comp_per_track_direct_170"],
            s04b4["p1_comp_per_track_scores"]["mode_b_hsmm"],
        )
        unit4 = "per_track_p1_comp"
    else:
        b4, c4 = _align_per_fold(
            {"p1_lopo_6fold": {"mode_b_hsmm": sbtc["p1_lopo_6fold"]["direct_170"]}},
            s04b4,
            decoder="mode_b_hsmm",
            style="comp",
        )
        unit4 = "per_fold_lopo_p1_comp"
    families.append(
        _run_family(
            "btc_raw_direct_vs_tracka_kd_hsmm_per_track",
            "Raw Offline Teacher BTC-ISMIR19 (170-cls, ~190M-scale transformer grid) vs Causal Distilled FretCraftNetTiny (1.17M)",
            "BTC-ISMIR19 Raw (direct_170)",
            "Track A KD Student (Mode B HSMM)",
            unit4,
            b4,
            c4,
        )
    )

    if s04b5 is not None:
        # 5. Track A KD T=2.0 (04B-4) vs Track A KD T=1.0 (04B-5), n=180 tracks (Mode B HSMM)
        b5, c5 = _align_per_track(
            s04b4["p1_comp_per_track_scores"]["mode_b_hsmm"],
            s04b5["p1_comp_per_track_scores"]["mode_b_hsmm"],
        )
        families.append(
            _run_family(
                "tracka_kd_t2_vs_tracka_kd_t1_per_track",
                "Track A KD (hybrid_asym_vqt, Mode B HSMM): Temperature T=2.0 (04B-4) vs T=1.0 (04B-5)",
                "Track A KD T=2.0 (Mode B HSMM)",
                "Track A KD T=1.0 (Mode B HSMM)",
                "per_track_p1_comp",
                b5,
                c5,
            )
        )

        # 6. Track A KD T=2.0 (04B-4) vs Track A KD T=1.0 (04B-5), n=6 LOPO folds (Mode B HSMM)
        b6, c6 = _align_per_fold(s04b4, s04b5, decoder="mode_b_hsmm", style="comp")
        families.append(
            _run_family(
                "tracka_kd_t2_vs_tracka_kd_t1_per_fold",
                "Track A KD (hybrid_asym_vqt, Mode B HSMM): Temperature T=2.0 (04B-4) vs T=1.0 (04B-5)",
                "Track A KD T=2.0 (Mode B HSMM)",
                "Track A KD T=1.0 (Mode B HSMM)",
                "per_fold_lopo_p1_comp",
                b6,
                c6,
            )
        )

        # 7. Raw BTC-ISMIR19 (170-cls) vs Distilled Track A KD T=1.0 Student (Mode B HSMM), n=180 tracks
        if sbtc.get("p1_comp_per_track_direct_170"):
            b7, c7 = _align_per_track(
                sbtc["p1_comp_per_track_direct_170"],
                s04b5["p1_comp_per_track_scores"]["mode_b_hsmm"],
            )
            unit7 = "per_track_p1_comp"
        else:
            b7, c7 = _align_per_fold(
                {"p1_lopo_6fold": {"mode_b_hsmm": sbtc["p1_lopo_6fold"]["direct_170"]}},
                s04b5,
                decoder="mode_b_hsmm",
                style="comp",
            )
            unit7 = "per_fold_lopo_p1_comp"
        families.append(
            _run_family(
                "btc_raw_direct_vs_tracka_kd_t1_hsmm_per_track",
                "Raw Offline Teacher BTC-ISMIR19 (170-cls) vs Causal Distilled Track A KD T=1.0 Student (1.17M, Mode B HSMM)",
                "BTC-ISMIR19 Raw (direct_170)",
                "Track A KD T=1.0 Student (Mode B HSMM)",
                unit7,
                b7,
                c7,
            )
        )

        # 8. Track B hybrid_asym_vqt (04B-3) vs Track A KD T=1.0 (04B-5), n=6 LOPO folds
        b8, c8 = _align_per_fold(s04b3, s04b5, decoder="mode_b_hsmm", style="comp")
        families.append(
            _run_family(
                "trackb_vqt_vs_tracka_kd_t1_per_fold",
                "hybrid_asym_vqt (Mode B HSMM): Track B Cleanroom (04B-3) vs Track A KD T=1.0 (04B-5)",
                "Track B hybrid_asym_vqt",
                "Track A KD T=1.0 hybrid_asym_vqt",
                "per_fold_lopo_p1_comp",
                b8,
                c8,
            )
        )

        # 9. Mode A Raw vs Mode B HSMM (Track A KD T=1.0 P1 comp, n=180 tracks)
        b9, c9 = _align_per_track(
            s04b5["p1_comp_per_track_scores"]["mode_a_raw"],
            s04b5["p1_comp_per_track_scores"]["mode_b_hsmm"],
        )
        families.append(
            _run_family(
                "mode_a_raw_vs_mode_b_hsmm_tracka_t1_per_track",
                "Track A KD T=1.0 (hybrid_asym_vqt): Raw Frame Argmax (Mode A) vs Factored HSMM (Mode B)",
                "Mode A Raw (Track A KD T=1.0)",
                "Mode B HSMM (Track A KD T=1.0)",
                "per_track_p1_comp",
                b9,
                c9,
            )
        )

    # Global Holm-Bonferroni correction across all hypotheses (families x 5 metrics)
    global_p_w: list[float] = []
    global_p_t: list[float] = []
    flat_refs: list[dict[str, Any]] = []
    for fam in families:
        for m in CORE_METRICS:
            obj = fam["metrics"][m]
            flat_refs.append(obj)
            global_p_w.append(float(obj["p_wilcoxon"]))
            global_p_t.append(float(obj["p_ttest"]))

    g_adj_w = holm_bonferroni_adjust(global_p_w)
    g_adj_t = holm_bonferroni_adjust(global_p_t)
    for i, obj in enumerate(flat_refs):
        obj["p_holm_global"] = g_adj_w[i]
        obj["p_ttest_holm_global"] = g_adj_t[i]
        obj["significant_holm_global_0_05"] = bool(g_adj_w[i] < 0.05)

    report = {
        "schema_version": "1.2.0",
        "stage": "04.5_STAT_TESTS",
        "statistical_notes": {
            "wilcoxon_n6_min_exact_two_sided_p": 0.03125,
            "wilcoxon_n6_holm_5metrics_floor": 0.15625,
            "explanation": (
                "For LOPO player-fold comparisons (n=6), the exact two-sided Wilcoxon signed-rank minimum "
                "attainable p-value even with 6/6 unanimous wins is 2/2^6 = 0.03125, yielding a 5-metric "
                "Holm-Bonferroni floor of 0.15625. Accordingly, fold-level comparisons report exact p_wilcoxon, "
                "paired t-test p_ttest, win/loss counts, Cohen's d_z, and rank-biserial r alongside Holm-adjusted values, "
                "while track-level comparisons (n=180 GuitarSet comp tracks) provide full Wilcoxon power."
            ),
        },
        "comparisons": {fam["family"]: fam for fam in families},
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 04.5 paired Wilcoxon + Holm-Bonferroni tests")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    rep = run_phase045_stat_tests(out_path=args.out)
    print(f"WROTE: {args.out}")
    for fam_key, fam in rep["comparisons"].items():
        print(f"\n[{fam_key}] ({fam['pairing_unit']}, n={fam['metrics']['majmin']['n']})")
        for m in CORE_METRICS:
            r = fam["metrics"][m]
            print(
                f"  {m:8s}: {r['mean_base']*100:5.2f}% -> {r['mean_cand']*100:5.2f}% "
                f"(Δ={r['delta_mean']*100:+5.2f}pp, wins={r['wins_cand']}/{r['n']}, "
                f"p_W={r['p_wilcoxon']:.3e}, p_Holm_fam={r['p_holm_family']:.4f}, "
                f"d_z={r['cohens_dz']:+.2f}, r={r['rank_biserial_r']:+.2f})"
            )


if __name__ == "__main__":
    main()
