"""Reproducible publication figure generator for FretCraft v1.2 (`docs/paper/figs/`).

Stage 02B generates:
- `docs/paper/figs/fig1_corpus_distribution.{png,pdf}`

Stage 04B-1 generates (`docs/paper/figures/`):
- `fig2_training_convergence.{png,pdf}` (300 DPI + vector PDF)
- `fig3_quality_confusion_matrix.{png,pdf}` (300 DPI + vector PDF)

Stage 04B-4 / 04.5 generates (`docs/paper/figures/`):
- `fig4_ablation_and_pareto.{png,pdf}` (300 DPI + vector PDF)

Stage 05 generates (`docs/paper/figures/`):
- `fig5_onnx_quantization_benchmark.{png,pdf}` (300 DPI + vector PDF)

Stage 06B generates (`docs/paper/figures/`):
- `fig6_web_browser_benchmark.{png,pdf}` (300 DPI + vector PDF)
- `fig7_web_studio_interface.{png,pdf}` (300 DPI + vector PDF)

Reads exclusively from locked JSON/CSV artifacts, obeying the Zero-Local-Dataset policy.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CSV = ROOT / "docs" / "paper" / "tables" / "corpus_distribution_summary.csv"
DEFAULT_AUDIT = ROOT / "docs" / "paper" / "logs" / "phase02b_shards_audit.json"
DEFAULT_OUT_DIR = ROOT / "docs" / "paper" / "figs"
DEFAULT_FIGURES_DIR = ROOT / "docs" / "paper" / "figures"
DEFAULT_EPOCH_METRICS_CSV = ROOT / "docs" / "paper" / "02_training_logs" / "phase04b1_trackb_epoch_metrics.csv"
DEFAULT_04B1_SUMMARY = ROOT / "docs" / "paper" / "03_eval_reports" / "phase04b1_trackb_summary.json"
DEFAULT_04B3_SUMMARY = ROOT / "docs" / "paper" / "03_eval_reports" / "phase04b3_trackb_vqt_summary.json"
DEFAULT_BTC_RAW = ROOT / "docs" / "paper" / "03_eval_reports" / "phase04b4_btc_raw_baseline.json"
DEFAULT_04B4_SUMMARY = ROOT / "docs" / "paper" / "03_eval_reports" / "phase04b4_tracka_kd_summary.json"
DEFAULT_04B5_SUMMARY = ROOT / "docs" / "paper" / "03_eval_reports" / "phase04b5_tracka_kd_t1_summary.json"
DEFAULT_04B2_PARETO_CSV = ROOT / "docs" / "paper" / "04_ablation_and_onnx" / "phase04b2_pareto_grid.csv"
DEFAULT_05_PARITY = ROOT / "docs" / "paper" / "04_ablation_and_onnx" / "phase05_onnx_parity_report.json"
DEFAULT_05_CPU_BENCH = ROOT / "docs" / "paper" / "04_ablation_and_onnx" / "phase05_local_cpu_bench.json"
DEFAULT_06B_BENCH = ROOT / "docs" / "paper" / "06_web_benchmark" / "phase06b_playwright_benchmark.json"
DEFAULT_PCP_CSV = ROOT / "docs" / "paper" / "tables" / "baseline_pcp.csv"

CLASS_ORDER = ["maj", "min", "7", "maj7", "min7", "hdim7", "sus2", "sus4", "5", "aug", "dim", "N"]
RARE_SET = {"dim", "aug", "sus4", "sus2", "hdim7", "5", "N"}

CLASS_DISPLAY = {
    "maj": "maj",
    "min": "min",
    "7": "7",
    "maj7": "maj7",
    "min7": "min7",
    "hdim7": "hdim7*",
    "sus2": "sus2*",
    "sus4": "sus4*",
    "5": "5*",
    "aug": "aug*",
    "dim": "dim*",
    "N": "N*",
}


def load_regime_pcts(csv_path: Path) -> dict[str, dict[str, dict[str, float]]]:
    """Loads percentage and duration hours per `(regime, class_label)`."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            reg = row["regime"]
            cls = row["class_label"]
            out.setdefault(reg, {})[cls] = {
                "pct": float(row["pct_of_regime"]),
                "sec": float(row["duration_sec"]),
                "hours": float(row["duration_hours"]),
                "total_sec": float(row["total_regime_sec"]),
            }
    return out


def generate_fig1(
    csv_path: Path = DEFAULT_CSV,
    audit_path: Path = DEFAULT_AUDIT,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> tuple[Path, Path]:
    """Renders Figure 1 (`fig1_corpus_distribution.{png,pdf}`) at 300 DPI."""
    regimes = load_regime_pcts(csv_path)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    before = regimes["guitarset_real_before"]
    after = regimes["p1_fold_mean_train_with_aug"]

    before_pcts = [before[c]["pct"] for c in CLASS_ORDER]
    after_pcts = [after[c]["pct"] for c in CLASS_ORDER]
    before_hrs = before["maj"]["total_sec"] / 3600.0
    after_hrs = after["maj"]["total_sec"] / 3600.0

    # Okabe-Ito colorblind-safe palette
    c_before = "#56B4E9"
    c_after = "#0072B2"
    c_accent = "#E69F00"
    c_green = "#009E73"
    c_purple = "#CC79A7"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(13.2, 5.4), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.28)

    # Panel (a): Quality & No-Chord Distribution Before vs After Cleanroom Synthesis
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(CLASS_ORDER))
    w = 0.38
    bars1 = ax1.bar(
        x - w / 2,
        before_pcts,
        width=w,
        color=c_before,
        edgecolor="#1f4e78",
        linewidth=0.6,
        label=f"Before: GuitarSet Real ({before_hrs:.2f} h/corpus)",
    )
    bars2 = ax1.bar(
        x + w / 2,
        after_pcts,
        width=w,
        color=[c_accent if c in RARE_SET else c_after for c in CLASS_ORDER],
        edgecolor="#333333",
        linewidth=0.6,
        label=f"After: Cleanroom P1 Fold Train ({after_hrs:.2f} h eff.)",
    )

    for idx, (b1, b2) in enumerate(zip(bars1, bars2)):
        v1 = before_pcts[idx]
        v2 = after_pcts[idx]
        if v1 < 5.0 or CLASS_ORDER[idx] in ("N", "dim", "aug", "maj"):
            ax1.text(
                b1.get_x() + b1.get_width() / 2,
                b1.get_height() + 0.5,
                f"{v1:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#1f4e78",
            )
        ax1.text(
            b2.get_x() + b2.get_width() / 2,
            b2.get_height() + 0.5,
            f"{v2:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold" if CLASS_ORDER[idx] in RARE_SET else "normal",
            color="#222222",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([CLASS_DISPLAY[c] for c in CLASS_ORDER], rotation=28, ha="right")
    ax1.set_ylabel("Frame Duration Share (%)")
    ax1.set_ylim(0, max(max(before_pcts), max(after_pcts)) + 6.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) Class & No-Chord Calibration: Before vs. After Cleanroom Synthesis")
    ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.5)
    ax1.text(
        0.99,
        0.74,
        "* Upsampled / calibrated classes\n  (orange = rare/N after synthesis)",
        transform=ax1.transAxes,
        ha="right",
        va="top",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF8E7", edgecolor="#E69F00", alpha=0.9),
    )

    # Panel (b): Cleanroom Curriculum & Guitar Alternate-Tuning Breakdown (horizontal stacked bars)
    ax2 = fig.add_subplot(gs[0, 1])
    sc_cal = audit["synthesis_calibration"]
    solo_pct = float(sc_cal["curriculum_clean_solo_pct"])
    band_pct = float(sc_cal["curriculum_full_band_pct"])

    alt_pct = float(sc_cal["synth_alternate_tuning_pct"])
    std_pct = max(0.0, 100.0 - alt_pct)

    slash_before = regimes["guitarset_real_before"]["slash_inversions"]["pct"]
    slash_after = regimes["p1_fold_mean_train_with_aug"]["slash_inversions"]["pct"]

    t_bd = sc_cal.get("synth_tuning_breakdown_sec", {})
    alt_parts = [(k, t_bd.get(k, 0.0)) for k in ("drop_d", "eb_standard", "dadgad", "open_g")]
    alt_str = ", ".join(f"{k}: {v/60:.0f}m" for k, v in alt_parts if v > 0)

    # Row 2 (top): Curriculum 70:30
    # Row 1 (mid): Synth Tuning 72:28
    # Row 0 (bottom): Slash Inversions Comparison
    y_pos = np.array([2.2, 1.1, 0.0])
    h = 0.48

    ax2.barh(y_pos[0], solo_pct, height=h, color=c_after, edgecolor="#222222", linewidth=0.6)
    ax2.barh(y_pos[0], band_pct, left=solo_pct, height=h, color=c_green, edgecolor="#222222", linewidth=0.6)
    ax2.text(solo_pct / 2, y_pos[0], f"Clean Solo / Guitar\n{solo_pct:.1f}%", ha="center", va="center", color="white", fontsize=8.2, fontweight="bold")
    ax2.text(solo_pct + band_pct / 2, y_pos[0], f"Full-Band\n{band_pct:.1f}%", ha="center", va="center", color="white", fontsize=8.2, fontweight="bold")

    ax2.barh(y_pos[1], std_pct, height=h, color=c_before, edgecolor="#222222", linewidth=0.6)
    ax2.barh(y_pos[1], alt_pct, left=std_pct, height=h, color=c_accent, edgecolor="#222222", linewidth=0.6)
    ax2.text(std_pct / 2, y_pos[1], f"EADGBE Standard\n{std_pct:.1f}%", ha="center", va="center", color="#111111", fontsize=8.2, fontweight="bold")
    ax2.text(std_pct + alt_pct / 2, y_pos[1], f"Alt Tuning\n{alt_pct:.1f}%", ha="center", va="center", color="#111111", fontsize=8.2, fontweight="bold")
    if alt_str:
        ax2.text(50.0, y_pos[1] - 0.36, alt_str, ha="center", va="top", fontsize=7.4, color="#444444")

    # Slash inversion rate bar (0..100 scaled visually with explicit readout bars)
    ax2.barh(y_pos[2] + 0.13, slash_before, height=0.22, color=c_before, edgecolor="#222222", linewidth=0.5)
    ax2.barh(y_pos[2] - 0.13, slash_after, height=0.22, color=c_purple, edgecolor="#222222", linewidth=0.5)
    ax2.text(slash_before + 1.5, y_pos[2] + 0.13, f"GuitarSet Real: {slash_before:.1f}%", va="center", fontsize=8.0, color="#1f4e78")
    ax2.text(slash_after + 1.5, y_pos[2] - 0.13, f"P1 Eff. Train: {slash_after:.1f}%", va="center", fontsize=8.0, color="#662552", fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(["Augmentation\nCurriculum\n(Train Split)", "Synthesis\nTunings\n(Concert Labels)", "Slash Chord\nInversions\n(Frame %)"])
    ax2.set_xlim(0, 102)
    ax2.set_ylim(-0.62, 2.75)
    ax2.set_xlabel("Percentage (%)")
    ax2.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Training Curriculum, Tunings & Inversions Summary")

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig1_corpus_distribution.png"
    pdf_path = out_dir / "fig1_corpus_distribution.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def _load_pcp_comp_baselines(pcp_csv: Path) -> tuple[float, float]:
    """Reads P1 `comp` mean MajMin for PCP Mode A (raw) & Mode B (Rust HSMM)."""
    raw_v, hsmm_v = 0.17138, 0.227411
    if not pcp_csv.exists():
        return raw_v, hsmm_v
    with pcp_csv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("style") == "comp" and row.get("fold") == "mean":
                if row.get("mode") == "mode_a_raw_argmax":
                    raw_v = float(row["majmin"])
                elif row.get("mode") == "mode_b_rust_hsmm":
                    hsmm_v = float(row["majmin"])
    return raw_v, hsmm_v


def generate_fig2(
    epoch_csv: Path = DEFAULT_EPOCH_METRICS_CSV,
    summary_json: Path = DEFAULT_04B1_SUMMARY,
    pcp_csv: Path = DEFAULT_PCP_CSV,
    out_dir: Path = DEFAULT_FIGURES_DIR,
) -> tuple[Path, Path]:
    """Renders Figure 2 (`fig2_training_convergence.{png,pdf}`) at 300 DPI + vector PDF."""
    by_run: dict[str, list[dict[str, float]]] = {}
    with epoch_csv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rid = row["run_id"]
            by_run.setdefault(rid, []).append(
                {
                    "epoch": int(float(row["epoch"])) + 1,
                    "train_loss": float(row["train_loss"]),
                    "val_loss": float(row["val_loss"]),
                    "val_comp_majmin": float(row["val_comp_majmin"]) * 100.0,
                }
            )
    for rows in by_run.values():
        rows.sort(key=lambda r: r["epoch"])

    pcp_raw, pcp_hsmm = _load_pcp_comp_baselines(pcp_csv)
    pcp_raw_pct, pcp_hsmm_pct = pcp_raw * 100.0, pcp_hsmm * 100.0

    p1_test_mean_pct = None
    if summary_json.exists():
        sj = json.loads(summary_json.read_text(encoding="utf-8"))
        m = sj.get("p1_lopo_6fold", {}).get("mode_b_hsmm", {}).get("summary", {}).get("comp", {}).get("mean", {})
        if "majmin" in m:
            p1_test_mean_pct = float(m["majmin"]) * 100.0

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    palette = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9", "#4D4D4D"]
    run_order = [r for r in ("fold_00", "fold_01", "fold_02", "fold_03", "fold_04", "fold_05", "p2_lpo_fold_00") if r in by_run]
    for extra in sorted(by_run):
        if extra not in run_order:
            run_order.append(extra)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), dpi=300)
    plt.subplots_adjust(wspace=0.26)

    max_ep = 1
    max_loss = 0.0
    for idx, rid in enumerate(run_order):
        rows = by_run[rid]
        eps = [r["epoch"] for r in rows]
        max_ep = max(max_ep, max(eps))
        max_loss = max(max_loss, max(r["train_loss"] for r in rows), max(r["val_loss"] for r in rows))
        col = palette[idx % len(palette)]
        ls = "--" if rid.startswith("p2_") else "-"
        lw = 1.9 if rid.startswith("p2_") else 1.5
        lbl = "P2 LPO" if rid.startswith("p2_") else rid.replace("_", " ").title()

        ax1.plot(eps, [r["train_loss"] for r in rows], color=col, linestyle=ls, linewidth=lw, alpha=0.88, label=f"{lbl} (train)")
        ax1.plot(eps, [r["val_loss"] for r in rows], color=col, linestyle=":", linewidth=1.2, alpha=0.65)
        ax2.plot(eps, [r["val_comp_majmin"] for r in rows], color=col, linestyle=ls, linewidth=lw, marker="o", markersize=2.6, label=lbl)

    ax1.plot([], [], color="#555555", linestyle=":", linewidth=1.3, label="Val loss (dotted)")
    ax1.set_title("(a) Training & Validation Loss Curves (Track B Cleanroom)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Multi-Task Loss")
    ax1.set_ylim(bottom=1.0, top=max(max_loss * 1.24, max_loss + 1.1))
    ax1.grid(True, linestyle="--", alpha=0.32)
    ax1.legend(loc="upper right", fontsize=7.4, ncol=2, frameon=True, facecolor="white", framealpha=0.95)

    ax2.axhline(82.0, color="#009E73", linestyle="-.", linewidth=1.4, label="Locked P1 Gate (82.0%)")
    ax2.axhline(pcp_hsmm_pct, color="#D55E00", linestyle="--", linewidth=1.4, label=f"PCP+HSMM P1 ({pcp_hsmm_pct:.1f}%)")
    ax2.axhline(pcp_raw_pct, color="#777777", linestyle=":", linewidth=1.2, label=f"PCP Raw P1 ({pcp_raw_pct:.1f}%)")
    if p1_test_mean_pct is not None:
        ax2.axhline(p1_test_mean_pct, color="#000000", linestyle="-", linewidth=1.2, alpha=0.65, label=f"P1 Test Mean ({p1_test_mean_pct:.1f}%)")

    ax2.set_title("(b) Validation comp MajMin vs. Classical PCP Baselines")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("MajMin Accuracy (%)")
    ax2.set_xlim(0.5, max_ep + 0.8)
    ax2.set_ylim(0.0, 100.0)
    ax2.grid(True, linestyle="--", alpha=0.32)
    ax2.legend(loc="center right", bbox_to_anchor=(0.99, 0.44), fontsize=7.3, ncol=2, frameon=True, facecolor="white", framealpha=0.95)

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig2_training_convergence.png"
    pdf_path = out_dir / "fig2_training_convergence.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def generate_fig3(
    summary_json: Path = DEFAULT_04B1_SUMMARY,
    out_dir: Path = DEFAULT_FIGURES_DIR,
) -> tuple[Path, Path]:
    """Renders Figure 3 (`fig3_quality_confusion_matrix.{png,pdf}`) normalized 12-quality confusion matrix."""
    sj = json.loads(summary_json.read_text(encoding="utf-8"))
    cm_block = sj["p1_confusion_matrix_12x12"]["mode_b_hsmm_comp"]
    labels = list(cm_block["labels"])
    norm_mat = np.asarray(cm_block["row_normalized"], dtype=np.float64) * 100.0
    per_cls = cm_block["per_class"]
    macro_f1 = float(cm_block["macro_f1"]) * 100.0
    weighted_f1 = float(cm_block["weighted_f1"]) * 100.0

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
        }
    )

    fig, (ax_hm, ax_f1) = plt.subplots(1, 2, figsize=(13.6, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.85, 0.95]})
    plt.subplots_adjust(wspace=0.22)

    im = ax_hm.imshow(norm_mat, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.042, pad=0.03)
    cbar.set_label("Row-Normalized Recall (%)", fontsize=8.8)

    n_cls = len(labels)
    for r in range(n_cls):
        for c in range(n_cls):
            val = float(norm_mat[r, c])
            if val >= 0.5 or r == c:
                txt_col = "white" if val >= 52.0 else "#111111"
                weight = "bold" if r == c else "normal"
                ax_hm.text(c, r, f"{val:.1f}" if val >= 1.0 else f"{val:.1f}", ha="center", va="center", color=txt_col, fontsize=7.0, fontweight=weight)

    ax_hm.set_xticks(np.arange(n_cls))
    ax_hm.set_yticks(np.arange(n_cls))
    ax_hm.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.5)
    ax_hm.set_yticklabels(labels, fontsize=8.5)
    ax_hm.set_xlabel("Predicted Quality (Mode B Factored HSMM)")
    ax_hm.set_ylabel("Reference Quality (GuitarSet P1 comp)")
    ax_hm.set_title("(a) 12-Quality Normalized Confusion Matrix (P1 6-Fold comp)")

    # Right panel: Per-Class F1 & Support frames
    y_idx = np.arange(n_cls)
    f1_vals = [float(per_cls[lbl]["f1"]) * 100.0 for lbl in labels]
    supps = [int(per_cls[lbl]["support_frames"]) for lbl in labels]
    bar_cols = ["#0072B2" if s > 0 else "#BBBBBB" for s in supps]
    ax_f1.barh(y_idx, f1_vals, color=bar_cols, edgecolor="#222222", linewidth=0.5, height=0.68)
    ax_f1.invert_yaxis()
    ax_f1.axvline(macro_f1, color="#D55E00", linestyle="--", linewidth=1.3, zorder=1, label=f"Macro F1: {macro_f1:.1f}%")
    ax_f1.axvline(weighted_f1, color="#009E73", linestyle="-.", linewidth=1.3, zorder=1, label=f"Weighted F1: {weighted_f1:.1f}%")
    for i, (f1v, sp) in enumerate(zip(f1_vals, supps)):
        ax_f1.text(
            min(f1v + 1.5, 99.0),
            i,
            f"{f1v:.1f}% (n={sp:,})",
            va="center",
            ha="left",
            fontsize=7.3,
            color="#111111",
            zorder=3,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.6),
        )
    ax_f1.set_yticks(y_idx)
    ax_f1.set_yticklabels(labels, fontsize=8.5)
    ax_f1.set_xlim(0.0, 128.0)
    ax_f1.set_xticks([0, 20, 40, 60, 80, 100])
    ax_f1.set_xlabel("Per-Class F1 Score (%)")
    ax_f1.grid(axis="x", linestyle="--", alpha=0.32)
    ax_f1.spines["top"].set_visible(False)
    ax_f1.spines["right"].set_visible(False)
    ax_f1.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white")
    ax_f1.set_title("(b) Per-Quality F1 & Frame Support")

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig3_quality_confusion_matrix.png"
    pdf_path = out_dir / "fig3_quality_confusion_matrix.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def generate_fig4(
    pcp_csv: Path = DEFAULT_PCP_CSV,
    btc_raw_json: Path = DEFAULT_BTC_RAW,
    summary_04b1_json: Path = DEFAULT_04B1_SUMMARY,
    summary_04b3_json: Path = DEFAULT_04B3_SUMMARY,
    summary_04b4_json: Path = DEFAULT_04B4_SUMMARY,
    pareto_csv: Path = DEFAULT_04B2_PARETO_CSV,
    out_dir: Path = DEFAULT_FIGURES_DIR,
    summary_04b5_json: Path = DEFAULT_04B5_SUMMARY,
) -> tuple[Path, Path]:
    """Renders Figure 4 (`fig4_ablation_and_pareto.{png,pdf}`) at 300 DPI + vector PDF."""
    pcp_mean: dict[str, float] = {}
    with pcp_csv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["mode"] == "mode_b_rust_hsmm" and row["style"] == "comp" and row["fold"] == "mean":
                pcp_mean = {m: float(row[m]) * 100.0 for m in ("root", "majmin", "mirex", "triads", "sevenths")}
                break

    s_btc = json.loads(btc_raw_json.read_text(encoding="utf-8"))
    s_b1 = json.loads(summary_04b1_json.read_text(encoding="utf-8"))
    s_b3 = json.loads(summary_04b3_json.read_text(encoding="utf-8"))
    s_b4 = json.loads(summary_04b4_json.read_text(encoding="utf-8"))
    s_b5 = json.loads(summary_04b5_json.read_text(encoding="utf-8")) if summary_04b5_json.exists() else None

    btc_comp = s_btc["p1_lopo_6fold"]["direct_170"]["summary"]["comp"]["mean"]
    b1_comp = s_b1["p1_lopo_6fold"]["mode_b_hsmm"]["summary"]["comp"]["mean"]
    b3_comp = s_b3["p1_lopo_6fold"]["mode_b_hsmm"]["summary"]["comp"]["mean"]
    b4_comp = s_b4["p1_lopo_6fold"]["mode_b_hsmm"]["summary"]["comp"]["mean"]
    b5_comp = s_b5["p1_lopo_6fold"]["mode_b_hsmm"]["summary"]["comp"]["mean"] if s_b5 else None

    metrics = ("root", "majmin", "mirex", "triads", "sevenths")
    gates = {"root": 86.0, "majmin": 82.0, "mirex": 82.0, "triads": 78.0, "sevenths": 68.0}
    tick_labels = [
        f"Root\n(Gate ≥{gates['root']:.0f}%)",
        f"MajMin\n(Gate ≥{gates['majmin']:.0f}%)",
        f"MIREX\n(Gate ≥{gates['mirex']:.0f}%)",
        f"Triads\n(Gate ≥{gates['triads']:.0f}%)",
        f"Sevenths\n(Gate ≥{gates['sevenths']:.0f}%)",
    ]

    systems = [
        ("PCP Baseline (HSMM)", "#999999", [pcp_mean[m] for m in metrics]),
        ("BTC-ISMIR19 Raw (170-cls)", "#E69F00", [float(btc_comp[m]) * 100.0 for m in metrics]),
        ("Track B: asym_dual_hann (04B-1)", "#56B4E9", [float(b1_comp[m]) * 100.0 for m in metrics]),
        ("Track B: hybrid_asym_vqt (04B-3)", "#0072B2", [float(b3_comp[m]) * 100.0 for m in metrics]),
        ("Track A KD T=2.0 (04B-4)", "#E66100", [float(b4_comp[m]) * 100.0 for m in metrics]),
    ]
    if b5_comp is not None:
        systems.append(("Track A KD T=1.0 (04B-5, 4/6 Gates)", "#A50026", [float(b5_comp[m]) * 100.0 for m in metrics]))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.3,
            "ytick.labelsize": 8.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(15.4, 6.2), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.24)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Panel (a): Grouped Bar Comparison vs Locked Audit Gate Thresholds
    x = np.arange(len(metrics))
    n_sys = len(systems)
    w = 0.132 if n_sys == 6 else 0.155
    offsets = np.linspace(-0.5 * (n_sys - 1), 0.5 * (n_sys - 1), n_sys) * w
    top_idx = n_sys - 1
    for idx, (label, color, vals) in enumerate(systems):
        bars = ax1.bar(
            x + offsets[idx],
            vals,
            width=w * 0.93,
            color=color,
            edgecolor="#222222",
            linewidth=0.55,
            label=label,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax1.text(
                b.get_x() + b.get_width() / 2.0,
                v + 1.0,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=6.5 if n_sys == 6 else 6.8,
                color="#111111",
                fontweight="bold" if idx == top_idx else "normal",
                bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=0.3),
                zorder=6,
            )

    for xi, m in enumerate(metrics):
        span = (0.5 * n_sys + 0.15) * w
        ax1.plot(
            [xi - span, xi + span],
            [gates[m], gates[m]],
            color="#B00020",
            linestyle="--",
            linewidth=1.55,
            zorder=4,
            label="Locked audit_gate.py threshold" if xi == 0 else None,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(tick_labels)
    ax1.set_ylabel("GuitarSet P1 6-Fold comp Accuracy (%)")
    ax1.set_ylim(0.0, 118.0)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="upper right", ncol=2, fontsize=6.9, frameon=True, facecolor="white", framealpha=0.94)
    ax1.set_title("(a) Model Progression vs. Locked P1 comp Gate Thresholds (Mode B HSMM)")

    # Panel (b): Real-Time Accuracy vs Algorithmic Latency Pareto Curve
    series_map: dict[tuple[str, int, int], list[tuple[float, float, int, bool]]] = {}
    pareto_pts: list[tuple[float, float]] = []
    hsmm_2fold_vqt = 80.20
    with pareto_csv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            wn = str(row["window_name"])
            wl = int(row["window_len"])
            la = int(row["lookahead"])
            dec = str(row["decoder"])
            maj = float(row["mean_comp_majmin"]) * 100.0
            if dec == "mode_b_hsmm" and wn == "hybrid_asym_vqt":
                hsmm_2fold_vqt = maj
            if row["is_realtime"] != "True" or dec == "mode_a_raw":
                continue
            lat = float(row["algorithmic_latency_ms"])
            lv = int(row["viterbi_lag"])
            is_par = row["is_pareto_optimal_majmin"] == "True"
            series_map.setdefault((wn, wl, la), []).append((lat, maj, lv, is_par))
            if is_par:
                pareto_pts.append((lat, maj))

    curve_specs = [
        (("sym_hann", 32, 2), "sym_hann (W=32, L_a=2, 2-fold)", "#888888", ":", "v", 1.3),
        (("causal_gammatone", 32, 2), "causal_gammatone (W=32, L_a=2, 2-fold)", "#009E73", "-.", "^", 1.4),
        (("asym_dual_hann", 32, 2), "asym_dual_hann (W=32, L_a=2, 2-fold)", "#56B4E9", "--", "s", 1.4),
        (("asym_dual_hann", 44, 2), "asym_dual_hann (W=44, L_a=2, 2-fold)", "#CC79A7", "--", "D", 1.5),
        (("hybrid_asym_vqt", 32, 2), "Track B hybrid_asym_vqt (W=32, L_a=2, 2-fold)", "#0072B2", "-", "o", 2.0),
    ]
    for key, lbl, col, ls, mk, lw in curve_specs:
        pts = sorted(series_map.get(key, []), key=lambda t: t[0])
        if pts:
            ax2.plot(
                [p[0] for p in pts],
                [p[1] for p in pts],
                color=col,
                linestyle=ls,
                marker=mk,
                markersize=4.8,
                linewidth=lw,
                label=lbl,
                zorder=3,
            )

    if pareto_pts:
        pareto_sorted = sorted(pareto_pts, key=lambda t: t[0])
        ax2.plot(
            [p[0] for p in pareto_sorted],
            [p[1] for p in pareto_sorted],
            color="#111111",
            linestyle="--",
            linewidth=1.35,
            alpha=0.8,
            zorder=4,
            label="2-Fold Real-Time Pareto Frontier",
        )

    # Overlay Track A KD 6-fold real-time curve (winning T=1.0 if present, else T=2.0)
    s_kd_rt = s_b5 if s_b5 is not None else s_b4
    kd_rt_label = "Track A KD T=1.0 hybrid_asym_vqt (6-Fold P1)" if s_b5 is not None else "Track A KD T=2.0 hybrid_asym_vqt (6-Fold P1)"
    kd_rt_col = "#A50026" if s_b5 is not None else "#D55E00"
    kd_pts: list[tuple[float, float, int]] = []
    for lv in (0, 1, 2, 4, 8):
        dk = f"live_lv{lv}"
        if dk in s_kd_rt["p1_lopo_6fold"]:
            lat_ms = 63.82 + (2 + lv) * 46.44
            maj_pct = float(s_kd_rt["p1_lopo_6fold"][dk]["summary"]["comp"]["mean"]["majmin"]) * 100.0
            kd_pts.append((lat_ms, maj_pct, lv))
    if kd_pts:
        ax2.plot(
            [p[0] for p in kd_pts],
            [p[1] for p in kd_pts],
            color=kd_rt_col,
            linestyle="-",
            marker="*",
            markersize=8.5,
            linewidth=2.3,
            zorder=5,
            label=kd_rt_label,
        )
        ann_offsets = {
            0: (14, 13),
            2: (-18, 12),
            4: (10, -23),
            8: (-18, -24),
        }
        for lat_ms, maj_pct, lv in kd_pts:
            if lv in ann_offsets:
                dx, dy = ann_offsets[lv]
                ax2.annotate(
                    f"L_v={lv}\n({lat_ms:.0f}ms, {maj_pct:.1f}%)",
                    xy=(lat_ms, maj_pct),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha="center",
                    fontsize=6.9,
                    color="#7A0019" if s_b5 is not None else "#9E3B00",
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=kd_rt_col, lw=0.7),
                    bbox=dict(facecolor="white", alpha=0.84, edgecolor="none", pad=0.6),
                    zorder=6,
                )

    if b5_comp is not None:
        kd_t1_hsmm_pct = float(b5_comp["majmin"]) * 100.0
        ax2.axhline(
            kd_t1_hsmm_pct,
            color="#A50026",
            linestyle="-.",
            linewidth=1.5,
            zorder=2,
            label=f"Offline Mode B HSMM (Track A KD T=1.0: {kd_t1_hsmm_pct:.2f}%)",
        )
    kd_hsmm_pct = float(b4_comp["majmin"]) * 100.0
    ax2.axhline(
        kd_hsmm_pct,
        color="#E66100",
        linestyle=":",
        linewidth=1.35,
        zorder=2,
        label=f"Offline Mode B HSMM (Track A KD T=2.0: {kd_hsmm_pct:.2f}%)",
    )
    ax2.axhline(
        hsmm_2fold_vqt,
        color="#0072B2",
        linestyle=":",
        linewidth=1.25,
        zorder=2,
        label=f"Offline Mode B HSMM (Track B VQT 2-fold: {hsmm_2fold_vqt:.2f}%)",
    )

    ax2.set_xlabel("Theoretical Algorithmic Latency: group_delay + (L_a + L_v) × 46.44 ms")
    ax2.set_ylabel("GuitarSet comp MajMin Accuracy (%)")
    ax2.set_xlim(115.0, 735.0)
    ax2.set_ylim(68.2, 83.8)
    ax2.grid(True, linestyle="--", alpha=0.32, zorder=0)
    ax2.legend(loc="lower right", fontsize=6.4, frameon=True, facecolor="white", framealpha=0.94)
    ax2.set_title("(b) Real-Time Streaming Accuracy vs. Latency Pareto Curves")

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig4_ablation_and_pareto.png"
    pdf_path = out_dir / "fig4_ablation_and_pareto.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def generate_fig5(
    parity_json: Path = DEFAULT_05_PARITY,
    cpu_bench_json: Path = DEFAULT_05_CPU_BENCH,
    out_dir: Path = DEFAULT_FIGURES_DIR,
) -> tuple[Path, Path]:
    """Renders Figure 5 (`fig5_onnx_quantization_benchmark.{png,pdf}`) at 300 DPI + vector PDF."""
    par = json.loads(parity_json.read_text(encoding="utf-8"))
    cpu = json.loads(cpu_bench_json.read_text(encoding="utf-8"))

    variants = ("fp32", "fp16", "int8")
    var_labels = ("ONNX FP32\n(Opset 17)", "ONNX FP16\n(Mixed Weights)", "ONNX INT8\n(MatMul-Only)")
    x = np.arange(len(variants))
    w = 0.34

    b_par = par["tracks"]["B"]["parity"]["parity_vs_pytorch"]
    a_par = par["tracks"]["A"]["parity"]["parity_vs_pytorch"]
    b_cpu = cpu["tracks"]["B"]["local_cpu_benchmark"]
    a_cpu = cpu["tracks"]["A"]["local_cpu_benchmark"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(15.4, 5.8), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.25)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Panel (a): ONNX File Size (MB) vs 8.0 MB Gate + Real-Data Parity Annotations
    b_sizes = [float(b_par[v]["onnx_audit"]["size_mb"]) for v in variants]
    a_sizes = [float(a_par[v]["onnx_audit"]["size_mb"]) for v in variants]

    bars_b = ax1.bar(
        x - 0.205,
        b_sizes,
        width=0.33,
        color="#0072B2",
        edgecolor="#222222",
        linewidth=0.6,
        label="Track B Cleanroom (MIT, fretcraft-onnx)",
        zorder=3,
    )
    bars_a = ax1.bar(
        x + 0.205,
        a_sizes,
        width=0.33,
        color="#A50026",
        edgecolor="#222222",
        linewidth=0.6,
        label="Track A KD T=1.0 (CC BY-NC-SA 4.0)",
        zorder=3,
    )

    for b_bar, vk in zip(bars_b, variants):
        pv = b_par[vk]
        sz = float(pv["onnx_audit"]["size_mb"])
        agr = float(pv["top1_agreement"]["state_133"]) * 100.0
        dmj = float(pv["delta_majmin_pp"]["max_delta_pp"])
        ax1.text(
            b_bar.get_x() + b_bar.get_width() / 2.0,
            sz + 0.16,
            f"{sz:.2f} MB\nAgr {agr:.2f}%\nΔ {dmj:.3f}pp",
            ha="center",
            va="bottom",
            fontsize=6.4,
            color="#003E6B",
            fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.86, edgecolor="none", pad=0.3),
            zorder=5,
        )
    for a_bar, vk in zip(bars_a, variants):
        pv = a_par[vk]
        sz = float(pv["onnx_audit"]["size_mb"])
        agr = float(pv["top1_agreement"]["state_133"]) * 100.0
        dmj = float(pv["delta_majmin_pp"]["max_delta_pp"])
        ax1.text(
            a_bar.get_x() + a_bar.get_width() / 2.0,
            sz + 0.16,
            f"{sz:.2f} MB\nAgr {agr:.2f}%\nΔ {dmj:.3f}pp",
            ha="center",
            va="bottom",
            fontsize=6.4,
            color="#7A0019",
            fontweight="bold",
            bbox=dict(facecolor="white", alpha=0.86, edgecolor="none", pad=0.3),
            zorder=5,
        )

    ax1.axhline(8.0, color="#B00020", linestyle="--", linewidth=1.6, zorder=4, label="Max Web Size Gate (< 8.0 MB)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(var_labels)
    ax1.set_ylabel("Exported ONNX Binary Size (MB)")
    ax1.set_ylim(0.0, 9.2)
    ax1.set_yticks([0, 2, 4, 6, 8])
    ax1.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.94)
    ax1.set_title("(a) Footprint & P2+P3 Parity (Gates: <8 MB, Top-1 ≥96%, |ΔMajMin| <1.0 pp)")

    # Panel (b): Native CPU Latency (numThreads=1, [1, 32, 144]) & RTF vs 46.44 ms Hop
    b_p50 = [float(b_cpu[v]["p50_ms"]) for v in variants]
    b_p95 = [float(b_cpu[v]["p95_ms"]) for v in variants]
    a_p50 = [float(a_cpu[v]["p50_ms"]) for v in variants]
    a_p95 = [float(a_cpu[v]["p95_ms"]) for v in variants]

    w4 = 0.18
    off = np.array([-1.5, -0.5, 0.5, 1.5]) * w4
    series_b = [
        (off[0], b_p50, "#56B4E9", "Track B p50 (ms)"),
        (off[1], b_p95, "#0072B2", "Track B p95 (ms)"),
        (off[2], a_p50, "#F4A582", "Track A p50 (ms)"),
        (off[3], a_p95, "#A50026", "Track A p95 (ms)"),
    ]
    hop_ms = float(b_cpu["int8"]["hop_ms"])
    for dx, vals, col, lbl in series_b:
        bars = ax2.bar(
            x + dx,
            vals,
            width=w4 * 0.92,
            color=col,
            edgecolor="#222222",
            linewidth=0.55,
            label=lbl,
            zorder=3,
        )
        for bar, v in zip(bars, vals):
            rtf = v / hop_ms
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 0.35,
                f"{v:.2f}ms\n({rtf:.2f}x)",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=6.7,
                color="#111111",
                bbox=dict(facecolor="white", alpha=0.84, edgecolor="none", pad=0.25),
                zorder=5,
            )

    ax2.axhline(hop_ms, color="#009E73", linestyle="--", linewidth=1.6, zorder=4, label=f"1.0x Hop Budget ({hop_ms:.2f} ms)")
    ax2.text(
        2.42,
        hop_ms * 0.93,
        "12x–18x faster than real-time",
        ha="right",
        va="top",
        fontsize=8.0,
        color="#00664B",
        fontweight="bold",
        bbox=dict(facecolor="white", alpha=0.88, edgecolor="#009E73", linewidth=0.6, pad=2.0),
        zorder=5,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(var_labels)
    ax2.set_ylabel("Latency per [1, 32, 144] Window (ms)")
    ax2.set_ylim(0.0, 54.0)
    ax2.set_yticks([0, 10, 20, 30, 40, 50])
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(loc="upper left", ncol=2, fontsize=7.2, frameon=True, facecolor="white", framealpha=0.94)
    ax2.set_title("(b) Native CPU Latency (numThreads=1) & Real-Time Factor (RTF)")

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig5_onnx_quantization_benchmark.png"
    pdf_path = out_dir / "fig5_onnx_quantization_benchmark.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def generate_fig6(
    cpu_bench_json: Path = DEFAULT_05_CPU_BENCH,
    playwright_bench_json: Path = DEFAULT_06B_BENCH,
    out_dir: Path = DEFAULT_FIGURES_DIR,
) -> tuple[Path, Path]:
    """Renders Figure 6 (`fig6_web_browser_benchmark.{png,pdf}`) from real Stage 05 & 06B logs."""
    cpu = json.loads(cpu_bench_json.read_text(encoding="utf-8"))
    pw = json.loads(playwright_bench_json.read_text(encoding="utf-8"))

    hop_ms = float(pw.get("hop_ms", 46.4399))
    native_b = cpu["tracks"]["B"]["local_cpu_benchmark"]["int8"]
    desk = pw["scenarios"]["scenario3_live_desktop"]
    mob = pw["scenarios"]["scenario4_mobile_cdp_4x"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig = plt.figure(figsize=(15.4, 5.9), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.08, 1.0], wspace=0.25)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    # Panel (a): Per-Hop Latency (ms, log scale) & RTF across Native CPU vs Desktop WASM vs Mobile CDP 4x
    envs = [
        "Native CPU\n(ORT numThreads=1)",
        "Desktop Chromium\n(WASM numThreads=1)",
        "Mobile CDP 4x\n(390x844 Throttle)",
    ]
    p50_vals = [
        float(native_b["p50_ms"]),
        float(desk["total_hop_ms"]["p50"]),
        float(mob["total_hop_ms"]["p50"]),
    ]
    p95_vals = [
        float(native_b["p95_ms"]),
        float(desk["total_hop_ms"]["p95"]),
        float(mob["total_hop_ms"]["p95"]),
    ]
    x = np.arange(len(envs))
    bw = 0.34

    bars_50 = ax1.bar(
        x - bw / 2 - 0.02,
        p50_vals,
        width=bw,
        color="#0072B2",
        edgecolor="#1E293B",
        linewidth=0.65,
        label="p50 Latency (ms / hop)",
        zorder=3,
    )
    bars_95 = ax1.bar(
        x + bw / 2 + 0.02,
        p95_vals,
        width=bw,
        color="#E69F00",
        edgecolor="#1E293B",
        linewidth=0.65,
        label="p95 Latency (ms / hop)",
        zorder=3,
    )

    for bar, v in zip(bars_50, p50_vals):
        rtf = v / hop_ms
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v * 1.16,
            f"{v:.1f} ms\n({rtf:.2f}x)",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#003E6B",
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=0.4),
            zorder=5,
        )
    for bar, v in zip(bars_95, p95_vals):
        rtf = v / hop_ms
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v * 1.16,
            f"{v:.1f} ms\n({rtf:.2f}x)",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#8A5200",
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=0.4),
            zorder=5,
        )

    ax1.axhline(
        hop_ms * 0.10,
        color="#009E73",
        linestyle=":",
        linewidth=1.7,
        zorder=4,
        label=f"RTF = 0.10x Target ({hop_ms * 0.10:.2f} ms)",
    )
    ax1.axhline(
        hop_ms,
        color="#C0392B",
        linestyle="--",
        linewidth=1.7,
        zorder=4,
        label=f"RTF = 1.00x Hop Budget ({hop_ms:.2f} ms)",
    )
    ax1.set_yscale("log")
    ax1.set_ylim(1.0, 950.0)
    ax1.set_yticks([1, 2, 5, 10, 20, 50, 100, 200, 500])
    ax1.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xticks(x)
    ax1.set_xticklabels(envs)
    ax1.set_ylabel("Per-Hop Processing Latency (ms, log scale)")
    ax1.grid(axis="y", which="major", linestyle="--", alpha=0.35, zorder=0)
    ax1.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)
    ax1.set_title("(a) Track B INT8 Compute Latency & RTF (DSP+ONNX, COOP/COEP OFF)")

    # Panel (b): Empirical End-to-End Chord Latency (`latency_e2e_ms`) Desktop vs Mobile 4x
    modes = [
        "Tentative\n(Forward Filter)",
        "Committed\n(Viterbi L_v=1)",
        "Committed\n(Viterbi L_v=2)",
    ]
    d_p50 = [
        float(desk["latency_e2e_tentative_ms"]["p50"]),
        float(desk["latency_e2e_lv1_ms"]["p50"]),
        float(desk["latency_e2e_lv2_ms"]["p50"]),
    ]
    d_p95 = [
        float(desk["latency_e2e_tentative_ms"]["p95"]),
        float(desk["latency_e2e_lv1_ms"]["p95"]),
        float(desk["latency_e2e_lv2_ms"]["p95"]),
    ]
    m_p50 = [
        float(mob["latency_e2e_tentative_ms"]["p50"]),
        float(mob["latency_e2e_lv1_ms"]["p50"]),
        float(mob["latency_e2e_lv2_ms"]["p50"]),
    ]
    m_p95 = [
        float(mob["latency_e2e_tentative_ms"]["p95"]),
        float(mob["latency_e2e_lv1_ms"]["p95"]),
        float(mob["latency_e2e_lv2_ms"]["p95"]),
    ]

    x2 = np.arange(len(modes))
    bw2 = 0.34
    d_bars = ax2.bar(
        x2 - bw2 / 2 - 0.02,
        d_p50,
        width=bw2,
        color="#3B6EF6",
        edgecolor="#1E293B",
        linewidth=0.65,
        label="Desktop WASM p50 (whisker = p95)",
        zorder=3,
    )
    m_bars = ax2.bar(
        x2 + bw2 / 2 + 0.02,
        m_p50,
        width=bw2,
        color="#8E44AD",
        edgecolor="#1E293B",
        linewidth=0.65,
        label="Mobile CDP 4x p50 (whisker = p95)",
        zorder=3,
    )

    # Upper p95 whiskers
    for bar, v50, v95 in zip(d_bars, d_p50, d_p95):
        cx = bar.get_x() + bar.get_width() / 2.0
        if v95 > v50:
            ax2.plot([cx, cx], [v50, v95], color="#1E3A8A", linewidth=1.4, zorder=4)
            ax2.plot([cx - 0.06, cx + 0.06], [v95, v95], color="#1E3A8A", linewidth=1.4, zorder=4)
        ax2.text(
            cx,
            max(v50, v95) + 16,
            f"p50 {v50:.0f}\np95 {v95:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color="#1E3A8A",
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=0.35),
            zorder=5,
        )

    for bar, v50, v95 in zip(m_bars, m_p50, m_p95):
        cx = bar.get_x() + bar.get_width() / 2.0
        if v95 > v50:
            ax2.plot([cx, cx], [v50, v95], color="#5B2C6F", linewidth=1.4, zorder=4)
            ax2.plot([cx - 0.06, cx + 0.06], [v95, v95], color="#5B2C6F", linewidth=1.4, zorder=4)
        ax2.text(
            cx,
            max(v50, v95) + 16,
            f"p50 {v50:.0f}\np95 {v95:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color="#5B2C6F",
            bbox=dict(facecolor="white", alpha=0.88, edgecolor="none", pad=0.35),
            zorder=5,
        )

    ax2.axhline(
        250.0,
        color="#009E73",
        linestyle="--",
        linewidth=1.8,
        zorder=4,
        label="Desktop Interactive Target (< 250 ms)",
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(modes)
    ax2.set_ylabel("Empirical End-to-End Latency (ms)")
    ax2.set_ylim(0.0, 690.0)
    ax2.set_yticks([0, 100, 200, 250, 300, 400, 500, 600])
    ax2.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.95)
    ax2.set_title("(b) Empirical E2E Onset-to-DOM Latency (AudioWorklet -> React UI)")

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig6_web_browser_benchmark.png"
    pdf_path = out_dir / "fig6_web_browser_benchmark.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, pdf_path


def generate_fig7(
    live_png: Path,
    studio_png: Path,
    out_dir: Path = DEFAULT_FIGURES_DIR,
) -> tuple[Path, Path]:
    """Composes Figure 7 (`fig7_web_studio_interface.{png,pdf}`) from HiDPI Playwright screenshots."""
    img_live = plt.imread(str(live_png))
    img_studio = plt.imread(str(studio_png))

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
        }
    )

    fig = plt.figure(figsize=(16.2, 6.8), dpi=300, facecolor="#FFFFFF")
    gs = fig.add_gridspec(1, 2, wspace=0.07)

    panels = [
        (gs[0, 0], img_live, "(a) Mode Live Mic — AudioWorklet, Fixed-Lag Viterbi (L_v=2) & Live Tuner"),
        (gs[0, 1], img_studio, "(b) Mode File Studio — Factored HSMM, Waveform Timeline & Smart Auto-Capo"),
    ]
    for spec, img, title in panels:
        ax = fig.add_subplot(spec)
        ax.imshow(img, interpolation="lanczos")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("#CBD5E8")
            spine.set_linewidth(1.4)
        ax.set_title(title, pad=10, fontsize=9.2, fontweight="bold", color="#141B2D")

    fig.text(
        0.5,
        0.015,
        "FretCraft Studio v1.2 — Glass-Clay Light (#F4F6FB) · Bilingual ID/EN · Track B MIT INT8 (1.38 MB, WebCrypto SHA-256) · Dedicated Module Worker (numThreads=1, COOP/COEP OFF)",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#4C5873",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig7_web_studio_interface.png"
    pdf_path = out_dir / "fig7_web_studio_interface.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate FretCraft publication figures (fig1..fig7)")
    parser.add_argument(
        "--fig",
        choices=["fig1", "fig2", "fig3", "fig4", "fig5", "fig6", "fig7", "04b1", "04b4", "05", "06b", "all"],
        default="fig1",
    )
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--epoch-csv", type=Path, default=DEFAULT_EPOCH_METRICS_CSV)
    parser.add_argument("--summary-04b1", type=Path, default=DEFAULT_04B1_SUMMARY)
    parser.add_argument("--summary-04b3", type=Path, default=DEFAULT_04B3_SUMMARY)
    parser.add_argument("--btc-raw", type=Path, default=DEFAULT_BTC_RAW)
    parser.add_argument("--summary-04b4", type=Path, default=DEFAULT_04B4_SUMMARY)
    parser.add_argument("--summary-04b5", type=Path, default=DEFAULT_04B5_SUMMARY)
    parser.add_argument("--pareto-csv", type=Path, default=DEFAULT_04B2_PARETO_CSV)
    parser.add_argument("--parity-05", type=Path, default=DEFAULT_05_PARITY)
    parser.add_argument("--cpu-bench-05", type=Path, default=DEFAULT_05_CPU_BENCH)
    parser.add_argument("--bench-06b", type=Path, default=DEFAULT_06B_BENCH)
    parser.add_argument("--fig7-live-png", type=Path, default=None)
    parser.add_argument("--fig7-studio-png", type=Path, default=None)
    parser.add_argument("--pcp-csv", type=Path, default=DEFAULT_PCP_CSV)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.fig in ("fig1", "all"):
        out1 = args.out_dir or DEFAULT_OUT_DIR
        png_p, pdf_p = generate_fig1(args.csv, args.audit, out1)
        print(f"Generated Fig 1: {png_p} ({png_p.stat().st_size} B) & {pdf_p} ({pdf_p.stat().st_size} B)")
    if args.fig in ("fig2", "04b1", "all"):
        out2 = args.out_dir or DEFAULT_FIGURES_DIR
        p2_png, p2_pdf = generate_fig2(args.epoch_csv, args.summary_04b1, args.pcp_csv, out2)
        print(f"Generated Fig 2: {p2_png} ({p2_png.stat().st_size} B) & {p2_pdf} ({p2_pdf.stat().st_size} B)")
    if args.fig in ("fig3", "04b1", "all"):
        out3 = args.out_dir or DEFAULT_FIGURES_DIR
        p3_png, p3_pdf = generate_fig3(args.summary_04b1, out3)
        print(f"Generated Fig 3: {p3_png} ({p3_png.stat().st_size} B) & {p3_pdf} ({p3_pdf.stat().st_size} B)")
    if args.fig in ("fig4", "04b4", "all"):
        out4 = args.out_dir or DEFAULT_FIGURES_DIR
        p4_png, p4_pdf = generate_fig4(
            args.pcp_csv,
            args.btc_raw,
            args.summary_04b1,
            args.summary_04b3,
            args.summary_04b4,
            args.pareto_csv,
            out4,
            args.summary_04b5,
        )
        print(f"Generated Fig 4: {p4_png} ({p4_png.stat().st_size} B) & {p4_pdf} ({p4_pdf.stat().st_size} B)")
    if args.fig in ("fig5", "05", "all"):
        out5 = args.out_dir or DEFAULT_FIGURES_DIR
        p5_png, p5_pdf = generate_fig5(args.parity_05, args.cpu_bench_05, out5)
        print(f"Generated Fig 5: {p5_png} ({p5_png.stat().st_size} B) & {p5_pdf} ({p5_pdf.stat().st_size} B)")
    if args.fig in ("fig6", "06b", "all"):
        out6 = args.out_dir or DEFAULT_FIGURES_DIR
        p6_png, p6_pdf = generate_fig6(args.cpu_bench_05, args.bench_06b, out6)
        print(f"Generated Fig 6: {p6_png} ({p6_png.stat().st_size} B) & {p6_pdf} ({p6_pdf.stat().st_size} B)")
    if args.fig in ("fig7", "06b"):
        if args.fig7_live_png and args.fig7_studio_png:
            out7 = args.out_dir or DEFAULT_FIGURES_DIR
            p7_png, p7_pdf = generate_fig7(args.fig7_live_png, args.fig7_studio_png, out7)
            print(f"Generated Fig 7: {p7_png} ({p7_png.stat().st_size} B) & {p7_pdf} ({p7_pdf.stat().st_size} B)")
        elif args.fig == "fig7":
            raise SystemExit("--fig7-live-png and --fig7-studio-png are required for --fig fig7")


if __name__ == "__main__":
    main()
