"""Reproducible publication figure generator for FretCraft v1.2 (`docs/paper/figs/`).

Stage 02B generates:
- `docs/paper/figs/fig1_corpus_distribution.{png,pdf}`

Stage 04B-1 generates (`docs/paper/figures/`):
- `fig2_training_convergence.{png,pdf}` (300 DPI + vector PDF)
- `fig3_quality_confusion_matrix.{png,pdf}` (300 DPI + vector PDF)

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


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate FretCraft publication figures (fig1, fig2, fig3)")
    parser.add_argument("--fig", choices=["fig1", "fig2", "fig3", "04b1", "all"], default="fig1")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--epoch-csv", type=Path, default=DEFAULT_EPOCH_METRICS_CSV)
    parser.add_argument("--summary-04b1", type=Path, default=DEFAULT_04B1_SUMMARY)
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


if __name__ == "__main__":
    main()
