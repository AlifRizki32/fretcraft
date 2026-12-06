"""Reproducible publication figure generator for FretCraft v1.2 (`docs/paper/figs/`).

Stage 02B generates:
- `docs/paper/figs/fig1_corpus_distribution.png` (300 DPI)
- `docs/paper/figs/fig1_corpus_distribution.pdf` (vector)

Reads exclusively from locked Stage-02B JSON/CSV artifacts (`corpus_distribution_summary.csv` and
`phase02b_shards_audit.json`), obeying the Zero-Local-Dataset policy.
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figure 1 from Stage 02B artifacts")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    png_p, pdf_p = generate_fig1(args.csv, args.audit, args.out_dir)
    print(f"Generated Fig 1: {png_p} ({png_p.stat().st_size} B) & {pdf_p} ({pdf_p.stat().st_size} B)")


if __name__ == "__main__":
    main()
