"""V2 phase 1 figures from the released V1 means.

Usage:
    python analysis_v2/analyze_existing.py
    python analysis_v2/plot_results.py

For a stand-alone preview before copying into ML_BIRD:
    python analysis_v2/plot_results.py --summary analysis_v2/preview_v1_means.csv --out analysis_v2/preview_figures
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = ("ERM", "MixedERM", "GroupDRO", "DFR", "ShortcutProbe")
MODELS = (("resnet50", "ResNet-50"), ("eupe_vitt16", "EUPE ViT-T/16"))


def load(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return {(r["model"], r["method"]): r for r in rows}


def metric(rows, model, key):
    return np.array([float(rows[(model, m)][key + "_pct"]) for m in METHODS])


def setup(ax, title, ylabel="Accuracy (%)"):
    ax.set_title(title, fontsize=13, pad=12)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=.24)
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)


def save(fig, path):
    fig.tight_layout(pad=1.5)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("Saved", path)


def main():
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", type=Path, default=repo / "analysis_v2/results/summary_by_method.csv")
    ap.add_argument("--out", type=Path, default=repo / "analysis_v2/results/figures")
    args = ap.parse_args()
    if not args.summary.is_file():
        ap.error(f"Missing {args.summary}. Run analyze_existing.py first.")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = load(args.summary)

    for model, nice in MODELS:
        # Figure 1: do not hide the original-accuracy trade-off behind only a gap.
        fig, ax = plt.subplots(figsize=(11.2, 5.3))
        x = np.arange(len(METHODS))
        for j, (key, label) in enumerate((('original', 'Original'), ('same', 'Same-source'), ('cross', 'Cross-source'))):
            ax.bar(x + (j - 1) * .25, metric(rows, model, key), width=.23, label=label)
        setup(ax, f"{nice} | accuracy across input conditions")
        ax.set_xticks(x, METHODS)
        ax.set_ylim(0, 100)
        ax.legend(loc="upper right", ncol=3, frameon=False)
        save(fig, args.out / f"01_accuracy_{model}.png")

        # Figure 2: foreground-only and background-only tests are diagnostic, not proof.
        fig, ax = plt.subplots(figsize=(9.2, 5.1))
        methods = ("ERM", "MixedERM", "GroupDRO", "DFR", "ShortcutProbe")
        x = np.arange(len(methods))
        fg = metric(rows, model, 'gray')
        bg = metric(rows, model, 'background_only')
        ax.bar(x-.19, fg, .38, label="Foreground only (gray)")
        ax.bar(x+.19, bg, .38, label="Background only")
        setup(ax, f"{nice} | foreground / background diagnostic accuracy")
        ax.set_xticks(x, methods)
        ax.set_ylim(0, 100)
        ax.axhline(5, linestyle='--', linewidth=1, label="Uniform 20-class chance (5%)")
        ax.legend(frameon=False, loc="upper right")
        save(fig, args.out / f"02_fg_bg_{model}.png")

        # Figure 3: Pareto/trade-off view, both axes benefit from higher accuracy.
        fig, ax = plt.subplots(figsize=(8.4, 6.3))
        orig = metric(rows, model, 'original')
        cross = metric(rows, model, 'cross')
        ax.scatter(orig, cross, s=88, zorder=3)
        for method, a, b in zip(METHODS, orig, cross):
            ax.annotate(method, (a, b), xytext=(7, 5), textcoords="offset points", fontsize=9)
        setup(ax, f"{nice} | natural-scene vs cross-source trade-off", "Cross-source accuracy (%)")
        ax.set_xlabel("Original accuracy (%)")
        ax.set_xlim(max(0, orig.min()-9), min(100, orig.max()+15))
        ax.set_ylim(max(0, cross.min()-10), min(100, cross.max()+10))
        save(fig, args.out / f"03_tradeoff_{model}.png")

        # Figure 4: accuracy gap and flip rate are distinct quantities.
        fig, ax = plt.subplots(figsize=(9.1, 4.9))
        x = np.arange(len(METHODS))
        gap = metric(rows, model, 'same_minus_cross')
        flip = metric(rows, model, 'flip_rate')
        ax.bar(x-.19, gap, .38, label="Same - Cross accuracy gap (pp)")
        ax.bar(x+.19, flip, .38, label="Same / Cross flip rate (%)")
        setup(ax, f"{nice} | background-source response", "Percentage / percentage points")
        ax.set_xticks(x, METHODS)
        ax.set_ylim(0, max(65, (np.r_[gap, flip].max()+9)))
        ax.legend(frameon=False)
        save(fig, args.out / f"04_gap_flip_{model}.png")

    print("V1 figures complete. These plots do NOT contain new BSS or per-image results.")


if __name__ == "__main__":
    main()
