"""Plots for phase 2, after compute_sensitivity.py succeeds.

  python analysis_v2/plot_sensitivity.py

Plots the same foreground observations for ERM and GroupDRO, plus a comparison
of foreground-only accuracy against centered-logit background response.
"""
from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = ("ERM", "MixedERM", "GroupDRO", "DFR", "ShortcutProbe")
MODELS = (("resnet50", "ResNet-50"), ("eupe_vitt16", "EUPE ViT-T/16"))


def read(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=repo / "analysis_v2/results")
    ap.add_argument("--seed", type=int, default=20261201)
    args = ap.parse_args()
    summary_file = args.results / "sensitivity_summary.csv"
    paired_file = args.results / "per_image_sensitivity.csv.gz"
    if not summary_file.is_file() or not paired_file.is_file():
        ap.error("Missing sensitivity outputs. Run compute_sensitivity.py after preparing V1 run features.")
    summary = read(summary_file)
    dest = args.results / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    with gzip.open(paired_file, "rt", encoding="utf-8", newline="") as fh:
        pairs = {model: {"ERM": {}, "GroupDRO": {}} for model, _ in MODELS}
        for line in csv.DictReader(fh):
            if int(line["seed"]) != args.seed:
                continue
            model = line["model"]
            method = line["method"]
            if model in pairs and method in pairs[model]:
                pairs[model][method][str(line["index"])] = (
                    float(line["bss_margin"]), float(line["centered_logit_response"]))

    for model, nice in MODELS:
        rows = [r for r in summary if r["model"] == model]
        if not rows:
            continue
        # Method-level chart: compare foreground-only capacity with background response.
        fig, ax = plt.subplots(figsize=(8.6, 6))
        for method in METHODS:
            matched = [r for r in rows if r["method"] == method]
            if not matched:
                continue
            x = np.array([100*float(r["foreground_only_accuracy"]) for r in matched])
            y = np.array([float(r["mean_centered_logit_response"]) for r in matched])
            ax.scatter(x.mean(), y.mean(), s=90)
            ax.annotate(method, (x.mean(), y.mean()), xytext=(5, 5), textcoords="offset points")
            if len(matched) > 1:
                ax.errorbar(x.mean(), y.mean(), xerr=x.std(ddof=1), yerr=y.std(ddof=1),
                            fmt="none", capsize=3, alpha=.6)
        ax.set_title(f"{nice} | foreground recognition vs background logit response")
        ax.set_xlabel("Foreground-only accuracy (%)  [higher = better]")
        ax.set_ylabel("Mean centered-logit background response  [lower = better]")
        ax.grid(alpha=.25)
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        path = dest / f"05_foreground_vs_bg_response_{model}.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print("Saved", path)

        # Each foreground is matched across ERM and GroupDRO; detect heterogeneity.
        baseline = pairs[model]["ERM"]
        updated = pairs[model]["GroupDRO"]
        shared_ids = sorted(baseline.keys() & updated.keys())
        if not shared_ids:
            continue
        fig, ax = plt.subplots(figsize=(7.5, 6.8))
        x = np.array([baseline[key][1] for key in shared_ids])
        y = np.array([updated[key][1] for key in shared_ids])
        limit = max(np.quantile(np.r_[x, y], .99) * 1.1, 0.1)
        ax.scatter(x, y, s=7, alpha=.16, rasterized=True)
        ax.plot([0, limit], [0, limit], linestyle="--", linewidth=1, label="No change")
        ax.set_xlim(0, limit)
        ax.set_ylim(0, limit)
        ax.set_xlabel("ERM background response (same test foreground)")
        ax.set_ylabel("GroupDRO background response")
        ax.set_title(f"{nice} | paired background-logit response (seed {args.seed})")
        fraction = (y < x).mean()
        ax.text(.04, .96, f"Fraction below diagonal: {fraction:.1%}\nN={len(shared_ids):,}",
                transform=ax.transAxes, va="top", fontsize=10)
        ax.grid(alpha=.20)
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout()
        path = dest / f"06_paired_background_response_{model}.png"
        fig.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print("Saved", path)

    print("These are functional response tests, not direct evidence of which internal features were used.")


if __name__ == "__main__":
    main()
