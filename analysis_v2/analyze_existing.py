"""V2 phase 1: summarize the *released* V1 metrics without refitting anything.

Usage from the ML_BIRD repository root:
    python analysis_v2/analyze_existing.py
    python analysis_v2/plot_results.py

This script intentionally does not compute BSS from aggregated accuracies: BSS
requires per-image logits and is handled by compute_sensitivity.py.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

METRICS = (
    "original", "same", "cross", "shared", "gray", "background_only",
    "flip_rate", "same_minus_cross", "donor_label_rate",
)
METHODS = ("ERM", "MixedERM", "GroupDRO", "DFR", "ShortcutProbe")
MODELS = ("resnet50", "eupe_vitt16")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Cannot write an empty CSV")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, str]]) -> list[dict]:
    if not rows:
        raise ValueError("No metrics rows found")
    required = {"model", "seed", "method", "n", *METRICS}
    missing = required.difference(rows[0])
    if missing:
        raise ValueError(f"Missing columns in V1 metrics: {sorted(missing)}")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["method"])].append(r)
    results = []
    for model in MODELS:
        for method in METHODS:
            group = groups.get((model, method))
            if not group:
                raise ValueError(f"Missing model/method: {model}/{method}")
            seeds = [r["seed"] for r in group]
            if len(seeds) != len(set(seeds)):
                raise ValueError(f"Duplicate seed in {model}/{method}")
            nvalues = {int(r["n"]) for r in group}
            if len(nvalues) != 1:
                raise ValueError(f"Inconsistent test sizes in {model}/{method}")
            output = {"model": model, "method": method, "seeds": len(group), "n_test": nvalues.pop()}
            for metric in METRICS:
                vals = [float(r[metric]) * 100.0 for r in group]
                output[metric + "_pct"] = sum(vals) / len(vals)
                output[metric + "_sd_seed"] = (
                    (sum((v - output[metric + "_pct"]) ** 2 for v in vals) / (len(vals)-1)) ** .5
                    if len(vals) > 1 else 0.0
                )
            results.append(output)
    return results


def deltas(summary: list[dict]) -> list[dict]:
    lookup = {(r["model"], r["method"]): r for r in summary}
    fields = ("original", "cross", "gray", "background_only", "flip_rate", "same_minus_cross", "donor_label_rate")
    out = []
    for model in MODELS:
        reference = lookup[(model, "ERM")]
        for method in METHODS:
            row = lookup[(model, method)]
            obj = {"model": model, "method": method, "relative_to": "ERM"}
            for metric in fields:
                obj["delta_" + metric + "_pp"] = row[metric + "_pct"] - reference[metric + "_pct"]
            out.append(obj)
    return out


def main():
    repo = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", type=Path, default=repo / "reference" / "metrics.csv")
    ap.add_argument("--out", type=Path, default=repo / "analysis_v2" / "results")
    args = ap.parse_args()
    if not args.metrics.is_file():
        ap.error(f"Cannot find {args.metrics}. Place analysis_v2 in your ML_BIRD folder.")
    summary = summarize(read_csv(args.metrics))
    save_csv(args.out / "summary_by_method.csv", summary)
    save_csv(args.out / "deltas_vs_erm.csv", deltas(summary))
    print(f"Read {args.metrics}")
    print(f"Wrote {args.out/'summary_by_method.csv'}")
    print(f"Wrote {args.out/'deltas_vs_erm.csv'}")
    for row in summary:
        print(f"{row['model']:13} {row['method']:13} "
              f"original={row['original_pct']:5.1f}% cross={row['cross_pct']:5.1f}% "
              f"flip={row['flip_rate_pct']:5.1f}% (n_seeds={row['seeds']})")
    print("Note: these are accuracy/flip summaries, not proof of causal background dependence.")


if __name__ == "__main__":
    main()
