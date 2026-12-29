"""Replay the paper's CPU analyses from the cached predictions and test features.

From the ML_BIRD root, run python analysis/replay_supplement.py --full
with Python 3.11 and NumPy 1.25.2. No network, original photos, or GPU needed.
The default run checks the supplement. --full also checks the V2 main experiment.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "analysis"
RESULTS = ROOT / "results"


def run(logs, script, *args):
    """Keep each program's original checks active and record its output."""
    log = logs / (Path(script).stem + ".txt")
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    env.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    command = [sys.executable, "-B", "-X", "utf8", str(script), *map(str, args)]
    print(f"Running {script}", flush=True)
    with log.open("xb") as stream:
        result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                stderr=subprocess.STDOUT)
    if result.returncode:
        tail = log.read_text(encoding="utf8", errors="replace").splitlines()[-12:]
        raise SystemExit(f"{script} failed. See {log}\n" + "\n".join(tail))


def check_table(expected, actual):
    """Ignore platform line endings and allow for last-place rounding."""
    def rows(path):
        with path.open(encoding="utf-8-sig", newline="") as f:
            return list(csv.reader(f))

    ref, new = rows(expected), rows(actual)
    if not ref or len(ref) != len(new) or ref[0] != new[0]:
        raise ValueError(f"Row count or header mismatch: {actual}")
    for i, (a, b) in enumerate(zip(ref[1:], new[1:]), start=2):
        if len(a) != len(ref[0]) or len(a) != len(b):
            raise ValueError(f"Wrong field count in {actual}, line {i}")
        for name, x, y in zip(ref[0], a, b):
            if x == y:
                continue
            try:
                if math.isclose(float(x), float(y), rel_tol=0, abs_tol=1e-6):
                    continue
            except ValueError:
                pass
            raise ValueError(f"{actual}, line {i}, {name}: expected {x!r}, got {y!r}")
    return len(ref) - 1


def replay(out, full):
    logs = out / "logs"
    logs.mkdir()
    if full:
        run(logs, "v2/replay.py", "--full")

    run(logs, "analysis/check_pilot.py")
    # Compare the V1 and V2 splits, check blend selection and reproduce its
    # predictions from the saved test features.
    run(logs, "analysis/check_retention.py", ROOT)
    run(logs, "analysis/check_ch5.py", ROOT)
    run(logs, "analysis/paired_tables.py", ROOT)
    run(logs, "analysis/review_controls.py", ROOT, out / "review")
    run(logs, "analysis/authorstudy/credit_analysis.py", ROOT, out / "authorstudy")

    # Recalculate statistics on the original cached intervention predictions.
    run(logs, "analysis/summarize.py", ROOT, RESULTS / "interventions.npz", out)
    run(logs, "analysis/check_new.py", RESULTS)
    color = out / "color"
    pred = RESULTS / "color" / "color_predictions.npz"
    proto_root = ANALYSIS / "color" / "prototypes"
    run(logs, "analysis/color/prototypes/train_chroma.py", ROOT,
        RESULTS / "color/donor_rgb_sums.npz", out / "prototypes", "--from-sums")
    proto = out / "prototypes/prototypes.csv"
    for folder in (proto_root, out / "prototypes"):
        data = json.loads((folder / "chroma_check.json").read_text(encoding="utf8"))
        if (data["test_correct"], data["test_crops"], data["macro_accuracy_pct"]) != (30, 350, 8.576389):
            raise ValueError("Unexpected chroma classification results.")
    run(logs, "analysis/color/summarize_color.py", ROOT, pred, proto, color)
    run(logs, "analysis/color/transitions.py", ROOT, pred, color)
    run(logs, "analysis/color/qc/check_metrics.py", ROOT, pred, color)
    run(logs, "analysis/color/qc/check_tint_intervals.py", ROOT, pred, color)

    # Explicit counts prevent a missing reference folder from silently passing.
    groups = [(RESULTS, out, 5), (RESULTS / "review", out / "review", 4),
              (RESULTS / "color", color, 8),
              (ANALYSIS / "authorstudy", out / "authorstudy", 3),
              (proto_root, out / "prototypes", 2)]
    files = rows = 0
    for ref, dest, count in groups:
        expected = {p.name for p in ref.glob("*.csv")}
        actual = {p.name for p in dest.glob("*.csv")}
        if len(expected) != count or actual != expected:
            raise ValueError(f"Expected {count} tables in {ref}, found {sorted(expected)}. "
                             f"Generated in {dest}: {sorted(actual)}")
        for name in sorted(expected):
            rows += check_table(ref / name, dest / name)
            files += 1

    def settings(path):
        data = json.loads(path.read_text(encoding="utf8"))
        data.pop("numpy")  # Log the installed version separately.
        return data

    ref = settings(RESULTS / "color" / "settings.json")
    new = settings(color / "settings.json")
    if new.keys() != ref.keys() or any(
            not math.isclose(new[k], v, abs_tol=1e-10, rel_tol=0)
            for k, v in ref.items()):
        raise ValueError("Color settings differ from the archived study.")

    print(f"PASS: {files} supplementary tables, {rows} data rows (absolute tolerance 1e-6).")
    print("Recomputed statistics from 806,976 grayscale/resolution and 1,210,464 color/texture predictions.")
    print("Verified 576 pilot decisions, 231 validation blends per encoder and their selected test results.")
    if full:
        print("V2: verified 201,744 main predictions and 28,811 masks.")
    print(f"Tables and run logs: {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        help="New output directory. Defaults to a fresh temporary directory.")
    parser.add_argument("--full", action="store_true",
                        help="Also run v2/replay.py --full before the supplementary checks.")
    args = parser.parse_args()
    if args.out is None:
        out = Path(tempfile.mkdtemp(prefix="ml-bird-supplement-"))
    else:
        out = args.out.resolve()
        try:
            out.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            parser.error(f"Choose a new output directory. Already exists: {out}")
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}. Output: {out}", flush=True)
    replay(out, args.full)


if __name__ == "__main__":
    main()
