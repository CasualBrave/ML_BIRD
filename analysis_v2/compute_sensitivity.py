"""V2 phase 2: analyze per-image foreground/background responses using frozen V1 features.

NO model fitting, NO photo downloads, and NO writes to V1's run/heads or run/features.
Requires an existing complete ML_BIRD_DATA/run/ with test features and V1 heads.

Examples (from the ML_BIRD repository root):
  python analysis_v2/compute_sensitivity.py --check
  python analysis_v2/compute_sensitivity.py
  python analysis_v2/plot_sensitivity.py

Outputs in analysis_v2/results/:
  sensitivity_summary.csv           one row per model / seed / method
  per_image_sensitivity.csv.gz      matched foreground-level results
  sensitivity_deltas_vs_erm.csv     paired model-wise per-seed mean differences

Use the SAME five views for every method and foreground:
  same, cross, ai_water, ai_woodland, ai_open.
These background banks are not counterbalanced by habitat and do not justify
causal claims about model internals. Gray-only tests are separate diagnostics.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import itertools
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

VIEWS = ("same", "cross", "ai_water", "ai_woodland", "ai_open")
BASE_VIEWS = ("original", "same", "cross")
DIAG_VIEWS = ("gray", "background_only")
MODELS = ("resnet50", "eupe_vitt16")
METHODS = ("ERM", "MixedERM", "GroupDRO", "DFR", "ShortcutProbe")
SEEDS = (20261201, 20261202, 20261203)


def default_data_dir() -> Path:
    env = os.environ.get("ML_BIRD_DATA")
    if env:
        return Path(env).expanduser().resolve()
    if os.name == "nt" and Path("F:/data").is_dir():
        return Path("F:/data/ML_BIRD")
    return Path.home() / "data" / "ML_BIRD"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_inputs(run: Path, models: tuple, seeds: tuple, methods: tuple) -> list[str]:
    missing = []
    for name in ("manifest.json", "dataset.json"):
        if not (run / name).is_file():
            missing.append(str(run / name))
    for model in models:
        for view in (*VIEWS, *DIAG_VIEWS, "original"):
            directory = run / "features" / view
            for name in ("ids.npy", f"{model}.npy", "complete.json"):
                if not (directory / name).is_file():
                    missing.append(str(directory / name))
        for seed in seeds:
            for method in methods:
                path = run / "heads" / model / str(seed) / (method + ".pt")
                if not path.is_file():
                    missing.append(str(path))
    return missing


def open_feature(run: Path, view: str, model: str, row_ids: np.ndarray,
                 n_manifest: int) -> np.ndarray:
    folder = run / "features" / view
    meta = load_json(folder / "complete.json")
    assert meta["rows"] in (len(row_ids), n_manifest), (view, meta["rows"])
    ids = np.load(folder / "ids.npy", mmap_mode="r")
    arr = np.load(folder / f"{model}.npy", mmap_mode="r")
    if view in BASE_VIEWS:
        assert len(ids) == n_manifest and np.array_equal(ids, np.arange(n_manifest)), (view, "base IDs changed")
        selected = row_ids
    else:
        assert np.array_equal(ids, row_ids), (view, "test-view IDs do not match manifest")
        selected = np.arange(len(row_ids))
    assert arr.shape[0] == len(ids), (view, "feature row count mismatch")
    return np.asarray(arr[selected], dtype=np.float32).copy()


def fit_temperature(valid_logits: torch.Tensor, valid_y: torch.Tensor) -> float:
    """Fit one positive temperature on untouched V1 validation ORIGINAL images.

    T is learned solely to put different linear-head logit scales on a more
    comparable footing. Model selection / test-set fitting are not performed.
    """
    log_t = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
    opt = torch.optim.LBFGS([log_t], lr=.5, max_iter=30, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        temperature = torch.exp(torch.clamp(log_t, -4.0, 4.0))
        loss = F.cross_entropy(valid_logits / temperature, valid_y)
        loss.backward()
        return loss

    opt.step(closure)
    t = float(log_t.detach().clamp(-4.0, 4.0).exp().item())
    if not (np.isfinite(t) and t > 0):
        raise ValueError("Temperature fitting produced an invalid result")
    return t


def logits_from_features(x: np.ndarray, checkpoint: dict) -> np.ndarray:
    mean = checkpoint["mean"].detach().float().numpy()
    std = checkpoint["std"].detach().float().numpy()
    weight = checkpoint["head"]["weight"].detach().float().numpy().T
    bias = checkpoint["head"]["bias"].detach().float().numpy()
    if x.shape[1] != weight.shape[0]:
        raise ValueError(f"Head feature dimension mismatch: {x.shape}, {weight.shape}")
    logits = (x - mean) / std @ weight + bias
    return logits.astype(np.float32)


def softmax(z: np.ndarray) -> np.ndarray:
    shifted = z - z.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Per-foreground JS divergence, natural-log units, range [0, ln(2)]."""
    middle = (p + q) / 2
    log_middle = np.log(np.maximum(middle, 1e-20))
    return .5 * np.sum(
        p * (np.log(np.maximum(p, 1e-20)) - log_middle)
        + q * (np.log(np.maximum(q, 1e-20)) - log_middle), axis=-1,
    )


def sensitivity(logits_by_view: np.ndarray, y: np.ndarray, temperature: float) -> dict[str, np.ndarray]:
    """Inputs shape: [n_views, n_test, n_classes]. One score per test foreground.

    BSS = std of *true-class logit margin* over fixed background views.
    Centered-logit response = mean pairwise RMS change in class-centered logits;
    an additive constant foreground evidence cancels for fixed foreground.
    DB-JS = mean pairwise JS divergence in calibrated probabilities.
    Neither metric can prove absence of shortcuts or causal mechanisms.
    """
    z = logits_by_view / temperature
    n_views, n, n_classes = z.shape
    assert len(y) == n and n_views == len(VIEWS) and n_classes >= 2
    true = z[:, np.arange(n), y]
    competitors = z.copy()
    competitors[:, np.arange(n), y] = -np.inf
    margins = true - competitors.max(axis=-1)
    bss = margins.std(axis=0, ddof=0)

    centered = z - z.mean(axis=-1, keepdims=True)
    prob = softmax(z)
    pairs = list(itertools.combinations(range(n_views), 2))
    cls_response = np.zeros(n, dtype=np.float64)
    js_response = np.zeros(n, dtype=np.float64)
    pair_flip = np.zeros(n, dtype=np.float64)
    predicted = z.argmax(axis=-1)
    for a, b in pairs:
        cls_response += np.sqrt(np.mean((centered[a] - centered[b]) ** 2, axis=-1))
        js_response += js_divergence(prob[a], prob[b])
        pair_flip += (predicted[a] != predicted[b])
    return dict(
        bss=bss,
        centered_logit_response=cls_response / len(pairs),
        db_js=js_response / len(pairs),
        pairwise_flip_rate=pair_flip / len(pairs),
        multiview_accuracy=(predicted == y[None, :]).mean(axis=0),
        same_cross_flip=(predicted[0] != predicted[1]).astype(float),
        same_cross_gap=(predicted[0] == y).astype(float) - (predicted[1] == y).astype(float),
    )


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        wr = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    repo = Path(__file__).resolve().parents[1]
    ap.add_argument("--data", type=Path, default=default_data_dir())
    ap.add_argument("--out", type=Path, default=repo / "analysis_v2/results")
    ap.add_argument("--check", action="store_true", help="Only inspect required V1 inputs")
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    args = ap.parse_args()
    run = args.data.expanduser().resolve() / "run"
    models = tuple(args.models)
    methods = tuple(args.methods)
    seeds = tuple(args.seeds)
    missing = check_inputs(run, models, seeds, methods)
    if missing:
        print(f"V1 features/heads are not ready in: {run}")
        print("First missing files:")
        for line in missing[:8]:
            print(" -", line)
        if len(missing) > 8:
            print(f" - ... plus {len(missing)-8} other missing files")
        print("\nTo compute per-image scores, the full V1 feature cache is necessary.")
        print("When ready, from ML_BIRD run: python reproduce.py run --use-v1-heads")
        print("That may download/encode many images; DO NOT run it unless resources allow.")
        if args.check:
            return
        raise SystemExit(2)
    print("Input check PASSED:", run)
    if args.check:
        return

    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = load_json(run / "manifest.json")
    dataset = load_json(run / "dataset.json")
    idx = np.array([r["index"] for r in manifest if r["split"] == "test"], dtype=np.int64)
    test_rows = [r for r in manifest if r["split"] == "test"]
    y = np.array([r["y"] for r in test_rows], dtype=np.int64)
    val_ids = np.array([r["index"] for r in manifest if r["split"] == "validation"], dtype=np.int64)
    val_y = np.array([r["y"] for r in manifest if r["split"] == "validation"], dtype=np.int64)
    manifest_hash = dataset["sha256"]

    per_image_path = args.out / "per_image_sensitivity.csv.gz"
    summary = []
    fieldnames = ["model", "seed", "method", "index", "obs", "observer_group", "species",
                  "bss_margin", "centered_logit_response", "raw_margin_bss",
                  "raw_centered_logit_response", "db_js", "pairwise_flip_rate",
                  "multiview_accuracy", "same_cross_flip", "same_cross_gap"]
    with gzip.open(per_image_path, "wt", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for model in models:
            print("Loading existing frozen features for", model, flush=True)
            feats = {v: open_feature(run, v, model, idx, len(manifest))
                     for v in (*VIEWS, *DIAG_VIEWS)}
            valid_features = np.load(run / "features/original" / f"{model}.npy", mmap_mode="r")
            val_x = np.asarray(valid_features[val_ids], dtype=np.float32).copy()
            for seed in seeds:
                for method in methods:
                    checkpoint_path = run / "heads" / model / str(seed) / f"{method}.pt"
                    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    if ckpt["manifest_sha256"] != manifest_hash:
                        raise ValueError(f"Head manifest mismatch: {checkpoint_path}")
                    with torch.no_grad():
                        validation_logits = logits_from_features(val_x, ckpt)
                        t = fit_temperature(torch.from_numpy(validation_logits), torch.from_numpy(val_y))
                        images_logits = np.stack([logits_from_features(feats[v], ckpt) for v in VIEWS])
                        data = sensitivity(images_logits, y, t)
                        # Sensitivity in raw and validation-calibrated logit units.
                        # Looking at both avoids hiding scale/calibration dependence.
                        data["raw_margin_bss"] = data["bss"] * t
                        data["raw_centered_logit_response"] = data["centered_logit_response"] * t
                        gray_pred = logits_from_features(feats["gray"], ckpt).argmax(axis=-1)
                        bg_pred = logits_from_features(feats["background_only"], ckpt).argmax(axis=-1)
                    row = dict(model=model, seed=seed, method=method, n=len(y), validation_temperature=t,
                               foreground_only_accuracy=float((gray_pred==y).mean()),
                               background_only_accuracy=float((bg_pred==y).mean()))
                    for key, values in data.items():
                        row["mean_" + key] = float(values.mean())
                    summary.append(row)
                    for j, r in enumerate(test_rows):
                        writer.writerow(dict(model=model, seed=seed, method=method, index=int(idx[j]),
                                             obs=r["obs"], observer_group=r["observer_group"], species=r["species"],
                                             **{key: float(values[j]) for key, values in data.items()
                                                if key not in ("bss", "raw_margin_bss")},
                                             raw_margin_bss=float(data["raw_margin_bss"][j]),
                                             bss_margin=float(data["bss"][j])))
                    print(f"{model}/{seed}/{method}: T={t:.3f}, "
                          f"BSS={row['mean_bss']:.3f}, centered-response={row['mean_centered_logit_response']:.3f}, "
                          f"DB-JS={row['mean_db_js']:.4f}", flush=True)
            del feats, val_x
    write_rows(args.out / "sensitivity_summary.csv", summary)
    lookup = {(r["model"], r["seed"], r["method"]): r for r in summary}
    differences = []
    measures = ["mean_bss", "mean_centered_logit_response",
                "mean_raw_margin_bss", "mean_raw_centered_logit_response",
                "mean_db_js", "mean_pairwise_flip_rate",
                "mean_multiview_accuracy", "foreground_only_accuracy", "background_only_accuracy"]
    for row in summary:
        base = lookup.get((row["model"], row["seed"], "ERM"))
        if base is None:
            continue
        entry = dict(model=row["model"], seed=row["seed"], method=row["method"], baseline="ERM")
        for key in measures:
            entry["delta_"+key] = row[key] - base[key]
        differences.append(entry)
    if differences:
        write_rows(args.out / "sensitivity_deltas_vs_erm.csv", differences)
    print("Done. Outputs:", args.out, "(V1 files unchanged)")
    print("CAUTION: smaller BSS / response means lower functional sensitivity to these specific five views;")
    print("it does not establish absence of shortcut learning or isolate a unique internal causal mechanism.")


if __name__ == "__main__":
    main()
