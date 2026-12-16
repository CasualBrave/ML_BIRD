"""Post-process a complete local V1 replay and compute_sensitivity.py outputs."""
from pathlib import Path
import argparse
import gzip
import csv
import hashlib
import json
import zipfile
import numpy as np
import torch

from analyze_existing import read_csv, save_csv
from compute_sensitivity import (MODELS, METHODS, SEEDS, default_data_dir, load_json,
                                 logits_from_features, open_feature)


def match_foregrounds(run, rows):
    """Greedy one-use matches within a shared tile, without inspecting predictions."""
    masks = np.load(run / "masks.npy", mmap_mode="r")
    indices = np.array([r["index"] for r in rows])
    xy = np.arange(256) / 256
    geometry = []
    for block in np.array_split(indices, 80):
        m = np.unpackbits(masks[block], axis=2)
        area = m.sum((1, 2))
        if not np.all(area):
            raise ValueError("Empty test masks")
        geometry.append(np.column_stack([np.log(area), m.sum(1) @ xy / area, m.sum(2) @ xy / area]))
    geo = np.concatenate(geometry)
    bank = np.array([r["shared"] for r in rows])
    y = np.array([r["y"] for r in rows])
    observer = np.unique([r["observer_group"] for r in rows], return_inverse=True)[1]
    matched = []
    for b in np.unique(bank):
        ids = np.flatnonzero(bank == b)
        i, j = (ids[k] for k in np.triu_indices(len(ids), 1))
        size, dx, dy = np.abs(geo[i] - geo[j]).T
        dist = np.hypot(dx, dy)
        ok = (size <= np.log(1.10)) & (dist <= .05) & (y[i] != y[j]) & (observer[i] != observer[j])
        ranked = np.flatnonzero(ok)
        score = size / np.log(1.10) + dist / .05
        seen = set()
        for k in ranked[np.argsort(score[ranked], kind="stable")]:
            a, c = i[k], j[k]
            if a in seen or c in seen:
                continue
            seen.update((a, c))
            matched.append(dict(shared=b, test_a=a, test_b=c, index_a=indices[a], index_b=indices[c],
                                area_ratio=np.exp(size[k]), center_distance=dist[k]))
    return matched


def paired_bootstrap(groups):
    """Resample photographer groups, retaining all images and methods together."""
    names, g = np.unique(groups, return_inverse=True)
    n = len(names)
    weights = np.random.default_rng(SEEDS[0]).multinomial(n, np.full(n, 1/n), size=4000).astype(float)
    den = weights @ np.bincount(g)

    def sample(x):
        return (weights @ np.bincount(g, weights=x)) / den
    return sample


def key(row):
    return row["model"], int(row["seed"]), row["method"]


def load_scores(out, rows):
    arrays = {(m, s, t): np.full((len(rows), 2), np.nan)
              for m in MODELS for s in SEEDS for t in METHODS}
    order = {r["index"]: i for i, r in enumerate(rows)}
    with gzip.open(out / "per_image_sensitivity.csv.gz", "rt", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            i = order[int(row["index"])]
            x = arrays[key(row)]
            if np.isfinite(x[i, 0]) or str(rows[i]["obs"]) != row["obs"]:
                raise ValueError("Duplicate or misaligned observation")
            x[i] = float(row["raw_centered_logit_response"]), float(row["centered_logit_response"])
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Missing or invalid response")
    return arrays


def response(z1, z2):
    diff = z1 - z2
    return np.sqrt(np.mean((diff - diff.mean(axis=1, keepdims=True))**2, axis=1))


def provenance(run, out, status):
    repo = Path(__file__).resolve().parents[1]
    config = load_json(repo / "frozen/checksums.json")
    ready = load_json(run / "ready.json")
    assert all(ready[k] == config[k] for k in ["restored", "active_background_pixels"])
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    for name, field in [("experiment", "config_sha256"), ("protocol", "protocol_sha256")]:
        assert digest(repo / "config" / (name + ".json")) == status[field]
    archive = repo / "frozen/heads.zip"
    assert digest(archive) == config["files"]["heads.zip"]
    with zipfile.ZipFile(archive) as release:
        for m in MODELS:
            for s in SEEDS:
                for t in METHODS:
                    name = f"heads/{m}/{s}/{t}.pt"
                    if release.read(name) != (run / name).read_bytes():
                        raise ValueError(f"Local weights differ from released V1: {name}")
    record = dict(status=status, features=load_json(run / "features/blocks.json"),
                  runtime=load_json(run / "features/runtime.json"), ready=ready,
                  heads_zip_sha256=config["files"]["heads.zip"],
                  metrics_sha256=digest(run / "results/metrics.csv"),
                  reference_sha256=digest(repo / "reference/metrics.csv"),
                  bootstrap=dict(seed=SEEDS[0], unit="observer_group", draws=4000))
    (out / "provenance.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")


def analyze(run, out):
    status = load_json(run / "status.json")
    assert status["state"] == "complete" and status["heads"] == "v1"
    provenance(run, out, status)
    manifest = load_json(run / "manifest.json")
    rows = [r for r in manifest if r["split"] == "test"]
    sp = load_json(run / "dataset.json")["species"]
    idx = np.array([r["index"] for r in rows])
    y = np.array([r["y"] for r in rows])
    pairs = match_foregrounds(run, rows)
    save_csv(out / "matched_foregrounds.csv", pairs)
    a, b = (np.array([p[k] for p in pairs]) for k in ("test_a", "test_b"))
    chosen = np.r_[a, b]
    assert len(np.unique(chosen)) == len(chosen)
    print(len(pairs), "pairs across", len(set(p["shared"] for p in pairs)), "backgrounds", flush=True)
    bootstrap = paired_bootstrap([r["observer_group"] for r in rows])
    scores = load_scores(out, rows)
    summary = {key(r): r for r in read_csv(out / "sensitivity_summary.csv")}
    metrics = {key(r): r for r in read_csv(run / "results/metrics.csv")}
    reference = {key(r): r for r in read_csv(Path(__file__).resolve().parents[1] / "reference/metrics.csv")}
    assert metrics.keys() == reference.keys() == scores.keys() == summary.keys()
    checks, details, overall, species = [], [], [], []
    for model in MODELS:
        features = {v: open_feature(run, v, model, idx, len(manifest)) for v in ("shared", "same", "cross")}
        with np.load(run / "results" / f"{model}_predictions.npz") as data:
            assert np.array_equal(data["indices"], idx) and np.array_equal(data["truth"], y)
            predictions = data["predictions"]
            order = list(zip(data["seeds"], data["methods"]))
            views = list(data["views"])
        assert len(views) == 13
        for view in views:
            meta = load_json(run / "features" / view / "complete.json")
            assert meta["signature"] == load_json(run / "features/blocks.json")["signature"]
        for method in METHODS:
            for seed in SEEDS:
                k = model, seed, method
                pred = predictions[order.index((seed, method))]
                check = dict(model=model, seed=seed, method=method)
                for view, labels in zip(views, pred):
                    acc = (labels == y).mean()
                    np.testing.assert_allclose(acc, float(metrics[k][view]), atol=1e-10)
                    check[view + "_change_pp"] = 100 * (acc - float(reference[k][view]))
                checks.append(check)
                temp = float(summary[k]["validation_temperature"])
                np.testing.assert_allclose(scores[k].mean(0), [float(summary[k]["mean_raw_centered_logit_response"]),
                                           float(summary[k]["mean_centered_logit_response"])], rtol=1e-5)
                head = torch.load(run / "heads" / model / str(seed) / (method + ".pt"),
                                  map_location="cpu", weights_only=True)
                z = {v: logits_from_features(x, head) for v, x in features.items()}
                fg = response(z["shared"][a], z["shared"][b]).mean()
                real = response(z["same"], z["cross"])
                match_bg = scores[k][chosen, 0].mean()
                details.append(dict(model=model, seed=seed, method=method, pairs=len(pairs),
                                    fg_raw=fg, fg_cal=fg/temp, matched_bg_raw=match_bg,
                                    matched_bg_to_fg=match_bg/fg,
                                    shared_acc_pct=100*(pred[views.index("shared"), chosen] == y[chosen]).mean(),
                                    real_bg_raw=real.mean(), real_bg_cal=real.mean()/temp))
            for column, scale in enumerate(("raw", "calibrated")):
                base, current = [np.stack([scores[model,s,t][:,column] for s in SEEDS])
                                 for t in ("ERM", method)]
                x, z = base.mean(0), current.mean(0)
                ci = np.percentile(100*(1-bootstrap(z)/bootstrap(x)), [2.5, 97.5])
                item = dict(model=model, method=method, scale=scale, mean=z.mean(),
                            reduction_pct=100*(1-z.mean()/x.mean()), lo=ci[0], hi=ci[1],
                            lower_fraction_pct=100*(z < x).mean())
                for seed, u, v in zip(SEEDS, base, current):
                    item[f"reduction_{seed}"] = 100*(1-v.mean()/u.mean())
                overall.append(item)
                for i, bird in enumerate(sp):
                    mask = y == i
                    species.append(dict(model=model, method=method, scale=scale, common=bird["common"],
                                        n=mask.sum(), mean=z[mask].mean(),
                                        reduction_pct=100*(1-z[mask].mean()/x[mask].mean())))
    for file, data in [("accuracy_check", checks), ("foreground_control", details),
                       ("response_change", overall), ("species_response", species)]:
        save_csv(out / (file+".csv"), data)
    print("Checked 30 runs and 390 view accuracies. Largest absolute reference delta (pp):",
          max(abs(r[k]) for r in checks for k in r if k.endswith("_change_pp")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=default_data_dir())
    args = parser.parse_args()
    analyze(args.data / "run", args.out)
