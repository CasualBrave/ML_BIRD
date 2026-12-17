"""Recompute V2's three-view test predictions, then verify the presentation tables.

Uses only NumPy and the standard library. Nothing is downloaded or fitted here.
Run with --export <new directory> to save full-precision, percent-scale tables.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(var, "2")
import numpy as np

BASE = Path(__file__).resolve().parent
F = BASE / "frozen"
R = BASE / "results"
VIEWS = ("original", "same", "cross")
METHODS = ("ERM", "MixedERM", "GroupDRO", "DFR")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def unpack(name, expected=None):
    with gzip.open(F / (name + ".json.gz"), "rb") as src:
        raw = src.read()
    if expected:
        require(hashlib.sha256(raw).hexdigest() == expected, name + " checksum")
    return json.loads(raw)


def check_inputs(full):
    meta = read(F / "dataset.json")
    rows = unpack("manifest", meta["sha256"])
    bank = unpack("background_donors", meta["donors_sha256"])
    require(len(bank) == 1065 and len(rows) == 28811, "dataset counts")
    require(Counter(x["split"] for x in rows) == meta["counts"], "splits")
    for key in ("obs", "photo", "sha256"):
        seen = {}
        for x in rows:
            require(seen.setdefault(x[key], x["split"]) == x["split"], "split leakage: " + key)
        donor_key = "original_hash" if key == "sha256" else key
        require(all(x[donor_key] not in seen for x in bank), "donor reused: " + key)
    for i, x in enumerate(rows):
        a, b = bank[x["same"]], bank[x["cross"]]
        require(x["index"] == i and meta["ids"][x["y"]] == x["taxon"], f"row {i}")
        require(a["split"] == b["split"] == x["split"], f"donor split {i}")
        require(a["y"] == x["y"] != b["y"] == x["cross_y"], f"donor label {i}")
    counts = []
    for i, name in enumerate(meta["names"]):
        item = dict(label=i, species=name, taxon=meta["ids"][i])
        for split in ("train", "probe", "validation", "test"):
            n = sum(x["y"] == i and x["split"] == split for x in rows)
            require(n == meta["classes"][split][i], "class support")
            item[split] = n
        counts.append(item)
    if full:
        for path, sha in read(BASE / "checksums.json").items():
            with (BASE / path).open("rb") as fp:
                require(hashlib.file_digest(fp, "sha256").hexdigest() == sha, path)
        sources = unpack("sources")
        require(len(sources) == len(rows) + len(bank), "source count")
        for x, src in zip(rows + bank, sources):
            require(src["photo"] == x["photo"] and src["obs"] == x["obs"], "source order")
            left, top, right, bottom = src["window"]
            require(0 <= left < right <= src["width"] and 0 <= top < bottom <= src["height"]
                    and right - left == bottom - top, "crop geometry")
        for start in range(0, len(rows), 5000):
            with gzip.open(F / f"masks-{start:05}.bin.gz", "rb") as fp:
                for j in range(start, min(start + 5000, len(rows))):
                    raw = fp.read(32768)
                    require(len(raw) == 32768 and raw.count(0) != len(raw)
                            and raw.count(255) != len(raw), f"mask {j}")
                require(not fp.read(1), "trailing mask data")
        print("Checksums, crop coordinates, donor assignments and 28,811 masks verified.")
    return meta, [x for x in rows if x["split"] == "test"], counts


def score(labels, pred):
    """F1 is computed per species before taking the unweighted class mean."""
    matrix = np.bincount(labels * 20 + pred.astype(np.int64), minlength=400).reshape(20, 20)
    tp = matrix.diagonal()
    support, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    require(np.all(support > 0), "missing test class")
    return 100 * tp.sum() / len(labels), 200 * tp / (support + predicted), 100 * tp / support


def probabilities(logits, label):
    p = np.exp(logits.astype(float) - logits.max(-1, keepdims=True))
    return 100 * (p[..., label] / p.sum(-1)).mean()


def replay(full=False):
    meta, test, counts = check_inputs(full)
    ref = read(R / "mixed_control/comparison.json")
    plan = read(R / "main/plan.json")
    y = np.array([x["y"] for x in test], dtype=np.int64)
    ids = np.array([x["index"] for x in test])
    require(len(y) == ref["n_test"] == 2802, "test count")
    detail, by_species, means = [], [], []
    with np.load(F / "heads.npz") as heads, np.load(R / "main/predictions.npz") as main, \
            np.load(R / "mixed_control/control_predictions.npz") as mixed:
        for arr in (main, mixed):
            for key, value in (("index", ids), ("labels", y), ("models", heads["models"]),
                               ("seeds", heads["seeds"]), ("views", VIEWS)):
                require(np.array_equal(arr[key][:3] if key == "views" else arr[key], value), key)
        require(list(heads["methods"]) == list(METHODS) and list(heads["taxa"]) == meta["ids"]
                and list(heads["classes"]) == meta["names"] and list(heads["seeds"]) == plan["seeds"],
                "head metadata")
        for mi, model in enumerate(heads["models"].tolist()):
            with np.load(F / f"test_{model}.npz") as cache:
                require(np.array_equal(cache["index"], ids) and list(cache["views"]) == list(VIEWS), model)
                x = (cache["x"].astype(np.float32) - heads[model + "_mean"]) / heads[model + "_std"]
            w, b = heads[model + "_weight"], heads[model + "_bias"]
            logits = x @ w.reshape(-1, x.shape[-1]).T + b.reshape(-1)
            require(np.isfinite(logits).all(), "non-finite logits")
            logits = logits.reshape(3, len(y), 4, 3, 20).transpose(2, 3, 0, 1, 4)
            for ai, method in enumerate(METHODS):
                pred = logits[ai].argmax(axis=-1)
                target = (mixed["prediction"][mi] if method == "MixedERM"
                          else main["prediction"][mi, list(main["methods"]).index(method), :, :3])
                require(np.array_equal(pred, target), f"argmax mismatch: {model} {method}")
                runs = []
                for si, seed in enumerate(plan["seeds"]):
                    metrics = {}
                    for vi, view in enumerate(VIEWS):
                        acc, f1, recall = score(y, pred[si, vi])
                        metrics[view] = acc
                        metrics["macro_f1_" + view] = f1.mean()
                        for i, name in enumerate(meta["names"]):
                            by_species.append(dict(model=model, method=method, seed=seed, view=view,
                                                   species=name, support=counts[i]["test"],
                                                   recall=recall[i], f1=f1[i]))
                    same, cross = pred[si, 1:]
                    metrics["both"] = 100 * np.mean((same == y) & (cross == y))
                    metrics["flip"] = 100 * np.mean(same != cross)
                    for key in (*VIEWS, "both", "flip"):
                        recorded = ref["models"][model][method][key]["by_seed"][si]
                        require(abs(recorded - metrics[key]) < 1e-8, f"reference mismatch: {key}")
                    detail.append(dict(model=model, method=method, seed=seed, **metrics))
                    runs.append(metrics)
                avg = {k: float(np.mean([row[k] for row in runs])) for k in runs[0]}
                means.append(dict(model=model, method=method, **avg))
                print(f"{model:13} {method:9}", " ".join(f"{avg[k]:6.2f}" for k in
                      (*VIEWS, "both", "flip", "macro_f1_cross")))
            if model == "resnet50":
                j = int(np.flatnonzero(ids == 26886).item())
                example = [probabilities(logits[a, :, v, j], y[j]) for a, v in ((0, 1), (0, 2), (2, 2))]
                require([round(x, 2) for x in example] == [99.98, 6.00, 99.43], "slide 11")
    print("All 201,744 predictions match. Slide 11 (one bird, three seeds):",
          " / ".join(f"{x:.2f}%" for x in example))
    return {"summary": means, "by_seed": detail, "by_species": by_species, "species_counts": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="also verify file digests, masks and sources")
    parser.add_argument("--export", type=Path, help="create a new directory with the four tables")
    args = parser.parse_args()
    print("Model         Method     Orig.   Same  Cross   Both   Flip F1-Cross  (%)")
    tables = replay(args.full)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        for name, rows in tables.items():
            with (args.export / (name + ".csv")).open("w", encoding="utf-8", newline="") as fp:
                writer = csv.DictWriter(fp, list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main()
