"""Reproduce the V1/V2 checks and Section 5.4's validation-only grid search.

From the repository root:
  python analysis/check_retention.py .
  python analysis/check_retention.py . --features PATH --export-logits new_logits.npz

PATH is the original V2 run/feature_512_a/features directory. Without --features
the default input is results/review/validation_logits.npz beside analysis/.
The archive holds pre-softmax scores for 1,729 validation rows only. Its axes
are encoder, method, seed, view, row and class. The labels and row numbers
refer to the frozen V2 manifest. No input images, credits or embeddings are saved.
The optional export writes a new file after all checks pass.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def views(pred, y):
    hit = pred == y
    return np.stack([*hit.transpose(1, 0, 2), hit[:,1] & hit[:,2],
                     pred[:,1] != pred[:,2]], axis=0).mean(axis=2)*100

def fmt(arr):
    return " ".join(f"{x:.2f}" for x in arr)

def score_v1(row):
    n = int(row["n"])
    s, c = float(row["same"]), float(row["cross"])
    both = s - int(row["correct_to_wrong"])/n
    assert abs(both - (c - int(row["wrong_to_correct"])/n)) < 1e-8
    return np.array([float(row["original"]), s, c, both, float(row["flip_rate"])])*100

def pred_logits(model, x, heads):
    # One pass per encoder evaluates all three heads for each of three seeds.
    w = heads[model+"_weight"][:3]
    b = heads[model+"_bias"][:3]
    z = (x.astype("f") - heads[model+"_mean"]) / heads[model+"_std"]
    raw = z @ w.reshape(-1, x.shape[-1]).T + b.reshape(-1)
    return raw.reshape(3, x.shape[1], 3, 3, 20).transpose(2,3,0,1,4)

VIEWS = ["original", "same", "cross"]
SCORES = VIEWS + ["both"]
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "results/review/validation_logits.npz"


def validation_logits(repo, features, heads, rows, plan):
    ids = np.asarray([r["index"] for r in rows if r["split"] == "validation"], dtype=np.int32)
    labels = np.asarray([rows[i]["y"] for i in ids], dtype=np.uint8)
    assert len(np.unique(ids)) == len(ids) == 1729
    assert all(rows[i]["index"] == i and rows[i]["split"] == "validation" for i in ids)
    assert set(labels) == set(range(20))
    meta = dict(index=ids, labels=labels, views=np.asarray(VIEWS),
                models=np.asarray(plan["models"]), seeds=np.asarray(plan["seeds"]),
                methods=np.asarray(plan["methods_in_weight_order"]),
                heads_sha256=np.asarray(hashlib.sha256(
                    (repo/"v2/frozen/heads.npz").read_bytes()).hexdigest()))
    if features is None:
        with np.load(DEFAULT_CACHE, allow_pickle=False) as cache:
            assert set(cache.files) == set(meta) | {"logits"}, "Unexpected cache fields"
            for k, val in meta.items():
                np.testing.assert_array_equal(cache[k], val, err_msg="Validation cache: " + k)
            logits = cache["logits"]
    else:
        # Memory mapping avoids loading training or test features into the array.
        all_models = []
        for model in plan["models"]:
            batches = []
            for view in VIEWS:
                folder = features/view
                stored_ids = np.load(folder/"ids.npy", mmap_mode="r", allow_pickle=False)
                np.testing.assert_array_equal(stored_ids[ids], ids)
                x = np.load(folder/(model+".npy"), mmap_mode="r", allow_pickle=False)
                batches.append(x[ids])
            all_models.append(pred_logits(model, np.stack(batches), heads))
        logits = np.stack(all_models)
    assert logits.shape == (2, 3, 3, 3, 1729, 20)
    assert logits.dtype == np.float32 and np.isfinite(logits).all()
    return dict(logits=logits, **meta)


def search(model, logits, y):
    base = views(logits[0].argmax(-1), y)
    candidates = []
    tried = 0
    for i in range(20, -1, -1):
        for j in range(20-i, -1, -1):
            tried += 1
            coeff = [i, j, 20-i-j]
            # Blending the logits equals blending the affine heads, up to rounding.
            p = sum(n*t for n,t in zip(coeff, logits)).argmax(-1)
            a = views(p, y)
            if ((a[0]-base[0]).mean() >= -0.5-1e-10 and
                (a[0]-base[0]).min() >= -1-1e-10 and
                (a[1]-base[1]).mean() >= -1e-10):
                key = (*a[[2,0,1]].mean(axis=1), coeff.count(0))
                candidates.append((key,[v*5 for v in coeff],a))
    assert tried == 231
    assert len(candidates) == {"resnet50": 171, "eupe_vitt16": 128}[model]
    _, chosen, acc = max(candidates,key=lambda entry:entry[0])
    print("Validation",model,"eligible",len(candidates),"/ 231, selected",chosen)
    print("Validation ERM",fmt(base.mean(axis=1)),"blend",fmt(acc.mean(axis=1)))
    return chosen, acc

def main(repo, features, export_logits):
    root = repo/"v2"
    r = root/"supplement/original_retention"
    with (repo/"reference/metrics.csv").open(encoding="utf-8-sig",newline="") as src:
        v1 = list(csv.DictReader(src))
    for path, target in read(r/"verified.json")["files"].items():
        assert hashlib.sha256((r/path).read_bytes()).hexdigest() == target
    plan = read(r/"plan.json")
    selected = read(r/"selection.json")
    assert selected["validation_only"] and not plan["test_used_to_select"]
    assert plan["validation_budgets_in_pp_mean_and_worst_seed"]["primary"] == [0.5,1]
    assert plan["grid_percent"] == 5
    sets = []
    for version, folder in [("V1", repo/"frozen"), ("V2", root/"frozen")]:
        with gzip.open(folder/"manifest.json.gz") as fp:
            rows = json.load(fp)
        by_split = {s:{x["photo"] for x in rows if x["split"]==s}
                    for s in ("train","probe","validation","test")}
        sets.append(by_split)
        print(version, len(rows), "photos", {k:len(v) for k,v in by_split.items()})
    for s in sets[0]:
        print("V1 and V2 common",s,len(sets[0][s]&sets[1][s]))
    assert sets[1]["test"] <= sets[0]["test"]
    assert sets[1]["validation"] <= sets[0]["validation"]
    assert sets[1]["probe"] <= sets[0]["probe"]
    assert len(sets[1]["train"] & sets[0]["train"]) == 8823
    with np.load(root/"frozen/heads.npz", allow_pickle=False) as source:
        heads = dict(source)
    names = plan["methods_in_weight_order"]
    assert list(heads["methods"][:3]) == names == ["ERM","MixedERM","GroupDRO"]
    assert list(heads["models"]) == plan["models"] == ["resnet50","eupe_vitt16"]
    assert list(heads["seeds"]) == plan["seeds"]
    val = validation_logits(repo, features, heads, rows, plan)
    choices = {}
    for model, scores in zip(plan["models"], val["logits"]):
        chosen, acc = search(model, scores, val["labels"])
        cfg = selected["selections"][model]["primary"]
        assert chosen == cfg["percent"]
        for i, view in enumerate(SCORES):
            expected = cfg["val"][view]
            np.testing.assert_allclose(acc[i], expected["by_seed"], rtol=0, atol=1e-8)
            np.testing.assert_allclose(acc[i].mean(), expected["mean"], rtol=0, atol=1e-8)
        choices[model] = chosen

    # Evaluate only the two validation-selected mixtures on the test features.
    print("Test percentages, three-seed means: Original Same Cross Both Flip")
    results = read(r/"test.json")["models"]
    with np.load(r/"predictions.npz", allow_pickle=False) as source:
        p = dict(source)
    assert list(p["seeds"]) == plan["seeds"] and list(p["views"]) == VIEWS
    assert not np.intersect1d(val["index"], p["index"]).size
    np.testing.assert_array_equal(p["index"], [x["index"] for x in rows if x["split"]=="test"])
    for model in plan["models"]:
        print(model,"ERM / MixedERM / GroupDRO blend (%)",choices[model])
        for name in names:
            sel = [a for a in v1 if a["model"] == model and a["method"] == name]
            assert sorted(int(a["seed"]) for a in sel) == plan["seeds"]
            print("V1",name,fmt(np.mean([score_v1(a) for a in sel],axis=0)))
        with np.load(root/"frozen"/("test_"+model+".npz"), allow_pickle=False) as source:
            cache = dict(source)
        assert np.array_equal(cache["index"], p["index"])
        assert np.array_equal(p["labels"],[rows[i]["y"] for i in p["index"]])
        q = pred_logits(model,cache["x"],heads)
        avg = {}
        for name, logits in zip(names+["primary"], [*q, sum(n*t for n,t in zip(choices[model],q))]):
            pred = p[model+"_"+name]
            assert np.array_equal(logits.argmax(-1), pred), (model,name,"prediction mismatch")
            tab = views(pred,p["labels"])
            for i,v in enumerate(["original","same","cross","both"]):
                np.testing.assert_allclose(tab[i],results[model][name][v]["by_seed"], rtol=0, atol=1e-8)
            avg[name] = tab.mean(axis=1)
            print("V2",name,fmt(avg[name]))
        for ref in ["ERM","GroupDRO"]:
            print("V2 primary minus",ref,"(pp)",fmt(avg["primary"]-avg[ref]))

    if export_logits is not None:
        with export_logits.open("xb") as f:
            np.savez_compressed(f, **val)
        print("Saved validated logits:", export_logits)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("repo",type=Path)
    args.add_argument("--features",type=Path)
    args.add_argument("--export-logits", type=Path, metavar="NEW_FILE",
                      help="Save validation-only scores rebuilt with --features.")
    opts = args.parse_args()
    if opts.export_logits is not None and opts.features is None:
        args.error("--export-logits requires --features")
    main(opts.repo, opts.features, opts.export_logits)
