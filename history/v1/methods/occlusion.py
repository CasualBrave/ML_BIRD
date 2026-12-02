"""Mask a measured part of the bird with a neutral rectangle on matched foregrounds."""
import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

from settings import OUT, SEED, read_json, save_json

LEVELS = (0, 40, 70)
BACKGROUNDS = ("same", "cross")
PER_SPECIES = 60


def sample(rows):
    by_species = {}
    for row in rows:
        if row["split"] == "test":
            key = hashlib.sha256(f"{SEED}|occlusion|{row['obs']}".encode()).digest()
            by_species.setdefault(row["y"], []).append((key, row["index"]))
    assert all(len(items) >= PER_SPECIES for items in by_species.values())
    return np.array(sorted(idx for items in by_species.values() for _, idx in sorted(items)[:PER_SPECIES]))


def rectangle(mask, from_right, fraction):
    y, x = np.nonzero(mask)
    low, high = int(x.min()), int(x.max()) + 1
    columns = mask[:,low:high].sum(0)
    if from_right:
        columns = columns[::-1]
    cumulative = np.r_[0, columns.cumsum()]
    width = int(np.argmin(abs(cumulative / len(x) - fraction)))
    x0, x1 = (high-width, high) if from_right else (low, low+width)
    return (int(y.min()), int(y.max())+1, x0, x1), float(cumulative[width] / len(x))


def encode(root, cache):
    from features import Encoders, MODELS
    from interventions import Interventions
    destination = root / "occlusion"
    destination.mkdir(exist_ok=True)
    dataset = read_json(root/"dataset.json")
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    record = destination / "inputs.json"
    store = destination / "embeddings.npz"
    if record.is_file() and store.is_file():
        prior = read_json(record)
        if prior["manifest_sha256"] == dataset["sha256"] and prior["code_sha256"] == digest:
            return
    torch.set_num_threads(2)
    enc = Encoders(cache, cpu=True)
    data = Interventions(root)
    indices = sample(data.rows)
    arrays = {model: np.empty((len(LEVELS),2,len(indices),dim), dtype=np.float16)
              for model,dim in MODELS.items()}
    fractions = np.zeros((len(LEVELS),len(indices)))
    boxes = np.zeros((len(LEVELS),len(indices),4), dtype=int)
    obs = [data.rows[i]["obs"] for i in indices]
    sides = np.array([hashlib.sha256(f"side|{i}".encode()).digest()[0] % 2 for i in obs], dtype=bool)
    for start in range(0,len(indices),8):
        end = min(start+8,len(indices))
        ids = indices[start:end]
        masks = np.unpackbits(data.masks[ids], axis=2).astype(bool)
        birds = data.images[ids]
        base = [data.batch(bg,ids,birds,masks[...,None]) for bg in BACKGROUNDS]
        for l,level in enumerate(LEVELS):
            views = [v.copy() for v in base]
            for j,mask in enumerate(masks):
                box, frac = rectangle(mask,sides[start+j],level/100)
                boxes[l,start+j] = box
                fractions[l,start+j] = frac
                y0,y1,x0,x1 = box
                for view in views:
                    view[j,y0:y1,x0:x1] = 128
            for b,view in enumerate(views):
                for model,features in enc.compute(view).items():
                    arrays[model][l,b,start:end] = features
        if end % 120 == 0 or end == len(indices):
            print("occlusion foregrounds",end,"/",len(indices),flush=True)
    temp = store.with_suffix(".partial.npz")
    np.savez(temp, indices=indices, obs=obs, levels=LEVELS, boxes=boxes, area=fractions, **arrays)
    temp.replace(store)
    save_json(record,dict(manifest_sha256=dataset["sha256"],code_sha256=digest,per_species=PER_SPECIES,
              n=len(indices),views=len(LEVELS)*len(BACKGROUNDS),device_counts=enc.counts,
              perturbed_fraction=[dict(target=l,mean=float(x.mean()),minimum=float(x.min()),maximum=float(x.max()))
                                  for l,x in zip(LEVELS,fractions)]))


def score(root, selected):
    from evaluate import PairedIntervals
    from torch.nn import functional as F
    torch.set_num_threads(2)
    destination = root / "occlusion"
    rows = read_json(root/"manifest.json")
    digest = read_json(root/"dataset.json")["sha256"]
    stats = read_json(destination/"inputs.json")
    assert stats["manifest_sha256"] == digest
    results = []
    with np.load(destination/"embeddings.npz") as cache:
        indices = cache["indices"]
        assert np.array_equal(indices,sample(rows))
        assert np.array_equal(cache["obs"],[rows[i]["obs"] for i in indices])
        truth = np.array([rows[i]["y"] for i in indices])
        bootstrap = PairedIntervals([rows[i]["observer_group"] for i in indices])
        assert np.array_equal(cache["levels"],LEVELS)
        for model, choice in selected.items():
            x = torch.from_numpy(cache[model]).float()
            with np.load(root/"results"/f"{model}_predictions.npz") as full:
                mapping = np.searchsorted(full["indices"],indices)
                assert np.array_equal(full["indices"][mapping],indices)
                keys = list(zip(full["seeds"],full["methods"]))
                views = list(full["views"])
                primary = full["predictions"]
            for method in ("ERM",choice):
                head = torch.load(root/"heads"/model/str(SEED)/(method+".pt"),map_location="cpu",weights_only=True)
                assert head["manifest_sha256"] == digest
                weights = head["head"]
                pred = F.linear((x-head["mean"])/head["std"],weights["weight"],weights["bias"]).argmax(-1).numpy()
                k = keys.index((SEED,method))
                controls = np.stack([primary[k,views.index(v),mapping] for v in BACKGROUNDS])
                control_agreement = float((controls == pred[0]).mean())
                baseline_gap = (pred[0,0] == truth).astype(float) - (pred[0,1] == truth)
                baseline_flip = pred[0,0] != pred[0,1]
                for l,level in enumerate(LEVELS):
                    a,b = pred[l]
                    gap = (a == truth).astype(float) - (b == truth)
                    flip = a != b
                    results.append(dict(model=model,method=method,occlusion_percent=level,n=len(truth),
                                  control_agreement=control_agreement,same=float((a==truth).mean()),cross=float((b==truth).mean()),
                                  gap=bootstrap.estimate(gap),flip=bootstrap.estimate(flip),
                                  gap_change=bootstrap.estimate(gap-baseline_gap),flip_change=bootstrap.estimate(flip.astype(float)-baseline_flip)))
    save_json(destination/"results.json",dict(inputs=stats,results=results))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache",type=Path,default=Path(os.environ.get("LOCALAPPDATA","."))/"ml-final-model-cache")
    args = ap.parse_args()
    encode(OUT/"run",args.cache)
