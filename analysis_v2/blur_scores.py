"""Score matched same/cross backgrounds under isolated foreground or background blur."""
import numpy as np
import torch
from torch.nn import functional as F
from blur_features import RUN, DEST, LEVELS, read_json
from analyze_existing import read_csv, save_csv
from paired_analysis import paired_bootstrap, response, key
from compute_sensitivity import MODELS, SEEDS, METHODS

KEYS = [(s,m) for s in SEEDS for m in METHODS]


def load_view(model, part, sigma, view, idx):
    if sigma in (2,8):
        d = DEST/"features"
        assert read_json(d/f"complete_{sigma}.json")["signature"] == read_json(RUN/"features/blocks.json")["signature"]
        assert np.array_equal(np.load(d/f"ids_{sigma}.npy"),idx)
        return np.load(d/f"{sigma}_{part}_{view}_{model}.npy",mmap_mode="r"), None
    name = f"blur_{part}_{view}" if sigma else view
    d = RUN/"features"/name
    ids = np.load(d/"ids.npy")
    arr = np.load(d/f"{model}.npy",mmap_mode="r")
    pos = idx if name in ("same","cross","original") else np.arange(len(idx))
    assert np.array_equal(ids[pos],idx)
    return arr[pos], name


def score_fn(model):
    heads = [torch.load(RUN/"heads"/model/str(s)/(m+".pt"), weights_only=True,
                        map_location="cpu") for s,m in KEYS]
    mean, sd = heads[0]["mean"],heads[0]["std"]
    assert all(torch.equal(h["mean"],mean) and torch.equal(h["std"],sd) for h in heads)
    w,b = (torch.cat([h["head"][k] for h in heads]) for k in ("weight","bias"))
    def compute(x):
        def chunk(block):
            return F.linear((torch.tensor(block,dtype=torch.float32)-mean)/sd,w,b)
        z = torch.cat([chunk(x[j:j+256]) for j in range(0,len(x),256)])
        assert torch.isfinite(z).all()
        return z.reshape(len(x),len(KEYS),20).permute(1,0,2).contiguous().numpy()
    return compute


def measurements(z, y, donor, t):
    a,b=z
    pa,pb = a.argmax(-1),b.argmax(-1)
    same,cross = pa==y,pb==y
    bg = np.stack([response(i,j) for i,j in zip(a,b)])
    return dict(same_pct=100.*same, cross_pct=100.*cross, both_pct=100.*(same&cross),
                flip_pct=100.*(pa!=pb), stable_wrong_pct=100.*((pa==pb)&~same),
                donor_pct=100.*(pb==donor), raw=bg, calibrated=bg/t[:,None])


def main():
    torch.set_num_threads(3)
    rows = [r for r in read_json(RUN/"manifest.json") if r["split"]=="test"]
    idx,y,donor = [np.array([r[k] for r in rows]) for k in ("index","y","cross_y")]
    temperatures = {key(r):float(r["validation_temperature"]) for r in read_csv(DEST.parent/"sensitivity_summary.csv")}
    boot = paired_bootstrap([r["observer_group"] for r in rows])
    details, aggregate, diffs, controls = [],[],[],[]
    for model in MODELS:
        score = score_fn(model)
        with np.load(RUN/"results"/f"{model}_predictions.npz") as p:
            assert list(zip(p["seeds"],p["methods"])) == KEYS and np.array_equal(p["indices"],idx)
            assert np.array_equal(p["truth"],y)
            prior = dict(zip(p["views"], p["predictions"].transpose(1,0,2)))
        t = np.array([temperatures[model,s,m] for s,m in KEYS])
        store = dict(indices=idx, truth=y, methods=np.array([m for s,m in KEYS]),seeds=np.array([s for s,m in KEYS]))
        for k,(s,m) in enumerate(KEYS):
            acc = {v:100*(prior[v][k]==y).mean() for v in ("original","gray","background_only")}
            five = np.logical_and.reduce([prior[v][k]==y for v in ("same","cross","ai_water","ai_woodland","ai_open")])
            controls.append(dict(model=model,seed=s,method=m,all_five=100*five.mean(),**acc))
        for part in ("bg","fg"):
            for sigma in LEVELS:
                pair = []
                for view in ("same","cross"):
                    x,name=load_view(model,part,sigma,view,idx)
                    z=score(x)
                    pred=z.argmax(-1)
                    if name:
                        np.testing.assert_array_equal(pred, prior[name])
                    store[f"{part}_{sigma}_{view}"] = pred.astype(np.uint8)
                    pair.append(z)
                stats=measurements(pair,y,donor,t)
                store[f"{part}_{sigma}_raw"]=stats["raw"]
                for j,(seed,method) in enumerate(KEYS):
                    details.append(dict(model=model,seed=seed,method=method,part=part,sigma=sigma,
                                        **{k:v[j].mean() for k,v in stats.items()}))
                by_method = {k:v.astype(float).reshape(len(SEEDS),len(METHODS),len(idx)).mean(0)
                             for k,v in stats.items()}
                for j,method in enumerate(METHODS):
                    aggregate.append(dict(model=model,method=method,part=part,sigma=sigma,
                                          **{k:v[j].mean() for k,v in by_method.items()}))
                for k,v in by_method.items():
                    delta=v[METHODS.index("GroupDRO")]-v[METHODS.index("ERM")]
                    lo,hi=np.percentile(boot(delta),[2.5,97.5])
                    diffs.append(dict(model=model,part=part,sigma=sigma,metric=k,
                                      GroupDRO_minus_ERM=delta.mean(),lo=lo,hi=hi))
                print(model,part,sigma,"verified",flush=True)
        np.savez_compressed(DEST/f"{model}_test.npz", **store)
    save_csv(DEST/"by_seed.csv",details)
    save_csv(DEST/"averages.csv",aggregate)
    save_csv(DEST/"controls.csv",controls)
    save_csv(DEST/"groupdro_vs_erm.csv",diffs)


if __name__=="__main__":
    main()
