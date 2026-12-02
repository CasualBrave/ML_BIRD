"""Unseal the held-out records after fitting. Save predictions, group metrics and paired intervals."""
import argparse
import csv
import gzip
import json
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from settings import OUT, PROTOCOL, read_json, save_json
from train import METHODS, SEEDS, VIEWS

ALL_VIEWS=VIEWS+("shared","ai_water","ai_woodland","ai_open","gray","background_only",
                 "blur_fg_same","blur_fg_cross","blur_bg_same","blur_bg_cross")


def write_csv(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)


class PairedIntervals:
    def __init__(self, groups):
        names,self.group=np.unique(groups,return_inverse=True)
        self.n=len(names)
        rng=np.random.default_rng(PROTOCOL["primary_seed"])
        self.w=rng.multinomial(self.n,np.full(self.n,1/self.n),size=1200).astype(np.float32)
        self.den=self.w@np.bincount(self.group,minlength=self.n).astype(np.float32)

    def estimate(self,values):
        values=np.asarray(values,dtype=np.float32)
        sums=np.bincount(self.group,weights=values,minlength=self.n).astype(np.float32)
        ci=np.quantile((self.w@sums)/self.den,[.025,.975])
        return dict(mean=float(values.mean()),lo=float(ci[0]),hi=float(ci[1]))


def predictions(root,model,keys,idx,n_classes,digest):
    heads=[torch.load(root/"heads"/model/str(seed)/f"{method}.pt",map_location="cpu",weights_only=True)
           for seed,method in keys]
    assert all(h["manifest_sha256"]==digest for h in heads)
    assert len({h.get("training_id") for h in heads}) == 1, "Mixed training runs in the same output folder"
    mu,sd=heads[0]["mean"],heads[0]["std"]
    assert all(torch.equal(mu,h["mean"]) and torch.equal(sd,h["std"]) for h in heads)
    weights=torch.cat([h["head"]["weight"] for h in heads])
    biases=torch.cat([h["head"]["bias"] for h in heads])
    pred=np.empty((len(keys),len(ALL_VIEWS),len(idx)),dtype=np.uint8)
    confidence=np.empty(pred.shape,dtype=np.float16)
    for j,view in enumerate(ALL_VIEWS):
        folder=root/"features"/view
        assert (folder/"complete.json").is_file()
        source=np.load(folder/f"{model}.npy",mmap_mode="r")
        allids=np.load(folder/"ids.npy")
        get=idx if view in VIEWS else np.arange(len(idx))
        assert np.array_equal(allids[get],idx)
        for lo in range(0,len(idx),256):
            ids=get[lo:lo+256]
            x=(torch.from_numpy(source[ids]).float()-mu)/sd
            logits=F.linear(x,weights,biases).view(len(ids),len(keys),n_classes)
            proba,label=logits.softmax(-1).max(-1)
            pred[:,j,lo:lo+len(ids)]=label.T.numpy()
            confidence[:,j,lo:lo+len(ids)]=proba.T.numpy()
    return pred,confidence


def score_model(root,model,keys,rows,labels,boot,pred,species):
    groups,overview,details,pairs=[],[],{},[]
    nclass=len(species)
    areas=np.array([r["area"] for r in rows])
    donor_y=np.array([r["cross_y"] for r in rows])
    primary_erm=pred[keys.index((keys[0][0],"ERM"))]
    primary_mixed=pred[keys.index((keys[0][0],"MixedERM"))]
    for k,(seed,method) in enumerate(keys):
        output={view:pred[k,j] for j,view in enumerate(ALL_VIEWS)}
        ok={view:(v==labels) for view,v in output.items()}
        group_acc={}
        for view in ALL_VIEWS:
            accs=[]
            for c,sp in enumerate(species):
                sl=labels==c; accs.append(float(ok[view][sl].mean()))
                groups.append(dict(model=model,seed=seed,method=method,view=view,taxon=sp["id"],
                    species=sp["species"],common=sp["common"],n=int(sl.sum()),correct=int(ok[view][sl].sum()),accuracy=accs[-1]))
            group_acc[view]=accs
        flip=output["same"]!=output["cross"]
        dif=ok["same"].astype(float)-ok["cross"]
        for y,foreground in enumerate(species):
            for by,background in enumerate(species):
                if by==y:continue
                subset=(labels==y)&(donor_y==by)
                if not subset.any():continue
                pairs.append(dict(model=model,seed=seed,method=method,foreground=foreground["common"],
                    background_source=background["common"],n=int(subset.sum()),
                    same_correct=int(ok["same"][subset].sum()),cross_correct=int(ok["cross"][subset].sum()),
                    changed=int(flip[subset].sum()),predicted_background_species=int((output["cross"][subset]==by).sum())))
        row=dict(model=model,seed=seed,method=method,n=len(labels),
                 **{v:float(a.mean()) for v,a in ok.items()}, macro_cross=float(np.mean(group_acc["cross"])),
                 worst_swap_group=float(min(group_acc["same"]+group_acc["cross"])),
                 worst_cross_taxon=species[int(np.argmin(group_acc["cross"]))]["species"],
                 same_minus_cross=float(dif.mean()),flip_rate=float(flip.mean()),
                 correct_to_wrong=int((ok["same"] & ~ok["cross"]).sum()),
                 wrong_to_correct=int((~ok["same"] & ok["cross"]).sum()),
                 orig_to_cross_flip=float((output["original"]!=output["cross"]).mean()),
                 donor_label_rate=float((output["cross"]==donor_y).mean()),
                 blurry_bird_flip=float((output["blur_fg_same"]!=output["blur_fg_cross"]).mean()),
                 blurry_background_flip=float((output["blur_bg_same"]!=output["blur_bg_cross"]).mean()))
        overview.append(row)
        if seed!=keys[0][0]:
            continue
        def breakdown(mask):
            return dict(n=int(mask.sum()),same=float(ok["same"][mask].mean()),cross=float(ok["cross"][mask].mean()),
                        flip=float(flip[mask].mean()),gap=float(dif[mask].mean())) if mask.any() else dict(n=0)
        method_details=dict(gap=boot.estimate(dif),flip=boot.estimate(flip),
            cross_gain_vs_ERM=boot.estimate(ok["cross"].astype(float)-(primary_erm[2]==labels)),
            cross_gain_vs_MixedERM=boot.estimate(ok["cross"].astype(float)-(primary_mixed[2]==labels)),
            flip_change_vs_ERM=boot.estimate(flip.astype(float)-(primary_erm[1]!=primary_erm[2])),
            original_gain_vs_ERM=boot.estimate(ok["original"].astype(float)-(primary_erm[0]==labels)),
            donor_pull_gain=boot.estimate((output["cross"]==donor_y).astype(float)-(output["same"]==donor_y)),
            beta_size={"under_3pct":breakdown(areas<.03),"3_to_15pct":breakdown((areas>=.03)&(areas<.15)),
                       "at_least_15pct":breakdown(areas>=.15)},
            standard_mask=breakdown(np.array([r["mask_folder"]=="masks" for r in rows])),
            primary_high_confidence_mask=breakdown(np.array([r["mask_folder"]=="masks" and r["confidence"]>=.8 for r in rows])),
            mask_routes={route:breakdown(np.array([r["mask_folder"]==route for r in rows]))
                         for route in ("masks","alternate_masks","rescued")},
            per_species={sp["species"]:breakdown(labels==c) for c,sp in enumerate(species)})
        rates=[]
        for bank in sorted({r["shared"] for r in rows}):
            mask=np.array([r["shared"]==bank for r in rows])
            counts=np.bincount(output["shared"][mask],minlength=nclass)
            rates.append(dict(bank=bank,n=int(mask.sum()),species_present=int(len(np.unique(labels[mask]))),
                              most_predicted=species[counts.argmax()]["species"],most_fraction=float(counts.max()/len(output["shared"][mask]))))
        method_details["shared_background"]=rates
        details[method]=method_details
    return groups,overview,details,pairs


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    root=OUT/"run"
    directory=root/"results";directory.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    dataset=read_json(root/"dataset.json")
    species=dataset["species"]
    rows=[r for r in read_json(root/"manifest.json") if r["split"]=="test"]
    idx=np.array([r["index"] for r in rows])
    y=np.array([r["y"] for r in rows])
    boot=PairedIntervals([r["observer_group"] for r in rows])
    keys=[(s,m) for s in SEEDS for m in METHODS]
    allgroups,alloverview,details,allpairs=[],[],{},[]
    for model in ("resnet50","eupe_vitt16"):
        pred,conf=predictions(root,model,keys,idx,len(species),dataset["sha256"])
        np.savez_compressed(directory/f"{model}_predictions.npz", indices=idx, obs=np.array([r["obs"] for r in rows]),
                            truth=y,predictions=pred,confidence=conf,views=ALL_VIEWS,
                            methods=[m for _,m in keys],seeds=[s for s,_ in keys])
        groups,overview,detail,pairs=score_model(root,model,keys,rows,y,boot,pred,species)
        allgroups.extend(groups);alloverview.extend(overview);details[model]=detail
        allpairs.extend(pairs)
        with gzip.open(directory/f"{model}_primary_predictions.csv.gz","wt",encoding="utf-8",newline="") as f:
            w=csv.writer(f);w.writerow(["obs","method","actual_scientific_name",*ALL_VIEWS])
            for k,(seed,method) in enumerate(keys):
                if seed!=SEEDS[0]: continue
                for n,r in enumerate(rows):
                    w.writerow([r["obs"],method,r["species"],*[species[v]["species"] for v in pred[k,:,n]]])
    write_csv(directory/"metrics.csv",alloverview);write_csv(directory/"per_species.csv",allgroups)
    write_csv(directory/"foreground_by_donor_species.csv",allpairs)
    save_json(directory/"paired_intervals.json",details)
    save_json(directory/"evaluation.json",dict(test_observations=len(y),test_observer_groups=boot.n,
              n_classes=len(species),n_views=len(ALL_VIEWS),runs=len(alloverview),scores=alloverview))
    print("Scored",len(alloverview),"model/method/seed runs on",len(y),"foregrounds",flush=True)


if __name__=="__main__":
    main()
