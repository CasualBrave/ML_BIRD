"""Fit and validate linear heads on fixed embeddings. This process never reads test features for scoring."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import math
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from settings import CONFIG, OUT, PROTOCOL, read_json, save_json, sha256

PARAM = CONFIG["training"]
VIEWS = tuple(PARAM["views"])
METHODS = tuple(PARAM["methods"])
SEEDS = tuple(PROTOCOL["seeds"])


class TrainingData:
    def __init__(self,root,model):
        self.rows=read_json(root/"manifest.json")
        self.y=np.array([r["y"] for r in self.rows],dtype=np.int64)
        self.classes=int(self.y.max())+1
        self.ids={s:np.flatnonzero([r["split"]==s for r in self.rows]) for s in ("train","probe","validation")}
        self.f=[]
        for view in VIEWS:
            folder=root/"features"/view
            assert read_json(folder/"complete.json")["rows"]==len(self.rows)
            assert np.array_equal(np.load(folder/"ids.npy"),np.arange(len(self.rows)))
            self.f.append(np.load(folder/f"{model}.npy",mmap_mode="r"))
        self.dim=self.f[0].shape[1]
        sums=np.zeros(self.dim,dtype=np.float64)
        squares=sums.copy()
        for block in np.array_split(self.ids["train"],max(1,len(self.ids["train"])//500)):
            x=self.f[0][block].astype(np.float32)
            sums+=x.sum(0,dtype=np.float64); squares+=np.square(x).sum(0,dtype=np.float64)
        self.mean=torch.tensor(sums/len(self.ids["train"]),dtype=torch.float32)
        self.std=torch.tensor(np.sqrt(np.maximum(squares/len(self.ids["train"])-self.mean.numpy()**2,1e-6)),dtype=torch.float32)
        self.cache={}
        for split,ids in self.ids.items():
            self.cache[split]=[torch.from_numpy(a[ids].copy()) for a in self.f]

    def values(self,split,view,local):
        return (self.cache[split][view][local].float()-self.mean)/self.std

    def labels(self,split):
        return torch.as_tensor(self.y[self.ids[split]])

    def classify(self):
        return nn.Linear(self.dim,self.classes)


@torch.no_grad()
def validate(head,data):
    y=data.labels("validation")
    group=[]
    losses=[]
    for view in range(3):
        scores=torch.cat([head(data.values("validation",view,part)) for part in torch.arange(len(y)).split(512)])
        ok=(scores.argmax(1)==y).float()
        group.extend([ok[y==i].mean().item() for i in range(data.classes)])
        losses.append(F.cross_entropy(scores,y).item())
    assert np.isfinite(group).all()
    return dict(score=(float(np.mean(group))+min(group))/2,macro=float(np.mean(group)),worst=min(group),
                loss=float(np.mean(losses)))


class Best:
    def __init__(self):
        self.key=(-float("inf"),-float("inf"))
        self.history=[]

    def consider(self,head,data,epoch,**settings):
        metrics=validate(head,data)
        self.history.append(dict(epoch=epoch,**settings,**metrics))
        key=(metrics["score"],-metrics["loss"])
        if key>self.key:
            self.key=key
            self.state=copy.deepcopy(head.state_dict())
            self.record=self.history[-1]


def erm(data,seed,epochs):
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed)
    head=data.classify()
    opt=torch.optim.AdamW(head.parameters(),lr=PARAM["lr"],weight_decay=PARAM["weight_decay"])
    y=data.labels("train")
    best=Best()
    for epoch in range(epochs):
        perm=rng.permutation(len(y))
        for ids in np.array_split(perm,max(1,math.ceil(len(y)/PARAM["batch_size"]))):
            opt.zero_grad()
            F.cross_entropy(head(data.values("train",0,ids)),y[ids]).backward()
            opt.step()
        best.consider(head,data,epoch+1)
    return best


def grouped(data,seed,epochs,dro):
    """Identical stratified minibatches for MixedERM and GroupDRO, different loss weights."""
    rng=np.random.default_rng(seed+107)
    torch.manual_seed(seed)
    head=data.classify()
    opt=torch.optim.AdamW(head.parameters(),lr=PARAM["lr"],weight_decay=PARAM["weight_decay"])
    y=data.labels("train").numpy()
    buckets=[np.flatnonzero(y==i) for i in range(data.classes)]
    by_class=np.bincount(y)/len(y)
    p=torch.tensor(np.concatenate([m*by_class for m in PARAM["mixed_view_weights"]]),dtype=torch.float32)
    log_weights=p.log()
    per_group=PARAM["per_group_in_batch"]
    batch=3*data.classes*per_group
    labels=torch.arange(data.classes).repeat_interleave(per_group).repeat(3)
    best=Best()
    for epoch in range(epochs):
        for _ in range(max(1,math.ceil(len(y)/batch))):
            parts=[]
            for view in range(3):
                indices=np.concatenate([rng.choice(b,per_group,replace=True) for b in buckets])
                parts.append(data.values("train",view,indices))
            losses=F.cross_entropy(head(torch.cat(parts)),labels,reduction="none").reshape(-1,per_group).mean(1)
            if dro:
                log_weights+=PARAM["dro_step"]*losses.detach()
                log_weights-=log_weights.logsumexp(0)
                weights=log_weights.exp()
            else:
                weights=p
            loss=torch.dot(weights,losses)
            opt.zero_grad()
            loss.backward()
            opt.step()
        best.consider(head,data,epoch+1)
    return best


def dfr(data,seed,epochs):
    """Balanced held-out groups, L1 multinomial logistic head, averaging three subsamples."""
    y=data.labels("probe").numpy()
    buckets=[np.flatnonzero(y==j) for j in range(data.classes)]
    n=min(map(len,buckets))
    best=Best()
    for lam in PARAM["dfr_l1"]:
        heads,sets,rngs=[],[],[]
        for rep in range(PARAM["dfr_repetitions"]):
            rng=np.random.default_rng(seed+131*rep)
            samples=np.concatenate([rng.choice(b,n,replace=False)+v*len(y) for v in range(3) for b in buckets])
            head=data.classify()
            nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
            heads.append(head);sets.append(samples);rngs.append(rng)
        for epoch in range(epochs):
            step=PARAM["dfr_lr"]/(1+epoch*PARAM["dfr_lr_decay"])
            for head,samples,rng in zip(heads,sets,rngs):
                for batch in np.array_split(rng.permutation(samples),max(1,math.ceil(len(samples)/PARAM["batch_size"]))):
                    vv,ii=np.divmod(batch,len(y))
                    parts=[data.values("probe",v,ii[vv==v]) for v in range(3)]
                    yy=torch.tensor(np.concatenate([y[ii[vv==v]] for v in range(3)]))
                    head.zero_grad()
                    F.cross_entropy(head(torch.cat(parts)),yy).backward()
                    with torch.no_grad():
                        head.weight.add_(head.weight.grad,alpha=-step)
                        head.weight.copy_(F.softshrink(head.weight,lambd=step*lam))
                        head.bias.add_(head.bias.grad,alpha=-step)
            avg=data.classify()
            avg.load_state_dict({k:torch.stack([h.state_dict()[k] for h in heads]).mean(0) for k in avg.state_dict()})
            best.consider(avg,data,epoch+1,l1=lam,repetitions=PARAM["dfr_repetitions"],per_group=n)
    return best


def shortcut(data,seed,epochs,base):
    """ShortcutProbe paper equations 2–10 with a QR-parameterized orthogonal projector."""
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed+71)
    frozen=data.classify()
    frozen.load_state_dict(base)
    frozen.requires_grad_(False)
    labels=data.labels("probe").repeat(3)
    features=torch.cat([data.values("probe",v,slice(None)) for v in range(3)])
    with torch.no_grad():
        prob=frozen(features).softmax(1)
        pred=prob.argmax(1)
        entropy=-(prob*prob.clamp_min(1e-12).log()).sum(1)
    correct=pred==labels
    def confident(indices):
        return indices[entropy[indices].argsort()[:max(1,math.ceil(len(indices)*PARAM["shortcut_confident_fraction"]))]].numpy()
    def buckets(detector):
        groups=[]
        for c in range(data.classes):
            correct_ids=confident(torch.where(correct & (labels==c))[0])
            wrong_ids=confident(torch.where(~correct & ((pred if detector else labels)==c))[0])
            if len(correct_ids) and len(wrong_ids):
                groups.extend([correct_ids,wrong_ids])
        if not groups:
            raise RuntimeError("The held-out probe lacks correct/error pairs for ShortcutProbe")
        return groups
    det=buckets(True)
    mit=buckets(False)
    basis=nn.Parameter(torch.randn(data.dim,min(PARAM["shortcut_rank"],data.classes,data.dim))*.02)
    opt=torch.optim.Adam([basis],lr=PARAM["shortcut_projection_lr"])
    batch_per=max(3,PARAM["batch_size"]//len(det))
    for _ in range(max(24,8*math.ceil(len(labels)/PARAM["batch_size"]))):
        index=np.concatenate([rng.choice(g,batch_per) for g in det])
        x=features[index]
        q=torch.linalg.qr(basis,mode="reduced").Q
        delta=(x@q)@q.T
        loss=F.cross_entropy(frozen(delta),pred[index])+PARAM["shortcut_reconstruction_weight"]*(delta-x).square().mean()
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        q=torch.linalg.qr(basis,mode="reduced").Q
        projection=(features@q)@q.T
    head=data.classify()
    head.load_state_dict(base)
    opt=torch.optim.AdamW(head.parameters(),lr=PARAM["shortcut_head_lr"],weight_decay=PARAM["weight_decay"])
    best=Best()
    per=max(3,PARAM["batch_size"]//len(mit))
    for epoch in range(epochs):
        for _ in range(max(2,math.ceil(len(labels)/PARAM["batch_size"]))):
            idx=np.concatenate([rng.choice(g,per) for g in mit])
            loss=F.cross_entropy(head(features[idx]),labels[idx])/F.cross_entropy(head(projection[idx]),labels[idx]).clamp_min(1e-6)
            opt.zero_grad();loss.backward();opt.step()
        best.consider(head,data,epoch+1,basis_rank=q.shape[1],detector_classes=len(det)//2,
                      mitigation_classes=len(mit)//2)
    best.basis=q.detach()
    return best


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    root = OUT / "run"
    manifest_hash = read_json(root / "dataset.json")["sha256"]
    feature_ids = [read_json(root / "features" / v / "complete.json")["signature"] for v in VIEWS]
    training_id = hashlib.sha256(json.dumps([manifest_hash, feature_ids, PARAM, PROTOCOL, torch.__version__,
                                             sha256(Path(__file__))], sort_keys=True).encode()).hexdigest()
    torch.set_num_threads(3)
    for model in ("eupe_vitt16","resnet50"):
        data=TrainingData(root,model)
        for seed in SEEDS:
            directory=root/"heads"/model/str(seed)
            directory.mkdir(parents=True,exist_ok=True)
            base=None
            for method in METHODS:
                dest=directory/f"{method}.pt"
                metrics=directory/f"{method}.json"
                if dest.exists() and metrics.exists():
                    existing=torch.load(dest,map_location="cpu",weights_only=True)
                    if existing.get("training_id")==training_id and read_json(metrics).get("training_id")==training_id:
                        if method=="ERM":
                            base=existing["head"]
                        continue
                start=time.monotonic()
                epochs=PARAM["epochs"]
                if method=="ERM":
                    best=erm(data,seed,epochs)
                    base=best.state
                elif method in ("GroupDRO","MixedERM"):
                    best=grouped(data,seed,epochs,method=="GroupDRO")
                elif method=="DFR":
                    best=dfr(data,seed,epochs)
                else:
                    best=shortcut(data,seed,epochs,base)
                checkpoint=dict(head=best.state,mean=data.mean,std=data.std,
                                manifest_sha256=manifest_hash,training_id=training_id)
                if method=="ShortcutProbe":
                    checkpoint["shortcut_basis"]=best.basis
                tmp=dest.with_suffix(".partial")
                torch.save(checkpoint,tmp);tmp.replace(dest)
                save_json(metrics,dict(model=model,method=method,seed=seed,selected=best.record,
                          epochs=epochs,training_id=training_id,history=best.history,train_seconds=time.monotonic()-start))
                print(model,seed,method,best.record,round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    main()
