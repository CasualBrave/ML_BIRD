"""ResNet-50 case illustrations, not a test-set effect estimate. Offline FP32."""
import sys, csv
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from blur_features import CONFIG, RUN, Interventions, local_backbone, read_json, DEST

OUT = DEST.parent / "spatial_cases"
SEED = 20261201
METHODS = ("ERM","GroupDRO")
NAMES = [s["common"] for s in read_json(RUN/"dataset.json")["species"]]


def candidates(data):
    p = dict(np.load(RUN/"results/resnet50_predictions.npz"))
    idx,y = p["indices"],p["truth"]
    def pred(method,view):
        k = list(zip(p["seeds"],p["methods"])).index((SEED,method))
        return p["predictions"][k,list(p["views"]).index(view)]
    sizes=np.concatenate([np.unpackbits(data.masks[ii],axis=2).mean((1,2)) for ii in np.array_split(idx,50)])
    rival=pred("ERM","cross")
    choose=(sizes>.07)&(sizes<.5)&(rival!=y)&(pred("GroupDRO","cross")==y)&(pred("GroupDRO","gray")==y)
    for m in METHODS:
        choose &= pred(m,"same")==y
    return [(int(i),int(t),int(r)) for i,t,r in zip(idx[choose],y[choose],rival[choose])]


@torch.no_grad()
def extract(data, chosen):
    device="cuda" if torch.cuda.is_available() else "cpu"
    net=local_backbone("resnet50").to(device)
    layer4=torch.nn.Sequential(*list(net.children())[:-2])
    param=[torch.tensor(CONFIG["input"][k],device=device)[None,:,None,None] for k in ("mean","std")]
    heads=[torch.load(RUN/"heads/resnet50"/str(SEED)/(name+".pt"),map_location="cpu",weights_only=True) for name in METHODS]
    records=[]
    for i,y,r in chosen:
        ids=np.array([i])
        same,full,bird=[data.batch(v,ids)[0] for v in ("same","cross","gray")]
        bg=data.real[data.pairs["cross"][i]]
        mask=np.unpackbits(data.masks[i],axis=1).astype(bool)
        assert np.array_equal(full,np.where(mask[:,:,None],bird,bg))
        images=np.stack([np.full_like(bg,128),bg,bird,full,same])
        x=torch.tensor(images,device=device).permute(0,3,1,2).float()/255
        a=layer4((x-param[0])/param[1]).cpu().double()
        pooled=a.mean((2,3))
        f=F.normalize(pooled,dim=1)
        frac=torch.tensor(mask*1.).reshape(8,32,8,32).mean((1,3))
        cases=[]
        for method,ck in zip(METHODS,heads):
            mu,sd=ck["mean"].double(),ck["std"].double()
            w,b=ck["head"]["weight"].double(),ck["head"]["bias"].double()
            z=F.linear((f-mu)/sd,w,b)
            margin=z[:,y]-z[:,r]
            diff=(w[y]-w[r])/sd
            offset=(b[y]-b[r])-diff@mu
            spatial=(diff[:,None,None]*a[3]).sum(0)/(64*pooled[3].norm())
            assert torch.allclose(spatial.sum()+offset,margin[3],atol=1e-7)
            # Allocate 8x8 positions by fractional mask cover, not by upsampling scores.
            pos=spatial.clamp_min(0)
            fg_pos=(pos*frac).sum()
            fg=(spatial*frac).sum()
            bk=spatial.sum()-fg
            m0,mb,mf,mfull,msame=margin.tolist()
            # Average the two orders in which the original background tile and bird are added.
            add_bird=.5*((mf-m0)+(mfull-mb))
            add_bg=.5*((mb-m0)+(mfull-mf))
            assert abs(m0+add_bird+add_bg-mfull)<1e-6
            cases.append(dict(index=i,true=NAMES[y],rival=NAMES[r],donor=NAMES[data.rows[i]["cross_y"]],
                        method=method,area=mask.mean(),pred=NAMES[int(z[3].argmax())],
                        same_pred=NAMES[int(z[4].argmax())],bg_pred=NAMES[int(z[1].argmax())],
                        gray_pred=NAMES[int(z[2].argmax())],empty=m0,bg=mb,bird=mf,full=mfull,same=msame,
                        add_bird=add_bird,add_bg=add_bg,drop_bird=mfull-mb,bg_impact=mfull-mf,
                        mask_in=float(fg),mask_out=float(bk),bias=float(offset),
                        pos_frac=float(fg_pos/pos.sum()) if pos.sum()>0 else np.nan,
                        map=spatial.numpy(),mask=mask,images=images,frac=frac.numpy()))
        if [c["pred"] for c in cases]!=[NAMES[r],NAMES[y]] or any(c["same_pred"]!=NAMES[y] for c in cases):
            continue
        records.append(cases)
    return records


def shortlist():
    torch.set_num_threads(3)
    data=Interventions(RUN)
    choices=candidates(data)
    pairs=extract(data,choices)
    def rank(pair):
        e,g=pair
        return (g["pos_frac"]-e["pos_frac"])*5+min(-e["full"],g["full"])*.5+g["mask_in"]*.45+int(e["rival"]==e["donor"])
    print("candidates",len(choices),"confirmed",len(pairs))
    for e,g in sorted(pairs,key=rank,reverse=True):
        if not (g["bg"]<0 and g["bird"]>0 and g["add_bird"]>0 and g["mask_in"]>0 and g["pos_frac"]>.28):continue
        print(g['index'],e['true'],e['rival'],'*' if e['donor']==e['rival'] else '-',round(g['area'],2),
              *(f"{z['pos_frac']:.2f} m{z['full']:.1f} in{z['mask_in']:.1f} out{z['mask_out']:.1f} bg{z['bg']:.1f} bird{z['bird']:.1f}" for z in (e,g)))


if __name__=="__main__":
    shortlist()

