"""One vs rest spatial feature ablation for the three E cases. No fitting."""
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from matplotlib import patheffects
from matplotlib.patches import Rectangle
from spatial_cases import RUN, OUT, SEED, METHODS, NAMES, CONFIG, Interventions, local_backbone, read_json
from show_cases import (BG, TEXT, FAINT, WARM, COOL, MINT, CM, CHOSEN, F_interp,
                        panel, plt, rule, write)

EXPORT = Path(__file__).resolve().parent / "output" / "F_多類別熱圖"
FIGURES = EXPORT / "figures"
VIEWS = ("cross", "gray", "background", "same")


def support(z, y):
    # True-class log odds, including every other class in the denominator.
    other = torch.arange(z.shape[-1]) != y
    return z[:, y] - torch.logsumexp(z[:, other], dim=1)


def measure(a, ckpt, y):
    # a has shape (4 views, 2048 channels, 8, 8). Each ablation sets
    # all channels of one location to zero before global average pooling.
    cells = a[0].flatten(1).T
    pooled = a.mean((2,3))
    minus_one = pooled[0] - cells / len(cells)
    emb = F.normalize(torch.cat([pooled, minus_one]), dim=1)
    z = F.linear((emb-ckpt["mean"])/ckpt["std"],ckpt["head"]["weight"].double(),
                 ckpt["head"]["bias"].double())
    assert z.shape == (68,20) and torch.isfinite(z).all()
    p = z.softmax(1)[:,y]
    odds = support(z,y)
    torch.testing.assert_close(odds.sigmoid(),p)
    h = odds[0] - odds[len(VIEWS):]
    assert torch.equal(h.sign(),(p[0]-p[len(VIEWS):]).sign())
    pred = z.argmax(1)
    competitor = z.clone()
    competitor[:, y] = -torch.inf
    info = [dict(view=view, prediction=NAMES[pred[i]], target_pct=100*p[i].item(),
                 competitor=NAMES[competitor[i].argmax()], log_odds=odds[i].item(),
                 true_rank=1+int((z[i]>z[i,y]).sum())) for i,view in enumerate(VIEWS)]
    return info, h.reshape(8,8).numpy(), z.numpy()


def render(idx, n, name, image, mask, heads, maps, authors):
    fig = plt.figure(figsize=(19.2,10.8),dpi=100,facecolor=BG)
    write(fig,70,50,f"ML_BIRD     /     ResNet-50     /     F{n}",23,MINT,True)
    write(fig,1850,50,"測試照  "+str(idx)+"     /     種子  "+str(SEED),21,FAINT,align="right")
    write(fig,70,129,f"哪些區域讓模型更傾向選「{name}」？",48,TEXT,True)
    write(fig,1850,132,"正確鳥種  vs.  其餘 19 類",27,FAINT,True,"right")
    rule(fig,70,185,1780)
    scale = max(np.abs(maps).max(),1e-12)
    for j,x in enumerate([70,674,1278]):
        ax=panel(fig,x,270,572,572)
        ax.set_axis_off()
        ax.imshow(image,interpolation="bilinear")
        if not j:
            write(fig,x,228,"同一張輸入",28,TEXT,True)
            write(fig,x+572,228,"真實鳥種　"+name,28,FAINT,True,"right")
            write(fig,x,892,"白線為鳥身輪廓，虛框為對照格" if idx==176 else "白線標出鳥身範圍",25,FAINT)
            continue
        h=F_interp(maps[j-1])
        value=np.arcsinh(9*h/scale)/np.arcsinh(9)
        ax.imshow(CM((value+1)/2)[:,:,:3],interpolation="bilinear",alpha=.43+.45*np.minimum(1,abs(value)*2.1))
        lines=ax.contour(mask.astype(float),[.5],colors=["#f6ffff"],linewidths=1.15)
        lines.set_path_effects([patheffects.Stroke(linewidth=2.3,foreground="#051225"),patheffects.Normal()])
        if idx == 176:
            # Compare the same two cells in both heads, selected from ERM alone.
            for k in (np.argmin(maps[0]), np.argmax(maps[0])):
                r,c=divmod(int(k),8)
                box=Rectangle((c*32-.5,r*32-.5),32,32,fill=False,edgecolor="white",
                              linewidth=1.6,linestyle=(0,(3,2)))
                box.set_path_effects([patheffects.Stroke(linewidth=3.3,foreground="#152338"),
                                      patheffects.Normal()])
                ax.add_patch(box)
        result=heads[j-1][0]
        ok=result["prediction"]==name
        write(fig,x,228,METHODS[j-1],31,TEXT,True)
        write(fig,x+572,228,("答對　" if ok else "誤判　")+result["prediction"],29,
              MINT if ok else "#ffab95",True,"right")
        write(fig,x,892,name+"的預測機率",25,FAINT)
        write(fig,x+572,890,f'{result["target_pct"]:.1f}%',38,TEXT,True,"right")
    rule(fig,70,946,1780)
    write(fig,70,997,"降低支持",25,COOL,True)
    ax=panel(fig,218,985,390,22)
    ax.imshow(np.linspace(0,1,512)[None,:],aspect="auto",cmap=CM)
    ax.set_axis_off()
    write(fig,648,997,"提高支持",25,WARM,True)
    write(fig,1850,997,"同圖共用色階　／　逐格停用 8 × 8 特徵圖，重算全部類別",22,FAINT,align="right")
    write(fig,70,1049,authors,17,FAINT)
    fig.savefig(FIGURES/f"F{n}.png",dpi=100,facecolor=BG)
    plt.close(fig)


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    data=Interventions(RUN)
    donors=read_json(RUN/"background_donors.json")
    net=torch.nn.Sequential(*list(local_backbone("resnet50").children())[:-2])
    mean,std=[torch.tensor(CONFIG["input"][k])[None,:,None,None] for k in ("mean","std")]
    checkpoints=[torch.load(RUN/"heads/resnet50"/str(SEED)/(m+".pt"),map_location="cpu",weights_only=True)
                 for m in METHODS]
    FIGURES.mkdir(parents=True,exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    with np.load(RUN/"results/resnet50_predictions.npz") as stream:
        official=dict(stream)
    keys=list(zip(official["seeds"],official["methods"]))
    rows=[]
    for n,idx in enumerate(CHOSEN,1):
        ids=np.array([idx])
        row=data.rows[idx]
        y=row["y"]
        donor=donors[row["cross"]]
        mask=np.unpackbits(data.masks[idx],axis=1).astype(bool)
        images=np.stack([data.batch(v,ids)[0] if v!="background" else data.real[row["cross"]] for v in VIEWS])
        assert np.array_equal(images[0],np.where(mask[:,:,None],images[1],images[2]))
        x=torch.tensor(images).permute(0,3,1,2).float()/255
        a=net((x-mean)/std).double()
        assert a.shape==(4,2048,8,8)
        heads,maps,logits=zip(*(measure(a,h,y) for h in checkpoints))
        pos = np.flatnonzero(official["indices"]==idx).item()
        assert official["truth"][pos]==y
        for m,results in zip(METHODS,heads):
            for result in results:
                v=result["view"]
                if v!="background":
                    predicted=official["predictions"][keys.index((SEED,m)),list(official["views"]).index(v),pos]
                    assert result["prediction"]==NAMES[predicted]
                rows.append(dict(index=idx,target=NAMES[y],method=m,seed=SEED,**result))
        np.savez_compressed(OUT/f"one_vs_rest_{idx}.npz",heatmaps=np.stack(maps),logits=np.stack(logits),
                            target=y,methods=METHODS,views=VIEWS,mask=mask)
        def source(r):
            lic={"by-nc":"CC BY-NC 4.0","by":"CC BY 4.0","zero":"CC0"}[r["license"].split("/")[-3]]
            return f'{r["author"]} ({lic})'
        credit="iNaturalist    /    鳥身  "+source(row)+"     /     背景  "+source(donor)+"     /     遮罩合成與熱圖疊加"
        print(idx,credit,row["observation_url"],donor["observation_url"],flush=True)
        render(idx,n,NAMES[y],images[0],mask,heads,maps,credit)
    with (OUT/"one_vs_rest.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()

