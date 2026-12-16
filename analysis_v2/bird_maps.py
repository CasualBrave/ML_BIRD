"""Fixed-target Grad-CAM for the two pre-existing V2 cases per backbone."""
import numpy as np
import torch
from torch.nn import functional as F

from blur_features import local_backbone, Interventions, DEST, RUN, CONFIG, read_json
from report_figures import plt, INK, MUTED, TEAL, RED, NAMES
from analyze_existing import read_csv, save_csv, MODELS
from compute_sensitivity import SEEDS

PAIR = ("ERM", "GroupDRO")


def cam(net, model, images, target):
    # One forward pass, identical features. Only the linear prediction head changes.
    layer = net.layer4 if model=="resnet50" else net.blocks[-1].norm1
    capture = {}
    def hook(module, args, result):
        capture["x"] = result
        capture["raw"] = result if model=="resnet50" else args[0]
    handle = layer.register_forward_hook(hook)
    x = torch.tensor(images).float().permute(0,3,1,2)/255
    x = (x-torch.tensor(CONFIG["input"]["mean"])[None,:,None,None])/torch.tensor(CONFIG["input"]["std"])[None,:,None,None]
    try:
        encoded = F.normalize(net(x.requires_grad_(True)),dim=1)
    finally:
        handle.remove()

    def spatial(tensor):
        if model=="resnet50":
            return tensor
        patches = tensor[:,1+net.n_storage_tokens:]
        assert patches.shape[1]==256
        return patches.transpose(1,2).reshape(len(images),-1,16,16)

    raw = spatial(capture["raw"]).detach().norm(dim=1).numpy()
    masks, labels = [], []
    for method in PAIR:
        ckpt = torch.load(RUN/"heads"/model/str(SEEDS[0])/(method+".pt"),weights_only=True,map_location="cpu")
        z = F.linear((encoded-ckpt["mean"])/ckpt["std"],ckpt["head"]["weight"],ckpt["head"]["bias"])
        labels.append(z.argmax(1).tolist())
        grad, = torch.autograd.grad(z[:,target].sum(),capture["x"],retain_graph=method==PAIR[0])
        weights = spatial(grad).mean((2,3),keepdim=True)
        result = (weights*spatial(capture["x"]).detach()).sum(1).relu().numpy()
        assert np.isfinite(result).all() and np.isfinite(raw).all() and grad.abs().sum()>0
        masks.append(result)
    return raw, np.stack(masks), np.array(labels)


def draw():
    torch.set_num_threads(4)
    data=Interventions(RUN)
    names=[r["common"] for r in read_json(RUN/"dataset.json")["species"]]
    cases=read_csv(DEST.parent/"examples.csv")
    folder=DEST/"charts"
    folder.mkdir(exist_ok=True,parents=True)
    details=[]
    for model, title in zip(MODELS,NAMES):
        net=local_backbone(model)
        ids=[int(row["index"]) for row in cases if row["model"]==model and row["method"]=="ERM" and row["view"]=="same"]
        assert len(ids)==2
        for idx in ids:
            y=data.rows[idx]["y"]
            imgs=np.stack([data.batch(v,np.array([idx]))[0] for v in ("same","cross")])
            bird=np.unpackbits(data.masks[idx],axis=1).astype(bool)
            assert np.array_equal(imgs[0][bird],imgs[1][bird])
            raw, maps, labels=cam(net, model, imgs, y)
            filename=f"map_{model}_{idx}"
            np.savez_compressed(DEST/(filename+".npz"),feature_norm=raw,gradcam=maps,labels=labels)
            print(filename,raw.shape,labels.tolist(),maps.max(axis=(2,3)),flush=True)
            fig,axes=plt.subplots(2,4,figsize=(13.5,8.7))
            fig.subplots_adjust(left=.085,right=.968,wspace=.075,hspace=.24,bottom=.168,top=.823)
            fig.text(.04,.94,f"{title}   /   同一隻{names[y]}，換背景後的分類依據",fontsize=20,weight="bold")
            fig.text(.04,.888,f"青線是鳥身遮罩。兩個分類器都對真實類別「{names[y]}」畫熱圖，即使預測錯誤也不換目標。",fontsize=12,color=MUTED)
            for j,view in enumerate(("same","cross")):
                for col in range(4):
                    ax=axes[j,col]
                    ax.set_axis_off()
                    if j==0:
                        ax.set_title(("模型輸入","共用特徵強度","ERM   /   Grad-CAM","GroupDRO   /   Grad-CAM")[col],fontsize=13)
                    if col==0:
                        ax.text(-.06,.5,("同種\n來源","異種\n來源")[j],ha="right",va="center",transform=ax.transAxes,weight="bold")
                    ax.imshow(imgs[j])
                    if col:
                        if col==1:
                            ax.imshow(raw[j],cmap="viridis",vmin=raw.min(),vmax=raw.max(),extent=(-.5,255.5,255.5,-.5),interpolation="bilinear")
                        else:
                            method=PAIR[col-2]
                            field=maps[col-2,j]/max(float(maps.max()),1e-12)
                            heat=F.interpolate(torch.tensor(field)[None,None],size=(256,256),mode="bilinear",align_corners=False)[0,0].numpy()
                            ax.imshow(heat,cmap="inferno",alpha=.63,vmin=0,vmax=1)
                            label=names[labels[col-2,j]]
                            official=next(c["prediction"] for c in cases if c["model"]==model and c["method"]==method and int(c["index"])==idx and c["view"]==view)
                            details.append(dict(model=model,seed=SEEDS[0],index=idx,view=view,method=method,target=names[y],
                                                displayed_fp32=label,v1_fp16=official,peak=maps[col-2,j].max()))
                            color=TEAL if label==names[y] else RED
                            ax.text(.5,-.085,"預測　"+label,ha="center",va="center",color=color,transform=ax.transAxes,weight="bold")
                        ax.contour(bird.astype(float),[.5],colors=["#48eeee"],linewidths=.9)
            fig.text(.04,.067,"第二欄的黃綠色表示特徵向量較強。右兩欄亮黃區域代表對真實鳥種分數的正向反應較強，同張圖的四格共用色階。",fontsize=11,color=INK)
            fig.text(.04,.027,f"測試索引 {idx}   /   種子 {SEEDS[0]}   /   重算使用 FP32。色階僅供同圖定位，無法換算背景依賴百分比。",fontsize=10,color=MUTED)
            fig.savefig(folder/(filename+".png"),dpi=144)
            plt.close(fig)
    save_csv(DEST/"cam_predictions.csv",details)


if __name__=="__main__":
    draw()
