"""Slide two mask-independent pixel perturbations over the three F examples."""
import csv
import cv2
import numpy as np
import torch
from torch.nn import functional as F

from spatial_cases import RUN, OUT, SEED, METHODS, NAMES, CONFIG, Interventions, local_backbone
from target_maps import support
from show_cases import CHOSEN, F_interp

STEP, SIDE, BATCH = 4, 16, 64
VARIANTS = ("blur", "gray")


def windows(device):
    # Pixel centres are 0.5, 1.5, ... . Sample at the centres of 4x4 tiles.
    centers = torch.arange(STEP/2, 256, STEP, device=device)
    d = (torch.arange(256, device=device) + 0.5 - centers[:, None]).abs()
    # Taper the outer two pixels on each side. Clip the window at the border.
    return ((SIDE/2 - d) / 2).clamp(0, 1)


def scan(net, image, device):
    rgb = image.astype(np.float32) / 255
    blurred = cv2.GaussianBlur(rgb, (0, 0), 5)
    images = np.stack([rgb, blurred, np.full_like(rgb, 128/255)])
    images = torch.tensor(images, device=device).permute(0,3,1,2)
    mean, std = [torch.tensor(CONFIG['input'][k], device=device)[None,:,None,None]
                 for k in ('mean','std')]
    x, *fills = (images - mean) / std
    w = windows(device)
    count = len(w)**2
    vectors = [net(x[None]).cpu()]
    for fill in fills:
        for ids in torch.arange(count, device=device).split(BATCH):
            alpha = w[ids//len(w),:,None] * w[ids%len(w),None,:]
            batch = torch.lerp(x, fill, alpha[:,None])
            vectors.append(net(batch.contiguous(memory_format=torch.channels_last)).cpu())
    return F.normalize(torch.cat(vectors).double(),dim=1)


def describe(grid, mask):
    # Interpolate signed scores before separating positive and negative values.
    heat = F_interp(grid)
    pos, neg = np.maximum(heat,0), np.maximum(-heat,0)
    total = pos.sum()
    assert np.isfinite(heat).all() and total>0
    return dict(fg_area_pct=100*mask.mean(), fg_positive_pct=100*pos[mask].sum()/total,
                fg_pos_mean=pos[mask].mean(), fg_neg_mean=neg[mask].mean(),
                bg_pos_mean=pos[~mask].mean(), bg_neg_mean=neg[~mask].mean(),
                bg_abs_mean=np.abs(heat[~mask]).mean())


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.allow_tf32 = False
    net = local_backbone("resnet50").to(device=device,memory_format=torch.channels_last)
    data = Interventions(RUN)
    heads = [torch.load(RUN/'heads/resnet50'/str(SEED)/(m+'.pt'), map_location='cpu',
                        weights_only=True) for m in METHODS]
    rows = []
    print('Inference',device,flush=True)
    for idx in CHOSEN:
        sample = data.rows[idx]
        y = sample['y']
        assert sample['split']=='test'
        image = data.batch('cross',np.array([idx]))[0]
        with np.load(OUT/f'one_vs_rest_{idx}.npz') as prev:
            mask = prev['mask']
            old = prev['heatmaps']
            reference = prev['logits'][:,0]
            assert np.array_equal(prev['methods'],METHODS) and int(prev['target'])==y
            assert np.array_equal(mask,np.unpackbits(data.masks[idx],axis=1))
        emb = scan(net, image, device)
        scores, maps = [], []
        for j,(m,ck) in enumerate(zip(METHODS,heads)):
            z = F.linear((emb-ck['mean'])/ck['std'],ck['head']['weight'].double(),
                         ck['head']['bias'].double())
            assert z.shape==(1+len(VARIANTS)*(256//STEP)**2,len(NAMES))
            np.testing.assert_allclose(z[0].numpy(),reference[j],atol=0.001,rtol=0.0001)
            assert z[0].argmax().item()==reference[j].argmax()
            s = support(z,y)
            h = (s[0]-s[1:]).reshape(len(VARIANTS),256//STEP,256//STEP).numpy()
            maps.append(h)
            scores.append(z.numpy())
            for v,g in zip(('feature',*VARIANTS),(old[j],*h)):
                row = dict(index=idx,target=NAMES[y],method=m,seed=SEED,variant=v,
                           prediction=NAMES[int(z[0].argmax())],target_pct=100*z[0].softmax(0)[y].item(),
                           **describe(g,mask))
                print(idx,m,v,'FG positive %.1f%% BG absolute %.4f' %
                      (row['fg_positive_pct'],row['bg_abs_mean']),flush=True)
                rows.append(row)
        np.savez_compressed(OUT/f'occlusion_{idx}.npz',image=image,mask=mask,methods=METHODS,
                            target=y,variants=VARIANTS,seed=SEED,step=STEP,side=SIDE,
                            heatmaps=np.stack(maps),logits=np.stack(scores),feature=old)
    with (OUT/'occlusion.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
