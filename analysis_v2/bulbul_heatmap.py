"""Reproduce the T2 bulbul on the exact pond tile with the F ablation method."""
import csv
import numpy as np
import torch
from spatial_cases import RUN, METHODS, SEED, NAMES, CONFIG, Interventions, local_backbone, read_json
from target_maps import measure
from blue_slides import draw
from show_cases import F_interp
from zero_error_examples import BASE, DESTINATION

IDX, BANK = 21314, 1041


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    d=Interventions(RUN)
    sample=d.rows[IDX]
    donor=read_json(RUN/'background_donors.json')[BANK]
    mask=np.unpackbits(d.masks[IDX],axis=1).astype(bool)
    water=d.real[BANK]
    # T2 used a shared pond, not the assigned cross tile for this bird.
    img=np.where(mask[...,None],d.images[IDX],water)
    images=np.stack([img,d.batch('gray',[IDX])[0],water,d.batch('same',[IDX])[0]])
    net=torch.nn.Sequential(*list(local_backbone('resnet50').children())[:-2]).eval()
    mean,std=[torch.tensor(CONFIG['input'][k])[None,:,None,None] for k in ('mean','std')]
    x=torch.tensor(images).permute(0,3,1,2).float()/255
    a=net((x-mean)/std).double()
    y=sample['y']
    with np.load(BASE/'AI_熱圖交接'/'swap.npz') as f:
        bird=list(f['ids']).index(IDX)
        slot=list(f['bank_ids']).index(BANK)
        assert f['targets'][bird]==y and f['methods'].tolist()==list(METHODS)
        reference=f['logits'][bird,:,:,slot]
        seeds=f['seeds']
    DESTINATION.mkdir(parents=True,exist_ok=True)
    rows=[]
    maps=[]
    logits=[]
    for n,seed in enumerate(seeds):
        heads=[torch.load(RUN/'heads/resnet50'/str(seed)/(m+'.pt'),map_location='cpu',
                          weights_only=True) for m in METHODS]
        info,h,z=zip(*(measure(a,head,y) for head in heads))
        h=np.stack(h)
        z=np.stack(z)
        np.testing.assert_allclose(z[:,0],reference[:,n],atol=1e-3,rtol=1e-4)
        np.testing.assert_array_equal(z[:,0].argmax(1),reference[:,n].argmax(1))
        maps.append(h)
        logits.append(z)
        full=np.stack([F_interp(v) for v in h])
        bg=full[:,~mask]
        blue=np.maximum(-bg,0).mean(1)
        warm=np.maximum(bg,0).mean(1)
        fg=np.maximum(full[:,mask],0).mean(1)
        drop=100*(1-blue[1]/blue[0])
        pred=[v[0]['prediction'] for v in info]
        print(seed,pred,'blue',blue,'drop',drop,'all',blue+warm,'warm FG',fg)
        for i,m in enumerate(METHODS):
            rows.append(dict(index=IDX,bank_id=BANK,seed=seed,method=m,target=NAMES[y],
                             prediction=pred[i],target_pct=info[i][0]['target_pct'],
                             blue=blue[i],warm=warm[i],absolute=blue[i]+warm[i],
                             fg_positive=fg[i],bird=sample['observation_url'],
                             background=donor['observation_url']))
        assert all('/by-nc/4.0/' in r['license'] for r in (sample,donor))
        credit=f"iNaturalist   /   {sample['author']} (CC BY-NC 4.0)   +   {donor['author']} (CC BY-NC 4.0)   /   合成與熱圖"
        filename='T3.png' if seed==SEED else f'T3_{seed}.png'
        draw('T3',NAMES[y],img,mask,h,pred,credit,drop,output=DESTINATION/filename,seed=seed)
    with (DESTINATION/'T3.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(DESTINATION/'T3.npz',index=IDX,bank_id=BANK,methods=METHODS,
                        target=y,seeds=seeds,mask=mask,heatmaps=np.stack(maps),logits=np.stack(logits),
                        views=['water','gray','background','same'])


if __name__=='__main__':
    main()
