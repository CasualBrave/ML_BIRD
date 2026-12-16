"""Short F slides. Use saved or recomputed maps with one scale per image pair."""
import csv
from pathlib import Path
import numpy as np
import torch
from matplotlib import patheffects
from spatial_cases import (RUN, OUT, METHODS, SEED, NAMES, CONFIG, Interventions,
                           local_backbone, read_json)
from find_blue_cases import split, DEST
from target_maps import measure, VIEWS
from show_cases import BG, TEXT, FAINT, MINT, COOL, WARM, CM, F_interp, panel, plt, rule, write

EXPORT=Path(__file__).resolve().parent/'output'/'F_多類別熱圖'/'簡報精選'
PICKS=[41617,42838,176,27597,33660]
PRIOR=[5544,41778,7396,46163]


def shortlist(d,raw,ok):
    j=d['pos']
    blue,warm,fg,strict=d['scores'].transpose(3,2,1,0)
    total=blue+warm
    # For each seed compare absolute AND foreground-relative spatial effects.
    stable=((blue[1]<blue[0]) & (warm[1]<warm[0]) & (raw[1,:,j]<raw[0,:,j]).T
            & (blue[1]*fg[0]<blue[0]*fg[1]) & (total[1]*fg[0]<total[0]*fg[1])
            & ok('same')[:,:,j].all(0) & ok('cross')[1][:,j])
    return (d['checked'] & stable.all(0) & (blue[1,0]<.6*blue[0,0])
            & (total[1,0]<.7*total[0,0]) & (strict[1,0]<strict[0,0]))


def draw(tag, name, img, mask, heat, pred, credit, drop, output=None, seed=None, summary=None):
    fig=plt.figure(figsize=(19.2,10.8),dpi=100,facecolor=BG)
    write(fig,62,92,name,56,TEXT,True)
    if drop is not None:
        change='減少' if drop>=0 else '增加'
        write(fig,1848,92,f'背景負向熱度{change} {abs(drop):.1f}%',37,COOL,True,'right')
    rule(fig,62,156,1796)
    max_h=np.abs(heat).max()
    for col,x in enumerate([62,672,1282]):
        write(fig,x,222,'換景照' if not col else METHODS[col-1],34,TEXT,True)
        ax=panel(fig,x,273,576,576)
        ax.set_axis_off()
        ax.imshow(img,interpolation='bilinear')
        if not col:
            continue
        answer=pred[col-1]
        write(fig,x+566,222,answer,32,MINT if answer==name else '#ffab95',True,'right')
        value=np.arcsinh(9*F_interp(heat[col-1])/max_h)/np.arcsinh(9)
        ax.imshow(CM((value+1)/2)[:,:,:3],interpolation='bilinear',
                  alpha=.43+.45*np.minimum(1,abs(value)*2.1))
        lines=ax.contour(mask.astype(float),[.5],colors=['#f6ffff'],linewidths=1.15)
        lines.set_path_effects([patheffects.Stroke(linewidth=2.3,foreground='#051225'),
                                patheffects.Normal()])
    write(fig,62,936,'降低支持',29,COOL,True)
    ax=panel(fig,211,924,413,24)
    ax.imshow(np.linspace(0,1,512)[None,:],aspect='auto',cmap=CM)
    ax.set_axis_off()
    write(fig,656,936,'提高支持',29,WARM,True)
    write(fig,1858,936,summary or '白線為鳥身輪廓',28 if summary else 25,FAINT,align='right')
    rule(fig,62,1001,1796)
    write(fig,62,1041,credit,18,FAINT)
    footer='ResNet-50    /    '+tag
    if seed is not None:
        footer+=f'    /    種子 {seed}'
    write(fig,1858,1041,footer,19,FAINT,align='right')
    fig.savefig(output or EXPORT/'figures'/(tag+'.png'),dpi=100,facecolor=BG)
    plt.close(fig)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    (EXPORT/'figures').mkdir(parents=True,exist_ok=True)
    data=Interventions(RUN)
    donors=read_json(RUN/'background_donors.json')
    ids,y,seeds,raw,ok,labels=split()
    with np.load(DEST/'screen.npz') as cache:
        d=dict(cache)
    assert np.array_equal(d['ids'],ids[d['pos']]) and np.array_equal(d['seeds'],seeds)
    pool=d['ids'][shortlist(d,raw,ok)]
    print('Shortlist:',pool)
    net=torch.nn.Sequential(*list(local_backbone('resnet50').children())[:-2]).eval()
    mean,std=[torch.tensor(CONFIG['input'][k])[None,:,None,None] for k in ('mean','std')]
    ckpts=[torch.load(RUN/'heads/resnet50'/str(SEED)/(m+'.pt'),map_location='cpu',
                      weights_only=True) for m in METHODS]
    rows=[]
    for n,idx in enumerate(PICKS+PRIOR):
        new=idx in PICKS
        tag='S'+str(n+1) if new else 'F'+str(4+PRIOR.index(idx))
        sample=data.rows[idx]
        donor=donors[sample['cross']]
        pos=np.flatnonzero(ids==idx).item()
        mask=np.unpackbits(data.masks[idx],axis=1).astype(bool)
        images=np.stack([data.batch(v,np.array([idx]))[0] if v!='background'
                         else data.real[sample['cross']] for v in VIEWS])
        assert np.array_equal(images[0],np.where(mask[:,:,None],images[1],images[2]))
        x=torch.tensor(images).permute(0,3,1,2).float()/255
        a=net((x-mean)/std).double()
        info,heat,z=zip(*(measure(a,h,int(y[pos])) for h in ckpts))
        heat=np.stack(heat)
        pred=[r[0]['prediction'] for r in info]
        assert pred==[NAMES[i] for i in labels('cross')[:,0,pos]]
        full=np.stack([F_interp(h) for h in heat])
        bg=full[:,~mask]
        blue=np.maximum(-bg,0).mean(1)
        warm=np.maximum(bg,0).mean(1)
        fg=np.maximum(full[:,mask],0).mean(1)
        drop=100*(1-blue[1]/blue[0])
        if new:
            assert idx in pool
            k=np.flatnonzero(d['ids']==idx).item()
            np.testing.assert_allclose(d['heatmaps'][k,0],heat,atol=1e-4)
            assert drop>40 and warm[1]<warm[0] and (blue+warm)[1]<(blue+warm)[0]*.7
        else:
            with np.load(OUT/'representative_f'/f'F_{idx}.npz') as prev:
                np.testing.assert_allclose(heat,prev['heatmaps'],atol=1e-7)
        def credit(r):
            lic={'by-nc':'CC BY-NC 4.0','by':'CC BY 4.0'}[r['license'].split('/')[-3]]
            return r['author']+' ('+lic+')'
        source='iNaturalist   /   '+credit(sample)+'   +   '+credit(donor)+'   /   合成與熱圖'
        draw(tag,NAMES[y[pos]],images[0],mask,heat,pred,source,drop if new else None)
        print(tag,idx,NAMES[y[pos]],pred,round(drop,1),[round(v,3) for v in blue],source,
              sample['observation_url'],donor['observation_url'])
        for i,m in enumerate(METHODS):
            rows.append(dict(tag=tag,index=idx,target=NAMES[y[pos]],method=m,seed=SEED,
                             prediction=pred[i],blue=blue[i],warm=warm[i],absolute=blue[i]+warm[i],
                             fg_positive=fg[i],response_3seed=raw[i,:,pos].mean(),
                             target_pct=info[i][0]['target_pct'],bird=sample['observation_url'],
                             background=donor['observation_url']))
    with (EXPORT/'scores.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
