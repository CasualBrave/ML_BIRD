"""Reproducible, outcome-stratified examples for the F one-vs-rest maps."""
import csv
from pathlib import Path

import numpy as np
import torch
from matplotlib import patheffects

from spatial_cases import (RUN, OUT, METHODS, SEED, NAMES, CONFIG, Interventions,
                           local_backbone, read_json)
from target_maps import measure, VIEWS
from show_cases import (BG, TEXT, FAINT, MINT, COOL, WARM, CM, F_interp, panel,
                        plt, rule, write)

EXPORT = Path(__file__).resolve().parent/'output'/'F_多類別熱圖'/'代表案例'
DEST = OUT/'representative_f'
LABELS = ['換景後只有 GroupDRO 答對', '換景後兩者都答對',
          '換景後兩者都答錯', '換景後只有 ERM 答對']


def select(data, pred):
    with np.load(OUT.parent/'blur'/'resnet50_test.npz') as scores:
        for k in ['indices','truth','methods','seeds']:
            np.testing.assert_array_equal(pred[k],scores[k])
        runs = np.stack([np.flatnonzero(pred['methods']==m) for m in METHODS])
        assert runs.shape==(2,3) and np.array_equal(*pred['seeds'][runs])
        raw = scores['bg_0_raw'][runs].astype(float)
    idx = pred['indices']
    y = pred['truth']
    def correct(view):
        return pred['predictions'][runs,list(pred['views']).index(view)] == y
    e,g = correct('cross')
    area = np.array([np.unpackbits(data.masks[i]).mean() for i in idx])
    eligible = (correct('same').all((0,1)) & correct('gray').all((0,1))
                & (area>.08) & (area<.50))
    a,b = raw.mean(1)
    features = np.stack([a,b,b-a])
    print('Mean response',a.mean(),b.mean(),'lower fraction',(b<a).mean())
    for n,group in enumerate([~e & g, e & g, ~e & ~g, e & ~g],1):
        stable = group.all(0)
        pool = np.flatnonzero(stable & eligible)
        # Match typical responses in the stable group before filtering by area or controls.
        ref = features[:,stable]
        center = np.median(ref,axis=1)
        distance = (np.abs(features[:,pool]-center[:,None])/ref.std(1)[:,None]).sum(0)
        j = pool[np.argmin(distance)]
        print(n, LABELS[n-1],idx[j],NAMES[y[j]],group.sum(),stable.sum(),len(pool))
        yield j, dict(case=f'F{n+3}',index=idx[j],target=NAMES[y[j]],group=LABELS[n-1],
                      paired_count=group.sum(),total=group.size,stable_count=stable.sum(),
                      eligible_count=len(pool),mask_fraction=area[j],median_erm=center[0],
                      median_groupdro=center[1],median_difference=center[2],distance=distance.min(),
                      erm_response=a[j],groupdro_response=b[j])


def draw(row, images, mask, info, heat, authors):
    fig = plt.figure(figsize=(19.2,10.8),dpi=100,facecolor=BG)
    write(fig,68,46,f"ML_BIRD     /     ResNet-50     /     {row['case']}",23,MINT,True)
    write(fig,1852,46,f"測試照  {row['index']}     /     熱圖種子  {SEED}",21,FAINT,align='right')
    write(fig,68,122,row['target']+'  ｜  '+row['group'],45,TEXT,True)
    write(fig,1852,122,'同一隻鳥，兩張實拍背景',27,FAINT,True,'right')
    rule(fig,68,175,1784)
    for y,label,img in [(239,'同種背景  ·  兩者答對',images[3]),
                        (632,'異種背景  ·  右側熱圖',images[0])]:
        write(fig,231,y-32,label,24,TEXT,True,'center')
        ax=panel(fig,68,y,326,326)
        ax.set_axis_off()
        ax.imshow(img)
    rule(fig,439,212,1,744)
    scale = np.abs(heat).max()
    for j,x in enumerate([490,1190]):
        r=info[j][0]
        ok=r['prediction']==row['target']
        write(fig,x,227,METHODS[j],32,TEXT,True)
        write(fig,x+656,227,('答對　' if ok else '誤判　')+r['prediction'],29,
              MINT if ok else '#ffab95',True,'right')
        ax=panel(fig,x,268,656,656)
        ax.set_axis_off()
        ax.imshow(images[0],interpolation='bilinear')
        value=np.arcsinh(9*F_interp(heat[j])/scale)/np.arcsinh(9)
        ax.imshow(CM((value+1)/2)[:,:,:3],interpolation='bilinear',
                  alpha=.43+.45*np.minimum(1,abs(value)*2.1))
        lines=ax.contour(mask.astype(float),[.5],colors=['#f6ffff'],linewidths=1.15)
        lines.set_path_effects([patheffects.Stroke(linewidth=2.3,foreground='#051225'),
                                patheffects.Normal()])
        write(fig,x,965,'正確鳥種機率  ·  換景前 → 後',23,FAINT)
        write(fig,x+656,965,f"{info[j][3]['target_pct']:.1f}% → {r['target_pct']:.1f}%",
              30,TEXT,True,'right')
    write(fig,68,999,'降低支持',20,COOL,True)
    ax=panel(fig,161,990,140,18)
    ax.imshow(np.linspace(0,1,512)[None,:],aspect='auto',cmap=CM)
    ax.set_axis_off()
    write(fig,313,999,'提高支持',20,WARM,True)
    write(fig,68,1048,'iNaturalist    /    鳥身、同種背景、異種背景     '+authors+
          '     /     CC BY-NC 4.0     /     合成與熱圖疊加',17,FAINT)
    fig.savefig(EXPORT/'figures'/(row['case']+'.png'),dpi=100,facecolor=BG)
    plt.close(fig)


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    data=Interventions(RUN)
    donors=read_json(RUN/'background_donors.json')
    with np.load(RUN/'results/resnet50_predictions.npz') as archive:
        p=dict(archive)
    net=torch.nn.Sequential(*list(local_backbone('resnet50').children())[:-2]).eval()
    mean,std=[torch.tensor(CONFIG['input'][k])[None,:,None,None] for k in ('mean','std')]
    ckpts=[torch.load(RUN/'heads/resnet50'/str(SEED)/(m+'.pt'),map_location='cpu',
                      weights_only=True) for m in METHODS]
    (EXPORT/'figures').mkdir(parents=True,exist_ok=True)
    DEST.mkdir(parents=True,exist_ok=True)
    rows=[]
    for pos,row in select(data,p):
        idx=row['index']
        sample=data.rows[idx]
        y=sample['y']
        assert sample['split']=='test' and p['truth'][pos]==y
        mask=np.unpackbits(data.masks[idx],axis=1).astype(bool)
        images=np.stack([data.batch(v,np.array([idx]))[0] if v!='background'
                         else data.real[sample['cross']] for v in VIEWS])
        for view in ('same','cross'):
            assert np.array_equal(images[VIEWS.index(view)],
                                  np.where(mask[:,:,None],images[1],data.real[sample[view]]))
        x=torch.tensor(images).permute(0,3,1,2).float()/255
        a=net((x-mean)/std).double()
        info,heat,logits=zip(*(measure(a,h,y) for h in ckpts))
        for m,results in zip(METHODS,info):
            k=list(zip(p['seeds'],p['methods'])).index((SEED,m))
            for result in results:
                v=result['view']
                if v=='background':
                    continue
                label=p['predictions'][k,list(p['views']).index(v),pos]
                assert NAMES[label]==result['prediction']
                row[f'{m}_{v}']=result['prediction']
                row[f'{m}_{v}_pct']=result['target_pct']
        np.savez_compressed(DEST/f"F_{idx}.npz",target=y,mask=mask,methods=METHODS,
                            seed=SEED,views=VIEWS,heatmaps=np.stack(heat),logits=np.stack(logits))
        sources=[sample,donors[sample['same']],donors[sample['cross']]]
        assert all('/by-nc/4.0/' in s['license'] for s in sources)
        row['donor']=NAMES[sample['cross_y']]
        for name,source in zip(['bird','same','cross'],sources):
            row[name+'_source']=source['observation_url']
            row[name+'_author']=source['author']
        draw(row,images,mask,info,heat,'   /   '.join(s['author'] for s in sources))
        rows.append(row)
    with (DEST/'selection.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
