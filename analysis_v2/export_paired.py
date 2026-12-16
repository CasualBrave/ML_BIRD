"""Add the same-pond illustration and its reproducible numeric evidence to the handoff."""
import csv
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import torch
from paired_blue import MORE, ROOTS, get_models
from spatial_cases import RUN, NAMES, METHODS, Interventions, read_json
from target_maps import measure
from blue_slides import draw
from show_cases import BG, TEXT, FAINT, MINT, F_interp, panel, plt, rule, write
from inputs import Photos, image_pixels, tile_pixels

PACK=Path(__file__).resolve().parent/'output'/'AI_熱圖交接'
PICS=PACK/'figures'
IDS=[12076,44128]
BANK=856


def save_csv(name,rows):
    with (PACK/name).open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def compare(images,targets,empty,z):
    fig=plt.figure(figsize=(19.2,10.8),dpi=100,facecolor=BG)
    write(fig,70,83,'同一片背景，答案跟著鳥變嗎？',48,TEXT,True)
    write(fig,1850,83,'ResNet-50   /   背景 856',26,MINT,True,'right')
    rule(fig,70,150,1780)
    for col,x in enumerate([302,837,1372]):
        write(fig,x+230,212,'只有背景' if not col else NAMES[targets[col-1]],33,TEXT,True,'center')
        ax=panel(fig,x,258,460,460)
        ax.set_axis_off()
        ax.imshow(images[col])
        for m,y in enumerate([783,866]):
            if not col:
                write(fig,70,y,METHODS[m],32,TEXT,True)
            pred=(empty[m,0] if not col else z[col-1,m,0]).argmax()
            clr=FAINT if not col else (MINT if pred==targets[col-1] else '#ffab95')
            write(fig,x+230,y,NAMES[pred],34,clr,True,'center')
    rule(fig,70,938,1780)
    write(fig,70,988,'沒有鳥時，分類器仍須從 20 個鳥種中選一個',23,FAINT)
    write(fig,1850,988,'T6    /    種子 20261201',22,FAINT,align='right')
    write(fig,70,1048,'iNaturalist   /   Hong、Jeff Giddins、itazura   /   CC BY-NC 4.0   /   遮罩合成',18,FAINT)
    fig.savefig(PICS/'T6.png',dpi=100,facecolor=BG)
    plt.close(fig)


@torch.inference_mode()
def build():
    torch.set_num_threads(4)
    d=Interventions(RUN)
    donors=read_json(RUN/'background_donors.json')
    donor=donors[BANK]
    photos=Photos()
    np.testing.assert_array_equal(tile_pixels(photos.rgb(donor),donor),d.real[BANK])
    with np.load(ROOTS[0]/'scores.npz') as f:
        empty=f['empty']
        active=f['bg_ids']
        seeds=f['seeds']
    q=list(active).index(BANK)
    heads,encode=get_models(seeds)
    rows=[]
    frames=[d.real[BANK]]
    export={k:[] for k in ('targets','features','image','mask','maps','cell_logits','swaps','controls')}
    inventory=[r for r in read_csv(PACK/'inventory.csv') if r['tag'] not in ('T4','T5','T6')]
    sources=[r for r in read_csv(PACK/'sources.csv') if not r['tags'].startswith(('T4|','T5|'))]
    for ordinal,idx in enumerate(IDS,4):
        tag=f'T{ordinal}'
        sample=d.rows[idx]
        y=sample['y']
        mask=np.unpackbits(d.masks[idx],axis=1).astype(bool)
        img=np.where(mask[...,None],d.images[idx],d.real[BANK])
        frames.append(img)
        images=np.stack([img,d.batch('gray',[idx])[0],d.real[BANK],d.batch('same',[idx])[0]])
        a=encode(images)
        with np.load(MORE/f'{idx}.npz') as f:
            np.testing.assert_array_equal(active,f['bg_ids'])
            np.testing.assert_array_equal(seeds,f['seeds'])
            swaps=f['logits']
            controls=f['controls']
        errors=(swaps.argmax(-1)!=y).sum(-1)
        assert not errors[1].any() and (swaps[0,:,q].argmax(-1)!=y).all()
        assert (empty[1,:,q].argmax(-1)!=y).all()
        assert (controls[:,:,[0,-1]].argmax(-1)==y).all()
        maps=[]
        logits=[]
        for s,seed in enumerate(seeds):
            info,h,z=zip(*(measure(a,head,y) for head in heads[2*s:2*s+2]))
            h=np.stack(h)
            z=np.stack(z)
            reference=np.stack([swaps[:,s,q],controls[:,s,-1],empty[:,s,q],controls[:,s,0]],axis=1)
            np.testing.assert_allclose(z[:,:4],reference,atol=.001,rtol=.0001)
            np.testing.assert_array_equal(z[:,:4].argmax(-1),reference.argmax(-1))
            maps.append(h)
            logits.append(z[:,[0,*range(4,68)]])
            heat=np.stack([F_interp(grid) for grid in h])
            blue=np.maximum(-heat[:,~mask],0).mean(1)
            warm=np.maximum(heat[:,~mask],0).mean(1)
            fg=np.maximum(heat[:,mask],0).mean(1)
            drop=100*(1-blue[1]/blue[0])
            assert drop>30 and (blue+warm)[1]<(blue+warm)[0]
            if ordinal==4:
                assert ((blue+warm)/fg)[1]<((blue+warm)/fg)[0]
            pred=[r[0]['prediction'] for r in info]
            for k,m in enumerate(METHODS):
                rows.append(dict(tag=tag,index=idx,bank_id=BANK,target=NAMES[y],method=m,seed=seed,
                                 before=info[k][3]['prediction'],after=pred[k],without=info[k][2]['prediction'],
                                 before_pct=info[k][3]['target_pct'],after_pct=info[k][0]['target_pct'],
                                 errors=errors[k,s],backgrounds=len(active),blue=blue[k],warm=warm[k],
                                 absolute=blue[k]+warm[k],fg_positive=fg[k],blue_drop_pct=drop))
            if s==0:
                credit=f"iNaturalist   /   {sample['author']} + {donor['author']}   /   CC BY-NC 4.0   /   遮罩合成與熱圖"
                footer=f"350 張背景 × 3 個種子     誤判 {int(errors[0].sum())} 次 → 0 次"
                draw(tag,NAMES[y],img,mask,h,pred,credit,drop,output=PICS/(tag+'.png'),seed=seed,summary=footer)
        for key,v in zip(export,[y,a[0].float().numpy(),img,mask,maps,logits,swaps,controls]):
            export[key].append(v)
        for role,r in [('bird',sample),('same',donors[sample['same']]),('selected_background',donor)]:
            original=photos.rgb(r)
            if role=='bird':
                np.testing.assert_array_equal(image_pixels(original),d.images[idx])
            else:
                np.testing.assert_array_equal(tile_pixels(original,r),d.real[r['bank_id']])
            sources.append(dict(tags=tag+'|T6',index=idx,role=role,bank_id=r.get('bank_id',''),
                          bird_name=NAMES[r['y']],species=r['species'],taxon=r['taxon'],obs=r['obs'],
                          photo=r['photo'],gbif=r['gbif'],author=r['author'],observation_url=r['observation_url'],
                          photo_url=r['url'],license=r['license'],cache_file=photos.path(r).relative_to(RUN.parent).as_posix(),
                          sqlite_relative=r['image_folder']+'/'+r['shard'],sqlite_key='obs='+str(r['obs']),
                          mask_shard_hint=r['mask_folder']+'/'+r['shard'],crop_ltrb=json.dumps(r.get('crop',[])),
                          width=r['width'],height=r['height'],sha256=r['sha256'],pixels_verified=True))
    photos.close()
    arrays={k:np.stack(v) for k,v in export.items()}
    compare(frames,arrays['targets'],empty[:,:,q],arrays['swaps'][:,:,:,q])
    for tag,idx in zip(['T4','T5','T6','T6'],IDS+IDS):
        path=PICS/(tag+'.png')
        inventory.append(dict(tag=tag,index=idx,bird=NAMES[d.rows[idx]['y']],method='swap' if tag=='T6' else 'F',
                     inputs='bank 856',project_path=path.relative_to(PACK.parents[2]).as_posix(),
                     package_path=path.relative_to(PACK).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    save_csv('inventory.csv',inventory)
    save_csv('sources.csv',sources)
    save_csv('paired_scores.csv',rows)
    np.savez_compressed(PACK/'paired.npz',**arrays,ids=IDS,methods=METHODS,seeds=seeds,bank_ids=active,
          bank=BANK,empty=empty[:,:,q],background_rgb=d.real[BANK],names=NAMES,
          mean=np.stack([h['mean'].numpy() for h in heads]),std=np.stack([h['std'].numpy() for h in heads]),
          weight=np.stack([h['head']['weight'].numpy() for h in heads]),bias=np.stack([h['head']['bias'].numpy() for h in heads]))
    shutil.copyfile(MORE/'pairs.csv',PACK/'paired_candidates.csv')
    print('Exported T4, T5, T6')


if __name__=='__main__':
    build()
