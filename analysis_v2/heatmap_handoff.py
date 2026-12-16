"""Export a portable F-series evidence bundle using existing local data only."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch

from spatial_cases import RUN, OUT, SEED, METHODS, NAMES, CONFIG, Interventions, local_backbone, read_json
from target_maps import measure, VIEWS
from show_cases import BG, TEXT, FAINT, MINT, COOL, F_interp, panel, plt, rule, write
from all_backgrounds import DEST as STRESS, active_test
from inputs import Photos, image_pixels, tile_pixels

ROOT=Path(__file__).resolve().parent
PACK=ROOT/'output'/'AI_熱圖交接'
FOLDER=ROOT/'output'/'F_多類別熱圖'
PICS=PACK/'figures'
FIDS=[176,43618,19481,5544,41778,7396,46163]
SIDS=[41617,42838,176,27597,33660]
CIDS=[76,71,17,94]
TARGETS=[42838,21314]
BANK=1041


def table(name, rows):
    with (PACK/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def capture_sources(d,donors,aliases):
    photos=Photos()
    sources=[]
    for i,tags in aliases.items():
        row=d.rows[i]
        parts=[('bird',row),('same',donors[row['same']]),('cross',donors[row['cross']])]
        if i in TARGETS:
            parts.append(('T1_background',donors[BANK]))
        for role,r in parts:
            path=photos.path(r)
            img=photos.rgb(r)  # SHA-256 checked by Photos.rgb; no network
            assert r['split']=='test'
            if role=='bird':
                np.testing.assert_array_equal(image_pixels(img),d.images[i])
            else:
                np.testing.assert_array_equal(tile_pixels(img,r),d.real[r['bank_id']])
            sources.append(dict(tags='|'.join(tags),index=i,role=role,bank_id=r.get('bank_id',''),
                                bird_name=NAMES[r['y']],species=r['species'],taxon=r['taxon'],
                                obs=r['obs'],photo=r['photo'],gbif=r['gbif'],author=r['author'],
                                observation_url=r['observation_url'],photo_url=r['url'],license=r['license'],
                                cache_file=path.relative_to(RUN.parent).as_posix(),sqlite_relative=r['image_folder']+'/'+r['shard'],
                                sqlite_key='obs='+str(r['obs']),mask_shard_hint=r['mask_folder']+'/'+r['shard'],
                                crop_ltrb=json.dumps(r.get('crop',[])),width=r['width'],height=r['height'],
                                sha256=r['sha256'],pixels_verified=True))
    photos.close()
    table('sources.csv',sources)


def inventory():
    listing=[]
    def register(label,i,kind,origin,views,copy=False):
        assert origin.is_file(),origin
        dest=''
        if copy:
            dest='figures/'+label+'.png'
            shutil.copyfile(origin,PACK/dest)
        listing.append(dict(tag=label,index=i,bird=NAMES[data.rows[i]['y']],method=kind,inputs=views,
                            project_path=origin.relative_to(ROOT.parent).as_posix(),package_path=dest,
                            sha256=hashlib.sha256(origin.read_bytes()).hexdigest()))
    for j,i in enumerate(SIDS,1):
        register('S'+str(j),i,'F',FOLDER/'簡報精選'/'figures'/f'S{j}.png','cross',True)
    for j,i in enumerate(FIDS,1):
        path=FOLDER if j<=3 else FOLDER/'代表案例'
        register('F'+str(j),i,'F',path/'figures'/f'F{j}.png','cross' if j<=3 else 'same + cross',True)
        if j>3:
            register(f'F{j}_short',i,'F',FOLDER/'簡報精選'/'figures'/f'F{j}.png','cross',True)
        else:
            register(f'E{j}',i,'pair margin',next((ROOT/'output'/'E_成功案例熱圖').glob(f'E{j}_*.png')),'cross')
            for src in sorted((ROOT/'output'/'G_局部遮擋'/'figures').glob(f'G{j}*.png')):
                register(src.stem,i,'pixel occlusion',src,'cross')
    for j,i in enumerate(CIDS,1):
        register(f'C{j}',i,'Grad-CAM',next((ROOT/'output'/'C_熱圖案例').glob(f'C{j}_*.png')),'same + cross')
    aliases={}
    for item in listing:
        aliases.setdefault(item['index'],[]).append(item['tag'])
    aliases[42838].append('T1')
    aliases[21314]=['T1 (uses bank 1041, not assigned cross)']
    for idx in TARGETS:
        listing.append(dict(tag='T1',index=idx,bird=NAMES[data.rows[idx]['y']],method='swap',
                            inputs='bank 1041',project_path=(PICS/'T1.png').relative_to(ROOT.parent).as_posix(),
                            package_path='figures/T1.png',sha256=hashlib.sha256((PICS/'T1.png').read_bytes()).hexdigest()))
    table('inventory.csv',listing)
    return aliases


@torch.inference_mode()
def features(d):
    heads=[torch.load(RUN/'heads/resnet50'/str(SEED)/(m+'.pt'),map_location='cpu',
                      weights_only=True) for m in METHODS]
    ids=list(dict.fromkeys(SIDS+FIDS))
    net=torch.nn.Sequential(*list(local_backbone('resnet50').children())[:-2]).eval()
    mean,std=[torch.tensor(CONFIG['input'][k])[None,:,None,None] for k in ('mean','std')]
    scores=[]
    cells=[]
    tensors={k:[] for k in ('target','features','mask','heatmap','logits','input_rgb','bank_id')}
    for i in ids:
        row=d.rows[i]
        y=row['y']
        mask=np.unpackbits(d.masks[i],axis=1).astype(bool)
        images=np.stack([d.batch(v,np.array([i]))[0] if v!='background'
                         else d.real[row['cross']] for v in VIEWS])
        np.testing.assert_array_equal(np.where(mask[:,:,None],d.images[i],d.real[row['cross']]),images[0])
        x=torch.tensor(images).permute(0,3,1,2).float()/255
        a=net((x-mean)/std)
        info,h,z=zip(*(measure(a.double(),head,y) for head in heads))
        z=np.stack(z)[:,[0,*range(4,68)]]
        for key,val in zip(tensors,[y,a[0].numpy(),mask,np.stack(h),z,images[0],row['cross']]):
            tensors[key].append(val)
        if i in FIDS:
            path=OUT/f'one_vs_rest_{i}.npz' if i in FIDS[:3] else OUT/'representative_f'/f'F_{i}.npz'
            with np.load(path) as ref:
                np.testing.assert_allclose(ref['heatmaps'],h,atol=1e-7)
        for k,m in enumerate(METHODS):
            t=info[k][0]
            heat=F_interp(h[k])
            bg=heat[~mask]
            scores.append(dict(index=i,target=NAMES[y],method=m,prediction=t['prediction'],
                         target_pct=t['target_pct'],blue=np.maximum(-bg,0).mean(),
                         warm=np.maximum(bg,0).mean(),absolute=np.abs(bg).mean(),
                         foreground_positive=np.maximum(heat[mask],0).mean()))
            for q,value in enumerate(h[k].flat):
                r,c=divmod(q,8)
                cells.append(dict(index=i,method=m,row1=r+1,col1=c+1,
                                  mask_fraction=mask[32*r:32*r+32,32*c:32*c+32].mean(),
                                  heat=value,original_pct=t['target_pct'],
                                  disabled_pct=100*torch.tensor(z[k,q+1]).softmax(0)[y].item(),
                                  disabled_prediction=NAMES[z[k,q+1].argmax()]))
    table('scores.csv',scores)
    table('cells.csv',cells)
    np.savez_compressed(PACK/'features.npz',**{k:np.stack(v) for k,v in tensors.items()},
                        ids=ids,names=NAMES,methods=METHODS,seed=SEED,
                        mean=np.stack([h['mean'].numpy() for h in heads]),
                        std=np.stack([h['std'].numpy() for h in heads]),
                        weight=np.stack([h['head']['weight'].numpy() for h in heads]),
                        bias=np.stack([h['head']['bias'].numpy() for h in heads]))


def stress(d,donors):
    active=active_test(d)
    slot=list(active).index(BANK)
    all_z,all_c=[],[]
    for i,root in zip(TARGETS,[STRESS,STRESS/'extra']):
        with np.load(root/'scores.npz') as f:
            np.testing.assert_array_equal(active,f['bg_ids'])
            j=list(f['ids']).index(i)
            all_z.append(f['logits'][j])
            all_c.append(f['controls'][j])
            empty=f['empty']
            seeds=f['seeds']
            views=f['views']
    targets=np.array([d.rows[i]['y'] for i in TARGETS])
    z=np.stack(all_z)
    c=np.stack(all_c)
    assert (z[:,1].argmax(-1)==targets[:,None,None]).all()
    assert (z[:,0,:,slot].argmax(-1)!=targets[:,None]).all()
    assert (c[:,:,:,-1].argmax(-1)==targets[:,None,None]).all()
    assert not np.isin(empty[1,:,slot].argmax(-1),targets).any()
    np.savez_compressed(PACK/'swap.npz',ids=TARGETS,targets=targets,logits=z,bank_ids=active,
                        empty=empty,controls=c,views=views,seeds=seeds,methods=METHODS,names=NAMES)
    table('backgrounds.csv',[dict(bank_id=i,obs=donors[i]['obs'],photo=donors[i]['photo'],
          url=donors[i]['observation_url'],author=donors[i]['author'],license=donors[i]['license'],
          crop=json.dumps(donors[i]['crop']),shard=donors[i]['shard']) for i in active])
    fig=plt.figure(figsize=(19.2,10.8),dpi=100,facecolor=BG)
    write(fig,70,91,'同一片水面，換鳥會改答案嗎？',49,TEXT,True)
    write(fig,1850,91,'ResNet-50    /    背景 1041',25,MINT,True,'right')
    rule(fig,70,152,1780)
    for k,x in enumerate([300,835,1370]):
        img=d.real[BANK]
        if k:
            idx=TARGETS[k-1]
            mask=np.unpackbits(d.masks[idx],axis=1).astype(bool)
            img=np.where(mask[...,None],d.images[idx],img)
        write(fig,x+230,215,'只有背景' if not k else NAMES[targets[k-1]],32,TEXT,True,'center')
        ax=panel(fig,x,265,460,460)
        ax.imshow(img)
        ax.set_axis_off()
        for m,y in enumerate([793,878]):
            if not k:
                write(fig,70,y,METHODS[m],32,TEXT,True)
            pred=(empty[m,0,slot] if not k else z[k-1,m,0,slot]).argmax()
            color=FAINT if not k else (MINT if pred==targets[k-1] else '#ffab95')
            write(fig,x+230,y,NAMES[pred],34,color,True,'center')
    rule(fig,70,944,1780)
    write(fig,70,991,'無鳥時仍須從 20 種鳥中選一種',23,FAINT)
    write(fig,1850,991,'種子 20261201',22,FAINT,align='right')
    write(fig,70,1047,'iNaturalist   /   Kinmatsu Lin   +   alexsu   +   Jeff Giddins   /   CC BY-NC 4.0   /   遮罩合成',17,FAINT)
    fig.savefig(PICS/'T1.png',dpi=100,facecolor=BG)
    plt.close(fig)


if __name__=='__main__':
    torch.set_num_threads(3)
    PICS.mkdir(parents=True,exist_ok=True)
    data=Interventions(RUN)
    donors=read_json(RUN/'background_donors.json')
    stress(data,donors)
    capture_sources(data,donors,inventory())
    features(data)
    if (PACK/'paired.npz').is_file():
        from export_paired import build
        build()
    print(PACK)
