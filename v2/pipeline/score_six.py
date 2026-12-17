"""One final V2 Test pass only after all 18 validation-selected checkpoints are sealed."""
from common import RUN, PROJ, stamp, lock, obj, atomic, say
import os, sys, time, io, json, csv, psutil
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1')
sys.path.insert(0,str(PROJ/'ML_BIRD'/'experiment'))
from settings import read_json as read,sha256 as digest
import torch,numpy as np
D=RUN/'feature_512_a'
O=D/'six_512'
F=D/'features'
R=O/'results'
def require(x,msg):
    if not x:raise ValueError(msg)
def table(name,rows):
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows)
    atomic(R/name,buf.getvalue().encode('utf-8-sig'))
def groupby(key,rows):
    return {k:[r for r in rows if r[key]==k] for k in dict.fromkeys(x[key] for x in rows)}
@torch.no_grad()
def main():
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    plan=read(O/'plan.json')
    progress=read(O/'progress.json')
    require(progress['phase']=='complete' and progress['done']==18 and progress['selection_sha256']==digest(O/'selection.json'),'selection pending')
    sel=read(O/'selection.json')
    runid=plan['training_id']
    require(not sel['test_used_for_selection'] and runid==sel['training_id']==progress['training_id'],'invalid selection')
    if (R/'verified.json').exists():
        complete=read(R/'verified.json')
        require(complete['selection_sha256']==progress['selection_sha256'] and all(digest(R/k)==v for k,v in complete['files'].items()),'existing test output changed')
        say('Verified saved Test pass. No recomputation.');return
    md=read(D/'dataset.json')
    require(plan['manifest_sha256']==md['sha256']==digest(D/'manifest.json'),'manifest')
    require(plan['signature']==read(F/'verified.json')['signature'],'feature version')
    verify={(h['model'],h['method'],h['seed']):h for h in sel['heads']}
    require(len(verify)==18,'incomplete heads')
    paths={}
    for m in plan['models']:
        for a in plan['methods']:
            for s in plan['seeds']:
                h=verify[m,a,s]
                p=O/'heads'/m/str(s)/(a+'.pt')
                require(h['sha256']==digest(p) and h['training_id']==runid,'head mismatch')
                paths[m,a,s]=p
    views=md['base']+md['extra_test']
    test=[r for r in read(D/'manifest.json') if r['split']=='test']
    idx=np.array([r['index'] for r in test])
    y=np.array([r['y'] for r in test])
    dy=np.array([r['cross_y'] for r in test])
    require(len(test)==2802 and len(np.unique(idx))==len(test) and (dy!=y).all() and np.bincount(y).tolist()==md['classes']['test'],'Test labels')
    require(digest(F/'mask_fraction.npy')==read(F/'geometry.json')['sha256'],'geometry')
    area=np.load(F/'mask_fraction.npy')[idx]
    for v in views:
        d=F/v
        seal=read(d/'complete.json')
        ids=np.load(d/'ids.npy')
        require(seal['signature']==plan['signature'] and seal['ids_sha256']==digest(d/'ids.npy'),'view '+v)
        require(np.array_equal(ids[idx] if v in md['base'] else ids,idx),'pairing '+v)
        for m in plan['models']:require(seal['sha256'][m]==digest(d/(m+'.npy')),'hash '+m+' '+v)
    R.mkdir(parents=True,exist_ok=True)
    metrics=[];groups=[];breakdowns=[];preds=[]
    for m in ['resnet50','eupe_vitt16']:
        keys=[(m,a,s) for a in plan['methods'] for s in plan['seeds']]
        heads=[torch.load(paths[k],map_location='cpu',weights_only=True) for k in keys]
        mu,sd=heads[0]['mean'],heads[0]['std']
        require(all(cp['training_id']==runid and cp['signature']==plan['signature'] and cp['class_ids']==md['ids'] and torch.equal(cp['mean'],mu) and torch.equal(cp['std'],sd) for cp in heads),'head metadata')
        weights=torch.cat([cp['head']['weight'] for cp in heads])
        bias=torch.cat([cp['head']['bias'] for cp in heads])
        outputs=[]
        for v in views:
            src=np.load(F/v/(m+'.npy'),mmap_mode='r')
            ids=idx if v in md['base'] else np.arange(len(idx))
            blocks=[]
            for block in np.array_split(ids,12):
                x=(torch.from_numpy(src[block]).float()-mu)/sd
                logits=torch.nn.functional.linear(x,weights,bias).reshape(len(x),len(keys),20)
                require(torch.isfinite(logits).all().item(),'nonfinite Test logits')
                blocks.append(logits.argmax(-1).numpy().astype(np.uint8))
            outputs.append(np.concatenate(blocks).T)
        pred=np.stack(outputs,axis=1)
        require(pred.shape==(9,len(views),len(y)),'predictions')
        preds.append(pred)
        for k,(_,a,s) in enumerate(keys):
            out=dict(zip(views,pred[k]))
            ok={v:t==y for v,t in out.items()}
            flip=out['same']!=out['cross']
            c2w=ok['same'] & ~ok['cross']; w2c=~ok['same'] & ok['cross']
            require(int(ok['same'].sum()-ok['cross'].sum())==int(c2w.sum()-w2c.sum()),'paired change')
            rates=[ok['cross'][y==c].mean() for c in range(20)]
            x=dict(model=m,method=a,seed=s,n=len(y),**{v:float(t.mean()) for v,t in ok.items()},
                same_minus_cross=float(ok['same'].mean()-ok['cross'].mean()),flip_rate=float(flip.mean()),
                correct_to_wrong=int(c2w.sum()),wrong_to_correct=int(w2c.sum()),
                orig_to_cross_flip=float((out['original']!=out['cross']).mean()),donor_label_rate=float((out['cross']==dy).mean()),
                blurry_bird_flip=float((out['blur_fg_same']!=out['blur_fg_cross']).mean()),
                blurry_background_flip=float((out['blur_bg_same']!=out['blur_bg_cross']).mean()),
                macro_cross=float(np.mean(rates)),worst_cross=float(min(rates)))
            metrics.append(x)
            for name,mask in [('under_3pct',area<.03),('3_to_15pct',(area>=.03)&(area<.15)),('at_least_15pct',area>=.15)]+[(c,y==i) for i,c in enumerate(md['names'])]:
                if mask.any():breakdowns.append(dict(model=m,method=a,seed=s,group=name,n=int(mask.sum()),original=float(ok['original'][mask].mean()),same=float(ok['same'][mask].mean()),cross=float(ok['cross'][mask].mean()),flip_rate=float(flip[mask].mean())))
        for a,rs in groupby('method',[r for r in metrics if r['model']==m]).items():
            fields=[k for k in rs[0] if k not in ('model','method','seed','n')]
            require(len(rs)==3,'seed count')
            groups.append(dict(model=m,method=a,mean={k:float(np.mean([r[k] for r in rs])) for k in fields},
                          sd={k:float(np.std([r[k] for r in rs],ddof=1)) for k in fields}))
            say(m,a,[(k,round(100*groups[-1]['mean'][k],2)) for k in ('original','same','cross','flip_rate')])
    out=io.BytesIO()
    np.savez_compressed(out,labels=y,cross_donor=dy,index=idx,area=area,views=np.array(views),models=np.array(['resnet50','eupe_vitt16']),
        methods=np.array(plan['methods']),seeds=np.array(plan['seeds']),prediction=np.stack(preds).reshape(2,3,3,len(views),len(y)))
    atomic(R/'predictions.npz',out.getvalue())
    table('metrics.csv',metrics);table('breakdowns.csv',breakdowns)
    table('averages.csv',[dict(model=r['model'],method=r['method'],n=len(y),seeds=3,**r['mean']) for r in groups])
    obj(R/'summary.json',dict(training_id=runid,finished=stamp(),n_test=len(y),views=views,seeds=plan['seeds'],groups=groups,validation_choice=sel['chosen'],selection_sha256=progress['selection_sha256']))
    with np.load(R/'predictions.npz') as z:
        require(z['prediction'].shape==(2,3,3,9,2802) and (z['prediction']<20).all(),'saved predictions')
        for i,x in enumerate(metrics):
            a=z['prediction'].reshape(18,9,-1)[i]
            for j,v in enumerate(views):require(abs((a[j]==z['labels']).mean()-x[v])<1e-10,'saved scores')
    require(digest(O/'selection.json')==progress['selection_sha256'],'selection changed')
    obj(R/'verified.json',dict(verified=stamp(),training_id=runid,selection_sha256=progress['selection_sha256'],
        files={k:digest(R/k) for k in ['predictions.npz','metrics.csv','breakdowns.csv','averages.csv','summary.json']}))
    say('TEST VERIFIED',len(metrics),'runs x',len(views),'views x',len(test),'Test observations')
if __name__=='__main__':
    with lock('score_six_512'):main()
