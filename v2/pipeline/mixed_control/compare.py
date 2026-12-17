"""Post-hoc V2 control. Reuse frozen features and train.grouped, with adaptive updates off.
From ML/project: python -B -X utf8 output/v2_final_1216/mixed_control/compare.py
The original feature tree and six-run outputs are read-only. Checkpoints selected only on Validation."""
import os,sys,time,io,json,gc
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1')
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[2]/'v2'))
import train_six as tr
from train_six import fit, torch, np, D, O, read, digest, obj, say
import psutil
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
say('torch',torch.__version__)
plan=read(O/'plan.json')
meta,proof=tr.audit()
assert plan['trainer']==digest(Path(fit.__file__)) and plan['signature']==proof['signature']
assert plan['manifest_sha256']==meta['sha256'] and plan['torch']==str(torch.__version__)
assert plan['seeds']==list(fit.SEEDS) and plan['views']==list(fit.VIEWS)==['original','same','cross']
assert all(fit.PARAM[k]==v for k,v in plan['params'].items())
assert read(O/'progress.json')['selection_sha256']==digest(O/'selection.json')
ref=O/'results'
assert all(digest(ref/k)==v for k,v in read(ref/'verified.json')['files'].items())
config=dict(reference=plan['training_id'],method='MixedERM',description='Supplementary post-hoc control on V2, same grouped batches and validation rule as GroupDRO, dro=False. No hyperparameter search.',models=plan['models'],seeds=plan['seeds'],params=plan['params'],selection=plan['selection'],trainer=plan['trainer'],split=plan['split'],torch=plan['torch'],feature_signature=proof['signature'])
if (here/'plan.json').exists(): assert read(here/'plan.json')==config
else:obj(here/'plan.json',config)
records=[]
for m in plan['models']:
    data=fit.TrainingData(D,m)
    for seed in fit.SEEDS:
        path=here/'heads'/m/str(seed)
        path.mkdir(parents=True,exist_ok=True)
        dest=path/'MixedERM.pt'
        log=dest.with_suffix('.json')
        if not log.exists():
            t=time.perf_counter()
            best=fit.grouped(data,seed,fit.PARAM['epochs'],False)
            assert len(best.history)==fit.PARAM['epochs'] and all(torch.isfinite(w).all() for w in best.state.values())
            cp=dict(model=m,seed=seed,method='MixedERM',head=best.state,mean=data.mean,std=data.std,selected=best.record,manifest_sha256=meta['sha256'],signature=proof['signature'],input_size=512,class_ids=meta['ids'],names=meta['names'])
            torch.save(cp,dest)
            obj(log,dict(model=m,seed=seed,method='MixedERM',sha256=digest(dest),selected=best.record,history=best.history,train_seconds=time.perf_counter()-t))
        row=read(log)
        assert row['sha256']==digest(dest)
        cp=torch.load(dest,map_location='cpu',weights_only=True)
        assert cp['seed']==seed and cp['model']==m and cp['signature']==proof['signature']
        head=data.classify()
        head.load_state_dict(cp['head'])
        assert all(abs(row['selected'][k]-v)<1e-6 for k,v in fit.validate(head,data).items())
        records.append({k:v for k,v in row.items() if k!='history'})
        say(m,seed,'epoch',row['selected']['epoch'],'seconds',round(row['train_seconds'],2))
    del data
    gc.collect()
assert len(records)==6
obj(here/'selection.json',dict(heads=records,selection=plan['selection'],test_used_for_selection=False))
refz=np.load(ref/'predictions.npz')
indices=refz['index'];y=refz['labels'];models=list(map(str,refz['models']))
rows=[r for r in read(D/'manifest.json') if r['split']=='test']
assert len(y)==len(rows)==2802 and np.array_equal(indices,[r['index'] for r in rows]) and np.array_equal(y,[r['y'] for r in rows])
assert list(refz['views'][:3])==plan['views'] and list(refz['seeds'])==plan['seeds']
out={};fresh=[]
with torch.no_grad():
    for i,m in enumerate(models):
        cplist=[torch.load(root/'heads'/m/str(s)/(name+'.pt'),weights_only=True,map_location='cpu') for root,name in [(here,'MixedERM'),(O,'GroupDRO')] for s in fit.SEEDS]
        mu=cplist[0]['mean'];sd=cplist[0]['std']
        assert all(torch.equal(cp['mean'],mu) and torch.equal(cp['std'],sd) and cp['class_ids']==meta['ids'] for cp in cplist)
        weights=torch.cat([c['head']['weight'] for c in cplist]);bias=torch.cat([c['head']['bias'] for c in cplist])
        preds=[]
        for v in fit.VIEWS:
            src=np.load(D/'features'/v/(m+'.npy'),mmap_mode='r')
            blocks=[]
            for block in np.array_split(indices,12):
                x=(torch.from_numpy(src[block]).float()-mu)/sd
                logits=torch.nn.functional.linear(x,weights,bias).reshape(len(x),6,20)
                assert torch.isfinite(logits).all()
                blocks.append(logits.argmax(-1).numpy().astype(np.uint8))
            preds.append(np.concatenate(blocks).T)
        pred=np.stack(preds,axis=1)
        a={str(k):refz['prediction'][i,j,:,:3] for j,k in enumerate(refz['methods'])}
        assert np.array_equal(pred[3:],a['GroupDRO'])
        a['MixedERM']=pred[:3]
        fresh.append(pred[:3])
        out[m]={}
        for name in ('ERM','MixedERM','GroupDRO','DFR'):
            ok=a[name]==y
            metrics={v:ok[:,j,:].mean(1)*100 for j,v in enumerate(fit.VIEWS)}
            metrics['both']=(ok[:,1,:]&ok[:,2,:]).mean(1)*100
            metrics['flip']=(a[name][:,1,:]!=a[name][:,2,:]).mean(1)*100
            out[m][name]={k:dict(mean=float(v.mean()),by_seed=v.tolist()) for k,v in metrics.items()}
            say(m,name,{k:round(v.mean(),3) for k,v in metrics.items()})
        for b,c in [('ERM','MixedERM'),('MixedERM','GroupDRO'),('ERM','GroupDRO')]:
            say(m,c,'minus',b,{k:round(out[m][c][k]['mean']-out[m][b][k]['mean'],3) for k in metrics})
np.savez_compressed(here/'control_predictions.npz',prediction=np.stack(fresh),labels=y,index=indices,models=np.array(models),seeds=refz['seeds'],views=np.array(fit.VIEWS))
assert np.array_equal(np.load(here/'control_predictions.npz')['prediction'],np.stack(fresh))
obj(here/'comparison.json',dict(units='percent',n_test=len(y),models=out,reference_reproduced='All GroupDRO test predictions exactly matched original for 3 views, 3 seeds, 2 backbones.',selection_sha256=digest(here/'selection.json'),pred_sha256=digest(here/'control_predictions.npz')))
say('VERIFIED')
