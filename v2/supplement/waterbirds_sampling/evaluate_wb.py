"""Score sealed V2 heads. Reuse unchanged DFR, ERM and full-view Mixed ERM. Test is never used for checkpoint selection."""
from train_wb import base,read,digest,O,D,fit,plan,tr,torch,np,say,atomic,obj,gc,io,Path,seeds,models
import csv
from zipfile import ZipFile,ZIP_DEFLATED
md,proof=tr.audit()
eq=base.parent/'equal_views_joint'
sel=read(base/'selection.json')
assert sel['plan_sha']==digest(base/'plan.json') and not sel['test_used_for_selection'] and len(sel['heads'])==12
assert read(base/'plan.json')['trainer_sha']==digest(base/'train_wb.py')
assert digest(eq/'selection.json')==read(eq/'verified.json')['files']['selection.json']
sealed=digest(base/'selection.json')
assert digest(O/'results'/'predictions.npz')==read(O/'results'/'verified.json')['files']['predictions.npz']
assert digest(eq/'predictions.npz')==read(eq/'verified.json')['files']['predictions.npz']
prev=np.load(O/'results'/'predictions.npz')
old=np.load(eq/'predictions.npz')
rows=read(D/'manifest.json')
idx=np.array([i for i,r in enumerate(rows) if r['split']=='test'])
y=np.array([rows[i]['y'] for i in idx])
views=md['base']+md['extra_test']
assert len(idx)==2802 and np.array_equal(idx,prev['index']) and np.array_equal(y,prev['labels']) and list(prev['seeds'])==seeds
assert np.array_equal(idx,old['index']) and np.array_equal(y,old['labels']) and list(old['seeds'])==seeds
assert list(prev['views'])==views and list(prev['models'])==models
methods=['ERM','AllOnce','FixedGroups','GroupDRO','DFR']
sources=dict(ERM=O,DFR=O,AllOnce=eq,FixedGroups=base,GroupDRO=base)
snap={h:{(r['model'],r['method'],r['seed']):r['sha256'] for r in read(h/'selection.json')['heads']} for h in [O,eq,base]}
def score(pred):
    ok=pred==y
    rates={v:ok[:,i].mean(1)*100 for i,v in enumerate(views)}
    rates['both']=(ok[:,1]&ok[:,2]).mean(1)*100
    rates['flip']=(pred[:,1]!=pred[:,2]).mean(1)*100
    by=np.array([[ok[:,v,y==g].mean(1) for g in range(20)] for v in range(3)])*100
    rates['worst_group']=by.min((0,1))
    rates['mean_group']=by.mean((0,1))
    rates['same_cross_gap']=rates['same']-rates['cross']
    return {n:dict(mean=float(w.mean()),by_seed=w.tolist()) for n,w in rates.items()}
def checkpoint(m,k,s):
    source=sources[k];p=source/'heads'/m/str(s)/(k+'.pt')
    assert digest(p)==snap[source][m,k,s]
    cp=torch.load(p,map_location='cpu',weights_only=True)
    assert cp['class_ids']==md['ids'] and cp['manifest_sha256']==md['sha256'] and cp['signature']==proof['signature']
    assert cp['model']==m and cp['method']==k and cp['seed']==s
    return cp
case_id=26886
j=int(np.where(idx==case_id)[0][0]);t=int(y[j]);assert rows[case_id]['obs']==71113486
metrics={};saved={};case={};sampling={}
for v in views:
    f=D/'features'/v
    sub=read(f/'complete.json')
    assert sub['signature']==proof['signature'] and digest(f/'ids.npy')==sub['ids_sha256']
    assert np.array_equal(np.load(f/'ids.npy')[idx] if v in md['base'] else np.load(f/'ids.npy'),idx)
    for m in models:assert digest(f/(m+'.npy'))==sub['sha256'][m]
for mi,m in enumerate(models):
    stats=[]
    for seed in seeds:
        logs=[read(base/'heads'/m/str(seed)/(k+'.json')) for k in ('FixedGroups','GroupDRO')]
        assert all(len(z['history'])==15 and max(z['history'],key=lambda ep:(ep['score'],-ep['loss']))==z['selected'] for z in logs)
        for a,b in zip(logs[0]['history'],logs[1]['history']):
            assert a['batch_hash']==b['batch_hash'] and a['draws']==sum(a['group_draws'])==64599
            assert b['unique_in_epoch']<=64599 and len(b['group_draws'])==60
        stats.append({k:logs[1]['selected'][k] for k in ['epoch','unique_so_far','views_q']})
    sampling[m]=stats
    cps=[checkpoint(m,k,s) for k in methods for s in seeds]
    mu,sd=cps[0]['mean'],cps[0]['std']
    assert all(torch.equal(cp['mean'],mu) and torch.equal(cp['std'],sd) for cp in cps)
    w=torch.cat([cp['head']['weight'] for cp in cps]);b=torch.cat([cp['head']['bias'] for cp in cps])
    vv=[];case[m]={}
    for v in views:
        xx=np.load(D/'features'/v/(m+'.npy'),mmap_mode='r')
        targets=idx if v in md['base'] else np.arange(len(y))
        logits=[]
        for block in np.array_split(targets,12):
            xb=(torch.from_numpy(xx[block]).float()-mu)/sd
            logits.append(torch.nn.functional.linear(xb,w,b).reshape(len(block),len(methods),3,20))
        votes=torch.cat(logits)
        assert torch.isfinite(votes).all()
        vv.append(votes.argmax(-1).permute(1,2,0).numpy().astype('uint8'))
        case[m][v]={k:{'predicted':vv[-1][ai,:,j].tolist(),'true_prob':votes[j,ai].double().softmax(-1)[:,t].tolist()} for ai,k in enumerate(methods)}
    out=np.stack(vv,axis=2)
    assert out.shape==(5,3,9,len(y))
    for k in ['ERM','DFR']:
        assert np.array_equal(out[methods.index(k)],prev['prediction'][mi,list(prev['methods']).index(k)]),k
    assert np.array_equal(out[1,:,:3],old[m+'_AllOnce'])
    metrics[m]={}
    for k,q in zip(methods,out):
        res=score(q);metrics[m][k]=res;saved[m+'_'+k]=q
        say(m,k,'O/S/C, pair, worst',*[round(res[f]['mean'],3) for f in ['original','same','cross','both','worst_group']])
    del out,cps,vv
    gc.collect()
assert digest(base/'selection.json')==sealed
buf=io.BytesIO()
np.savez_compressed(buf,index=idx,labels=y,views=views,seeds=seeds,**saved)
atomic(base/'predictions.npz',buf.getvalue())
obj(base/'metrics.json',dict(units='percent',models=metrics,test_count=len(y),seeds=seeds,views=views,sampling=sampling,selection_hash=sealed))
obj(base/'case.json',dict(index=case_id,test_local=j,y=t,obs=rows[case_id]['obs'],names=md['names'],models=case))
say('heron',case['resnet50']['cross']['GroupDRO'])
obj(base/'verified.json',dict(files={x:digest(base/x) for x in ['train_wb.py','evaluate_wb.py','plan.json','selection.json','case.json','predictions.npz','metrics.json']},old_ERM_DFR_AllOnce_verified=True,matched_batches=True))
say('TEST VERIFIED')