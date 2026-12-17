"""Run after all primary checkpoints have been selected. No testing during blend selection."""
from train_equal import base as here, prev, mix, D, O, fit, tr, plan, digest, read, seeds, seal, obj, atomic, torch, np, io, say, gc, Path
meta,proof=tr.audit()
selection=read(here/'selection.json')
assert selection['plan_sha']==digest(here/'plan.json') and not selection['test_used_for_selection'] and len(selection['heads'])==24
protocol=read(here/'plan.json')
assert digest(here/'train_equal.py')==protocol['trainer_sha']
assert protocol['blend_ref']==digest(prev/'selection.json')
assert read(prev/'plan.json')['validation_budgets_in_pp_mean_and_worst_seed']['primary']==[0.5,1.0]
selhash=digest(here/'selection.json')
models=['resnet50','eupe_vitt16']
views=['original','same','cross']
methods=['ERM','Mixed111','DRO111']
rules={'Blend111':[0.5,1.0]}
frozen={(r['model'],r['method'],r['seed']):r['sha256'] for directory in (O,here,mix) for r in read(directory/'selection.json')['heads']}
rows=read(D/'manifest.json')
def sample(split):
    idx=np.array([r['index'] for r in rows if r['split']==split])
    assert len(idx)==meta['counts'][split]==len(set(idx))
    return idx,np.array([rows[k]['y'] for k in idx])
def original_heads(m,which=methods):
    allcp=[]
    for a in which:
        for s in seeds:
            path=(mix if a=='MixedERM' else O if a in ('ERM','GroupDRO') else here)/'heads'/m/str(s)/(a+'.pt')
            assert digest(path)==frozen[m,a,s]
            cp=torch.load(path,map_location='cpu',weights_only=True)
            assert (cp['model'],cp['method'],cp['seed'])==(m,a,s)
            assert cp['signature']==proof['signature'] and cp['class_ids']==meta['ids'] and cp['manifest_sha256']==meta['sha256']
            allcp.append(cp)
    assert all(torch.equal(c[k],allcp[0][k]) for c in allcp for k in ('mean','std'))
    return allcp
def inputs(m,idx,cp):
    all_views=[]
    for v in views:
        src=D/'features'/v
        assert np.array_equal(np.load(src/'ids.npy')[idx],idx)
        x=np.load(src/(m+'.npy'),mmap_mode='r')[idx]
        all_views.append((torch.from_numpy(x).float()-cp['mean'])/cp['std'])
    return torch.stack(all_views)
def pack(cps):
    return {k:torch.stack([cp['head'][k] for cp in cps]).reshape(len(cps)//3,3,*cps[0]['head'][k].shape) for k in ['weight','bias']}
def blend(pa,nums):
    return {k:sum(w*t for w,t in zip(nums,v))/20. for k,v in pa.items()}
def predict(x,h):
    logits=torch.nn.functional.linear(x,h['weight'].flatten(0,1),h['bias'].flatten())
    assert torch.isfinite(logits).all()
    return logits.reshape(len(views),x.shape[1],3,20).argmax(-1).permute(2,0,1).numpy().astype(np.uint8)
def scores(pred,y):
    ok=pred==y
    measurements={v:ok[:,i] for i,v in enumerate(views)}
    measurements['both']=ok[:,1]&ok[:,2]
    return {v:{'mean':float(a.mean()*100),'by_seed':(a.mean(1)*100).tolist()} for v,a in measurements.items()}
def every(met):return [round(met[k]['mean'],3) for k in [*views,'both']]
sel={};heads_seal={}
idx,vy=sample('validation')
assert len(vy)==1729
for m in models:
    cps=original_heads(m);x=inputs(m,idx,cps[0])
    pa=pack(cps)
    candidates=[]
    for i in range(20,-1,-1):
      for j in range(20-i,-1,-1):
        nums=[i,j,20-i-j]
        h=blend(pa,nums)
        acc=scores(predict(x,h),vy)
        candidates.append({'percent':[5*t for t in nums],'val':acc})
    assert len(candidates)==231
    sel[m]={}
    baseline=candidates[0]['val']
    assert candidates[0]['percent']==[100,0,0]
    def admissible(r,mean,worst):
        a=r['val']
        return (a['same']['mean']>=baseline['same']['mean']-1e-10 and
            a['original']['mean']+mean>=baseline['original']['mean']-1e-10 and
            min(np.subtract(a['original']['by_seed'],baseline['original']['by_seed']))>=-worst-1e-10)
    def key(r):return tuple(r['val'][v]['mean'] for v in ('cross','original','same'))+(r['percent'].count(0),)
    say('validation',m,'baseline',every(baseline))
    for profile,budget in rules.items():
        eligible=[r for r in candidates if admissible(r,*budget)]
        best=max(eligible,key=key)
        sel[m][profile]=best
        say('validation',m,profile,'eligible',len(eligible),'weights',best['percent'],every(best['val']))
        h=blend(pa,[w//5 for w in best['percent']])
        for sn,seed in enumerate(seeds):
            cp={k:cps[sn][k] for k in ['mean','std','model','seed','manifest_sha256','signature','input_size','class_ids','names']}
            cp.update(method='LinearBlend',profile=profile,coefficients_percent=dict(zip(methods,best['percent'])),head={k:t[sn].clone() for k,t in h.items()})
            name=f'heads/{m}/{seed}/{profile}.pt'
            dest=here/name
            dest.parent.mkdir(parents=True,exist_ok=True)
            if not dest.exists():
                b=io.BytesIO();torch.save(cp,b);atomic(dest,b.getvalue())
            back=torch.load(dest,map_location='cpu',weights_only=True)
            assert back['coefficients_percent']==cp['coefficients_percent'] and all(torch.equal(back['head'][k],cp['head'][k]) for k in ['weight','bias'])
            heads_seal[name]=digest(dest)
    obj(here/(m+'_validation.json'),candidates)
    del x,pa,cps
    gc.collect()
seal(here/'blend_selection.json',dict(training_selection=selhash,scorer=digest(Path(__file__)),validation_only=True,selections=sel,heads=heads_seal))
sealed=digest(here/'blend_selection.json')
say('Validation-only blend sealed',sealed)
# Neither the original stored predictions nor any new Test logits are used to choose the heads.
ti,y=sample('test')
assert len(y)==2802 and not set(ti)&set(idx)
prevverify=read(prev/'verified.json')
assert digest(prev/'predictions.npz')==prevverify['files']['predictions.npz']
z=np.load(prev/'predictions.npz')
assert np.array_equal(z['index'],ti) and np.array_equal(z['labels'],y) and list(z['seeds'])==seeds and list(z['views'])==views
test={};saved={}
for m in models:
    test[m]={}
    evaluate=['ERM','MixedERM','Mixed111','GroupDRO','DRO111','AllOnce','JointLoss']
    cps=original_heads(m,evaluate)
    x=inputs(m,ti,cps[0]);pa=pack(cps)
    for i,a in enumerate(evaluate):
        pred=predict(x,{k:t[i] for k,t in pa.items()})
        if a in ('ERM','MixedERM','GroupDRO'):
            assert np.array_equal(z[m+'_'+a],pred)
        test[m][a]=scores(pred,y)
        saved[m+'_'+a]=pred
    for prof,folder,where in [('primary',prev,'Blend541'),('Blend111',here,'Blend111')]:
        use=[]
        sha=read(prev/'selection.json')['heads'] if folder==prev else heads_seal
        for s in seeds:
            f=f'heads/{m}/{s}/{prof}.pt'
            assert digest(folder/f)==sha[f]
            use.append(torch.load(folder/f,map_location='cpu',weights_only=True))
        pred=predict(x,{k:v[0] for k,v in pack(use).items()})
        if folder==prev:assert np.array_equal(pred,z[m+'_primary'])
        test[m][where]=scores(pred,y)
        saved[m+'_'+where]=pred
    for a,r in test[m].items():
        say('test',m,a,every(r))
    del x,pa,cps
    gc.collect()
assert digest(here/'selection.json')==selhash and digest(here/'blend_selection.json')==sealed
buf=io.BytesIO()
np.savez_compressed(buf,**saved,index=ti,labels=y,views=views,seeds=seeds)
atomic(here/'predictions.npz',buf.getvalue())
obj(here/'test.json',dict(n=len(y),units='percent',models=test,seed_order=seeds,reference='MixedERM, GroupDRO and Blend541 start from the legacy 50/40/10 view prior. DRO111, JointLoss and Blend111 start from equal views.',selection_hash=sealed))
obj(here/'verified.json',dict(reference_and_old_blend_reproduced=True,new_trained_heads=24,new_merged_heads=len(heads_seal),files={n:digest(here/n) for n in ['train_equal.py','score_equal.py','plan.json','selection.json','blend_selection.json','predictions.npz','test.json']}))
say('VERIFIED all 24 trained classifiers and 6 new blends')