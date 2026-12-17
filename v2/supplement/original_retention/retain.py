"""Supplementary V2 experiment, after the original four methods were evaluated.
Run with Python from the ML project. Only creates a new local output under original_retention.
One shared three-way blend per backbone across all seeds, no new photos or backbone training.
The coefficients multiply raw linear heads, not probabilities. No extra inference pass.
"""
from pathlib import Path
import os,sys,io,gc
os.environ.update(OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1')
here=Path(__file__).resolve().parent
mix=here.parent/'mixed_control'
sys.path.insert(0,str(here.parents[2]/'v2'))
import train_six as tr
from train_six import np,torch,D,O,read,obj,digest,say
from common import atomic
torch.set_num_threads(3)
torch.set_num_interop_threads(1)
assert not (here/'verified.json').exists(),'Existing results are sealed'
meta,proof=tr.audit()
plan=read(O/'plan.json')
seeds=plan['seeds']
views=['original','same','cross']
models=['resnet50','eupe_vitt16']
methods=['ERM','MixedERM','GroupDRO']
assert plan['views']==views and plan['signature']==proof['signature'] and plan['manifest_sha256']==meta['sha256']
assert len(seeds)==3 and plan['torch']==str(torch.__version__)
assert digest(O/'selection.json')==read(O/'progress.json')['selection_sha256']
assert read(mix/'plan.json')['reference']==plan['training_id']
assert all(not read(d/'selection.json')['test_used_for_selection'] for d in [O,mix])
frozen={(r['model'],r['method'],r['seed']):r['sha256'] for directory in (mix,O) for r in read(directory/'selection.json')['heads']}
def seal(path,content):
    if path.exists(): assert read(path)==content, f'Existing {path.name} differs, stopping'
    else: obj(path,content)
rules={'protect': [0.0,0.5], 'primary': [0.5,1.0], 'one_point': [1.0,1.5]}
purpose={'base_experiment':plan['training_id'],'methods_in_weight_order':methods,'models':models,'seeds':seeds,'grid_percent':5,
    'validation_budgets_in_pp_mean_and_worst_seed':rules,
    'rule':'Choose one convex combination per backbone per budget across three seeds, by validation only. Require mean Same accuracy at least baseline. Maximise mean Cross, then Original, then Same, then prefer simpler mixtures. Primary uses a 0.5 point mean loss budget with no seed losing more than 1 point. Others are sensitivity checks.',
    'original_selection_sha256':digest(O/'selection.json'),'mixed_selection_sha256':digest(mix/'selection.json'),
    'code_sha256':digest(Path(__file__)),'supplementary':True,'test_used_to_select':False}
seal(here/'plan.json',purpose)
rows=read(D/'manifest.json')
def sample(split):
    idx=np.array([r['index'] for r in rows if r['split']==split])
    assert len(idx)==meta['counts'][split]==len(set(idx))
    return idx,np.array([rows[k]['y'] for k in idx])
def original_heads(m):
    allcp=[]
    for a in methods:
        for s in seeds:
            path=(mix if a=='MixedERM' else O)/'heads'/m/str(s)/(a+'.pt')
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
seal(here/'selection.json',dict(plan_hash=digest(here/'plan.json'),validation_only=True,selections=sel,heads=heads_seal))
sealed=digest(here/'selection.json')
say('Validation selection sealed',sealed)
# Only below this point access Test rows for prediction, after selecting all models and profiles.
ti,y=sample('test')
assert len(y)==2802 and not set(ti)&set(idx)
refpath=O/'results'/'predictions.npz';mipath=mix/'control_predictions.npz'
assert digest(refpath)==read(refpath.parent/'verified.json')['files']['predictions.npz'] and digest(mipath)==read(mix/'comparison.json')['pred_sha256']
ref=np.load(refpath);mref=np.load(mipath)
for z in [ref,mref]:
    assert np.array_equal(z['index'],ti) and np.array_equal(z['labels'],y) and list(z['models'])==models and list(z['views'][:3])==views and list(z['seeds'])==seeds
test={};saved={}
for mi,m in enumerate(models):
    cps=original_heads(m);x=inputs(m,ti,cps[0]);pa=pack(cps)
    test[m]={}
    for ai,method in enumerate(methods):
        pred=predict(x,{k:t[ai] for k,t in pa.items()})
        old=mref['prediction'][mi] if method=='MixedERM' else ref['prediction'][mi,list(ref['methods']).index(method),:,:3]
        assert np.array_equal(pred,old),(m,method,int((pred!=old).sum()))
        test[m][method]=scores(pred,y)
        saved[m+'_'+method]=pred
    for profile in rules:
        use=[]
        for s in seeds:
            f=f'heads/{m}/{s}/{profile}.pt'
            assert digest(here/f)==heads_seal[f]
            use.append(torch.load(here/f,weights_only=True,map_location='cpu'))
        pred=predict(x,{k:v[0] for k,v in pack(use).items()})
        test[m][profile]=scores(pred,y)
        saved[m+'_'+profile]=pred
    for name,r in test[m].items():
        say('test',m,name, every(r),'gain vs ERM', [round(r[k]['mean']-test[m]['ERM'][k]['mean'],3) for k in views])
    del x,cps,pa
    gc.collect()
assert digest(here/'selection.json')==sealed
buf=io.BytesIO()
np.savez_compressed(buf,**saved,index=ti,labels=y,views=views,seeds=seeds)
atomic(here/'predictions.npz',buf.getvalue())
obj(here/'test.json',dict(n=len(y),units='percent',models=test,selection_hash=sealed))
obj(here/'verified.json',dict(original_test_predictions_exact=True,files={n:digest(here/n) for n in ['selection.json','predictions.npz','test.json','plan.json']},heads=len(heads_seal)))
say('VERIFIED')