"""Fit the prespecified V2 linear heads. Validation selects checkpoints, never Test."""
from common import PROJ,RUN,lock,obj,stamp,say,sha
from pathlib import Path
import sys, os, time, json, gc, io, collections, psutil
os.environ.update(OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1')
sys.path.insert(0,str(PROJ/'ML_BIRD'/'experiment'))
import train as fit
from settings import read_json as read, sha256 as digest
import torch, numpy as np
D=RUN/'feature_512_a'
O=D/'six_512'
MODELS=('eupe_vitt16','resnet50')
METHODS=('ERM','GroupDRO','DFR')
SEEDS=fit.SEEDS
VIEWS=fit.VIEWS
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def audit():
    meta=read(D/'dataset.json')
    f=D/'features'
    proof=read(f/'verified.json')
    check(meta['version']=='v2-512-a' and meta['sha256']==digest(D/'manifest.json'),'snapshot hash')
    check(proof['vectors']==206490 and proof['views']==meta['base']+meta['extra_test'] and list(VIEWS)==meta['base'],'feature proof')
    rows=read(D/'manifest.json')
    check(len(rows)==meta['foregrounds']==28811,'n')
    check(all(r['index']==i and r['taxon']==meta['ids'][r['y']] for i,r in enumerate(rows)),'class or row order')
    for k in ('obs','photo','sha256'):
        seen={}
        for r in rows:
            check(seen.setdefault(r[k],r['split'])==r['split'],'cross-split overlap '+k)
    for split in ('train','probe','validation'):
        idx=[r['y'] for r in rows if r['split']==split]
        check(np.bincount(idx,minlength=20).tolist()==meta['classes'][split] and len(idx)==meta['counts'][split] and min(meta['classes'][split])>0,split)
    for v in VIEWS:
        p=f/v
        seal=read(p/'complete.json')
        check(seal['signature']==proof['signature'] and seal['rows']==len(rows) and seal['ids_sha256']==digest(p/'ids.npy'),'signature '+v)
        for model in MODELS:
            check(digest(p/(model+'.npy'))==seal['sha256'][model],'embeddings '+v+' '+model)
    return meta,proof
def main():
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    O.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    meta,proof=audit()
    n=min(meta['classes']['probe'])
    check(n==58 and len(SEEDS)==3,'unexpected probe or seed count')
    config=dict(version=meta['version'],manifest_sha256=meta['sha256'],signature=proof['signature'],
      models=MODELS,methods=METHODS,seeds=SEEDS,views=VIEWS,split=meta['counts'],split_rule=meta['split_rule'],
      params={k:v for k,v in fit.PARAM.items() if k!='methods' and not k.startswith('shortcut')},input_size=512,
      selection='maximize 0.5 * (mean + minimum of 60 Validation group accuracies), break ties by lower validation cross-entropy',
      mitigation='highest mean validation score over seeds among GroupDRO and DFR per encoder',
      dfr_per_group=n,views_per_dfr_sample=n*60,torch=str(torch.__version__),
      trainer=digest(Path(fit.__file__)),runner=digest(Path(__file__)))
    runid=sha(json.dumps(config,sort_keys=True).encode())
    plan=O/'plan.json'
    if plan.exists():check(read(plan)['training_id']==runid,'different plan in output directory')
    else:obj(plan,dict(training_id=runid,created=stamp(),**config))
    say('PLAN',runid,meta['counts'],'DFR/group',n)
    records=[]
    for model in MODELS:
        data=fit.TrainingData(D,model)
        check(data.dim=={'resnet50':2048,'eupe_vitt16':192}[model] and data.classes==20,'dimensions')
        for seed in SEEDS:
            out=O/'heads'/model/str(seed)
            out.mkdir(parents=True,exist_ok=True)
            for method in METHODS:
                dest=out/(method+'.pt');log=out/(method+'.json')
                info=dict(training_id=runid,model=model,seed=seed,method=method)
                if dest.exists() and log.exists():
                    rec=read(log)
                    check(rec['training_id']==runid and rec['sha256']==digest(dest),'mismatched existing checkpoint')
                else:
                    obj(O/'progress.json',dict(phase='training',done=len(records),total=18,updated=stamp(),**info))
                    t=time.monotonic()
                    epochs=fit.PARAM['epochs']
                    if method=='ERM': best=fit.erm(data,seed,epochs)
                    elif method=='GroupDRO': best=fit.grouped(data,seed,epochs,True)
                    else: best=fit.dfr(data,seed,epochs)
                    check(len(best.history)==epochs*(len(fit.PARAM['dfr_l1']) if method=='DFR' else 1),'history length')
                    if method=='DFR':check(best.record['per_group']==n,'DFR balance')
                    check(all(torch.isfinite(w).all() for w in best.state.values()),'bad weights')
                    checkpoint=dict(**info,head=best.state,mean=data.mean,std=data.std,selected=best.record,
                       manifest_sha256=meta['sha256'],signature=proof['signature'],input_size=512,class_ids=meta['ids'],names=meta['names'])
                    tmp=dest.with_suffix('.pt.partial')
                    torch.save(checkpoint,tmp)
                    tmp.replace(dest)
                    rec=dict(**info,sha256=digest(dest),selected=best.record,history=best.history,train_seconds=time.monotonic()-t)
                    obj(log,rec)
                cp=torch.load(dest,map_location='cpu',weights_only=True)
                check(all(cp[k]==v for k,v in info.items()) and torch.equal(cp['mean'],data.mean) and torch.equal(cp['std'],data.std),'reload')
                head=data.classify()
                head.load_state_dict(cp['head'])
                result=fit.validate(head,data)
                check(all(abs(v-rec['selected'][k])<1e-6 for k,v in result.items()),'reload validation')
                records.append({k:v for k,v in rec.items() if k!='history'})
                say(len(records),'/ 18',model,seed,method,'epoch',rec['selected']['epoch'],'val',round(result['score'],5),'sec',round(rec['train_seconds'],2))
                obj(O/'progress.json',dict(phase='validated',done=len(records),total=18,updated=stamp(),**info))
        del data
        gc.collect()
    means={m:{a:float(np.mean([r['selected']['score'] for r in records if r['method']==a and r['model']==m])) for a in METHODS} for m in MODELS}
    chosen={m:max(METHODS[1:],key=means[m].get) for m in MODELS}
    seal=O/'selection.json'
    content=dict(training_id=runid,validation_scores=means,chosen=chosen,heads=records,test_used_for_selection=False)
    if seal.exists():check(read(seal)==content,'selection changed')
    else:obj(seal,content)
    obj(O/'progress.json',dict(phase='complete',done=18,total=18,updated=stamp(),training_id=runid,selection_sha256=digest(seal),seconds=time.monotonic()-start))
    say('VALIDATED',chosen,'selection',digest(seal))
if __name__=='__main__':
    with lock('train_six_512'):
        main()
