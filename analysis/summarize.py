"""Summarize paired interventions. Python 3.11, NumPy. No network, no training."""
import os, csv, json, gzip, sys
from pathlib import Path
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
v=Path(sys.argv[1])/'v2'
z=np.load(sys.argv[2],allow_pickle=False)
dest=Path(sys.argv[3]);dest.mkdir(exist_ok=True,parents=True)
orig=np.load(v/'results/main/predictions.npz',allow_pickle=False)
mix=np.load(v/'results/mixed_control/control_predictions.npz',allow_pickle=False)
for key in ['models','seeds','index','labels']:
    assert np.array_equal(z[key],orig[key]) and np.array_equal(z[key],mix[key])
assert list(z['methods'])==['ERM','MixedERM','GroupDRO','DFR']
assert list(orig['methods'])==['ERM','GroupDRO','DFR']
assert list(z['views'])==['bg_gray_same','bg_gray_cross','bird_gray_same','bird_gray_cross','both_gray_same','both_gray_cross','r256_original','r256_same','r256_cross','r128_original','r128_same','r128_cross']
y=z['labels'];n=len(y)
assert n==2802 and z['prediction'].shape==(2,4,3,12,n)
assert z['prediction'].min()>=0 and z['prediction'].max()<20
meta=json.load(gzip.open(v/'frozen/manifest.json.gz')); sources=json.load(gzip.open(v/'frozen/sources.json.gz'))
rows=[r for r in meta if r['split']=='test']
assert np.array_equal([r['index'] for r in rows],z['index']) and np.array_equal(y,[r['y'] for r in rows])
author=[sources[x['index']]['author'] for x in rows]
donor=[r['cross'] for r in rows]
donor_y=np.array([r['cross_y'] for r in rows])
assert np.all(y!=donor_y)
area=orig['area']
out=[];seeds=[];subs=[];deltas={};cases=[]
def stats(p):
    same,cross=p[:,-2],p[:,-1]
    s,c=same==y,cross==y
    metrics=dict(Same=s,Cross=c,Gap=s.astype(int)-c,Both=s&c,Flip=same!=cross,Donor=cross==donor_y)
    if p.shape[1]==3:metrics['Original']=p[:,0]==y
    return metrics
def avg(s):return round(float(s.mean()*100),7)
def write(name,records):
    with (dest/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
for mi,m in enumerate(z['models']):
 for ai,method in enumerate(z['methods']):
    if ai==1: base=mix['prediction'][mi]
    else: base=orig['prediction'][mi,list(orig['methods']).index(method),:,:3]
    x=z['prediction'][mi,ai]
    data={'Full':base,'BG-gray':x[:,:2],'Bird-gray':x[:,2:4],'All-gray':x[:,4:6],'256':x[:,6:9],'128':x[:,9:12]}
    scores=stats(base)
    for key,p in data.items():
        t=stats(p);prefix=dict(model=m,method=method,condition=key)
        t['Cross_changed']=p[:,-1]!=base[:,-1]
        t['Same_changed']=p[:,-2]!=base[:,-2]
        out.append(dict(**prefix,**{k:avg(a) for k,a in t.items()}))
        for j,id_ in enumerate(z['seeds']):
            seeds.append(dict(**prefix,seed=id_,**{k:avg(a[j]) for k,a in t.items()}))
        for l,h in [(0,.05),(.05,.10),(.10,.20),(.20,1.01)]:
            sel=(area>=l)&(area<h)
            subs.append(dict(**prefix,min_area=l,n=sel.sum(),**{k:avg(a[:,sel]) for k,a in t.items()}))
        cases.append(dict(**prefix,same_hits=t['Same'][:,877].sum(),cross_hits=t['Cross'][:,877].sum()))
        if key!='Full' and ai in (0,2):
            for metric in scores:
                if metric not in t:continue
                deltas[m,method,key,metric]=(t[metric].mean(0)-scores[metric].mean(0))*100
write('summary.csv',out);write('by_seed.csv',seeds);write('by_size.csv',subs);write('case877.csv',cases)
def ci(keys):
    _,groups=np.unique(keys,return_inverse=True)
    k=groups.max()+1
    M=np.stack([np.bincount(groups,weights=r) for r in deltas.values()]+[np.bincount(groups)],axis=1)
    rng=np.random.default_rng(20261226)
    z=np.vstack([rng.multinomial(k,np.full(k,1/k),size=500)@M for _ in range(20)])
    return np.percentile(z[:,:-1]/z[:,[-1]],[2.5,97.5],axis=0).T
res=[]
for (key,row),u,b in zip(deltas.items(),ci(author),ci(donor)):
    res.append(dict(zip(('model','method','condition','metric','difference_pp','photo_credit_low','photo_credit_high','cross_crop_low','cross_crop_high'),[*key,*[round(float(x),6) for x in (row.mean(),*u,*b)]])))
write('paired_differences.csv',res)
print('Checked',n,'test photos and',z['prediction'].size,'new decisions across',len(out),'summary rows.')
for r in out:
    if r['method'] in ('ERM','GroupDRO'):
        print(r['model'],r['method'],r['condition'],' '.join(f"{r.get(k,float('nan')):.2f}" for k in ('Original','Same','Cross','Gap','Both','Flip','Donor','Cross_changed')))
