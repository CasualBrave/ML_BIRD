"""Check the primary tint interval endpoints from integer paired counts.
Uses the exact multinomial draw order in the project. Run with Python 3.11
and NumPy 1.25.2. See the top-level README for the arguments.
"""
import csv,gzip,json,sys,os
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import numpy as np
repo,path,out=map(Path,sys.argv[1:4])
def frozen(n):
    with gzip.open(repo/'v2/frozen'/(n+'.json.gz')) as f:
        return json.load(f)
docs=frozen('sources')
rows=[r for r in frozen('manifest') if r['split']=='test']
y=np.array([r['y'] for r in rows])
t=np.array([r['cross_y'] for r in rows])
with np.load(path,allow_pickle=False) as z:
    assert list(z['views'][-4:])==['tint_true_same','tint_true_cross','tint_other_same','tint_other_cross']
    assert np.array_equal(y,z['labels'])
    enc=z['models'].tolist()
    methods=z['methods'].tolist()
    a=z['prediction'][:,:,:,-4:-2,:]
    b=z['prediction'][:,:,:,-2:,:]
v={}
for k,model in enumerate(enc):
    for j,head in enumerate(methods):
        for tag,ref in [('accuracy',y),('target',t)]:
            v[model,head,tag]=np.sum(b[k,j]==ref,axis=(0,1))-np.sum(a[k,j]==ref,axis=(0,1))
        v[model,head,'change']=np.sum(a[k,j]!=b[k,j],axis=(0,1))
with (out/'paired_intervals.csv').open(encoding='utf8') as f:
    ci={(r['model'],r['method'],r['metric']):r for r in csv.DictReader(f) if r['condition']=='tint_other' and r['scene']=='both'}
assert len(ci)==len(v)==24
total=0
for name,ids in [('credit',[docs[r['index']]['author'] for r in rows]),('donor',[r['cross'] for r in rows])]:
    which={k:i for i,k in enumerate(sorted(set(ids)))}
    k=len(which)
    agg=np.zeros((k,len(v)+1),dtype=np.int64)
    for i,cluster in enumerate(ids):
        agg[which[cluster]] += [6]+[u[i] for u in v.values()]
    weights=np.random.default_rng(20261229).multinomial(k,np.full(k,1./k),size=10000)
    counts=weights @ agg
    raw=100.*counts[:,1:]/counts[:,0:1]
    ordered=np.sort(raw,axis=0)
    for side,p in [('lo',.025),('hi',.975)]:
        x=p*(len(ordered)-1)
        lo=int(x)
        values=ordered[lo]+(x-lo)*(ordered[lo+1]-ordered[lo])
        for key,est in zip(v,values):
            assert abs(float(ci[key][name+'_'+side])-est)<1e-6,(key,name,side,est)
            total+=1
print('Recomputed',total,'pooled tint endpoints using independent integer counts, grouped by credit and donor.')
