"""Recompute the paired analyses in Sections 5.3 and 6.2.2 and Appendix D.

From the ML_BIRD repository root (Python 3.11, NumPy 1.25.2):

    python analysis/review_controls.py . review_check

The first argument is the ML_BIRD root. The second is the output directory.
The script reads the saved V2 predictions and metadata directly. It requires
no images, model fitting, GPU or prior run of v2/replay.py.

It writes or replaces four CSV files in the output directory:
    matched_weights.csv   Paired accuracy differences and bootstrap intervals
    control_scores.csv    Results for the weighting and sampling controls
    donor_errors.csv      Predictions of the background donor species
    species_scores.csv    Same, Cross, Gap and Flip by species

To run from the separate paper source folder beside ML_BIRD, use:
    python analysis/review_controls.py ../ML_BIRD review_check
"""
from pathlib import Path
import csv,gzip,json,sys,os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
repo=Path(sys.argv[1])/'v2'
dst=Path(sys.argv[2])
dst.mkdir(exist_ok=True,parents=True)
def frozen(name):
    with gzip.open(repo/'frozen'/(name+'.json.gz')) as f:return json.load(f)
def save(name,rows):
    with (dst/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
src=frozen('sources'); rows=frozen('manifest')
z=np.load(repo/'results/main/predictions.npz',allow_pickle=False)
q=np.load(repo/'supplement/equal_views_joint/predictions.npz',allow_pickle=False)
for k in ['labels','index','seeds']:assert np.array_equal(z[k],q[k])
assert list(q['views'])==list(z['views'][:3])==['original','same','cross']
assert list(z['methods'])==['ERM','GroupDRO','DFR']
y=z['labels']; indices=z['index']; assert len(y)==2802
assert np.array_equal(indices,[r['index'] for r in rows if r['split']=='test'])
assert np.array_equal(y,[rows[i]['y'] for i in indices])
t=np.array([rows[i]['cross_y'] for i in indices]);assert (y!=t).all()
credits=np.array([src[i]['author'] for i in indices])
donors=np.array([rows[i]['cross'] for i in indices])
assert len(set(credits))==341 and len(set(donors))==350
def avg(a):return round(float(a.mean())*100,7)
def worst(pred):
    acc=pred==y
    grouped=np.array([acc[:,:,y==j].mean(axis=-1) for j in range(20)])
    return avg(grouped.min(axis=(0,2)))
stats=[];scores=[];associations=[];effects={};species=[]
for mi,k in enumerate(z['models']):
    for ai,method in enumerate(['ERM','GroupDRO']):
        p=z['prediction'][mi,ai,:,:3]
        assert np.array_equal(q[k+'_'+method],p)
        errors=p[:,2]!=y
        target=p[:,2]==t
        assert (target<=errors).all()
        associations.append(dict(model=k,method=method,pairs=int(errors.size),errors=int(errors.sum()),
            donor_hits=int(target.sum()),all_pct=avg(target),among_errors_pct=avg(target[errors])))
        for j in range(20):
            keep=y==j
            a,b=p[:,1,keep],p[:,2,keep]; yy=y[keep]
            species.append(dict(model=k,method=method,label=j,photos=int(keep.sum()),same=avg(a==yy),
                cross=avg(b==yy),gap=avg((a==yy).astype(int)-(b==yy)),flip=avg(a!=b)))
    for method in ['GroupDRO','Mixed111','DRO111','AllOnce']:
        p=q[k+'_'+method]; h=p==y
        scores.append(dict(model=k,method=method,original=avg(h[:,0]),same=avg(h[:,1]),
            cross=avg(h[:,2]),both=avg(h[:,1]&h[:,2]),flip=avg(p[:,1]!=p[:,2]),worst=worst(p)))
    for f,g in [('DRO111','Mixed111'),('GroupDRO','MixedERM'),('GroupDRO','Mixed111'),('Mixed111','MixedERM')]:
        diff=((q[k+'_'+f]==y).astype(float)-(q[k+'_'+g]==y)).mean(axis=0)
        for j,view in enumerate(['Original','Same','Cross']):effects[k,f,g,view]=diff[j]*100
def intervals(ids):
    _,group=np.unique(ids,return_inverse=True);n=group.max()+1
    m=np.column_stack([np.bincount(group,weights=x) for x in effects.values()]+[np.bincount(group)])
    rng=np.random.default_rng(20261226)
    totals=np.vstack([rng.multinomial(n,np.ones(n)/n,size=500)@m for _ in range(20)])
    return np.percentile(totals[:,:-1]/totals[:,[-1]],[2.5,97.5],axis=0).T
for (key,point),c,d in zip(effects.items(),intervals(credits),intervals(donors)):
    stats.append(dict(zip(['model','method','reference','view','difference_pp','credit_lo','credit_hi','donor_lo','donor_hi'],
        [*key,*[round(float(v),7) for v in [point.mean(),*c,*d]]])))
save('matched_weights',stats);save('control_scores',scores)
save('donor_errors',associations);save('species_scores',species)
for r in stats:
    if r['method']=='DRO111' or (r['method']=='Mixed111' and r['view']=='Cross'):print(r)
for r in associations:print(r)
for r in species:
    if r['label']==13:print(r)
