"""Paired analysis. Usage: python summarize_color.py ML_BIRD color_predictions.npz prototypes.csv out"""
from pathlib import Path
import sys, os, json, gzip, csv
for k in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import numpy as np
repo,predfile,centroids,out=map(Path,sys.argv[1:5])
v=repo/'v2'
out.mkdir(exist_ok=True,parents=True)
def write(name,data):
    with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
def readnp(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)
A=readnp(v/'results/main/predictions.npz')
B=readnp(v/'results/mixed_control/control_predictions.npz')
Z=readnp(predfile)
conds=['no_R','no_G','no_B','rot_control','rot_plus120','rot_minus120','shuffle8','tint_true','tint_other']
assert list(Z['views'])==[x+'_'+q for x in conds for q in ['same','cross']]
assert list(Z['methods'])==['ERM','MixedERM','GroupDRO','DFR']
assert list(A['methods'])==['ERM','GroupDRO','DFR']
assert Z['prediction'].shape==(2,4,3,18,2802) and Z['prediction'].min()>=0 and Z['prediction'].max()<20
for key in ['labels','index','models','seeds']:
    assert np.array_equal(A[key],B[key]) and np.array_equal(A[key],Z[key])
for old in (A,B):assert list(old['views'][:3])==['original','same','cross']
fg=json.load(gzip.open(v/'frozen/manifest.json.gz'))
src=json.load(gzip.open(v/'frozen/sources.json.gz'))
rr=[r for r in fg if r['split']=='test']
assert all(r['photo']==src[r['index']]['photo'] for r in rr)
assert np.array_equal(Z['index'],[r['index'] for r in rr])
y=Z['labels']; t=np.array([r['cross_y'] for r in rr]);n=len(y)
assert np.all(y!=t) and np.array_equal(y,[r['y'] for r in rr])
credit=np.array([src[r['index']]['author'] for r in rr])
donor=np.array([r['cross'] for r in rr])
with centroids.open(encoding='utf-8-sig') as fp:cs=list(csv.DictReader(fp))
assert [int(row['label']) for row in cs]==list(range(20))
uv=np.array([[float(row['u']),float(row['v'])] for row in cs])
distances=np.linalg.norm(uv[:,None]-uv[None,:],axis=-1)
threshold=np.median(distances[np.triu_indices(20,1)])
sep=distances[y,t]
def mean(x):return round(100*float(np.mean(x)),7)
def report(a,ref):
    # shape: 3 seeds x 2 scenes x N
    s,c=a[:,0],a[:,1]
    return dict(Same=mean(s==y), Cross=mean(c==y), Gap=mean((s==y).astype(int)-(c==y)),
                Both=mean((s==y)&(c==y)), Flip=mean(s!=c),
                Changed_same=mean(s!=ref[:,0]),Changed_cross=mean(c!=ref[:,1]),
                Changed_pooled=mean(a!=ref), Target_pooled=mean(a==t),
                Target_same=mean(s==t),Target_cross=mean(c==t), Accuracy_pooled=mean(a==y))
def pack(p,ref,sel):
    w,base=p[...,sel],ref[...,sel]
    y0=y[sel]; t0=t[sel]
    return dict(n=int(sel.sum()),acc_y=mean(base==y0),acc_t=mean(w==y0),
                delta_acc=mean((w==y0).astype(int)-(base==y0)),
                target_y=mean(base==t0),target_t=mean(w==t0),
                delta_target=mean((w==t0).astype(int)-(base==t0)),
                target_enter=int(np.sum((base!=t0)&(w==t0))),
                target_leave=int(np.sum((base==t0)&(w!=t0))),
                change=mean(w!=base))
allrows=[];byseed=[];palette=[];species=[];example=[];effects={};pseed=[]
for mi,model in enumerate(Z['models']):
 for ai,method in enumerate(Z['methods']):
    base=B['prediction'][mi] if ai==1 else A['prediction'][mi,list(A['methods']).index(method)]
    assert base.shape[0]==3
    data={'Full':base[:,1:3]}
    for j,cond in enumerate(conds):data[cond]=Z['prediction'][mi,ai,:,2*j:2*j+2]
    for cond,p in data.items():
        if cond in ('rot_plus120','rot_minus120'):ref='rot_control'
        elif cond=='tint_other':ref='tint_true'
        else:ref='Full'
        b=data[ref]
        info=dict(model=model,method=method,condition=cond,reference=ref)
        allrows.append(dict(**info,**report(p,b)))
        for si,seed in enumerate(Z['seeds']):byseed.append(dict(**info,seed=seed,**report(p[si:si+1],b[si:si+1])))
        example.append(dict(**info,Same_hits=int((p[:,0,877]==y[877]).sum()),Cross_hits=int((p[:,1,877]==y[877]).sum())))
        if cond in ['Full','tint_true']:continue
        for what,arr in [('accuracy',(p==y).astype(float)-(b==y)),('change',p!=b),('target',(p==t).astype(float)-(b==t))]:
            for k,sel in [('both',slice(None)),('same',slice(0,1)),('cross',slice(1,2))]:
                if cond!='tint_other' and (k!='both' or what=='target'):continue
                effects[model,method,cond,ref,k,what]=arr[:,sel,:].mean((0,1))*100
    p,b=data['tint_other'],data['tint_true']
    info=dict(model=model,method=method)
    for group,sel in [('all',np.ones(n,bool)),('near',sep<=threshold),('far',sep>threshold)]:
        for sc,sl in [('both',slice(None)),('same',slice(0,1)),('cross',slice(1,2))]:
            palette.append(dict(**info,group=group,scene=sc,**pack(p[:,sl],b[:,sl],sel)))
    for si,seed in enumerate(Z['seeds']):
        pseed.append(dict(**info,seed=seed,**pack(p[si:si+1],b[si:si+1],np.ones(n,bool))))
    for role,axis in [('alternative',t),('foreground',y)]:
        for k in range(20):
            species.append(dict(**info,role=role,label=k,**pack(p,b,axis==k)))
def bootstrap(ids):
    _,inv=np.unique(ids,return_inverse=True); k=inv.max()+1
    mat=np.array([np.bincount(inv,weights=w) for w in effects.values()]+[np.bincount(inv)]).T
    rng=np.random.default_rng(20261229)
    vals=np.concatenate([rng.multinomial(k,np.ones(k)/k,size=250)@mat for _ in range(40)])
    return np.percentile(vals[:,:-1]/vals[:,[-1]],[2.5,97.5],axis=0).T
cis=[]
for (key,e),u,b in zip(effects.items(),bootstrap(credit),bootstrap(donor)):
    cis.append(dict(zip(['model','method','condition','reference','scene','metric','point','credit_lo','credit_hi','donor_lo','donor_hi'],[*key,*[round(float(q),7) for q in (np.mean(e),*u,*b)]])))
for k,r in [('metrics',allrows),('seeds',byseed),('tint',palette),('tint_by_species',species),('tint_by_seed',pseed),('paired_intervals',cis),('heron_example',example)]:write(k,r)
(out/'settings.json').write_text(json.dumps(dict(train_median_uv=float(threshold),n_near=int((sep<=threshold).sum()),n_far=int((sep>threshold).sum()),n_credits=int(len(set(credit))),n_cross_crops=int(len(set(donor))),draws=10000,seed=20261229,numpy=np.__version__,new_decisions=int(Z['prediction'].size)),indent=2),encoding='utf8')
print('Predictions:',Z['prediction'].size,'photos:',len(y),'conditions:',len(allrows),'median separation',threshold)
for a in palette:
    if a['group']=='all' and a['scene']=='both': print(a)
