"""Independent integer-count check for completed paired color experiments.
python -B check_metrics.py ML_BIRD color_predictions.npz RESULTS_DIRECTORY
Requires Python 3.11 and NumPy. Writes no files. Does not replicate bootstrap draws.
"""
from pathlib import Path
import csv, gzip, itertools, json, math, sys
import numpy as np

if not __debug__:
    raise RuntimeError('Run without -O to keep validation checks enabled')
v, pred_file, result = map(Path, sys.argv[1:4])
v = v/'v2'
def archive(p):
    with np.load(p, allow_pickle=False) as a:
        return dict(a)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def table(name, keys, expected):
    rows = read(result/(name+'.csv'))
    lookup = {tuple(r[k] for k in keys.split()):r for r in rows}
    assert len(rows)==len(lookup)==expected, (name,len(rows),len(lookup))
    return lookup
def frozen(name):
    with gzip.open(v/'frozen'/(name+'.json.gz')) as f:
        return json.load(f)
checks = 0
def check(row, **values):
    global checks
    for k, x in values.items():
        actual = row[k]
        if isinstance(x,str):
            assert actual == x, (row,k,x)
        else:
            assert abs(float(actual)-float(x)) < 1e-6, (row,k,x)
        checks += 1

z=archive(pred_file)
old=archive(v/'results/main/predictions.npz')
mixed=archive(v/'results/mixed_control/control_predictions.npz')
heads=archive(v/'frozen/heads.npz')
conds='no_R no_G no_B rot_control rot_plus120 rot_minus120 shuffle8 tint_true tint_other'.split()
scenes=['same','cross']
views=[c+'_'+s for c in conds for s in scenes]
p=z['prediction']
assert p.shape==(2,4,3,18,2802) and p.dtype==np.uint8 and p.max()<20
assert list(z['views'])==views
assert list(z['methods'])==['ERM','MixedERM','GroupDRO','DFR']
for name in ('models','methods','seeds'):
    assert np.array_equal(heads[name],z[name])
for a in (old,mixed):
    for name in ('index','labels','seeds','models'):
        assert np.array_equal(a[name],z[name])
    assert list(a['views'][:3])==['original','same','cross']

rows=[r for r in frozen('manifest') if r['split']=='test']
bank=frozen('background_donors')
src=frozen('sources')
n=len(rows)
assert np.array_equal(z['index'],[r['index'] for r in rows])
assert all(d['split']=='test' for r in rows for d in (bank[r['same']],bank[r['cross']]))
# Reconstruct the true and alternative species from donor metadata independently.
y=np.array([bank[r['same']]['y'] for r in rows])
t=np.array([bank[r['cross']]['y'] for r in rows])
assert np.all(t!=y) and np.array_equal(z['labels'],y)
assert np.array_equal(y,[r['y'] for r in rows]) and np.array_equal(t,[r['cross_y'] for r in rows])
assert set(y)==set(t)==set(range(20)) and len(set(z['index']))==n==2802
settings=json.loads((result/'settings.json').read_text('utf8'))
check(settings,new_decisions=p.size,n_cross_crops=len(set(r['cross'] for r in rows)),
      n_credits=len(set(src[r['index']]['author'] for r in rows)),draws=10000,seed=20261229)
# If centroids are packaged nearby, independently re-create the near/far split.
roots=(result,result.parent,result.parent/'analysis',Path(__file__).resolve().parent,
       Path(__file__).resolve().parents[1],Path(__file__).resolve().parents[2])
proto=next((d/f for d in roots for f in ('prototypes.csv','prototypes/prototypes.csv',
           'analysis/prototypes/prototypes.csv') if (d/f).is_file()),None)
groups={'all':np.arange(n)}
if proto:
    coords={int(r['label']):(float(r['u']),float(r['v'])) for r in read(proto)}
    distances=sorted(math.dist(coords[i],coords[j]) for i,j in itertools.combinations(range(20),2))
    threshold=(distances[94]+distances[95])/2
    near=np.fromiter((math.dist(coords[i],coords[j])<=threshold for i,j in zip(y,t)),bool)
    groups.update(near=np.flatnonzero(near),far=np.flatnonzero(~near))
    check(settings,train_median_uv=threshold,n_near=near.sum(),n_far=(~near).sum())
else:
    print('No nearby prototypes.csv: only the near/far split will be checked by pooling counts.')

main=table('metrics','model method condition',80)
seedtab=table('seeds','model method condition seed',240)
examples=table('heron_example','model method condition',80)
pal=table('tint','model method group scene',72)
tax=table('tint_by_species','model method role label',320)
run=table('tint_by_seed','model method seed',24)
ci=table('paired_intervals','model method condition reference scene metric',184)
def hits(u,v):
    return int(np.count_nonzero(u==v))
def pct(num,den):
    return num*100/den

def measure(pair,ref,which):
    # For each seed, count hits and paired decisions using integer contingency tables.
    ns=n*len(which)
    same=cross=both=agree=alt_s=alt_c=keep_s=keep_c=0
    for j in which:
        s,c=pair[j]
        same+=hits(s,y);cross+=hits(c,y)
        agree+=int(np.trace(np.bincount(20*s.astype(int)+c,minlength=400).reshape(20,20)))
        both+=hits(s[s==c],y[s==c])
        alt_s+=hits(s,t);alt_c+=hits(c,t)
        keep_s+=hits(s,ref[j,0]);keep_c+=hits(c,ref[j,1])
    d={'Same':same,'Cross':cross,'Both':both,'Gap':same-cross,'Flip':ns-agree,
       'Target_same':alt_s,'Target_cross':alt_c,'Changed_same':ns-keep_s,
       'Changed_cross':ns-keep_c,'Changed_pooled':ns-(keep_s+keep_c)/2,
       'Target_pooled':(alt_s+alt_c)/2,'Accuracy_pooled':(same+cross)/2}
    return {k:pct(c,ns) for k,c in d.items()}

def audit_tint(row,idx,axes=(0,1),seeds=(0,1,2)):
    den=len(idx)*len(axes)*len(seeds)
    aa=ab=ta=tb=same=retained=0
    for k,u in itertools.product(seeds,axes):
        a,b=data['tint_true'][k,u,idx],data['tint_other'][k,u,idx]
        aa+=hits(a,y[idx]); ab+=hits(b,y[idx])
        ta+=hits(a,t[idx]); tb+=hits(b,t[idx])
        same+=hits(a,b); retained+=hits(a[a==b],t[idx][a==b])
    check(row,n=len(idx),acc_y=pct(aa,den),acc_t=pct(ab,den),target_y=pct(ta,den),
          target_t=pct(tb,den),delta_acc=pct(ab-aa,den),delta_target=pct(tb-ta,den),
          target_leave=ta-retained,target_enter=tb-retained,change=pct(den-same,den))

refs={'rot_plus120':'rot_control','rot_minus120':'rot_control','tint_other':'tint_true'}
for mi,model in enumerate(z['models']):
    for ai,method in enumerate(z['methods']):
        key=(str(model),str(method))
        original=(mixed['prediction'][mi] if method=='MixedERM' else
                  old['prediction'][mi,list(old['methods']).index(method)])
        data={'Full':original[:,1:3]}
        for cond in conds:
            data[cond]=np.stack([p[mi,ai,:,views.index(cond+'_'+s),:] for s in scenes],axis=1)
        for name,pair in data.items():
            refname=refs.get(name,'Full')
            ref=data[refname]
            ck=(*key,name)
            check(main[ck],reference=refname,**measure(pair,ref,range(3)))
            for j,seed in enumerate(z['seeds']):
                check(seedtab[(*ck,str(seed))],reference=refname,**measure(pair,ref,[j]))
            check(examples[ck],reference=refname,Same_hits=hits(pair[:,0,877],y[877]),
                  Cross_hits=hits(pair[:,1,877],y[877]))
            if name in ('Full','tint_true'):continue
            for scene,ix in [('both',[0,1]),('same',[0]),('cross',[1])]:
                if name!='tint_other' and scene!='both':continue
                den=n*3*len(ix)
                a,b=pair[:,ix,:],ref[:,ix,:]
                vals={'accuracy':hits(a,y)-hits(b,y),'change':den-hits(a,b)}
                if name=='tint_other':vals['target']=hits(a,t)-hits(b,t)
                for metric,value in vals.items():
                    row=ci[(*ck,refname,scene,metric)]
                    check(row,point=pct(value,den))
                    for col in ('credit','donor'):
                        assert -100<=float(row[col+'_lo'])<=float(row[col+'_hi'])<=100
        for sc,ix in [('both',[0,1]),('same',[0]),('cross',[1])]:
            for group,idx in groups.items():
                audit_tint(pal[(*key,group,sc)],idx,ix)
            full,near,far=[pal[(*key,g,sc)] for g in ('all','near','far')]
            assert int(near['n'])+int(far['n'])==n
            for k in ('target_enter','target_leave'):
                assert int(near[k])+int(far[k])==int(full[k])
            for k in ('acc_y','acc_t','delta_acc','target_y','target_t','delta_target','change'):
                check(full,**{k:sum(int(w['n'])*float(w[k]) for w in (near,far))/n})
        for j,seed in enumerate(z['seeds']):
            audit_tint(run[(*key,str(seed))],groups['all'],seeds=[j])
        for role,axis in [('foreground',y),('alternative',t)]:
            for k in range(20):
                audit_tint(tax[(*key,role,str(k))],np.flatnonzero(axis==k))
print('Independent audit passed:',checks,'values,',p.size,'decisions,',len(tax),
      'species rows and',len(ci),'interval point estimates. Endpoints checked for bounds only.')
