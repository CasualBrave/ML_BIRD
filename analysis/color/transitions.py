"""Describe paired changes and test whether one class drives the pooled result.
Usage: python transitions.py ML_BIRD PATH_TO_color_predictions.npz results/color
"""
import csv, json, gzip, sys
from pathlib import Path
import numpy as np
repo,pred,out=map(Path,sys.argv[1:4])
with np.load(pred,allow_pickle=False) as f: data=dict(f)
with gzip.open(repo/'v2/frozen/manifest.json.gz') as f:
    rows=[r for r in json.load(f) if r['split']=='test']
y=data['labels']
t=np.asarray([r['cross_y'] for r in rows])
assert np.array_equal(data['index'],[r['index'] for r in rows])
assert np.array_equal(y,[r['y'] for r in rows]) and np.all(y!=t)
assert list(data['views'][-4:])==['tint_true_same','tint_true_cross','tint_other_same','tint_other_cross']
with (out/'tint.csv').open(encoding='utf8') as f:
    original={(r['model'],r['method']):r for r in csv.DictReader(f) if r['group']=='all' and r['scene']=='both'}
table=[]
for m,model in enumerate(data['models']):
    for j,method in enumerate(data['methods']):
        a=data['prediction'][m,j,:,-4:-2,:]
        b=data['prediction'][m,j,:,-2:,:]
        assert a.shape==b.shape==(3,2,len(rows))
        def groups(p):
            return {'correct':p==y,'target':p==t,'other':(p!=y)&(p!=t)}
        first,last=groups(a),groups(b)
        for omit in [-1,*range(20)]:
            keep=(t!=omit)&(y!=omit)
            n=int(keep.sum())
            flow={s+'_to_'+d:int((i & k & keep).sum()) for s,i in first.items() for d,k in last.items()}
            assert sum(flow.values())==n*6
            inflow=flow['correct_to_target']+flow['other_to_target']
            outflow=flow['target_to_correct']+flow['target_to_other']
            correct=flow['target_to_correct']+flow['other_to_correct']-flow['correct_to_target']-flow['correct_to_other']
            alt=100*(inflow-outflow)/(6*n)
            acc=100*correct/(6*n)
            if omit==-1:
                ref=original[model,method]
                assert int(ref['target_enter'])==inflow and int(ref['target_leave'])==outflow
                assert abs(float(ref['delta_acc'])-acc)<1.e-6 and abs(float(ref['delta_target'])-alt)<1.e-6
            table.append(dict(model=model,method=method,excluded_label=('none' if omit==-1 else omit),
                n_photos=n,n_pairs=n*6,delta_target=round(alt,7),delta_accuracy=round(acc,7),**flow))
with (out/'transitions.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(table[0]))
    w.writeheader()
    w.writerows(table)
print('Checked',len(table),'pooled and leave-one-species-out transition tables.')
