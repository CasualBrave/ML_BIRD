"""Independently audit the saved intervention metrics using per-seed integer counts."""
from pathlib import Path
import sys, csv
import numpy as np
folder=Path(sys.argv[1])
def read(name):
    with (folder/name).open(encoding='utf8') as stream:return list(csv.DictReader(stream))
z=np.load(folder/'interventions.npz',allow_pickle=False)
pred=z['prediction']
assert len(np.unique(z['index']))==2802 and pred.shape==(2,4,3,12,2802)
assert pred.dtype==np.uint8 and pred.max()<20
main=read('summary.csv')
assert len(main)==48 and len(read('by_seed.csv'))==144 and len(read('by_size.csv'))==192
assert len(read('paired_differences.csv'))==128
assert not any(np.array_equal(pred[:,:,:,u,:],pred[:,:,:,v,:]) for u in range(12) for v in range(u))
pairs={'BG-gray':(0,1),'Bird-gray':(2,3),'All-gray':(4,5),'256':(7,8),'128':(10,11)}
count=0
for row in main:
    c=row['condition']
    if c=='Full': continue
    m=list(z['models']).index(row['model'])
    a=list(z['methods']).index(row['method'])
    i,j=pairs[c]
    vals=dict(Same=0,Cross=0,Both=0,Flip=0)
    if c in ('256','128'):vals['Original']=0
    for s in range(3):
        p=pred[m,a,s]
        l=p[i]==z['labels'];r=p[j]==z['labels']
        vals['Same']+=np.count_nonzero(l)
        vals['Cross']+=np.count_nonzero(r)
        vals['Both']+=np.count_nonzero(np.logical_and(l,r))
        vals['Flip']+=np.count_nonzero(p[i]!=p[j])
        if 'Original' in vals:vals['Original']+=np.count_nonzero(p[i-1]==z['labels'])
    vals['Gap']=vals['Same']-vals['Cross']
    for k,x in vals.items():
        assert abs(float(row[k])-100*x/8406)<1e-6
        count+=1
print(count,'percentage summaries agree with independent counts.')
