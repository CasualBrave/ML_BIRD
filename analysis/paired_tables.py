"""Recompute descriptive tables from saved V2 predictions. No model fitting."""
import gzip
import json
from collections import Counter
from pathlib import Path
import sys
import numpy as np

base = Path(sys.argv[1]) / 'v2'
def read(name):
    with gzip.open(base / 'frozen' / (name + '.json.gz'), 'rt', encoding='utf8') as f:
        return json.load(f)

rows, src = read('manifest'), read('sources')
z = np.load(base / 'results/main/predictions.npz', allow_pickle=False)
idx, y, area = z['index'], z['labels'], z['area']
assert list(z['methods'][:2]) == ['ERM', 'GroupDRO']
assert all(r['photo'] == s['photo'] and r['index'] == i
           for i, (r, s) in enumerate(zip(rows, src)))
authors = np.array([s['author'] for s in src[:len(rows)]])
splits = np.array([r['split'] for r in rows])
assert np.array_equal(idx, np.where(splits == 'test')[0])
assert np.array_equal(y, [rows[t]['y'] for t in idx])
train_counts = Counter(authors[splits == 'train'])
test = authors[idx]
freq = np.array([train_counts[a] for a in test])
assert np.array_equal(freq == 0, ~np.isin(test, authors[splits != 'test']))
def fmt(*scores):
    return ' '.join(f'{100*x:.2f}' for x in scores)

for model, raw in zip(z['models'], z['prediction']):
    print(model, z['views'])
    erm, dro = raw[:2]
    a, b = erm == y, dro == y
    print('View, corrected, lost, pp change')
    for k in range(3):
        n = (b[:, k] & ~a[:, k]).sum()
        m = (a[:, k] & ~b[:, k]).sum()
        print(z['views'][k], n, m, fmt((n-m) / a[:, k].size))
    print('Train frequency floor, credits, photos, Original, Cross')
    for l,h in [(0,1),(1,10),(10,100),(100,np.inf)]:
        s = (freq >= l) & (freq < h)
        print(l, len(set(test[s])), s.sum(), fmt(a[:,0,s].mean(),a[:,2,s].mean()))
    keep = ~np.isin(test, [name for name, _ in Counter(test).most_common(2)])
    print('Without two largest credits', keep.sum(), fmt(b[:,2,keep].mean()-a[:,2,keep].mean()))
    print('Area floor, photos, Original, Same, Cross, Flip, Cross gain')
    for l,h in [(0,.05),(.05,.1),(.1,.2),(.2,1.01)]:
        s = (area >= l) & (area < h)
        print(l, s.sum(), fmt(*(a[:,k,s].mean() for k in range(3)),
                              (erm[:,1,s] != erm[:,2,s]).mean(),
                              b[:,2,s].mean()-a[:,2,s].mean()))
    print('Method, blur condition, Same, Cross, Flip')
    for method, pred in zip(z['methods'][:2],raw[:2]):
        for k, region in [(1,'none'),(4,'background'),(7,'bird')]:
            x1,x2 = pred[:,k], pred[:,k+1]
            print(method, region, fmt((x1==y).mean(), (x2==y).mean(), (x1!=x2).mean()))
