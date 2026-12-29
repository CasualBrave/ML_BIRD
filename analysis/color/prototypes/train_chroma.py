"""Train-only chroma centroids for background crops and held-out donor check.
Example:
    python train_chroma.py PATH_TO_ML_BIRD PATH_TO_ML_BIRD_V2 OUTPUT_DIR
    python train_chroma.py PATH_TO_ML_BIRD PATH_TO_SUMS_NPZ OUTPUT_DIR --from-sums
No training of neural networks, downloads or writes in the source directories.
"""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('repo', type=Path)
parser.add_argument('data', type=Path)
parser.add_argument('out', type=Path)
parser.add_argument('--from-sums',action='store_true',help='Read the archived per-crop RGB sums instead of local images.')
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
f = args.repo / 'v2/frozen'
meta = json.loads((f/'dataset.json').read_text('utf8'))
donors = json.load(gzip.open(f/'background_donors.json.gz'))
assert len(donors) == 1065 and all(r['bank_id']==j for j,r in enumerate(donors))
if not args.from_sums:
    bank = np.load(args.data/'run/feature_512_a/bank512.npy', mmap_mode='r', allow_pickle=False)
    assert bank.dtype == np.uint8 and bank.shape == (1065,512,512,3)
idx = {s: np.array([i for i,r in enumerate(donors) if r['split']==s]) for s in ['train','test']}
assert len(idx['train']) == 339 and len(idx['test']) == 350
sel = np.concatenate(list(idx.values()))
assert all(len({donors[j][key] for j in sel}) == len(sel) for key in ['photo','obs'])
# The mean of each channel is its integer sum divided by 512**2.
# Retain only these sums and bank row numbers, never the source pixels.
if args.from_sums:
    with np.load(args.data, allow_pickle=False) as archive:
        assert np.array_equal(archive['bank_id'],sel)
        sums=archive['rgb_sum']
    assert sums.shape==(len(sel),3) and sums.dtype==np.uint32
    assert (sums <= 255*512**2).all()
else:
    sums=np.empty((len(sel),3),dtype=np.uint32)
    for i,j in enumerate(sel):
        rgb=bank[j]
        assert hashlib.sha256(rgb).hexdigest()==donors[j]['rgb_sha256']
        sums[i]=rgb.sum(axis=(0,1),dtype=np.uint32)
    np.savez_compressed(args.out/'donor_rgb_sums.npz',bank_id=sel,rgb_sum=sums)
means=dict(zip(sel,sums.astype(np.float64)/512**2))
k = 20
def opponent(split):
    values=[]
    for j in idx[split]:
        r,g,b=map(float,means[j])
        y=.299*r+.587*g+.114*b
        values.append(((b-y)/1.772,(r-y)/1.402))
    lab=np.array([donors[j]['y'] for j in idx[split]])
    assert np.array_equal(np.unique(lab), np.arange(k))
    return np.array(values),lab
def centers(points,labels):
    return np.array([points[labels==j].mean(axis=0) for j in range(k)])
def distances(a,b):
    return np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)
def macro(hit,labels):
    return np.mean([hit[labels==j].mean() for j in range(k)])
tr,yt=opponent('train')
mu=centers(tr,yt)
pair=distances(mu,mu)
sep=pair[np.triu_indices(k,1)]
nn=pair.copy()
np.fill_diagonal(nn,np.inf)
te,ye=opponent('test')
dist=distances(te,mu)
pred=dist.argmin(1)
assert np.all((dist==dist.min(1)[:,None]).sum(1)==1)
hit=ye==pred
in_train=distances(tr,mu)[np.arange(len(tr)),yt]
print('train centers',mu.round(4),flush=True)
print('Test donor macro, micro, count',macro(hit,ye),hit.mean(),int(hit.sum()),len(hit), flush=True)
print('Median train distance to own centroid, nearest center separation, pairwise separation and min/max',np.median(in_train),np.median(nn.min(1)),np.median(sep),sep.min(),sep.max(),flush=True)

# Independent algebraic check using the RGB to U,V projection at pixel level.
for j in ([] if args.from_sums else [0,33,142,338]):
    i=idx['train'][j]
    r,g,b=np.moveaxis(bank[i].astype('f8'),-1,0)
    y=.299*r+.587*g+.114*b
    assert np.allclose(tr[j],[((b-y)/1.772).mean(),((r-y)/1.402).mean()],rtol=0,atol=1e-11)

SEED=20261229
REPS=10000
rng=np.random.default_rng(SEED)
tr_groups=[np.flatnonzero(yt==j) for j in range(k)]
te_groups=[np.flatnonzero(ye==j) for j in range(k)]
weights=1/(k*np.bincount(ye)[ye])
assert np.isclose(macro(hit,ye),weights@hit)
# Shuffle predictions relative to fixed Test labels, preserving all label counts.
perm=np.array([weights@(rng.permutation(pred)==ye) for _ in range(REPS)])
p_perm=float((1+(perm>=weights@hit-1e-12).sum())/(REPS+1))
# Stratify by species. Refitting and evaluating each draw propagates finite
# donor variation in the training prototypes as well as in the Test crops.
fit_scores=[]
fixed_scores=[]
drifts=[]
for _ in range(REPS//100):
    centers_b=np.stack([tr[rng.choice(g,size=(100,len(g)))].mean(1) for g in tr_groups],1)
    drifts.extend(np.linalg.norm(centers_b-mu,axis=2))
    pred_b=(np.square(centers_b[:,None,:,0]-te[None,:,None,0])+
            np.square(centers_b[:,None,:,1]-te[None,:,None,1])).argmin(-1)
    picks=np.concatenate([rng.choice(g,size=(100,len(g))) for g in te_groups],1)
    wb=weights[picks]
    fit_scores.extend(((np.take_along_axis(pred_b,picks,axis=1)==ye[picks])*wb).sum(1))
    fixed_scores.extend((hit[picks]*wb).sum(1))
def ci_pct(a):
    return np.round(np.percentile(a,[2.5,97.5])*100,6).tolist()
def export(name,records):
    with (args.out/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
drifts=np.asarray(drifts)
export('prototypes.csv',[
    dict(label=j,species=meta['names'][j],train_crops=len(tr_groups[j]),
         u=round(mu[j,0],10),v=round(mu[j,1],10),
         closest_label=int(nn[j].argmin()),closest_uv_distance=round(nn[j].min(),8),
         median_train_radius=round(float(np.median(in_train[yt==j])),8),
         median_bootstrap_shift=round(float(np.median(drifts[:,j])),8),
         test_crops=len(te_groups[j]),test_correct=int(hit[ye==j].sum()),
         test_recall_pct=round(100*hit[ye==j].mean(),6)) for j in range(k)])
export('pairwise.csv',[dict(first=j,second=l,uv_distance=round(pair[j,l],8))
                       for j in range(k) for l in range(j+1,k)])
res=dict(train_crops=len(tr), test_crops=len(te), species=k, test_correct=int(hit.sum()),
         macro_accuracy_pct=round(macro(hit,ye)*100,6),
         micro_accuracy_pct=round(hit.mean()*100,6),uniform_guess_pct=100/k,
         min_pair_distance=float(sep.min()),max_pair_distance=float(sep.max()),
         median_pair_distance=float(np.median(sep)),
         median_own_train_distance=float(np.median(in_train)),
         median_nearest_prototype_distance=float(np.median(nn.min(1))),
         seed=SEED,n_resamples=REPS,numpy=np.__version__,
         fixed_train_bootstrap_macro_ci95_pct=ci_pct(fixed_scores),
         refit_bootstrap_macro_range95_pct=ci_pct(fit_scores),
         median_bootstrap_prototype_shift=float(np.median(drifts)),
         permutation_one_sided_p=p_perm,
         permutation_expected_macro_pct=float(100*perm.mean()))
print(json.dumps(res,indent=2))
(args.out/'chroma_check.json').write_text(json.dumps(res,indent=2)+'\n',encoding='utf8')
