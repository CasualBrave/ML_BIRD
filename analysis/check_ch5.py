"""Group 14, chapter 5 independent check. Python + NumPy, no retraining.
Usage: python check_ch5.py /path/to/ML_BIRD
Reference repository CasualBrave/ML_BIRD @ 1496b7e.
Resample credits (or Cross donor IDs), concatenate their photos, use photo-weighted
paired percentage-point differences. The bootstrap below uses seed 20261226.
"""
from pathlib import Path
import sys,json,gzip
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
base=Path(sys.argv[1]) if len(sys.argv)>1 else Path('ML_BIRD')
v=base/'v2'
def gz(p):return json.load(gzip.open(p))
def load(p):return np.load(v/p,allow_pickle=False)
def f(a):return ' '.join(f'{x:.2f}' for x in a)
M=load('results/main/predictions.npz')
F=load('results/mixed_control/control_predictions.npz')
E=load('supplement/equal_views_joint/predictions.npz')
for z in [F,E]:
 for k in ['index','labels','seeds']:assert np.array_equal(z[k],M[k])
 assert list(z['views'])==list(M['views'][:3])
assert list(F['models'])==list(M['models'])
assert list(M['methods'])==['ERM','GroupDRO','DFR']
y=M['labels']; ix=M['index']
src=gz(v/'frozen/sources.json.gz')
rows=gz(v/'frozen/manifest.json.gz')
assert np.array_equal([r['index'] for r in rows if r['split']=='test'],ix)
assert all(a['photo']==b['photo'] for a,b in zip(rows,src))
authors=np.array([s['author'] for s in src[:len(rows)]])
test=authors[ix]
held=~np.isin(test,authors[[r['split']!='test' for r in rows]])
don=np.array([rows[j]['cross'] for j in ix])
print('Test credits, unseen photos, unseen credits, distinct Cross crops:',len(set(test)),sum(held),len(set(test[held])),len(set(don)))
bank=gz(v/'frozen/background_donors.json.gz')
other_bg=[s['author'] for s,b in zip(src[len(rows):],bank) if b['split']!='test']
print('if also excluding credits of non-test background donors:',sum(held&~np.isin(test,other_bg)))
v1=gz(base/'frozen/manifest.json.gz')
if isinstance(v1,list):
 old={x['photo'] for x in v1 if x['split']=='test'}
 print('V1 test, V2 subset overlap:',len(old),sum(rows[j]['photo'] in old for j in ix))
names=json.loads((v/'frozen/dataset.json').read_text('utf8'))['names']
data={};sp=[]
for mi,model in enumerate(M['models']):
 print(model,'Original Same Cross Both Flip Worst (percent)')
 raw=M['prediction'][mi]
 pr=dict(ERM=raw[0,:,:3],MixedERM=F['prediction'][mi],GroupDRO=raw[1,:,:3],DFR=raw[2,:,:3])
 for method in ['Mixed111','DRO111','AllOnce']:pr[method]=E[model+'_'+method]
 for method in ['ERM','MixedERM','GroupDRO']:assert np.array_equal(pr[method],E[model+'_'+method])
 sc={}
 for method,p in pr.items():
  hit=p==y
  by_species=np.array([hit[:,:,y==j].mean(-1) for j in range(20)])
  worst=by_species.min(axis=(0,2)).mean()
  scores=np.concatenate([hit,(hit[:,1]&hit[:,2])[:,None],(p[:,1]!=p[:,2])[:,None]],1).mean(0)*100.
  print(method,f([*scores.mean(1),100*worst]))
  sc[method]=scores
  if method in ['ERM','GroupDRO']:sp.append(100*(by_species[:,:,1]-by_species[:,:,2]).mean(1))
 data[model+' Same-Cross']=sc['ERM'][1]-sc['ERM'][2]
 for ref in ['ERM','MixedERM','Mixed111','AllOnce']:
  diff=sc['GroupDRO']-sc[ref]
  print('DRO minus',ref,'unseen Cross',round(diff[2,held].mean(),4),'all Original Cross Both',f(diff.mean(1)[[0,2,3]]))
  for j in [0,2,3]:data[model+' vs '+ref+' '+['Original','Same','Cross','Both'][j]]=diff[j]
 print('individual bird index 877 Cross, correct seed count:',{k:int((p[:,2,877]==y[877]).sum()) for k,p in pr.items()})
 for k in [0,1]:
  print('gray, background only, Cross predicted donor (%)',f([100*(raw[k,:,3]==y).mean(),100*(raw[k,:,6]==y).mean(),100*(raw[k,:,2]==np.array([rows[j]['cross_y'] for j in ix])).mean()]))
 if mi==0:
  area=M['area']
  for l,h in [(0,.05),(.05,.1),(.1,.2),(.2,1.01)]:
   b=(area>=l)&(area<h)
   print('area',l,h,b.sum(),round(sc['ERM'][4,b].mean(),4))
print('Same minus Cross in pp: ResNet ERM DRO, EUPE ERM DRO')
for j in np.argsort(-(sp[0]+sp[2])): print(names[j],f(np.array(sp)[:,j]))
def bootstrap(keys,seed=20261226,B=10000):
 _,ind=np.unique(keys,return_inverse=True);n=ind.max()+1
 A=np.stack([np.bincount(ind,weights=d) for d in data.values()]+[np.bincount(ind)],1)
 rng=np.random.default_rng(seed)
 sums=np.vstack([rng.multinomial(n,np.ones(n)/n,size=500)@A for _ in range(B//500)])
 return np.percentile(sums[:,:-1]/sums[:,[-1]],[2.5,97.5],axis=0).T
print('Point (pp), 95% interval by credit, by Cross donor. NumPy',np.__version__)
for k,a,b in zip(data,bootstrap(test),bootstrap(don)):print(k,f([data[k].mean(),*a,*b]))
