from pathlib import Path
import os,sys,json,hashlib, time,collections
os.environ.update(OMP_NUM_THREADS='3',MKL_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1')
import numpy as np
from PIL import Image
root=Path("D:/data/ML_BIRD_V2")
D=root/'run/feature_512_a'
H=D/'six_512'
A=Path('output/v2_final_1216')
def read(path):return json.loads(path.read_text("utf8"))
md=read(D/'dataset.json')
r=read(D/'manifest.json')
don=read(D/'background_donors.json')
z=np.load(H/'results/predictions.npz')
ii=z['index']; y=z['labels']; area=z['area']; views=list(z['views'])
assert list(z['models'])[0]=='resnet50' and list(z['methods'])[:2]==['ERM','GroupDRO']
pred=z['prediction'][0,:2];ok=pred==y
def v(view):return ok[:,:,views.index(view)]
cross=v('cross');same=v('same');orig=v('original');gray=v('gray')
good=(~cross[0]).all(0)&cross[1].all(0)&same.all((0,1))&orig.all((0,1))
better=good & gray.all((0,1))
def rgb(p):return np.array(Image.open(p).convert("RGB"))
def readim(j):
 t=r[ii[j]];x=rgb(root/t['crop']);mk=np.array(Image.open(root/t['mask']).convert("L"))>0
 assert x.shape==(512,512,3) and abs(area[j]-mk.mean())<.00001
 return x,mk

import psutil
psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
sys.path.insert(0,str(root/'pilot_20261216/bench/gpu'))
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50
torch.set_num_threads(3);torch.set_num_interop_threads(1)
print("versions",torch.__version__,flush=True)
m=resnet50(weights=None)
p=root/'models/resnet50-0676ba61.pth'
conf=read(Path('ML_BIRD/config/experiment.json'))
assert hashlib.sha256(p.read_bytes()).hexdigest()==conf['models']['resnet50']['sha256']
m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True,mmap=True))
net=nn.Sequential(*list(m.children())[:-2]).eval().requires_grad_(False)
bnk=np.load(D/'bank512.npy',mmap_mode='r')
heads=[torch.load(H/'heads/resnet50'/str(int(s))/(q+'.pt'),map_location='cpu',weights_only=True) for s in z['seeds'] for q in ['ERM','GroupDRO']]
for h in heads:assert h['manifest_sha256']==md['sha256'] and h['training_id']==read(H/'plan.json')['training_id']
mu,sd=[torch.tensor(conf['input'][k])[None,:,None,None] for k in ('mean','std')]
def heat(a,t,cp):
 cells=a.flatten(1).T
 pooled=a.mean((1,2))[None,:]
 emb=F.normalize(torch.cat([pooled,pooled-cells/cells.shape[0]]),dim=1)
 z=F.linear((emb-cp['mean'])/cp['std'],cp['head']['weight'].double(),cp['head']['bias'].double())
 odds=z[:,t]-torch.logsumexp(z[:,torch.arange(20)!=t],dim=1)
 return (odds[:1]-odds[1:]).reshape(16,16),z[0].argmax().item(),z[0].softmax(0)[t].item()
order=sorted(np.where(good)[0],key=lambda j: -float(area[j]))
out=[]
file=A/'matches.json'
with torch.inference_mode():
 for rank,j in enumerate(order):
  i=int(ii[j]);t=int(y[j]);ob=r[i];x,mk=readim(j)
  bg=bnk[ob['cross']]
  full=np.where(mk[:,:,None],x,bg)
  a=net((torch.from_numpy(full).permute(2,0,1).unsqueeze(0).float()/255-mu)/sd)[0].double()
  assert a.shape==(2048,16,16)
  ans=[heat(a,t,h) for h in heads]
  if not np.array_equal(np.array([q[1] for q in ans]).reshape(3,2).T,pred[:,:,2,j]):continue
  masks=torch.stack([q[0] for q in ans])
  h=F.interpolate(masks[:,None],size=512,mode='bilinear',align_corners=False)[:,0].numpy()
  bg=h[:,~mk];fg=h[:,mk]
  blue=np.maximum(0,-bg).mean(axis=1).reshape(3,2)
  warm=np.maximum(0,bg).mean(axis=1).reshape(3,2)
  fgw=np.maximum(0,fg).mean(axis=1).reshape(3,2)
  total=blue+warm
  rel=total/np.maximum(fgw,1e-12)
  def delta(val):return np.round(100*(1-val[:,1]/np.maximum(val[:,0],1e-12)),3).tolist()
  pp=np.array([q[2] for q in ans]).reshape(3,2)
  o=dict(j=int(j),i=i,y=t,wrong=pred[0,:,2,j].tolist(),truth=md['names'][t],area=float(area[j]),gray=bool(better[j]),blue=delta(blue),absolute=delta(total),relative=delta(rel),foreground=delta(fgw),probs=pp.tolist(),raw=dict(blue=blue.tolist(),warm=warm.tolist(),fgw=fgw.tolist()))
  out.append(o)
  np.savez_compressed(A/(str(i)+'.npz'),heat=masks.numpy(),image=full,mask=mk)
  if rank%5==0 or rank==len(order)-1:
   tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(out,ensure_ascii=False),encoding='utf8');tmp.replace(file)
   print(rank+1,i,o['blue'],o['absolute'],o['relative'],flush=True)
file.write_text(json.dumps(out,ensure_ascii=False),encoding='utf8')
print('DONE',len(out),flush=True)
