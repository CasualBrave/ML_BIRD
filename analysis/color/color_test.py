"""Read-only V2 inputs, no training, no downloads. CLI arguments in README."""
import os, sys, json, hashlib, time, gzip, subprocess, argparse, itertools
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
p=argparse.ArgumentParser()
for k in ['repo','data','eupe','out','gpu_lib']:
    p.add_argument('--'+k,type=Path,required=(k!='gpu_lib'))
p.add_argument('--pilot',action='store_true')
p.add_argument('--batch',type=int,default=12)
a=p.parse_args()
if a.gpu_lib: sys.path.insert(0,str(a.gpu_lib))
import cv2
import numpy as np
cv2.setNumThreads(1)
out=a.out
out.mkdir(parents=True,exist_ok=True)
f=a.repo/'v2/frozen'
d=a.data/'run/feature_512_a'
def load(p): return json.loads(p.read_text('utf8'))
def digest(p):
    with p.open('rb') as z: return hashlib.file_digest(z,'sha256').hexdigest()
def event(**kw):
    print(json.dumps(kw),flush=True)
    with (out/'progress.jsonl').open('a',encoding='utf8') as h: print(json.dumps(kw),file=h)
def save(p,**kw):
    tmp=p.with_suffix('.tmp')
    with tmp.open('wb') as h: np.savez_compressed(h,**kw)
    tmp.replace(p)
cfg=load(a.repo/'config/experiment.json')
rows=json.load(gzip.open(f/'manifest.json.gz'))
assert rows==load(d/'manifest.json')
rows=[r for r in rows if r['split']=='test']
donors=json.load(gzip.open(f/'background_donors.json.gz'))
assert donors==load(d/'background_donors.json')
ids=np.array([r['index'] for r in rows]); y=np.array([r['y'] for r in rows])
n=len(y); assert n==2802
bank=np.load(d/'bank512.npy',mmap_mode='r',allow_pickle=False)
h=dict(np.load(f/'heads.npz',allow_pickle=False))
names=list(h['models'])
conditions=['no_R','no_G','no_B','rot_control','rot_plus120','rot_minus120','shuffle8','tint_true','tint_other']
vnames=[k+'_'+v for k in conditions for v in ['same','cross']]
def get_proto():
    train=[[] for _ in range(20)]
    for j,r in enumerate(donors):
        if r['split']=='train':
            R,G,B=cv2.mean(bank[j])[:3]
            L=.299*R+.587*G+.114*B
            train[r['y']].append([(B-L)/1.772,(R-L)/1.402])
    assert sum(map(len,train))==339 and all(map(len,train))
    return np.asarray([np.mean(t,axis=0) for t in train],np.float32)
proto=get_proto()
def lum(im):
    return cv2.transform(im.astype(np.float32),np.array([[.299,.587,.114]],np.float32))
def delta(u,v):
    dr,dB=1.402*v,1.772*u
    return (dr,-(.299*dr+.114*dB)/.587,dB)
def common_gamut(L,variants):
    """Maximum per-pixel chroma fraction shared by all variants, without changing digital luma."""
    dirs=[v for triplet in variants for v in triplet]
    high=np.maximum(np.maximum.reduce(dirs),1.e-6)
    low=np.maximum(-np.minimum.reduce(dirs),1.e-6)
    s=np.minimum(1.,np.minimum((255.-L)/high,L/low))
    return [cv2.merge([np.rint(np.clip(L+s*dd,0,255)).astype(np.uint8) for dd in triplet]) for triplet in variants]
def hue(im,L):
    u=(im[:,:,2]-L)/1.772; v=(im[:,:,0]-L)/1.402
    t=np.float32(np.sqrt(.75))
    return common_gamut(L,[delta(u,v),delta(-.5*u-t*v,t*u-.5*v),delta(-.5*u+t*v,-t*u-.5*v)])
def tint(L,s,c):
    return common_gamut(L,[delta(*proto[s]),delta(*proto[c])])
def blocks(a):
    return a.reshape(64,8,64,8).transpose(0,2,1,3).reshape(-1,64)
idxs=blocks(np.arange(512*512,dtype=np.int32))
def shuffle_index(mask,i):
    rng=np.random.default_rng(20261229+int(i))
    shuffled=rng.permuted(idxs,axis=1)
    visible=(mask==0).ravel()
    dest=idxs[visible[idxs]]; src=shuffled[visible[shuffled]]
    # In each block these lists have equal lengths. Masked pixels never participate.
    perm=np.arange(512*512,dtype=np.int32)
    perm[dest]=src
    if i in (0,877):
        assert np.array_equal(np.sort(perm),np.arange(len(perm)))
        assert (np.sort(blocks(perm),axis=1)==idxs).all()
    return perm
def build(i,base=False):
    r=rows[i]
    def rd(k,flag):return cv2.imdecode(np.frombuffer((a.data/r[k]).read_bytes(),np.uint8),flag)
    im=cv2.cvtColor(rd('crop',1),cv2.COLOR_BGR2RGB)
    mask=rd('mask',0)
    assert im.shape==(512,512,3) and mask.shape==(512,512) and 0<cv2.countNonZero(mask)<mask.size
    j,l=r['same'],r['cross']
    assert donors[j]['split']==donors[l]['split']=='test' and donors[j]['y']==r['y']!=donors[l]['y']==r['cross_y']
    def mix(bg):return cv2.copyTo(im,mask,bg.copy())
    if base:return [im,mix(bank[j]),mix(bank[l])]
    perm=shuffle_index(mask,r['index'])
    result=[None]*len(vnames)
    for side,z in enumerate([j,l]):
        bg=bank[z]; L=lum(bg)
        channels=[]
        for q in range(3):
            v=bg.copy();v[:,:,q]=0; channels.append(v)
        rot=hue(bg,L); colors=tint(L,r['y'],r['cross_y'])
        tex=bg.reshape(-1,3)[perm].reshape(512,512,3)
        for k,c in enumerate(channels+rot+[tex]+colors):
            if k in (3,4,5,7,8):
                assert cv2.norm(lum(c),L,cv2.NORM_INF)<.501
            result[2*k+side]=cv2.copyTo(im,mask,c)
            if cv2.norm(result[2*k+side],im,cv2.NORM_INF,mask)!=0: raise ValueError('Foreground changed')
    return result
def score(k,x):
    z=(x.astype('f')-h[k+'_mean'])/h[k+'_std']
    logits=z@h[k+'_weight'].reshape(-1,z.shape[-1]).T+h[k+'_bias'].reshape(-1)
    assert np.isfinite(logits).all()
    return logits.reshape(*x.shape[:-1],4,3,20).argmax(-1).astype(np.uint8)
def start():
    global torch, models, mean, std
    import torch, torchvision
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.56)
    torch.backends.cudnn.benchmark=False
    event(gpu=torch.cuda.get_device_name(0),torch=str(torch.__version__),cv=cv2.__version__,np=np.__version__)
    models={}
    for k in names:
        opt=cfg['models'][k]
        path=(a.data/'models' if k=='resnet50' else a.eupe)/opt['url'].split('/')[-1]
        assert digest(path)==opt['sha256']
        state=torch.load(path,map_location='cpu',weights_only=True)
        if k=='resnet50':
            model=torchvision.models.resnet50(weights=None)
            model.load_state_dict(state)
            model.fc=torch.nn.Identity()
        else:
            code=a.eupe/'EUPE'
            assert subprocess.check_output(['git','-C',str(code),'rev-parse','HEAD'],text=True).strip()==opt['code_revision']
            model=torch.hub.load(str(code),'eupe_vitt16',source='local',pretrained=False)
            model.load_state_dict({p:v for p,v in state.items() if not p.startswith('projectors.')})
        models[k]=model.eval().requires_grad_(False).cuda()
        event(loaded=str(k))
    mean,std=[torch.tensor(cfg['input'][q],device='cuda')[None,:,None,None] for q in ('mean','std')]
def compute(images):
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        z=torch.from_numpy(np.stack(images)).to('cuda').permute(0,3,1,2).float().div_(255)
        z=(z-mean)/std
        vectors=[torch.nn.functional.normalize(model(z).float(),dim=1).half() for model in models.values()]
        return [t.cpu().numpy() for t in vectors]
def encode(images):
    try: return compute(images)
    except torch.cuda.OutOfMemoryError:
        if len(images)==1:raise
    torch.cuda.empty_cache()
    mid=len(images)//2
    return [np.concatenate(z) for z in zip(encode(images[:mid]),encode(images[mid:]))]
def pilot():
    ii=np.array([0,175,511,877,1248,1688,2183,2801])
    images=[t for i in ii for t in build(i,True)]
    build(877)
    samples=[np.concatenate(t) for t in zip(*(encode(images[i:i+a.batch]) for i in range(0,len(images),a.batch)))]
    for k,v in zip(names,samples):
        old=np.load(f/('test_'+k+'.npz'),allow_pickle=False)
        assert np.array_equal(old['index'],ids)
        ref=old['x'][:,ii].transpose(1,0,2).reshape(v.shape)
        dif=int((score(k,v)!=score(k,ref)).sum())
        u,w=v.astype('f'),ref.astype('f')
        cs=(u*w).sum(1)/(np.linalg.norm(u,axis=1)*np.linalg.norm(w,axis=1))
        event(model=str(k),matched=int(24*12-dif),total=24*12,min_cosine=float(cs.min()),identical=bool(np.array_equal(v,ref)))
        assert cs.min()>.9999 and dif==0
    event(pilot='ok')
class Pacer:
    """Yield GPU time as a laptop warms up. No system settings changed."""
    def __init__(self):
        self.last=0; self.temp=0; self.gap=.04
    def idle(self):
        if time.monotonic()-self.last>9:
            try:
                t=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],timeout=4,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                self.temp=int(t.splitlines()[0]); self.last=time.monotonic()
                self.gap=(.025 if self.temp<78 else .06 if self.temp<84 else .10 if self.temp<87 else .14)
                if self.temp>=90: time.sleep(6)
            except (OSError,ValueError,subprocess.SubprocessError): self.last=time.monotonic();self.gap=.10
        time.sleep(self.gap)
def run():
    event(stage='bank_check')
    assert digest(d/'bank512.npy')==load(f/'dataset.json')['bank_sha256']
    event(conditions=conditions,train_prototypes=proto.tolist())
    start()
    pilot()
    if a.pilot:return
    since=time.monotonic(); done=0; pacer=Pacer()
    def process(pool,lo,hi):
        jobs=iter(range(lo,hi)); q=[pool.submit(build,i) for i in itertools.islice(jobs,3)]
        while q:
            v=q.pop(0).result()
            j=next(jobs,None)
            if j is not None:q.append(pool.submit(build,j))
            yield from v
    parts=[]
    with ThreadPoolExecutor(2) as pool:
        for lo in range(0,n,32):
            hi=min(lo+32,n)
            dst=out/f'chunk_{lo:04}.npz'
            parts.append(dst)
            if dst.exists():
                with np.load(dst) as bb:
                    assert np.array_equal(bb['index'],ids[lo:hi]) and list(bb['views'])==vnames
                continue
            it=process(pool,lo,hi)
            arrays=[]
            while True:
                imgs=list(itertools.islice(it,a.batch))
                if not imgs:break
                encoded=encode(imgs)
                pacer.idle()
                arrays.append(np.stack([score(k,x) for k,x in zip(names,encoded)]))
            pr=np.concatenate(arrays,axis=1).reshape(2,hi-lo,len(vnames),4,3).transpose(0,3,4,2,1)
            save(dst, prediction=pr,index=ids[lo:hi],views=vnames)
            done+=hi-lo
            sec=time.monotonic()-since
            event(complete=hi,temp=pacer.temp,seconds=round(sec,1),eta_s=round(sec*(n-hi)/done))
    arrays=[]
    for path in parts:
        with np.load(path) as chunk:arrays.append(chunk['prediction'])
    pred=np.concatenate(arrays,-1)
    assert pred.shape==(2,4,3,len(vnames),n) and pred.max()<20
    save(out/'color_predictions.npz',prediction=pred,labels=y,index=ids,models=names,methods=h['methods'],seeds=h['seeds'],views=vnames)
    event(finished=True,shape=list(pred.shape),seconds=time.monotonic()-since)
if __name__=='__main__':run()
