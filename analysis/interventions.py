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
vnames=['bg_gray_same','bg_gray_cross','bird_gray_same','bird_gray_cross','both_gray_same','both_gray_cross',
        'r256_original','r256_same','r256_cross','r128_original','r128_same','r128_cross']
def gray(im):
    # ITU-R BT.601 luma on RGB code values, unsigned 8-bit precision.
    return cv2.cvtColor(cv2.cvtColor(im,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
def reduced(im,size):
    return cv2.resize(cv2.resize(im,(size,size),interpolation=cv2.INTER_AREA),(512,512),interpolation=cv2.INTER_LINEAR)
def build(i,base=False):
    r=rows[i]
    def rd(k,flag):return cv2.imdecode(np.frombuffer((a.data/r[k]).read_bytes(),np.uint8),flag)
    im=cv2.cvtColor(rd('crop',1),cv2.COLOR_BGR2RGB)
    mask=rd('mask',0)
    assert im.shape==(512,512,3) and mask.shape==(512,512) and 0<cv2.countNonZero(mask)<mask.size
    j,l=r['same'],r['cross']
    assert donors[j]['split']==donors[l]['split']=='test' and donors[j]['y']==r['y']!=donors[l]['y']==r['cross_y']
    bgs=[bank[j],bank[l]]
    def mix(fg,bg):
        return cv2.copyTo(fg,mask,bg.copy())
    orig=[im]+[mix(im,b) for b in bgs]
    if base:return orig
    fg=gray(im)
    images=[mix(im,gray(b)) for b in bgs]+[mix(fg,b) for b in bgs]+[gray(t) for t in orig[1:]]
    if i in (0,877):
        for side in range(2):
            for k in range(3):
                z=images[k*2+side]; m=mask>0
                assert np.array_equal(z[m],(im if k==0 else fg)[m])
                assert np.array_equal(z[~m],(bgs[side] if k==1 else gray(bgs[side]))[~m])
    return images+[reduced(t,size) for size in (256,128) for t in orig]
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
    if a.pilot:
        # These 24 newly encoded views let a CPU-only checkout verify the pilot.
        save(out/'pilot_features.npz', index=ids[ii], positions=ii,
             **{str(k):v.reshape(len(ii),3,-1) for k,v in zip(names,samples)})
    event(pilot='ok')
def run():
    event(stage='bank_check')
    assert digest(d/'bank512.npy')==load(f/'dataset.json')['bank_sha256']
    start()
    pilot()
    if a.pilot:return
    since=time.monotonic(); done=0
    def process(pool,lo,hi):
        jobs=iter(range(lo,hi)); q=[pool.submit(build,i) for i in itertools.islice(jobs,6)]
        while q:
            v=q.pop(0).result()
            j=next(jobs,None)
            if j is not None:q.append(pool.submit(build,j))
            yield from v
    parts=[]
    with ThreadPoolExecutor(3) as pool:
        for lo in range(0,n,64):
            hi=min(lo+64,n)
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
                arrays.append(np.stack([score(k,x) for k,x in zip(names,encoded)]))
            pr=np.concatenate(arrays,axis=1).reshape(2,hi-lo,12,4,3).transpose(0,3,4,2,1)
            save(dst, prediction=pr,index=ids[lo:hi],views=vnames)
            done+=hi-lo
            sec=time.monotonic()-since
            event(complete=hi,seconds=round(sec,1),eta_s=round(sec*(n-hi)/done))
    arrays=[]
    for path in parts:
        with np.load(path) as chunk:arrays.append(chunk['prediction'])
    pred=np.concatenate(arrays,-1)
    assert pred.shape==(2,4,3,12,n) and pred.max()<20
    save(out/'interventions.npz',prediction=pred,labels=y,index=ids,models=names,methods=h['methods'],seeds=h['seeds'],views=vnames)
    event(finished=True,shape=list(pred.shape),seconds=time.monotonic()-since)
if __name__=='__main__':run()
