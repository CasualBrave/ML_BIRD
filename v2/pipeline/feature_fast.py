"""Resumable frozen image embeddings only, no fitting or evaluation."""
from feature_data import *
from feature_pace import Pace,BackgroundCache
import concurrent.futures as cf,subprocess,faulthandler
F=D/'features'; DONE=F/'verified.json'
DIM={'resnet50':2048,'eupe_vitt16':192}
def summary():
    meta=read(D/'dataset.json')
    return dict(counts=meta['counts'],classes=meta['classes'],names=meta['names'],total=2*(meta['foregrounds']*3+meta['counts']['test']*6))
def checked(a):
    if not a:raise ValueError('Feature cache verification failed')
def controlled():
    import msvcrt
    # The supervisor respects foreign cooperative stops. Only rotate our own files.
    key=b'ML_BIRD_FEATURE512_B_WORKER'
    def release():
        for k in ('tiny','hq'):
            f=RUN/('STOP_'+k)
            if f.exists() and f.read_bytes()==key:
                f.replace(D/('released_'+k))
    if DONE.exists():release();say('Already complete');return
    try:
        if not DONE.exists():
            for k in ('tiny','hq'):
                try:
                    with (RUN/('STOP_'+k)).open('xb') as f:f.write(key)
                except FileExistsError:pass
            say('Temporarily yielding segmentation slots to the shared feature cache')
        p=subprocess.Popen([sys.executable,'-B','-X','utf8','-u',str(Path(__file__).resolve()),'extract'],
                         cwd=PROJ,creationflags=subprocess.CREATE_NO_WINDOW)
        logtime=time.monotonic()
        while p.poll() is None:
            time.sleep(5)
            if (D/'heartbeat').exists():
                logtime=max(logtime,time.monotonic()-(time.time()-(D/'heartbeat').stat().st_mtime))
            if time.monotonic()-logtime>570 and p.poll() is None:
                p.terminate();p.wait();raise RuntimeError('Feature worker stalled for 9.5 min; resumable at checkpoint')
        if p.returncode:raise RuntimeError('worker exit '+str(p.returncode))
    except Exception as e:
        old=read(D/'status.json')
        if old['phase'] not in ('error','paused'):
            status('error','已保留進度 · '+str(e)[:150],done=old.get('done',0),**summary())
        raise
    finally:release()
def extract():
    global torch,cv2
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
    sys.path[:0]=[str(PILOT/'bench/gpu'),str(PROJ/'ML_BIRD'/'experiment')]
    info=summary();meta=read(D/'dataset.json')
    F.mkdir(exist_ok=True)
    cp=F/'progress.json'
    point=read(cp) if cp.exists() else dict(main=0,extra=0)
    rows=read(D/'manifest.json')
    other=[x for x in rows if x['split']=='test']
    def n_done():return 2*(point['main']*3+point['extra']*6)
    def beat(): (D/'heartbeat').touch()
    def report(stage,msg,**extras):
        beat();status(stage,msg,**info,done=n_done(),**extras)
    report('loading','核對特徵清單、背景及模型版本')
    checked(digest(D/'manifest.json')==meta['sha256'] and digest(D/'background_donors.json')==meta['donors_sha256'])
    checked(digest(D/'bank512.npy')==meta['bank_sha256'])
    checked(all(x['index']==i and x['y']==meta['ids'].index(x['taxon']) for i,x in enumerate(rows)))
    from settings import CONFIG
    signature=sha(json.dumps([meta,CONFIG['models'],CONFIG['input'],8,BASE,EXTRA,'L2/float16/v1'],sort_keys=True).encode())
    if point.get('signature',signature)!=signature:raise ValueError('Incompatible input signature')
    point['signature']=signature
    import cv2,torch
    from models import get_backbone
    cv2.setNumThreads(1);torch.set_num_threads(2)
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.cuda.set_per_process_memory_fraction(.32)
    torch.backends.cudnn.benchmark=False
    dev=torch.device('cuda')
    say('GPU',torch.cuda.get_device_name(0),torch.__version__)
    models={}
    for k in DIM:
        report('loading','載入預訓練模型 · '+k)
        cache=ROOT/'models'
        m=get_backbone(k,cache)
        checked(not m.training and not any(p.requires_grad for p in m.parameters()))
        models[k]=m.to(dev)
    mean,std=[torch.tensor(CONFIG['input'][k],device=dev)[None,:,None,None] for k in ('mean','std')]
    bank=np.load(D/'bank512.npy',mmap_mode='r',allow_pickle=False)
    donors=read(D/'background_donors.json')
    def build(x,extra=False):
        im=cv2.imdecode(np.frombuffer((ROOT/x['crop']).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
        mask=cv2.imdecode(np.frombuffer((ROOT/x['mask']).read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
        if im is None or mask is None or im.shape!=(512,512,3) or mask.shape!=(512,512):
            raise ValueError('Broken source '+str(x['pid']))
        im=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
        flag=mask>0
        if not flag.any() or flag.all():raise ValueError('Mask '+str(x['pid']))
        si,ci=x['same'],x['cross']
        checked(donors[si]['split']==donors[ci]['split']==x['split'] and donors[si]['y']==x['y']!=donors[ci]['y'])
        a,b=bank[si],bank[ci]
        def mix(fg,bg):
            out=bg.copy()
            cv2.copyTo(fg,mask,out)
            return out
        if not extra:
            return [im,mix(im,a),mix(im,b)],float(flag.mean())
        def blur(t):return cv2.GaussianBlur(t.astype(np.float32),(0,0),8)
        m=flag.astype(np.float32)
        blurred=np.clip(blur(im*m[:,:,None])/np.maximum(blur(m)[:,:,None],1e-6),0,255).astype(np.uint8)
        return [mix(im,np.full_like(im,128)),mix(im,blur(a).astype(np.uint8)),mix(im,blur(b).astype(np.uint8)),a,
                mix(blurred,a),mix(blurred,b)],float(m.mean())
    @torch.inference_mode()
    def compute(ims):
        z=torch.from_numpy(np.stack(ims)).to(dev).permute(0,3,1,2).float().div_(255)
        z=(z-mean)/std
        out={}
        with torch.autocast('cuda',dtype=torch.float16):
            for k,model in models.items():
                y=model(z).float()
                out[k]=torch.nn.functional.normalize(y,dim=1).half().cpu().numpy()
        for k,v in out.items():
            if v.shape!=(len(ims),DIM[k]) or not np.isfinite(v).all() or np.max(np.abs(np.linalg.norm(v.astype('f'),axis=1)-1))>.004:
                raise ValueError('Invalid embedding '+k)
        return out
    def encode(ims):
        try:return compute(ims)
        except torch.cuda.OutOfMemoryError:
            if len(ims)==1:raise
        torch.cuda.empty_cache();mid=len(ims)//2
        a,b=encode(ims[:mid]),encode(ims[mid:])
        return {k:np.concatenate([a[k],b[k]]) for k in DIM}
    report('pilot','小批檢查 · 遮罩、鳥身像素、兩個模型與批次一致性')
    a=rows[0]
    rgb,_=build(a)
    m=cv2.imdecode(np.frombuffer((ROOT/a['mask']).read_bytes(),np.uint8),0)>0
    for im,j in zip(rgb[1:],(a['same'],a['cross'])):
        checked(np.array_equal(im[m],rgb[0][m]) and np.array_equal(im[~m],bank[j][~m]))
    examples=rgb+build(other[0],True)[0]
    faulthandler.dump_traceback_later(75,repeat=True)
    batch=encode(examples);single=encode(rgb[:1])
    sim={k:float(np.dot(batch[k][0].astype('f'),single[k][0].astype('f'))) for k in DIM}
    checked(min(sim.values())>.995)
    audit=dict(shape=[512,512,3],dimensions=DIM,device=torch.cuda.get_device_name(0),torch=str(torch.__version__),
               paired_foreground_verified=True,cosine=sim,views=BASE+EXTRA,signature=signature,training=False,
               normalization='ImageNet, then L2 embedding, float16',blur_sigma=8,smoke_rows=len(examples))
    obj(F/'pilot_resume.json',audit);say('pilot passed',sim)
    if point['main']>=4:
        # Prove the resumed worker agrees with all on-disk views before writing.
        sample=encode([im for rec in rows[:4] for im in build(rec)[0]])
        for k in DIM:
            for j,v in enumerate(BASE):
                saved=np.load(F/v/(k+'.npy'),mmap_mode='r')
                checked(np.array_equal(saved[:4],sample[k][j::3]))
        obj(F/'resume_proof.json',dict(main=point['main'],time=stamp(),same_bytes=True,signature=signature))
    faulthandler.cancel_dump_traceback_later()
    started=time.monotonic();base_done=n_done();lastUpdate=0
    for name,views,data in [('main',BASE,rows),('extra',EXTRA,other)]:
        n=len(data);off=point[name]
        if (F/(name+'.json')).exists() and off==n:
            checked(all((F/v/'complete.json').exists() for v in views))
            continue
        assert 0<=off<=n
        targets={}
        def array(path,dtype,shape):
            if off and not path.exists():raise ValueError('Missing array: '+str(path))
            if off:
                a=np.load(path,mmap_mode='r+')
                checked(a.shape==shape and a.dtype==np.dtype(dtype))
                return a
            return np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=shape)
        for v in views:
            folder=F/v;folder.mkdir(exist_ok=True)
            if off:
                checked(np.array_equal(np.load(folder/'ids.npy'),[x['index'] for x in data]))
            else:np.save(folder/'ids.npy',np.array([x['index'] for x in data],dtype=np.int64))
            for k,dim in DIM.items():targets[v,k]=array(folder/(k+'.npy'),np.float16,(n,dim))
        if name=='main':areas=array(F/'mask_fraction.npy',np.float32,(n,))
        reuse=None
        def honor_hold():
            while (RUN/'GPU_HOLD').exists() or (RUN/'PAUSE').exists():
                beat();time.sleep(.75)
            beat()
        if name=='extra' and n-off>=12:
            report('extra','核對重複的純背景 · 依 RGB 完整雜湊重用')
            try:
                reuse=BackgroundCache(data,bank,donors,encode,checked,honor_hold)
                first=[im for x in data[off:off+12] for im in build(x,True)[0]]
                trial=reuse.batch(first,off)
                original=[encode(first[i:i+12]) for i in range(0,len(first),12)]
                checked(all(np.array_equal(trial[k],np.concatenate([a[k] for a in original])) for k in DIM))
                obj(F/'background_check.json',dict(n=n,unique=len(reuse.paths),exact=True,checked_rows=12,signature=signature))
            except Exception as exc:
                say('Use original background batches',repr(exc));reuse=None
        unit=4 if name=='main' else (12 if reuse else 2)
        tuner=Pace() if name=='main' else None
        def readblock(i):
            return [build(x,name=='extra') for x in data[i:i+unit]]
        with cf.ThreadPoolExecutor(max_workers=2) as ex:
            todo={}
            def submit(i):
                if i<n:todo[i]=ex.submit(readblock,i)
            for i in range(off,off+3*unit,unit):submit(i)
            last=off
            for i in range(off,n,unit):
                hold=0
                while (RUN/'GPU_HOLD').exists() or (RUN/'PAUSE').exists():
                    if time.monotonic()-hold>12:
                        report('cooling','配合原有排程暫停，解除後自動繼續');hold=time.monotonic()
                    time.sleep(.8)
                if (D/'PAUSE').exists():
                    report('paused','使用者已暫停，可從最後一次寫入位置接續')
                    return
                read_start=time.perf_counter()
                chunk=todo.pop(i).result()
                read_s=time.perf_counter()-read_start
                submit(i+3*unit)
                ims=[im for pics,area in chunk for im in pics]
                enc_start=time.perf_counter()
                feats=reuse.batch(ims,i) if reuse else encode(ims)
                hi=i+len(chunk)
                enc_s=time.perf_counter()-enc_start
                wr_start=time.perf_counter()
                for j,v in enumerate(views):
                    for k in DIM:targets[v,k][i:hi]=feats[k][j::len(views)]
                if name=='main':areas[i:hi]=[area for pics,area in chunk]
                if hi==n or hi-last>=128 or time.monotonic()-lastUpdate>=12:
                    for a in targets.values():a.flush()
                    if name=='main':areas.flush()
                    point[name]=hi
                    obj(cp,point);last=hi;beat()
                    now=time.monotonic();rate=(n_done()-base_done)/max(.01,now-started)
                    if now-lastUpdate>9 or hi==n:
                        eta='累積速度中'
                        if now-started>65:
                            minutes=math.ceil((info['total']-n_done())/max(.01,rate)/60)
                            eta=f'依本次均速，約餘 {minutes:,} 分鐘' if minutes else '即將驗收'
                        label='主要影像' if name=='main' else ('額外測試 · 重用純背景' if reuse else '額外測試')
                        report(name,f'{label} {hi:,} / {n:,} 張前景　·　每秒 {rate:.1f} 個向量',eta=eta,vector_per_s=round(rate,2))
                        lastUpdate=now
                if tuner:tuner.tick(len(ims)*2,read_s,time.perf_counter()-wr_start,enc_s)
        report('verify','核對所有列數、有限值、L2 長度與索引')
        for v in views:
            files={}
            checked(np.array_equal(np.load(F/v/'ids.npy'),[x['index'] for x in data]))
            for k in DIM:
                a=targets[v,k]
                for start in range(0,n,256):
                    value=a[start:start+256].astype('f')
                    checked(np.isfinite(value).all() and np.max(np.abs(np.linalg.norm(value,axis=1)-1))<.004)
                files[k]=digest(F/v/(k+'.npy'))
            obj(F/v/'complete.json',dict(signature=signature,rows=n,sha256=files,ids_sha256=digest(F/v/'ids.npy'),timestamp=stamp()))
        if name=='main':
            checked(np.all((areas>0)&(areas<1)))
            obj(F/'geometry.json',dict(fraction_file='mask_fraction.npy',rows=n,sha256=digest(F/'mask_fraction.npy')))
        obj(F/(name+'.json'),dict(views=views,rows=n,signature=signature,verified=stamp()))
        targets.clear()
    checked(n_done()==info['total'])
    obj(DONE,dict(verified=stamp(),signature=signature,vectors=n_done(),views=BASE+EXTRA,training=False))
    report('done','兩個模型、九種影像版本皆已逐列通過檢查。未訓練分類器。')
if __name__=='__main__':
    if 'extract' in sys.argv:
        try:extract()
        except Exception as e:
            traceback.print_exc()
            old=read(D/'status.json')
            status('error',type(e).__name__+' · '+str(e)[:210],done=old.get('done',0),**summary())
            raise
    else:
        with lock('feature512_cache'):controlled()
