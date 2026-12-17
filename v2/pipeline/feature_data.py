"""Build only frozen feature inputs. No trainer, classifier or prediction code."""
from common import *
from pool_policy import boundaries
from collections import Counter,defaultdict
from PIL import Image,ImageOps
import random,html,traceback,math,psutil
import numpy as np
D=RUN/'feature_512_a'
SNAP='2026-12-16T175706'
BASE=('original','same','cross')
EXTRA=('gray','blur_bg_same','blur_bg_cross','background_only','blur_fg_same','blur_fg_cross')
SPLITS=('train','probe','validation','test')
LABEL={'train':'Train','validation':'Validation','test':'Test','probe':'Probe'}
def read(p):return json.loads(p.read_text(encoding='utf8'))
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def safe_write(path,content):
    for i in range(5):
        try:atomic(path,content);return
        except PermissionError:time.sleep(.3)
    atomic(path,content)
def status(phase,msg,**kw):
    data=dict(phase=phase,message=msg,updated=stamp(),pid=os.getpid(),training=False,**kw)
    obj(D/'status.json',data)
    if (Path(__file__).with_name('feature_page.py')).is_file():
        from feature_page import render
        safe_write(D/'index.html',render(data).encode())
    else:
        safe_write(D/'index.html',('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="12"><title>ML_BIRD V2</title><body style="font:18px system-ui;color:#143e36;margin:8%"><h1>ML_BIRD · V2</h1><h2>512 × 512 特徵擷取</h2>'+html.escape(msg)+'<p>'+stamp()+' · 分類器未啟動</p>').encode())
    say(phase,msg)
class Near:
    def __init__(self):self.b=defaultdict(list)
    def add(self,h):
        for j in range(0,64,13):self.b[j,(h>>j)&8191].append(h)
    def hit(self,h):
        for j in range(0,64,13):
            for x in self.b.get((j,(h>>j)&8191),()):
                if (h^x).bit_count()<=4:return True
        return False
def input_rows():
    old=RUN/'early_train'/SNAP
    assert read(old/'summary.json')['train']['sha256']==digest(old/'train.jsonl')
    with (old/'train.jsonl').open(encoding='utf8') as f:
        base={x['pid']:x['sha256'] for line in f if (x:=json.loads(line))['quality']=='auto_mask'}
    assert len(base)==21542
    ids=read(FROZEN/'dataset.json')['ids']
    c=sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True,timeout=30)
    c.row_factory=sqlite3.Row
    c.execute('begin')
    assert get(c,'fetch_done') and get(c,'graph_done')
    asof=stamp()
    blocked,blocked_obs=boundaries(c)
    index=Near();protected=set();bad=set();seen={}
    for row in c.execute("select phash from fixed where donor=1 or split!='train'"):index.add(int(row[0],16))
    for p,t,pix,h in c.execute("select p.pid,p.tid,p.pix,v.ph from photo p left join compat v using(pid) where p.dl='ok'"):
        if seen.setdefault(pix,t)!=t:bad.add(pix)
        if p in blocked:
            protected.add(pix)
            if h:index.add(int(h,16))
    del seen
    rows=[];skip=Counter();owners={};usedpix=set()
    q="""select p.pid,p.obs,p.route,p.tid,p.grade,p.sha,p.pix,p.updated,v.ph,f.split,f.donor,f.tid ft,f.obs fo
    from photo p join compat v using(pid) left join fixed f using(pid)
    where p.stage='ready' and p.dl='ok' order by case when p.route like 'frozen_%' then 0 else 1 end,p.pid"""
    for r in c.execute(q):
        p,t,o=r['pid'],r['tid'],r['obs']
        if p in base:
            assert r['sha']==base[p]
            s='train'
            if p in blocked or o in blocked_obs or r['pix'] in protected or index.hit(int(r['ph'],16)):
                skip['protected_after_download']+=1;continue
        elif r['route'] in ('frozen_probe','frozen_validation','frozen_test'):
            s=r['split']
            assert r['route']=='frozen_'+s and not r['donor'] and r['ft']==t and r['fo']==o
        else:continue
        if r['pix'] in bad or r['pix'] in usedpix:
            skip['duplicate_or_conflict']+=1;continue
        crop=out(p,'crops512');mask=out(p,'masks512')
        if not crop.is_file() or not mask.is_file():
            skip['missing_files']+=1;continue
        assert owners.setdefault(o,s)==s
        usedpix.add(r['pix'])
        rows.append(dict(pid=p,photo=p,obs=o,taxon=t,y=ids.index(t),split=s,grade=r['grade'],sha256=r['sha'],
            crop=crop.relative_to(ROOT).as_posix(),mask=mask.relative_to(ROOT).as_posix(),updated=r['updated']))
    assert sum(x['split']=='train' for x in rows)+sum(skip.values())>=len(base)
    donors={r['pid']:dict(r) for r in c.execute("""select p.pid,p.tid,p.obs,p.path,p.w,p.h,p.pix,p.sha
           from photo p join fixed f using(pid) where p.dl='ok' and f.donor=1 and p.route='donor'""")}
    c.rollback();c.close()
    return rows,donors,owners,usedpix,ids,asof,dict(skip)
def make():
    D.mkdir(parents=True,exist_ok=True)
    assert not (D/'dataset.json').exists(),'already frozen'
    status('prepare','比對保留組、重複照片及共用訓練清單')
    rows,source,owners,pixels,ids,asof,skip=input_rows()
    with gzip.open(FROZEN/'background_donors.json.gz','rt',encoding='utf8') as f:old=json.load(f)
    reject=set(read(FROZEN/'donor_review.json')['excluded'])
    candidates=[r for r in old if r['bank_id'] not in reject and r['photo'] in source]
    counts=Counter(r['split'] for r in rows)
    assert all(len({r['y'] for r in rows if r['split']==s})==20 for s in SPLITS)
    bank=[];groups=defaultdict(list);omitted=Counter()
    path=D/'bank512.npy'
    arr=np.lib.format.open_memmap(path,mode='w+',dtype=np.uint8,shape=(len(candidates),512,512,3))
    for i,r in enumerate(candidates):
        if i%80==0:status('prepare',f'從原圖重建已審查的空背景 {i:,} / {len(candidates):,}',counts=counts)
        a=source[r['photo']]
        if a['obs']!=r['obs'] or a['tid']!=r['taxon'] or a['obs'] in owners or a['pix'] in pixels:
            omitted['conflict']+=1;continue
        sx=a['w']/r['width'];sy=a['h']/r['height']
        if abs(sx/sy-1)>.015:
            omitted['geometry']+=1;continue
        x,y,u,v=r['crop']
        left,top=math.ceil(sx*x),math.ceil(sy*y)
        edge=min(math.floor(sx*u)-left,math.floor(sy*v)-top)
        if edge<32:omitted['small']+=1;continue
        box=(left,top,left+edge,top+edge)
        j=len(bank)
        with Image.open(ROOT/a['path']) as im:
            im=ImageOps.exif_transpose(im)
            assert im.size==(a['w'],a['h'])
            arr[j]=np.asarray(im.crop(box).convert('RGB').resize((512,512),Image.Resampling.LANCZOS))
        owners[a['obs']]='donor';pixels.add(a['pix'])
        bank.append(dict(bank_id=j,photo=a['pid'],obs=r['obs'],split=r['split'],y=r['y'],crop=box,
                         original_hash=a['sha'],v1_bank_id=r['bank_id'],rgb_sha256=sha(arr[j].tobytes())))
        groups[r['split'],r['y']].append(j)
    arr.flush();del arr
    obj(D/'background_donors.json',bank)
    rng=random.Random(20261216)
    rows.sort(key=lambda x:(SPLITS.index(x['split']),x['pid']))
    for s in SPLITS:
        for y in range(20):
            assert groups[s,y],(s,y)
            sub=[x for x in rows if x['split']==s and x['y']==y]
            rng.shuffle(sub);others=[k for k in range(20) if k!=y];rng.shuffle(others)
            for n,x in enumerate(sub):
                z=others[n%19];x.update(same=rng.choice(groups[s,y]),cross=rng.choice(groups[s,z]),cross_y=z)
    for i,x in enumerate(rows):
        x['index']=i
        assert bank[x['same']]['split']==bank[x['cross']]['split']==x['split']
        assert bank[x['same']]['y']==x['y']!=bank[x['cross']]['y']
    obj(D/'manifest.json',rows)
    classes={s:[sum(x['split']==s and x['y']==y for x in rows) for y in range(20)] for s in SPLITS}
    meta=dict(version='v2-512-a',source_snapshot=SNAP,asof=asof,counts=counts,ids=ids,classes=classes,names=[BYID[t]['common'] for t in ids],
        initial_train=21542,excluded=skip,backgrounds=len(bank),bank_omitted=omitted,donors_by_split={s:[len(groups[s,y]) for y in range(20)] for s in SPLITS},
        donor_source='Reviewed V1 square coordinates mapped to V2 EXIF-oriented original photos within each split',
        seed=20261216,foregrounds=len(rows),sha256=digest(D/'manifest.json'),bank_sha256=digest(D/'bank512.npy'),
        donors_sha256=digest(D/'background_donors.json'),base=BASE,extra_test=EXTRA,split_rule='observation, not photographer',training=False)
    obj(D/'dataset.json',meta)
    status('prepared',f'資料就緒 · {len(rows):,} 張前景，{len(bank):,} 個空背景',counts=counts)
if __name__=='__main__':
    with lock('feature512_prepare'):
        try:make()
        except Exception as e:
            traceback.print_exc()
            if not (D/'dataset.json').exists():status('error','資料核對未通過 · '+str(e)[:170])
            raise
