"""Original-only durable fetch with independent image validation. Never delete a source."""
from common import *
import requests,threading,io,concurrent.futures as cf
import numpy as np
from PIL import Image,ImageOps
from scipy.fft import dctn
import psutil,cv2
cv2.setNumThreads(1)
from collections import deque
local=threading.local()
decode_slots=threading.BoundedSemaphore(2)
MAX_WORKERS=32
def rx():
    try:return {k:v.bytes_recv for k,v in psutil.net_io_counters(pernic=True).items()}
    except (OSError,RuntimeError):return {}
def receive_rate(prev,nxt,elapsed):
    return max([0]+[v-prev.get(k,v) for k,v in nxt.items()])*8/1e6/max(.01,elapsed)
class AutoSlots:
    """Use actual completed photos and bytes, backing off on local or remote pressure."""
    def __init__(self):
        self.window=[];self.previous=None;self.cool=0;self.full=0
    def note(self,n,ok,mb,duration,ram,cpu,bad,wire,now,limit):
        if self.window and self.window[-1][0]!=n:self.window=[]
        self.window.append((n,ok,mb,duration))
        self.full=self.full+1 if wire>=85 else 0
        # Network jobs retain the compressed body. At most two decoded images at once.
        if ram<1200:limit=min(14,limit)
        elif ram<1300:limit=min(20,limit)
        elif ram<1450:limit=min(26,limit)
        if n>limit and ram>=1050 and cpu<90 and not self.full and bad<3:
            self.previous=None
            return limit,'resource cap'
        if ram<1000 or cpu>=93:
            self.previous=None;self.cool=now+30
            return min(n,4),'local pressure'
        if ram<1100 or cpu>=90 or bad>=max(3,(ok+bad)*.1) or self.full>=2:
            self.previous=None;self.cool=now+30;self.full=0
            return max(4,n-max(3,n//4)),'resource or retry backoff'
        if len(self.window)<(2 if n<20 else 3):return n,'sample'
        dt=sum(a[3] for a in self.window);photos=sum(a[1] for a in self.window)/dt
        bandwidth=sum(a[2] for a in self.window)/dt
        self.window=[]
        if self.previous:
            old,oldp,oldmb=self.previous;self.previous=None
            if n>old and photos<oldp*.83 and bandwidth<oldmb*.83:
                self.cool=now+150
                return old,'slower at higher concurrency'
        if now<self.cool or ram<1150 or cpu>87 or wire>=78 or n>=limit:
            return n,'hold'
        self.previous=(n,photos,bandwidth)
        return min(n+6,limit),'increase'
def slot_limit(c):
    try:return max(4,min(MAX_WORKERS,int(get(c,'fetch_limit',str(MAX_WORKERS)))))
    except ValueError:return MAX_WORKERS
def validate(data):
    with Image.open(io.BytesIO(data)) as im:
        im.load();oriented=ImageOps.exif_transpose(im)
        im=oriented if oriented.mode=='RGB' else oriented.convert('RGB')
        w,h=im.size
        if w*h<16:raise ValueError('unusable dimensions')
        pix=sha(f'{w}x{h}:'.encode()+im.tobytes())
        g=np.asarray(im.convert('L').resize((32,32),Image.Resampling.LANCZOS),dtype=float)
        # Use the same decode for the original V1 comparison as well as V2.
        sm=g.astype(np.float32) if oriented.mode=='RGB' else np.asarray(oriented.convert('L').resize((32,32),Image.Resampling.LANCZOS),dtype=np.float32)
        d=cv2.dct(sm)[:8,:8].reshape(-1)
        local.compat=np.packbits(d>np.median(d[1:])).tobytes().hex()
        a=dctn(g,type=2)[:8,:8]
        ph=np.packbits(a>np.median(a)).tobytes().hex()
    return sha(data),pix,ph,w,h,len(data)
def fetch(r):
    pid,url=r['pid'],r['url']
    m=re.fullmatch(r'https://inaturalist-open-data\.s3(?:\.us-east-1)?\.amazonaws\.com/photos/(\d+)/original\.([a-zA-Z0-9]+)',url)
    if not m or int(m[1])!=pid:raise ValueError('source URL mismatch')
    dest=file_of(pid,m[2].lower())
    start=time.monotonic();header=0.0
    if dest.exists():data=dest.read_bytes()
    else:
        if not hasattr(local,'http'):
            local.http=requests.Session()
            local.http.headers.update({'User-Agent':'ML-BIRD-TW/2.0 research dataset'})
        resp=local.http.get(url,timeout=(12,65),allow_redirects=False)
        if resp.status_code!=200:raise RuntimeError('HTTP '+str(resp.status_code))
        data=resp.content;header=resp.elapsed.total_seconds()
    fetched=time.monotonic()
    with decode_slots:
        decode=time.monotonic();meta=validate(data)
    checked=time.monotonic()
    if not dest.exists():atomic(dest,data)
    assert dest.stat().st_size==len(data)
    local.profile=(header,fetched-start,decode-fetched,checked-decode,time.monotonic()-checked)
    return (str(dest.relative_to(ROOT)),*meta)
def fetch_pair(r):
    return fetch(r),local.compat,local.profile
def main(limit=0):
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    with lock('fetch'):
        c=db();init(c)
        with c:c.execute('create table if not exists compat(pid integer primary key,ph text)')
        count=fail=recent_ok=recent_bytes=recent_bad=0
        last=time.monotonic();net0=rx();ctrl=AutoSlots();profile=[]
        psutil.cpu_percent()
        capacity=min(20 if psutil.virtual_memory().available>=1200*2**20 else 10,slot_limit(c))
        queue=deque();active={};cool_until=0
        say('rolling downloads',capacity,'maximum',MAX_WORKERS)
        with cf.ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
            while True:
                now=time.monotonic()
                paused=(RUN/'PAUSE').exists() or space()<30 or now<cool_until
                if not active and (RUN/'STOP_fetch').exists():return
                if not paused and not (RUN/'STOP_fetch').exists():
                    if len(queue)<capacity:
                        used={x['pid'] for x in active.values()}|{x['pid'] for x in queue}
                        rows=c.execute("SELECT pid,url,tries FROM photo WHERE dl='pending' AND retry<=? ORDER BY retry,pid LIMIT 128",(time.time(),)).fetchall()
                        if rows:
                            late=c.execute("SELECT pid,url,tries FROM photo WHERE dl='pending' AND retry>0 AND retry<=? ORDER BY retry,pid LIMIT 16",(time.time(),)).fetchall()
                            for r in late+rows:
                                if r['pid'] not in used:queue.append(r);used.add(r['pid'])
                    while queue and len(active)<capacity and (not limit or count+len(active)<limit):
                        row=queue.popleft()
                        active[pool.submit(fetch_pair,row)]=row
                if not active:
                    if limit and count>=limit:break
                    if not paused and not queue and get(c,'catalog_done') and not c.execute("select 1 from photo where dl='pending' limit 1").fetchone():
                        with c:put(c,'fetch_done',stamp())
                        break
                    time.sleep(2);continue
                completed,_=cf.wait(active,timeout=2,return_when=cf.FIRST_COMPLETED)
                for f in completed:
                    r=active.pop(f);pid=r['pid'];tries=r['tries']+1;count+=1
                    try:info,compat,timing=f.result()
                    except Exception as e:
                        why=(type(e).__name__+' '+str(e)).split('https://')[0][:130]
                        fail+=1;recent_bad+=1;say('retry',pid,tries,why)
                        if 'HTTP 429' in why or 'HTTP 503' in why:
                            cool_until=time.monotonic()+30;capacity=4
                            ctrl=AutoSlots();ctrl.cool=cool_until+60
                        with c:c.execute('UPDATE photo SET dl=?,reason=?,tries=?,retry=?,updated=? WHERE pid=? AND dl=?',('failed' if tries>=5 else 'pending',why,tries,time.time()+min(900,10*(3**tries)),stamp(),pid,'pending'))
                    else:
                        with c:
                            saved=c.execute("UPDATE photo SET dl='ok',reason=NULL,path=?,sha=?,pix=?,phash=?,w=?,h=?,bytes=?,tries=?,updated=? WHERE pid=? AND dl='pending'",(*info,tries,stamp(),pid))
                            if saved.rowcount:c.execute('insert or replace into compat values(?,?)',(pid,compat))
                        profile.append(timing)
                        recent_ok+=1;recent_bytes+=info[-1]
                now=time.monotonic()
                if now-last>=15:
                    ram=psutil.virtual_memory().available/2**20;cpu=psutil.cpu_percent()
                    net=rx();span=now-last;wire=receive_rate(net0,net,span);net0=net
                    mb=recent_bytes/1e6
                    med=np.median(profile,axis=0).tolist() if profile else [0.0]*5
                    profile.clear()
                    new,reason=ctrl.note(capacity,recent_ok,mb,span,ram,cpu,recent_bad,wire,now,slot_limit(c))
                    if med[2]>.6:
                        new=min(new,max(4,capacity-3));reason='decode queue pressure'
                    if now<cool_until:new=4
                    new=min(new,slot_limit(c))
                    msg=f'{count} attempts {fail} retries | {capacity} workers | {recent_ok/span:.2f} images/s {mb/span:.2f} MB/s | free {ram:.0f} MiB CPU {cpu:.0f}% | RX {wire:.2f} Mbps | next {new} ({reason})'
                    say(msg)
                    window=dict(time=stamp(),workers=capacity,next_workers=new,reason=reason,seconds=round(span,3),
                          ok=recent_ok,bytes=recent_bytes,bad=recent_bad,rx_mbps=round(wire,2),
                          cpu=cpu,free_mib=round(ram),median_ms=dict(zip(['headers','fetch','decode_wait','validate','disk'],[round(x*1000,2) for x in med])))
                    with c:
                        put(c,'fetch',stamp()+' '+msg);put(c,'slots',new);put(c,'fetch_window',json.dumps(window))
                    try:
                        with (RUN/'fetch_windows.jsonl').open('a',encoding='utf8') as fp:
                            fp.write(json.dumps(window,separators=(',',':'))+'\n')
                    except OSError as e:say('metrics',type(e).__name__)
                    capacity=new
                    recent_ok=recent_bytes=recent_bad=0;last=now
        beat(c,'fetch',f'finished pass {count}, {fail} retries');say('pass complete',count,fail)
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 0)
