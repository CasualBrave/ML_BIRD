"""Adaptive batch spacing and reuse for byte-identical background-only inputs."""
import json,time,statistics
import numpy as np
from feature_data import D,RUN,obj,stamp,say
class Pace:
    # Time each interval end to end, including reads, checkpoints and GPU cooling.
    def __init__(self):
        self.gaps=(0.,.095,.17,.095,.17,0.,.17,0.,.095)
        self.gap=0.
        self.history=[]
        self.t=time.monotonic()
        self.n=0
        self.selected=None
        self.recent=[]
        self.wall=self.t
        # Compare matched, warmed-up 45-second periods. Exclude the initial cold boost.
        bench=D/'speed_windows_trial.json'
        if bench.is_file():
            hist=json.loads(bench.read_text(encoding='utf8'))['history']
            def rate(ms):
                full=[r for r in hist if r['seconds']>=45 and r['gap_ms']==ms][:2]
                if len(full)<2:return None
                return round(sum(r['vectors'] for r in full)/sum(r['seconds'] for r in full),3)
            normal,spaced=rate(0),rate(95)
            if normal and spaced:
                self.gap=.095 if spaced>1.05*normal else 0.
                self.selected=dict(gap_ms=round(self.gap*1000),baseline=normal,matched_95=spaced)
                obj(D/'speed_live.json',dict(history=[],selected=self.selected))

    def tick(self,items,read,sync,encode):
        if self.gap:time.sleep(self.gap)
        self.n+=items
        self.recent.append((read,sync,encode))
        now=time.monotonic()
        seconds=now-self.t
        if seconds<(12 if self.selected is None else 45):return
        a=np.asarray(self.recent).sum(axis=0)
        rec=dict(time=stamp(),gap_ms=round(1000*self.gap),seconds=round(seconds,2),vectors=self.n,
                 rate=round(self.n/seconds,2),wait_s=round(float(a[0]),3),flush_s=round(float(a[1]),3),inference_s=round(float(a[2]),3))
        self.history.append(rec)
        if self.selected is None:
            if len(self.history)<len(self.gaps):
                self.gap=self.gaps[len(self.history)]
            else:
                def avg(g):
                    times=[r for r in self.history if r['gap_ms']==round(1000*g)]
                    return sum(r['vectors'] for r in times)/sum(r['seconds'] for r in times)
                rates={str(int(1000*g)):round(avg(g),2) for g in sorted(set(self.gaps))}
                best=max(set(self.gaps),key=avg)
                if avg(best)<1.05*avg(0):best=0.
                self.gap=best
                self.selected=dict(gap_ms=round(best*1000),rates=rates,baseline=rates['0'])
        elif self.gap and len(self.history)>=3:
            # Fall back to uninterrupted processing if the gain does not persist.
            if max(x['rate'] for x in self.history[-3:])<.96*self.selected['baseline']:
                self.gap=0.
                self.selected['fallback']=stamp()
        obj(D/'speed_live.json',dict(started=self.wall,history=self.history,selected=self.selected))
        self.t=now;self.n=0;self.recent=[]
class BackgroundCache:
    """Pack 5 unique views per test image. Scatter the sixth by exact RGB hash, never by class."""
    def __init__(self,rows,bank,donors,encode,validate,heartbeat):
        import hashlib
        self.cache={};self.encode=encode
        ids=sorted({x['same'] for x in rows})
        for i in range(0,len(ids),12):
            heartbeat()
            ix=ids[i:i+12]
            imgs=[bank[j] for j in ix]
            for j,arr in zip(ix,imgs):
                if hashlib.sha256(arr.tobytes()).hexdigest()!=donors[j]['rgb_sha256']:
                    raise ValueError('background bytes changed')
            feats=encode(imgs+[imgs[-1]]*(12-len(imgs)))
            for t,j in enumerate(ix):self.cache[j]={k:v[t].copy() for k,v in feats.items()}
        self.same=[x['same'] for x in rows]
        self.check=validate
        self.heartbeat=heartbeat
        self.hit=False
        self.paths=ids
    def batch(self,ims,start):
        assert len(ims)%6==0
        unique=[x for j,x in enumerate(ims) if j%6!=3]
        items=[]
        for j in range(0,len(unique),12):
            self.heartbeat()
            part=unique[j:j+12]
            items.append(self.encode(part+[part[-1]]*(12-len(part))))
        out={}
        for k in items[0]:
            singles=np.concatenate([d[k] for d in items],axis=0)[:len(unique)]
            a=np.empty((len(ims),singles.shape[1]),dtype=singles.dtype)
            a[np.arange(len(ims))%6!=3]=singles
            a[3::6]=np.stack([self.cache[j][k] for j in self.same[start:start+len(ims)//6]])
            out[k]=a
        if not self.hit:
            ref=self.encode(ims[:12])
            self.check(all(np.array_equal(out[k][:12],ref[k]) for k in ref))
            self.hit=True
        return out
