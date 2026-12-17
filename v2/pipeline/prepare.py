"""Identity graph, locked V1 assignments, source audit and a V1-compatible second hash."""
from common import *
from collections import Counter,defaultdict
from PIL import Image,ImageOps
import numpy as np,cv2
def graph(c):
    parent={}
    def find(a):
        parent.setdefault(a,a)
        while a!=parent[a]:
            parent[a]=parent[parent[a]];a=parent[a]
        return a
    def add(pid,obs,author,observer):
        p=find('p'+str(pid))
        for name in ['o'+str(obs)]+['a'+norm(t) for t in [author,observer] if norm(t)]:
            k=find(name)
            if k!=p:parent[k]=p
    fixed={r['pid']:r for r in c.execute('select * from fixed')}
    for r in fixed.values():add(r['pid'],r['obs'],r['author'],r['observer'])
    values=defaultdict(list)
    for pid,obs,author,observer,tid in c.execute('select pid,obs,author,observer,tid from sources'):
        add(pid,obs,author,observer);values[pid].append((obs,tid))
    anchors=defaultdict(set)
    for pid,r in fixed.items():anchors[find('p'+str(pid))].add(r['split'])
    result=[]
    for pid,v in values.items():
        a=anchors[find('p'+str(pid))]
        if len(set(t for _,t in v))>1:route='check_taxon'
        elif pid in fixed:
            f=fixed[pid]
            if (f['obs'],f['tid']) not in v:route='check_identity'
            elif f['donor']:route='donor'
            elif f['split']!='train':route='frozen_'+f['split']
            elif a-{'train'}:route='hold_group'
            else:route='train'
        elif a-{'train'}:route='hold_group'
        elif len(v)>1:route='check_identity'
        else:route='train'
        result.append((route,pid))
    assert len(result)==c.execute('select count(*) from photo').fetchone()[0]
    # Only one update transaction. No new-to-Train photo may touch a non-Train component.
    assert all(not anchors[find('p'+str(pid))]-{'train'} for tag,pid in result if tag=='train')
    missing=[{k:r[k] for k in ('pid','obs','tid','split','donor')} for pid,r in fixed.items() if pid not in values]
    obj(RUN/'v1_missing.json',missing)
    summary={'fixed_missing':dict(Counter('donor' if r['donor'] else r['split'] for r in missing)),
        'routes':dict(Counter(t for t,p in result)),'source_links':sum(map(len,values.values())),'unique_photos':len(values),
        'unique_observations':c.execute('select count(distinct obs) from sources').fetchone()[0],
        'cross_split_components':sum(len(z)>1 for z in anchors.values())}
    obj(RUN/'group_audit.json',summary)
    with c:
        c.executemany('update photo set route=? where pid=?',result)
        put(c,'graph_done',stamp())
    say(summary)
def exact_phash(path):
    with Image.open(path) as im:
        sm=ImageOps.exif_transpose(im).convert('L').resize((32,32),Image.Resampling.LANCZOS)
    f=cv2.dct(np.asarray(sm,dtype=np.float32))[:8,:8].reshape(-1)
    return np.packbits(f>np.median(f[1:])).tobytes().hex()
def main():
    with lock('routing'):
        c=db();assert get(c,'catalog_done')
        cv2.setNumThreads(1)
        if not get(c,'graph_done'):graph(c)
        with c:c.execute('create table if not exists compat(pid integer primary key,ph text)')
        count=0
        while True:
            batch=c.execute("""select p.pid,p.path from photo p where p.dl='ok'
            and not exists(select 1 from compat a where p.pid=a.pid) limit 120""").fetchall()
            if not batch:
                if get(c,'fetch_done'):break
                time.sleep(25);continue
            buf=[]
            for pid,file in batch:
                try:ph=exact_phash(ROOT/file)
                except OSError as e:say('checksum review',pid,str(e)[:50]);ph=None
                buf.append((pid,ph))
            with c:
                c.executemany('insert or replace into compat values(?,?)',buf)
                count+=len(buf);put(c,'hash',stamp()+f' {count} checked in this pass')
        with c:put(c,'routing_done',stamp())
if __name__=='__main__':main()
