"""Build a provisional real-image selection and deficit-only rescue queues. No V1 mutations."""
from common import *
from collections import Counter,defaultdict
from PIL import Image,ImageOps
import io,random,itertools
sys.path.insert(0,str(PROJ/'v2_pilot'))
from infer import square
class Near:
    def __init__(self):self.b=defaultdict(list)
    def keys(self,h):
        for j in range(0,64,13):yield j,(h>>j)&8191
    def add(self,h,p):
        for k in self.keys(h):self.b[k].append((h,p))
    def query(self,h):
        for k in self.keys(h):
            for x,p in self.b.get(k,()):
                if (x^h).bit_count()<=4:return p
        return None
def rnd(p):return sha(f'{SEED}/{p}'.encode())
def order(eligible,limit):
    # Different observations first, then other useful views, with seeded tie-breaking.
    assert limit>=0
    candidate=sorted(eligible,key=lambda x:(x['grade'],-x['sharp'],rnd(x['pid'])))
    unique=set();seen=Near();out=[]
    for x in candidate:
        p=x['pid'];h=x['hash'];prior=seen.query(h)
        if x['obs'] in unique or prior is not None:x['grade']=max('B',x['grade'])
        if prior is not None:x['similar_to']=prior
        seen.add(h,p);unique.add(x['obs']);out.append(x)
    out.sort(key=lambda x:(x['grade'],rnd(x['pid'])))
    return out[:limit],out[limit:]
def split_rescue(w,h,boxes):
    """Return nonoverlapping square proposals with a margin; no species assignment."""
    def overlap(a,b):return a[0]<b[2] and b[0]<a[2] and a[1]<b[3] and b[1]<a[3]
    cand=[]
    for j,box in enumerate(boxes):
        if min(box[2]-box[0],box[3]-box[1])<32:continue
        others=boxes[:j]+boxes[j+1:]
        win=square(w,h,box,others,minimum=min(w,h,320))
        if win:cand.append((j,box,win))
    # The individually largest squares can overlap. Try progressively smaller centered squares.
    chosen=[]
    for j,box,win in sorted(cand,key=lambda v:-(v[1][2]-v[1][0])*(v[1][3]-v[1][1])):
        if any(overlap(win,q['window']) for q in chosen):
            win=square(w,h,box,boxes[:j]+boxes[j+1:]+[q['window'] for q in chosen],minimum=min(w,h,320))
        if win:chosen.append(dict(index=j,box=box,window=win))
    assert all(not overlap(a['window'],b['window']) for a,b in itertools.combinations(chosen,2))
    return chosen
def jsonlines(file,rows):
    temp=file.with_suffix('.part')
    with temp.open('w',encoding='utf8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    temp.replace(file)
def can_prioritize(c):
    # All protected hashes must participate in deduplication, even for photos without masks.
    if not all(get(c,k) for k in ('graph_done','fetch_done','routing_done')):return False
    if get(c,'priority_done') or get(c,'selection_done'):return False
    if c.execute("""select 1 from photo where dl='pending' or route is null or
            (dl='ok' and route='train' and stage in ('todo','hq','error')) limit 1""").fetchone():return False
    return not c.execute("""select 1 from photo p left join compat v using(pid) where p.dl='ok'
            and (p.pix is null or v.ph is null) limit 1""").fetchone()
def build(c,preview=False,early=False):
    assert get(c,'graph_done')
    if early:
        if preview or not can_prioritize(c):raise RuntimeError("incomplete training data or hashes")
    elif not preview:
        assert get(c,'hq_done') and get(c,'routing_done') and get(c,'fetch_done')
        assert not c.execute("select 1 from photo where dl='ok' and stage in ('todo','hq') limit 1").fetchone()
    dest=RUN/('priority_proposals' if early else 'selection_smoke' if preview else 'provisional')
    dest.mkdir(exist_ok=True)
    protect=Near();fixed=Counter();protected_pix=set()
    for f in c.execute("select pid,tid,donor,phash from fixed where split!='train' or donor=1"):
        protect.add(int(f['phash'],16),f['pid'])
        if not f['donor']:fixed[f['tid']]+=1
    for p,ph,pix in c.execute("""select p.pid,v.ph,p.pix from photo p left join compat v using(pid)
            where p.dl='ok' and (p.route like 'frozen_%' or p.route in ('donor','hold_group'))"""):
        if ph:protect.add(int(ph,16),p)
        protected_pix.add(pix)
    status=Counter();extra=[];pool=defaultdict(list);reasons=[];multis=defaultdict(list)
    seen={};labels=defaultdict(set)
    for pix,t in c.execute("select pix,tid from photo where dl='ok' and pix is not null group by pix,tid"):labels[pix].add(t)
    def skip(p,tid,n,detail=None):
        status[n]+=1;reasons.append(dict(pid=p,tid=tid,reason=n,detail=detail))
    for r in c.execute("""select p.pid,p.tid,p.obs,p.route,p.path,p.sha,p.pix,p.stage,p.grade,p.note,p.detail,p.w,p.h,v.ph
        from photo p left join compat v using(pid) where p.dl='ok' and p.stage not in ('todo','hq')
        order by coalesce(p.grade,'Z'),p.pid"""):
        p=r['pid'];t=r['tid'];stage=r['stage'];tag=r['route']
        if tag!='train':skip(p,t,tag);continue
        if not r['ph']:skip(p,t,'hash_pending');continue
        h=int(r['ph'],16)
        if r['pix'] in protected_pix:skip(p,t,'exclude_protected_exact');continue
        if len(labels[r['pix']])>1:skip(p,t,'species_conflict');continue
        conflict=protect.query(h)
        if conflict is not None:skip(p,t,'cross_group_check',conflict);continue
        d=json.loads(r['detail'] or '{}')
        if stage=='outpaint':extra.append(dict(pid=p,tid=t,obs=r['obs'],split='train',status='geometry_check',path=r['path']));continue
        if stage!='ready':
            if len(d.get('boxes',[]))>1:multis[t].append((p,r['obs'],r['w'],r['h'],d['boxes'],r['path']))
            skip(p,t,stage,r['note']);continue
        if r['pix'] in seen:skip(p,t,'exclude_duplicate',seen[r['pix']]);continue
        seen[r['pix']]=p
        assert r['grade'] in 'ABC' and d.get('window')
        assert out(p,'crops512').is_file() and out(p,'masks512').is_file()
        pool[t].append(dict(pid=p,tid=t,obs=r['obs'],split='train',grade=r['grade'],sharp=d['sharp'],hash=h,
                       crop=str(out(p,'crops512').relative_to(ROOT)),mask=str(out(p,'masks512').relative_to(ROOT)),source=r['path'],sha256=r['sha'],window=d['window']))
    summary={};primary=[];multi_queue=[];d_queue=[]
    limits={t:c.execute("select count(*) from photo where tid=? and route='train'",(t,)).fetchone()[0] for t in BYID}
    priorities=sorted(BYID,key=lambda t:limits[t]+fixed[t])
    for t in priorities:
        quota=5000-fixed[t]
        main,spare=order(pool[t],quota)
        primary+=main
        for r in spare:skip(r['pid'],t,'reserve')
        gap=quota-len(main)
        summary[t]=dict(name=BYID[t]['common'],fixed_slots=fixed[t],train_auto=len(main),grades=dict(Counter(r['grade'] for r in main)),gap_before_review=gap)
        if gap and not early:
            for p,obs,w,h,bxs,fn in multis[t]:
                wins=split_rescue(w,h,bxs)
                if wins:multi_queue.append(dict(pid=p,obs=obs,tid=t,source=fn,proposals=wins,requires='confirm_target_species_and_resegment'))
            d_queue.extend(r for r in extra if r['tid']==t)
    assert len(set(r['pid'] for r in primary))==len(primary)
    assert all(v['fixed_slots']+v['train_auto']<=5000 for v in summary.values())
    jsonlines(dest/'train_proposals.jsonl',primary);jsonlines(dest/'pending_or_reserved.jsonl',reasons)
    if not early:
        jsonlines(dest/'multi_review.jsonl',multi_queue);jsonlines(dest/'D_geometry_only.jsonl',d_queue)
    jsonlines(dest/'locked_v1.jsonl',({k:f[k] for k in ('pid','obs','tid','split','donor')} for f in c.execute("select * from fixed where donor=1 or split!='train' order by pid")))
    totals={'preview':preview,'train_only':early,'review_queues_included':not early,'created':stamp(),'independent_train_proposals':len(primary),'multi_sources':len(multi_queue),
        'multi_crop_proposals':sum(len(q['proposals']) for q in multi_queue),'D_pending':len(d_queue),'unselected':dict(status),'groups':summary}
    obj(dest/'summary.json',totals)
    if early:
        with c:put(c,'priority_done',stamp())
    elif not preview:
        with c:
            # Keep original routing reversible. Exclusions live only in pending_or_reserved.jsonl.
            put(c,'selection_done',stamp());put(c,'selection',stamp()+' provisional, review outstanding')
    say('priority' if early else 'preview' if preview else 'provisional',len(primary),'multi',len(multi_queue),'D',len(d_queue),dict(status))
def tests():
    a=[dict(pid=i,obs=i,grade='A' if i<4700 else 'B' if i<5300 else 'C',sharp=100,hash=int(rnd(i)[:16],16)) for i in range(5400)]
    l,s=order([dict(x) for x in a],5000);l2,_=order([dict(x) for x in reversed(a)],5000)
    assert len(l)==5000 and len(s)==400 and len({r['pid'] for r in l})==5000 and l2==l
    assert sum(x['grade']=='A' for x in l)==4700 and not any(x['grade']=='C' for x in l)
    z=Near();z.add(0,123);assert z.query(1|1<<15|1<<32|1<<55)==123 and z.query(31) is None
    x=split_rescue(1800,900,[[50,300,330,550],[1400,280,1700,650]])
    assert len(x)==2 and not split_rescue(800,800,[[100,200,500,700],[250,300,600,600]])
    print('PASS deterministic quota, pHash, disjoint crop and overlapping birds')
if __name__=='__main__':
    if '--smoke' in sys.argv:tests();build(db(),True)
    elif '--priority' in sys.argv:
        with lock('priority'):build(db(),early=True)
    else:
        with lock('selection'):build(db())
