"""V2 data first. Group observations without assigning a ready photo to a final split."""
from common import *
from trial_focus import Window,enabled
_focus=Window()

def boundaries(c):
    # Keep all photos from the same observation together. A photo listed
    # under multiple observations propagates the hold through every link.
    if not get(c,'graph_done'):raise RuntimeError('source graph incomplete')
    fixed=list(c.execute("select pid,obs from fixed where split!='train' or donor=1"))
    pids={p for p,o in fixed}
    obs={o for p,o in fixed}
    pids.update(x[0] for x in c.execute("select pid from photo where route in ('check_taxon','check_identity')"))
    while True:
        before=len(pids),len(obs)
        for p,o in c.execute('select pid,obs from sources'):
            if p in pids or o in obs:
                pids.add(p);obs.add(o)
        if before==(len(pids),len(obs)):break
    return pids,obs

def prepare_queue(c):
    # Per-worker TEMP tables. No writes to the catalog, original route or assignments.
    blocked,_=boundaries(c)
    c.execute("create temp table if not exists late(pid integer primary key)")
    c.execute("create temp table if not exists reopened(pid integer primary key)")
    delay=[];again=[]
    for p,route in c.execute("select pid,route from photo where route in ('train','hold_group','check_taxon','check_identity')"):
        if p in blocked:delay.append((p,))
        elif route=='hold_group':again.append((p,))
    with c:
        for name,rows in [('late',delay),('reopened',again)]:
            c.execute('delete from temp.'+name)
            c.executemany('insert into temp.'+name+' values (?)',rows)
    say('Observation queue',len(again),'reopened',len(delay),'later')
    return len(again),len(delay)

def next_rows(c,want,n):
    if want=='todo' and n==48 and enabled():
        part=_focus.take(c,n)
        if part:return part
    else:
        _focus.queue.clear()
    # Include both queues in each block. When one empties, use all available slots.
    start="select * from photo where stage=? and dl='ok' and "
    def read(condition,limit):
        return c.execute(start+condition+' order by pid limit ?',(want,limit)).fetchall()
    # HQ queue is small; do not withhold any rechecks from it.
    if want=='hq':return read('1',n)
    alt=read('pid in (select pid from temp.reopened)',max(1,n//4))
    orig=read('pid not in (select pid from temp.late) and pid not in (select pid from temp.reopened)',n-len(alt))
    if len(alt)+len(orig)<n:
        alt=read('pid in (select pid from temp.reopened)',n-len(orig))
    batch=orig+alt
    if len(batch)<n:batch+=read('pid in (select pid from temp.late)',n-len(batch))
    assert len({r['pid'] for r in batch})==len(batch)
    return batch

def rgb_trial(d,note):
    # Trial only. A stable, isolated full-color crop may be usable even if
    # the edge or topology of its mask is uncertain. Never approve that mask here.
    if note not in ('fragment','missing_tip') or len(d.get('boxes',[]))!=1:return False
    t=d.get('tiny',{});h=d.get('hq',{})
    if h.get('flags')!=[note] or d.get('model')!='hq' or not d.get('window'):return False
    if not set(t.get('flags',[]))<={'fragment','missing_tip'}:return False
    if not (d['scores'][0]>=.80 and d['after']>=.01 and d['sharp']>=30 and
            h['score']>=.90 and t.get('score',0)>=.88 and h['iou_previous']>=.90 and
            min(h['coverage'],t.get('coverage',0))>=.82 and t.get('iou_previous',0)>=.72):return False
    a,b,x,y=d['window'];side=x-a
    if side<320 or side!=y-b:return False
    # Require all three localizations inside the crop with a small safety margin.
    margin=max(2,round(.008*side))
    for box in (d['boxes'][0],t.get('bbox'),h.get('bbox')):
        if not box:return False
        l,u,r,v=box
        if min(l-a,u-b,x-r,y-v)<margin or min(r-l,v-u)<32:return False
    return True
