"""Temporary priority for the RGB baseline. The original queues always remain intact."""
from common import *
from collections import defaultdict,deque

def enabled():
    try:
        cfg=json.loads((RUN/'trial_focus.json').read_text(encoding='utf8'))
        return cfg['started']<=time.time()<cfg['until']
    except (KeyError,TypeError,ValueError,OSError):
        return False

def pack(rows):
    # Bound look-ahead to four regular blocks. No image decoding or padding.
    by_shape=defaultdict(list)
    for r in rows:by_shape[r['w'],r['h']].append(r)
    groups=[];tail=[]
    for items in by_shape.values():
        cut=len(items)//4*4
        groups.extend(items[:cut]);tail.extend(items[cut:])
    return groups+tail

class Window:
    def __init__(self):self.queue=deque()
    def take(self,c,n):
        if not self.queue:
            # Leave all frozen test, probe and donor photos in the database.
            # Exact ratios are bounded, not sampling: every fetched row is consumed.
            look=4*n
            sql="select * from photo where stage='todo' and dl='ok' and "
            def fetch(where,count):
                return c.execute(sql+where+" order by pid limit ?",(count,)).fetchall()
            a="route in ('train','frozen_validation') and pid not in (select pid from temp.late)"
            b="pid in (select pid from temp.reopened)"
            again=fetch(b,look//4)
            orig=fetch(a,look-len(again))
            if len(again)+len(orig)<look:
                again=fetch(b,look-len(orig))
            assert len({r['pid'] for r in orig+again})==len(orig)+len(again)
            orig=deque(pack(orig));again=deque(pack(again))
            while orig or again:
                k=min(n,len(again),max(n//4,n-len(orig)))
                self.queue.extend(orig.popleft() for _ in range(min(len(orig),n-k)))
                self.queue.extend(again.popleft() for _ in range(k))
        return [self.queue.popleft() for _ in range(min(n,len(self.queue)))]

def hq_filter(c):
    # Leave rare rescue outcomes pending until the trial window closes.
    # Tiny completion always unlocks the full queue, including the final drain.
    if enabled() and not get(c,'tiny_done'):
        return " and note in ('fragment','missing_tip','disagree')"
    return ''

def active_hq(c):
    return c.execute("select count(*) from photo where stage='hq' and dl='ok'"+hq_filter(c)).fetchone()[0]
