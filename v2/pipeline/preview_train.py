"""Export an interim 512px baseline snapshot. Never mark formal V2 selection complete."""
from common import *
import select_v2 as selector
from collections import Counter
from PIL import Image
import psutil

def export():
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    c=sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True,timeout=20)
    c.row_factory=sqlite3.Row
    c.execute('BEGIN')
    assert get(c,'graph_done') and get(c,'catalog_done')
    asof=stamp()
    dest=RUN/'early_train'/asof.replace(':','')
    dest.mkdir(parents=True,exist_ok=False)
    ids=json.loads((FROZEN/'dataset.json').read_text(encoding='utf8'))['ids']
    assert set(ids)==set(BYID) and len(ids)==20
    count=dict(c.execute("select route,count(*) from photo where stage='ready' group by route"))
    pending=c.execute("select count(*) from photo where dl='pending'").fetchone()[0]
    absent=c.execute("select count(*) from photo where route in ('hold_group','donor','frozen_validation','frozen_probe','frozen_test') and dl!='ok'").fetchone()[0]
    say('snapshot',asof,'train before filters',count['train'],'ready in all groups',sum(count.values()),'missing protected originals',absent)
    # Reuse the production selector in preview mode, including split protection
    # and the species quotas. Its scratch files stay inside this snapshot.
    original_run=selector.RUN
    try:
        selector.RUN=dest
        selector.build(c,preview=True)
    finally:
        selector.RUN=original_run
    scratch=dest/'selection_smoke'
    train=[json.loads(line) for line in (scratch/'train_proposals.jsonl').read_text(encoding='utf8').splitlines()]
    val=[]
    for r in c.execute("""select p.pid,p.tid,p.obs,p.grade,p.sha,p.path from photo p
           join fixed f on f.pid=p.pid and f.tid=p.tid and f.obs=p.obs
           where p.route='frozen_validation' and p.dl='ok' and p.stage='ready'
           and f.split='validation' and f.donor=0 order by p.pid"""):
        p=r['pid']
        val.append(dict(pid=p,tid=r['tid'],obs=r['obs'],grade=r['grade'],sha256=r['sha'],source=r['path'],
            split='validation',crop=str(out(p,'crops512').relative_to(ROOT)),mask=str(out(p,'masks512').relative_to(ROOT))))
    c.rollback()
    c.close()
    assert all({x[k] for x in train}.isdisjoint(x[k] for x in val) for k in ('pid','obs','sha256'))
    summary={'snapshot':asof,'provisional':True,'root':str(ROOT),'input_size':512,
        'use':'Original RGB baseline only. Recheck against the final protected source hashes before reporting.',
        'pending_downloads':pending,'unavailable_protected_originals':absent,'auto_ready_by_route':count,
        'pre_filter_train':count['train'],'excluded_train':count['train']-len(train),'class_order':ids}
    for split,rows in [('train',train),('validation',val)]:
        classes=Counter(x['tid'] for x in rows)
        assert set(classes)==set(ids) and len({x['pid'] for x in rows})==len(rows)
        tested=set()
        for i,x in enumerate(rows):
            x.update(y=ids.index(x['tid']),index=i,name=BYID[x['tid']]['common'])
            assert x['split']==split and x['grade'] in ('A','B','C')
            if split=='validation':
                assert all((ROOT/x[k]).is_file() for k in ('crop','mask'))
            if x['tid'] not in tested:
                with Image.open(ROOT/x['crop']) as rgb, Image.open(ROOT/x['mask']) as mask:
                    rgb.load();mask.load()
                    assert rgb.size==mask.size==(512,512) and rgb.mode=='RGB' and mask.getbbox()
                tested.add(x['tid'])
        summary[split]={'images':len(rows),'observations':len(set(x['obs'] for x in rows)),
            'grades':dict(Counter(x['grade'] for x in rows)),'classes':{BYID[k]['common']:v for k,v in classes.most_common()},
            'decoded_pairs':len(tested)}
        file=dest/(split+'.jsonl')
        selector.jsonlines(file,rows)
        summary[split]['sha256']=sha(file.read_bytes())
        print(split,summary[split],flush=True)
    obj(dest/'summary.json',summary)
    say('complete',dest,'excluded',summary['excluded_train'])
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict-v1',action='store_true',help='reproduce the original photographer-isolated trial')
    parser.add_argument('--audit-masks',action='store_true',help='compare stored Tiny/HQ masks for flexible RGB candidates')
    args=parser.parse_args()
    if args.strict_v1:
        if args.audit_masks:parser.error('mask audit is for flexible snapshots only')
        export()
    else:
        from pool_v2 import make_pool
        with lock('pool_snapshot'):folder=make_pool()
        if args.audit_masks:
            from mask_audit import run
            from mask_view import render
            run(folder);render(folder)
