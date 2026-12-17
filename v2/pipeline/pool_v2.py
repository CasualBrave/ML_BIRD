"""Data-first pool + separate, provisional, observation-safe RGB-only trial."""
from common import *
from pool_policy import boundaries,rgb_trial
from select_v2 import Near,order,jsonlines
from collections import Counter,defaultdict
from PIL import Image
import psutil

def pair_index():
    # Completed DB rows are committed after PNGs are published with atomic renames.
    # Rebuild both indexes for each export; ignore partial files and noncanonical names.
    def collect(folder):
        ids=set()
        for num in range(1000):
            parent=ROOT/folder/f'{num:03d}'
            try:
                with os.scandir(parent) as entries:
                    for e in entries:
                        stub,ext=os.path.splitext(e.name)
                        if ext!='.png' or not stub.isascii() or not stub.isdecimal():continue
                        p=int(stub)
                        if str(p)==stub and p%1000==num and e.is_file(follow_symlinks=False):ids.add(p)
            except FileNotFoundError:continue
        return ids
    return collect('crops512') & collect('masks512')

def make_pool():
    start=time.perf_counter()
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    c=sqlite3.connect(DB.as_uri()+'?mode=ro',uri=True,timeout=30)
    c.row_factory=sqlite3.Row
    c.execute("begin")
    assert get(c,'graph_done') and get(c,'catalog_done')
    asof=stamp()
    blocked,obs=boundaries(c)
    # Separate hashes for actual protected images vs. non-training observations.
    protect=Near();protect_pix=set();conflict=set();label={};missing=0
    fixed=set()
    for p,o,h in c.execute("select pid,obs,phash from fixed where split!='train' or donor=1"):
        fixed.add(p);protect.add(int(h,16),p)
    for p,t,pix,h in c.execute("select p.pid,p.tid,p.pix,v.ph from photo p left join compat v using(pid) where p.dl='ok'"):
        if label.setdefault(pix,t)!=t:conflict.add(pix)
        if p in blocked:
            protect_pix.add(pix)
            if h:protect.add(int(h,16),p)
            else:missing+=1
    del label
    all_routes=Counter()
    for p,rt,dl in c.execute("select pid,route,dl from photo"):
        if rt=='hold_group':all_routes['old_held_observation' if p in blocked else 'old_held_reopened']+=1
        if p in blocked and dl!='ok':missing+=1
        if rt=='train' and p in blocked:all_routes['formerly_train_blocked']+=1
    pending=c.execute("select count(*) from photo where dl='pending'").fetchone()[0]
    rows=c.execute("""select p.pid,p.tid,p.obs,p.path,p.route,p.stage,p.note,p.grade,p.detail,p.sha,p.pix,p.updated,v.ph
        from photo p left join compat v using(pid) where p.dl='ok' and
        (p.stage='ready' or (p.stage='review' and p.note in ('fragment','missing_tip','multi_species_check')))
        order by case p.stage when 'ready' then 0 else 1 end,p.grade,
        case p.route when 'train' then 0 else 1 end,p.pid""").fetchall()
    c.rollback();c.close()
    say('protected hashes loaded',asof,'pending',pending,'originals to check',missing,dict(all_routes))
    ids=json.loads((FROZEN/'dataset.json').read_text(encoding='utf8'))['ids']
    assert len(set(ids))==len(ids)==20
    f=RUN/'early_train'/asof.replace(':','')
    f.mkdir(parents=True,exist_ok=False)
    files_at=time.perf_counter()
    pairs=pair_index()
    scanned=time.perf_counter()
    ledger=[];seen={};pool=defaultdict(list);val=[];rejections=Counter();matrix=Counter()
    for r in rows:
        p,t,o,rt=r['pid'],r['tid'],r['obs'],r['route']
        d=json.loads(r['detail']);reason=r['note']
        if r['stage']=='ready':kind='auto_mask'
        elif rgb_trial(d,reason):kind='rgb_only'
        elif reason=='multi_species_check' and d.get('recheck_count')==1 and not d['tiny'].get('flags'):
            kind='confirm_species'
        else:continue
        tag='original' if rt=='train' else 'reopened' if rt=='hold_group' else rt
        x=dict(pid=p,obs=o,tid=t,name=BYID[t]['common'],y=ids.index(t),old_route=rt,
               crop=str(out(p,'crops512').relative_to(ROOT)),quality=kind,grade=r['grade'],reason=reason,
               mask=str(out(p,'masks512').relative_to(ROOT)) if kind=='auto_mask' else None,
               source=r['path'],sha256=r['sha'],window=d.get('window'),updated=r['updated'])
        decision=None
        if p in blocked or o in obs or rt not in ('train','hold_group'):
            decision='protected' if p in fixed else 'observation_or_identity'
        elif kind=='confirm_species':decision='confirm_species'
        elif not r['ph'] or not r['pix']:decision='hash_pending'
        elif r['pix'] in protect_pix:decision='protected_exact'
        elif r['pix'] in conflict:decision='species_conflict'
        elif protect.query(int(r['ph'],16)) is not None:decision='protected_near'
        elif r['pix'] in seen:decision='exact_duplicate'
        elif not d.get('window') or p not in pairs:decision='file_check'
        if rt=='frozen_validation' and kind=='auto_mask':
            assert p in fixed and o in obs and p in pairs
            val.append(dict(x,split='validation'))
        ledger.append(dict(x,trial_check=decision or 'eligible'))
        if decision:
            rejections[(tag,kind,decision)]+=1;continue
        seen[r['pix']]=p
        x['sharp']=d['sharp'];x['hash']=int(r['ph'],16)
        if kind=='rgb_only':x['grade']=max('B',x['grade'])
        pool[t].append(x)
        matrix[(tag,kind)]+=1
    trial=[]
    for t in ids:
        main,extra=order(pool[t],len(pool[t]))
        assert not extra
        trial.extend(dict(x,split='train') for x in main)
    assert all({r[k] for r in trial}.isdisjoint(r[k] for r in val) for k in ('pid','obs','sha256'))
    assert all(x['pid'] not in blocked and x['obs'] not in obs and x['quality']!='confirm_species' for x in trial)
    assert all(x['mask'] is None for x in trial if x['quality']=='rgb_only')
    assert all('split' not in r for r in ledger)
    # The pool is uncapped. A final split, quota and species review can be applied later.
    jsonlines(f/'pool.jsonl',ledger)
    meta=dict(snapshot=asof,provisional=True,input_size=512,root=str(ROOT),class_order=ids,
              use='RGB trial only, observation groups. No final assignments. Recheck protected hashes after download.',
              pending_downloads=pending,unavailable_protected_originals=missing,source_groups=dict(all_routes),
              unassigned_pool=dict(Counter(x['quality'] for x in ledger)),
              trial_counts={'/'.join(k):n for k,n in matrix.items()},withheld={'/'.join(k):n for k,n in rejections.items()})
    for split,items in [('train',trial),('validation',val)]:
        seen=set();classes=Counter();obs_seen=set();single=[]
        for i,x in enumerate(items):
            x['index']=i;classes[x['name']]+=1
            if x['obs'] not in obs_seen:single.append(x);obs_seen.add(x['obs'])
            k=(x['quality'],x['tid'])
            if k not in seen:
                with Image.open(ROOT/x['crop']) as im:
                    im.load();assert im.size==(512,512) and im.mode=='RGB'
                if x['mask']:
                    with Image.open(ROOT/x['mask']) as m:
                        m.load();assert m.size==(512,512) and m.getbbox()
                seen.add(k)
        assert len(classes)==20 and len(set(r['pid'] for r in items))==len(items)
        file=f/(split+'.jsonl')
        jsonlines(file,items)
        meta[split]=dict(images=len(items),observations=len(obs_seen),classes=dict(classes.most_common()),
              decoded_samples=len(seen),sha256=sha(file.read_bytes()))
        if split=='train':jsonlines(f/'one_per_observation.jsonl',(dict(r,index=i) for i,r in enumerate(single)))
    meta['timing_s']=dict(source=round(files_at-start,3),pair_index=round(scanned-files_at,3),
                            select_export=round(time.perf_counter()-scanned,3),total=round(time.perf_counter()-start,3))
    say('Timing',meta['timing_s'])
    obj(f/'summary.json',meta)
    obj(RUN/'latest_pool.json',dict(folder=str(f),**meta))
    say('POOL',str(f),meta['trial_counts'],'validation',len(val),'train',len(trial),
        'unique observations',meta['train']['observations'],'review',meta['unassigned_pool'])
    say('reopened checks',{k:n for k,n in meta['withheld'].items() if k.startswith('reopened/auto_mask')})
    return f
if __name__=='__main__':
    with lock('pool_snapshot'):make_pool()
