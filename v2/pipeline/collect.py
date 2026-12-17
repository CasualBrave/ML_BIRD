"""Page all 20 species. Save a page and its cursor together. No per-species quota here."""
from common import *
import requests,threading,concurrent.futures as cf
from urllib.parse import urlparse
ID='50c9509d-22c7-4a22-a47d-8c48425ef4a7'
URL='https://api.gbif.org/v1/occurrence/search'
SIZE=300
def parse(sp,r):
    if r.get('datasetKey')!=ID or r.get('countryCode')!='TW' or r.get('occurrenceStatus')=='ABSENT' or (str(r.get('taxonID'))!='1585373' if sp['id']==1585373 else r.get('species')!=sp['species']):return None,'taxon_or_place',[]
    m=re.fullmatch(r'https?://(?:www\.)?inaturalist.org/observations/(\d+)/?',r.get('occurrenceID',''))
    dt=(r.get('eventDate') or '')[:10]
    if not m or not re.fullmatch(r'\d{4}-\d\d-\d\d',dt) or dt>'2026-12-01':return None,'date_or_observation',[]
    obs=int(m[1]);links=[]
    for a in r.get('media',[]):
        url=a.get('identifier','')
        p=re.fullmatch(r'https://inaturalist-open-data\.s3(?:\.us-east-1)?\.amazonaws\.com/photos/(\d+)/original\.([a-zA-Z0-9]+)',url)
        if not p or a.get('type')!='StillImage':continue
        author=(a.get('creator') or a.get('rightsHolder') or '').strip();lic=a.get('license','')
        if not author or not re.fullmatch(r'https?://creativecommons\.org/(?:licenses/(by|by-nc)|publicdomain/(zero))/[0-9.]+/?(?:legalcode)?',lic):continue
        links.append((int(p[1]),sp['id'],obs,int(r['key']),author,r.get('recordedBy') or author,lic,dt,url))
    return obs,'kept' if links else 'no_eligible_original',links
def work(sp,off):
    t=sp['id']
    r=requests.get(URL,params=dict(datasetKey=ID,country='TW',mediaType='StillImage',limit=SIZE,offset=off,**({'taxonID':'1585373'} if t==1585373 else {'scientificName':sp['species']})),timeout=(12,60),headers={'User-Agent':'ML-BIRD-TW/2.0 educational image metadata'})
    r.raise_for_status()
    j=r.json();raw=j['results'];links=[];rec=[]
    assert j['offset']==off and (j['endOfRecords'] or len(raw)==SIZE)
    for row in raw:
        o,why,pts=parse(sp,row);rec.append((t,int(row['key']),o,why));links.extend(pts)
    return (t,off,len(raw),j['count'],int(j['endOfRecords']),stamp()),rec,links
def savepage(c,p):
    page,records,links=p
    with c:
        c.executemany('INSERT OR REPLACE INTO records VALUES(?,?,?,?)',records)
        c.executemany('INSERT OR IGNORE INTO sources VALUES(?,?,?,?,?,?,?,?,?)',links)
        c.executemany('INSERT OR IGNORE INTO photo(pid,tid,obs,url) VALUES(?,?,?,?)',[(x[0],x[1],x[2],x[8]) for x in links])
        c.execute('INSERT OR REPLACE INTO pages VALUES(?,?,?,?,?,?)',page)
        put(c,'catalog',stamp()+' paging')
    say(*page[:5],'photos',len(links))
def remaining(c):
    # Visit each species before moving to its second page, so a transient failure never blocks the others.
    tasks=[]
    for sp in SPEC:
        done={r[0]:r for r in c.execute('SELECT off,n,total,ended FROM pages WHERE tid=?',(sp['id'],))}
        n=max([1]+[r[2] for r in done.values()])
        if 0 in done and done[0][2]==0:done={}
        for off in range(0,n,SIZE):
            if off not in done:tasks.append((sp,off))
        if done and not any(r[3] for r in done.values()) and max(done)+SIZE>=n:tasks.append((sp,max(done)+SIZE))
    return sorted(tasks,key=lambda z:z[1])
def main(limit=0):
    with lock('catalog'):
        c=db();init(c);fail=0
        if get(c,'catalog_done'):say('Catalog already complete');return
        while True:
            todo=remaining(c)
            if not todo:break
            if limit:todo=todo[:limit]
            retry=0
            with cf.ThreadPoolExecutor(max_workers=3) as pool:
                jobs={pool.submit(work,*v):v for v in todo}
                for f in cf.as_completed(jobs):
                    try:savepage(c,f.result())
                    except Exception as e:
                        say('retry',jobs[f][0]['id'],jobs[f][1],str(e)[:260]);retry+=1
            if limit:return
            if retry:
                fail+=1;time.sleep(min(240,5*2**min(6,fail)))
        for sp in SPEC:
            tid=sp['id']
            r=c.execute('SELECT sum(n),max(total),min(total),sum(ended) FROM pages WHERE tid=?',(tid,)).fetchone()
            got=c.execute('SELECT count(*) FROM records WHERE tid=?',(tid,)).fetchone()[0]
            if not (r[0]==r[1]==r[2]==got and r[3]==1):
                say('AUDIT',tid,list(r),got)
                # Re-read inconsistent pages as a complete species snapshot. Replace only if consistent.
                first=work(sp,0)
                pages=[first]+[work(sp,k) for k in range(SIZE,first[0][3],SIZE)]
                keys={v[1] for pg in pages for v in pg[1]}
                if len(keys)!=first[0][3] or not pages[-1][0][4]:raise RuntimeError('GBIF moving snapshot '+str(tid))
                with c:
                    for tbl in ['pages','records','sources']:c.execute('DELETE FROM '+tbl+' WHERE tid=?',(tid,))
                    for pg,records,links in pages:
                        c.executemany('INSERT INTO records VALUES(?,?,?,?)',records)
                        c.executemany('INSERT OR IGNORE INTO sources VALUES(?,?,?,?,?,?,?,?,?)',links)
                        c.executemany('INSERT OR IGNORE INTO photo(pid,tid,obs,url) VALUES(?,?,?,?)',[(x[0],x[1],x[2],x[8]) for x in links])
                        c.execute('INSERT INTO pages VALUES(?,?,?,?,?,?)',pg)
            if c.execute('SELECT count(*) FROM sources WHERE tid=?',(tid,)).fetchone()[0]<1000:raise RuntimeError('unexpected low count '+str(tid))
        with c:put(c,'catalog_done',stamp());put(c,'catalog',stamp()+' complete')
        say('All 20 species paged',c.execute('select count(*) from photo').fetchone()[0])
if __name__=='__main__':main(int(sys.argv[1]) if len(sys.argv)>1 else 0)
