"""Bounded pilot only: 3 species, <=5 Original images each. Never writes to formal data."""
from pathlib import Path
import json, hashlib, gzip, requests, re, unicodedata, io, time, sys
from PIL import Image, ImageOps
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent.parent
BASE = Path(r'D:\data\ML_BIRD_V2\pilot_20261216')
FROZEN = ROOT/'ML_BIRD/frozen'
SPECIES = {'大白鷺','五色鳥','野鴿'}
ID = '50c9509d-22c7-4a22-a47d-8c48425ef4a7'
def save(path,obj):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj, ensure_ascii=False,indent=1),encoding='utf8')
    tmp.replace(path)
def norm(s):
    return ' '.join(unicodedata.normalize('NFKC',s or '').casefold().split())
def identifiers(r):
    return ['obs:'+str(r['obs']), 'photo:'+str(r['photo'])]+['credit:'+norm(r[k]) for k in ('author','observer') if norm(r[k])]
def query(sp):
    r=requests.get('https://api.gbif.org/v1/occurrence/search',params=dict(datasetKey=ID,country='TW',mediaType='StillImage',scientificName=sp['species'],limit=30,offset=0),timeout=(12,28))
    r.raise_for_status()
    records=r.json()['results']
    seen=set()
    candidates=[]
    for raw in records:
        if raw.get('countryCode')!='TW' or raw.get('datasetKey')!=ID or raw.get('occurrenceStatus')=='ABSENT' or raw.get('species')!=sp['species']:continue
        date=raw.get('eventDate','')[:10]
        m=re.fullmatch(r'https?://(?:www\.)?inaturalist.org/observations/(\d+)/?',raw.get('occurrenceID',''))
        if not m or not date or date>'2026-12-01':continue
        group=[]
        for item in raw.get('media',[]):
            url=item.get('identifier','')
            match=re.fullmatch(r'https://inaturalist-open-data\.s3(?:\.us-east-1)?\.amazonaws\.com/photos/(\d+)/original\.([a-zA-Z]+)',url)
            lic=item.get('license','')
            author=item.get('creator') or item.get('rightsHolder')
            if not match or item.get('type')!='StillImage' or not author:continue
            if not re.fullmatch(r'https?://creativecommons\.org/(?:licenses/(by|by-nc)|publicdomain/(zero))/[0-9.]+/?(?:legalcode)?',lic):continue
            photo=int(match[1])
            if photo in seen:continue
            seen.add(photo)
            group.append(dict(name=sp['common'],taxon=sp['id'],species=sp['species'],photo=photo,obs=int(m[1]),observer=raw.get('recordedBy') or author,author=author,license=lic,url=url,date=date,gbif=raw['key'],observation_url=raw['occurrenceID']))
        if group:candidates.append(group)
    # Include one multi-image observation where possible, then single-image observations.
    ordered=sorted(candidates,key=lambda g:0 if 2<=len(g)<=3 else 1 if len(g)==1 else 2)
    if ordered and len(ordered[0])>1:
        ordered=ordered[:1]+sorted(ordered[1:],key=len)
    chosen=[]
    for group in ordered:
        if len(chosen)+len(group)<=5:chosen.extend(group)
    print(sp['common'],'GBIF rows',len(records),'selected',len(chosen),'observations',len(set(z['obs'] for z in chosen)),flush=True)
    return chosen

def download(row):
    dest=BASE/'original'/row['url'].split('/')[-2]
    dest=dest.with_suffix('.'+row['url'].rsplit('.',1)[1].lower())
    for i in range(2):
        try:
            if dest.exists():data=dest.read_bytes()
            else:
                with requests.get(row['url'],timeout=(10,32)) as r:
                    r.raise_for_status()
                    data=r.content
            with Image.open(io.BytesIO(data)) as im:
                im.load()
                rgb=ImageOps.exif_transpose(im).convert('RGB')
                row.update(width=rgb.width,height=rgb.height)
            if not dest.exists():
                with dest.open('xb') as f:f.write(data)
            row.update(status='ok',path=str(dest.relative_to(BASE)),sha256=hashlib.sha256(data).hexdigest(),nbytes=len(data))
            break
        except (OSError,requests.RequestException,ValueError) as exc:
            row.update(status=type(exc).__name__,http=getattr(getattr(exc,'response',None),'status_code',None))
            time.sleep(0.5)
    print(row['name'],row['photo'],row['status'],row.get('width'),row.get('height'),row['v1_splits'],flush=True)
    return row

def main():
    (BASE/'original').mkdir(exist_ok=True,parents=True)
    snap=BASE/'candidates.json'
    if snap.exists():rows=json.loads(snap.read_text(encoding='utf8'))
    else:
        species=[sp for sp in json.loads((FROZEN/'dataset.json').read_text(encoding='utf8'))['species'] if sp['common'] in SPECIES]
        with ThreadPoolExecutor(3) as ex:rows=sum(ex.map(query,species),[])
        assert 0<len(rows)<=15 and len(set(row['photo'] for row in rows))==len(rows)
        look=defaultdict(set)
        for name in ['manifest','background_donors']:
            with gzip.open(FROZEN/(name+'.json.gz'),'rt',encoding='utf8') as f:
                for r in json.load(f):
                    for k in identifiers(r): look[k].add(r['split'])
        for _ in range(len(rows)):
            for row in rows:
                keys=identifiers(row)
                matched=set.union(*(look[k] for k in keys))
                for k in keys:look[k].update(matched)
        for row in rows:
            row['v1_splits']=sorted(look[identifiers(row)[0]])
            row['held_out']=bool(set(row['v1_splits'])-{'train'})
        save(snap,rows)
    assert len(rows)<=15
    with ThreadPoolExecutor(3) as ex:out=list(ex.map(download,rows))
    save(BASE/'download.json',out)
    print('Downloaded',sum(r['status']=='ok' for r in out),'bytes',sum(r.get('nbytes',0) for r in out))
if __name__=='__main__':main()
