"""Look up missing V1 observations for an audit. Never invent an original or overwrite old splits."""
from collect import *
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
def check(r):
    rid=r['gbif'];pid=r['photo'];s=BYID[r['taxon']]
    d=dict(pid=pid,gbif=rid,split=r['split'],obs=r['obs'],tid=r['taxon'])
    try:
        resp=requests.get('https://api.gbif.org/v1/occurrence/'+str(rid),timeout=(10,30))
        if not resp.ok:return dict(d,reason='GBIF_'+str(resp.status_code))
        raw=resp.json();obs,reason,links=parse(s,raw)
        if r['obs']!=obs or reason!='kept':
            return dict(d,reason=reason if reason!='kept' else 'changed_observation',species=raw.get('species'),sid=raw.get('taxonID'))
        match=next((a for a in links if a[0]==pid),None)
        return dict(d,reason='verify_source' if match else 'missing_photo_or_rights')
    except Exception as e:return dict(d,reason=type(e).__name__)
def main():
    missing={r['pid'] for r in json.loads((RUN/'v1_missing.json').read_text('utf8'))}
    ordered=[]
    for k in ('manifest','background_donors'):
        with gzip.open(FROZEN/(k+'.json.gz'),'rt',encoding='utf8') as fp:
            ordered.extend(x for x in json.load(fp) if x['photo'] in missing)
    ordered.sort(key=lambda x:x['split']=='train')
    with ThreadPoolExecutor(max_workers=2) as q:
        report=[]
        for item in q.map(check,ordered):
            report.append(item)
            if len(report)<=2 or len(report)%25==0:
                say(len(report),item if len(report)<=2 else Counter(r['reason'] for r in report));obj(RUN/'v1_missing_audit.json',report)
        obj(RUN/'v1_missing_audit.json',report)
        say('done',len(report),Counter(r['reason'] for r in report))
if __name__=='__main__':main()
