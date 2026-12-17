"""Render a read-only, self-contained inspection index referencing local V2 files."""
from common import *
def render(folder):
    rows=[json.loads(line) for line in (folder/'mask_review.jsonl').read_text(encoding='utf8').splitlines()]
    meta=json.loads((folder/'summary.json').read_text(encoding='utf8'))
    rows.sort(key=lambda r:(r['pid']!=66365753,r['pid']!=28455691,r['pid']!=67428819,r['pid']))
    data=[[r['pid'],r['name'],r['check'],r.get('iou'),r.get('tiny_parts'),r.get('hq_parts')] for r in rows]
    n=meta['train']['images'];k=len(data)
    assert k==sum(m for name,m in meta['trial_counts'].items() if name.endswith('/rgb_only'))
    template=(PROJ/'v2'/'mask_review.template.html').read_text(encoding='utf8')
    page=template.replace('__TIME__',meta['snapshot'].replace('T',' ')).replace('__N__',f'{n:,}').replace('__M__',f'{n-k:,}').replace('__R__',f'{k:,}').replace('__ROWS__',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c'))
    assert folder.parent==RUN/'early_train'
    atomic(folder/'mask_review.html',page.encode())
    say('Review page',folder/'mask_review.html',k)
if __name__=='__main__':
    assert re.fullmatch(r'\d{4}-\d\d-\d\dT\d{6}',sys.argv[1])
    render(RUN/'early_train'/sys.argv[1])
