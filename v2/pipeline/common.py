"""Shared V2 paths, transactional state and process locks. All mutable data belongs on D:."""
import os,sys,json,sqlite3,time,shutil,contextlib,hashlib,gzip,re,datetime,unicodedata,msvcrt
from pathlib import Path
PROJ=Path(__file__).resolve().parents[1]
FROZEN=PROJ/'ML_BIRD'/'frozen'
ROOT=Path(r'D:\data\ML_BIRD_V2')
PILOT=ROOT/'pilot_20261216'
RUN=ROOT/'run'
DB=RUN/'state.sqlite3'
SPEC=json.loads((FROZEN/'dataset.json').read_text(encoding='utf8'))['species']
BYID={s['id']:s for s in SPEC}
assert len(BYID)==20
SEED='ML_BIRD_V2_20261216'
def stamp():return datetime.datetime.now().isoformat(timespec='seconds')
def say(*a):print(stamp(),*a,flush=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def atomic(path,b):
    path.parent.mkdir(parents=True,exist_ok=True)
    t=path.with_name(path.name+'.'+str(os.getpid())+'.partial')
    t.write_bytes(b)
    for i in range(8):
        try:t.replace(path);return
        except PermissionError:time.sleep(.2)
    t.replace(path)
def obj(path,s):atomic(path,json.dumps(s,ensure_ascii=False,indent=1).encode())
def space():return shutil.disk_usage(ROOT).free/2**30
def waitspace():
    while space()<30:
        say('Waiting for 30 GiB free space');time.sleep(60)
@contextlib.contextmanager
def lock(k):
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/(k+'.lock')).open('a+b') as f:
        f.seek(0)
        try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:raise SystemExit(k+' is already running')
        try:
            atomic(RUN/(k+'.pid'),str(os.getpid()).encode())
            yield
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
def db():
    RUN.mkdir(parents=True,exist_ok=True)
    c=sqlite3.connect(DB,timeout=90)
    c.row_factory=sqlite3.Row
    c.execute('PRAGMA busy_timeout=90000')
    c.execute('PRAGMA journal_mode=WAL')
    c.execute('PRAGMA synchronous=NORMAL')
    return c
def init(c):
    c.executescript("""
    CREATE TABLE IF NOT EXISTS pages(tid INTEGER,off INTEGER,n INTEGER,total INTEGER,ended INTEGER,updated TEXT,PRIMARY KEY(tid,off));
    CREATE TABLE IF NOT EXISTS records(tid INTEGER,gid INTEGER,obs INTEGER,why TEXT,PRIMARY KEY(tid,gid));
    CREATE TABLE IF NOT EXISTS sources(pid INTEGER,tid INTEGER,obs INTEGER,gid INTEGER,author TEXT,observer TEXT,lic TEXT,dt TEXT,url TEXT,PRIMARY KEY(pid,tid,obs));
    CREATE TABLE IF NOT EXISTS photo(pid INTEGER PRIMARY KEY,tid INTEGER,obs INTEGER,url TEXT,
      dl TEXT DEFAULT 'pending',tries INTEGER DEFAULT 0,retry REAL DEFAULT 0,reason TEXT,path TEXT,sha TEXT,pix TEXT,phash TEXT,w INTEGER,h INTEGER,bytes INTEGER,updated TEXT,
      stage TEXT DEFAULT 'todo',grade TEXT,note TEXT,detail TEXT,route TEXT,chosen INTEGER DEFAULT 0);
    CREATE INDEX IF NOT EXISTS photo_dl ON photo(dl,retry);
    CREATE INDEX IF NOT EXISTS photo_stage ON photo(stage,dl);
    CREATE INDEX IF NOT EXISTS photo_hash ON photo(pix);
    CREATE INDEX IF NOT EXISTS source_obs ON sources(obs);
    CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY,v TEXT);
    CREATE TABLE IF NOT EXISTS fixed(pid INTEGER PRIMARY KEY,tid INTEGER,obs INTEGER,split TEXT,donor INTEGER,phash TEXT,author TEXT,observer TEXT);
    """)
    if not get(c,'frozen'):
        with c:
            for fn,donor in [('manifest',0),('background_donors',1)]:
                with gzip.open(FROZEN/(fn+'.json.gz'),'rt',encoding='utf8') as f: rows=json.load(f)
                c.executemany('INSERT OR IGNORE INTO fixed VALUES(?,?,?,?,?,?,?,?)',[(x['photo'],x['taxon'],x['obs'],x['split'],donor,x['phash'],x['author'],x['observer']) for x in rows])
            assert c.execute('SELECT COUNT(*) FROM fixed').fetchone()[0]==52796
            put(c,'frozen',stamp())
def put(c,k,v):c.execute('INSERT OR REPLACE INTO meta VALUES(?,?)',(k,str(v)))
def get(c,k,d=''):
    r=c.execute('SELECT v FROM meta WHERE k=?',(k,)).fetchone()
    return r[0] if r else d
def beat(c,name,s):
    with c:put(c,name,stamp()+' '+s)
def file_of(pid,ext):return ROOT/'original'/str(pid%1000).zfill(3)/(str(pid)+'.'+ext)
def out(pid,folder,suffix='.png'):return ROOT/folder/str(pid%1000).zfill(3)/(str(pid)+suffix)
def norm(x):return ' '.join(unicodedata.normalize('NFKC',x or '').casefold().split())
