"""Freeze photographer-disjoint splits, donors and pixel-level paired interventions."""
import argparse
import hashlib
import io
import json
import random
import sqlite3
import unicodedata
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageOps

from settings import BASE, OUT, SEED, candidates, read_json, save_json

SPLITS = ("train", "probe", "validation", "test")
FRACTIONS = np.array([.60, .15, .10, .15])
S = 256


def readonly(path):
    return sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1", uri=True)


def eligibility_signature(ids):
    """Identify the sealed input shards and the code that defines duplicate removal."""
    from pathlib import Path
    digest=hashlib.sha256(Path(__file__).read_bytes())
    digest.update(json.dumps(ids).encode())
    for folder in ("images","alternative_images","masks","alternate_masks","rescued"):
        for path in sorted((OUT/folder).glob("*.db")):
            stat=path.stat()
            digest.update(f"{folder}/{path.name}|{stat.st_size}|{stat.st_mtime_ns}\n".encode())
    digest.update((BASE/"smoke/sample.json").read_bytes())
    return digest.hexdigest()


def accepted_rows(ids, dev):
    result = []
    for tid in ids:
        for path in sorted((OUT/"masks").glob(f"{tid}_*.db")):
            if path.stem.endswith("_000") != dev:
                continue
            meta = readonly(OUT/"images"/path.name)
            try:
                # Only masked observations are joined below. Reading columns before the large JPEG
                # avoids traversing SQLite overflow pages just to reach the trailing status field.
                metadata = {k: json.loads(v) for k,v in meta.execute("SELECT obs,metadata FROM images")}
            finally:
                meta.close()
            seen = set()
            for folder in ("masks", "alternate_masks", "rescued"):
                maskpath = OUT/folder/path.name
                if not maskpath.exists():
                    continue
                image_folder="alternative_images" if folder=="alternate_masks" else "images"
                source=metadata
                if image_folder=="alternative_images":
                    adb=readonly(OUT/image_folder/path.name)
                    try:
                        source={k:json.loads(v) for k,v in adb.execute("SELECT obs,metadata FROM images")}
                    finally:
                        adb.close()
                db = readonly(maskpath)
                try:
                    for obs,status,confidence,area in db.execute("SELECT obs,status,confidence,coverage FROM masks WHERE png IS NOT NULL"):
                        if obs in seen:
                            continue
                        seen.add(obs)
                        result.append(dict(source[obs], shard=path.name, mask_folder=folder, image_folder=image_folder,
                                           mask_status=status, confidence=confidence, area=area))
                finally:
                    db.close()
    return result


def deduplicate(rows, dev):
    """Index five disjoint hash bands. Every Hamming distance <=4 shares a band."""
    buckets = defaultdict(list)
    seen_ids, seen_photos, seen_sha = set(), set(), set()
    def bandkeys(h):
        return [(start, (h >> start) & ((1 << min(13, 64-start))-1)) for start in range(0,64,13)]
    def register(h):
        for key in bandkeys(h):
            buckets[key].append(h)
    import cv2
    for row in read_json(BASE/"smoke/sample.json")["photos"]:
        seen_ids.add(row["observation_id"])
        seen_photos.add(row["photo_id"])
        with Image.open(BASE/"smoke"/row["file"]) as im:
            sm = ImageOps.exif_transpose(im).convert("L").resize((32,32),Image.Resampling.LANCZOS)
            d = cv2.dct(np.asarray(sm,dtype=np.float32))[:8,:8].reshape(-1)
            register(int.from_bytes(np.packbits(d > np.median(d[1:])).tobytes(),"big"))
    if not dev:
        for path in (OUT/"images").glob("*_000.db"):
            db = readonly(path)
            for (raw,) in db.execute("SELECT metadata FROM images"):
                r = json.loads(raw)
                if "phash" not in r:
                    continue
                seen_ids.add(r["obs"]); seen_photos.add(r["photo"]); register(int(r["phash"],16))
            db.close()
    kept, drops = [], Counter()
    random.Random(SEED).shuffle(rows)
    for r in rows:
        h = int(r["phash"],16)
        if r["obs"] in seen_ids or r["photo"] in seen_photos or r["sha256"] in seen_sha:
            drops["same_id_or_bytes"] += 1
            continue
        if any((h ^ prev).bit_count()<=4 for key in bandkeys(h) for prev in buckets.get(key, ())):
            drops["near_duplicate"] += 1
            continue
        seen_ids.add(r["obs"]); seen_photos.add(r["photo"]); seen_sha.add(r["sha256"]); register(h)
        kept.append(r)
    return kept, dict(drops)


def grouped_split(rows, ids):
    parent = {}
    def find(name):
        name = " ".join(unicodedata.normalize("NFKC",name).casefold().split())
        parent.setdefault(name,name)
        while name != parent[name]:
            parent[name] = parent[parent[name]]
            name = parent[name]
        return name
    for r in rows:
        parent[find(r["author"])] = find(r["observer"])
    groups = defaultdict(list)
    for r in rows:
        group = find(r["observer"])
        r["observer_group"] = group
        r["y"] = ids.index(r["taxon"])
        groups[group].append(r)
    counts = np.bincount([r["y"] for r in rows], minlength=len(ids))
    target = FRACTIONS[:, None]*counts[None,:]
    used = np.zeros_like(target)
    for _, members in sorted(groups.items(), key=lambda kv:-len(kv[1])):
        sizes = np.bincount([r["y"] for r in members], minlength=len(ids))
        # Greedily minimize incremental class-relative squared allocation error.
        delta = (2*(used-target)*sizes + sizes**2) / np.maximum(1,target)
        k = int(delta.sum(1).argmin())
        used[k] += sizes
        for r in members:
            r["split"] = SPLITS[k]
    return used.astype(int).tolist()


def get_pair(r):
    img = readonly(OUT/r.get("image_folder","images")/r["shard"])
    masks = readonly(OUT/r["mask_folder"]/r["shard"])
    try:
        blob = img.execute("SELECT jpeg FROM images WHERE obs=?", (r["obs"],)).fetchone()[0]
        png = masks.execute("SELECT png FROM masks WHERE obs=?", (r["obs"],)).fetchone()[0]
    finally:
        img.close(); masks.close()
    rgb = ImageOps.exif_transpose(Image.open(io.BytesIO(blob))).convert("RGB")
    return rgb, Image.open(io.BytesIO(png)).convert("L")


def background_crop(rgb, mask):
    """Square crop outside the mask's full bounding box plus a bird-sized safety margin."""
    w,h = rgb.size
    x0,y0,x1,y1 = mask.getbbox()
    pad = max(4,round(.08*max(x1-x0,y1-y0)))
    rectangles = [(0,0,w,y0-pad),(0,y1+pad,w,h),(0,0,x0-pad,h),(x1+pad,0,w,h)]
    def side(box):
        return min(box[2]-box[0], box[3]-box[1])
    x,y,u,v = box = max(rectangles, key=side)
    length = side(box)
    if length < max(64, .35*min(w,h)):
        return None
    x += (u-x-length)//2
    y += (v-y-length)//2
    crop = (x,y,x+length,y+length)
    assert mask.crop(crop).getbbox() is None
    return rgb.crop(crop).resize((S,S),Image.Resampling.BILINEAR), list(crop)


def build_bank(rows, ids, root, dev):
    donors, byclass = [], defaultdict(list)
    for r in rows:
        byclass[r["split"],r["y"]].append(r)
    expected = dict(train=18, probe=10, validation=10, test=18)
    maximum=len(ids)*(4 if dev else sum(expected.values()))
    temp=root/"real_bank.writing.npy"
    bank=np.lib.format.open_memmap(temp,mode="w+",dtype=np.uint8,shape=(maximum,S,S,3))
    for split in SPLITS:
        for y in range(len(ids)):
            wanted = 1 if dev else expected[split]
            additions = 0
            for r in byclass[split,y]:
                if r["mask_folder"] != "masks":
                    continue
                pair = background_crop(*get_pair(r))
                if pair is None:
                    continue
                tile, box = pair
                index=len(donors)
                bank[index]=np.asarray(tile)
                donors.append(dict(r, crop=box, bank_id=index))
                additions += 1
                if additions == wanted:
                    break
            if additions == 0:
                raise RuntimeError(f"No donor in split {split} class {ids[y]}")
    bank.flush()
    if len(donors)<maximum:
        compact=np.lib.format.open_memmap(root/"real_bank.npy",mode="w+",dtype=np.uint8,shape=(len(donors),S,S,3))
        for start in range(0,len(donors),16):
            stop=min(start+16,len(donors))
            compact[start:stop]=bank[start:stop]
        compact.flush()
        del compact,bank
        temp.unlink()
    else:
        del bank
        temp.replace(root/"real_bank.npy")
    save_json(root/"background_donors.json", donors)
    return donors


def make_pairs(rows, donors, class_count):
    banks = defaultdict(list)
    for d in donors:
        banks[d["split"],d["y"]].append(d["bank_id"])
    for split in SPLITS:
        shared = [banks[split,y][0] for y in range(class_count)]
        for y in range(class_count):
            group = [r for r in rows if r["split"]==split and r["y"]==y]
            rng = random.Random(SEED + 97*y + 1009*SPLITS.index(split))
            rng.shuffle(group)
            other = [v for v in range(class_count) if v!=y]
            rng.shuffle(other)
            for n,r in enumerate(group):
                other_y = other[n % len(other)]
                r["same"] = rng.choice(banks[split,y])
                r["cross_y"] = other_y
                r["cross"] = rng.choice(banks[split,other_y])
                r["shared"] = shared[n % len(shared)]
                r["ai_tile"] = n % 3


def pack_pixels(rows, root):
    rgbdata = np.lib.format.open_memmap(root/"images.npy", mode="w+",dtype=np.uint8,
                                        shape=(len(rows),S,S,3))
    maskdata = np.lib.format.open_memmap(root/"masks.npy", mode="w+",dtype=np.uint8,
                                         shape=(len(rows),S,S//8))
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        r["index"] = i
        groups[r["shard"],r["mask_folder"],r.get("image_folder","images")].append((i,r["obs"]))
    written=0
    for (shard,folder,image_folder), items in groups.items():
        db = readonly(OUT/image_folder/shard)
        mb = readonly(OUT/folder/shard)
        try:
            for i,obs in items:
                jpeg = db.execute("SELECT jpeg FROM images WHERE obs=?", (obs,)).fetchone()[0]
                png = mb.execute("SELECT png FROM masks WHERE obs=?", (obs,)).fetchone()[0]
                im = ImageOps.exif_transpose(Image.open(io.BytesIO(jpeg))).convert("RGB")
                mask = Image.open(io.BytesIO(png)).convert("L")
                assert im.size == mask.size
                rgbdata[i] = np.asarray(im.resize((S,S),Image.Resampling.BILINEAR))
                mbits = np.asarray(mask.resize((S,S),Image.Resampling.NEAREST))>0
                assert mbits.any() and not mbits.all()
                maskdata[i] = np.packbits(mbits,axis=1)
        finally:
            db.close(); mb.close()
        previous=written
        written+=len(items)
        if written//2500 != previous//2500:
            rgbdata.flush(); maskdata.flush()
            print("Packed foregrounds", written, "/", len(rows), flush=True)
    rgbdata.flush(); maskdata.flush()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev",action="store_true")
    args=ap.parse_args()
    root=OUT/("dev_run" if args.dev else "run")
    root.mkdir(parents=True,exist_ok=True)
    ids = [4981,4943,14621,201282] if args.dev else read_json(OUT/"selection.json")["ids"]
    cache=OUT/"eligible_metadata.json"
    eligible=read_json(cache) if not args.dev and cache.exists() else {}
    if eligible and eligible["signature"]==eligibility_signature(ids):
        rows,dropped=eligible["rows"],eligible["dropped"]
        raw_count=eligible["raw_count"]
    else:
        raw=accepted_rows(ids,args.dev)
        raw_count=len(raw)
        rows,dropped=deduplicate(raw,args.dev)
    split_counts=grouped_split(rows,ids)
    donors=build_bank(rows,ids,root,args.dev)
    used={d["obs"] for d in donors}
    rows=[r for r in rows if r["obs"] not in used]
    chosen=Counter()
    capped=[]
    for r in rows:
        if chosen[r["taxon"]]<5000:
            capped.append(r); chosen[r["taxon"]]+=1
    rows=sorted(capped,key=lambda r:(r["shard"],r["obs"]))
    make_pairs(rows, donors, len(ids))
    pack_pixels(rows,root)
    atlas=Image.open(OUT/"assets/generated_atlas.png").convert("RGB")
    w,h=atlas.size
    tiles=[np.asarray(atlas.crop((round(c*w/3)+4,round(r*h/3)+4,round((c+1)*w/3)-4,round((r+1)*h/3)-4)).resize((S,S),Image.Resampling.BILINEAR)) for r in range(3) for c in range(3)]
    np.save(root/"ai_bank.npy",np.stack(tiles))
    save_json(root/"manifest.json",rows)
    counts={s:np.bincount([r["y"] for r in rows if r["split"]==s],minlength=len(ids)).tolist() for s in SPLITS}
    for field in ("obs","photo","sha256"):
        assert len({r[field] for r in rows+donors})==len(rows)+len(donors)
    for s in SPLITS:
        members=[r for r in rows+donors if r["split"]==s]
        other=[r for r in rows+donors if r["split"]!=s]
        assert {r["observer_group"] for r in members}.isdisjoint({r["observer_group"] for r in other})
    info=dict(ids=ids, species=[next(s for s in candidates() if s['id']==x) for x in ids],
              eligible_masks=raw_count,deduplication=dropped,split_counts=counts,
              counts_before_donor_removal=split_counts,foregrounds=len(rows),donors=len(donors),
              sha256=hashlib.sha256((root/"manifest.json").read_bytes()).hexdigest())
    save_json(root/"dataset.json",info)
    print("Foregrounds",len(rows),"Donors",len(donors),"Each class",chosen,flush=True)


if __name__=="__main__":
    main()
