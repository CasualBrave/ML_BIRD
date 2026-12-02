"""Download one licensed S3 image per observation into immutable 100-observation shards."""
import argparse
import concurrent.futures
import hashlib
import io
import json
import random
import sqlite3
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from catalog import PAGE, session
from settings import OUT, SEED, candidates, read_json, save_json

CHUNK = 100
client = threading.local()


def get_pool(sp):
    dest = OUT / "pools" / f"{sp['id']}.json"
    if dest.exists():
        cached = read_json(dest)
        if cached:
            return cached
    folder = OUT / "catalog" / str(sp["id"])
    first = folder / "00000.json"
    if not first.is_file():
        return None
    total = read_json(first)["count"]
    if total == 0:
        folder = OUT / "catalog_by_sourceid" / str(sp["id"])
        alternate = folder / "00000.json"
        if not alternate.exists():
            return []
        total = read_json(alternate)["count"]
    pages = [folder / f"{i:05d}.json" for i in range(0, total, PAGE)]
    if any(not p.exists() for p in pages):
        return None
    unique = {r["obs"]: r for f in pages for r in read_json(f)["records"]}
    rows = sorted(unique.values(), key=lambda r: r["obs"])
    random.Random(SEED + sp["id"]).shuffle(rows)
    save_json(dest, rows)
    return rows


def fetch(row):
    if not hasattr(client, "http"):
        client.http = session()
    r = client.http.get(row["url"], timeout=(12, 35))
    if r.status_code in (403, 404, 410):
        return row, None, f"http_{r.status_code}"
    r.raise_for_status()
    blob = r.content
    try:
        with Image.open(io.BytesIO(blob)) as im:
            image = ImageOps.exif_transpose(im)
            w, h = image.size
            if min(w, h) < 128 or max(w, h) < 224:
                return row, None, "resolution"
            small = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    except (UnidentifiedImageError, OSError, ValueError):
        return row, None, "invalid_image"
    freq = cv2.dct(small)[:8, :8].reshape(-1)
    phash = np.packbits(freq > np.median(freq[1:])).tobytes().hex()
    row = dict(row, width=w, height=h, sha256=hashlib.sha256(blob).hexdigest(), phash=phash)
    return row, blob, "ok"


def download_shard(rows, dest, workers):
    partial = dest.with_suffix(".partial")
    dest.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(partial)
    try:
        con.execute("CREATE TABLE IF NOT EXISTS images(obs INTEGER PRIMARY KEY, metadata TEXT, jpeg BLOB, status TEXT)")
        done = {x[0] for x in con.execute("SELECT obs FROM images")}
        work = [r for r in rows if r["obs"] not in done]
        futures = [workers.submit(fetch, row) for row in work]
        for n, future in enumerate(concurrent.futures.as_completed(futures), 1):
            row, blob, status = future.result()
            con.execute("INSERT INTO images VALUES (?,?,?,?)",
                        (row["obs"], json.dumps(row, ensure_ascii=False), blob, status))
            if n % 20 == 0:
                con.commit()
        con.commit()
        assert con.execute("SELECT COUNT(*) FROM images").fetchone()[0] == len(rows)
    finally:
        con.close()
    partial.replace(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--selection", action="store_true")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    species = candidates()
    if args.selection:
        ids = set(read_json(OUT / "selection.json")["ids"])
        species = [s for s in species if s["id"] in ids]
    pools = {}
    with concurrent.futures.ThreadPoolExecutor(args.workers) as workers:
        for index in range((args.limit + CHUNK - 1)//CHUNK):
            waiting = species.copy()
            while waiting:
                before = len(waiting)
                for sp in list(waiting):
                    tid = sp["id"]
                    path = OUT / "images" / f"{tid}_{index:03d}.db"
                    if path.exists():
                        waiting.remove(sp)
                        continue
                    if tid not in pools:
                        rows = get_pool(sp)
                        if rows is None:
                            continue
                        pools[tid] = rows
                    rows = pools[tid]
                    batch = rows[index*CHUNK:(index+1)*CHUNK]
                    if len(rows) >= 2000 and batch:
                        download_shard(batch, path, workers)
                        print("downloaded", path.stem, len(batch), flush=True)
                    waiting.remove(sp)
                if waiting and before == len(waiting):
                    time.sleep(4)


if __name__ == "__main__":
    main()
