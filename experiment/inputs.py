"""Restore the fixed v1 inputs from public, per-photo URLs or the original local shards."""
import gzip
import hashlib
import io
import json
import shutil
import sqlite3
import tempfile
import threading
import zipfile
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from filelock import FileLock
from PIL import Image, ImageOps
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from settings import CONFIG, FROZEN, OUT, read_json, save_json, sha256

SIZE = CONFIG["input"]["size"]
SQUARE = (SIZE, SIZE)


def compressed_json(name):
    with gzip.open(FROZEN / (name + ".gz"), "rt", encoding="utf-8-sig") as stream:
        return json.load(stream)


def head_paths():
    grid = read_json(FROZEN / "checksums.json")["head_grid"]
    return [f"heads/{model}/{seed}/{method}.{ext}" for model in grid["models"] for seed in grid["seeds"]
            for method in grid["methods"] for ext in ("pt", "json")]


def check():
    sums = read_json(FROZEN / "checksums.json")
    for name, expected in sums["files"].items():
        if sha256(FROZEN / name) != expected:
            raise ValueError(f"Damaged release file: {name}")
    rows = compressed_json("manifest.json")
    donors = compressed_json("background_donors.json")
    info = read_json(FROZEN / "dataset.json")
    reviewed = read_json(FROZEN / "donor_review.json")
    if info["sha256"] != sums["restored"]["manifest.json"] or info["sha256"] != reviewed["manifest_sha256"]:
        raise ValueError("Manifest identity mismatch")
    counts = Counter(r["split"] for r in rows)
    people, active = {}, set()
    for row in [*donors, *rows]:
        if people.setdefault(row["observer_group"], row["split"]) != row["split"]:
            raise ValueError("Photographer occurs in different splits")
    for idx, row in enumerate(rows):
        assert row["index"] == idx and info["ids"][row["y"]] == row["taxon"]
        for field in ("same", "cross", "shared"):
            key = row[field]
            assert donors[key]["bank_id"] == key and donors[key]["split"] == row["split"]
            active.add(key)
        assert donors[row["same"]]["y"] == row["y"]
        assert donors[row["cross"]]["y"] == row["cross_y"] != row["y"]
    assert counts == {s: sum(ns) for s, ns in info["split_counts"].items()}
    assert len(active) == sums["active_backgrounds"] and active.isdisjoint(reviewed["excluded"])
    with zipfile.ZipFile(FROZEN / "heads.zip") as archive:
        assert set(archive.namelist()) == set(head_paths()) and archive.testzip() is None
    print(f"{len(rows):,} foregrounds, {len(info['ids'])} species, {len(active):,} active backgrounds, 30 fitted heads. {dict(counts)}")
    return rows, donors, active, sums


class Photos:
    def __init__(self, shards=None):
        self.shards = shards
        self.databases = OrderedDict()
        self.local = threading.local()

    def path(self, row):
        return OUT / "photos" / str(row["photo"] % 256) / str(row["photo"])

    def session(self):
        if not hasattr(self.local, "http"):
            http = requests.Session()
            retry = Retry(total=4, backoff_factor=.5, status_forcelist=(429, 500, 502, 503, 504))
            http.mount("https://", HTTPAdapter(max_retries=retry))
            http.headers["User-Agent"] = "ML-BIRD-reproduction/1.0"
            self.local.http = http
        return self.local.http

    def fetch(self, row):
        dest = self.path(row)
        if dest.is_file() and sha256(dest) == row["sha256"]:
            return
        try:
            response = self.session().get(row["url"], timeout=(15, 60))
            response.raise_for_status()
        except requests.RequestException as error:
            raise RuntimeError(f"Photo {row['photo']} could not be retrieved from {row['url']}") from error
        blob = response.content
        if hashlib.sha256(blob).hexdigest() != row["sha256"]:
            raise ValueError(f"Source bytes changed for photo {row['photo']} at {row['url']}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
            stream.write(blob)
            temp = Path(stream.name)
        temp.replace(dest)

    def rgb(self, row):
        if self.shards is None:
            blob = self.path(row).read_bytes()
        else:
            path = self.shards / row["image_folder"] / row["shard"]
            if path not in self.databases:
                if len(self.databases) == 8:
                    self.databases.popitem(last=False)[1].close()
                self.databases[path] = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
            self.databases.move_to_end(path)
            blob = self.databases[path].execute("SELECT jpeg FROM images WHERE obs=?", (row["obs"],)).fetchone()[0]
        if hashlib.sha256(blob).hexdigest() != row["sha256"]:
            raise ValueError(f"Wrong source bytes for photo {row['photo']}")
        with Image.open(io.BytesIO(blob)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        assert image.size == (row["width"], row["height"])
        return image

    def close(self):
        for db in self.databases.values():
            db.close()


def image_pixels(photo):
    return np.asarray(photo.resize(SQUARE, Image.Resampling.BILINEAR))


def tile_pixels(photo, donor):
    return image_pixels(photo.crop(tuple(donor["crop"])))


def ai_tiles():
    with Image.open(FROZEN / "generated_atlas.png") as raw:
        sheet = raw.convert("RGB")
    w, h = sheet.size
    tiles = []
    for row in range(3):
        for col in range(3):
            box = (round(col*w/3)+4, round(row*h/3)+4, round((col+1)*w/3)-4, round((row+1)*h/3)-4)
            tiles.append(image_pixels(sheet.crop(box)))
    return np.stack(tiles)


def sample_mask(index):
    with gzip.open(FROZEN / "masks.npy.gz", "rb") as f:
        assert np.lib.format.read_magic(f) == (1, 0)
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        assert not fortran and dtype == np.uint8 and shape[1:] == (SIZE, SIZE // 8)
        stride = SIZE * (SIZE // 8)
        f.seek(f.tell() + index * stride)
        packed = np.frombuffer(f.read(stride), dtype=dtype).reshape(shape[1:])
    return np.unpackbits(packed, axis=1).astype(bool)[..., None]


def restore(run, sums):
    for filename in ("manifest.json", "background_donors.json", "masks.npy"):
        dest = run / filename
        expected = sums["restored"][filename]
        if dest.exists() and sha256(dest) == expected:
            continue
        temp = dest.with_suffix(".building")
        with gzip.open(FROZEN / (filename + ".gz"), "rb") as source, temp.open("wb") as out:
            shutil.copyfileobj(source, out, 1024 * 1024)
        if sha256(temp) != expected:
            raise ValueError(f"Unpacked checksum mismatch for {filename}")
        temp.replace(dest)
    review = run / "donor_review"
    review.mkdir(exist_ok=True)
    shutil.copyfile(FROZEN / "dataset.json", run / "dataset.json")
    shutil.copyfile(FROZEN / "donor_review.json", review / "applied.json")


def active_digest(path, ids):
    bank = np.load(path, mmap_mode="r")
    digest = hashlib.sha256()
    for i in ids:
        digest.update(bank[i].tobytes())
    return digest.hexdigest()


def prepare(workers, shards=None):
    rows, donors, active, sums = check()
    ids = sorted(active)
    run = OUT / "run"
    run.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / ".prepare.lock")):
        restore(run, sums)
        photos = Photos(shards)
        try:
            for key, records, length in (("images", rows, len(rows)), ("real_bank", [donors[i] for i in ids], len(donors))):
                target = run / (key + ".npy")
                is_bank = key == "real_bank"
                expected = sums["active_background_pixels"] if is_bank else sums["restored"]["images.npy"]
                def digest(path):
                    return active_digest(path, ids) if is_bank else sha256(path)
                if target.is_file() and digest(target) == expected:
                    continue
                if shards is None:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        for lo in range(0, len(records), 256):
                            list(pool.map(photos.fetch, records[lo:lo+256]))
                            if lo % 2048 == 0:
                                print(f"{key} sources {min(lo+256,len(records))}/{len(records)}", flush=True)
                tmp = run / (key + ".building.npy")
                output = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(length,SIZE,SIZE,3))
                if is_bank:
                    output[:] = 0
                for i, record in enumerate(records):
                    photo = photos.rgb(record)
                    if is_bank:
                        output[record["bank_id"]] = tile_pixels(photo, record)
                    else:
                        output[i] = image_pixels(photo)
                    if (i+1) % 5000 == 0:
                        print(f"{key} pixels {i+1}/{len(records)}", flush=True)
                output.flush()
                del output
                if digest(tmp) != expected:
                    raise ValueError(f"Rebuilt {key} pixels differ from v1. Check Pillow and its JPEG decoder.")
                tmp.replace(target)
            tmp = run / "ai_bank.building.npy"
            np.save(tmp, ai_tiles())
            if sha256(tmp) != sums["restored"]["ai_bank.npy"]:
                raise ValueError("AI background pixels differ from v1")
            tmp.replace(run / "ai_bank.npy")
            save_json(run / "ready.json", {"restored": sums["restored"], "active_background_pixels": sums["active_background_pixels"]})
        finally:
            photos.close()
    print(f"Verified all foregrounds, masks, active backgrounds and nine AI tiles in {run}.")
