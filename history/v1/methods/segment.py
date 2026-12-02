"""Segment each completed shard with a shared-GPU memory ceiling and CPU fallback."""
import argparse
import hashlib
import io
import json
import sqlite3
import sys
import time
import shutil
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".cache/taiwan-bird-final/packages"))
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO

from settings import OUT, save_json

WEIGHTS = OUT / "assets/yolo11s-seg.pt"


def inspect(result, shape):
    if result.masks is None or len(result.boxes) == 0:
        return "no_bird", 0.0, 0.0, None
    if len(result.boxes) != 1:
        return "multiple_birds", 0.0, 0.0, None
    confidence = float(result.boxes.conf[0])
    if confidence < 0.55:
        return "low_confidence", confidence, 0.0, None
    mask = result.masks.data[0].byte().cpu().numpy()
    if mask.shape != shape[:2]:
        raise RuntimeError(f"Mask {mask.shape} does not match image {shape}")
    area = float(mask.mean())
    if not 0.003 <= area <= 0.85:
        return "mask_area", confidence, area, None
    ok, png = cv2.imencode(".png", mask * 255, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError("Mask encoding failed")
    return "accepted", confidence, area, png.tobytes()


class Segmenter:
    def __init__(self):
        self.n_gpu = 0
        self.n_cpu = 0
        self.oom = 0
        self.models = {}
        self.cuda = torch.cuda.is_available()
        if self.cuda:
            torch.cuda.set_per_process_memory_fraction(0.30)
        torch.set_num_threads(3)
        cv2.setNumThreads(1)
        assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == "1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3"

    def predict(self, images):
        slots = "cuda:0" if self.cuda and torch.cuda.mem_get_info()[0] >= 1500 * 2**20 else "cpu"
        def run(device):
            if device not in self.models:
                self.models[device] = YOLO(str(WEIGHTS))
            return self.models[device].predict(images, classes=[14], conf=0.35, iou=0.6,
                imgsz=512, device=device, half=device!="cpu", retina_masks=True, verbose=False, max_det=8)
        try:
            predictions = run(slots)
        except torch.OutOfMemoryError:
            self.oom += 1
            torch.cuda.empty_cache()
            slots = "cpu"
            predictions = run(slots)
        if slots == "cpu":
            self.n_cpu += len(images)
        else:
            self.n_gpu += len(images)
            time.sleep(0.02)
        return [inspect(result, image.shape) for result, image in zip(predictions, images, strict=True)]


def process(src, dest, model):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".sealed")
    # WSL's external-drive mount is much faster at one sequential read than at thousands of SQLite page reads.
    reader = sqlite3.connect(":memory:")
    try:
        with src.open("rb") as f, io.BytesIO() as buffer:
            shutil.copyfileobj(f,buffer,length=256*1024)
            reader.deserialize(buffer.getvalue())
    except (OSError, MemoryError):
        reader.close()
        reader=sqlite3.connect(src.as_uri()+"?mode=ro&immutable=1",uri=True)
    writer = sqlite3.connect(":memory:")
    try:
        writer.execute("CREATE TABLE IF NOT EXISTS masks(obs INTEGER PRIMARY KEY, status TEXT, confidence REAL, coverage REAL, png BLOB)")
        done = {r[0] for r in writer.execute("SELECT obs FROM masks")}
        cursor = reader.execute("SELECT obs, jpeg FROM images WHERE status='ok' ORDER BY obs")
        while records := cursor.fetchmany(4):
            images, keys = [], []
            for obs, blob in records:
                if obs not in done:
                    with Image.open(io.BytesIO(blob)) as im:
                        images.append(np.ascontiguousarray(np.asarray(ImageOps.exif_transpose(im).convert("RGB"))[:,:,::-1]))
                    keys.append(obs)
            if images:
                pred = model.predict(images)
                writer.executemany("INSERT INTO masks VALUES(?,?,?,?,?)", [(k, *p) for k,p in zip(keys, pred)])
        writer.commit()
        assert writer.execute("SELECT COUNT(*) FROM masks").fetchone() == reader.execute(
            "SELECT COUNT(*) FROM images WHERE status='ok'").fetchone()
        stats = dict(writer.execute("SELECT status,COUNT(*) FROM masks GROUP BY status"))
        tmp.write_bytes(writer.serialize())
    finally:
        reader.close()
        writer.close()
    tmp.replace(dest)
    print(src.stem, stats, flush=True)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch", action="store_true", help="Process sealed shards until the collection-complete marker exists.")
    args = ap.parse_args()
    worker = Segmenter()
    while True:
        work = [p for p in sorted((OUT/"images").glob("*.db"),key=lambda p:(p.stem.split("_")[1],p.name))
                if not (OUT/"masks"/p.name).exists()]
        for src in work:
            process(src, OUT / "masks" / src.name, worker)
            save_json(OUT / "segmentation_runtime.json", dict(gpu=worker.n_gpu, cpu=worker.n_cpu,
                      oom_retries=worker.oom, gpu_memory_fraction=0.30, batch_size=4))
        if not args.watch or (not work and (OUT/"collection_complete.json").exists()):
            break
        if not work:
            time.sleep(4)
