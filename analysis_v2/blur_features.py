"""Offline test-only blur sweep. Reuse V1's sigma 0 and 4, add 2 and 8."""
import sys
import json
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from torchvision.models import resnet50

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "experiment"))
from settings import CONFIG, OUT, MODEL_CACHE, read_json, sha256
from interventions import Interventions
import models
import features

RUN = OUT/"run"
DEST = ROOT/"results"/"v1_heads_20261216"/"blur"
LEVELS = (0, 2, 4, 8)


def local_backbone(name, cache=MODEL_CACHE):
    spec = CONFIG["models"][name]
    path = cache / spec["url"].split("/")[-1]
    if sha256(path) != spec["sha256"]:
        raise ValueError(f"Wrong encoder weights for {name}")
    state = torch.load(path, weights_only=True, map_location="cpu")
    if name == "resnet50":
        net = resnet50(weights=None)
        net.load_state_dict(state)
        net.fc = torch.nn.Identity()
    else:
        if not (cache/"EUPE"/"hubconf.py").is_file():
            raise FileNotFoundError("No cached EUPE code")
        repo = models.official_code(cache, spec)
        net = torch.hub.load(str(repo), name, source="local", pretrained=False)
        net.load_state_dict({k:v for k,v in state.items() if not k.startswith("projectors.")})
    return net.eval().requires_grad_(False)


def soften(image, mask, sigma):
    mask = mask.astype(np.float32)
    num = cv2.GaussianBlur(image * mask, (0,0), sigma)
    den = cv2.GaussianBlur(mask[:,:,0], (0,0), sigma)
    return np.clip(num / np.maximum(den, 1e-6)[:,:,None], 0, 255).astype(np.uint8)


def render(data, ids, sigma, tiles, pool):
    mask = np.unpackbits(data.masks[ids], axis=2).astype(bool)[...,None]
    original = data.images[ids]
    softened = np.stack(list(pool.map(lambda pair: soften(*pair, sigma), zip(original, mask))))
    for bg in ("same", "cross"):
        keys = data.pairs[bg][ids]
        yield "fg_"+bg, np.where(mask, softened, data.real[keys])
        yield "bg_"+bg, np.where(mask, original, np.stack([tiles[k] for k in keys]))


def main():
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    status = read_json(RUN/"status.json")
    assert status["state"]=="complete" and status["heads"]=="v1"
    sig = read_json(RUN/"features/blocks.json")["signature"]
    assert sig == read_json(DEST.parent/"provenance.json")["features"]["signature"]
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    data = Interventions(RUN)
    ids = data.indices["test"]
    assert len(ids) == 7557
    used = np.unique(np.r_[data.pairs["same"][ids], data.pairs["cross"][ids]])
    with patch.object(features, "get_backbone", local_backbone):
        enc = features.Encoders(MODEL_CACHE, False)
    folder = DEST/"features"
    folder.mkdir(parents=True, exist_ok=True)
    batch = CONFIG["encoding"]["batch_size"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for sigma in (2,8):
            flag = folder/f"complete_{sigma}.json"
            if flag.exists():
                assert read_json(flag)["signature"] == sig
                continue
            tiles = {k:cv2.GaussianBlur(data.real[k],(0,0),sigma) for k in used}
            result = {}
            start = dict(enc.counts)
            for lo in range(0,len(ids),batch):
                part = ids[lo:lo+batch]
                for view, rgb in render(data, part, sigma, tiles, pool):
                    for model, x in enc.compute(rgb).items():
                        key = f"{sigma}_{view}_{model}"
                        if key not in result:
                            result[key] = np.empty((len(ids),x.shape[1]),dtype=np.float16)
                        result[key][lo:lo+len(part)] = x
                if lo%1200==0:
                    print("sigma",sigma,"test",lo+len(part),enc.counts,flush=True)
            assert len(result)==8
            for name,x in result.items():
                assert np.isfinite(x).all() and np.allclose(np.linalg.norm(x.astype(float),axis=1),1,atol=.002)
                np.save(folder/(name+".npy"),x)
            np.save(folder/f"ids_{sigma}.npy",ids)
            flag.write_text(json.dumps(dict(signature=sig, sigma=sigma, rows=len(ids),
               counts={k:v-start[k] for k,v in enc.counts.items()},gpu=torch.cuda.get_device_name(),
               opencv=cv2.__version__,torch=torch.__version__),indent=2),encoding="utf-8")
            print("completed",sigma,enc.counts,flush=True)


if __name__=="__main__":
    main()
