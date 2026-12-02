"""Cache paired frozen-backbone features. All foreground pixels are shared by real/AI replacements."""
import argparse
import json
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from models import get_backbone

from settings import CONFIG, MODEL_CACHE, OUT, REPO, read_json, save_json
from interventions import Interventions

BASE_VIEWS = ("original","same","cross")
TEST_VIEWS = ("shared","ai_water","ai_woodland","ai_open","gray","background_only",
              "blur_fg_same","blur_fg_cross","blur_bg_same","blur_bg_cross")
MODELS = {name: spec["features"] for name, spec in CONFIG["models"].items()}




class Encoders:
    def __init__(self,cache,cpu):
        self.cuda=not cpu and torch.cuda.is_available()
        if self.cuda:
            torch.cuda.set_per_process_memory_fraction(CONFIG["encoding"]["gpu_memory_fraction"])
        self.device="cpu"
        self.models={k:get_backbone(k,cache).eval().requires_grad_(False) for k in MODELS}
        self.mean=torch.tensor(CONFIG["input"]["mean"]).reshape(1,3,1,1)
        self.std=torch.tensor(CONFIG["input"]["std"]).reshape(1,3,1,1)
        self.counts={"cpu":0,"cuda":0,"oom":0}
        self.previous_peak_mib=0.0

    def peak_mib(self):
        current=torch.cuda.max_memory_allocated()/2**20 if self.cuda else 0
        return max(self.previous_peak_mib,current)

    def move(self,device):
        if self.device!=device:
            for net in self.models.values():
                net.to(device)
            self.device=device
            if device=="cpu" and self.cuda:
                torch.cuda.empty_cache()

    @torch.inference_mode()
    def compute(self,rgb):
        free=torch.cuda.mem_get_info()[0] if self.cuda else 0
        desired="cuda" if self.cuda and free > (800 if self.device=="cuda" else 1700)*2**20 else "cpu"
        def encode(device):
            self.move(device)
            x=torch.from_numpy(np.ascontiguousarray(rgb)).permute(0,3,1,2).to(device).float().div_(255)
            x=(x-self.mean.to(device))/self.std.to(device)
            result={}
            with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=="cuda"):
                for k,net in self.models.items():
                    out=net(x).float()
                    if not torch.isfinite(out).all() or not (out.norm(dim=1)>0).all():
                        raise FloatingPointError(f"Invalid embedding from {k}")
                    result[k]=F.normalize(out).to(dtype=torch.float16).cpu().numpy()
            self.counts[device]+=len(rgb)
            return result
        try:
            return encode(desired)
        except torch.OutOfMemoryError:
            if desired!="cuda":
                raise
        self.counts["oom"]+=1
        # A module transfer may have been interrupted before self.device was updated.
        for net in self.models.values():
            net.to("cpu")
        self.device="cpu"
        torch.cuda.empty_cache()
        return encode("cpu")


def read_rows(stream, layout, start, stop):
    """Stream contiguous NPY rows in bounded requests across the Windows drive mount."""
    shape=(stop-start,*layout.shape[1:])
    array=np.empty(shape,dtype=layout.dtype)
    stream.seek(layout.offset+start*int(np.prod(layout.shape[1:]))*layout.itemsize)
    target=memoryview(array).cast("B")
    written=0
    while written<len(target):
        n=stream.readinto(target[written:written+256*1024])
        if not n:
            raise EOFError("Truncated NPY pixel buffer")
        written+=n
    return array


def extract_blocks(root,enc,data,batch,signature):
    """Read each photo once from the external drive and process every view before advancing."""
    views=BASE_VIEWS+TEST_VIEWS
    stage=root/"features"
    stage.mkdir(exist_ok=True)
    checkpoint=stage/"blocks.json"
    prev=read_json(checkpoint) if checkpoint.exists() else {}
    offset=prev.get("offset",0) if prev.get("signature")==signature else 0
    files, arrays, times={}, {}, {k:0.0 for k in views}
    if offset:
        times.update(prev.get("times",{}))
        enc.counts.update(prev.get("counts",{}))
        enc.previous_peak_mib=prev.get("peak_allocated_mib",0)
    n=len(data.rows)
    test=data.indices["test"]
    for view in views:
        folder=stage/view
        folder.mkdir(exist_ok=True)
        indices=np.arange(n) if view in BASE_VIEWS else test
        np.save(folder/"ids.npy",indices)
        for model,dim in MODELS.items():
            path=folder/f"{model}.npy"
            arr=np.lib.format.open_memmap(path,mode="r+" if offset else "w+",dtype=np.float16,shape=(len(indices),dim))
            arrays[view,model]=arr.offset
            del arr
            files[view,model]=path.open("r+b")
    photo_source=(root/"images.npy").open("rb")
    mask_source=(root/"masks.npy").open("rb")
    try:
        # Donors are repeatedly sampled out of order. A bounded, sequential preload
        # avoids many gigabytes of random reads across WSL's external-drive mount.
        with (root/"real_bank.npy").open("rb") as source:
            try:
                data.real=read_rows(source,data.real,0,len(data.real))
            except (MemoryError,OSError):
                pass
        block_size=batch*6
        for lo in range(offset,n,block_size):
            hi=min(n,lo+block_size)
            originals=read_rows(photo_source,data.images,lo,hi)
            masks=np.unpackbits(read_rows(mask_source,data.masks,lo,hi),axis=2).astype(bool)[...,None]
            start_test,end_test=np.searchsorted(test,[lo,hi])
            for view in views:
                ids=np.arange(lo,hi) if view in BASE_VIEWS else test[start_test:end_test]
                if not len(ids):
                    continue
                t=time.monotonic()
                dest=lo if view in BASE_VIEWS else int(start_test)
                for j in range(0,len(ids),batch):
                    part=ids[j:j+batch]
                    rgb=data.batch(view,part,originals[part-lo],masks[part-lo])
                    encoded=enc.compute(rgb)
                    for model,features in encoded.items():
                        k=(view,model)
                        f=files[k]
                        f.seek(arrays[k]+(dest+j)*MODELS[model]*2)
                        f.write(features.tobytes())
                    if enc.device=="cuda":
                        time.sleep(.012)
                times[view]+=time.monotonic()-t
            if lo//1024!=hi//1024 or hi==n:
                for f in files.values():
                    f.flush()
                save_json(checkpoint,dict(signature=signature,offset=hi,times=times,counts=enc.counts,
                                         peak_allocated_mib=enc.peak_mib()))
                print("embeddings",hi,"/",n,enc.counts,flush=True)
        for view in views:
            count=n if view in BASE_VIEWS else len(test)
            save_json(stage/view/"complete.json",dict(signature=signature,rows=count,elapsed_seconds=times[view]))
    finally:
        photo_source.close()
        mask_source.close()
        for f in files.values():
            f.close()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cpu",action="store_true")
    ap.add_argument("--batch", type=int, default=CONFIG["encoding"]["batch_size"])
    ap.add_argument("--cache", type=Path, default=MODEL_CACHE)
    args = ap.parse_args()
    if args.batch < 1:
        ap.error("--batch must be positive")
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    root = OUT / "run"
    assert read_json(root / "donor_review/applied.json")["manifest_sha256"] == read_json(root / "dataset.json")["sha256"]
    data=Interventions(root)
    enc=Encoders(args.cache,args.cpu)
    digest=hashlib.sha256()
    for path in (root/"manifest.json",root/"background_donors.json",root/"ai_bank.npy",
                 Path(__file__), Path(__file__).with_name("interventions.py"), Path(__file__).with_name("models.py"),
                 REPO / "config/experiment.json", root / "ready.json"):
        with path.open("rb") as stream:
            for chunk in iter(lambda:stream.read(256*1024),b""):
                digest.update(chunk)
    digest.update(json.dumps([torch.__version__, enc.cuda, torch.version.cuda, args.batch]).encode())
    signature=digest.hexdigest()
    extract_blocks(root,enc,data,args.batch,signature)
    save_json(root/"features"/"runtime.json",dict(counts=enc.counts,torch=torch.__version__,cuda=torch.version.cuda,
              gpu=torch.cuda.get_device_name() if enc.cuda else None,peak_allocated_mib=enc.peak_mib()))
