"""Use alternate photos, then an independent COCO segmenter on unused observations if needed."""
import argparse
import io
import sqlite3
import time

from segment import Segmenter, process
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn

from settings import OUT, read_json, save_json


def alternate():
    worker=Segmenter()
    while True:
        sources=sorted((OUT/"alternative_images").glob("*.db"))
        todo=[p for p in sources if not (OUT/"alternate_masks"/p.name).exists()]
        for p in todo:
            process(p,OUT/"alternate_masks"/p.name,worker)
        if not todo and (OUT/"alternate_download_complete.json").exists():
            break
        if not todo:time.sleep(4)
    save_json(OUT/"alternate_segmentation.json",dict(gpu=worker.n_gpu,cpu=worker.n_cpu,oom=worker.oom))


def read_memory(path):
    db=sqlite3.connect(":memory:")
    import shutil
    try:
        with path.open("rb") as f, io.BytesIO() as buf:
            shutil.copyfileobj(f,buf,length=256*1024); db.deserialize(buf.getvalue())
    except (MemoryError,OSError):
        db.close()
        db=sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True)
    return db


class SecondDetector:
    def __init__(self):
        self.weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT
        self.bird=self.weights.meta["categories"].index("bird")
        self.model=maskrcnn_resnet50_fpn(weights=self.weights,min_size=600,max_size=900).eval()
        self.device="cpu"
        self.cuda=torch.cuda.is_available()
        self.single_batch=False
        if self.cuda:torch.cuda.set_per_process_memory_fraction(.30)
        torch.set_num_threads(3)
        self.counts={"cpu":0,"cuda":0,"oom":0}

    @torch.inference_mode()
    def run(self,images):
        if self.single_batch and len(images)>1:
            return [self.run([image])[0] for image in images]
        device="cuda" if self.cuda and torch.cuda.mem_get_info()[0] > 1700*2**20 else "cpu"
        def compute(d):
            if self.device!=d:
                self.model.to(d); self.device=d
                if d=="cpu":torch.cuda.empty_cache()
            tensors=[torch.from_numpy(im).permute(2,0,1).to(d).float()/255 for im in images]
            return self.model(tensors)
        retry=False
        try:
            pred=compute(device)
        except torch.OutOfMemoryError:
            self.counts["oom"]+=1
            retry=True
        if retry:
            torch.cuda.empty_cache()
            if device=="cuda" and len(images)>1:
                self.single_batch=True
                return [self.run([image])[0] for image in images]
            device="cpu"
            self.model.to(device)
            self.device=device
            torch.cuda.empty_cache()
            pred=compute(device)
        self.counts[device]+=len(images)
        results=[]
        for p in pred:
            ids=torch.where((p["labels"]==self.bird)&(p["scores"]>=.45))[0]
            if len(ids)!=1 or p["scores"][ids[0]]<.75:
                results.append(("unconfirmed",0.,0.,None));continue
            mask=(p["masks"][ids[0],0]>=.5).byte().cpu().numpy()
            area=float(mask.mean())
            if not .003<=area<=.85:
                results.append(("mask_area",0.,area,None));continue
            good,png=cv2.imencode(".png",mask*255,[cv2.IMWRITE_PNG_COMPRESSION,3])
            assert good
            results.append(("maskrcnn_single",float(p["scores"][ids[0]]),area,png.tobytes()))
        if device=="cuda":time.sleep(.025)
        return results


def supplement():
    needs=read_json(OUT/"recovery_targets.json")
    detector=SecondDetector()
    folder=OUT/"rescued";folder.mkdir(exist_ok=True)
    for target in needs:
        tid,needed=target["taxon"],target["additional"]
        if needed<=0: continue
        added=0
        for path in sorted((OUT/"masks").glob(f"{tid}_*.db")):
            if path.stem.endswith("_000"):continue
            dest=folder/path.name
            if dest.exists():continue
            mb=read_memory(path)
            eligible=[i for i, in mb.execute("SELECT obs FROM masks WHERE status IN ('no_bird','low_confidence') ORDER BY obs")]
            mb.close()
            alt=OUT/"alternate_masks"/path.name
            if alt.exists():
                adb=read_memory(alt); already={v for v, in adb.execute("SELECT obs FROM masks WHERE png IS NOT NULL")};adb.close()
                eligible=[o for o in eligible if o not in already]
            writer=sqlite3.connect(":memory:")
            writer.execute("CREATE TABLE masks(obs INTEGER PRIMARY KEY,status TEXT,confidence REAL,coverage REAL,png BLOB)")
            images=read_memory(OUT/"images"/path.name)
            for start in range(0,len(eligible),2):
                ids=eligible[start:start+2]
                rgb=[]
                for obs in ids:
                    b=images.execute("SELECT jpeg FROM images WHERE obs=?",(obs,)).fetchone()[0]
                    with Image.open(io.BytesIO(b)) as im:
                        rgb.append(np.array(ImageOps.exif_transpose(im).convert("RGB"),copy=True))
                results=detector.run(rgb)
                writer.executemany("INSERT INTO masks VALUES(?,?,?,?,?)",[(i,*r) for i,r in zip(ids,results)])
                added+=sum(r[3] is not None for r in results)
            images.close();writer.commit()
            tmp=dest.with_suffix(".sealed");tmp.write_bytes(writer.serialize());tmp.replace(dest);writer.close()
            print(tid,path.name,"added",added,"target",needed,flush=True)
            if added>=needed:break
    save_json(OUT/"recovery_runtime.json",detector.counts)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("stage",choices=("alternate","supplement"))
    a=ap.parse_args()
    alternate() if a.stage=="alternate" else supplement()
