"""Exclude donor crops containing undetected birds before encoding or opening model predictions."""
import argparse
import hashlib
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageDraw

from settings import OUT, SEED, read_json, save_json


def sheets(root):
    dest=root/"donor_review"
    dest.mkdir(exist_ok=True)
    donors=read_json(root/"background_donors.json")
    bank=np.load(root/"real_bank.npy",mmap_mode="r")
    ids=[d["bank_id"] for d in donors if d["split"]!="test"]
    for start in range(0,len(ids),64):
        sheet=Image.new("RGB",(1000,8*123),"white")
        draw=ImageDraw.Draw(sheet)
        for j,i in enumerate(ids[start:start+64]):
            x,y=j%8*125,j//8*123
            sheet.paste(Image.fromarray(bank[i]).resize((120,105),Image.Resampling.BILINEAR),(x,y))
            draw.text((x+2,y+105),str(i),fill="black")
        sheet.save(dest/f"development_{1+start//64:02d}.jpg",quality=93)
    save_json(dest/"development_order.json",ids)


def apply(root):
    dest=root/"donor_review"
    review=read_json(dest/"visual_review.json")
    for filename,field in (("background_donors.json","donor_manifest_sha256"),("real_bank.npy","real_bank_sha256")):
        with (root/filename).open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==review[field], "Crops differ from those visually reviewed"
    excluded={int(i) for i in review["excluded"]}
    donors=read_json(root/"background_donors.json")
    assert set(read_json(dest/"development_order.json"))|set(read_json(root/"natural_scenes/display_order.json"))==set(range(len(donors)))
    assert review["inspected"]==len(donors) and excluded<=set(range(len(donors)))
    info=read_json(root/"dataset.json")
    marker=dest/"applied.json"
    if marker.exists() and read_json(marker)["manifest_sha256"]==info["sha256"]:
        if read_json(marker)["excluded"]==sorted(excluded):
            return
        raise RuntimeError("A different donor review was already applied.")
    if (root/"features/blocks.json").exists() or (root/"results/evaluation.json").exists():
        raise RuntimeError("This data review must precede feature extraction and formal results.")
    rows=read_json(root/"manifest.json")
    available=defaultdict(list)
    for d in donors:
        if d["bank_id"] not in excluded:
            available[d["split"],d["y"]].append(d["bank_id"])
    affected=Counter()
    for r in rows:
        for field in ("same","cross","shared"):
            if r[field] in excluded:
                old=donors[r[field]]
                options=available[r["split"],old["y"]]
                assert options
                j=0
                if field!="shared":
                    key=hashlib.sha256(f"{SEED}|donor-review|{field}|{r['obs']}".encode()).digest()
                    j=int.from_bytes(key[:8],"big") % len(options)
                r[field]=options[j]
                affected[field]+=1
    assert all(r[k] not in excluded for r in rows for k in ("same","cross","shared"))
    original=info["sha256"]
    save_json(root/"manifest.json",rows)
    with (root/"manifest.json").open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    info.update(sha256=digest,active_donors=len(donors)-len(excluded),excluded_donor_ids=sorted(excluded))
    save_json(root/"dataset.json",info)
    save_json(marker,dict(inspected=len(donors),excluded=sorted(excluded),active_donors=info["active_donors"],
              changed_assignments=affected,pre_review_manifest=original,manifest_sha256=digest))
    print("Checked donor bank",len(donors),"excluded",len(excluded),"changed",dict(affected),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("sheets","apply"))
    args=parser.parse_args()
    (sheets if args.action=="sheets" else apply)(OUT/"run")
