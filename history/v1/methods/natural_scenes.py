"""Blindly label the held-out donor bank, then describe flips by depicted landscape."""
import argparse
import csv
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from settings import OUT, SEED, read_json, save_json

CATEGORIES = ("water", "woodland", "ground", "sky", "built")
NAMES = dict(water="水面與岸邊", woodland="枝幹與樹葉", ground="草地與地面", sky="天空", built="人工設施")


def sheets(root):
    directory = root / "natural_scenes"
    directory.mkdir(exist_ok=True)
    bank = np.load(root / "real_bank.npy", mmap_mode="r")
    ids = [d["bank_id"] for d in read_json(root / "background_donors.json") if d["split"] == "test"]
    np.random.default_rng(SEED + 53).shuffle(ids)
    for start in range(0, len(ids), 48):
        sheet = Image.new("RGB", (8*125, 6*124), "white")
        draw = ImageDraw.Draw(sheet)
        for j, bank_id in enumerate(ids[start:start+48]):
            x, y = (j%8)*125, (j//8)*124
            thumb = Image.fromarray(bank[bank_id]).resize((120, 106), Image.Resampling.BILINEAR)
            sheet.paste(thumb, (x,y))
            draw.text((x+2,y+107), str(bank_id), fill="black")
        sheet.save(directory/f"heldout_{1+start//48:02d}.jpg", quality=92)
    save_json(directory/"display_order.json", ids)


def score(root):
    directory = root / "natural_scenes"
    labels = read_json(directory / "labels.json")
    all_ids = set(read_json(directory / "display_order.json"))
    excluded = set(read_json(root/"donor_review/applied.json")["excluded"])
    by_id = {}
    for category in CATEGORIES:
        for i in labels.get(category, []):
            assert i in all_ids and i not in by_id
            if i not in excluded:
                by_id[i] = category
    rows = [r for r in read_json(root/"manifest.json") if r["split"] == "test"]
    pairs = np.array([[by_id.get(r[v],"unclear") for v in ("same","cross")] for r in rows])
    scored = []
    for model in ("resnet50","eupe_vitt16"):
        with np.load(root/"results"/f"{model}_predictions.npz") as z:
            views = list(z["views"])
            pred, y = z["predictions"], z["truth"]
            assert np.array_equal(z["obs"],[r["obs"] for r in rows])
            for k,(method,seed) in enumerate(zip(z["methods"],z["seeds"])):
                if seed != SEED:continue
                p1,p2 = pred[k,views.index("same")], pred[k,views.index("cross")]
                for a in CATEGORIES:
                    for b in CATEGORIES:
                        subset = (pairs[:,0] == a) & (pairs[:,1] == b)
                        n = int(subset.sum())
                        if not n: continue
                        one,two = p1[subset] == y[subset], p2[subset] == y[subset]
                        scored.append(dict(model=model,method=str(method),source_scene=a,new_scene=b,n=n,
                            n_species=int(len(set(y[subset]))),same_correct=int(one.sum()),cross_correct=int(two.sum()),
                            flip_rate=float((p1[subset] != p2[subset]).mean()),gap=float(one.mean()-two.mean())))
    with (directory/"scene_pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=scored[0].keys());writer.writeheader();writer.writerows(scored)
    save_json(directory/"summary.json",dict(total_test_donors=len(all_ids),active_test_donors=len(all_ids-excluded),labeled_donors=len(by_id),
              counts=Counter(by_id.values()),paired_observations=int(np.all(pairs!="unclear",axis=1).sum()),
              categories=NAMES,results=scored))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("sheets","score"))
    args=parser.parse_args()
    (sheets if args.stage=="sheets" else score)(OUT/"run")
