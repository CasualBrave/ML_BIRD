"""Separate, rule-labeled test of typical foraging context on four documented taxa."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from settings import OUT, read_json, save_json

GUILD={4943:"water",4981:"water",204524:"woodland",367544:"woodland"}
SOURCES={
    "4943":"https://www.taiwan.nps.gov.tw/home/zh-tw/eco-gallery/21403.html",
    "4981":"https://www.allaboutbirds.org/guide/black-crowned_night-heron/lifehistory/",
    "204524":"https://www.tfri.gov.tw/News_Content2.aspx?n=7498&s=10627",
    "367544":"https://www.tfri.gov.tw/News_Content2.aspx?n=7498&s=10627",
}


def sheets(root):
    donors=read_json(root/"background_donors.json")
    bank=np.load(root/"real_bank.npy",mmap_mode="r")
    # Only training donors may supply scene-probe labels. Present pixels, without bird identifiers.
    ids=[d["bank_id"] for d in donors if d["split"]=="train"]
    np.random.default_rng(20261201).shuffle(ids)
    selected=ids[:240]
    dest=root/"ecology";dest.mkdir(exist_ok=True)
    for start in range(0,len(selected),60):
        image=Image.new("RGB",(1000,6*113),"white");draw=ImageDraw.Draw(image)
        for j,k in enumerate(selected[start:start+60]):
            x,y=j%10*100,j//10*113
            image.paste(Image.fromarray(bank[k]).resize((98,90)),(x,y))
            draw.text((x+3,y+91),str(k),fill="black")
        image.save(dest/f"scene_training_{1+start//60}.jpg",quality=91)
    save_json(dest/"annotation_sample.json",selected)


def compute(root,cache):
    from features import Encoders
    import torch
    torch.set_num_threads(3)
    directory=root/"ecology"
    annotations=read_json(directory/"scene_labels.json")
    approved=set(read_json(directory/"annotation_sample.json"))
    donors=read_json(root/"background_donors.json")
    excluded=set(read_json(root/"donor_review/applied.json")["excluded"])
    water=[i for i in annotations["water"] if i not in excluded]
    wood=[i for i in annotations["woodland"] if i not in excluded]
    assert len(set(water+wood))==len(water)+len(wood) and set(water+wood)<=approved
    assert all(donors[i]["split"]=="train" for i in water+wood)
    assert min(len(water),len(wood))>=5
    bank=np.load(root/"real_bank.npy",mmap_mode="r")
    ai=np.load(root/"ai_bank.npy")[:6]
    inputs=np.concatenate([bank[water+wood],ai])
    encoder=Encoders(cache,True)
    parts={name:[] for name in encoder.models}
    for lo in range(0,len(inputs),8):
        for name,arr in encoder.compute(inputs[lo:lo+8]).items():
            parts[name].append(arr.astype(np.float32))
    source=read_json(root/"dataset.json")["species"]
    manifests=[r for r in read_json(root/"manifest.json") if r["split"]=="test"]
    results={}
    for name in parts:
        features=np.concatenate(parts[name])
        centers=np.stack([features[:len(water)].mean(0),features[len(water):-6].mean(0)])
        centers/=np.linalg.norm(centers,axis=1,keepdims=True)
        scene=(features[-6:]@centers.T).argmax(1)
        with np.load(root/"results"/f"{name}_predictions.npz") as predictions:
            views=list(predictions["views"])
            truth=predictions["truth"]
            pred=predictions["predictions"]
            keys=list(zip(predictions["seeds"],predictions["methods"]))
            assert np.array_equal([r["obs"] for r in manifests],predictions["obs"])
        methods={}
        for k,(seed,method) in enumerate(keys):
            if seed!=20261201:continue
            correct=n=unknown=explanation_correct=0
            examples=[]
            for j,gold_scene in enumerate(("water","woodland")):
                view=views.index("ai_"+gold_scene)
                for i,r in enumerate(manifests):
                    if r["taxon"] not in GUILD: continue
                    n+=1
                    yhat=int(pred[k,view,i])
                    predicted=source[yhat]
                    habitat=("water","woodland")[scene[3*j+r["ai_tile"]]]
                    gold_fit=GUILD[r["taxon"]]==gold_scene
                    if predicted["id"] not in GUILD:
                        unknown+=1
                        continue
                    fit=GUILD[predicted["id"]]==habitat
                    correct+=int(fit==gold_fit)
                    explanation_correct+=int(yhat==truth[i] and habitat==gold_scene and fit==gold_fit)
                    if not fit and len(examples)<4:
                        bird=predicted["common"]
                        reason=(f"場景被判為林木環境。{bird}捕捉水生獵物的典型覓食環境為淺水邊。"
                                if GUILD[predicted["id"]]=="water" else
                                f"場景被判為水岸環境。{bird}典型的取果位置是喬木樹冠。")
                        examples.append(dict(obs=r["obs"],predicted=bird,actual=r["species"],scene=habitat,
                            reference_scene=gold_scene,predicted_fit=fit,reference_fit=gold_fit,
                            reason=reason,source=SOURCES[str(predicted["id"])]))
            methods[str(method)]=dict(n=n,correct=correct,abstentions=unknown,accuracy=correct/n,
                         correct_species_scene_and_decision=explanation_correct/n,examples=examples)
        results[name]=dict(scene_predictions=scene.tolist(),scene_correct=int((scene==[0,0,0,1,1,1]).sum()),
                           methods=methods)
    save_json(directory/"results.json",dict(taxa=GUILD,sources=SOURCES,classes=["water","woodland"],
              n_scene_templates=6,training_scene_counts=[len(water),len(wood)],model_results=results))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("action",choices=("sheets","score"))
    ap.add_argument("--cache",type=Path)
    a=ap.parse_args();root=OUT/"run"
    if a.action=="sheets":sheets(root)
    else:compute(root,a.cache)
