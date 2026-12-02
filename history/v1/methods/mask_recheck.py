"""Compare original and visually reviewed masks on the same held-out bird and background."""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from interventions import Interventions
from prepare import get_pair
from settings import OUT, SEED, read_json, save_json


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def refine(rgb, mask):
    """Local GrabCut refinement in a narrow band around the native detector outline."""
    initial = np.asarray(mask.convert("L")) > 0
    x0, y0, x1, y1 = mask.getbbox()
    radius = min(14, max(3, round(.045 * max(x1 - x0, y1 - y0))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    binary = initial.astype(np.uint8)
    band = cv2.dilate(binary, kernel) > 0
    core = cv2.erode(binary, kernel) > 0
    if not core.any():
        return initial
    labels = np.full(initial.shape, cv2.GC_BGD, dtype=np.uint8)
    labels[band] = cv2.GC_PR_BGD
    labels[initial] = cv2.GC_PR_FGD
    labels[core] = cv2.GC_FGD
    cv2.setRNGSeed(173)
    bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
    cv2.grabCut(bgr, labels, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    return (labels == cv2.GC_FGD) | (labels == cv2.GC_PR_FGD)


def prepare(root, destination):
    cv2.setNumThreads(1)
    data = Interventions(root)
    by_obs = {r["obs"]: r for r in data.rows}
    review = read_json(root.parent / "audit/test_quality/review.json")
    flagged = [r for r in review["items"] if not r["clean"]]
    notes, packed = [], []
    for item in flagged:
        row = by_obs[item["obs"]]
        assert row["split"] == "test"
        rgb, original = get_pair(row)
        base = original.resize((256, 256), Image.Resampling.NEAREST)
        assert np.array_equal(np.asarray(base) > 0, np.unpackbits(data.masks[row["index"]], axis=1))
        proposal = refine(rgb, original)
        # The blinded original inspection identified this disconnected island as a piece of branch.
        if item["obs"] == 151205891:
            _, component, stats, _ = cv2.connectedComponentsWithStats(proposal.astype(np.uint8), connectivity=8)
            proposal = component == (1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        image = Image.fromarray(proposal.astype(np.uint8) * 255).resize((256, 256), Image.Resampling.NEAREST)
        new_mask = np.asarray(image) > 0
        assert new_mask.any() and not new_mask.all()
        packed.append(np.packbits(new_mask, axis=1))
        notes.append(dict(sample=item["sample"], obs=item["obs"], index=row["index"], previous_note=item["note"]))
    destination.mkdir(parents=True, exist_ok=True)
    np.save(destination / "candidate_masks.npy", np.stack(packed))
    save_json(destination / "cases.json", notes)


def score(root, destination, cache):
    import torch
    from torch.nn import functional as F
    from features import Encoders

    cases = read_json(destination / "cases.json")
    decisions = read_json(destination / "visual_review.json")
    mask_file = destination / "candidate_masks.npy"
    assert decisions["mask_sha256"] == checksum(mask_file)
    assert {r["sample"] for r in cases} == {r["sample"] for r in decisions["items"]}
    better = {r["sample"]: r["better"] for r in decisions["items"]}
    packed = np.load(mask_file)
    data = Interventions(root)
    torch.set_num_threads(2)
    encoder = Encoders(cache, cpu=True)
    methods = {}
    for model in encoder.models:
        checkpoint = torch.load(root / "heads" / model / str(SEED) / "ERM.pt", map_location="cpu", weights_only=True)
        assert checkpoint["manifest_sha256"] == checksum(root / "manifest.json")
        with np.load(root / "results" / f"{model}_predictions.npz") as z:
            run = list(zip(z["seeds"], z["methods"])).index((SEED, "ERM"))
            reference = {view: dict(zip(z["obs"], z["predictions"][run, list(z["views"]).index(view)]))
                         for view in ("same", "cross")}
        methods[model] = checkpoint, reference
    results = []
    for start in range(0, len(cases), 6):
        chunk = cases[start:start + 6]
        ids = np.array([r["index"] for r in chunk])
        revised = np.unpackbits(packed[start:start + len(chunk)], axis=2).astype(bool)[..., None]
        original = np.unpackbits(data.masks[ids], axis=2).astype(bool)[..., None]
        birds = data.images[ids]
        for view in ("same", "cross"):
            before = data.batch(view, ids, birds, original)
            after = data.batch(view, ids, birds, revised)
            for model, embeddings in encoder.compute(np.concatenate([before, after])).items():
                head, reference = methods[model]
                x = (torch.from_numpy(embeddings).float() - head["mean"]) / head["std"]
                guesses = F.linear(x, head["head"]["weight"], head["head"]["bias"]).argmax(1).numpy()
                for case, a, b in zip(chunk, *np.split(guesses, 2), strict=True):
                    row = data.rows[case["index"]]
                    results.append(dict(obs=case["obs"], sample=case["sample"], model=model, view=view,
                                      better=better[case["sample"]], truth=row["y"], before=int(a), after=int(b),
                                      formal=int(reference[view][case["obs"]])))
    save_json(destination / "paired_predictions.json", dict(seed=SEED, method="ERM", items=results,
              review_sha256=checksum(destination / "visual_review.json"), mask_sha256=checksum(mask_file)))


def summarize(root, destination, predictions):
    initial = read_json(root.parent / "audit/test_quality/review.json")["items"]
    clean = {r["obs"]: r["clean"] for r in initial}
    by_quality, transitions = [], []
    for model in ("resnet50", "eupe_vitt16"):
        with np.load(root / "results" / f"{model}_predictions.npz") as z:
            run = list(zip(z["seeds"], z["methods"])).index((SEED, "ERM"))
            for view in ("original", "same", "cross"):
                errors = z["predictions"][run, list(z["views"]).index(view)] != z["truth"]
                for flag in (True, False):
                    selected = np.array([clean.get(obs) == flag for obs in z["obs"]])
                    by_quality.append(dict(model=model, view=view, clean=flag, n=int(selected.sum()),
                                           errors=int(errors[selected].sum())))
        for view in ("same", "cross"):
            subset = [r for r in predictions if r["model"] == model and r["view"] == view]
            for name, cases in (("all_candidates", subset), ("visually_improved", [r for r in subset if r["better"]])):
                before = np.array([r["before"] == r["truth"] for r in cases])
                after = np.array([r["after"] == r["truth"] for r in cases])
                transitions.append(dict(model=model, view=view, subset=name, n=len(cases),
                                        errors_before=int((~before).sum()), errors_after=int((~after).sum()),
                                        wrong_to_right=int((~before & after).sum()), right_to_wrong=int((before & ~after).sum())))
    save_json(destination / "summary.json", dict(initial_quality=by_quality, paired=transitions,
              original_predictions_reproduced=sum(r["before"] == r["formal"] for r in predictions),
              original_predictions_compared=len(predictions)))


def figure(root, destination, predictions):
    data = Interventions(root)
    names = [s["common"] for s in read_json(root / "dataset.json")["species"]]
    cases = read_json(destination / "cases.json")
    masks = np.load(destination / "candidate_masks.npy")
    font_dir = next(p for p in (Path("C:/Windows/Fonts"), Path("/mnt/c/Windows/Fonts")) if (p / "msjh.ttc").exists())
    regular = lambda size: ImageFont.truetype(str(font_dir / "msjh.ttc"), size)
    bold = lambda size: ImageFont.truetype(str(font_dir / "msjhbd.ttc"), size)
    width, height = 1392, 963
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    ink = "#182b37"
    draw.text((32, 18), "同一張照片，只修鳥身遮罩", fill=ink, font=bold(36))
    draw.text((34, 73), "前三欄放大鳥身附近，最後一欄是模型收到的完整換景圖。", fill="#40575e", font=regular(24))
    examples = [(24, "same", "白頭翁", "同種背景", "尾巴旁多帶進來的細枝減少"),
                (44, "cross", "紅嘴黑鵯", "異種背景", "補回腳趾上可見的部分紅色")]
    for row_number, (sample, view, name, condition, change) in enumerate(examples):
        p = next(i for i, case in enumerate(cases) if case["sample"] == sample)
        idx = np.array([cases[p]["index"]])
        rgb = data.images[idx]
        original = np.unpackbits(data.masks[idx], axis=2).astype(bool)[..., None]
        revised = np.unpackbits(masks[p:p+1], axis=2).astype(bool)[..., None]
        assert names[data.rows[idx[0]]["y"]] == name
        old_composite = data.batch(view, idx, rgb, original)
        new_composite = data.batch(view, idx, rgb, revised)
        assert not np.any(np.any(old_composite != new_composite, axis=-1) & (original == revised)[..., 0])
        images = [rgb[0], data.batch("gray", idx, rgb, original)[0], data.batch("gray", idx, rgb, revised)[0],
                  new_composite[0]]
        left, top, right, bottom = Image.fromarray((original | revised)[0, ..., 0]).getbbox()
        side = min(256, max(right - left, bottom - top) + 16)
        x = min(max(0, (left + right - side) // 2), 256 - side)
        y = min(max(0, (top + bottom - side) // 2), 256 - side)
        roi = (x, y, x + side, y + side)
        y0 = 123 + 417 * row_number
        draw.text((34, y0), f"{name}　｜　{condition}　｜　{change}", fill=ink, font=bold(27))
        labels = ("原照局部", "原遮罩留下的部分", "修整後留下的部分", "修整後換景全圖")
        for j, (array, title) in enumerate(zip(images, labels)):
            picture = Image.fromarray(array)
            if j < 3:
                picture = picture.crop(roi)
            picture = picture.resize((256, 256), Image.Resampling.NEAREST)
            cx = 174 + 346 * j
            sheet.paste(picture, (cx - 128, y0 + 48))
            draw.text((cx, y0 + 313), title, fill="#40575e", font=regular(23), anchor="mt")
        outcomes = []
        for model, label in (("resnet50", "ResNet"), ("eupe_vitt16", "EUPE")):
            result = next(r for r in predictions if (r["sample"], r["view"], r["model"]) == (sample, view, model))
            outcomes.append(f"{label}　{names[result['before']]} → {names[result['after']]}")
        draw.text((34, y0 + 357), "修前 → 修後　　 " + "　　　".join(outcomes), fill=ink, font=bold(24))
        if row_number == 0:
            draw.line((34, y0 + 403, width - 34, y0 + 403), fill="#d6dfe0", width=2)
    out = Path(__file__).resolve().parent.parent / "report_figures/mask-recheck.jpg"
    sheet.save(out, quality=94, subsampling=0)


if __name__ == "__main__":
    import os
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score", "report"))
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    run = OUT / "run"
    target = run / "mask_recheck"
    if args.action == "prepare":
        prepare(run, target)
    elif args.action == "report":
        predictions = read_json(target / "paired_predictions.json")["items"]
        summarize(run, target, predictions)
        figure(run, target, predictions)
    else:
        default_cache = Path(os.environ["LOCALAPPDATA"]) / "ml-final-model-cache" if os.name == "nt" else None
        if args.cache is None and default_cache is None:
            parser.error("Pass the existing model cache with --cache.")
        score(run, target, args.cache or default_cache)
