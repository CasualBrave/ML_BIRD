r"""Predict the 20 ML_BIRD species from a new JPEG/PNG/etc. without running prepare.

Place in ML_BIRD/analysis_v2/predict_images.py and call from the repo root:
    .\.venv\Scripts\python.exe analysis_v2\predict_images.py --input test_images

This reproduces V1's 256x256 full-frame input, official frozen backbones,
L2-normalized float16 features, standardization, and stored linear heads.
"""

import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "experiment"))
from features import Encoders  # noqa: E402
from settings import FROZEN, MODEL_CACHE, read_json  # noqa: E402

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
DEFAULT_METHODS = ("ERM", "GroupDRO")
ALL_METHODS = ("ERM", "MixedERM", "GroupDRO", "DFR", "ShortcutProbe")


def inputs_at(path):
    if path.is_file():
        return [path] if path.suffix.lower() in EXTENSIONS else []
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="One photo or a folder of photos")
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=ALL_METHODS,
                        help="Stored V1 linear-head methods (default: ERM GroupDRO)")
    parser.add_argument("--seed", type=int, default=20261201,
                        choices=(20261201, 20261202, 20261203))
    parser.add_argument("--cpu", action="store_true", help="Use CPU instead of CUDA")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output", type=Path, default=REPO / "analysis_v2" / "results" / "image_predictions.csv")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    photos = inputs_at(args.input)
    if not photos:
        parser.error("No supported image files found. Use JPG, PNG, WEBP, BMP, or TIFF.")
    heads_path = FROZEN / "heads.zip"
    if not heads_path.is_file():
        parser.error(f"Missing saved V1 linear heads: {heads_path}")

    species = read_json(FROZEN / "dataset.json")["species"]
    labels = [record["common"] for record in species]
    torch.set_num_threads(3)
    encoder = Encoders(MODEL_CACHE, cpu=args.cpu)
    output = []
    with zipfile.ZipFile(heads_path) as archive:
        checkpoints = {}
        for model in ("resnet50", "eupe_vitt16"):
            for method in args.methods:
                member = f"heads/{model}/{args.seed}/{method}.pt"
                checkpoint = torch.load(io.BytesIO(archive.read(member)),
                                        weights_only=True, map_location="cpu")
                checkpoints[model, method] = checkpoint
        for offset in range(0, len(photos), args.batch_size):
            batch_paths = photos[offset:offset + args.batch_size]
            rgb = []
            for photo in batch_paths:
                with Image.open(photo) as picture:
                    picture = ImageOps.exif_transpose(picture).convert("RGB")
                    rgb.append(np.asarray(picture.resize((256, 256), Image.Resampling.BILINEAR)))
            encoded = encoder.compute(np.stack(rgb))
            for model, vectors in encoded.items():
                raw = torch.from_numpy(vectors).float()
                for method in args.methods:
                    head = checkpoints[model, method]
                    x = (raw - head["mean"]) / head["std"]
                    logits = F.linear(x, head["head"]["weight"], head["head"]["bias"])
                    top_prob, top_idx = logits.softmax(-1).topk(3, dim=-1)
                    for j, photo in enumerate(batch_paths):
                        preds = [(labels[int(k)], float(p)) for k, p in zip(top_idx[j], top_prob[j])]
                        output.append({
                            "image": str(photo), "model": model, "method": method, "seed": args.seed,
                            "top1": preds[0][0], "top1_softmax": round(preds[0][1], 6),
                            "top2": preds[1][0], "top2_softmax": round(preds[1][1], 6),
                            "top3": preds[2][0], "top3_softmax": round(preds[2][1], 6),
                        })
                        print(f"{photo.name:<30} {model:<12} {method:<13} → {preds[0][0]} "
                              f"(softmax {preds[0][1]:.1%})")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0].keys())
        writer.writeheader()
        writer.writerows(output)
    print(f"\nSaved {len(output)} predictions for {len(photos)} image(s): {args.output}")
    print("Note: only 20 trained species are supported; softmax is not calibrated confidence.")


if __name__ == "__main__":
    main()
