"""Rebuild one V2 example from three SHA-256 checked iNaturalist photos."""
import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageOps

from replay import F, read, require, unpack


def image(row, source, folder):
    pid = row["photo"]
    url = source["url"]
    parts = urlsplit(url)
    require(source["photo"] == pid and source["obs"] == row["obs"], "source mismatch")
    require(parts.scheme == "https" and parts.hostname in (
        "inaturalist-open-data.s3.amazonaws.com", "inaturalist-open-data.s3.us-east-1.amazonaws.com"
    ) and parts.path.startswith(f"/photos/{pid}/original."), "unexpected source")
    if folder is None:
        with urlopen(url, timeout=45) as r:
            raw = r.read()
    else:
        filename = str(pid) + Path(parts.path).suffix.lower()
        file = folder / filename
        if not file.exists():
            file = folder / f"{pid % 1000:03}" / filename
        raw = file.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == row.get("sha256", row.get("original_hash")),
            f"photo {pid} changed: {url}")
    with Image.open(io.BytesIO(raw)) as im:
        im = ImageOps.exif_transpose(im)
        require(im.size == (source["width"], source["height"]), "source geometry")
        return im.convert("RGB").crop(source["window"]).resize((512, 512), Image.Resampling.LANCZOS)


def rebuild(index, folder, output):
    require(not output.exists(), "choose a new output directory")
    meta = read(F / "dataset.json")
    rows = unpack("manifest", meta["sha256"])
    donors = unpack("background_donors", meta["donors_sha256"])
    sources = unpack("sources")
    require(0 <= index < len(rows), "index out of range")
    x = rows[index]
    original = image(x, sources[index], folder)
    start = index // 5000 * 5000
    with gzip.open(F / f"masks-{start:05}.bin.gz", "rb") as stream:
        stream.seek((index - start) * 32768)
        bits = np.frombuffer(stream.read(32768), np.uint8)
    mask = Image.fromarray(np.unpackbits(bits).reshape(512, 512) * 255)
    result = {"original": original, "mask": mask}
    credits = {"original": sources[index]}
    for view in ("same", "cross"):
        i = x[view]
        donor = donors[i]
        require(donor["split"] == x["split"] and (donor["y"] == x["y"]) == (view == "same"),
                "incorrect donor")
        credits[view] = sources[len(rows) + i]
        background = image(donor, credits[view], folder)
        require(hashlib.sha256(background.tobytes()).hexdigest() == donor["rgb_sha256"],
                "background pixels differ; check Pillow version")
        result[view] = Image.composite(original, background, mask)
    output.mkdir(parents=True)
    for view, im in result.items():
        im.save(output / (view + ".png"))
    (output / "credits.json").write_text(json.dumps(credits, indent=2, ensure_ascii=False), encoding="utf8")
    print(f"Rebuilt row {index}, taxon {x['taxon']}. See {output} and credits.json.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index", type=int, default=26886, help="zero-based V2 manifest index")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--originals", type=Path, help="directory of original images named by photo ID")
    src.add_argument("--download", action="store_true", help="fetch three originals from iNaturalist Open Data")
    p.add_argument("--out", type=Path, required=True, help="new output directory")
    args = p.parse_args()
    rebuild(args.index, args.originals, args.out)
