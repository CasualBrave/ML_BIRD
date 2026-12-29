"""Prepare the frozen V2 test inputs for interventions.py and color/color_test.py.

Run from the repository root with Python 3.11, NumPy 1.25.2 and Pillow 11.0.0.
Use a dedicated output folder. No network is used unless --download is given.

    python analysis/prepare_inputs.py --originals /path/to/original --data work/v2 --smoke
    python analysis/prepare_inputs.py --originals /path/to/original --data work/v2

The smoke check verifies the eight pilot birds and their paired backgrounds.
--pilot builds the complete bank but only the eight pilot birds. Omit both flags
for all 2,802 test birds. Repeat the command to resume a partial build.
"""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PILOT = (0, 175, 511, 877, 1248, 1688, 2183, 2801)
MASK_BYTES = 512 * 512 // 8


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cached(path, contents):
    """Populate new paths only. Do not silently replace an unrelated file."""
    if path.exists():
        check(path.read_bytes() == contents, f"Different existing file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_bytes(contents)
    tmp.replace(path)


def bank_file(folder, donors, background, expected):
    """The .npy header, row order and pixels must match the frozen snapshot."""
    final = folder / "bank512.npy"
    if final.exists():
        check(sha(final) == expected, "Existing bank differs. Choose a new --data folder.")
        print("Verified existing bank.")
        return
    tmp = folder / "bank512.partial.npy"
    shape = (len(donors), 512, 512, 3)
    if tmp.exists():
        bank = np.lib.format.open_memmap(tmp, mode="r+")
        check(bank.dtype == np.uint8 and bank.shape == shape, "Unexpected partial bank")
    else:
        bank = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=shape)
    try:
        for i, donor in enumerate(donors):
            if hashlib.sha256(bank[i]).hexdigest() != donor["rgb_sha256"]:
                bank[i] = np.asarray(background(i))
            if (i + 1) % 50 == 0:
                bank.flush()
                print(f"Backgrounds {i + 1}/{len(donors)}", flush=True)
        bank.flush()
    finally:
        del bank
    check(sha(tmp) == expected, "Bank checksum mismatch. Verify NumPy and Pillow versions.")
    tmp.replace(final)
    print(f"Verified {len(donors)} backgrounds and full bank checksum.")


def save_png(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with Image.open(path) as old:
            check(old.mode == image.mode and old.size == image.size
                  and old.tobytes() == image.tobytes(), f"Different existing PNG: {path}")
    else:
        tmp = path.with_suffix(".png.partial")
        image.save(tmp, format="PNG", compress_level=1)
        tmp.replace(path)
    return sha(path)


def foregrounds(data, folder, selected, sources, verified_file, load_image):
    log = folder / "prepared_test.jsonl"
    completed = {}
    if log.exists():
        for line in log.read_text("utf8").splitlines():
            if not line:
                continue
            try:
                i, x, y = json.loads(line)
            except ValueError:  # A stopped run can leave an incomplete last line.
                continue
            completed[i] = (x, y)

    done = 0
    with log.open("a", encoding="utf8") as journal:
        journal.write("\n")
        chunks = sorted({r["index"] // 5000 * 5000 for r in selected})
        for start in chunks:
            path = verified_file(f"masks-{start:05}.bin.gz")
            with gzip.open(path, "rb") as stream:
                for row in selected:
                    i = row["index"]
                    if i < start or i >= start + 5000:
                        continue
                    crop, mask = (data / row[key] for key in ("crop", "mask"))
                    for output in (crop, mask):
                        check(output.resolve().is_relative_to(data)
                              and output.suffix == ".png", "Unsafe output path")
                    if i in completed and crop.is_file() and mask.is_file():
                        if completed[i] == (sha(crop), sha(mask)):
                            done += 1
                            continue
                    bird = load_image(row, sources[i])
                    stream.seek((i - start) * MASK_BYTES)
                    raw = stream.read(MASK_BYTES)
                    check(len(raw) == MASK_BYTES, f"Truncated mask at row {i}")
                    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).reshape(512, 512)
                    check(0 < bits.sum() < bits.size, f"Empty or full mask at row {i}")
                    x = save_png(crop, bird)
                    y = save_png(mask, Image.fromarray(bits * 255))
                    print(json.dumps([i, x, y]), file=journal, flush=True)
                    done += 1
                    if done % 100 == 0:
                        print(f"Birds {done}/{len(selected)}", flush=True)
    check(done == len(selected), "Incomplete test set")
    print(f"Verified {done} test crops and masks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data", type=Path, required=True, help="Dedicated V2 output directory")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--originals", type=Path, help="Original image directory, as in v2/sample.py")
    source.add_argument("--download", action="store_true", help="Fetch matching iNaturalist Open Data photos")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="Check samples only, no background bank")
    mode.add_argument("--pilot", action="store_true", help="Eight pilot birds plus complete bank")
    args = parser.parse_args()
    if args.originals and not args.originals.is_dir():
        parser.error("--originals must point to an existing directory")
    v2 = args.repo.resolve() / "v2"
    sys.path.insert(0, str(v2))
    from sample import image  # Source identity, SHA-256, EXIF, crop and resize as in the paper.

    data = args.data.resolve()
    folder = data / "run" / "feature_512_a"
    checksums = json.loads((v2 / "checksums.json").read_text("utf8"))

    def verified_file(name):
        path = v2 / "frozen" / name
        check(sha(path) == checksums["frozen/" + name], f"Unexpected snapshot file: {name}")
        return path

    def metadata(name, expected=None):
        raw = gzip.decompress(verified_file(name + ".json.gz").read_bytes())
        if expected:
            check(hashlib.sha256(raw).hexdigest() == expected, f"{name} checksum")
            cached(folder / (name + ".json"), raw)
        return json.loads(raw)

    meta = json.loads(verified_file("dataset.json").read_text("utf8"))
    rows = metadata("manifest", meta["sha256"])
    donors = metadata("background_donors", meta["donors_sha256"])
    sources = metadata("sources")
    test = [r for r in rows if r["split"] == "test"]
    check(len(test) == 2802 and len(donors) == 1065 and len(sources) == len(rows) + len(donors),
          "Unexpected snapshot size")
    selected = [test[i] for i in PILOT] if args.smoke or args.pilot else test

    def load_image(row, source_info):
        return image(row, source_info, args.originals)

    def background(i):
        row = donors[i]
        check(row["bank_id"] == i, f"Wrong donor row {i}")
        img = load_image(row, sources[len(rows) + i])
        check(hashlib.sha256(img.tobytes()).hexdigest() == row["rgb_sha256"],
              f"Background {i} pixels differ. Check Pillow version.")
        return img

    if args.smoke:
        ids = {r[k] for r in selected for k in ("same", "cross")}
        for i in sorted(ids):
            background(i)
        print(f"Smoke check: verified {len(ids)} backgrounds. No full bank built.")
    else:
        bank_file(folder, donors, background, meta["bank_sha256"])
    foregrounds(data, folder, selected, sources, verified_file, load_image)
    if args.smoke:
        print("Run again without --smoke for inference.")
    elif args.pilot:
        print("Ready for --pilot inference with separately supplied encoder weights.")
    else:
        print("Ready for test inference with separately supplied encoder weights.")


if __name__ == "__main__":
    main()
