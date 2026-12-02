"""Reproduce the Taiwan bird background-swap experiment."""
import argparse
import hashlib
import io
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from filelock import FileLock
import numpy as np

SOURCE = Path(__file__).resolve().parent / "experiment"
sys.path.insert(0, str(SOURCE))
from inputs import Photos, ai_tiles, check, head_paths, image_pixels, prepare, sample_mask, tile_pixels
from settings import FROZEN, MODEL_CACHE, OUT, REPO, read_json, save_json, sha256


def sample():
    import torch
    from torch.nn import functional as F
    from features import Encoders

    rows, donors, _, _ = check()
    expected = read_json(REPO / "reference/sample.json")
    row = next(r for r in rows if r["obs"] == expected["observation"])
    photos = Photos()
    pair = {v: donors[row[v]] for v in ("same", "cross")}
    for source in [row, *pair.values()]:
        photos.fetch(source)
    bird = image_pixels(photos.rgb(row))
    mask = sample_mask(row["index"])
    views = {"original": bird}
    for name, donor in pair.items():
        views[name] = np.where(mask, bird, tile_pixels(photos.rgb(donor), donor))
    views["ai_water"] = np.where(mask, bird, ai_tiles()[row["ai_tile"]])
    for view, rgb in views.items():
        if hashlib.sha256(rgb.tobytes()).hexdigest() != expected["rgb_sha256"][view]:
            raise ValueError(f"The {view} image differs from the reference pixels")
    torch.set_num_threads(2)
    encoder = Encoders(MODEL_CACHE, cpu=True)
    labels = [s["species"] for s in read_json(FROZEN / "dataset.json")["species"]]
    outcomes = {}
    with zipfile.ZipFile(FROZEN / "heads.zip") as archive:
        for model, vectors in encoder.compute(np.stack(list(views.values()))).items():
            key = f"heads/{model}/{expected['seed']}/{expected['method']}.pt"
            head = torch.load(io.BytesIO(archive.read(key)), weights_only=True, map_location="cpu")
            features = (torch.from_numpy(vectors).float() - head["mean"]) / head["std"]
            predictions = F.linear(features, head["head"]["weight"], head["head"]["bias"]).argmax(1).tolist()
            outcomes[model] = dict(zip(views, predictions))
            print(model, {v: labels[k] for v, k in outcomes[model].items()})
    result = {"observation": row["obs"], "predictions": outcomes, "expected": expected["predictions"],
              "matches_reference": outcomes == expected["predictions"],
              "sources": [{k: r[k] for k in ("photo","author","license","observation_url","url")} for r in [row,*pair.values()]]}
    save_json(OUT / "sample.json", result)
    print(f"Four pixel checks passed. Predictions match recorded labels: {result['matches_reference']}. {OUT / 'sample.json'}")


def install_heads():
    with zipfile.ZipFile(FROZEN / "heads.zip") as archive:
        files = {name: archive.read(name) for name in head_paths()}
    run = OUT / "run"
    for name, contents in files.items():
        target = run / name
        if target.exists() and target.read_bytes() != contents:
            raise ValueError(f"{target} already contains a different fit. Choose a separate ML_BIRD_DATA for v1 heads.")
    for name, contents in files.items():
        target = run / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_suffix(target.suffix + ".partial")
            temp.write_bytes(contents)
            temp.replace(target)


def run(args):
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / ".pipeline.lock"), timeout=0):
        commit = subprocess.run(["git","-C",str(REPO),"rev-parse","HEAD"], capture_output=True, text=True)
        worktree = subprocess.run(["git","-C",str(REPO),"status","--porcelain"], capture_output=True, text=True)
        status = {"commit": commit.stdout.strip() or None, "uncommitted_changes": bool(worktree.stdout.strip()),
                  "config_sha256": sha256(REPO / "config/experiment.json"),
                  "protocol_sha256": sha256(REPO / "config/protocol.json"),
                  "heads": "v1" if args.use_v1_heads else "retrained",
                  "started_utc": datetime.now(timezone.utc).isoformat(), "completed_stages": []}
        path = OUT / "run/status.json"
        def execute(module, *options):
            subprocess.run([sys.executable, "-B", str(SOURCE / module), *options], check=True)
        stages = [
            ("prepare", lambda: prepare(args.workers, args.from_shards)),
            ("encode", lambda: execute("features.py", *(["--cpu"] if args.cpu else []))),
            ("load_v1_heads" if args.use_v1_heads else "train", install_heads if args.use_v1_heads else lambda: execute("train.py")),
            ("evaluate", lambda: execute("evaluate.py")),
        ]
        for name, action in stages:
            status.update(stage=name, state="running")
            save_json(path, status)
            try:
                action()
            except BaseException:
                status.update(state="interrupted")
                save_json(path, status)
                raise
            status["completed_stages"].append(name)
        status.update(state="complete", finished_utc=datetime.now(timezone.utc).isoformat())
        save_json(path, status)
        print(OUT / "run/results/metrics.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="verify the compact release offline")
    commands.add_parser("sample", help="fetch three source photos and predict four views on CPU")
    data = commands.add_parser("prepare", help="restore only the formal inputs")
    full = commands.add_parser("run", help="prepare, encode, fit and evaluate all 30 runs")
    for cmd in (data, full):
        cmd.add_argument("--workers", type=int, default=6, help="number of simultaneous photo downloads")
        cmd.add_argument("--from-shards", type=Path, help="reuse the original formal SQLite image archive")
    full.add_argument("--cpu", action="store_true", help="encode images on CPU")
    full.add_argument("--use-v1-heads", action="store_true", help="evaluate the released heads directly")
    args = parser.parse_args()
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be positive")
    if args.command == "check":
        check()
    elif args.command == "sample":
        sample()
    elif args.command == "prepare":
        prepare(args.workers, args.from_shards)
    else:
        run(args)


if __name__ == "__main__":
    main()
