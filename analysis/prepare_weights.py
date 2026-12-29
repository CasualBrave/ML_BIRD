"""Check the two V2 encoder caches. Add --download to fetch missing official files."""
import argparse
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiment"))
from settings import CONFIG, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="V2 data folder")
    parser.add_argument("--eupe", type=Path, required=True, help="EUPE model and code folder")
    parser.add_argument("--download", action="store_true", help="Fetch missing files at the pinned URLs")
    args = parser.parse_args()
    if args.download:
        from models import fetch_weights, official_code
    for name, folder in [("resnet50", args.data / "models"), ("eupe_vitt16", args.eupe)]:
        spec = CONFIG["models"][name]
        path = folder / spec["url"].split("/")[-1]
        if args.download and not path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            fetch_weights(path, spec)
        if not path.is_file() or sha256(path) != spec["sha256"]:
            raise ValueError(f"Missing or mismatched {path}. Check config/experiment.json.")
        print(name, "weight checksum OK")
    code = args.eupe / "EUPE"
    spec = CONFIG["models"]["eupe_vitt16"]
    if args.download and not code.exists():
        official_code(args.eupe, spec)
    if not (code / ".git").exists():
        raise ValueError(f"Missing EUPE checkout at {code}")
    revision = subprocess.check_output(["git", "-C", str(code), "rev-parse", "HEAD"], text=True).strip()
    if revision != spec["code_revision"]:
        raise ValueError(f"Expected EUPE revision {spec['code_revision']}")
    print("EUPE revision OK:", revision)


if __name__ == "__main__":
    main()
