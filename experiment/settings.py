"""Paths and versioned settings for the released experiment."""
import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FROZEN = REPO / "frozen"
default_data = Path("F:/data/ML_BIRD") if os.name == "nt" and Path("F:/data").is_dir() else Path.home() / "data/ML_BIRD"
OUT = Path(os.environ.get("ML_BIRD_DATA", default_data)).expanduser().resolve()
MODEL_CACHE = OUT / "models"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temp.write_bytes((json.dumps(value, ensure_ascii=False, indent=1) + "\n").encode())
    temp.replace(path)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


CONFIG = read_json(REPO / "config/experiment.json")
PROTOCOL = read_json(REPO / "config/protocol.json")
SEED = PROTOCOL["primary_seed"]
