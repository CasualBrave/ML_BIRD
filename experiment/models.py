"""Load the two official frozen encoders at their recorded revisions."""
import subprocess
import tempfile
from pathlib import Path

import requests
import torch
from filelock import FileLock
from torch import nn
from torchvision.models import resnet50

from settings import CONFIG, sha256


def fetch_weights(path, spec):
    if path.exists() and sha256(path) == spec["sha256"]:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as target:
        temporary = Path(target.name)
    try:
        with requests.get(spec["url"], stream=True, timeout=(20, 120)) as reply, temporary.open("wb") as out:
            reply.raise_for_status()
            for chunk in reply.iter_content(1024 * 1024):
                out.write(chunk)
        if sha256(temporary) != spec["sha256"]:
            raise ValueError(f"Unexpected weight checksum for {path.name}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def official_code(cache, spec):
    repo = cache / "EUPE"
    if not repo.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            checkout = Path(tmp) / "EUPE"
            subprocess.run(["git", "clone", "--quiet", "--no-checkout", spec["code_url"], str(checkout)], check=True)
            subprocess.run(["git", "-C", str(checkout), "checkout", "--quiet", "--detach", spec["code_revision"]], check=True)
            checkout.rename(repo)
    revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if revision != spec["code_revision"]:
        raise ValueError(f"The EUPE checkout at {repo} has revision {revision}; expected {spec['code_revision']}")
    return repo


def get_backbone(name, cache):
    spec = CONFIG["models"][name]
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / spec["url"].rsplit("/", 1)[-1]
    with FileLock(str(cache / ".model-download.lock")):
        fetch_weights(path, spec)
        if name == "eupe_vitt16":
            repo = official_code(cache, spec)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if name == "resnet50":
        model = resnet50(weights=None)
        model.load_state_dict(state)
        model.fc = nn.Identity()
    else:
        model = torch.hub.load(str(repo), "eupe_vitt16", source="local", pretrained=False)
        model.load_state_dict({key: value for key, value in state.items() if not key.startswith("projectors.")})
    return model.eval().requires_grad_(False)
