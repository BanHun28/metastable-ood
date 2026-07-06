"""Small shared helpers: seeding, config, io."""
from __future__ import annotations
import json
import random
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DATA = ROOT / "data"
CONFIGS = ROOT / "configs"


def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)


def load_config(name: str) -> dict:
    import yaml
    p = name if Path(name).exists() else CONFIGS / name
    with open(p) as f:
        return yaml.safe_load(f)


def save_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    return path
