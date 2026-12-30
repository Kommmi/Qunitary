"""Load the shared parameter values from config/parameters.yaml."""
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def load_config(path=REPO / "config" / "parameters.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)
