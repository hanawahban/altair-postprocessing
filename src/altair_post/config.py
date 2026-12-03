"""Load config.yaml and turn its relative paths into full paths."""

from pathlib import Path

import yaml


def load_config(path="config.yaml"):
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    with open(path) as f:
        config = yaml.safe_load(f)
    config["_file"] = path
    config["_root"] = path.parent
    config["paths"] = {k: path.parent / v for k, v in config["paths"].items()}
    return config
