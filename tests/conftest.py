from pathlib import Path

import pytest

from altair_post.config import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config(tmp_path):
    """The real config.yaml, with every data and output folder in a temp directory."""
    config = load_config(ROOT / "config.yaml")
    config["paths"] = {name: tmp_path / name for name in config["paths"]}
    config["paths"]["runs"].mkdir()
    return config
