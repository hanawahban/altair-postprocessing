"""The only dashboard code that reads files. It reads outputs/dashboard/ only."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from altair_post import contracts  # noqa: E402  (the one shared pipeline file)


class DataProblem(Exception):
    """A file exists but cannot be used. The message names the file."""


def folder():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--data", default=str(HERE.parent / "outputs" / "dashboard"))
    return Path(parser.parse_known_args(sys.argv[1:])[0].data).resolve()


@st.cache_data
def _load(path, built_at):
    """built_at is part of the cache key, so a rebuild shows up on refresh."""
    path = Path(path)
    try:
        if path.suffix == ".csv":
            return pd.read_csv(path)
        if path.suffix in (".json", ".geojson"):
            return json.loads(path.read_text())
        return np.asarray(Image.open(path))
    except (ValueError, OSError) as error:
        raise DataProblem(f"{path.name} cannot be read: {error}") from error


def manifest():
    """None if the pipeline has not been run."""
    path = folder() / "manifest.json"
    if not path.exists():
        return None
    try:
        found = json.loads(path.read_text())
    except ValueError as error:
        raise DataProblem(f"manifest.json cannot be read: {error}") from error
    missing = [k for k in contracts.JSON_KEYS["manifest.json"] if k not in found]
    if missing:
        raise DataProblem(f"manifest.json is missing: {', '.join(missing)}")
    if found["schema_version"] != contracts.SCHEMA_VERSION:
        raise DataProblem(f"manifest.json has schema version {found['schema_version']}, but this "
                          f"dashboard reads {contracts.SCHEMA_VERSION}. Rebuild with the pipeline.")
    return found


def get(name):
    """A listed file's content, or None if the pipeline did not produce it."""
    found = manifest()
    path = folder() / name
    if not found or name not in found["files"] or not path.exists():
        return None
    value = _load(str(path), found["built_at"])
    if name in contracts.CSV_COLUMNS:
        missing = [c for c in contracts.CSV_COLUMNS[name] if c not in value.columns]
        if missing:
            raise DataProblem(f"{name} is missing the column(s): {', '.join(missing)}")
    keys = contracts.JSON_KEYS.get(name)
    if keys:
        missing = [k for k in keys if k not in value]
        if missing:
            raise DataProblem(f"{name} is missing: {', '.join(missing)}")
    for list_name, wanted in [("images.json", contracts.IMAGE_KEYS),
                              ("maps/index.json", contracts.MAP_KEYS)]:
        if name == list_name:
            for entry in value:
                missing = [k for k in wanted if k not in entry]
                if missing:
                    raise DataProblem(f"{name} is missing: {', '.join(missing)}")
    return value


def map_entry(aoi, epoch, kind):
    for entry in get("maps/index.json") or []:
        if (entry["aoi"], entry["epoch"], entry["kind"]) == (aoi, epoch, kind):
            image = get(entry["file"])
            return None if image is None else (entry, image)
    return None


def telemetry():
    frame = get("telemetry.csv")
    if frame is None:
        return None
    frame = frame.copy()
    # local clock time as written by the pipeline, without its zone suffix
    zoneless = frame["time_local"].astype("string").str.replace(r"([+-]\d\d:\d\d|Z)$", "", regex=True)
    frame["clock"] = pd.to_datetime(zoneless, format="ISO8601", errors="coerce")
    return frame
