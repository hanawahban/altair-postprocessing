"""Load many scenes of one sensor and combine them into epoch images."""

import json
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .classify import water_mask
from .fetch import cache_folder, scene_path
from .grid import make_grid
from .preprocess import REFLECTIVE, load_scene, sea_mask


@dataclass
class Stack:
    bands: np.ndarray        # (scenes, 6, rows, columns), NaN where masked
    water: np.ndarray        # (scenes, rows, columns): 1 water, 0 land, NaN masked
    temperature: np.ndarray  # (scenes, rows, columns) kelvin, NaN if none
    dates: list
    ids: list

    def occurrence(self, pick=None):
        """Share of observations that were water; NaN where never observed."""
        water = self.water if pick is None else self.water[pick]
        count = np.isfinite(water).sum(axis=0)
        return np.where(count > 0, np.nansum(water, axis=0) / np.maximum(count, 1), np.nan)

    def composite(self, pick=None):
        """Median reflectance per pixel and band."""
        bands = self.bands if pick is None else self.bands[pick]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # pixels never observed
            return np.nanmedian(bands, axis=0)

    def water_map(self, threshold, pick=None):
        occurrence = self.occurrence(pick)
        return np.where(np.isfinite(occurrence), (occurrence >= threshold) * 1.0, np.nan)


class Archive:
    """The screened scenes of one study area."""

    def __init__(self, config, log, scenes):
        self.config, self.log = config, log
        self.scenes = {s["id"]: s for s in scenes}
        covers = {s["datetime"][:4]: s for s in scenes if s["sensor"] == "worldcover"}
        self.covers = {year: scene_path(s, config) for year, s in covers.items()}
        year = config["satellite"]["sentinel2"]["sea_reference"]["worldcover_year"]
        self.sea = sea_mask(self.covers[year], config) if year in self.covers else None

    @classmethod
    def from_disk(cls, config):
        folder = cache_folder(config)
        log_path = config["paths"]["tables"] / "satellite" / "scene_log.csv"
        if not log_path.exists() or not (folder / "search.json").exists():
            raise FileNotFoundError("run 'python -m altair_post satellite' first")
        scenes = json.loads((folder / "search.json").read_text())["scenes"]
        return cls(config, pd.read_csv(log_path), scenes)

    def select(self, sensor, years):
        log = self.log
        year = log["date"].str[:4].astype(int)
        chosen = log[(log["sensor"] == sensor) & log["used"].astype(bool)
                     & year.between(years[0], years[1])]
        return list(chosen["scene_id"])

    def stack(self, sensor, years):
        ids = self.select(sensor, years)
        if not ids:
            return None
        grid = make_grid(self.config, sensor)
        shape = (grid.height, grid.width)
        bands = np.full((len(ids), len(REFLECTIVE), *shape), np.nan, np.float32)
        water = np.full((len(ids), *shape), np.nan, np.float32)
        temperature = np.full((len(ids), *shape), np.nan, np.float32)
        for i, scene_id in enumerate(ids):
            scene = self.scenes[scene_id]
            data = load_scene(scene_path(scene, self.config), scene, self.config, self.sea)
            valid = data.valid
            for j, name in enumerate(REFLECTIVE):
                bands[i, j] = np.where(valid, data.reflectance[name], np.nan)
            mask, _ = water_mask(data.reflectance["green"], data.reflectance["swir1"],
                                 valid, self.config["analysis"])
            water[i] = np.where(valid, mask, np.nan)
            if data.temperature_k is not None:
                temperature[i] = np.where(valid, data.temperature_k, np.nan)
        return Stack(bands, water, temperature,
                     [self.scenes[i]["datetime"][:10] for i in ids], ids)

    def paths(self, ids):
        return [scene_path(self.scenes[i], self.config) for i in ids]
