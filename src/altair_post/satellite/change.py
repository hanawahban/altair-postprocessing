"""Yearly series, epochs, change between epochs and its uncertainty."""

import numpy as np
import pandas as pd
from rasterio.enums import Resampling
from rasterio.warp import reproject
from scipy import ndimage

from .classify import (BARE, BUILT, CLASS_KEYS, CLASSES, classify_forest, classify_rules,
                       worldcover_labels)
from .grid import make_grid
from .preprocess import read_dn

METHODS = ("rules", "forest")


def classify(method, composite, water, model, settings):
    if method == "rules":
        return classify_rules(composite, water, settings)
    return classify_forest(model, composite, water)


def percent(class_map, values):
    seen = class_map > 0
    return 100 * np.isin(class_map, values).sum() / seen.sum() if seen.any() else np.nan


def yearly_series(archive, model, years):
    """Landsat, one row per year that has at least one accepted scene."""
    settings = archive.config["analysis"]
    rows = []
    for year in years:
        stack = archive.stack("landsat", (year, year))
        if stack is None:
            rows.append({"year": year, "scenes": 0})
            continue
        water = stack.water_map(settings["water_occurrence"])
        composite = stack.composite()
        row = {"year": year, "scenes": len(stack.ids),
               "observed_pct": 100 * np.isfinite(water).mean(),
               "water_pct": 100 * np.nanmean(water)}
        for method in METHODS:
            row[f"built_bare_pct_{method}"] = percent(
                classify(method, composite, water, model, settings), [BUILT, BARE])
        rows.append(row)
    return pd.DataFrame(rows)


def yearly_classes(archive, model, years):
    """Area of every class in every year (primary method), with a 95% interval."""
    settings = archive.config["analysis"]
    method, aoi = settings["primary_method"], "study"
    rng = np.random.default_rng(settings["validation"]["seed"])
    rows = []
    for year in years:
        stack = archive.stack("landsat", (year, year))
        if stack is None:
            continue

        def measure(pick=None):
            water = stack.water_map(settings["water_occurrence"], pick)
            class_map = classify(method, stack.composite(pick), water, model, settings)
            return areas(class_map, class_map > 0, 30)

        found = measure()
        total = sum(found.values())
        low = high = None
        if len(stack.ids) >= settings["min_scenes_per_year"]:
            draws = np.array([list(measure(rng.integers(0, len(stack.ids), len(stack.ids))).values())
                              for _ in range(settings["yearly_bootstrap_samples"])])
            low, high = np.percentile(draws, [2.5, 97.5], axis=0)
        for i, (name, value) in enumerate(found.items()):
            rows.append({"aoi": aoi, "year": year, "sensor": "Landsat",
                         "months": " ".join(map(str, archive.config["satellite"]["months"])),
                         "class": CLASS_KEYS[name], "area_ha": value,
                         "fraction": value / total if total else np.nan,
                         "ci_low": np.nan if low is None else low[i],
                         "ci_high": np.nan if high is None else high[i],
                         "n_scenes": len(stack.ids)})
    return pd.DataFrame(rows)


def propose_epochs(series, settings):
    """Find when water first fell clearly below its early level, and stayed there."""
    solid = series[series["scenes"] >= settings["min_scenes_per_year"]].reset_index(drop=True)
    if len(solid) < 2:
        raise ValueError("too few years with enough scenes to propose epochs")
    baseline = solid["water_pct"].head(settings["baseline_years"]).median()
    low = solid["water_pct"] < baseline - settings["onset_drop_pct"]
    stays = low[::-1].cummin()[::-1]
    known = series[series["scenes"] > 0]
    length = settings["epoch_length_years"]
    last = int(known["year"].max())
    if stays.any():
        onset = int(solid.loc[stays.idxmax(), "year"])
        end = int(solid.loc[solid["year"] < onset, "year"].max())
    else:
        onset, end = None, int(known["year"].min()) + length - 1
    return {"before": [end - length + 1, end], "after": [last - length + 1, last],
            "baseline_water_pct": float(baseline), "first_changed_year": onset}


def chosen_epochs(series, settings):
    proposal = propose_epochs(series, settings)
    epochs = {"before": settings["before_epoch"] or proposal["before"],
              "after": settings["after_epoch"] or proposal["after"]}
    approved = bool(settings["epochs_approved"] and settings["before_epoch"]
                    and settings["after_epoch"])
    return epochs, proposal, approved


def areas(class_map, common, resolution):
    hectares = resolution ** 2 / 10000
    return {name: float(((class_map == value) & common).sum() * hectares)
            for value, name in CLASSES.items()}


def change_matrix(before, after, resolution):
    """Hectares from each class (rows) to each class (columns)."""
    hectares = resolution ** 2 / 10000
    rows = []
    for a, first in CLASSES.items():
        for b, second in CLASSES.items():
            rows.append({"from_class": first, "to_class": second,
                         "area_ha": float(((before == a) & (after == b)).sum() * hectares)})
    return pd.DataFrame(rows)


def boundary_error_ha(class_map, value, common, resolution):
    """Half of the pixels on a class edge could belong to either side."""
    inside = class_map == value
    edge = (ndimage.binary_dilation(inside) ^ ndimage.binary_erosion(inside, border_value=1))
    return float(0.5 * (edge & common).sum() * resolution ** 2 / 10000)


def groups(matrix_areas):
    return {"water": matrix_areas["water"],
            "built-up + bare/reclaimed": matrix_areas["built-up"] + matrix_areas["bare/reclaimed"]}


def bootstrap(stacks, model, method, common, settings, resolution):
    """95% interval of the change, from resampling which scenes make each epoch.

    This covers tide, haze and scene choice. It does not cover classifier bias.
    """
    rng = np.random.default_rng(settings["validation"]["seed"])
    names = [*CLASSES.values(), "built-up + bare/reclaimed"]
    draws, matrices = [], []
    for _ in range(settings["bootstrap_samples"]):
        totals, maps = {}, {}
        for key, stack in stacks.items():
            pick = rng.integers(0, len(stack.ids), len(stack.ids))
            water = stack.water_map(settings["water_occurrence"], pick)
            class_map = classify(method, stack.composite(pick), water, model, settings)
            values = areas(class_map, common, resolution)
            totals[key] = {**values, **groups(values)}
            maps[key] = np.where(common, class_map, 0)
        matrices.append(change_matrix(maps["before"], maps["after"], resolution)["area_ha"])
        draws.append([totals["after"][n] - totals["before"][n] for n in names])
    low, high = np.percentile(np.array(draws), [2.5, 97.5], axis=0)
    cells = np.percentile(np.array(matrices), [2.5, 97.5], axis=0)
    return {n: (float(a), float(b)) for n, a, b in zip(names, low, high)}, cells


def to_grid(values, source, target, resampling):
    out = np.zeros((target.height, target.width), values.dtype)
    reproject(values, out, src_transform=source.transform, src_crs=source.crs,
              dst_transform=target.transform, dst_crs=target.crs, resampling=resampling)
    return out


def sensor_agreement(archive, model, years):
    """The forest was trained on Sentinel-2: does it give the same on Landsat?"""
    settings = archive.config["analysis"]
    maps = {}
    for sensor in ("sentinel2", "landsat"):
        stack = archive.stack(sensor, years)
        if stack is None:
            return None
        water = stack.water_map(settings["water_occurrence"])
        maps[sensor] = classify_forest(model, stack.composite(), water)
    landsat = make_grid(archive.config, "landsat")
    coarse = to_grid(maps["sentinel2"], make_grid(archive.config, "sentinel2"), landsat,
                     Resampling.mode)
    both = (coarse > 0) & (maps["landsat"] > 0)
    rows = []
    for value, name in CLASSES.items():
        a, b = (coarse == value) & both, (maps["landsat"] == value) & both
        union = (a | b).sum()
        rows.append({"class": name, "sentinel2_ha": a.sum() * 0.09, "landsat_ha": b.sum() * 0.09,
                     "overlap_pct": 100 * (a & b).sum() / union if union else np.nan})
    return {"table": pd.DataFrame(rows),
            "agreement_pct": float(100 * (coarse[both] == maps["landsat"][both]).mean())}


def since_reference(archive, model, year):
    """WorldCover 2021 against current Sentinel-2. Method differences are mixed in."""
    stack = archive.stack("sentinel2", (year, year))
    training = str(archive.config["analysis"]["forest"]["training_year"])
    if stack is None or training not in archive.covers:
        return None
    settings = archive.config["analysis"]
    water = stack.water_map(settings["water_occurrence"])
    now = classify_forest(model, stack.composite(), water)
    then = worldcover_labels(read_dn(archive.covers[training])["map"])
    both = (then > 0) & (now > 0)
    first, second = areas(then, both, 10), areas(now, both, 10)
    return pd.DataFrame([{"class": n, f"worldcover_{training}_ha": first[n],
                          f"sentinel2_{year}_ha": second[n],
                          "difference_ha": second[n] - first[n]} for n in CLASSES.values()])


def surface_temperature(stack, before_water, after_water):
    """Landsat surface temperature (not air temperature) on the same dates."""
    places = {"older land": (before_water == 0) & (after_water == 0),
              "reclaimed land": (before_water == 1) & (after_water == 0),
              "water": (before_water == 1) & (after_water == 1)}
    rows = []
    for date, scene_id, temperature in zip(stack.dates, stack.ids, stack.temperature):
        row = {"date": date, "scene_id": scene_id}
        for name, mask in places.items():
            values = temperature[mask]
            values = values[np.isfinite(values)]
            enough = values.size > 0.5 * mask.sum() > 0
            row[f"{name} (°C)"] = float(np.median(values) - 273.15) if enough else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


