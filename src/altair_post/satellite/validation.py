"""Points for humans to label, and the accuracy computed from their labels.

The label files live in data/labels/ and are never overwritten. The map class
of each point is kept in a separate file so that labellers are not influenced.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rasterio.warp import transform as warp_points

from .classify import CLASSES, scores

LABEL_NAMES = {name: value for value, name in CLASSES.items()}


def point_files(config, name):
    labels = config["paths"]["labels"]
    return labels / f"points_{name}.csv", labels / f"points_{name}_strata.csv"


def make_points(class_map, grid, config, name):
    """Stratified random points over the map classes (created once)."""
    points_path, strata_path = point_files(config, name)
    if points_path.exists():
        return points_path
    settings = config["analysis"]["validation"]
    rng = np.random.default_rng(settings["seed"])
    present = [c for c in CLASSES if (class_map == c).any()]
    weights = {c: (class_map == c).sum() / np.isin(class_map, present).sum() for c in present}
    spare = max(settings["points_per_epoch"] - settings["min_per_class"] * len(present), 0)
    rows = []
    for value in present:
        pool = np.flatnonzero(class_map.ravel() == value)
        size = min(len(pool), settings["min_per_class"] + round(spare * weights[value]))
        for index in rng.choice(pool, size, replace=False):
            row, column = np.unravel_index(index, class_map.shape)
            rows.append({"row": row, "column": column, "stratum": value,
                         "stratum_weight": weights[value]})
    table = pd.DataFrame(rows).sample(frac=1, random_state=settings["seed"]).reset_index(drop=True)
    table["id"] = [f"P{i + 1:03d}" for i in range(len(table))]
    table["x"] = grid.left + (table["column"] + 0.5) * grid.resolution
    table["y"] = grid.top - (table["row"] + 0.5) * grid.resolution
    lon, lat = warp_points(grid.crs, "EPSG:4326", list(table["x"]), list(table["y"]))
    table["lat"], table["lon"] = np.round(lat, 6), np.round(lon, 6)
    points_path.parent.mkdir(parents=True, exist_ok=True)
    sheet = table[["id", "x", "y", "lat", "lon"]].assign(label="", labeller="", note="")
    sheet.to_csv(points_path, index=False)
    table[["id", "stratum", "stratum_weight"]].to_csv(strata_path, index=False)
    return points_path


def chip_pages(composite, grid, config, name, title, recorder, per_page=25):
    """Pictures around each point, from the epoch's median image."""
    points = pd.read_csv(point_files(config, name)[0])
    image = np.nan_to_num(np.clip(np.dstack([composite[2], composite[1], composite[0]])
                                  / config["satellite"]["quicklook_max_reflectance"], 0, 1))
    half = round(config["analysis"]["validation"]["chip_half_size_m"] / grid.resolution)
    padded = np.pad(image, ((half, half), (half, half), (0, 0)), constant_values=1)
    for page, start in enumerate(range(0, len(points), per_page), 1):
        fig, axes = plt.subplots(5, 5, figsize=(11, 11.5))
        for ax in axes.flat:
            ax.axis("off")
        for ax, point in zip(axes.flat, points.iloc[start:start + per_page].itertuples()):
            column = int((point.x - grid.left) // grid.resolution)
            row = int((grid.top - point.y) // grid.resolution)
            ax.imshow(padded[row:row + 2 * half + 1, column:column + 2 * half + 1],
                      interpolation="nearest")
            ax.add_patch(plt.Rectangle((half - 0.5, half - 0.5), 1, 1, fill=False,
                                       edgecolor="#cc79a7", linewidth=1.5))
            ax.set_title(point.id, fontsize=9)
        fig.suptitle(f"{title}: label the pixel in the pink box "
                     f"(chip {2 * half * grid.resolution:.0f} m wide, north up)", fontsize=11)
        fig.tight_layout()
        recorder.figure(fig, "figures", "satellite", "labelling", f"{name}_{page:02d}.png", dpi=100)


def accuracy(class_map, grid, config, name):
    """Accuracy of a map against human labels; None if nobody has labelled yet."""
    points_path, strata_path = point_files(config, name)
    if not points_path.exists():
        return None
    points = pd.read_csv(points_path, dtype={"label": str})
    points["label"] = points["label"].fillna("").str.strip().str.lower()
    points = points[points["label"] != ""]
    unknown = set(points["label"]) - set(LABEL_NAMES) - {"unsure"}
    if unknown:
        raise ValueError(f"{points_path.name}: unknown labels {sorted(unknown)}; "
                         f"use {sorted(LABEL_NAMES)} or unsure")
    points = points[points["label"] != "unsure"].merge(pd.read_csv(strata_path), on="id")
    if points.empty:
        return None
    column = ((points["x"] - grid.left) // grid.resolution).astype(int)
    row = ((grid.top - points["y"]) // grid.resolution).astype(int)
    predicted = class_map[row, column]
    truth = points["label"].map(LABEL_NAMES).to_numpy()
    result = scores(truth, predicted)
    # weight each stratum by its share of the map (points were not drawn evenly)
    correct = pd.Series(truth == predicted, index=points.index)
    by_stratum = correct.groupby(points["stratum"]).mean()
    share = points.groupby("stratum")["stratum_weight"].first()
    result["area_weighted_overall"] = float((by_stratum * share).sum() / share.sum())
    result["points"] = len(points)
    return result
