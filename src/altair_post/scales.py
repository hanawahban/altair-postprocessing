"""CanSat against satellite (hypothesis H2): what is lost as pixels get bigger."""

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject

from .contracts import CLASS_COLOURS, CLASS_IDS
from .georef import georeference, save_geotiff
from .outputs import Recorder
from .satellite.grid import make_grid

NAMES = {v: k for k, v in CLASS_IDS.items()}


def ground_classes(classes, geo, work_scale):
    """Warp a class map (made on a reduced copy of the photo) onto the ground grid."""
    to_full = np.diag([work_scale, work_scale, 1.0])
    rows, columns = geo["covered"].shape
    out = cv2.warpPerspective(classes, geo["warp"] @ to_full, (columns, rows),
                              flags=cv2.INTER_NEAREST)
    out[~geo["covered"]] = 0
    return out


def fractions(classes, source_transform, crs, resolution, bounds):
    """Class fractions in each cell of a grid aligned to multiples of its resolution.

    bounds: (left, bottom, right, top). Returns (fractions per class, coverage, transform).
    """
    left, bottom, right, top = bounds
    columns, rows = int(round((right - left) / resolution)), int(round((top - bottom) / resolution))
    transform = from_origin(left, top, resolution, resolution)
    layers = []
    for value in [*CLASS_IDS.values(), None]:
        source = ((classes > 0) if value is None else (classes == value)).astype(np.float32)
        out = np.zeros((rows, columns), np.float32)
        reproject(source, out, src_transform=source_transform, src_crs=crs,
                  dst_transform=transform, dst_crs=crs, resampling=Resampling.average)
        layers.append(out)
    coverage = layers.pop()
    stack = np.stack(layers)
    return stack / np.maximum(coverage, 1e-6), coverage, transform


def aligned_bounds(footprint, step):
    left, bottom = np.floor(footprint.min(axis=0) / step) * step
    right, top = np.ceil(footprint.max(axis=0) / step) * step
    return left, bottom, right, top


def compare(classes, geo, config, satellite_map, grid):
    """Fractions at every resolution and the comparison with one satellite map."""
    settings = config["scales"]
    bounds = aligned_bounds(geo["footprint"], max(settings["resolutions_m"]))
    rows, levels = [], {}
    for resolution in settings["resolutions_m"]:
        stack, coverage, transform = fractions(classes, geo["transform"], config["crs"],
                                               resolution, bounds)
        covered = coverage >= settings["min_coverage"]
        levels[resolution] = (stack, covered, transform)
        # area share of each class, and the share it keeps as the majority class
        weight = coverage[None] * stack
        total = coverage.sum()
        majority = np.where(covered, stack.argmax(axis=0) + 1, 0)
        for i, name in enumerate(CLASS_IDS):
            rows.append({"resolution_m": resolution, "source": "cansat", "class": name,
                         "fraction": float(weight[i].sum() / total) if total else np.nan,
                         "majority_fraction": float((majority == i + 1).sum() / covered.sum())
                         if covered.any() else np.nan})
    pixels = []
    if satellite_map is not None and 10 in levels:
        stack, covered, transform = levels[10]
        for r, c in zip(*np.nonzero(covered)):
            x, y = transform @ (c + 0.5, r + 0.5)
            column = int((x - grid.left) // grid.resolution)
            row = int((grid.top - y) // grid.resolution)
            if not (0 <= row < grid.height and 0 <= column < grid.width) or not satellite_map[row, column]:
                continue
            share = stack[:, r, c]
            pixels.append({"x": x, "y": y, "purity": float(share.max()),
                           "cansat_class": NAMES[int(share.argmax()) + 1],
                           "satellite_class": NAMES[int(satellite_map[row, column])],
                           **{f"fraction_{n}": float(share[i]) for i, n in enumerate(CLASS_IDS)}})
    return pd.DataFrame(rows), pd.DataFrame(pixels), levels, bounds


def satellite_maps(config):
    """Recent class maps written by the change stage: {source: (classes, grid)}."""
    found = {}
    for source, sensor, name in [("sentinel2", "sentinel2", "classes_recent_sentinel2.npz"),
                                 ("landsat", "landsat", "classes_forest_after.npz")]:
        path = config["paths"]["maps"] / name
        if path.exists():
            found[source] = (np.load(path)["classes"], make_grid(config, sensor), path)
    return found


def crop(classes, grid, bounds):
    left, bottom, right, top = bounds
    c0, c1 = int((left - grid.left) // grid.resolution), int(np.ceil((right - grid.left) / grid.resolution))
    r0, r1 = int((grid.top - top) // grid.resolution), int(np.ceil((grid.top - bottom) / grid.resolution))
    if c1 <= 0 or r1 <= 0 or c0 >= grid.width or r0 >= grid.height:
        return None
    c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, grid.width), min(r1, grid.height)
    extent = (grid.left + c0 * grid.resolution, grid.left + c1 * grid.resolution,
              grid.top - r1 * grid.resolution, grid.top - r0 * grid.resolution)
    return classes[r0:r1, c0:c1], extent


def headline(file, geo, classes, maps, bounds, method):
    colours = ListedColormap(["white", *[CLASS_COLOURS[n] for n in CLASS_IDS]])
    rows, columns = classes.shape
    left, top = geo["transform"] @ (0, 0)
    right, bottom = geo["transform"] @ (columns, rows)
    photo = np.dstack([geo["image"][:, :, ::-1], geo["covered"] * 255]).astype(np.uint8)
    panels = [("CanSat image", photo, (left, right, bottom, top)),
              (f"CanSat classes, {geo['pixel_m']:.2f} m\n({method})", classes, (left, right, bottom, top))]
    for source, label in [("sentinel2", "Sentinel-2, 10 m"), ("landsat", "Landsat, 30 m")]:
        part = crop(*maps[source][:2], bounds) if source in maps else None
        panels.append((label, *(part or (None, None))))
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.8))
    for ax, (title, data, extent) in zip(axes, panels):
        ax.set_title(title, fontsize=9)
        if data is None:
            ax.text(0.5, 0.5, "not available", transform=ax.transAxes, ha="center")
            ax.axis("off")
            continue
        if data.ndim == 3:
            ax.imshow(data, extent=extent)
        else:
            ax.imshow(data, extent=extent, cmap=colours, vmin=0, vmax=5, interpolation="nearest")
        ax.set_xlim(bounds[0], bounds[2])
        ax.set_ylim(bounds[1], bounds[3])
        length = max(round((bounds[2] - bounds[0]) / 4, -1), 10)
        ax.plot([bounds[0] + 3, bounds[0] + 3 + length], [bounds[1] + 3] * 2, color="black", linewidth=3)
        ax.set_xlabel(f"scale bar {length:.0f} m", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=CLASS_COLOURS[n], label=n)
                        for n in CLASS_IDS], loc="lower center", ncol=5, frameon=False, fontsize=8)
    fig.suptitle(f"The same patch at different scales ({file}). The CanSat shows present-day "
                 "detail only.", fontsize=11)
    return fig


def run_scales(images_result, surfaces_result, info, config):
    result = {"patches": [], "footprints": [], "reason": None, "georef": {}}
    index = images_result["index"]
    kept = [p for p, k in zip(images_result["paths"], index["kept"]) if k]
    georeferenced = []
    for path in kept:
        geo = georeference(path, config, info["run_id"])
        if geo:
            georeferenced.append((path, geo))
    if not georeferenced:
        result["reason"] = ("no kept image has control points" if kept else "no usable drop images")
        return result, []
    maps = satellite_maps(config)
    recorder = Recorder(config, [*info["inputs"], *(p for p, _ in georeferenced),
                                 *(m[2] for m in maps.values()),
                                 config["paths"]["labels"] / config["georef"]["gcp_file"]],
                        {"scales": config["scales"], "georef": config["georef"]})
    run = info["run_id"]
    for path, geo in georeferenced:
        result["georef"][path.name] = geo["rmse_m"]
        result["footprints"].append({"file": path.name, "xy": geo["footprint"]})
        tif = recorder.path("maps", run, f"{path.stem}.tif")
        save_geotiff(geo, tif, config["crs"])
        recorder.done(tif)
        work = surfaces_result["maps"][path.name]
        scale = work.shape[1] / geo_source_width(path)
        classes = ground_classes(work, geo, scale)
        sentinel = maps.get("sentinel2")
        table, pixels, levels, bounds = compare(classes, geo, config,
                                                sentinel[0] if sentinel else None,
                                                sentinel[1] if sentinel else None)
        recorder.table(table, "tables", run, f"scales_{path.stem}.csv")
        if len(pixels):
            recorder.table(pixels, "tables", run, f"pixels_{path.stem}.csv")
            fig, ax = plt.subplots(figsize=(5, 3.5))
            ax.hist(pixels["purity"], bins=np.linspace(0, 1, 11), color="#0072b2")
            ax.set_xlabel("share of the largest class inside a 10 m pixel")
            ax.set_ylabel("Sentinel-2 pixels")
            ax.set_title(f"Purity, {path.name} ({len(pixels)} pixels)", fontsize=9)
            recorder.figure(fig, "figures", run, f"purity_{path.stem}.png")
        recorder.figure(headline(path.name, geo, classes, maps, bounds, surfaces_result["method"]),
                        "figures", run, f"scales_{path.stem}.png")
        result["patches"].append({
            "id": path.stem, "file": path.name, "table": table, "pixels": pixels,
            "classes": classes, "pixel_m": geo["pixel_m"], "levels": levels, "bounds": bounds,
            "satellite": {s: crop(m[0], m[1], bounds) for s, m in maps.items()},
            "agreement": float((pixels["cansat_class"] == pixels["satellite_class"]).mean())
            if len(pixels) else None})
    if not any(len(p["pixels"]) for p in result["patches"]):
        result["reason"] = ("no georeferenced footprint overlaps the satellite maps: compare "
                            "surface types side by side instead")
    return result, recorder.written


def geo_source_width(path):
    return cv2.imread(str(path)).shape[1]
