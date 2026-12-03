"""Shorelines from a water map, and movement along transects."""

import numpy as np
from rasterio.warp import transform as warp_points
from skimage.measure import find_contours
from skimage.morphology import label


def remove_small(water, minimum):
    """Remove tiny water bodies and tiny islands."""
    out = water.astype(bool).copy()
    for value in (True, False):
        regions = label(out == value, connectivity=1)
        sizes = np.bincount(regions.ravel())
        small = (sizes < minimum)[regions] & (regions > 0)
        out[small] = not value
    return out


def shorelines(water, grid, settings):
    """List of lines, each an array of (x, y) in projected metres."""
    clean = remove_small(water == 1, settings["min_body_px"])
    values = np.where(np.isfinite(water), clean * 1.0, np.nan)
    lines = []
    for contour in find_contours(values, 0.5):
        contour = contour[np.isfinite(contour).all(axis=1)]
        if len(contour) < 2:
            continue
        x = grid.left + (contour[:, 1] + 0.5) * grid.resolution
        y = grid.top - (contour[:, 0] + 0.5) * grid.resolution
        line = np.column_stack([x, y])
        if np.hypot(*np.diff(line, axis=0).T).sum() >= settings["min_line_m"]:
            lines.append(line)
    return lines


def sample(water, grid, point):
    column = int((point[0] - grid.left) // grid.resolution)
    row = int((grid.top - point[1]) // grid.resolution)
    if 0 <= row < grid.height and 0 <= column < grid.width:
        return water[row, column]
    return np.nan


def transects(before, after, grid, settings):
    """Net shoreline movement every few metres along the earlier shoreline.

    Positive = land advanced into the sea; negative = land retreated.
    """
    spacing, limit = settings["transect_spacing_m"], settings["transect_max_m"]
    step = grid.resolution / 3
    clean_after = np.where(np.isfinite(after),
                           remove_small(after == 1, settings["min_body_px"]) * 1.0, np.nan)
    rows = []
    for line in shorelines(before, grid, settings):
        along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))])
        for distance in np.arange(spacing / 2, along[-1], spacing):
            at = lambda d: np.array([np.interp(d, along, line[:, 0]),
                                     np.interp(d, along, line[:, 1])])
            origin = at(distance)
            tangent = at(distance + spacing) - at(distance - spacing)
            if not np.hypot(*tangent):
                continue
            normal = np.array([-tangent[1], tangent[0]]) / np.hypot(*tangent)
            probe = 1.5 * grid.resolution
            plus, minus = (sample(before, grid, origin + s * probe * normal) for s in (1, -1))
            if {plus, minus} != {0.0, 1.0}:
                continue  # cannot tell which side is the sea
            seaward = normal if plus == 1 else -normal
            start = sample(clean_after, grid, origin + probe * seaward)
            if not np.isfinite(start):
                continue
            direction = 1 if start == 0 else -1       # land now: walk to sea; else inland
            wanted = 1.0 if direction == 1 else 0.0   # what ends the walk
            moved, note = limit, "reached search limit"
            for d in np.arange(0, limit, step):
                value = sample(clean_after, grid, origin + direction * d * seaward)
                if not np.isfinite(value):
                    moved, note = d, "left the observed area"
                    break
                if value == wanted and (direction == 1 or d > 0) and d > (probe if direction == 1 else 0):
                    moved, note = d, ""
                    break
            movement = direction * moved
            if not note and abs(movement) < grid.resolution:
                movement = 0.0  # below one pixel
            rows.append({"x": origin[0], "y": origin[1], "seaward_x": seaward[0],
                         "seaward_y": seaward[1], "movement_m": movement, "note": note})
    return rows


def to_lonlat(line, crs):
    lon, lat = warp_points(crs, "EPSG:4326", list(line[:, 0]), list(line[:, 1]))
    return [[round(a, 6), round(b, 6)] for a, b in zip(lon, lat)]
