"""The fixed pixel grids that every scene is read onto."""

import math
from dataclasses import dataclass

from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.warp import transform, transform_bounds


@dataclass(frozen=True)
class Grid:
    crs: str
    resolution: float
    left: float
    top: float
    width: int
    height: int

    @property
    def transform(self):
        return from_origin(self.left, self.top, self.resolution, self.resolution)

    @property
    def bounds(self):
        return (self.left, self.top - self.height * self.resolution,
                self.left + self.width * self.resolution, self.top)


def aoi_bounds(config):
    """Study area in projected metres, rounded outwards."""
    aoi, snap = config["aoi"], config["satellite"]["grid_snap_m"]
    xs, ys = transform("EPSG:4326", config["crs"], [aoi["lon"]], [aoi["lat"]])
    half = aoi["half_size_m"]
    return (math.floor((xs[0] - half) / snap) * snap,
            math.floor((ys[0] - half) / snap) * snap,
            math.ceil((xs[0] + half) / snap) * snap,
            math.ceil((ys[0] + half) / snap) * snap)


def make_grid(config, sensor):
    """sensor is 'sentinel2' or 'landsat'. WorldCover uses the Sentinel-2 grid."""
    settings = config["satellite"][sensor]
    res, offset = settings["resolution_m"], settings["grid_offset_m"]
    left, bottom, right, top = aoi_bounds(config)
    left = math.floor((left - offset) / res) * res + offset
    bottom = math.floor((bottom - offset) / res) * res + offset
    right = math.ceil((right - offset) / res) * res + offset
    top = math.ceil((top - offset) / res) * res + offset
    return Grid(CRS.from_string(config["crs"]).to_string(), res, left, top,
                round((right - left) / res), round((top - bottom) / res))


def box_slices(grid, box):
    """Array slices (rows, columns) of a square box given by lat, lon, half size."""
    xs, ys = transform("EPSG:4326", grid.crs, [box["lon"]], [box["lat"]])
    half = box["half_size_m"]
    column = lambda x: min(max(round((x - grid.left) / grid.resolution), 0), grid.width)
    row = lambda y: min(max(round((grid.top - y) / grid.resolution), 0), grid.height)
    return (slice(row(ys[0] + half), row(ys[0] - half)),
            slice(column(xs[0] - half), column(xs[0] + half)))


def lonlat_bbox(config):
    return list(transform_bounds(config["crs"], "EPSG:4326", *aoi_bounds(config)))
