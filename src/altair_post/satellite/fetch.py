"""Search Microsoft Planetary Computer and cache the study-area pixels.

Each scene is saved once as a small GeoTIFF of the original digital numbers
(no scaling), cut to the study area. The list of scenes found is saved too, so
a rebuild uses the same scenes without searching again.
"""

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from .grid import lonlat_bbox, make_grid

SENSORS = ["sentinel2", "landsat", "worldcover"]


def cache_folder(config):
    return config["paths"]["satellite_cache"] / config["aoi"]["name"]


def scene_path(scene, config):
    return cache_folder(config) / scene["sensor"] / f"{scene['id']}.tif"


def band_assets(sensor, item_assets, config):
    """Map our band names to the asset keys that this item really has."""
    settings = config["satellite"][sensor]
    if sensor == "worldcover":
        wanted = {"map": settings["asset"]}
    else:
        wanted = dict(settings["bands"])
    thermal = next((k for k in settings.get("thermal_bands", []) if k in item_assets), None)
    if thermal:
        wanted["thermal"] = thermal
    missing = [k for k in wanted.values() if k not in item_assets]
    if missing:
        raise ValueError(f"{sensor}: item has no asset(s) {missing}; "
                         f"it has {sorted(item_assets)}")
    return wanted


def scene_record(sensor, item, config):
    p = item.properties
    when = item.datetime or datetime.fromisoformat(p["start_datetime"].replace("Z", "+00:00"))
    assets = band_assets(sensor, item.assets, config)
    return {
        "sensor": sensor,
        "id": item.id,
        "datetime": when.isoformat(),
        "platform": p.get("platform"),
        "tile_cloud_pct": p.get("eo:cloud_cover"),
        "baseline": p.get("s2:processing_baseline"),
        "bands": {name: item.assets[key].href for name, key in assets.items()},
    }


def remove_duplicates(scenes):
    """Keep one copy of each overpass: the newest processing."""
    best = {}
    for scene in scenes:
        key = (scene["sensor"], scene["platform"], scene["datetime"][:16])
        if scene["sensor"] == "worldcover":
            key = scene["id"]
        rank = (float(scene["baseline"] or 0), scene["id"])
        if key not in best or rank > best[key][0]:
            best[key] = (rank, scene)
    return sorted((s for _, s in best.values()), key=lambda s: (s["datetime"], s["id"]))


def search_sensor(catalog, sensor, config):
    settings = config["satellite"]
    query = {"collections": [settings[sensor]["collection"]], "bbox": lonlat_bbox(config)}
    if sensor != "worldcover":
        query["datetime"] = f"{settings['start_date']}/{settings['end_date']}"
        query["query"] = {"eo:cloud_cover": {"lte": settings["search_tile_cloud_pct"]}}
    items = list(catalog.search(**query).items())
    if sensor != "worldcover":
        items = [i for i in items if i.datetime.month in settings["months"]]
    if not items:
        raise ValueError(f"{sensor}: the search found no scenes")
    print(f"{sensor}: assets of {items[0].id}: {', '.join(sorted(items[0].assets))}")
    return remove_duplicates([scene_record(sensor, i, config) for i in items])


def search_all(config, refresh=False):
    """Scene list from the cache, or from the catalogue the first time."""
    path = cache_folder(config) / "search.json"
    settings = config["satellite"]
    request = {"bbox": lonlat_bbox(config),
               **{k: settings[k] for k in ["stac_url", "months", "start_date",
                                           "end_date", "search_tile_cloud_pct"]}}
    if path.exists() and not refresh:
        saved = json.loads(path.read_text())
        if saved["request"] == request:
            return saved["scenes"]
        print("search settings changed: searching again")
    import pystac_client  # only needed when really searching

    catalog = pystac_client.Client.open(settings["stac_url"])
    scenes = [s for sensor in SENSORS for s in search_sensor(catalog, sensor, config)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "searched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request": request, "scenes": scenes}, indent=1))
    return scenes


def read_window(href, grid):
    """Read one band onto our grid. Nearest neighbour keeps original values."""
    with rasterio.open(href) as source:
        with WarpedVRT(source, crs=grid.crs, transform=grid.transform,
                       width=grid.width, height=grid.height,
                       resampling=Resampling.nearest, src_nodata=0, nodata=0) as vrt:
            return vrt.read(1)


def save_scene(path, bands, grid, tags):
    names = list(bands)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")  # so a broken download is never reused
    with rasterio.open(temporary, "w", driver="GTiff", dtype="uint16", count=len(names),
                       width=grid.width, height=grid.height, crs=grid.crs,
                       transform=grid.transform, nodata=0, compress="deflate",
                       predictor=2) as out:
        for index, name in enumerate(names, 1):
            out.write(bands[name].astype(np.uint16), index)
            out.set_band_description(index, name)
        out.update_tags(**tags)
    os.replace(temporary, path)


def download_scene(scene, config, sign, attempts=3):
    path = scene_path(scene, config)
    if path.exists():
        return False
    grid = make_grid(config, "sentinel2" if scene["sensor"] == "worldcover" else scene["sensor"])
    for attempt in range(attempts):
        try:
            bands = {name: read_window(sign(href), grid)
                     for name, href in scene["bands"].items()}
            break
        except rasterio.errors.RasterioError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    save_scene(path, bands, grid, {"scene_id": scene["id"], "datetime": scene["datetime"]})
    return True


def download_all(scenes, config):
    """Download what is not cached yet. Returns {scene id: error message}."""
    todo = [s for s in scenes if not scene_path(s, config).exists()]
    failures = {}
    if not todo:
        return failures
    import planetary_computer

    print(f"downloading {len(todo)} of {len(scenes)} scenes")
    environment = rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                               GDAL_HTTP_MAX_RETRY=4, GDAL_HTTP_RETRY_DELAY=2,
                               GDAL_HTTP_TIMEOUT=60)

    def job(scene):
        with environment:
            download_scene(scene, config, planetary_computer.sign)

    with ThreadPoolExecutor(config["satellite"]["download_workers"]) as pool:
        futures = {pool.submit(job, s): s for s in todo}
        for number, future in enumerate(as_completed(futures), 1):
            error = future.exception()
            if error:
                failures[futures[future]["id"]] = f"{type(error).__name__}: {error}"[:200]
            if number % 50 == 0 or number == len(todo):
                print(f"  {number}/{len(todo)} done, {len(failures)} failed", flush=True)
    return failures
