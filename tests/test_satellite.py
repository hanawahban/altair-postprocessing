"""Satellite preprocessing, tested on SYNTHETIC arrays only. No network."""

import numpy as np
import pandas as pd
import pytest

from altair_post.satellite import report
from altair_post.satellite.fetch import (cache_folder, remove_duplicates, save_scene,
                                         scene_path)
from altair_post.satellite.grid import make_grid
from altair_post.satellite.preprocess import (landsat_reflectance, landsat_temperature,
                                              prepare, sentinel2_reflectance)

BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]


def test_sentinel2_offset_depends_on_baseline(config):
    settings = config["satellite"]["sentinel2"]
    dn = np.array([0, 1200], dtype=np.uint16)
    new = sentinel2_reflectance(dn, "05.10", settings)
    old = sentinel2_reflectance(dn, "02.12", settings)
    assert np.isnan(new[0]) and np.isnan(old[0])
    assert new[1] == pytest.approx(0.02) and old[1] == pytest.approx(0.12)
    assert sentinel2_reflectance(dn, "04.00", settings)[1] == pytest.approx(0.02)
    with pytest.raises(ValueError):
        sentinel2_reflectance(dn, None, settings)


def test_offset_check_catches_already_removed_offset():
    row = {"sensor": "sentinel2", "offset_dn": 1000, "water_swir_dn": 150}
    assert report.offset_status(row, 250).startswith("CHECK")
    assert report.offset_status({**row, "water_swir_dn": 1090}, 250) == "ok"
    old = {**row, "offset_dn": 0}
    assert report.offset_status(old, 250) == "ok"
    assert report.offset_status({**old, "water_swir_dn": 1150}, 250).startswith("CHECK")


def test_landsat_scaling_and_fill():
    dn = np.array([0, 10000], dtype=np.uint16)
    assert landsat_reflectance(dn)[1] == pytest.approx(0.075)
    assert landsat_temperature(dn)[1] == pytest.approx(183.1802)
    assert np.isnan(landsat_reflectance(dn)[0])


def test_landsat_qa_bits(config):
    dn = {b: np.full(4, 10000, np.uint16) for b in BANDS}
    # clear water, cloud (bit 3), shadow (bit 4), fill (bit 0)
    dn["qa"] = np.array([1 << 7, 1 << 3, 1 << 4, 1], np.uint16)
    data = prepare(dn, "landsat", None, config)
    assert data.valid.tolist() == [True, False, False, False]
    assert data.water_hint.tolist() == [True, False, False, False]


def test_sentinel2_scl_mask(config):
    dn = {b: np.full(4, 2000, np.uint16) for b in BANDS}
    dn["scl"] = np.array([6, 9, 3, 0], np.uint16)
    data = prepare(dn, "sentinel2", "05.10", config)
    assert data.valid.tolist() == [True, False, False, False]
    assert data.nodata.tolist() == [False, False, False, True]


def test_old_baseline_ignores_cloud_flags_on_land_only(config):
    dn = {b: np.full(4, 2000, np.uint16) for b in BANDS}
    dn["scl"] = np.array([9, 9, 3, 10], np.uint16)  # land, sea, land shadow, land cirrus
    sea = np.array([False, True, False, False])
    data = prepare(dn, "sentinel2", "02.12", config, sea)
    assert data.cloud.tolist() == [False, True, True, True]
    assert prepare(dn, "sentinel2", "05.10", config, sea).cloud.all()
    with pytest.raises(ValueError):
        prepare(dn, "sentinel2", "02.12", config)


def test_grids_align_with_sensor_pixels(config):
    s2, landsat = make_grid(config, "sentinel2"), make_grid(config, "landsat")
    assert s2.left % 10 == 0 and landsat.left % 30 == 15
    assert 5000 <= s2.width * 10 <= 5200


def test_newest_processing_kept():
    base = {"sensor": "sentinel2", "platform": "S2A", "datetime": "2000-01-01T07:00:00"}
    kept = remove_duplicates([{**base, "id": "old", "baseline": "02.12"},
                              {**base, "id": "new", "baseline": "05.00"}])
    assert [s["id"] for s in kept] == ["new"]


def test_shift_estimate_finds_one_pixel():
    rng = np.random.default_rng(1)
    image = rng.random((64, 64))
    x, y = report.estimate_shift(image, np.roll(image, 1, axis=1))
    assert x == pytest.approx(-1, abs=0.1) and y == pytest.approx(0, abs=0.1)


def test_landsat_tier2_rejected(config):
    row = {"sensor": "landsat", "scene_id": "SYNTHETIC_02_T2", "aoi_cloud_pct": 0,
           "valid_pct": 100}
    assert not report.decide(row, config)[0]
    assert report.decide({**row, "scene_id": "SYNTHETIC_02_T1"}, config)[0]


def synthetic_scene(config, name, cloudy_rows):
    grid = make_grid(config, "sentinel2")
    shape = (grid.height, grid.width)
    rng = np.random.default_rng(0)
    bands = {b: rng.integers(1100, 3000, shape) for b in BANDS}
    bands["scl"] = np.full(shape, 6)
    bands["scl"][:cloudy_rows] = 9
    scene = {"sensor": "sentinel2", "id": name, "platform": "SYNTHETIC",
             "datetime": "2024-09-01T07:00:00", "tile_cloud_pct": 0, "baseline": "05.10"}
    save_scene(scene_path(scene, config), bands, grid, {"note": "SYNTHETIC"})
    return scene


def test_scene_log_quicklooks_and_human_review(config):
    scenes = [synthetic_scene(config, "SYNTHETIC-clear", 0),
              synthetic_scene(config, "SYNTHETIC-cloudy", 300)]
    (cache_folder(config) / "search.json").write_text("{}")
    report.write_outputs(scenes, {}, config)
    path = config["paths"]["tables"] / "satellite" / "scene_log.csv"
    used = pd.read_csv(path).set_index("scene_id")["used"]
    assert used["SYNTHETIC-clear"] and not used["SYNTHETIC-cloudy"]
    assert list((config["paths"]["figures"] / "satellite" / "quicklooks").glob("*.png"))

    config["paths"]["labels"].mkdir()
    (config["paths"]["labels"] / "scene_review.csv").write_text(
        "scene_id,use,note\nSYNTHETIC-clear,no,dust seen\n")
    report.write_outputs(scenes, {}, config)
    log = pd.read_csv(path).set_index("scene_id")
    assert not log.loc["SYNTHETIC-clear", "used"]
    assert log.loc["SYNTHETIC-clear", "review_note"] == "dust seen"
