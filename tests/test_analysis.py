"""Classification and change functions on SYNTHETIC maps."""

import numpy as np
import pandas as pd
import pytest

from altair_post.satellite import change, validation
from altair_post.satellite.classify import (BARE, BUILT, VEGETATION, WATER, classify_rules,
                                            sample_training, scores, water_mask,
                                            worldcover_labels)
from altair_post.satellite.grid import Grid
from altair_post.satellite.shoreline import transects

GRID = Grid("EPSG:32639", 30, 400000.0, 2900000.0, 100, 100)


def coast(first_land_row):
    """Sea at the top, land below the given row."""
    water = np.zeros((100, 100))
    water[:first_land_row] = 1
    return water


def test_transects_measure_land_advance_with_sign(config):
    settings = config["analysis"]["shoreline"]
    out = transects(coast(60), coast(40), GRID, settings)
    assert np.median([r["movement_m"] for r in out]) == pytest.approx(600, abs=60)
    back = transects(coast(40), coast(60), GRID, settings)
    assert np.median([r["movement_m"] for r in back]) == pytest.approx(-600, abs=60)
    still = transects(coast(50), coast(50), GRID, settings)
    assert all(abs(r["movement_m"]) <= 30 for r in still)


def test_change_matrix_and_areas():
    before = np.full((10, 10), WATER)
    after = before.copy()
    after[:5] = BARE
    table = change.change_matrix(before, after, 30)
    row = table[(table["from_class"] == "water") & (table["to_class"] == "bare/reclaimed")]
    assert row["area_ha"].item() == pytest.approx(4.5)


def test_otsu_water_and_rules(config):
    green = np.array([[0.08, 0.08, 0.1, 0.1, 0.1]])
    swir = np.array([[0.01, 0.01, 0.4, 0.4, 0.4]])
    mask, _ = water_mask(green, swir, np.ones((1, 5), bool), config["analysis"])
    assert mask.tolist() == [[True, True, False, False, False]]
    composite = np.array([[0.4, 0.1, 0.05], [0.4, 0.12, 0.05], [0.4, 0.1, 0.05],
                          [0.4, 0.15, 0.45], [0.45, 0.2, 0.2], [0.4, 0.15, 0.1]])
    composite = composite[:, None, :]
    out = classify_rules(composite, np.zeros((1, 3)), config["analysis"])
    assert out.tolist() == [[BARE, BUILT, VEGETATION]]


def test_worldcover_codes():
    assert worldcover_labels(np.array([80, 50, 60, 10, 95, 70])).tolist() == \
        [WATER, BUILT, BARE, VEGETATION, VEGETATION, 0]


def test_blocks_keep_neighbours_together(config):
    labels = np.where(coast(50) == 1, WATER, BUILT).astype(np.uint8)
    composite = np.random.default_rng(0).random((6, 100, 100))
    x, y, groups = sample_training(labels, composite, 100, config["analysis"]["forest"])
    assert len(np.unique(groups)) > 1 and len(x) == len(y)


def test_scores():
    result = scores([1, 1, 2, 2], [1, 1, 2, 1])
    assert result["overall"] == 0.75 and result["matrix"][1, 0] == 1


def test_epoch_proposal(config):
    years = np.arange(1986, 2027)
    water = np.where(years < 2006, 70.0, 45.0)
    scenes = np.where((years >= 2003) & (years <= 2008), 0, 5)
    out = change.propose_epochs(pd.DataFrame({"year": years, "scenes": scenes, "water_pct": water}),
                                config["analysis"])
    assert out["first_changed_year"] == 2009
    assert out["before"] == [1998, 2002] and out["after"] == [2022, 2026]


def test_points_never_overwrite_labels_and_accuracy_needs_labels(config):
    class_map = np.where(coast(50) == 1, WATER, BUILT)
    path = validation.make_points(class_map, GRID, config, "SYNTHETIC")
    sheet = pd.read_csv(path)
    assert "stratum" not in sheet and len(sheet) == config["analysis"]["validation"]["points_per_epoch"]
    assert validation.accuracy(class_map, GRID, config, "SYNTHETIC") is None
    sheet["label"] = np.where(sheet["y"] > 2900000 - 1500, "water", "built-up")
    sheet.to_csv(path, index=False)
    validation.make_points(class_map, GRID, config, "SYNTHETIC")
    assert validation.accuracy(class_map, GRID, config, "SYNTHETIC")["overall"] == 1.0
