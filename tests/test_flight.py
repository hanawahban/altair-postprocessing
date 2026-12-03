"""Flight analysis on SYNTHETIC drops with known answers."""

import numpy as np
import pytest

from altair_post.flight import analyse
from altair_post.ingest import load_run
from altair_post.qc import add_flags
from synthetic import write_run


def flown(config, log=None, **options):
    run_id, truth = write_run(config["paths"]["runs"], **options)
    table, info = load_run(run_id, config)
    return (*analyse(add_flags(table, config), log or info["flight_log"], config), truth)


@pytest.mark.parametrize("speed", [5.0, 8.0, 11.0])
def test_known_drop_is_recovered(config, speed):
    table, result, truth = flown(config, descent_rate_ms=speed, noise_hpa=0.03, interval_s=0.9)
    assert result["detected"] and result["method"] == "auto"
    assert result["release_t_s"] == pytest.approx(truth["release_t_s"], abs=1.5)
    assert result["landing_t_s"] == pytest.approx(truth["landing_t_s"], abs=1.5)
    assert result["release_height_m"]["value"] == pytest.approx(100, abs=3)
    assert result["descent_rate"]["value"] == pytest.approx(speed, abs=0.6)
    assert {"ground", "carry-up", "release", "descent", "landed"} <= set(table["phase"])
    assert abs(result["ground"]["difference_m"]) < 1


def test_no_flight_detected(config):
    table, result, _ = flown(config, drop=False, noise_hpa=0.03)
    assert result["detected"] is False
    assert result["descent_rate"]["value"] is None
    assert table["height_m"].isna().all()


def test_manual_override_is_recorded(config):
    log = {"release_time_utc": "2000-01-01T08:02:50Z", "landing_time_utc": "2000-01-01T08:03:04Z",
           "release_height_m": 100}
    _, result, _ = flown(config, log=log)
    assert result["method"] == "manual" and result["release_t_s"] == pytest.approx(170)
    assert np.isfinite(result["height_difference_m"])


def test_empty_humidity_and_no_gps_do_not_stop_the_analysis(config):
    _, result, _ = flown(config, humidity=False, gps=False)
    assert result["detected"]
