"""Real-data test: the 28 Nov 2026 ground run."""

import pytest

from altair_post.config import load_config
from altair_post.ingest import load_run
from altair_post.qc import add_flags, summarise
from conftest import ROOT

RUN = "HS-20261128-1212-C6DE"
CONFIG = load_config(ROOT / "config.yaml")
FOLDER = CONFIG["paths"]["runs"] / RUN

pytestmark = pytest.mark.skipif(not (FOLDER / "telemetry.csv").exists(),
                                reason="28 Nov run not present")


@pytest.fixture(scope="module")
def result():
    table, info = load_run(RUN, CONFIG)
    table = add_flags(table, CONFIG)
    return table, info, summarise(table, info, CONFIG)


def test_rows_and_timing(result):
    _, _, s = result
    assert s["rows"] == 1873
    assert s["duration_min"] == pytest.approx(31.7, abs=0.05)
    assert s["median_interval_s"] == pytest.approx(0.90, abs=0.01)
    assert s["gaps"] == 233


def test_empty_columns(result):
    table = result[0]
    for column in ["rh_pct", "rssi", "snr", "lat", "lon"]:
        assert table[column].isna().all()
    assert (table["lat_raw"] == 0).all() and (table["lon_raw"] == 0).all()


def test_ranges(result):
    ranges = result[2]["ranges"]
    assert ranges["temp_c"] == pytest.approx((28.0, 30.9))
    assert ranges["pressure_hpa"] == pytest.approx((1017.56, 1017.84))


def test_no_drop_and_no_delivery(result):
    s = result[2]
    assert s["drop"]["detected"] is False
    assert s["delivery"]["fraction"] is None


def test_session_lists_no_images(result):
    info = result[1]
    if info["session_images"] is None:
        pytest.skip("session.json is not in the repository (it holds personal details)")
    assert info["session_images"] == 0
