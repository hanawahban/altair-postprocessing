import numpy as np

from altair_post.flight import detect_drop, pressure_height
from altair_post.ingest import load_run
from synthetic import synthetic_drop, write_run


def test_generator_pressure_matches_release_height():
    table, truth = synthetic_drop(release_height_m=100)
    height = pressure_height(table["pressure"], table["temperature"], truth["ground_hpa"])
    assert np.isclose(height.max(), truth["release_height_m"], atol=0.01)
    assert np.isclose(height.iloc[-1], 0, atol=0.01)


def test_removed_packets_are_removed():
    table, truth = synthetic_drop(counter=True, remove_packets=[5, 6, 7])
    assert len(table) == truth["packets_sent"] - 3


def test_drop_detected(config):
    run_id, _ = write_run(config["paths"]["runs"], noise_hpa=0.03)
    table, _ = load_run(run_id, config)
    assert detect_drop(table, config)["detected"] is True


def test_no_flight_not_detected(config):
    run_id, _ = write_run(config["paths"]["runs"], drop=False, noise_hpa=0.03)
    table, _ = load_run(run_id, config)
    assert detect_drop(table, config)["detected"] is False
