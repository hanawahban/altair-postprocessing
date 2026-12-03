"""Whole per-run pipeline, scorecard and export on SYNTHETIC data."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest
import yaml

from altair_post import export
from altair_post.environment import load_power
from altair_post.georef import georeference, held_out_error
from altair_post.images import blur_threshold
from altair_post.pipeline import run_pipeline
from altair_post.scorecard import run_scorecard
from synthetic import write_run
from synthetic_images import control_points, write_images

START = pd.Timestamp("2000-01-01T08:00:00Z")


def drop_with_images(config):
    run_id, truth = write_run(config["paths"]["runs"], counter=True, remove_packets=[3, 4])
    folder = config["paths"]["runs"] / run_id
    times = [START + pd.Timedelta(seconds=truth["release_t_s"] + 0.5 * i) for i in range(1, 29)]
    names = write_images(folder / "images", times, blurred={2})
    (folder / "thumbnails").mkdir()
    for name in names[:2]:
        cv2.imwrite(str(folder / "thumbnails" / name), np.zeros((60, 80, 3), np.uint8))
    config["paths"]["labels"].mkdir(exist_ok=True)
    control_points(config, run_id, names[0]).to_csv(config["paths"]["labels"] / "gcp.csv", index=False)
    return run_id, truth, names


def test_full_run_scorecard_and_export(config):
    run_id, truth, names = drop_with_images(config)
    results, _ = run_pipeline(run_id, config)
    index = results["images"]["index"].set_index("file")
    assert "blurred" in index.loc[names[2], "reject_reason"]
    assert index["kept"].sum() == 27
    assert index["height_m"].notna().all() and 0 < index["height_m"].iloc[0] < 100
    assert index.loc[names[0], "georef_rmse_m"] < 0.5
    assert results["images"]["rate"]["value"] == pytest.approx(2.0, abs=0.35)
    assert results["scales"]["patches"][0]["pixel_m"] == pytest.approx(0.1, rel=0.05)

    card, _ = run_scorecard(results, config)
    status = card.set_index("id")["status"]
    assert status["S3"] == "not measured"        # no thermal camera
    assert status["S5"] == "met"
    assert status["S6"] == "not measured"        # no hand labels
    assert status["S7"] == "not measured"        # no satellite results in this test
    assert status["R1"] == "met"

    target = export.run_export(results, card, config)
    manifest = json.loads((target / "manifest.json").read_text())
    assert manifest["data_kind"] == "synthetic"
    assert {"flight.json", "images.json", "scales/index.json", "telemetry.csv"} <= set(manifest["files"])
    assert "change_matrix.csv" not in manifest["files"]
    export.validate(target)


def test_export_rejects_an_email_address(config):
    run_id, _ = write_run(config["paths"]["runs"])
    results, _ = run_pipeline(run_id, config)
    card, _ = run_scorecard(results, config)
    card.loc[0, "reason"] = "ask someone@example.com"
    with pytest.raises(ValueError, match="email"):
        export.run_export(results, card, config)


def test_session_details_never_exported(config):
    run_id, _ = write_run(config["paths"]["runs"])
    (config["paths"]["runs"] / run_id / "session.json").write_text(json.dumps(
        {"session": {"imageCount": 0, "startedBy": {"email": "secret@example.com", "name": "x"}}}))
    results, _ = run_pipeline(run_id, config)
    card, _ = run_scorecard(results, config)
    target = export.run_export(results, card, config)
    for path in target.rglob("*"):
        if path.is_file():
            assert b"secret@" not in path.read_bytes() and b"session.json" not in path.read_bytes()


def test_run_without_images_or_flight(config):
    run_id, _ = write_run(config["paths"]["runs"], drop=False, humidity=False)
    results, _ = run_pipeline(run_id, config)
    card, _ = run_scorecard(results, config)
    status = card.set_index("id")["status"]
    assert status["S4"] == "not met"             # humidity never read
    assert status["R1"] == status["S1"] == "not measured"


def test_thermal_frames_counted_when_fitted(config):
    run_id, _ = write_run(config["paths"]["runs"])
    folder = config["paths"]["runs"] / run_id / "thermal"
    folder.mkdir()
    for i in range(6):
        np.save(folder / f"frame{i}.npy", np.full((24, 32), 25.0 + i))
    (folder / "broken.csv").write_text("1,2,3")
    results, _ = run_pipeline(run_id, config, until="thermal")
    assert results["thermal"]["valid_frames"] == 6


def test_camera_sync_and_manifest_times(config):
    run_id, truth = write_run(config["paths"]["runs"])
    folder = config["paths"]["runs"] / run_id
    (folder / "images").mkdir()
    cv2.imwrite(str(folder / "images" / "IMG_ms5000.jpg"), np.zeros((48, 64, 3), np.uint8))
    cv2.imwrite(str(folder / "images" / "IMG_2.jpg"), np.zeros((48, 64, 3), np.uint8))
    (folder / "flight_log.yaml").write_text(yaml.safe_dump(
        {"camera_sync": {"utc": "2000-01-01T08:02:51Z", "camera_ms": 1000, "uncertainty_s": 0.2}}))
    results, _ = run_pipeline(run_id, config, until="images")
    index = results["images"]["index"].set_index("file")
    assert index.loc["IMG_ms5000.jpg", "time_source"] == "clock sync photo"
    assert index.loc["IMG_2.jpg", "time_source"] == "none"
    assert np.isnan(index.loc["IMG_2.jpg", "height_m"])


def test_blur_threshold(config, tmp_path):
    write_images(tmp_path / "sharp", [START])
    write_images(tmp_path / "blurred", [START], blurred={0})
    found = blur_threshold(tmp_path / "sharp", tmp_path / "blurred", config)
    assert found["separated"]


def test_held_out_error_needs_five_points():
    square = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    assert np.isnan(held_out_error(square, square, 3))


def test_power_time_standard(tmp_path):
    (tmp_path / "SYNTHETIC.csv").write_text(
        "-BEGIN HEADER-\nSYNTHETIC hourly data (UTC)\n"
        "elevation from MERRA-2: region = 4.0 meters\n-END HEADER-\n"
        "YEAR,MO,DY,HR,T2M\n2000,1,1,8,-999\n")
    table, notes, _ = load_power(tmp_path, 50.6)
    assert table["time_utc"].iloc[0].hour == 8 and table["T2M"].isna().all()
    assert "UTC" in notes[0]
