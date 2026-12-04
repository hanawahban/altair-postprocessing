"""Recorder and timed serial lines, on SYNTHETIC data."""

import pandas as pd
import pytest

from altair_post.pipeline import run_pipeline
from altair_post.receive import save_lines
from synthetic import synthetic_drop

ORDER = ["temperature", "pressure", "altitude", "gx", "gy", "gz", "ax", "ay", "az",
         "latitude", "longitude", "humidity", "batteryVoltage"]


def test_recorded_drop_is_detected_and_measured(config):
    table, truth = synthetic_drop(release_height_m=100.0, descent_rate_ms=7.0)
    lines = [b"booting...\r\n", None]
    lines += [(",".join(str(row[c]) for c in ORDER) + ",7\r\n").encode()
              for _, row in table.iterrows()]
    times = iter([pd.Timestamp("2000-01-01T07:59:59Z")]
                 + list(pd.to_datetime(table["time"], utc=True)))
    folder = config["paths"]["runs"] / "SYNTHETIC-radio"
    folder.mkdir()
    counts = save_lines(lines, folder / "serial.txt", config, echo=lambda _: None,
                        clock=lambda: next(times))
    assert counts == (len(table), 1)

    results, _ = run_pipeline("SYNTHETIC-radio", config, until="flight")
    flight = results["flight"]
    assert results["info"]["source"] == "serial_lines"
    assert flight["detected"]
    assert flight["descent_rate"]["value"] == pytest.approx(7.0, abs=0.3)
    assert flight["release_height_m"]["value"] == pytest.approx(100.0, abs=8.0)


def test_recording_never_overwrites(config, tmp_path):
    path = tmp_path / "serial.txt"
    path.write_text("keep me")
    with pytest.raises(FileExistsError):
        save_lines([], path, config)
    assert path.read_text() == "keep me"
