"""Recorder and timed serial lines, on SYNTHETIC data."""

import pandas as pd
import pytest

from altair_post.ingest import parse_line, read_serial, tidy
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


# SYNTHETIC packet in the order Code/CANSAT.ino prints
PACKET = "25.30,1008.25,43.00,1.00,2.00,3.00,0.10,0.20,0.30,0.000000,0.000000,45.12,4.98,9"
STAMPED = "2000-01-01T08:00:00.000Z,"
# SYNTHETIC line in the column order of the Mission Control export: not what the
# firmware sends, so it must not be accepted
EXPORT_ORDER = "25.30,45.12,1008.25,43.00,0.10,0.20,0.30,1.00,2.00,3.00,0.000000,0.000000,4.98,9"
# stock Hexstar example line: the same order as our firmware
HEXSTAR = ("25.30,1008.25,45.12,0.00,0.00,0.00,0.00,0.00,0.00,"
           "12.971599,77.594566,55.00,4.98,9")


def parse(config, line):
    return parse_line(line, config["ingest"]["serial_fields"],
                      config["ingest"]["serial_pressure_hpa"])


@pytest.mark.parametrize("stamp", ["", STAMPED])
@pytest.mark.parametrize("before, after, rssi", [
    ("Received: ", " | RSSI: -69 dBm", -69.0),
    ("Received: ", "", None),  # packet ended in a newline: RSSI on the next line
    ("", " | RSSI: -69 dBm", -69.0),
    ("", "", None),
])
def test_lines_from_our_receiver(config, stamp, before, after, rssi):
    row = parse(config, stamp + before + PACKET + after)
    assert (row["temp_c"], row["rh_pct"], row["pressure_hpa"]) == (25.30, 45.12, 1008.25)
    assert (row["ax_g"], row["gx_dps"], row["rail_5v"]) == (0.10, 1.00, 4.98)
    assert row["radio_id"] == "9"
    assert row["alt_firmware_m"] == 43.00
    assert row.get("rssi") == rssi
    assert pd.notna(row["time_utc"]) == bool(stamp)


@pytest.mark.parametrize("humidity", ["", "nan"])
def test_missing_humidity_is_accepted(config, humidity):
    row = parse(config, "Received: " + PACKET.replace("45.12", humidity))
    assert pd.isna(row["rh_pct"]) and row["pressure_hpa"] == 1008.25


@pytest.mark.parametrize("line", [
    "Checking ground station radio...",
    "LoRa radio detected. Waiting for packets at 433 MHz...",
    "| RSSI: -69 dBm",
    STAMPED + "| RSSI: -69 dBm",
    "",
    STAMPED,
])
def test_receiver_messages_are_not_data(config, line):
    assert parse(config, line) is None


@pytest.mark.parametrize("line", [
    EXPORT_ORDER,
    f"Received: {EXPORT_ORDER} | RSSI: -69 dBm",
    PACKET.replace("1008.25", ""),
    PACKET.replace("1008.25", "nan"),
    PACKET.replace("1008.25", "1200"),
])
def test_lines_without_a_plausible_pressure_are_rejected(config, line):
    assert parse(config, line) is None


def test_stock_example_line_is_read(config):
    row = parse(config, HEXSTAR)
    assert (row["pressure_hpa"], row["alt_firmware_m"], row["rh_pct"]) == (1008.25, 45.12, 55.0)


def test_signal_strength_reaches_the_table(config):
    path = config["paths"]["runs"] / "serial.txt"
    path.write_text(f"{STAMPED}Received: {PACKET} | RSSI: -69 dBm\n")
    table = tidy(read_serial(path, config["ingest"]["serial_fields"],
                             config["ingest"]["serial_pressure_hpa"]), "x", config["timezone"])
    assert table["rssi"].tolist() == [-69.0]


def test_recording_never_overwrites(config, tmp_path):
    path = tmp_path / "serial.txt"
    path.write_text("keep me")
    with pytest.raises(FileExistsError):
        save_lines([], path, config)
    assert path.read_text() == "keep me"
