import pytest

from altair_post.ingest import CONTRACT, load_run, write_table
from synthetic import write_run


def test_contract_columns_and_local_time(config):
    run_id, _ = write_run(config["paths"]["runs"])
    table, info = load_run(run_id, config)
    assert list(table.columns[:len(CONTRACT)]) == CONTRACT
    assert table["time_local"].iloc[0].hour == table["time_utc"].iloc[0].hour + 3
    assert write_table(table, info, config).with_name("telemetry_clean.csv.meta.json").exists()


def test_no_gps_becomes_missing(config):
    run_id, _ = write_run(config["paths"]["runs"], gps=False)
    table, _ = load_run(run_id, config)
    assert table["lat"].isna().all() and table["lon"].isna().all()
    assert (table["lat_raw"] == 0).all()


def test_raw_files_are_not_changed(config):
    run_id, _ = write_run(config["paths"]["runs"])
    raw = config["paths"]["runs"] / run_id / "telemetry.csv"
    before = raw.read_bytes()
    write_table(*load_run(run_id, config), config)
    assert raw.read_bytes() == before


def test_serial_lines_gyro_before_acceleration(config):
    folder = config["paths"]["runs"] / "SYNTHETIC-serial"
    folder.mkdir()
    (folder / "serial.txt").write_text(
        "booting...\n"
        "25.0,1015.0,-15.0,1,2,3,0.1,0.2,0.3,0,0,nan,4.9\n"
        "25.0,1015.0,-15.0,1,2,3,0.1,0.2,0.3,0,0,,4.9,7\n")
    table, info = load_run("SYNTHETIC-serial", config)
    assert len(table) == 2 and info["skipped_lines"] == 1
    assert table["gx_dps"].iloc[0] == 1 and table["ax_g"].iloc[0] == 0.1
    assert table["t_rel_s"].isna().all()  # no timestamps: never assume 1 Hz


def test_sd_log_preferred_and_works_without_thermal_or_extras(config):
    run_id, _ = write_run(config["paths"]["runs"])
    (config["paths"]["runs"] / run_id / "sd_log.csv").write_text(
        "time_ms,packet_no,pressure_hPa,temp_C\n1000,1,1015,25\n2000,2,1015,25\n")
    table, info = load_run(run_id, config)
    assert info["source"] == "sd_log"
    assert info["thermal_files"] is None
    assert table["heading_deg"].isna().all() and table["time_utc"].isna().all()
    assert list(table["t_rel_s"]) == [0, 1]


def test_missing_run(config):
    with pytest.raises(FileNotFoundError):
        load_run("nothing", config)
