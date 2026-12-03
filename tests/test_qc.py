from altair_post.cli import main
from altair_post.ingest import load_run
from altair_post.qc import add_flags, run_qc
from synthetic import write_run


def qc_for(config, **options):
    run_id, truth = write_run(config["paths"]["runs"], **options)
    table, info = load_run(run_id, config)
    return (*run_qc(table, info, config), info, truth)


def test_empty_humidity_is_flagged_not_deleted(config):
    table, summary, files, _, truth = qc_for(config, humidity=False)
    assert len(table) == truth["packets_sent"]
    assert table["flag_missing"].all()
    assert summary["ranges"]["rh_pct"] is None
    assert all(f.exists() for f in files)


def test_packet_counter_gives_exact_delivery(config):
    _, summary, _, _, truth = qc_for(config, counter=True, remove_packets=range(10, 30))
    sent = truth["packets_sent"]
    assert summary["delivery"]["fraction"] == (sent - 20) / sent
    assert summary["gaps"] == 1


def test_no_counter_is_not_measurable(config):
    _, summary, _, _, _ = qc_for(config)
    assert summary["delivery"]["fraction"] is None


def test_run_without_thermal_reports_not_measured(config):
    _, _, files, _, _ = qc_for(config)
    assert "Thermal frames: not measured" in files[0].read_text()


def test_thermal_frames_are_counted_when_present(config):
    run_id, _ = write_run(config["paths"]["runs"])
    thermal = config["paths"]["runs"] / run_id / "thermal"
    thermal.mkdir()
    (thermal / "frame_1.csv").write_text("synthetic")
    assert load_run(run_id, config)[1]["thermal_files"] == 1


def test_limit_range_and_supply_flags(config):
    run_id, _ = write_run(config["paths"]["runs"])
    table, _ = load_run(run_id, config)
    table.loc[1, "ax_g"] = -2.0
    table.loc[2, "pressure_hpa"] = 5000
    table.loc[3, "rail_5v"] = 3.0
    flagged = add_flags(table, config)
    assert flagged.index[flagged["flag_imu_limit"]].tolist() == [1]
    assert flagged.index[flagged["flag_range"]].tolist() == [2]
    assert flagged.index[flagged["flag_supply"]].tolist() == [3, 4]


def test_cli_later_stage_says_not_built(capsys):
    assert main(["satellite"]) == 2
    assert "not built yet" in capsys.readouterr().out
