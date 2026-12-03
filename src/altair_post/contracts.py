"""File names, column names and class ids shared by the pipeline and the dashboard.

Standard library only: the dashboard imports this file and nothing else.
"""

SCHEMA_VERSION = "1.0"
DATA_KINDS = ["real", "synthetic"]
STATUSES = ["met", "not met", "not measured"]

# class PNGs hold these numbers; 0 means no data
CLASS_IDS = {"water": 1, "built_up": 2, "bare_reclaimed": 3, "vegetation": 4, "other": 5}
CLASS_LABELS = {"water": "Water", "built_up": "Built-up", "bare_reclaimed": "Bare or reclaimed",
                "vegetation": "Vegetation", "other": "Other or unclear"}
CLASS_COLOURS = {"water": "#1F6091", "built_up": "#A8503F", "bare_reclaimed": "#D2A04C",
                 "vegetation": "#32A28A", "other": "#A7AFBD"}

TELEMETRY_COLUMNS = [
    "run_id", "time_utc", "time_local", "t_rel_s", "packet_id", "temp_c", "rh_pct",
    "pressure_hpa", "alt_firmware_m", "height_m", "phase", "ax_g", "ay_g", "az_g",
    "gx_dps", "gy_dps", "gz_dps", "lat", "lon", "rail_5v", "rssi", "snr",
    "flag_gap", "flag_missing", "flag_no_fix", "flag_imu_limit", "flag_range", "flag_supply"]

CSV_COLUMNS = {
    "scorecard.csv": ["id", "criterion", "target", "measured", "status", "evidence", "reason"],
    "telemetry.csv": TELEMETRY_COLUMNS,
    "area_timeseries.csv": ["aoi", "year", "sensor", "months", "class", "area_ha", "fraction",
                            "ci_low", "ci_high", "n_scenes"],
    "change_matrix.csv": ["aoi", "from_epoch", "to_epoch", "from_class", "to_class", "area_ha",
                          "ci_low", "ci_high"],
    "accuracy.csv": ["epoch", "method", "class", "precision", "recall", "f1", "support",
                     "overall_accuracy", "kappa", "reference"],
    "scales/fractions.csv": ["patch_id", "resolution_m", "source", "class", "fraction"],
}

JSON_KEYS = {
    "manifest.json": ["schema_version", "built_at", "git_commit", "data_kind", "run_id", "files"],
    "flight.json": ["run_id", "kind", "flight_detected", "detection_method", "start_utc",
                    "end_utc", "release_utc", "landing_utc", "release_height_m",
                    "descent_rate_ms", "packets_received", "packet_delivery", "notes"],
}
IMAGE_KEYS = ["file", "thumb", "class_overlay", "time_utc", "time_source", "time_uncertainty_s",
              "height_m", "height_uncertainty_m", "kept", "reject_reason", "thumbnail_received"]
MAP_KEYS = ["id", "file", "kind", "aoi", "epoch", "epoch_label", "sensor", "scene_dates",
            "pixel_size_m", "crs", "bounds_latlon"]
