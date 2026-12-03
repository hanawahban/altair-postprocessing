"""SYNTHETIC drop generator. Test use only: nothing here is measured data."""

import json

import numpy as np
import pandas as pd

from altair_post import G, R_D


def synthetic_drop(release_height_m=100.0, descent_rate_ms=7.0, ground_hpa=1015.0,
                   temp_c=25.0, interval_s=1.0, ground_s=60.0, carry_s=90.0,
                   noise_hpa=0.0, humidity=True, gps=True, counter=False,
                   remove_packets=(), drop=True, seed=0):
    """Return (table in Mission Control format, truth dictionary)."""
    rng = np.random.default_rng(seed)
    fall_s = release_height_m / descent_rate_ms
    release_t = ground_s + carry_s + 20.0  # 20 s waiting at the top
    landing_t = release_t + fall_s
    t = np.arange(0.0, landing_t + ground_s, interval_s)
    if drop:
        height = np.interp(t, [0, ground_s, ground_s + carry_s, release_t, landing_t],
                           [0, 0, release_height_m, release_height_m, 0])
    else:
        height = np.zeros_like(t)
    kelvin = temp_c + 273.15
    pressure = ground_hpa * np.exp(-G * height / (R_D * kelvin))
    pressure += rng.normal(0, noise_hpa, len(t))

    start = pd.Timestamp("2000-01-01T08:00:00Z")  # obviously not a real date
    times = start + pd.to_timedelta(t, "s")
    table = pd.DataFrame({
        "time": times.strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-3] + "Z",
        "temperature": temp_c,
        "humidity": 50.0 if humidity else np.nan,
        "pressure": pressure,
        "altitude": 44330 * (1 - (pressure / 1013.25) ** 0.1903),
        "ax": 0.0, "ay": 0.0, "az": 0.0, "gx": 0.0, "gy": 0.0, "gz": 0.0,
        "latitude": 26.2 if gps else 0.0,
        "longitude": 50.6 if gps else 0.0,
        "batteryVoltage": 4.9, "batteryPercent": 98, "rssi": np.nan, "snr": np.nan,
    })
    if counter:
        table["packet_no"] = np.arange(len(table))
    table = table.drop(index=list(remove_packets)).reset_index(drop=True)
    truth = {"release_height_m": release_height_m, "descent_rate_ms": descent_rate_ms,
             "ground_hpa": ground_hpa, "temp_c": temp_c, "release_t_s": release_t,
             "landing_t_s": landing_t, "packets_sent": len(t), "drop": drop}
    return table, truth


def write_run(runs_dir, run_id="SYNTHETIC-drop", **options):
    table, truth = synthetic_drop(**options)
    folder = runs_dir / run_id
    folder.mkdir(parents=True)
    table.to_csv(folder / "telemetry.csv", index=False)
    (folder / "SYNTHETIC.json").write_text(json.dumps(truth, indent=2))
    return run_id, truth
