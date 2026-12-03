"""Flight phases, release and landing, height above ground and descent rate.

A drop gives only a handful of packets, so nothing here is smoothed and the
firmware altitude is not used.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from . import G, R_D
from .outputs import Recorder

ACCEL = ["ax_g", "ay_g", "az_g"]
GYRO = ["gx_dps", "gy_dps", "gz_dps"]


def pressure_height(pressure_hpa, temp_c, reference_hpa):
    """Height in metres above the level where the pressure is reference_hpa."""
    return R_D * (temp_c + 273.15) / G * np.log(reference_hpa / pressure_hpa)


def usable_rows(table):
    return table.dropna(subset=["t_rel_s", "pressure_hpa", "temp_c"])


def detect_drop(table, config):
    """Largest fall in pressure height within a short time window.

    Returns detected = None ("not measured") if there is no time or pressure.
    """
    params = config["flight"]
    data = usable_rows(table)
    if len(data) < 2:
        return {"detected": None, "largest_fall_m": None, "from": None, "to": None,
                "reason": "not measured: time, pressure or temperature missing"}
    t = data["t_rel_s"].to_numpy()
    height = pressure_height(data["pressure_hpa"].to_numpy(), data["temp_c"].to_numpy(),
                             data["pressure_hpa"].median())
    largest, start, end = 0.0, 0, 0
    for i in range(len(t)):
        stop = np.searchsorted(t, t[i] + params["drop_window_s"], side="right")
        j = i + int(np.argmin(height[i:stop]))
        if height[i] - height[j] > largest:
            largest, start, end = height[i] - height[j], i, j
    return {"detected": bool(largest >= params["drop_min_m"]),
            "largest_fall_m": float(largest), "from": start, "to": end,
            "reason": f"largest fall within {params['drop_window_s']} s compared "
                      f"with a {params['drop_min_m']} m trigger"}


def falling_segment(t, height, start, end, rate_limit):
    """Grow the steepest part of the fall into the whole run of falling samples."""
    rate = np.diff(height) / np.maximum(np.diff(t), 1e-6)
    falling = rate < -rate_limit
    seed = start + int(np.argmin(rate[start:end]))
    first = last = seed
    # one quiet interval inside the fall is allowed (sensor noise)
    while first > 0 and (falling[first - 1] or (first > 1 and falling[first - 2])):
        first -= 1 if falling[first - 1] else 2
    while last + 1 < len(rate) and (falling[last + 1]
                                    or (last + 2 < len(rate) and falling[last + 2])):
        last += 1 if falling[last + 1] else 2
    return first, last + 1  # release sample, landing sample


def acceleration_support(data, when, config):
    """True/False if the acceleration jumps near this time; None if no IMU data."""
    magnitude = np.sqrt((data[ACCEL] ** 2).sum(axis=1, min_count=3))
    if magnitude.isna().all():
        return None
    near = (data["t_rel_s"] - when).abs() <= config["flight"]["accel_window_s"]
    if magnitude[near].isna().all():
        return None
    return bool(magnitude[near].max() - magnitude.median() >= config["flight"]["accel_event_g"])


def manual_time(table, flight_log, key):
    """Time since the first packet of a UTC time typed into flight_log.yaml."""
    if not flight_log.get(key):
        return None
    if table["time_utc"].isna().all():
        raise ValueError(f"flight_log {key} given, but telemetry has no UTC times")
    when = pd.to_datetime(flight_log[key], utc=True)
    first = table["time_utc"].min() - pd.to_timedelta(table.loc[table["time_utc"].idxmin(),
                                                              "t_rel_s"], "s")
    return (when - first).total_seconds()


def fit_descent(data, height, release_t, landing_t, config):
    """Straight line through height against time over the steady part."""
    params = config["flight"]
    t = data["t_rel_s"].to_numpy()
    steady = ((t >= release_t + params["steady_skip_s"]) & (t < landing_t)
              & (height > params["steady_min_height_m"]))
    n = int(steady.sum())
    if n < 3:
        return {"value": None, "uncertainty": None, "n": n,
                "reason": "fewer than 3 samples in the steady part of the descent"}
    fit = stats.linregress(t[steady], height[steady])
    return {"value": float(-fit.slope),
            "uncertainty": float(stats.t.ppf(0.975, n - 2) * fit.stderr), "n": n,
            "reason": None, "intercept": float(fit.intercept),
            "t_from": float(t[steady][0]), "t_to": float(t[steady][-1])}


def imu_summary(table, mask, config):
    out = {}
    for name, columns, limit in [("acceleration_g", ACCEL, config["imu"]["accel_range_g"]),
                                 ("rotation_dps", GYRO, config["imu"]["gyro_range_dps"])]:
        values = table.loc[mask, columns].abs()
        if values.isna().all().all():
            out[name] = {"peak_axis": None, "at_limit": None}
            continue
        peak = float(np.nanmax(values.to_numpy()))
        out[name] = {"peak_axis": peak,
                     "at_limit": bool(peak >= config["imu"]["limit_fraction"] * limit)}
    return out


def not_measured(reason, detected=None):
    empty = {"value": None, "uncertainty": None, "reason": reason}
    return {"detected": detected, "method": None, "release_t_s": None, "landing_t_s": None,
            "release_utc": None, "landing_utc": None, "release_height_m": dict(empty),
            "descent_rate": {**empty, "n": 0}, "ground": None, "accel_support": None,
            "notes": [reason]}


def analyse(table, flight_log, config):
    """Return (table with height_m and phase filled in, result)."""
    table = table.copy()
    table["phase"] = table["phase"].astype(object)
    params = config["flight"]
    drop = detect_drop(table, config)
    manual = {k: manual_time(table, flight_log, f"{k}_time_utc") for k in ("release", "landing")}
    imu_all = imu_summary(table, table.index, config)
    if drop["detected"] is None:
        return table, {**not_measured(drop["reason"]), "imu": imu_all, "largest_fall_m": None}
    if not drop["detected"] and None in manual.values():
        return table, {**not_measured("no drop detected", False), "imu": imu_all,
                       "largest_fall_m": drop["largest_fall_m"]}

    data = usable_rows(table)
    t = data["t_rel_s"].to_numpy()
    rough = pressure_height(data["pressure_hpa"].to_numpy(), data["temp_c"].to_numpy(),
                            data["pressure_hpa"].median())
    notes, release_t, landing_t = [], None, None
    if drop["detected"]:
        i, j = falling_segment(t, rough, drop["from"], max(drop["to"], drop["from"] + 1),
                               params["falling_rate_ms"])
        release_t, landing_t = float(t[i]), float(t[j])
    method = "auto"
    if manual["release"] is not None or manual["landing"] is not None:
        method = "manual"
        release_t = manual["release"] if manual["release"] is not None else release_t
        landing_t = manual["landing"] if manual["landing"] is not None else landing_t
        notes.append("times from flight_log.yaml: "
                     + ", ".join(k for k, v in manual.items() if v is not None))
    if release_t is None or landing_t is None or landing_t <= release_t:
        raise ValueError("release time must come before landing time")

    # Ground pressure: stationary readings after landing
    after = ((t > landing_t + params["landed_settle_s"])
             & (t <= landing_t + params["landed_settle_s"] + params["ground_window_s"]))
    if not after.any():
        return table, {**not_measured("no readings after landing for the ground pressure", True),
                       "method": method, "release_t_s": release_t, "landing_t_s": landing_t,
                       "imu": imu_all, "largest_fall_m": drop["largest_fall_m"]}
    ground = float(data["pressure_hpa"].to_numpy()[after].mean()
                   if after.sum() < 3 else np.median(data["pressure_hpa"].to_numpy()[after]))
    table["height_m"] = pressure_height(table["pressure_hpa"], table["temp_c"], ground)
    height = table.loc[data.index, "height_m"].to_numpy()

    # Carry-up starts after the last reading near the starting level
    early = t <= t[0] + params["ground_window_s"]
    start_level = np.median(height[early])
    carry_t, before_ground = None, None
    low = (t < release_t) & (height < start_level + params["carry_up_rise_m"])
    if low.any() and start_level < np.interp(release_t, t, height) - params["carry_up_rise_m"]:
        carry_t = float(t[low][-1])
        window = (t <= carry_t) & (t >= carry_t - params["ground_window_s"])
        before_ground = float(np.median(data["pressure_hpa"].to_numpy()[window]))

    rel = table["t_rel_s"]
    table.loc[rel < release_t, "phase"] = "carry-up" if carry_t is not None else "before release"
    if carry_t is not None:
        table.loc[rel <= carry_t, "phase"] = "ground"
    table.loc[(rel > release_t) & (rel < landing_t), "phase"] = "descent"
    table.loc[rel >= landing_t, "phase"] = "landed"
    table.loc[(rel - release_t).abs() < 1e-6, "phase"] = "release"

    release_height = float(np.interp(release_t, t, height))
    spread = float(np.std(height[after])) if after.sum() > 1 else None
    known = flight_log.get("release_height_m") or config.get("release_height_m")
    descent = fit_descent(data, height, release_t, landing_t, config)
    utc = lambda s: None
    if table["time_utc"].notna().any():
        origin = (table["time_utc"] - pd.to_timedelta(table["t_rel_s"], "s")).min()
        utc = lambda s: (origin + pd.to_timedelta(s, "s")).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    result = {
        "detected": True, "method": method, "release_t_s": release_t, "landing_t_s": landing_t,
        "carry_up_t_s": carry_t, "release_utc": utc(release_t), "landing_utc": utc(landing_t),
        "release_height_m": {"value": release_height, "uncertainty": spread,
                             "reason": None if spread is not None else "one ground reading"},
        "known_height_m": known,
        "height_difference_m": None if known is None else release_height - float(known),
        "descent_rate": descent,
        "descent_samples": int(((t > release_t) & (t < landing_t)).sum()),
        "ground": {"after_hpa": ground, "before_hpa": before_ground,
                   "difference_hpa": None if before_ground is None else ground - before_ground,
                   "difference_m": None if before_ground is None else
                   float(pressure_height(ground, np.median(data["temp_c"]), before_ground))},
        "accel_support": {"release": acceleration_support(data, release_t, config),
                          "landing": acceleration_support(data, landing_t, config)},
        "imu": imu_summary(table, (rel >= release_t - params["accel_window_s"])
                           & (rel <= landing_t + params["accel_window_s"]), config),
        "largest_fall_m": drop["largest_fall_m"], "notes": notes}
    return table, result


def requirement_text(rate, config):
    req = config["requirements"]
    low, high = req["pdr_descent_ms"]
    if rate["value"] is None:
        return [f"Descent rate: not measured ({rate['reason']})."]
    value = f"{rate['value']:.2f} ± {rate['uncertainty']:.2f} m/s (95%, {rate['n']} samples)"
    inside = "inside" if low <= rate["value"] <= high else "outside"
    estimate = req["mcr_parachute_estimate_ms"]
    return [f"Descent rate: {value}.",
            f"PDR requirement {low} to {high} m/s: measured value is {inside}.",
            f"MCR parachute estimate {estimate} m/s: difference "
            f"{rate['value'] - estimate:+.2f} m/s. The two documents disagree "
            f"({estimate} m/s is below the PDR minimum)."]


def report_text(info, result, config, version):
    def show(v, unit=""):
        return "not measured" if v is None else f"{v:.2f}{unit}" if isinstance(v, float) else str(v)
    lines = [f"# Flight analysis: run {info['run_id']}", "", f"- Code version: {version}",
             f"- Drop detected: {show(result['detected'])}",
             f"- Detection method used: {show(result['method'])}",
             f"- Largest fall in the detection window: {show(result['largest_fall_m'], ' m')}",
             f"- Release: {show(result['release_utc'])}",
             f"- Landing: {show(result['landing_utc'])}",
             f"- Height at release above landing point: "
             f"{show(result['release_height_m']['value'], ' m')}"]
    if result["detected"]:
        support = result["accel_support"] or {}
        ground = result["ground"] or {}
        lines += [f"- Known release height: {show(result.get('known_height_m'), ' m')}; "
                  f"difference {show(result.get('height_difference_m'), ' m')}",
                  f"- Packets during descent: {show(result.get('descent_samples'))}",
                  f"- Acceleration supports release / landing: {show(support.get('release'))} / "
                  f"{show(support.get('landing'))}",
                  f"- Ground pressure after landing minus before carry-up: "
                  f"{show(ground.get('difference_hpa'), ' hPa')} "
                  f"({show(ground.get('difference_m'), ' m')})"]
    lines += [""] + [f"- {line}" for line in requirement_text(result["descent_rate"], config)]
    lines += ["", "## IMU", ""]
    for name, values in result["imu"].items():
        limit = " (HIT THE SENSOR LIMIT: true value may be larger)" if values["at_limit"] else ""
        lines.append(f"- Peak single-axis {name}: {show(values['peak_axis'])}{limit}")
    lines += ["- Firmware removes gravity and filters the IMU, so tilt cannot be recovered.", ""]
    lines += [f"- Note: {n}" for n in result["notes"]]
    return "\n".join(lines) + "\n"


def height_figure(table, info, result):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    release, landing = result["release_t_s"], result["landing_t_s"]
    margin = 30
    view = table[(table["t_rel_s"] >= (result.get("carry_up_t_s") or release) - margin)
                 & (table["t_rel_s"] <= landing + margin)]
    ax.plot(view["t_rel_s"], view["height_m"], "o-", color="#0072b2", markersize=3, linewidth=0.8,
            label="pressure height (every packet)")
    for when, name, colour in [(release, "release", "#d55e00"), (landing, "landing", "#009e73")]:
        ax.axvline(when, color=colour, linestyle="--", linewidth=1, label=name)
    rate = result["descent_rate"]
    if rate["value"] is not None:
        span = np.array([rate["t_from"], rate["t_to"]])
        ax.plot(span, rate["intercept"] - rate["value"] * span, color="black", linewidth=2,
                label=f"fit: {rate['value']:.2f} ± {rate['uncertainty']:.2f} m/s")
    ax.set_xlabel("time since first packet (s)")
    ax.set_ylabel("height above landing point (m)")
    ax.set_title(f"Run {info['run_id']}: descent ({result['method']} detection)")
    ax.grid(color="#e1e0d9")
    ax.legend(frameon=False, fontsize=8)
    return fig


def imu_figure(table, info, config):
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    for ax, columns, unit, limit in [(axes[0], ACCEL, "acceleration (g)", config["imu"]["accel_range_g"]),
                                     (axes[1], GYRO, "rotation rate (°/s)", config["imu"]["gyro_range_dps"])]:
        for column, colour in zip(columns, ["#0072b2", "#d55e00", "#009e73"]):
            ax.plot(table["t_rel_s"], table[column], color=colour, linewidth=0.8, label=column)
        peak = table[columns].abs().max().max()
        if peak > 0.5 * limit:
            for sign in (1, -1):
                ax.axhline(sign * limit, color="black", linestyle=":", linewidth=0.8)
        ax.set_ylabel(unit)
        ax.legend(frameon=False, fontsize=8, ncol=3)
    axes[1].set_xlabel("time since first packet (s)")
    axes[0].set_title(f"Run {info['run_id']}: IMU (firmware filtered, gravity removed)")
    return fig


def run_flight(table, info, config):
    table, result = analyse(table, info["flight_log"], config)
    recorder = Recorder(config, info["inputs"], {"flight": config["flight"],
                                                 "requirements": config["requirements"]})
    run = info["run_id"]
    recorder.text(report_text(info, result, config, recorder.version),
                  "tables", run, "flight_summary.md")
    recorder.json(result, "tables", run, "flight_result.json")
    if result["detected"] and table["height_m"].notna().any():
        recorder.figure(height_figure(table, info, result), "figures", run, "height.png")
    if table["t_rel_s"].notna().any():
        recorder.figure(imu_figure(table, info, config), "figures", run, "imu.png")
    return table, result, recorder.written
