"""Temperature, humidity and pressure, ground baselines and NASA POWER context."""

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import G, R_D
from .outputs import Recorder, markdown_table

QUANTITIES = [("temp_c", "temperature (°C)", "#b0604a"),
              ("rh_pct", "humidity (% RH)", "#2e8577"),
              ("pressure_hpa", "pressure (hPa)", "#1d5d90")]


def load_power(folder, longitude):
    """Read NASA POWER hourly CSV exports. Returns (table, notes, files).

    Times are converted to UTC only if the file says whether it uses UTC or LST.
    """
    files = sorted(folder.glob("*.csv")) if folder.is_dir() else []
    frames, notes = [], []
    elevation = None
    for path in files:
        lines = path.read_text(errors="replace").splitlines()
        end = next((i for i, line in enumerate(lines) if "-END HEADER-" in line), None)
        if end is None:
            notes.append(f"{path.name}: not a POWER export (no header end), skipped")
            continue
        header = "\n".join(lines[:end])
        found = re.search(r"region\s*=\s*(-?[\d.]+)\s*met", header)
        elevation = float(found.group(1)) if found else elevation
        frame = pd.read_csv(path, skiprows=end + 1).replace(-999, np.nan)
        times = pd.to_datetime(dict(year=frame["YEAR"], month=frame["MO"], day=frame["DY"],
                                    hour=frame["HR"]))
        if re.search(r"\bUTC\b", header):
            standard, offset = "UTC", 0.0
        elif re.search(r"\bLST\b", header):
            standard, offset = "LST", longitude / 15.0
        else:
            notes.append(f"{path.name}: header does not say UTC or LST, skipped")
            continue
        notes.append(f"{path.name}: times recorded as {standard}")
        frame["time_utc"] = (times - pd.to_timedelta(offset, "h")).dt.tz_localize("UTC")
        frame["grid_elevation_m"] = elevation
        frames.append(frame)
    table = pd.concat(frames).sort_values("time_utc") if frames else None
    return table, notes, files


def pressure_at_site(power_hpa, temp_c, grid_m, site_m):
    return power_hpa * np.exp(-G * (site_m - grid_m) / (R_D * (temp_c + 273.15)))


def power_context(table, power, config):
    """POWER values at the run time. Context only: the grid cell is tens of km wide."""
    if power is None or table["time_utc"].isna().all():
        return None
    middle = table["time_utc"].min() + (table["time_utc"].max() - table["time_utc"].min()) / 2
    nearest = power.iloc[(power["time_utc"] - middle).abs().argmin()]
    if abs(nearest["time_utc"] - middle) > pd.Timedelta("1h"):
        return None
    days = config["environment"]["rain_days"]
    recent = power[(power["time_utc"] > middle - pd.Timedelta(days=days))
                   & (power["time_utc"] <= middle)]
    out = {"time_utc": nearest["time_utc"].isoformat(), "temp_c": nearest.get("T2M"),
           "rh_pct": nearest.get("RH2M"), "wind_ms": nearest.get("WS10M"),
           "sun_wm2": nearest.get("ALLSKY_SFC_SW_DWN"), "pressure_hpa_site": None,
           "rain_mm": None}
    if "PRECTOTCORR" in recent and len(recent) >= 0.9 * 24 * days:
        out["rain_mm"] = float(recent["PRECTOTCORR"].sum())
    site = config["environment"]["site_elevation_m"]
    if site is not None and pd.notna(nearest.get("grid_elevation_m")) and "PS" in nearest:
        out["pressure_hpa_site"] = float(pressure_at_site(
            nearest["PS"] * 10, nearest["T2M"], nearest["grid_elevation_m"], site))
    return out


def baselines(table, flight, config):
    """Median ground readings before and after (whole run if no drop)."""
    window = config["flight"]["ground_window_s"]
    t = table["t_rel_s"]
    if flight["detected"]:
        start = flight.get("carry_up_t_s") or flight["release_t_s"]
        landing = flight["landing_t_s"] + config["flight"]["landed_settle_s"]
        parts = {"ground before": (t <= start) & (t >= start - window),
                 "ground after": (t >= landing) & (t <= landing + window)}
    elif t.notna().any():
        parts = {f"first {window:.0f} s": t <= window,
                 f"last {window:.0f} s": t >= t.max() - window}
    else:
        parts = {"whole run": table.index == table.index}
    rows = []
    for name, mask in parts.items():
        for column, label, _ in QUANTITIES:
            values = table.loc[mask, column].dropna()
            rows.append({"period": name, "quantity": label,
                         "median": float(values.median()) if len(values) else np.nan,
                         "spread (std)": float(values.std()) if len(values) > 1 else np.nan,
                         "readings": len(values)})
    return pd.DataFrame(rows)


def figure(table, info, flight):
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), gridspec_kw={"width_ratios": [2.4, 1]})
    for (column, label, colour), (left, right) in zip(QUANTITIES, axes):
        for ax in (left, right):
            ax.grid(color="#e1e0d9")
            ax.ticklabel_format(useOffset=False)
        if table[column].isna().all():
            for ax in (left, right):
                ax.text(0.5, 0.5, "not measured", transform=ax.transAxes, ha="center")
            left.set_ylabel(label)
            continue
        left.plot(table["t_rel_s"], table[column], color=colour, linewidth=0.9)
        left.set_ylabel(label)
        if table["height_m"].notna().any():
            falling = table["phase"].isin(["release", "descent", "landed"]) & (
                table["t_rel_s"] <= flight["landing_t_s"])
            right.plot(table.loc[falling, column], table.loc[falling, "height_m"], "o",
                       color=colour, markersize=4)
            right.set_ylabel("height (m)")
        else:
            right.text(0.5, 0.5, "no descent", transform=right.transAxes, ha="center")
    axes[2, 0].set_xlabel("time since first packet (s)")
    axes[0, 1].set_title("during descent", fontsize=10)
    fig.suptitle(f"Run {info['run_id']}: environment. Changes during a drop are sensor "
                 "behaviour, not an atmospheric profile.", fontsize=11)
    fig.tight_layout(rect=(0, 0.01, 1, 0.96))
    return fig


def run_environment(table, info, flight, config):
    power, notes, files = load_power(config["paths"]["power"], config["aoi"]["lon"])
    context = power_context(table, power, config)
    table_baselines = baselines(table, flight, config)
    recorder = Recorder(config, [*info["inputs"], *files],
                        {"environment": config["environment"], "flight": config["flight"]})
    run = info["run_id"]
    recorder.figure(figure(table, info, flight), "figures", run, "environment.png")
    lines = [f"# Environment: run {info['run_id']}", "", f"- Code version: {recorder.version}", "",
             "## Baselines", "", markdown_table(table_baselines, 2), "",
             "## Reference instruments", ""]
    log = info["flight_log"]
    for key, column, unit in [("reference_temperature_c", "temp_c", "°C"),
                              ("reference_pressure_hpa", "pressure_hpa", "hPa")]:
        if log.get(key) is None or table[column].isna().all():
            lines.append(f"- {key}: not measured")
        else:
            first = table_baselines.iloc[:3]
            value = first.loc[first["quantity"].str.contains(
                "temperature" if column == "temp_c" else "pressure"), "median"].item()
            lines.append(f"- {key}: reference {log[key]} {unit}, CanSat ground {value:.2f} "
                         f"{unit}, difference {value - float(log[key]):+.2f} {unit}")
    lines += ["", "## NASA POWER (context only; grid cell is tens of km wide)", ""]
    lines += [f"- {n}" for n in notes]
    if context is None:
        lines.append("- Not measured: no POWER export covering this run in data/raw/power.")
    else:
        lines += [f"- {k}: {'not measured' if v is None else v}" for k, v in context.items()]
    lines += ["", "The DHT11 is slow and inaccurate and the expected temperature change over a "
              "tower drop is under 1 °C.", ""]
    recorder.text("\n".join(lines), "tables", run, "environment.md")
    return {"baselines": table_baselines, "power": context}, recorder.written
