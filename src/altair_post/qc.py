"""Quality control: add flag columns and write a summary. Nothing is deleted."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .flight import detect_drop
from .provenance import write_meta

IMU_ACCEL = ["ax_g", "ay_g", "az_g"]
IMU_GYRO = ["gx_dps", "gy_dps", "gz_dps"]
# Sensors every build carries. Thermal camera and magnetometer are optional and
# never make a row "missing".
CORE = ["temp_c", "rh_pct", "pressure_hpa", *IMU_ACCEL, *IMU_GYRO]
FLAGS = ["flag_gap", "flag_missing", "flag_no_fix", "flag_imu_limit", "flag_range",
         "flag_supply"]


def supply_column(table):
    return "rail_5v" if table["rail_5v"].notna().any() else "battery_v"


def add_flags(table, config):
    table = table.copy()
    qc, imu = config["qc"], config["imu"]
    # A gap is flagged on the first row after it.
    table["flag_gap"] = table["t_rel_s"].diff() > qc["gap_s"]
    table["flag_missing"] = table[CORE].isna().any(axis=1)
    table["flag_no_fix"] = table["lat"].isna() | table["lon"].isna()
    fraction = imu["limit_fraction"]
    table["flag_imu_limit"] = (
        (table[IMU_ACCEL].abs() >= fraction * imu["accel_range_g"]).any(axis=1)
        | (table[IMU_GYRO].abs() >= fraction * imu["gyro_range_dps"]).any(axis=1))
    out_of_range = pd.Series(False, index=table.index)
    for column, (low, high) in qc["ranges"].items():
        out_of_range |= (table[column] < low) | (table[column] > high)
    table["flag_range"] = out_of_range
    supply = pd.to_numeric(table[supply_column(table)], errors="coerce")
    # round() so that a step of exactly the threshold is not flagged by float noise
    table["flag_supply"] = supply.diff().abs().round(6) > qc["supply_jump_v"]
    return table


def packet_delivery(table, info):
    """Exact only when radio packets carry a counter."""
    counter = pd.to_numeric(table["packet_id"], errors="coerce").dropna()
    if info["source"] == "sd_log":
        return {"fraction": None, "text": "not measured (onboard log only; the radio "
                                          "comparison is built in milestone 4)"}
    if counter.empty:
        return {"fraction": None, "text": "not measurable (no packet counter)"}
    received, expected = counter.nunique(), int(counter.max() - counter.min() + 1)
    if expected < received:
        return {"fraction": None, "text": "not measurable (counter is inconsistent)"}
    return {"fraction": received / expected,
            "text": f"{received} of {expected} packets ({100 * received / expected:.1f}%), "
                    "counted between the first and last packet received"}


def summarise(table, info, config):
    intervals = table["t_rel_s"].diff().dropna()
    timed = not intervals.empty
    return {
        "rows": len(table),
        "duration_min": table["t_rel_s"].max() / 60 if timed else None,
        "median_interval_s": intervals.median() if timed else None,
        "max_interval_s": intervals.max() if timed else None,
        "gaps": int(table["flag_gap"].sum()) if timed else None,
        "empty": {c: int(table[c].isna().sum()) for c in
                  [*CORE, "lat", "lon", "rssi", "snr"]},
        "ranges": {c: (table[c].min(), table[c].max()) if table[c].notna().any() else None
                   for c in ["temp_c", "rh_pct", "pressure_hpa", "alt_firmware_m",
                             "rail_5v"]},
        "flags": {f: int(table[f].sum()) for f in FLAGS},
        "drop": detect_drop(table, config),
        "delivery": packet_delivery(table, info),
    }


def _shown(value, form="{:.2f}"):
    return "not measured" if value is None else form.format(value)


def _count(value, reason):
    return f"not measured ({reason})" if value is None else str(value)


def report_text(s, info, config, version):
    drop = s["drop"]
    if drop["detected"] is None:
        drop_text = drop["reason"]
    else:
        drop_text = (("drop detected" if drop["detected"] else "no drop detected")
                     + f" (largest fall {drop['largest_fall_m']:.2f} m; {drop['reason']})")
    lines = [
        f"# QC summary: run {info['run_id']}", "",
        f"- Source: {info['source']}",
        f"- Inputs: {', '.join(p.name for p in info['inputs'])}",
        f"- Code version: {version}",
        f"- Parameters: gap > {config['qc']['gap_s']} s; supply jump > "
        f"{config['qc']['supply_jump_v']} V; IMU limit at "
        f"{config['imu']['limit_fraction']:.0%} of ±{config['imu']['accel_range_g']} g / "
        f"±{config['imu']['gyro_range_dps']} °/s", "",
        "## Timing", "",
        f"- Rows: {s['rows']}",
        f"- Duration: {_shown(s['duration_min'], '{:.1f}')} min",
        f"- Median interval: {_shown(s['median_interval_s'], '{:.3f}')} s",
        f"- Longest interval: {_shown(s['max_interval_s'], '{:.3f}')} s",
        f"- Gaps over {config['qc']['gap_s']} s: {_count(s['gaps'], 'no timestamps')}",
        f"- Unreadable lines skipped: {info['skipped_lines']}", "",
        "## Results", "",
        f"- Drop: {drop_text}",
        f"- Packet delivery: {s['delivery']['text']}",
        f"- Images listed by the session: {_count(info['session_images'], 'no session file')}",
        f"- Image files in run folder: {_count(info['image_files'], 'no images folder')}",
        f"- Thumbnails received: {_count(info['thumbnail_files'], 'no thumbnails folder')}",
        f"- Thermal frames: {_count(info['thermal_files'], 'no thermal data in this run')}",
    ]
    if info["session_packets"] is not None:
        lines.append(f"- Packets listed by the session: {info['session_packets']} "
                     f"(rows read: {s['rows']})")
    lines += ["", "## Measured ranges", "", "| Quantity | Minimum | Maximum |",
              "|---|---|---|"]
    for name, limits in s["ranges"].items():
        low, high = limits if limits else (None, None)
        lines.append(f"| {name} | {_shown(low)} | {_shown(high)} |")
    lines += ["", "## Empty values", "", "| Column | Empty rows |", "|---|---|"]
    lines += [f"| {c} | {n} of {s['rows']} |" for c, n in s["empty"].items()]
    lines += ["", "## Flags", "", "| Flag | Rows flagged |", "|---|---|"]
    lines += [f"| {f} | {_count(None if f == 'flag_gap' and s['gaps'] is None else n, 'no timestamps')} |"
              for f, n in s["flags"].items()]
    lines += ["", "Notes: rail_5v is the Nano 5 V rail, not the battery. Firmware "
              "altitude is referenced to 1013.25 hPa, so it is not height above "
              "ground. After its first fix the GPS holds the last position, which "
              "these flags cannot detect.", ""]
    return "\n".join(lines)


BLUE, ORANGE, INK, GRID = "#2a78d6", "#eb6834", "#52514e", "#e1e0d9"


def timeline_plot(table, info, config, version, path):
    """One panel per quantity (one y axis each), sharing the time axis."""
    timed = table["t_rel_s"].notna().any()
    x = table["t_rel_s"] / 60 if timed else table.index.to_series()
    supply = supply_column(table)
    panels = [("pressure_hpa", "Pressure (hPa)"),
              ("alt_firmware_m", "Firmware altitude (m)\nref. 1013.25 hPa"),
              ("temp_c", "Temperature (°C)"),
              ("rh_pct", "Humidity (% RH)"),
              (supply, "5 V rail (V)" if supply == "rail_5v" else "Battery (V)"),
              ("interval", "Packet interval (s)")]
    values = table.assign(interval=table["t_rel_s"].diff())
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 11), sharex=True)
    for ax, (column, label) in zip(axes, panels):
        y = pd.to_numeric(values[column], errors="coerce")
        if y.notna().any():
            ax.plot(x, y, color=BLUE, linewidth=1)
        else:
            ax.text(0.5, 0.5, "not measured", transform=ax.transAxes, ha="center",
                    va="center", color=INK)
            ax.set_yticks([])
        ax.set_ylabel(label, color=INK, fontsize=9)
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.grid(color=GRID, linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK, labelsize=8)
    gaps = values["flag_gap"]
    if gaps.any():
        axes[-1].plot(x[gaps], values.loc[gaps, "interval"], "o", color=ORANGE,
                      markersize=3, label=f"gap over {config['qc']['gap_s']} s "
                                          f"({int(gaps.sum())})")
        axes[-1].legend(frameon=False, fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Time since first packet (min)" if timed
                        else "Row number (no timestamps)", color=INK)
    start = table["time_local"].min()
    when = f", starts {start:%d %b %Y %H:%M} Bahrain time" if pd.notna(start) else ""
    fig.suptitle(f"QC timeline: run {info['run_id']}{when}", fontsize=11)
    fig.text(0.01, 0.005, f"Input: {info['inputs'][0].name} ({info['source']}); "
                          f"code {version}", fontsize=7, color=INK)
    fig.tight_layout(rect=(0, 0.015, 1, 0.98))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def run_qc(table, info, config):
    """Flag the table and write qc_summary.md and the timeline plot."""
    table = add_flags(table, config)
    summary = summarise(table, info, config)
    parameters = {"qc": config["qc"], "imu": config["imu"], "flight": config["flight"]}

    tables = config["paths"]["tables"] / info["run_id"]
    figures = config["paths"]["figures"] / info["run_id"]
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    report, figure = tables / "qc_summary.md", figures / "qc_timeline.png"

    meta = write_meta(report, info["inputs"], parameters, config)
    report.write_text(report_text(summary, info, config, meta["code_version"]))
    timeline_plot(table, info, config, meta["code_version"], figure)
    write_meta(figure, info["inputs"], parameters, config)
    return table, summary, [report, figure]
