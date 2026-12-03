"""Success criteria: target, measured value, status and evidence."""

import json

import numpy as np
import pandas as pd

from .contracts import CSV_COLUMNS, STATUSES
from .outputs import Recorder, markdown_table

MET, NOT_MET, UNKNOWN = STATUSES


def row(identifier, criterion, target, status, measured="", evidence="", reason=""):
    return dict(zip(CSV_COLUMNS["scorecard.csv"],
                    [identifier, criterion, target, measured, status, evidence, reason]))


def judge(ok):
    return MET if ok else NOT_MET


def image_rows(results, req):
    rows, images, flight = [], results.get("images"), results.get("flight")
    run = results.get("run_id")
    index = images["index"] if images else None
    title = ("S1", "Image acquisition", f"{req['images_per_s']:g} images/s during descent")
    rate = images["rate"] if images else {"value": None, "reason": "no run processed"}
    if rate["value"] is None:
        rows.append(row(*title, UNKNOWN, reason=rate["reason"]))
    else:
        rows.append(row(*title, judge(rate["value"] >= req["images_per_s"]),
                        f"{rate['value']:.2f} images/s ({rate['count']} images)",
                        f"outputs/tables/{run}/image_index.csv"))
    title = ("S2", "Image storage and metadata",
             f"at least {req['metadata_share']:.0%} with timestamp and altitude")
    if index is None or index.empty:
        rows.append(row(*title, UNKNOWN, reason="no images"))
    else:
        share = float(((index["time_utc"] != "") & index["height_m"].notna()).mean())
        reason = "" if flight["detected"] else "height needs a detected drop"
        status = judge(share >= req["metadata_share"]) if flight["detected"] else UNKNOWN
        rows.append(row(*title, status, f"{share:.0%} of {len(index)} images" if flight["detected"] else "",
                        f"outputs/tables/{run}/image_index.csv", reason))
    return rows


def thermal_row(results, req):
    title = ("S3", "Thermal imaging", f"at least {req['thermal_frames']} valid frames")
    thermal = results.get("thermal") or {"valid_frames": None, "reason": "no run processed"}
    if thermal["valid_frames"] is None:
        return row(*title, UNKNOWN, reason=thermal["reason"])
    return row(*title, judge(thermal["valid_frames"] >= req["thermal_frames"]),
               f"{thermal['valid_frames']} valid frames", f"outputs/tables/{results['run_id']}/thermal.md")


def sampling(table, flight):
    """Complete readings per second, over the descent if there is one."""
    data, where = table.dropna(subset=["t_rel_s"]), "whole run (no drop)"
    if flight["detected"]:
        data = data[data["t_rel_s"].between(flight["release_t_s"], flight["landing_t_s"])]
        where = "during descent"
    if len(data) < 2:
        return None
    duration = data["t_rel_s"].max() - data["t_rel_s"].min()
    complete = data[["temp_c", "rh_pct", "pressure_hpa"]].notna().all(axis=1)
    intervals = data["t_rel_s"].diff().dropna()
    return {"rate": float(max(complete.sum() - 1, 0) / duration),
            "share_within": float((intervals <= 1.0).mean()), "where": where,
            "empty": {c: int(data[c].isna().sum()) for c in ["temp_c", "rh_pct", "pressure_hpa"]},
            "rows": len(data)}


def environment_row(results, req):
    title = ("S4", "Environmental monitoring",
             f"at least {req['readings_per_s']:g} reading/s of temperature, humidity and pressure")
    if "table" not in results:
        return row(*title, UNKNOWN, reason="no run processed")
    found = sampling(results["table"], results["flight"])
    if found is None:
        return row(*title, UNKNOWN, reason="no timed readings")
    names = {"temp_c": "temperature", "rh_pct": "humidity", "pressure_hpa": "pressure"}
    empty = ", ".join(f"{names[k]} empty in {v} of {found['rows']} readings"
                      for k, v in found["empty"].items() if v)
    return row(*title, judge(found["rate"] >= req["readings_per_s"]),
               f"{found['rate']:.2f} complete readings/s; {found['share_within']:.0%} of intervals "
               f"within 1 s; {found['where']}",
               f"outputs/tables/{results['run_id']}/qc_summary.md", empty)


def link_row(results, req, info):
    title = ("S5", "Telemetry and images",
             f"at least {req['packet_share']:.0%} of packets and {req['thumbnails']} thumbnails")
    if "link" not in results:
        return row(*title, UNKNOWN, reason="no run processed")
    delivery, thumbs = results["link"], info["thumbnail_files"]
    parts = [None if delivery["value"] is None else delivery["value"] >= req["packet_share"],
             None if thumbs is None else thumbs >= req["thumbnails"]]
    status = NOT_MET if False in parts else UNKNOWN if None in parts else MET
    shown = (f"packets {'not measured' if delivery['value'] is None else f'{delivery['value']:.0%}'}; "
             f"thumbnails {'not measured' if thumbs is None else thumbs}")
    reason = "" if delivery["value"] is not None else delivery["reason"]
    return row(*title, status, shown, f"outputs/tables/{results['run_id']}/link.md", reason)


def classification_row(results, req):
    title = ("S6", "Image classification",
             f"at least {req['image_categories']} categories: water, artificial land, vegetation")
    surfaces = results.get("surfaces")
    evaluation = surfaces.get("evaluation") if surfaces else None
    if not evaluation:
        reason = ("no drop images classified" if not surfaces or not surfaces["maps"] else
                  "images classified by colour rules only; no hand labels to test them")
        return row(*title, UNKNOWN, reason=reason)
    f1 = evaluation["forest"]["f1"]
    good = [n for n, v in [("water", 1), ("artificial", 2), ("vegetation", 4)]
            if np.isfinite(f1[v]) and f1[v] > 0]
    return row(*title, judge(len(good) >= req["image_categories"]),
               f"{len(good)} categories recognised: {', '.join(good) or 'none'}",
               f"outputs/tables/{results['run_id']}/surface_accuracy.md",
               "too few labelled images for firm numbers" if evaluation["too_few"] else "")


def satellite_row(config, req):
    title = ("S7", "Multispectral analysis",
             f"compare at least {req['satellite_datasets']} historical satellite datasets")
    path = config["paths"]["tables"] / "satellite" / "change_summary.json"
    if not path.exists():
        return row(*title, UNKNOWN, reason="run: python -m altair_post change")
    summary = json.loads(path.read_text())
    count = len(summary["scenes"])
    note = "" if summary["epochs_approved"] else "epochs are provisional"
    if not summary["human_labels"]:
        note = "; ".join(filter(None, [note, "accuracy not yet measured with human labels"]))
    spans = " and ".join(f"{a}-{b}" for a, b in summary["epochs"].values())
    return row(*title, judge(count >= req["satellite_datasets"]),
               f"{count} Landsat epochs compared ({spans})",
               "outputs/tables/satellite/change_summary.md", note)


def descent_row(results, req):
    low, high = req["pdr_descent_ms"]
    title = ("R1", "Descent rate (PDR)", f"{low:g} to {high:g} m/s")
    if "flight" not in results:
        return row(*title, UNKNOWN, reason="no run processed")
    rate = results["flight"]["descent_rate"]
    if rate["value"] is None:
        return row(*title, UNKNOWN, reason=rate["reason"])
    return row(*title, judge(low <= rate["value"] <= high),
               f"{rate['value']:.2f} ± {rate['uncertainty']:.2f} m/s ({rate['n']} samples)",
               f"outputs/tables/{results['run_id']}/flight_summary.md",
               f"MCR parachute estimate is {req['mcr_parachute_estimate_ms']} m/s, which disagrees")


def build(results, config):
    req = config["requirements"]
    info = results.get("info")
    rows = [*image_rows(results, req), thermal_row(results, req), environment_row(results, req),
            link_row(results, req, info), classification_row(results, req),
            satellite_row(config, req), descent_row(results, req)]
    return pd.DataFrame(rows, columns=CSV_COLUMNS["scorecard.csv"])


def run_scorecard(results, config):
    table = build(results, config)
    info = results.get("info")
    recorder = Recorder(config, info["inputs"] if info else [], {"requirements": config["requirements"]})
    run = results.get("run_id") or "satellite"
    recorder.table(table, "tables", run, "scorecard.csv")
    recorder.text(f"# Scorecard: {run}\n\nCode version {recorder.version}\n\n"
                  + markdown_table(table) + "\n", "tables", run, "scorecard.md")
    return table, recorder.written
