"""Write outputs/dashboard/ in the format of contracts.py.

Everything is built in a temporary folder, checked, then swapped in, so a
dashboard never reads half-written files. Only existing results are written.
"""

import json
import re
import shutil
from datetime import datetime, timezone

import cv2
import numpy as np
import pandas as pd
from rasterio.warp import transform_bounds

from . import contracts as C
from .outputs import clean
from .provenance import file_record, git_commit
from .satellite.classify import CLASS_KEYS
from .satellite.grid import aoi_bounds, make_grid
from .satellite.shoreline import to_lonlat

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


class Builder:
    def __init__(self, folder):
        self.folder, self.files, self.maps = folder, [], []

    def path(self, name):
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        self.files.append(name)
        return path

    def csv(self, name, frame):
        frame = frame.reindex(columns=C.CSV_COLUMNS[name])
        frame.to_csv(self.path(name), index=False)

    def json(self, name, data):
        self.path(name).write_text(json.dumps(clean(data), indent=1) + "\n")


def latlon_bounds(bounds, crs):
    west, south, east, north = transform_bounds(crs, "EPSG:4326", *bounds)
    return [[round(south, 6), round(west, 6)], [round(north, 6), round(east, 6)]]


def write_png(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"could not write {path}")


# ---------------------------------------------------------------- satellite

def satellite_maps(out, config, summary, aoi="study", area=None):
    """area: the config of the study or control area, which fixes the pixel grid."""
    area = area or config
    prefix = "" if aoi == "study" else f"{aoi}_"
    primary = config["analysis"]["primary_method"]
    grid = make_grid(area, "landsat")
    maximum = config["satellite"]["quicklook_max_reflectance"]
    for key, years in summary["epochs"].items():
        classes = config["paths"]["maps"] / f"{prefix}classes_{primary}_{key}.npz"
        composite = config["paths"]["maps"] / f"{prefix}composite_{key}.npz"
        if not classes.exists() or not composite.exists():
            continue
        values = np.load(composite)["composite"]
        rgb = np.dstack([values[0], values[1], values[2]]) / maximum  # blue, green, red
        images = {"classes": np.load(classes)["classes"],
                  "true_colour": (np.nan_to_num(np.clip(rgb, 0, 1), nan=1.0) * 255).astype(np.uint8)}
        state = "" if summary["epochs_approved"] else " (provisional)"
        for kind, image in images.items():
            identifier = f"{aoi}_{key}_{kind}"
            write_png(out.path(f"maps/{identifier}.png"), image)
            out.maps.append({"id": identifier, "file": f"maps/{identifier}.png", "kind": kind,
                             "aoi": aoi, "epoch": key,
                             "epoch_label": f"{years[0]}–{years[1]}{state}", "sensor": "Landsat",
                             "scene_dates": summary["scene_dates" if aoi == "study" else "control_scene_dates"][key],
                             "pixel_size_m": grid.resolution, "crs": config["crs"],
                             "bounds_latlon": latlon_bounds(grid.bounds, config["crs"])})


def current_picture(out, config):
    """A true-colour Sentinel-2 photo of the study area for the dashboard's first page.

    Median of the screened clear scenes of the chosen years, so that clouds and
    passing ships drop out. It is stretched for looking at, not for measuring.
    """
    from .satellite.stacks import Archive

    settings = config["dashboard_picture"]
    sensor = settings["sensor"]
    stack = Archive.from_disk(config).stack(sensor, settings["years"])
    if stack is None:
        return
    blue, green, red = stack.composite()[:3]
    rgb = np.dstack([red, green, blue])
    seen = np.isfinite(rgb).all(axis=2)
    if not seen.any():
        return
    low, high = np.percentile(rgb[seen], [settings["low_percentile"],
                                          settings["high_percentile"]])
    shown = np.clip((np.nan_to_num(rgb, nan=high) - low) / (high - low), 0, 1)
    shown = shown ** settings["gamma"]
    grid = make_grid(config, sensor)
    write_png(out.path("maps/study_current_true_colour.png"),
              (shown[:, :, ::-1] * 255).astype(np.uint8))  # OpenCV writes blue, green, red
    out.maps.append({
        "id": "study_current_true_colour", "file": "maps/study_current_true_colour.png",
        "kind": "true_colour", "aoi": "study_10m", "epoch": "current",
        "epoch_label": f"{settings['years'][0]}\u2013{settings['years'][1]}",
        "sensor": "Sentinel-2", "scene_dates": stack.dates, "pixel_size_m": grid.resolution,
        "crs": config["crs"], "bounds_latlon": latlon_bounds(grid.bounds, config["crs"])})


def satellite(out, config, inputs):
    tables = config["paths"]["tables"] / "satellite"
    summary_path = tables / "change_summary.json"
    if not summary_path.exists():
        return None
    summary = json.loads(summary_path.read_text())
    inputs.append(summary_path)
    satellite_maps(out, config, summary)
    current_picture(out, config)
    chosen = next((c for c in config["control_candidates"]
                   if c["name"] == summary["control_area"]), None)
    if chosen:
        satellite_maps(out, config, summary, "control", {**config, "aoi": chosen})
    if out.maps:
        out.json("maps/index.json", out.maps)

    by_class = tables / "area_by_class.csv"
    if by_class.exists():
        series = pd.read_csv(by_class)
        extra = tables / "control_area_by_class.csv"
        if chosen and extra.exists():
            series = pd.concat([series, pd.read_csv(extra)])
        out.csv("area_timeseries.csv", series)
    primary = summary["primary_method"]
    matrix = tables / f"change_matrix_{primary}.csv"
    if matrix.exists():
        frame = pd.read_csv(matrix)
        frame["from_class"] = frame["from_class"].map(CLASS_KEYS)
        frame["to_class"] = frame["to_class"].map(CLASS_KEYS)
        epochs = {k: f"{v[0]}-{v[1]}" for k, v in summary["epochs"].items()}
        frame = frame.assign(aoi="study")
        control = tables / "control_change_matrix.csv"
        if chosen and control.exists():
            extra = pd.read_csv(control)
            extra["from_class"] = extra["from_class"].map(CLASS_KEYS)
            extra["to_class"] = extra["to_class"].map(CLASS_KEYS)
            frame = pd.concat([frame, extra.assign(aoi="control")])
        out.csv("change_matrix.csv", frame.assign(from_epoch=epochs["before"],
                                                  to_epoch=epochs["after"]))
    accuracy = tables / "accuracy_by_class.csv"
    if accuracy.exists():
        out.csv("accuracy.csv", pd.read_csv(accuracy))
    shorelines = config["paths"]["maps"] / "shorelines.geojson"
    if shorelines.exists():
        shutil.copy(shorelines, out.path("shorelines.geojson"))
    return summary


def study_area(out, config):
    left, bottom, right, top = aoi_bounds(config)
    ring = np.array([[left, bottom], [right, bottom], [right, top], [left, top], [left, bottom]])
    out.json("aoi.geojson", {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": config["aoi"]["name"]},
         "geometry": {"type": "Polygon", "coordinates": [to_lonlat(ring, config["crs"])]}}]})


# ---------------------------------------------------------------- one run

def iso(value):
    return None if pd.isna(value) else value.isoformat(timespec="milliseconds")


def flight_json(results):
    table, flight, info = results["table"], results["flight"], results["info"]
    link = results["link"]
    rate = flight["descent_rate"]
    kind = info["flight_log"].get("kind") or ("drop" if flight["detected"] else "ground_test")
    notes = list(flight["notes"])
    if flight["detected"] is None:
        notes.append("whether this run contains a drop could not be measured")
    return {"run_id": info["run_id"], "kind": kind, "flight_detected": bool(flight["detected"]),
            "detection_method": flight["method"], "start_utc": iso(table["time_utc"].min()),
            "end_utc": iso(table["time_utc"].max()), "release_utc": flight["release_utc"],
            "landing_utc": flight["landing_utc"],
            "release_height_m": {k: flight["release_height_m"][k]
                                 for k in ("value", "uncertainty", "reason")},
            "descent_rate_ms": {k: rate[k] for k in ("value", "uncertainty", "n", "reason")},
            "packets_received": len(table) if info["source"] != "sd_log" else link["received"],
            "packet_delivery": {"value": link["value"], "reason": link["reason"]},
            "notes": notes}


def telemetry(out, table):
    frame = table[C.TELEMETRY_COLUMNS].copy()
    for column in ["time_utc", "time_local"]:
        frame[column] = frame[column].map(lambda t: "" if pd.isna(t) else t.isoformat(timespec="milliseconds"))
    frame.to_csv(out.path("telemetry.csv"), index=False)


def resized(image, width):
    if image.shape[1] <= width:
        return image
    return cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])),
                      interpolation=cv2.INTER_AREA)


def photos(out, config, results):
    images = results["images"]
    if not images["paths"]:
        return
    entries = []
    for path, row in zip(images["paths"], images["index"].to_dict("records")):
        picture = cv2.imread(str(path))
        entry = {k: row.get(k) for k in C.IMAGE_KEYS}
        entry.update({"file": None, "thumb": None, "class_overlay": None,
                      "time_utc": row["time_utc"] or None,
                      "reject_reason": row["reject_reason"] or None})
        if picture is not None:  # re-encoded copies carry no camera metadata
            for key, folder, width in [("file", "images", config["images"]["export_width_px"]),
                                       ("thumb", "thumbs", config["images"]["thumbnail_width_px"])]:
                name = f"{folder}/{path.stem}.jpg"
                write_png(out.path(name), resized(picture, width))
                entry[key] = name
        classes = results["surfaces"]["maps"].get(path.name)
        if classes is not None:
            entry["class_overlay"] = f"overlays/{path.stem}.png"
            write_png(out.path(entry["class_overlay"]), classes)
        entry["file"] = entry["file"] or None
        entries.append((path.name, entry))
    entries.sort(key=lambda p: (p[1]["time_utc"] is None, p[1]["time_utc"] or "", p[0]))
    out.json("images.json", [entry for _, entry in entries])


def cross_scale(out, config, results):
    patches, fraction_rows = [], []
    for patch in results["scales"]["patches"]:
        panels = []

        def panel(label, resolution, classes, source):
            name = f"scales/{patch['id']}_{source}_{resolution:g}.png"
            write_png(out.path(name), classes.astype(np.uint8))
            panels.append({"label": label, "resolution_m": resolution, "file": name,
                           "source": source})

        panel(f"CanSat, {patch['pixel_m']:.2f} m", round(patch["pixel_m"], 3), patch["classes"], "cansat")
        for resolution, (stack, covered, _) in patch["levels"].items():
            if resolution >= patch["pixel_m"]:
                panel(f"CanSat at {resolution:g} m", resolution,
                      np.where(covered, stack.argmax(axis=0) + 1, 0), "cansat")
        for source, size in [("sentinel2", 10), ("landsat", 30)]:
            part = patch["satellite"].get(source)
            if part:
                panel(f"{'Sentinel-2' if source == 'sentinel2' else 'Landsat'}, {size} m", size,
                      part[0], source)
        patches.append({"id": patch["id"], "caption": f"Photo {patch['file']}", "panels": panels})
        for record in patch["table"].to_dict("records"):
            fraction_rows.append({"patch_id": patch["id"], **record})
        for source, size in [("sentinel2", 10), ("landsat", 30)]:
            part = patch["satellite"].get(source)
            if part and (part[0] > 0).any():
                for name, value in C.CLASS_IDS.items():
                    fraction_rows.append({
                        "patch_id": patch["id"], "resolution_m": size, "source": source,
                        "class": name,
                        "fraction": float((part[0] == value).sum() / (part[0] > 0).sum())})
    if patches:
        out.json("scales/index.json", patches)
        out.csv("scales/fractions.csv", pd.DataFrame(fraction_rows))
    prints = results["scales"]["footprints"]
    if prints:
        out.json("footprints.geojson", {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"file": f["file"]},
             "geometry": {"type": "Polygon", "coordinates":
                          [to_lonlat(np.vstack([f["xy"], f["xy"][:1]]), config["crs"])]}}
            for f in prints]})


def validate(folder):
    """Raise ValueError if the exported folder breaks the contract or holds an email."""
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["data_kind"] not in C.DATA_KINDS:
        raise ValueError("manifest.json: bad data_kind")
    present = sorted(str(p.relative_to(folder)) for p in folder.rglob("*")
                     if p.is_file() and p.name != "manifest.json")
    if present != sorted(manifest["files"]):
        raise ValueError("manifest.json does not list exactly the files present")
    for name, columns in C.CSV_COLUMNS.items():
        if (folder / name).exists() and list(pd.read_csv(folder / name, nrows=0).columns) != columns:
            raise ValueError(f"{name}: wrong columns")
    for name, keys in C.JSON_KEYS.items():
        if (folder / name).exists() and not set(keys) <= set(json.loads((folder / name).read_text())):
            raise ValueError(f"{name}: missing keys")
    if (folder / "scorecard.csv").exists():
        if not set(pd.read_csv(folder / "scorecard.csv")["status"]) <= set(C.STATUSES):
            raise ValueError("scorecard.csv: bad status")
    sizes = {}
    if (folder / "maps/index.json").exists():
        for entry in json.loads((folder / "maps/index.json").read_text()):
            image = cv2.imread(str(folder / entry["file"]), cv2.IMREAD_UNCHANGED)
            if entry["kind"] == "classes" and (image.ndim != 2 or image.max() > 5):
                raise ValueError(f"{entry['file']}: class PNG must be one channel of 0 to 5")
            sizes.setdefault(entry["aoi"], set()).add((image.shape[:2], str(entry["bounds_latlon"])))
    if any(len(v) > 1 for v in sizes.values()):
        raise ValueError("before and after maps differ in size or extent")
    for path in folder.rglob("*"):
        if path.suffix in (".csv", ".json", ".geojson") and EMAIL.search(path.read_text()):
            raise ValueError(f"{path.name}: contains an email address")


def run_export(results, scorecard, config):
    target = config["paths"]["dashboard"]
    temporary = target.with_name(target.name + ".new")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    out, inputs = Builder(temporary), []
    study_area(out, config)
    satellite(out, config, inputs)
    out.csv("scorecard.csv", scorecard)
    run_id, kind = None, "real"
    if "info" in results:
        info = results["info"]
        run_id = info["run_id"]
        inputs += [p for p in info["inputs"] if p.name != config["ingest"]["session_file"]]
        if (config["paths"]["runs"] / run_id / "SYNTHETIC.json").exists():
            kind = "synthetic"
        out.json("flight.json", flight_json(results))
        telemetry(out, results["table"])
        photos(out, config, results)
        cross_scale(out, config, results)
    out.json("manifest.json", {
        "schema_version": C.SCHEMA_VERSION,
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit(config["_root"]), "data_kind": kind, "run_id": run_id,
        "files": [f for f in out.files if f != "manifest.json"],
        "inputs": [file_record(p, config["_root"]) for p in [*inputs, config["_file"]]]})
    validate(temporary)
    old = target.with_name(target.name + ".old")
    shutil.rmtree(old, ignore_errors=True)
    if target.exists():
        target.rename(old)
    temporary.rename(target)
    shutil.rmtree(old, ignore_errors=True)
    return target
