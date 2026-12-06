"""Write a small, obviously SYNTHETIC dashboard export for tests.

    python tests/make_dashboard_fixture.py <folder>
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from altair_post import contracts as C  # noqa: E402
from altair_post.export import Builder, validate, write_png  # noqa: E402
from synthetic import synthetic_drop  # noqa: E402


def classes(split, size=60):
    image = np.full((size, size), C.CLASS_IDS["water"], np.uint8)
    image[:, :split] = C.CLASS_IDS["built_up"]
    image[:10, :split] = C.CLASS_IDS["bare_reclaimed"]
    image[-10:, :split] = C.CLASS_IDS["vegetation"]
    return image


def make_fixture(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = Builder(folder)

    for aoi in ("study", "control"):
        for epoch, split in [("before", 20), ("after", 40)]:
            for kind in ("classes", "true_colour"):
                name = f"maps/{aoi}_{epoch}_{kind}.png"
                image = classes(split)
                write_png(out.path(name), image if kind == "classes"
                          else np.dstack([image * 40] * 3))
                out.maps.append({"id": f"{aoi}_{epoch}_{kind}", "file": name, "kind": kind,
                                 "aoi": aoi, "epoch": epoch, "epoch_label": f"synthetic {epoch}",
                                 "sensor": "Synthetic", "scene_dates": ["2000-01-01"],
                                 "pixel_size_m": 30, "crs": "EPSG:32639",
                                 "bounds_latlon": [[26.0, 50.0], [26.1, 50.1]]})
    # a SYNTHETIC stand-in for the 10 m photo on the first page
    write_png(out.path("maps/study_current_true_colour.png"),
              np.dstack([classes(30) * 40] * 3))
    out.maps.append({"id": "study_current_true_colour", "file": "maps/study_current_true_colour.png",
                     "kind": "true_colour", "aoi": "study_10m", "epoch": "current",
                     "epoch_label": "synthetic", "sensor": "Synthetic", "scene_dates": ["2000-01-01"],
                     "pixel_size_m": 10, "crs": "EPSG:32639",
                     "bounds_latlon": [[26.0, 50.0], [26.1, 50.1]]})
    out.json("maps/index.json", out.maps)
    out.csv("area_timeseries.csv", pd.DataFrame(
        [{"aoi": a, "year": y, "sensor": "Synthetic", "months": "8 9 10", "class": n,
          "area_ha": 100 + 10 * i + y - 2000, "fraction": 0.25, "ci_low": 95 + 10 * i + y - 2000,
          "ci_high": 105 + 10 * i + y - 2000, "n_scenes": 3}
         for a in ("study", "control") for y in (2000, 2001, 2002)
         for i, n in enumerate(list(C.CLASS_IDS)[:4])]))
    out.csv("change_matrix.csv", pd.DataFrame(
        [{"aoi": a, "from_epoch": "synthetic before", "to_epoch": "synthetic after",
          "from_class": "water", "to_class": n, "area_ha": 10, "ci_low": 8, "ci_high": 12}
         for a in ("study", "control") for n in ("built_up", "bare_reclaimed")]))
    out.csv("accuracy.csv", pd.DataFrame(
        [{"epoch": "2000", "method": "synthetic", "class": "water", "precision": 0.5,
          "recall": 0.5, "f1": 0.5, "support": 10, "overall_accuracy": 0.5, "kappa": 0.1,
          "reference": "worldcover"}]))
    out.csv("scorecard.csv", pd.DataFrame(
        [{"id": "S1", "criterion": "Synthetic criterion", "target": "synthetic",
          "measured": "", "status": "not measured", "evidence": "", "reason": "synthetic"}]))

    table, truth = synthetic_drop()
    start = pd.to_datetime(table["time"], utc=True)
    telemetry = pd.DataFrame({c: np.nan for c in C.TELEMETRY_COLUMNS}, index=table.index)
    telemetry["run_id"] = "SYNTHETIC"
    telemetry["time_utc"] = table["time"]
    telemetry["time_local"] = start.dt.tz_convert("Asia/Bahrain").map(lambda t: t.isoformat())
    telemetry["temp_c"], telemetry["pressure_hpa"] = table["temperature"], table["pressure"]
    telemetry["height_m"] = np.linspace(100, 0, len(table))
    telemetry.to_csv(out.path("telemetry.csv"), index=False)
    release = start.iloc[0] + pd.Timedelta(seconds=truth["release_t_s"])
    landing = start.iloc[0] + pd.Timedelta(seconds=truth["landing_t_s"])
    stamp = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    out.json("flight.json", {
        "run_id": "SYNTHETIC", "kind": "drop", "flight_detected": True, "detection_method": "auto",
        "start_utc": stamp(start.iloc[0]), "end_utc": stamp(start.iloc[-1]),
        "release_utc": stamp(release), "landing_utc": stamp(landing),
        "release_height_m": {"value": 100.0, "uncertainty": 0.5, "reason": None},
        "descent_rate_ms": {"value": 7.0, "uncertainty": 0.2, "n": 12, "reason": None},
        "packets_received": len(table), "packet_delivery": {"value": None, "reason": "synthetic"},
        "notes": []})
    photos = []
    for i in range(3):
        for kind, value in [("images", 90), ("thumbs", 90)]:
            write_png(out.path(f"{kind}/s{i}.jpg"), np.full((48, 64, 3), value + 40 * i, np.uint8))
        write_png(out.path(f"overlays/s{i}.png"), classes(30, 48))
        photos.append({"file": f"images/s{i}.jpg", "thumb": f"thumbs/s{i}.jpg",
                       "class_overlay": f"overlays/s{i}.png",
                       "time_utc": stamp(release + pd.Timedelta(seconds=i)),
                       "time_source": "synthetic", "time_uncertainty_s": 0.5,
                       "height_m": 90.0 - 7 * i, "height_uncertainty_m": 3.5, "kept": True,
                       "reject_reason": None, "thumbnail_received": True})
    out.json("images.json", photos)
    panels = []
    for source, size in [("cansat", 0.5), ("sentinel2", 10), ("landsat", 30)]:
        name = f"scales/p1_{source}.png"
        write_png(out.path(name), classes(30))
        panels.append({"label": f"Synthetic {source}", "resolution_m": size, "file": name,
                       "source": source})
    out.json("scales/index.json", [{"id": "p1", "caption": "Synthetic patch", "panels": panels}])
    out.csv("scales/fractions.csv", pd.DataFrame(
        [{"patch_id": "p1", "resolution_m": size, "source": source, "class": n, "fraction": 0.2}
         for source, size in [("cansat", 0.5), ("sentinel2", 10), ("landsat", 30)]
         for n in C.CLASS_IDS]))
    out.json("manifest.json", {"schema_version": C.SCHEMA_VERSION,
                               "built_at": "2000-01-01T00:00:00Z", "git_commit": "synthetic",
                               "data_kind": "synthetic", "run_id": "SYNTHETIC",
                               "files": [f for f in out.files if f != "manifest.json"]})
    validate(folder)
    return folder


if __name__ == "__main__":
    print(make_fixture(sys.argv[1]))
