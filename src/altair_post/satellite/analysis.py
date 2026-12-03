"""Milestone-3 pipeline: train, find epochs, map change and write the results."""

import copy
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb

from ..outputs import Recorder, markdown_table
from . import change, validation
from .classify import (CLASS_KEYS, CLASSES, COLOURS, block_cross_validation, classify_forest,
                       new_forest, sample_training, scores, worldcover_labels)
from .fetch import cache_folder, download_all, search_all
from .grid import make_grid
from .preprocess import read_dn
from .report import build_log, scale_bar
from .shoreline import shorelines, to_lonlat, transects
from .stacks import Archive


def train(archive):
    """Method B: random forest from Sentinel-2 and WorldCover of the same year."""
    settings = archive.config["analysis"]["forest"]
    year = settings["training_year"]
    stack = archive.stack("sentinel2", (year, year))
    if stack is None or str(year) not in archive.covers:
        raise ValueError(f"training needs accepted Sentinel-2 scenes and WorldCover of {year}")
    labels = worldcover_labels(read_dn(archive.covers[str(year)])["map"])
    x, y, groups = sample_training(labels, stack.composite(), 10, settings)
    model = new_forest(settings).fit(x, y)
    model.n_jobs = 1  # small predictions are faster on one core
    held_out = scores(y, block_cross_validation(x, y, groups, settings))
    return model, held_out, stack


def confusion_frame(result):
    frame = pd.DataFrame(result["matrix"], columns=[f"map: {n}" for n in CLASSES.values()])
    frame.insert(0, "truth", list(CLASSES.values()))
    frame["F1"] = [result["f1"][c] for c in CLASSES]
    return frame


def run_classify(config):
    archive = Archive.from_disk(config)
    model, held_out, stack = train(archive)
    recorder = Recorder(config, [cache_folder(config) / "search.json", *archive.paths(stack.ids),
                                 archive.covers[str(config["analysis"]["forest"]["training_year"])]],
                        {"analysis": config["analysis"]})
    recorder.table(confusion_frame(held_out), "tables", "satellite", "forest_cross_validation.csv")
    return archive, model, held_out, recorder


# ---------------------------------------------------------------- figures

def class_image(class_map):
    image = np.zeros((*class_map.shape, 3))
    for value, colour in COLOURS.items():
        image[class_map == value] = to_rgb(colour)
    return image


def rgb_image(composite, maximum):
    image = np.dstack([composite[2], composite[1], composite[0]]) / maximum
    return np.nan_to_num(np.clip(image, 0, 1), nan=1.0)


def class_legend():
    names = {0: "not observed", **CLASSES}
    return [plt.Rectangle((0, 0), 1, 1, facecolor=COLOURS[v], edgecolor="black", linewidth=0.3,
                          label=names[v]) for v in names]


def epoch_title(name, years, stack):
    return f"{name} epoch {years[0]}–{years[1]}\nLandsat, {len(stack.ids)} scenes"


def maps_figure(config, epochs, stacks, composites, maps, method, flag):
    fig, axes = plt.subplots(2, 2, figsize=(10, 10.5))
    for column, key in enumerate(["before", "after"]):
        for row, image in enumerate([
                rgb_image(composites[key], config["satellite"]["quicklook_max_reflectance"]),
                class_image(maps[key])]):
            ax = axes[row, column]
            ax.imshow(image, interpolation="nearest")
            ax.set_title(epoch_title(key, epochs[key], stacks[key]), fontsize=10)
            ax.axis("off")
            scale_bar(ax, config["satellite"]["landsat"]["resolution_m"], image.shape[0])
    fig.legend(handles=class_legend(), loc="lower center", ncol=5, frameon=False)
    fig.suptitle(f"{config['aoi']['name']}: median image and classes "
                 f"(method: {method}){flag}", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return fig


def occurrence_figure(config, epochs, occurrence, flag):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    difference = occurrence["after"] - occurrence["before"]
    panels = [(occurrence["before"], f"water occurrence {epochs['before']}", "Blues", 0, 1),
              (occurrence["after"], f"water occurrence {epochs['after']}", "Blues", 0, 1),
              (difference, "after minus before", "PuOr", -1, 1)]
    for ax, (values, title, cmap, low, high) in zip(axes, panels):
        shown = ax.imshow(values, cmap=cmap, vmin=low, vmax=high, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        scale_bar(ax, config["satellite"]["landsat"]["resolution_m"], values.shape[0])
        fig.colorbar(shown, ax=ax, shrink=0.8, label="share of scenes that were water")
    fig.suptitle(f"{config['aoi']['name']}: Landsat water occurrence{flag}", fontsize=11)
    return fig


def shoreline_figure(config, composite, grid, lines, rows, flag):
    fig, ax = plt.subplots(figsize=(9, 8))
    left, bottom, right, top = grid.bounds
    ax.imshow(rgb_image(composite, config["satellite"]["quicklook_max_reflectance"]),
              extent=(left, right, bottom, top), interpolation="nearest")
    for key, colour in [("before", "#f0e442"), ("after", "#cc79a7")]:
        for i, line in enumerate(lines[key]):
            ax.plot(line[:, 0], line[:, 1], color=colour, linewidth=1.3,
                    label=f"shoreline, {key} epoch" if i == 0 else None)
    if rows:
        table = pd.DataFrame(rows)
        limit = max(table["movement_m"].abs().quantile(0.95), 1)
        points = ax.scatter(table["x"], table["y"], c=table["movement_m"], cmap="PuOr_r",
                            vmin=-limit, vmax=limit, s=14, edgecolor="black", linewidth=0.2)
        fig.colorbar(points, ax=ax, shrink=0.8,
                     label="net movement (m), positive = land advanced")
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.plot([left + 200, left + 1200], [bottom + 200] * 2, color="white", linewidth=4)
    ax.text(left + 200, bottom + 280, "1 km", color="white", fontsize=8)
    ax.set_xlabel("easting (m)")
    ax.set_ylabel("northing (m)")
    ax.ticklabel_format(useOffset=False, style="plain")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(f"{config['aoi']['name']}: shorelines and transects, "
                 f"{config['crs']}{flag}", fontsize=10)
    return fig


def series_figure(config, series, epochs, flag):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    minimum = config["analysis"]["min_scenes_per_year"]
    panels = [(axes[0], [("water_pct", "water", "#0072b2", "o")], "Water (% of observed area)"),
              (axes[1], [("built_bare_pct_forest", "forest", "#d55e00", "o"),
                         ("built_bare_pct_rules", "rules", "#009e73", "s")],
               "Built-up + bare/reclaimed (%)")]
    full = series.set_index("year").reindex(
        range(int(series["year"].min()), int(series["year"].max()) + 1))
    for ax, columns, label in panels:
        for column, name, colour, marker in columns:
            ax.plot(full.index, full[column], color=colour, linewidth=1.5, label=name)
            solid = full["scenes"] >= minimum
            few = (full["scenes"] > 0) & ~solid
            ax.plot(full.index[solid], full[column][solid], marker, color=colour, markersize=5)
            ax.plot(full.index[few], full[column][few], marker, color=colour, markersize=5,
                    markerfacecolor="white")
        for key, years in epochs.items():
            ax.axvspan(years[0] - 0.4, years[1] + 0.4, color="#52514e", alpha=0.08)
            ax.text(np.mean(years), 1.01, key, transform=ax.get_xaxis_transform(),
                    ha="center", fontsize=8)
        ax.set_ylabel(label, fontsize=9)
        ax.grid(color="#e1e0d9", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].set_xlabel(f"Year (months {config['satellite']['months']}); hollow marker = fewer "
                       f"than {minimum} scenes; line breaks = no data")
    fig.suptitle(f"{config['aoi']['name']}: yearly Landsat series{flag}", fontsize=11)
    return fig


# ---------------------------------------------------------------- one area

def compare_epochs(archive, model, epochs):
    """Everything computed for one area between the two epochs (Landsat only)."""
    config, settings = archive.config, archive.config["analysis"]
    grid = make_grid(config, "landsat")
    stacks = {k: archive.stack("landsat", years) for k, years in epochs.items()}
    empty = [k for k, s in stacks.items() if s is None]
    if empty:
        raise ValueError(f"{config['aoi']['name']}: no accepted Landsat scenes in epoch {empty}")
    composites = {k: s.composite() for k, s in stacks.items()}
    water = {k: s.water_map(settings["water_occurrence"]) for k, s in stacks.items()}
    result = {"grid": grid, "stacks": stacks, "composites": composites, "water": water,
              "occurrence": {k: s.occurrence() for k, s in stacks.items()}, "methods": {}}
    for method in change.METHODS:
        maps = {k: change.classify(method, composites[k], water[k], model, settings)
                for k in stacks}
        common = (maps["before"] > 0) & (maps["after"] > 0)
        areas = {k: change.areas(maps[k], common, grid.resolution) for k in maps}
        interval, cells = change.bootstrap(stacks, model, method, common, settings,
                                           grid.resolution)
        rows = []
        for name in [*CLASSES.values(), "built-up + bare/reclaimed"]:
            totals = {k: {**a, **change.groups(a)}[name] for k, a in areas.items()}
            values = [v for v, n in CLASSES.items() if n == name]
            edge = [change.boundary_error_ha(maps[k], v, common, grid.resolution)
                    for k in maps for v in values]
            if not values:  # the combined land group has its edge against water
                edge = [change.boundary_error_ha(maps[k], 1, common, grid.resolution) for k in maps]
            rows.append({"method": method, "class": name, "before_ha": totals["before"],
                         "after_ha": totals["after"],
                         "change_ha": totals["after"] - totals["before"],
                         "bootstrap_low_ha": interval[name][0],
                         "bootstrap_high_ha": interval[name][1],
                         "boundary_error_ha": float(np.hypot(*edge)),
                         "compared_area_ha": common.sum() * grid.resolution ** 2 / 10000})
        result["methods"][method] = {
            "maps": maps, "areas": pd.DataFrame(rows),
            "matrix": change.change_matrix(
                np.where(common, maps["before"], 0), np.where(common, maps["after"], 0),
                grid.resolution).assign(ci_low=cells[0], ci_high=cells[1])}
    return result


def control_area(config, candidate, model, epochs, refresh):
    """Same processing on a stretch of coast that was (we think) not reclaimed."""
    local = copy.deepcopy({k: v for k, v in config.items() if not k.startswith("_")})
    local.update({k: v for k, v in config.items() if k.startswith("_")})
    local["aoi"] = candidate
    local["satellite"]["coreg_box"] = None
    scenes = search_all(local, refresh=refresh)

    def wanted(scene):
        year = int(scene["datetime"][:4])
        if scene["sensor"] == "worldcover":
            return True
        if scene["sensor"] == "landsat":
            return any(a <= year <= b for a, b in epochs.values())
        return year == epochs["after"][1]

    scenes = [s for s in scenes if wanted(s)]
    failures = download_all(scenes, local)
    log, _, _ = build_log(scenes, failures, local, review=False)
    archive = Archive(local, log, scenes)
    return archive, compare_epochs(archive, model, epochs)


def save_control(recorder, archive, model, found, epochs, primary):
    """Maps and tables of the chosen control area, for the export."""
    for key in epochs:
        for name, arrays in [
                (f"control_classes_{primary}_{key}.npz", {"classes": found["methods"][primary]["maps"][key]}),
                (f"control_composite_{key}.npz", {"composite": found["composites"][key]})]:
            path = recorder.path("maps", name)
            np.savez_compressed(path, **arrays)
            recorder.done(path)
    recorder.table(found["methods"][primary]["matrix"], "tables", "satellite",
                   "control_change_matrix.csv")
    years = sorted({y for a, b in epochs.values() for y in range(a, b + 1)})
    recorder.table(change.yearly_classes(archive, model, years, "control"),
                   "tables", "satellite", "control_area_by_class.csv")
    return {k: s.dates for k, s in found["stacks"].items()}


# ---------------------------------------------------------------- everything

def accuracy_rows(config, result, epochs):
    rows = []
    for key, years in epochs.items():
        name = f"{years[0]}_{years[1]}"
        for method in change.METHODS:
            found = validation.accuracy(result["methods"][method]["maps"][key],
                                        result["grid"], config, name)
            base = {"epoch": key, "years": f"{years[0]}-{years[1]}", "method": method,
                    "reference": "human labels"}
            if found is None:
                rows.append({**base, "points": 0, "status": "not measured: no labels yet"})
                continue
            rows.append({**base, "points": found["points"], "status": "measured",
                         "overall": found["overall"], "kappa": found["kappa"],
                         "area_weighted_overall": found["area_weighted_overall"],
                         **{f"f1_{n}": found["f1"][c] for c, n in CLASSES.items()}})
    return rows


def class_scores(found, epoch, method, reference):
    matrix = found["matrix"]
    rows = []
    for i, (value, name) in enumerate(CLASSES.items()):
        mapped, truth = matrix[:, i].sum(), matrix[i].sum()
        rows.append({"epoch": epoch, "method": method, "class": CLASS_KEYS[name],
                     "precision": matrix[i, i] / mapped if mapped else np.nan,
                     "recall": matrix[i, i] / truth if truth else np.nan,
                     "f1": found["f1"][value], "support": found["support"][value],
                     "overall_accuracy": found["overall"], "kappa": found["kappa"],
                     "reference": reference})
    return rows


def per_class_rows(config, result, epochs, held_out):
    year = config["analysis"]["forest"]["training_year"]
    rows = class_scores(held_out, str(year), "forest", "worldcover")
    for key, years in epochs.items():
        for method in change.METHODS:
            found = validation.accuracy(result["methods"][method]["maps"][key], result["grid"],
                                        config, f"{years[0]}_{years[1]}")
            if found:
                rows += class_scores(found, key, method, "human_labels")
    return rows


def verdict(areas, controls, method):
    """H1 against H0 for one method, using the bootstrap and the control areas."""
    results = {}
    for name, sign in [("water", -1), ("built-up + bare/reclaimed", 1)]:
        row = areas[(areas["method"] == method) & (areas["class"] == name)].iloc[0]
        share = 100 * row["change_ha"] / row["compared_area_ha"]
        interval = (row["bootstrap_low_ha"], row["bootstrap_high_ha"])
        noise = [abs(100 * c["change_ha"] / c["compared_area_ha"]) for c in controls
                 if c["method"] == method and c["class"] == name]
        limit = max([100 * row["boundary_error_ha"] / row["compared_area_ha"], *noise])
        excludes_zero = interval[1] < 0 if sign < 0 else interval[0] > 0
        results[name] = {"change_points": share, "error_limit_points": limit,
                         "beyond_error": bool(excludes_zero and sign * share > limit)}
    return results


def run_analysis(config, refresh=False):
    archive, model, held_out, recorder = run_classify(config)
    settings = config["analysis"]
    years = archive.log["date"].str[:4].astype(int)
    series = change.yearly_series(archive, model, range(years.min(), years.max() + 1))
    epochs, proposal, approved = change.chosen_epochs(series, settings)
    flag = "" if approved else "  [PROVISIONAL epochs, not yet approved]"
    result = compare_epochs(archive, model, epochs)
    used = [i for s in result["stacks"].values() for i in s.ids]
    recorder.inputs += [config["paths"]["tables"] / "satellite" / "scene_log.csv",
                        *archive.paths(used)]
    recorder.table(series, "tables", "satellite", "area_timeseries.csv")
    recorder.table(change.yearly_classes(archive, model, range(years.min(), years.max() + 1)),
                   "tables", "satellite", "area_by_class.csv")
    recorder.figure(series_figure(config, series, epochs, flag),
                    "figures", "satellite", "yearly_series.png")

    areas = pd.concat([result["methods"][m]["areas"] for m in change.METHODS])
    recorder.table(areas, "tables", "satellite", "area_change.csv")
    grid = result["grid"]
    for method in change.METHODS:
        data = result["methods"][method]
        recorder.table(data["matrix"], "tables", "satellite", f"change_matrix_{method}.csv")
        recorder.figure(maps_figure(config, epochs, result["stacks"], result["composites"],
                                    data["maps"], method, flag),
                        "figures", "satellite", f"class_maps_{method}.png")
        for key in epochs:
            path = recorder.path("maps", f"classes_{method}_{key}.npz")
            np.savez_compressed(path, classes=data["maps"][key])
            recorder.done(path)
    for key in epochs:
        path = recorder.path("maps", f"composite_{key}.npz")
        np.savez_compressed(path, composite=result["composites"][key],
                            occurrence=result["occurrence"][key])
        recorder.done(path)
    recorder.figure(occurrence_figure(config, epochs, result["occurrence"], flag),
                    "figures", "satellite", "water_occurrence.png")

    lines = {k: shorelines(result["water"][k], grid, settings["shoreline"]) for k in epochs}
    rows = transects(result["water"]["before"], result["water"]["after"], grid,
                     settings["shoreline"])
    recorder.table(pd.DataFrame(rows, columns=["x", "y", "seaward_x", "seaward_y",
                                               "movement_m", "note"]),
                   "tables", "satellite", "transects.csv")
    recorder.figure(shoreline_figure(config, result["composites"]["after"], grid, lines, rows, flag),
                    "figures", "satellite", "shorelines.png")
    recorder.json({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"epoch": key, "years": epochs[key]},
         "geometry": {"type": "LineString", "coordinates": to_lonlat(line, grid.crs)}}
        for key in epochs for line in lines[key]]}, "maps", "shorelines.geojson")

    primary = settings["primary_method"]
    for key, span in epochs.items():
        name = f"{span[0]}_{span[1]}"
        validation.make_points(result["methods"][primary]["maps"][key], grid, config, name)
        validation.chip_pages(result["composites"][key], grid, config, name,
                              f"{key} epoch {span[0]}-{span[1]}", recorder)
    accuracy = pd.DataFrame(accuracy_rows(config, result, epochs))
    cross = {"epoch": "training year", "years": str(settings["forest"]["training_year"]),
             "method": "forest", "reference": "WorldCover (agreement, NOT accuracy)",
             "points": sum(held_out["support"].values()), "status": "measured",
             "overall": held_out["overall"], "kappa": held_out["kappa"],
             **{f"f1_{n}": held_out["f1"][c] for c, n in CLASSES.items()}}
    accuracy = pd.concat([accuracy, pd.DataFrame([cross])], ignore_index=True)
    recorder.table(accuracy, "tables", "satellite", "accuracy.csv")
    recorder.table(pd.DataFrame(per_class_rows(config, result, epochs, held_out)),
                   "tables", "satellite", "accuracy_by_class.csv")

    recent = archive.stack("sentinel2", (epochs["after"][1], epochs["after"][1]))
    if recent is not None:
        path = recorder.path("maps", "classes_recent_sentinel2.npz")
        water = recent.water_map(settings["water_occurrence"])
        np.savez_compressed(path, classes=classify_forest(model, recent.composite(), water))
        recorder.done(path, archive.paths(recent.ids))

    sensors = change.sensor_agreement(archive, model, epochs["after"])
    if sensors:
        recorder.table(sensors["table"], "tables", "satellite", "sensor_agreement.csv")
    since = change.since_reference(archive, model, epochs["after"][1])
    if since is not None:
        recorder.table(since, "tables", "satellite", "since_worldcover.csv")
    temperature = change.surface_temperature(result["stacks"]["after"], result["water"]["before"],
                                             result["water"]["after"])
    recorder.table(temperature, "tables", "satellite", "surface_temperature.csv")

    control_rows, control_since, control_dates = [], [], None
    for old in ["control_change_matrix.csv", "control_area_by_class.csv"]:
        (config["paths"]["tables"] / "satellite" / old).unlink(missing_ok=True)
    for candidate in config["control_candidates"]:
        print(f"control candidate: {candidate['name']}", flush=True)
        local, found = control_area(config, candidate, model, epochs, refresh)
        data = found["methods"][primary]
        recorder.figure(maps_figure(local.config, epochs, found["stacks"], found["composites"],
                                    data["maps"], primary, flag),
                        "figures", "satellite", f"control_{candidate['name']}.png")
        for method in change.METHODS:
            frame = found["methods"][method]["areas"]
            control_rows += frame.assign(area=candidate["name"]).to_dict("records")
        if candidate["name"] == config["control_aoi"]:
            control_dates = save_control(recorder, local, model, found, epochs, primary)
        later = change.since_reference(local, model, epochs["after"][1])
        if later is not None:
            control_since += later.assign(area=candidate["name"]).to_dict("records")
    chosen = config["control_aoi"]
    if chosen and chosen not in [c["name"] for c in config["control_candidates"]]:
        raise ValueError(f"control_aoi '{chosen}' is not one of control_candidates")
    if control_rows:
        recorder.table(pd.DataFrame(control_rows), "tables", "satellite", "control_change.csv")
    if control_since:
        recorder.table(pd.DataFrame(control_since), "tables", "satellite",
                       "control_since_worldcover.csv")
    if chosen:
        control_rows = [r for r in control_rows if r["area"] == chosen]

    verdicts = {m: verdict(areas, control_rows, m) for m in change.METHODS}
    summary = {"aoi": config["aoi"]["name"], "epochs": epochs, "epochs_approved": approved,
               "proposal": proposal, "control_area": chosen, "primary_method": primary,
               "scenes": {k: len(s.ids) for k, s in result["stacks"].items()},
               "scene_dates": {k: s.dates for k, s in result["stacks"].items()},
               "control_scene_dates": control_dates,
               "verdicts": verdicts,
               "sensor_agreement_pct": sensors["agreement_pct"] if sensors else None,
               "human_labels": int(accuracy.loc[accuracy["reference"] == "human labels",
                                                "points"].sum())}
    recorder.json(summary, "tables", "satellite", "change_summary.json")
    recorder.text(summary_text(summary, areas, control_rows, rows, accuracy, sensors, since,
                               temperature, recorder.version),
                  "tables", "satellite", "change_summary.md")
    return recorder.written


def summary_text(s, areas, controls, rows, accuracy, sensors, since, temperature, version):
    epochs, proposal = s["epochs"], s["proposal"]
    state = "approved" if s["epochs_approved"] else "PROVISIONAL (proposed, not approved)"
    lines = ["# Coastal change", "", f"- Study area: {s['aoi']}; code version {version}",
             f"- Epochs: before {epochs['before']}, after {epochs['after']}: {state}",
             f"- Early water level {proposal['baseline_water_pct']:.1f}%; first year clearly "
             f"and lastingly below it (years with enough scenes): {proposal['first_changed_year']}",
             f"- Scenes: {s['scenes']}",
             f"- Control area: {s['control_area'] or 'not chosen: all candidates are counted'}",
             f"- Human validation labels: {s['human_labels']}", "",
             "## Area per class (hectares)", "",
             markdown_table(areas.drop(columns="compared_area_ha")), "",
             "## H1 against H0", ""]
    for method, found in s["verdicts"].items():
        for name, v in found.items():
            lines.append(f"- {method}, {name}: {v['change_points']:+.1f} % of area; error limit "
                         f"{v['error_limit_points']:.1f} % (largest of boundary error and control "
                         f"change): {'beyond error' if v['beyond_error'] else 'NOT beyond error'}")
    lines += ["", "The error limit is the smallest change we claim to resolve. Without human "
              "labels, classification error itself is not measured.", ""]
    if controls:
        frame = pd.DataFrame(controls)[["area", "method", "class", "change_ha", "compared_area_ha"]]
        lines += ["## Control candidates (apparent change)", "", markdown_table(frame), ""]
    if rows:
        moved = pd.DataFrame(rows)
        good = moved[moved["note"] == ""]["movement_m"]
        lines += ["## Shoreline transects", "",
                  f"- {len(moved)} transects; {len(good)} found the new shoreline",
                  f"- Of those: median movement {good.median():.0f} m; "
                  f"{100 * (good > 30).mean():.0f}% advanced over 30 m; "
                  f"{100 * (good < -30).mean():.0f}% retreated over 30 m", ""]
    lines += ["## Accuracy", "", markdown_table(accuracy[["epoch", "method", "reference", "points",
                                                         "status", "overall", "kappa"]]
                                                .astype(object).fillna(np.nan), 2), ""]
    if sensors:
        lines += [f"## Sentinel-2 model applied to Landsat ({epochs['after']})", "",
                  f"Pixels with the same class: {sensors['agreement_pct']:.0f}%", "",
                  markdown_table(sensors["table"]), ""]
    if since is not None:
        lines += ["## Since WorldCover 2021", "", "Method differences are mixed into these "
                  "numbers; compare with control_since_worldcover.csv.", "",
                  markdown_table(since), ""]
    means = temperature.drop(columns=["date", "scene_id"]).mean()
    lines += ["## Landsat surface temperature, mean of scene medians (not air temperature)", ""]
    lines += [f"- {name}: {value:.1f}" for name, value in means.items() if np.isfinite(value)]
    lines += [f"- scenes: {len(temperature)}", ""]
    return "\n".join(lines)
