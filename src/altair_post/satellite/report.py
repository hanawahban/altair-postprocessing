"""Scene log, offset check, co-registration estimate and quick-look pages."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.filters import sobel
from skimage.registration import phase_cross_correlation

from ..provenance import git_commit, write_meta
from .fetch import cache_folder, scene_path
from .grid import box_slices, make_grid
from .preprocess import load_scene, read_dn, sea_mask, sentinel2_offset

NAMES = {"sentinel2": "Sentinel-2", "landsat": "Landsat"}
CLOUD_TINT = np.array([0.90, 0.62, 0.00])   # orange (Okabe-Ito)
NODATA_TINT = np.array([0.80, 0.47, 0.65])  # purple-pink (Okabe-Ito)
WORLDCOVER = {10: ("tree cover", "#006400"), 20: ("shrubland", "#ffbb22"),
              30: ("grassland", "#ffff4c"), 40: ("cropland", "#f096ff"),
              50: ("built-up", "#fa0000"), 60: ("bare / sparse", "#b4b4b4"),
              80: ("water", "#0064c8"), 90: ("herbaceous wetland", "#0096a0"),
              95: ("mangroves", "#00cf75")}


def scene_statistics(scene, data, dn, config):
    total = data.nodata.size
    area = ~data.nodata
    if data.cloud_test_area is not None:
        area = area & data.cloud_test_area
    covered = area.sum()
    water = data.water_hint
    row = {
        "sensor": scene["sensor"], "platform": scene["platform"], "scene_id": scene["id"],
        "date": scene["datetime"][:10], "time_utc": scene["datetime"][11:19],
        "tile_cloud_pct": scene["tile_cloud_pct"], "baseline": scene["baseline"],
        "aoi_nodata_pct": 100 * data.nodata.sum() / total,
        "aoi_cloud_pct": 100 * (data.cloud & area).sum() / covered if covered else np.nan,
        "cloud_method": data.cloud_method,
        "valid_pct": 100 * data.valid.sum() / total,
        # Over dark water, blue rises when there is dust or haze in the air.
        "water_blue": float(np.median(data.reflectance["blue"][water])) if water.sum() > 100 else np.nan,
        "water_nir": float(np.median(data.reflectance["nir"][water])) if water.sum() > 100 else np.nan,
    }
    if scene["sensor"] == "sentinel2":
        swir = dn["swir1"][water]
        row["water_swir_dn"] = float(np.median(swir)) if water.sum() > 100 else np.nan
        row["offset_dn"] = sentinel2_offset(scene["baseline"], config["satellite"]["sentinel2"])
    return row


def offset_status(row, tolerance):
    """Check the offset on water, which reflects almost nothing in SWIR1.

    So the median digital number of water in SWIR1 sits near the offset: near or
    above 1000 if the file holds the +1000, well below 1000 if it does not.
    Darker bands are not used: noise there can go well below zero reflectance.
    """
    if row["sensor"] != "sentinel2":
        return ""
    dn = row.get("water_swir_dn")
    if pd.isna(dn):
        return "not checked: too little water"
    if row["offset_dn"] and dn < row["offset_dn"] - tolerance:
        return "CHECK: offset seems already removed"
    if not row["offset_dn"] and dn > 1000:
        return "CHECK: offset seems present"
    return "ok"


def haze_notes(log, factor):
    notes = pd.Series("", index=log.index)
    for _, group in log.groupby("platform"):  # each instrument reads differently
        values = group["water_blue"]
        median = values.median()
        spread = (values - median).abs().median()
        notes[group.index[values > median + factor * spread]] = "possible haze, dust or glint"
        notes[group.index[values.isna()]] = "too little water to judge haze"
    return notes


def decide(row, config):
    """Automatic accept or reject, with the reason."""
    settings = config["satellite"]
    if row["aoi_cloud_pct"] > settings["max_cloud_pct"]:
        return False, f"cloud over study area above {settings['max_cloud_pct']}%"
    if row["sensor"] == "landsat":
        tier = row["scene_id"].rsplit("_", 1)[-1]
        if tier not in settings["landsat"]["allowed_tiers"]:
            return False, f"Landsat tier {tier}: location accuracy not guaranteed"
    needed = settings[row["sensor"]]["min_valid_pct"]
    if row["valid_pct"] < needed:
        return False, f"usable area below {needed}% ({NAMES[row['sensor']]})"
    if str(row.get("offset_check", "")).startswith("CHECK"):
        return False, "Sentinel-2 offset check failed"
    return True, ""


def apply_review(log, config):
    """Humans have the last word: data/labels/scene_review.csv (scene_id,use,note)."""
    path = config["paths"]["labels"] / "scene_review.csv"
    log["review_note"] = ""
    log["used"] = log["auto_used"]
    if not path.exists():
        return log, []
    review = pd.read_csv(path, dtype=str).fillna("")
    unknown = set(review["scene_id"]) - set(log["scene_id"])
    if unknown:
        raise ValueError(f"scene_review.csv names unknown scenes: {sorted(unknown)[:5]}")
    for _, entry in review.iterrows():
        use = entry["use"].strip().lower()
        if use not in ("yes", "no"):
            raise ValueError(f"scene_review.csv: use must be yes or no, got '{entry['use']}'")
        match = log["scene_id"] == entry["scene_id"]
        log.loc[match, "used"] = use == "yes"
        log.loc[match, "review_note"] = entry.get("note", "") or f"reviewed: {use}"
    return log, [path]


def edge_image(values):
    filled = np.where(np.isnan(values), np.nanmedian(values), values)
    return sobel(np.clip(filled, 0, 0.6))


def estimate_shift(reference, moving):
    """Shift in pixels (x, y) needed to line an edge image up with the reference."""
    shift, _, _ = phase_cross_correlation(reference, moving, upsample_factor=20,
                                          normalization=None)
    return float(shift[1]), float(shift[0])


def add_shifts(log, loaded, config):
    """Compare each used scene with a recent median image of the same sensor.

    Only the co-registration box is compared: ground that has not changed. Using
    the whole area would mistake real coastline change for misalignment.
    """
    settings = config["satellite"]
    years = [str(y) for y in settings["shift_reference_years"]]
    log["shift_x_px"] = log["shift_y_px"] = np.nan
    log["shift_note"] = ""
    if not settings.get("coreg_box"):
        log["shift_note"] = "not estimated: no unchanged box chosen"
        return log
    for sensor, group in log[log["auto_used"]].groupby("sensor"):
        recent = group[group["date"].str[:4].isin(years)]
        if recent.empty:
            log.loc[group.index, "shift_note"] = "not estimated: no reference scenes"
            continue
        box = box_slices(make_grid(config, sensor), settings["coreg_box"])
        with np.errstate(all="ignore"):
            reference = np.nanmedian(np.stack([loaded[i][box] for i in recent["scene_id"]]), axis=0)
        reference = np.nan_to_num(reference, nan=float(np.nanmedian(reference)))
        for index, row in group.iterrows():
            moving = loaded[row["scene_id"]][box]
            # fill gaps from the reference so that stripes and masks add no edges
            moving = np.where(np.isnan(moving), reference, moving)
            x, y = estimate_shift(edge_image(reference), edge_image(moving))
            size = np.hypot(x, y)
            if size > settings["shift_max_px"]:
                log.loc[index, "shift_note"] = "estimate failed"
                continue
            log.loc[index, ["shift_x_px", "shift_y_px"]] = x, y
            if size > settings["shift_warn_px"]:
                log.loc[index, "shift_note"] = "check alignment"
    return log


def true_colour(data, maximum):
    image = np.dstack([data.reflectance[b] for b in ("red", "green", "blue")])
    image = np.clip(np.nan_to_num(image) / maximum, 0, 1)
    image[data.cloud] = 0.4 * image[data.cloud] + 0.6 * CLOUD_TINT
    image[data.nodata] = NODATA_TINT
    return image


def scale_bar(ax, resolution, height, metres=1000):
    length = metres / resolution
    x, y = 0.04 * height, 0.94 * height
    ax.plot([x, x + length], [y, y], color="black", linewidth=4, solid_capstyle="butt")
    ax.plot([x, x + length], [y, y], color="white", linewidth=2, solid_capstyle="butt")
    ax.text(x, y - 0.03 * height, f"{metres / 1000:g} km", color="white", fontsize=6,
            bbox={"facecolor": "black", "alpha": 0.6, "pad": 1, "linewidth": 0})


def legend_handles():
    return [plt.Rectangle((0, 0), 1, 1, color=CLOUD_TINT, label="masked: cloud / shadow"),
            plt.Rectangle((0, 0), 1, 1, color=NODATA_TINT, label="no data")]


def quicklook_page(rows, images, sensor, title, path, config, version):
    columns = 6
    lines = -(-config["satellite"]["quicklook_per_page"] // columns)
    fig, axes = plt.subplots(lines, columns, figsize=(15, 2.8 * lines + 1))
    resolution = config["satellite"][sensor]["resolution_m"]
    for ax in axes.flat:
        ax.axis("off")
    for ax, (_, row) in zip(axes.flat, rows.iterrows()):
        image = images[row["scene_id"]]
        ax.imshow(image, interpolation="nearest")
        scale_bar(ax, resolution, image.shape[0])
        state = "USED" if row["used"] else "rejected"
        extra = " | haze?" if row["haze_note"].startswith("possible") else ""
        ax.set_title(f"{row['date']} {row['platform']}\n{state} | cloud "
                     f"{row['aoi_cloud_pct']:.0f}% | valid {row['valid_pct']:.0f}%{extra}",
                     fontsize=8, color="black" if row["used"] else "#b2182b")
    fig.suptitle(title, fontsize=12)
    fig.legend(handles=legend_handles(), loc="lower left", ncol=2, frameon=False, fontsize=9)
    fig.text(0.99, 0.005, f"True colour, reflectance 0 to "
             f"{config['satellite']['quicklook_max_reflectance']}; north up; "
             f"{config['crs']}; code {version}", ha="right", fontsize=8)
    fig.tight_layout(rect=(0, 0.025, 1, 0.975))
    fig.savefig(path, dpi=90)
    plt.close(fig)


def worldcover_figure(scenes, config, path, version):
    from matplotlib.colors import to_rgb

    grid = make_grid(config, "sentinel2")
    fig, axes = plt.subplots(1, len(scenes), figsize=(6 * len(scenes), 7), squeeze=False)
    present = set()
    for ax, scene in zip(axes[0], scenes):
        codes = read_dn(scene_path(scene, config))["map"]
        image = np.ones((*codes.shape, 3))
        for code, (_, colour) in WORLDCOVER.items():
            image[codes == code] = to_rgb(colour)
            if (codes == code).any():
                present.add(code)
        ax.imshow(image, interpolation="nearest")
        scale_bar(ax, grid.resolution, codes.shape[0])
        year = "2020 (v100)" if "2020" in scene["id"] else "2021 (v200)"
        ax.set_title(f"ESA WorldCover {year}")
        ax.axis("off")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=n)
                        for code, (n, c) in WORLDCOVER.items() if code in present],
               loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Reference maps. Different algorithm versions: "
                 "their difference is NOT change.", fontsize=11)
    fig.text(0.99, 0.005, f"north up; {config['crs']}; code {version}", ha="right", fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def build_log(scenes, failures, config, review=True):
    """Screen every scene. Returns (log, quick-look images, review files read)."""
    images, nir, rows = {}, {}, []
    year = config["satellite"]["sentinel2"]["sea_reference"]["worldcover_year"]
    reference = [s for s in scenes if s["sensor"] == "worldcover"
                 and s["datetime"].startswith(year) and s["id"] not in failures]
    sea = sea_mask(scene_path(reference[0], config), config) if reference else None
    tolerance = config["satellite"]["sentinel2"]["offset_check_tolerance_dn"]
    for scene in scenes:
        if scene["sensor"] == "worldcover" or scene["id"] in failures:
            continue
        path = scene_path(scene, config)
        dn = read_dn(path)
        data = load_scene(path, scene, config, sea)
        row = scene_statistics(scene, data, dn, config)
        row["offset_check"] = offset_status(row, tolerance)
        rows.append(row)
        images[scene["id"]] = true_colour(
            data, config["satellite"]["quicklook_max_reflectance"]).astype(np.float32)
        nir[scene["id"]] = np.where(data.valid, data.reflectance["nir"], np.nan)
    if not rows:
        raise ValueError("no satellite scenes could be read")

    log = pd.DataFrame(rows).sort_values(["sensor", "date", "scene_id"]).reset_index(drop=True)
    log["haze_note"] = haze_notes(log, config["satellite"]["haze_mad_factor"])
    decisions = [decide(row, config) for _, row in log.iterrows()]
    log["auto_used"] = [d[0] for d in decisions]
    log["reason"] = [d[1] for d in decisions]
    log = add_shifts(log, nir, config)
    failed_fit = log["shift_note"] == "estimate failed"
    log.loc[failed_fit, "auto_used"] = False
    log.loc[failed_fit, "reason"] = "could not be lined up on unchanged ground"
    if review:
        log, review_files = apply_review(log, config)
    else:
        log["used"], log["review_note"], review_files = log["auto_used"], "", []
    return log, images, review_files


def write_outputs(scenes, failures, config):
    log, images, review_files = build_log(scenes, failures, config)

    tables = config["paths"]["tables"] / "satellite"
    figures = config["paths"]["figures"] / "satellite"
    quicklooks = figures / "quicklooks"
    for folder in (tables, quicklooks):
        folder.mkdir(parents=True, exist_ok=True)
    version = git_commit(config["_root"])
    inputs = [cache_folder(config) / "search.json", *review_files]
    parameters = {"aoi": config["aoi"], "crs": config["crs"], "satellite": config["satellite"]}
    written = []

    def record(path, extra=()):
        write_meta(path, [*inputs, *extra], parameters, config)
        written.append(path)

    path = tables / "scene_log.csv"
    log.to_csv(path, index=False, float_format="%.4f")
    record(path, [scene_path(s, config) for s in scenes
                  if s["sensor"] != "worldcover" and s["id"] not in failures])

    failed = tables / "download_failures.csv"
    pd.DataFrame(failures.items(), columns=["scene_id", "error"]).to_csv(failed, index=False)
    record(failed)

    for old in quicklooks.glob("*.png"):
        old.unlink()
    size = config["satellite"]["quicklook_per_page"]
    for sensor, group in log.groupby("sensor"):
        for page, start in enumerate(range(0, len(group), size), 1):
            part = group.iloc[start:start + size]
            path = quicklooks / f"{sensor}_{page:02d}_{part['date'].iloc[0][:4]}-{part['date'].iloc[-1][:4]}.png"
            title = (f"{NAMES[sensor]} quick-looks, {config['aoi']['name']}, "
                     f"{part['date'].iloc[0]} to {part['date'].iloc[-1]}")
            quicklook_page(part, images, sensor, title, path, config, version)
            record(path, [scene_path({"sensor": sensor, "id": i}, config) for i in part["scene_id"]])

    covers = [s for s in scenes if s["sensor"] == "worldcover" and s["id"] not in failures]
    if covers:
        path = figures / "worldcover.png"
        worldcover_figure(covers, config, path, version)
        record(path, [scene_path(s, config) for s in covers])

    summary = tables / "satellite_summary.md"
    summary.write_text(summary_text(log, failures, config, version))
    record(summary)
    return [p for p in written if "quicklooks" not in str(p)] + [quicklooks]


def summary_text(log, failures, config, version):
    years = log.assign(year=log["date"].str[:4]).pivot_table(
        index="year", columns="sensor", values="used", aggfunc="sum", fill_value=0)
    s2 = log[(log["sensor"] == "sentinel2")]
    lines = ["# Satellite download and preprocessing", "",
             f"- Study area: {config['aoi']['name']}; months {config['satellite']['months']}",
             f"- Code version: {version}",
             f"- Scenes read: {len(log)}; accepted: {int(log['used'].sum())}; "
             f"download failures: {len(failures)}", "",
             "## Rejections", ""]
    lines += [f"- {reason}: {count}" for reason, count in
              log.loc[~log["auto_used"], "reason"].value_counts().items()]
    lines += ["", "## Flags among accepted scenes", "",
              f"- Possible haze, dust or glint: "
              f"{int((log['used'] & log['haze_note'].str.startswith('possible')).sum())}",
              f"- Check alignment (estimate over {config['satellite']['shift_warn_px']} px): "
              f"{int((log['used'] & (log['shift_note'] == 'check alignment')).sum())}",
              "",
              "## Cloud masking", ""]
    lines += [f"- {method}: {len(group)} scenes read, {int(group['used'].sum())} accepted"
              for method, group in log.groupby("cloud_method")]
    lines += ["", "For scenes with bright-land flags ignored, cloud percentage is measured "
              "over the sea only, so small clouds over land can remain: check the "
              "quick-looks.", "",
              "## Sentinel-2 offset check (median over scenes with water)", "",
              "| Offset applied (DN) | Scenes | Failed check | Water NIR reflectance | "
              "Water SWIR1 DN |", "|---|---|---|---|---|"]
    for offset, group in s2.groupby("offset_dn"):
        bad = group["offset_check"].str.startswith("CHECK").sum()
        lines.append(f"| {offset:.0f} | {len(group)} | {bad} | "
                     f"{group['water_nir'].median():.3f} | {group['water_swir_dn'].median():.0f} |")
    lines += ["", "## Accepted scenes per year", "", "| Year | Landsat | Sentinel-2 |",
              "|---|---|---|"]
    for year, row in years.iterrows():
        lines.append(f"| {year} | {int(row.get('landsat', 0))} | {int(row.get('sentinel2', 0))} |")
    first, last = int(years.index.min()), int(years.index.max())
    none = [y for y in range(first, last + 1)
            if y not in {int(v) for v in years.index[years.sum(axis=1) > 0]}]
    lines += ["", f"Years with no accepted scene (not measured): "
              f"{', '.join(map(str, none)) or 'none'}"]
    lines += ["", "NASA POWER context: not measured (no export in data/raw/power). "
              "Tide height at each scene: not measured.", ""]
    return "\n".join(lines)
