"""Run the stages for one run folder, in order."""

from . import environment, flight, georef, images, ingest, link, qc, scales, surfaces, thermal

ORDER = ["ingest", "qc", "flight", "environment", "link", "images", "thermal", "surfaces",
         "scales"]


def radio_log(info, config):
    """The radio telemetry, when the main table came from the onboard log."""
    if info["source"] != "sd_log":
        return None
    folder = config["paths"]["runs"] / info["run_id"]
    for name in config["ingest"]["mission_control_files"]:
        if (folder / name).exists():
            return ingest.tidy(ingest.read_mission_control(folder / name), info["run_id"],
                               config["timezone"])
    return None


def run_pipeline(run_id, config, until="scales"):
    """Run every stage up to and including `until`. Returns (results, files written)."""
    wanted = ORDER[:ORDER.index(until) + 1]
    table, info = ingest.load_run(run_id, config)
    table = qc.add_flags(table, config)
    results, written = {"run_id": run_id, "info": info}, []
    if "qc" in wanted:
        table, _, files = qc.run_qc(table, info, config)
        written += files
    if "flight" in wanted:
        table, results["flight"], files = flight.run_flight(table, info, config)
        written += files
    results["table"] = table
    written.insert(0, ingest.write_table(table, info, config))
    if "environment" in wanted:
        _, files = environment.run_environment(table, info, results["flight"], config)
        written += files
    if "link" in wanted:
        results["link"], files = link.run_link(table, info, radio_log(info, config), config)
        written += files
    if "images" in wanted:
        results["images"] = images.run_images(table, info, results["flight"], config)
    if "thermal" in wanted:
        results["thermal"], files = thermal.run_thermal(info, config)
        written += files
    if "surfaces" in wanted:
        results["surfaces"], files = surfaces.run_surfaces(results["images"], info, config)
        written += files
    if "scales" in wanted:
        results["scales"], files = scales.run_scales(results["images"], results["surfaces"],
                                                     info, config)
        written += files
    if "images" in wanted:
        written += save_image_index(results, config)
    return results, written


def save_image_index(results, config):
    """Written last so that georeferencing errors can be included."""
    images_result = results["images"]
    index, recorder = images_result["index"], images_result["recorder"]
    for file, error in results.get("scales", {}).get("georef", {}).items():
        index.loc[index["file"] == file, "georef_rmse_m"] = error
    run = results["run_id"]
    recorder.table(index, "processed", run, "image_index.csv")
    recorder.table(index, "tables", run, "image_index.csv")
    rate = images_result["rate"]
    value = (f"not measured ({rate['reason']})" if rate["value"] is None
             else f"{rate['value']:.2f} images/s ({rate['count']} during descent)")
    reasons = index.loc[~index["kept"].astype(bool), ["file", "reject_reason"]]
    lines = [f"# Images: run {run}", "", f"- Code version: {recorder.version}",
             f"- Images: {len(index)}; kept: {int(index['kept'].sum())}",
             f"- With a capture time: {int((index['time_utc'] != '').sum())}",
             f"- Capture rate during descent: {value}",
             f"- Sharpness threshold {config['images']['min_sharpness']} is provisional until "
             "set from test photos", ""]
    lines += [f"- rejected {r.file}: {r.reject_reason}" for r in reasons.itertuples()]
    if results.get("scales", {}).get("reason"):
        lines += ["", f"Cross-scale comparison: {results['scales']['reason']}"]
    recorder.text("\n".join(lines) + "\n", "tables", run, "images.md")
    return recorder.written
