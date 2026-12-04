"""Command line: python -m altair_post <stage> --run <run_id>"""

import argparse
import sys
from pathlib import Path

from .config import load_config

RUN_STAGES = ["ingest", "qc", "flight", "environment", "link", "images", "thermal", "surfaces",
              "scales"]
SATELLITE_STAGES = ["satellite", "classify", "change"]
FINISH_STAGES = ["scorecard", "export", "all"]
TOOLS = ["record", "label", "gcp", "lens", "blur-threshold"]


def parser():
    p = argparse.ArgumentParser(prog="altair_post")
    p.add_argument("stage", choices=[*RUN_STAGES, *SATELLITE_STAGES, *FINISH_STAGES, *TOOLS])
    p.add_argument("--run", help="folder name under data/raw/runs")
    p.add_argument("--port", help="record: serial port of the receiver")
    p.add_argument("--baud", type=int, help="record: serial speed")
    p.add_argument("--file", help="image file name (label, gcp)")
    p.add_argument("--images", type=Path, help="folder of checkerboard photos (lens)")
    p.add_argument("--sharp", type=Path, help="folder of sharp test photos")
    p.add_argument("--blurred", type=Path, help="folder of blurred test photos")
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--refresh", action="store_true", help="satellite: search the catalogue again")
    return p


def list_runs(config):
    runs = config["paths"]["runs"]
    return sorted(p.name for p in runs.iterdir() if p.is_dir()) if runs.is_dir() else []


def show(files):
    for path in files:
        if "labelling" not in str(path) and "quicklooks" not in str(path.parent):
            print(f"  wrote {path}")


def run_tool(args, config, p):
    if args.stage == "record":
        if not args.run:
            p.error("'record' needs --run")
        from .receive import record
        record(args.run, config, port=args.port, baud=args.baud)
    elif args.stage in ("label", "gcp"):
        if not (args.run and args.file):
            p.error(f"'{args.stage}' needs --run and --file")
        if args.stage == "label":
            from .surfaces import label_tool
            print(f"saved {label_tool(args.run, args.file, config)} labelled patches")
        else:
            from .georef import click_points
            print(f"saved {click_points(args.run, args.file, config)} control points")
    elif args.stage == "lens":
        if not args.images:
            p.error("'lens' needs --images FOLDER")
        from .georef import lens_calibration
        result, path = lens_calibration(args.images, config)
        print(f"{len(result['photos'])} photos, error {result['rms_error_px']:.2f} px, "
              f"horizontal field of view {result['hfov_deg']:.1f} deg\n  wrote {path}\n"
              "put the field of view into config.yaml (camera.hfov_deg)")
    else:
        if not (args.sharp and args.blurred):
            p.error("'blur-threshold' needs --sharp and --blurred")
        from .images import blur_threshold
        found = blur_threshold(args.sharp, args.blurred, config)
        print(found)
        if not found["separated"]:
            print("sharp and blurred photos overlap: no clean threshold")


def run_satellite_stage(stage, config, refresh):
    if stage == "satellite":
        from .satellite import run_satellite
        show(run_satellite(config, refresh=refresh))
    elif stage == "classify":
        from .satellite.analysis import run_classify
        show(run_classify(config)[3].written)
    else:
        from .satellite.analysis import run_analysis
        show(run_analysis(config, refresh=refresh))


def finish(args, config):
    """Per-run stages, scorecard and export. With no --run, every run."""
    from .export import run_export
    from .pipeline import run_pipeline
    from .scorecard import run_scorecard

    if args.stage == "all" and not args.run:  # full rebuild from data/raw
        run_satellite_stage("satellite", config, args.refresh)
        run_satellite_stage("change", config, args.refresh)
    runs = [args.run] if args.run else list_runs(config)
    results, card = {}, None
    for run_id in runs:
        results, files = run_pipeline(run_id, config)
        card, more = run_scorecard(results, config)
        print(f"{run_id}: {len(results['table'])} rows from {results['info']['source']}")
        show(files + more)
    if card is None:
        card, _ = run_scorecard(results, config)
    if args.stage in ("export", "all"):
        print(f"  wrote {run_export(results, card, config)}"
              + (f" (run {results['run_id']})" if results else " (satellite only)"))
    print(card[["id", "status", "measured"]].to_string(index=False))


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.stage in TOOLS:
            run_tool(args, config, p)
        elif args.stage in SATELLITE_STAGES:
            run_satellite_stage(args.stage, config, args.refresh)
        elif args.stage in FINISH_STAGES:
            finish(args, config)
        else:
            if not args.run:
                p.error(f"stage '{args.stage}' needs --run <run_id>")
            from .pipeline import run_pipeline
            results, files = run_pipeline(args.run, config, until=args.stage)
            print(f"{args.run}: {len(results['table'])} rows from {results['info']['source']}")
            show(files)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
