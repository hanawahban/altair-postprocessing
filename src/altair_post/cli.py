"""Command line: python -m altair_post <stage> --run <run_id>"""

import argparse
import sys

from . import ingest, qc
from .satellite import run_satellite
from .config import load_config

BUILT = ["ingest", "qc"]
LATER = {"classify": 3, "change": 3, "flight": 4, "environment": 4,
         "link": 4, "images": 5, "georef": 5, "thermal": 5, "scales": 6,
         "scorecard": 7, "export": 7}


def process_run(run_id, stage, config):
    table, info = ingest.load_run(run_id, config)
    if stage in ("qc", "all"):
        table, summary, files = qc.run_qc(table, info, config)
    else:
        table = qc.add_flags(table, config)  # the contract includes the flags
        files = []
    files.insert(0, ingest.write_table(table, info, config))
    print(f"{run_id}: {len(table)} rows from {info['source']}")
    for path in files:
        print(f"  wrote {path}")


def list_runs(config):
    runs = config["paths"]["runs"]
    return sorted(p.name for p in runs.iterdir() if p.is_dir()) if runs.is_dir() else []


def main(argv=None):
    parser = argparse.ArgumentParser(prog="altair_post")
    parser.add_argument("stage", choices=[*BUILT, "all", "satellite", *LATER])
    parser.add_argument("--run", help="folder name under data/raw/runs")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--refresh", action="store_true",
                        help="satellite: search the catalogue again")
    args = parser.parse_args(argv)

    if args.stage in LATER:
        print(f"stage '{args.stage}' is not built yet (milestone {LATER[args.stage]})")
        return 2
    try:
        config = load_config(args.config)
        if args.stage == "satellite":
            for path in run_satellite(config, refresh=args.refresh):
                print(f"  wrote {path}")
            return 0
        if args.run:
            runs = [args.run]
        elif args.stage == "all":
            runs = list_runs(config)
        else:
            parser.error(f"stage '{args.stage}' needs --run <run_id>")
        if not runs:
            print("no runs found")
            return 1
        for run_id in runs:
            process_run(run_id, args.stage, config)
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0
