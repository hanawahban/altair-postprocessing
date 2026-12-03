# ALTAIR CanSat post-processing

Python pipeline for our CanSat drop data and the satellite land reclamation study.

## Setup (once)

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
```

## Run

```bash
python -m altair_post ingest --run <run_id>   # tidy table only
python -m altair_post qc     --run <run_id>   # table, QC summary, timeline plot
python -m altair_post all                     # every run folder
```

Run these from the repository folder, where `config.yaml` is.

## Adding a run

Make a folder `data/raw/runs/<run_id>/` and put in what you have:

| File or folder | What it is |
|---|---|
| `telemetry.csv` | Mission Control export |
| `session.json` | Mission Control session (kept off GitHub: it contains personal details) |
| `sd_log.csv` | onboard log, preferred if present |
| `serial.txt` | raw serial or LoRa lines |
| `flight_log.yaml` | copy from `templates/flight_log.example.yaml` |
| `images/`, `thumbnails/` | camera files |
| `thermal/` | thermal frames; leave out until the thermal camera is fitted |

Only one telemetry file is required. Anything missing is reported as
`not measured`. Files in `data/raw/` are never changed. New runs are not
uploaded to GitHub unless you add them to `.gitignore`'s exceptions.

## Outputs

| Path | Content |
|---|---|
| `data/processed/<run_id>/telemetry_clean.csv` | one tidy table with QC flags |
| `outputs/tables/<run_id>/qc_summary.md` | QC report |
| `outputs/figures/<run_id>/qc_timeline.png` | timeline plot |

Each output has a `.meta.json` file listing its inputs, parameters and code version.

## Progress

| Milestone | Content | State |
|---|---|---|
| 0 | repository, config, command line, synthetic drop generator | done |
| 1 | ingest and quality control | done |
| 2 to 8 | satellite, classification, flight, images, scales, export, dashboard | not built |

Synthetic data exists only in `tests/` and is never used for results.
