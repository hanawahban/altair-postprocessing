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
python -m altair_post satellite               # download and prepare satellite scenes
```

Run these from the repository folder, where `config.yaml` is.

If Python says `No module named 'altair_post'` on a Mac, the system has marked
the environment's files as hidden. Fix with `chflags -R nohidden .venv`.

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

## Satellite data

`satellite` downloads the study area from Microsoft Planetary Computer (no
account needed) into `data/raw/satellite/`. Only the first run downloads; later
runs use the cache. Add `--refresh` to search the catalogue again.

Look through `outputs/figures/satellite/quicklooks/`. For Sentinel-2 scenes
processed before baseline 04.00 (most scenes up to 2021), cloud over land is not
masked reliably, so look at those with care. To overrule the automatic
choice for a scene, add a line to `data/labels/scene_review.csv`
(`scene_id,use,note`, with `use` = `yes` or `no`) and run the command again.

## Outputs

| Path | Content |
|---|---|
| `data/processed/<run_id>/telemetry_clean.csv` | one tidy table with QC flags |
| `outputs/tables/<run_id>/qc_summary.md` | QC report |
| `outputs/figures/<run_id>/qc_timeline.png` | timeline plot |

| `outputs/tables/satellite/scene_log.csv` | every satellite scene and whether it is used |
| `outputs/figures/satellite/` | quick-look pages and WorldCover maps |

Each output has a `.meta.json` file listing its inputs, parameters and code version.

Synthetic data exists only in `tests/` and is never used for results.
