# ALTAIR CanSat post-processing

Python pipeline for our CanSat drop data and the satellite land reclamation study.

## Setup (once)

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
```

Keep this folder somewhere that is **not synced to iCloud** (on a Mac, not
Desktop or Documents if "Desktop & Documents" sync is on). Otherwise the system
removes files from the disk when space is low and every command stalls.

If Python says `No module named 'altair_post'` on a Mac, the system has marked
the environment's files as hidden. Fix with `chflags -R nohidden .venv`.

Run all commands from this folder, where `config.yaml` is.

## The two commands you need

```bash
python -m altair_post all --run <run_id>   # drop day: quick-look in minutes
python -m altair_post all                  # rebuild everything from data/raw
```

The first uses the satellite results already on disk and needs no hand labelling
or control points. The second also redoes the satellite work (the first time it
downloads from Microsoft Planetary Computer, later it uses the cache).

## Dashboard

```bash
pip install -r dashboard/requirements.txt
cd dashboard && streamlit run app.py -- --data ../outputs/dashboard
```

See `dashboard/README.md`.

## Drop day

1. Make `data/raw/runs/<run_id>/` and copy in the files below. Keep our own copy:
   Mission Control deletes sessions after 14 days.
2. Fill in `flight_log.yaml` (copy `templates/flight_log.example.yaml`).
3. Run `python -m altair_post all --run <run_id>`.
4. Look at `outputs/figures/<run_id>/` (`height.png`, `contact_sheet.png`) and
   `outputs/tables/<run_id>/scorecard.md`.

| File or folder | What it is |
|---|---|
| `telemetry.csv` | Mission Control export |
| `session.json` | Mission Control session (kept off GitHub: personal details) |
| `sd_log.csv` | onboard log, preferred if present |
| `serial.txt` | raw serial or LoRa lines |
| `flight_log.yaml` | release height, times, camera, reference readings, clock sync |
| `images/`, `thumbnails/` | camera files and previews received over radio |
| `images_manifest.csv` | optional: `file,capture_time_utc,time_source,time_uncertainty_s` |
| `thermal/` | thermal frames (`.csv` or `.npy`, 24 x 32); leave out until fitted |

Only one telemetry file is required. Anything missing is reported as
`not measured`. Files in `data/raw/` are never changed.

### Image times
A time is taken from, in order: the onboard log image counter; the file name
(`20261210T081530.250Z.jpg`, UTC); the manifest; a clock sync photo
(`camera_sync: {utc, camera_ms, uncertainty_s}` in the flight log, with file names
like `IMG_ms81234.jpg`). Without one, the image has no height. Nothing is guessed.

## All stages

| Command | What it does |
|---|---|
| `ingest`, `qc` | tidy table, quality flags, timeline plot |
| `flight` | phases, release, landing, height, descent rate, IMU |
| `environment`, `link` | sensor baselines, NASA POWER context, packets, thumbnails |
| `images` | capture time, height, blur and exposure screening, contact sheet |
| `thermal`, `surfaces`, `scales` | thermal maps, image classes, CanSat against satellite |
| `satellite` | download and screen satellite scenes |
| `classify`, `change` | land classes, epochs, change, shorelines, control areas |
| `scorecard`, `export`, `all` | success criteria and `outputs/dashboard/` |

Stages that work on a run need `--run <run_id>`.

## Things people have to do

| Task | How |
|---|---|
| Reject bad satellite scenes | look through `outputs/figures/satellite/quicklooks/`, add `scene_id,use,note` to `data/labels/scene_review.csv`, rerun `satellite` and `change` |
| Approve epochs | set `analysis.before_epoch`, `after_epoch` and `epochs_approved: true` in `config.yaml` |
| Choose a control area | look at `outputs/figures/satellite/control_*.png`, set `control_aoi` |
| Label validation points | open `outputs/figures/satellite/labelling/`, fill the `label` column of `data/labels/points_*.csv` with `water`, `built-up`, `bare/reclaimed`, `vegetation` or `unsure`, rerun `change` |
| Calibrate the lens | `python -m altair_post lens --images <folder of checkerboard photos>` |
| Set the blur threshold | `python -m altair_post blur-threshold --sharp <folder> --blurred <folder>` |
| Georeference a photo | `python -m altair_post gcp --run <id> --file <name>` |
| Label photo patches | `python -m altair_post label --run <id> --file <name>` |
| NASA POWER context | export hourly CSVs into `data/raw/power/` |

## Outputs

| Path | Content |
|---|---|
| `data/processed/<run_id>/` | `telemetry_clean.csv`, `image_index.csv` |
| `outputs/tables/`, `outputs/figures/` | results per run, and `satellite/` |
| `outputs/maps/` | class maps, shorelines, georeferenced photos |
| `outputs/dashboard/` | everything a dashboard reads (format in `src/altair_post/contracts.py`) |

Each output has a `.meta.json` file (the dashboard folder has `manifest.json`)
listing inputs, parameters and code version.

## What the results can and cannot say

- Satellites answer what changed. The CanSat shows present-day detail only.
- Without hand labels, classification accuracy is not measured. Agreement with
  ESA WorldCover is not accuracy.
- Telling built-up from bare ground apart is much less reliable than telling
  land from water.
- There is no usable satellite data in August to October for 2004 to 2008 and 2010.
- Tide height at each scene is not measured.
- Georeferencing assumes flat ground.

Synthetic data exists only in `tests/` and is never used for results.
