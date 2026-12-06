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

The dashboard does not read the radio or the run folders. It shows what the last
`export` or `all` wrote to `outputs/dashboard/`, so first run
`python -m altair_post all --run <run_id>` for the run you want to show, then
refresh the page. Without `--run`, the run shown is the last folder name in
alphabetical order.

See `dashboard/README.md`.

## Picking up the CanSat signal

```bash
python -m altair_post record --run <run_id>     # Ctrl+C after landing
python -m altair_post all --run <run_id>
```

Every line is saved unchanged to `serial.txt`, with the UTC time the laptop
received it in front. The screen shows each packet and warns when a line cannot be
read or nothing arrives. Use a new run id each time, and check that the laptop
clock is set automatically.

The ground station (`Code/GROUND_STATION.ino`, 9600 baud) forwards each packet
unchanged, one line per packet. The diagnostic receiver (`Code/Tests/TEST_LoRaReceiver.ino`)
prints `Received: <packet> | RSSI: -69 dBm` instead. The reader accepts both and
keeps the RSSI when it is there. Only the diagnostic receiver reports RSSI, and
neither reports SNR.

The order of the values follows `printTelemetry()` in `Code/CANSAT.ino`. It is set
in `config.yaml` (`ingest.serial_fields`) and is **not yet checked** against a raw
line received from the flying board. It is not the column order of the Mission
Control export.

| Position | 1 | 2 | 3 | 4 to 6 | 7 to 9 | 10, 11 | 12 | 13 | 14 |
|---|---|---|---|---|---|---|---|---|---|
| Value | temperature | pressure | firmware altitude | rotation x, y, z | acceleration x, y, z | latitude, longitude | humidity | supply voltage | radio id (9; absent over USB) |

A line is accepted only if its pressure is between 300 and 1100 hPa, so that a
packet in another order shows as `UNREADABLE` instead of being mislabelled. This
check cannot catch every wrong order (for example acceleration swapped with rotation). Saved lines are never lost: fix the
configuration and run the analysis again.

If you use Mission Control instead, export `telemetry.csv` into the run folder.

### Testing the receiver

1. **Plug in.** Screw the antennas onto both LoRa boards before powering them:
   transmitting without an antenna can damage the radio. Plug the receiver into
   the laptop with a USB data cable (not a charge-only one). Power the CanSat from
   its own battery, not from the laptop, or the test proves nothing about the
   radio. Close the Arduino Serial Monitor and Mission Control: only one program
   can use the port.
2. **Check that the laptop sees the receiver.**

   ```bash
   python -m serial.tools.list_ports -v
   ```

   Look for an entry such as `/dev/cu.usbserial-...` or `/dev/cu.usbmodem...`. If
   there is none, try another cable or USB socket, then check the driver for the
   receiver's USB chip (often CH340 or CP2102).
3. **Record for one minute**, then press Ctrl+C.

   ```bash
   python -m altair_post record --run test-radio-1
   ```

   | Screen shows | Meaning | What to do |
   |---|---|---|
   | counting lines with C and hPa (dBm too with the diagnostic receiver) | reading works | go to step 4 |
   | start-up messages as `UNREADABLE` | normal: they are not data | wait for packets |
   | `nothing received` | no data | check CanSat power, antennas, same frequency on both boards, receiver sketch |
   | `UNREADABLE` and garbled symbols | wrong speed | try `--baud 115200` |
   | `UNREADABLE` and clean text | different line format or order, or no pressure reading | compare the line with the table above; check the BMP180; change `ingest.serial_fields` |
   | `nan %RH` | humidity sensor not answering | check the DHT11 |

4. **Prove that the data is from our CanSat.** Switch it off: the lines stop and a
   warning appears after about 5 s. Switch it on: they return. Hold a finger on the
   temperature sensor: the temperature rises. Pressure near sea level should be
   roughly 1000 to 1030 hPa. Copy one `Received:` line from `serial.txt` and check
   that the second value of the packet is pressure and that rotating the CanSat
   changes values 4 to 6.
5. **Rehearse range and a drop.** Put the receiver where it will be on drop day and
   take the CanSat a drop-like distance away. Record, leave it still for 60 s,
   carry it up two or more floors, wait, lower it quickly on a secured rope with
   nobody underneath, and leave it still for 60 s. Then:

   ```bash
   python -m altair_post all --run test-drop-1
   ```

   Look at `outputs/figures/test-drop-1/height.png`. If it was lowered more slowly
   than 2 m in 5 s, "no drop detected" is the correct result.

When it works, write the correct speed into `config.yaml`. Before the final
rebuild, move test run folders out of `data/raw/runs/`: `all` without `--run`
processes every run.

## Drop day

1. Record the radio signal (next section), or make `data/raw/runs/<run_id>/` and
   copy in the files below. Keep our own copy: Mission Control deletes sessions
   after 14 days.
2. Fill in `flight_log.yaml` (copy `templates/flight_log.example.yaml`).
3. Run `python -m altair_post all --run <run_id>`.
4. Look at `outputs/figures/<run_id>/` (`height.png`, `contact_sheet.png`) and
   `outputs/tables/<run_id>/scorecard.md`.

| File or folder | What it is |
|---|---|
| `telemetry.csv` | Mission Control export |
| `session.json` | Mission Control session (kept off GitHub: personal details) |
| `sd_log.csv` | onboard log, preferred if present |
| `serial.txt` | raw serial or LoRa lines, as saved by `record` |
| `flight_log.yaml` | release height, times, camera, reference readings, clock sync |
| `images/`, `thumbnails/` | camera files and previews received over radio |
| `images_manifest.csv` | optional: `file,capture_time_utc,time_source,time_uncertainty_s` |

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
| `surfaces`, `scales` | image classes, CanSat against satellite |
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

- No thermal camera will be flown, so success criterion S3 is always `not measured`.
  Landsat surface temperature in the satellite study is unrelated to the camera.
- Satellites answer what changed. The CanSat shows present-day detail only.
- Without hand labels, classification accuracy is not measured. Agreement with
  ESA WorldCover is not accuracy.
- Telling built-up from bare ground apart is much less reliable than telling
  land from water.
- There is no usable satellite data in August to October for 2004 to 2008 and 2010.
- Tide height at each scene is not measured.
- Georeferencing assumes flat ground.

Synthetic data exists only in `tests/` and is never used for results.
