import pandas as pd
import streamlit as st

import data
import ui

ui.shore()
st.title("The drop")

flight = data.get("flight.json")
frame = data.telemetry()
if flight is None or frame is None:
    st.write("Not produced yet. Run `python -m altair_post all --run <run_id>`.")
    st.stop()


def local(utc):
    return pd.to_datetime(utc, utc=True).tz_convert("Asia/Bahrain")


when = ""
if flight["start_utc"]:
    start, end = local(flight["start_utc"]), local(flight["end_utc"])
    when = f" on {start.day} {start:%B %Y}, {start:%H:%M} to {end:%H:%M} Bahrain time"
if flight["kind"] == "drop":
    st.write(f"This is a drop, run {flight['run_id']}{when}.")
else:
    st.write(f"We have no drop in this run. These readings are from a ground test{when} "
             f"(run {flight['run_id']}).")
if not flight["flight_detected"]:
    st.write("No release or landing was detected.")

humidity = "never reported" if frame["rh_pct"].isna().all() else "reported"
gps = "never got a fix" if frame["lat"].isna().all() else "got a fix"
delivery = flight["packet_delivery"]
share = (f"{delivery['value']:.0%} of radio packets arrived" if delivery["value"] is not None
         else f"The share of radio packets that arrived was not measured: {delivery['reason']}")
st.write(f"{flight['packets_received'] or len(frame):,} readings were received. Humidity was "
         f"{humidity} and GPS {gps}. {share}.")

if flight["flight_detected"]:
    def value(item, unit, digits=1):
        if item["value"] is None:
            return f"not measured ({item['reason']})"
        spread = "" if item["uncertainty"] is None else f" ± {item['uncertainty']:.{digits}f}"
        return f"{item['value']:.{digits}f}{spread} {unit}"

    clock = lambda utc: "not measured" if not utc else f"{local(utc):%H:%M:%S}"
    ui.table(["Event", "Result"], [
        ["Release", clock(flight["release_utc"])],
        ["Landing", clock(flight["landing_utc"])],
        ["Height at release", ui.escape(value(flight["release_height_m"], "m"))],
        ["Descent rate", ui.escape(value(flight["descent_rate_ms"], "m/s", 2)
                                   + f", from {flight['descent_rate_ms']['n']} readings")],
        ["How release and landing were found",
         {"auto": "Automatically", "manual": "Typed in from our flight log"}.get(
             flight["detection_method"], "Not found")],
    ])
for text in flight["notes"] if flight["flight_detected"] else []:
    ui.note(ui.escape(text))

shown = frame
if flight["flight_detected"] and flight["release_utc"]:
    if st.toggle("Show only the minute around the drop", value=True):
        near = pd.to_datetime(frame["time_utc"], utc=True, format="ISO8601")
        margin = pd.Timedelta("30s")
        shown = frame[near.between(pd.to_datetime(flight["release_utc"]) - margin,
                                   pd.to_datetime(flight["landing_utc"]) + margin)]

ui.dots(shown, "height_m", "Height above the landing point, metres", ui.HEIGHT_LINE)
left, right = st.columns(2, gap="large")
with left:
    ui.dots(shown, "temp_c", "Temperature, °C", ui.TEMPERATURE_LINE)
    ui.dots(shown, "rh_pct", "Humidity, %", ui.HEIGHT_LINE)
with right:
    ui.dots(shown, "pressure_hpa", "Air pressure, hPa", ui.PRESSURE_LINE)
ui.note("Every reading is a dot; nothing is smoothed. Temperature and humidity changes during a "
        "drop mostly show how the sensor behaves.")

st.header("Photos")
photos = data.get("images.json")
timed = [p for p in photos or [] if p["time_utc"] and p["file"]]
untimed = [p for p in photos or [] if not p["time_utc"] and p["file"]]
if not photos:
    st.write("No photos in this run.")


def describe(photo):
    parts = []
    if photo["height_m"] is None:
        parts.append("height not measured")
    else:
        spread = photo["height_uncertainty_m"]
        parts.append(f"height {photo['height_m']:.0f} m"
                     + ("" if spread is None else f" ± {spread:.0f} m"))
    if photo["time_utc"]:
        spread = photo["time_uncertainty_s"]
        parts.append(f"time {local(photo['time_utc']):%H:%M:%S}"
                     + ("" if spread is None else f" ± {spread:g} s")
                     + f", from the {photo['time_source']}")
    else:
        parts.append("time not measured")
    if not photo["kept"]:
        parts.append(f"rejected: {photo['reject_reason']}")
    return "; ".join(parts).capitalize()


def picture(photo):
    left, right = st.columns(2, gap="medium")
    image = data.get(photo["file"])
    if image is not None:
        left.image(image, width="stretch")
    if photo["class_overlay"]:
        classes = data.get(photo["class_overlay"])
        if classes is not None:
            right.image(ui.enlarge(ui.paint(classes), 960), width="stretch")
    st.write(describe(photo))


if timed:
    times = [local(p["time_utc"]).tz_localize(None).to_pydatetime() for p in timed]
    if len(timed) > 1 and times[0] < times[-1]:
        moment = st.slider("Moment", min_value=times[0], max_value=times[-1], value=times[0],
                           format="HH:mm:ss.S", step=pd.Timedelta("0.1s").to_pytimedelta())
    else:
        moment = times[0]
    picture(timed[min(range(len(times)), key=lambda i: abs(times[i] - moment))])
    ui.class_key()
if untimed:
    st.write(f"{len(untimed)} photos have no capture time.")
    index = st.number_input("Photo without a time", 1, len(untimed), 1)
    picture(untimed[index - 1])
