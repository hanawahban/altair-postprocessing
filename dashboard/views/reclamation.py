import altair as alt
import pandas as pd
import streamlit as st
from PIL import Image

import data
import ui
from data import contracts

ui.shore()
st.title("Land reclamation")

AREAS = {"study": "Study area", "control": "Control area"}
choice = st.radio("Area", list(AREAS), format_func=AREAS.get, horizontal=True)
NOT_YET = "Not produced yet. Run `python -m altair_post change`, then `python -m altair_post export`."
if choice == "control" and data.map_entry("control", "before", "classes") is None:
    st.write("No control area has been exported. Choose one by setting `control_aoi` in "
             "`config.yaml`, then run `python -m altair_post change` and `export`.")
    st.stop()

entries = []
columns = st.columns(2, gap="large")
for column, epoch in zip(columns, ["before", "after"]):
    found = data.map_entry(choice, epoch, "classes")
    with column:
        if found is None:
            st.write(NOT_YET)
            continue
        entry, classes = found
        entries.append(entry)
        st.markdown(f"**{entry['epoch_label']}**")
        image = ui.enlarge(ui.paint(classes), 520)
        st.image(ui.scale_bar(image, entry["pixel_size_m"] * classes.shape[1] / image.width),
                 width="stretch")
        photo = data.map_entry(choice, epoch, "true_colour")
        if photo is not None:
            st.image(ui.enlarge(Image.fromarray(photo[1][:, :, :3]), 520), width="stretch")
if entries:
    ui.class_key(["water", "built_up", "bare_reclaimed", "vegetation"])

st.header("Area through time")
series = data.get("area_timeseries.csv")
if series is None or not (series["aoi"] == choice).any():
    st.write(NOT_YET)
else:
    frame = series[series["aoi"] == choice].copy()
    frame["Surface"] = frame["class"].map(contracts.CLASS_LABELS)
    names = [n for n in contracts.CLASS_IDS if n in set(frame["class"])]
    colour = alt.Color("Surface:N", scale=alt.Scale(
        domain=[contracts.CLASS_LABELS[n] for n in names],
        range=[contracts.CLASS_COLOURS[n] for n in names]), legend=None)
    base = alt.Chart(frame).encode(
        x=alt.X("year:Q", title=None, scale=alt.Scale(zero=False, nice=False, padding=10),
                axis=alt.Axis(format="d", grid=False)), color=colour)
    bands = base.mark_errorbar(thickness=1.5).encode(
        y=alt.Y("ci_low:Q", title="Hectares"), y2="ci_high:Q")
    dots = base.mark_circle(size=40, opacity=1).encode(
        y=alt.Y("area_ha:Q", title="Hectares"),
        tooltip=[alt.Tooltip("year:Q", title="Year"), alt.Tooltip("Surface:N"),
                 alt.Tooltip("area_ha:Q", title="Hectares", format=".0f"),
                 alt.Tooltip("n_scenes:Q", title="Scenes")])
    ui.class_key(names)
    ui.show_chart((bands + dots).properties(height=320))
    sensors = ", ".join(sorted(frame["sensor"].unique()))
    ui.note(f"One dot per year with data ({sensors}, months {frame['months'].iloc[0]}). Bars are "
            "95% ranges, shown only for years with enough scenes. Years without a dot were not "
            "measured.")

st.header("What turned into what")
matrix = data.get("change_matrix.csv")
if matrix is None or not (matrix["aoi"] == choice).any():
    st.write(NOT_YET)
else:
    rows = matrix[(matrix["aoi"] == choice) & (matrix["from_class"] != matrix["to_class"])
                  & (matrix["area_ha"] > 0)].sort_values("area_ha", ascending=False)
    most = rows["area_ha"].max()
    st.write(f"From {matrix['from_epoch'].iloc[0]} to {matrix['to_epoch'].iloc[0]}.")
    ui.table(["From", "To", "Hectares", "95% range"], [
        [ui.swatch(r.from_class), ui.swatch(r.to_class),
         f"<span class='bar' style='width:{8 * r.area_ha / most:.2f}rem;"
         f"background:{contracts.CLASS_COLOURS[r.to_class]}'></span>{r.area_ha:.0f}",
         "not measured" if pd.isna(r.ci_low) else f"{r.ci_low:.0f} to {r.ci_high:.0f}"]
        for r in rows.itertuples()])

st.header("How far to trust the maps")
accuracy = data.get("accuracy.csv")
if accuracy is None:
    st.write(NOT_YET)
else:
    def show(value):
        return "not measured" if pd.isna(value) else f"{value:.2f}"

    for reference, heading, text in [
            ("human_labels", "Accuracy against points labelled by us",
             "Not measured yet: nobody has labelled the validation points."),
            ("worldcover", "Agreement with ESA WorldCover (this is not accuracy)",
             "Not produced yet.")]:
        st.markdown(f"**{heading}**")
        part = accuracy[accuracy["reference"] == reference]
        if part.empty:
            st.write(text)
            continue
        ui.table(["Period", "Method", "Surface", "Precision", "Recall", "F1", "Points",
                  "Overall", "Kappa"], [
            [ui.escape(r.epoch), ui.escape(r.method), ui.swatch(r[2]), show(r.precision),
             show(r.recall), show(r.f1), f"{r.support:.0f}", show(r.overall_accuracy),
             show(r.kappa)]
            for r in part.itertuples(index=False)])

if entries:
    st.header("Satellite scenes used")
    for entry in entries:
        st.write(f"{entry['epoch_label']}: {len(entry['scene_dates'])} {entry['sensor']} scenes, "
                 f"{entry['pixel_size_m']:g} m pixels, {entry['crs']}.")
        with st.expander("Scene dates"):
            st.write(", ".join(entry["scene_dates"]))
