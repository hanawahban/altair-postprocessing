import streamlit as st

import data
import ui
from data import contracts

ui.shore()
st.title("CanSat detail against satellite detail")
st.write("The same ground at different pixel sizes. The satellites show what changed over the "
         "years. The CanSat shows present-day detail only.")

patches = data.get("scales/index.json")
if not patches:
    st.write("Not produced yet. This needs drop photos with control points. Run "
             "`python -m altair_post gcp --run <run_id> --file <photo>`, then "
             "`python -m altair_post all --run <run_id>`.")
    st.stop()

patch = patches[0]
if len(patches) > 1:
    patch = st.selectbox("Patch", patches, format_func=lambda p: p["caption"])
st.markdown(f"**{patch['caption']}**")

for start in range(0, len(patch["panels"]), 3):
    for column, panel in zip(st.columns(3, gap="medium"), patch["panels"][start:start + 3]):
        classes = data.get(panel["file"])
        column.markdown(f"**{panel['label']}**")
        if classes is None:
            column.write("Not produced.")
            continue
        column.image(ui.enlarge(ui.paint(classes), 420), width="stretch")
ui.class_key()

st.header("Share of each surface")
fractions = data.get("scales/fractions.csv")
if fractions is None:
    st.write("Not produced yet. Run `python -m altair_post export --run <run_id>`.")
else:
    part = fractions[fractions["patch_id"] == patch["id"]]
    names = {"cansat": "CanSat", "sentinel2": "Sentinel-2", "landsat": "Landsat"}
    rows = []
    for (source, size), group in part.groupby(["source", "resolution_m"], sort=False):
        share = dict(zip(group["class"], group["fraction"]))
        rows.append([f"{names.get(source, source)}, {size:g} m"]
                    + [f"{share[n]:.0%}" if n in share else "not measured"
                       for n in contracts.CLASS_IDS])
    ui.table(["Source"] + [contracts.CLASS_LABELS[n] for n in contracts.CLASS_IDS], rows)
    ui.note("Satellite panels cover whole satellite pixels, so their edges extend a little beyond "
            "the photo.")
