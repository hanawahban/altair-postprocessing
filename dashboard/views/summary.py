import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

import data
import ui

photo = data.map_entry("study_10m", "current", "true_colour")
if photo is None:
    ui.banner()
else:
    meta = photo[0]
    ui.banner(photo[1], f"{meta['sensor']} true colour, {meta['epoch_label']}, "
                        f"{meta['pixel_size_m']} m pixels. Contains modified Copernicus Sentinel data.")

before = data.map_entry("study", "before", "classes")
after = data.map_entry("study", "after", "classes")
if before is None or after is None:
    st.write("Maps not produced yet. Run `python -m altair_post change`, then "
             "`python -m altair_post export`.")
else:
    labels = before[0]["epoch_label"], after[0]["epoch_label"]
    split = st.slider(f"Drag to compare {labels[0]} (left) with {labels[1]} (right)",
                      0, 100, 50, format="%d%%")
    cut = round(before[1].shape[1] * split / 100)
    mixed = np.concatenate([before[1][:, :cut], after[1][:, cut:]], axis=1)
    image = ui.enlarge(ui.paint(mixed))
    factor = image.width / mixed.shape[1]
    if 0 < cut < mixed.shape[1]:
        ImageDraw.Draw(image).line([(cut * factor, 0), (cut * factor, image.height)],
                                   fill="white", width=4)
    st.image(ui.scale_bar(image, before[0]["pixel_size_m"] / factor), width="stretch")
    ui.class_key(["water", "built_up", "bare_reclaimed", "vegetation"])
    ui.note(f"{before[0]['sensor']} class maps, north up.")

matrix = data.get("change_matrix.csv")
if matrix is not None:
    moved = matrix[(matrix["aoi"] == "study") & (matrix["from_class"] == "water")]
    parts = []
    for target, words in [("built_up", "built-up"), ("bare_reclaimed", "bare or reclaimed")]:
        row = moved[moved["to_class"] == target]
        if len(row):
            r = row.iloc[0]
            parts.append(f"{r.area_ha:.0f} hectares became {words} land "
                         f"(95% range {r.ci_low:.0f} to {r.ci_high:.0f})")
    if parts:
        first = moved.iloc[0]
        st.write(f"Of the ground that was water in {first.from_epoch}, by {first.to_epoch} "
                 + " and ".join(parts) + ".")
        ui.note("Telling built-up from bare ground apart is much less reliable than telling land "
                "from water. The ranges cover which satellite scenes were used, not mistakes in "
                "classification, which have not yet been measured against hand-labelled points.")

st.header("Mission scorecard")
scores = data.get("scorecard.csv")
if scores is None:
    st.write("Not produced yet. Run `python -m altair_post scorecard`.")
else:
    rows = []
    for r in scores.astype(object).fillna("").itertuples():
        detail = ". ".join(t for t in (str(r.measured), str(r.reason)) if t)
        result = f"<strong>{ui.escape(r.status.capitalize())}</strong>"
        if detail:
            result += f"<br><span class='note'>{ui.escape(detail)}</span>"
        rows.append([ui.escape(r.criterion), ui.escape(r.target), result])
    ui.table(["What we set out to do", "Target", "Result"], rows)
