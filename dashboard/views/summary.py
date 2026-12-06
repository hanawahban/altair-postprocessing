import streamlit as st

import data
import ui

photo = data.map_entry("study_10m", "current", "true_colour")
if photo is None:
    ui.banner()
else:
    meta = photo[0]
    ui.banner(photo[1], f"{meta['sensor']} true colour, {meta['epoch_label']}, "
                        f"{meta['pixel_size_m']} m pixels. Contains modified Copernicus Sentinel data.")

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
