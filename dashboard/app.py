"""ALTAIR results dashboard.

Run from this folder:  streamlit run app.py -- --data ../outputs/dashboard
It only reads and displays what the pipeline exported.
"""

from pathlib import Path

import streamlit as st

import data
import ui

HERE = Path(__file__).parent

st.set_page_config(page_title="ALTAIR results", layout="wide")
st.logo(str(HERE / "assets" / "altair_header.svg"), size="large")
st.html(ui.CSS)

page = st.navigation(
    [
        st.Page("views/summary.py", title="Summary", default=True),
        st.Page("views/reclamation.py", title="Reclamation"),
        st.Page("views/drop.py", title="The drop"),
        st.Page("views/compare.py", title="CanSat and satellite"),
    ],
    position="top",
)

try:
    found = data.manifest()
    if found is None:
        ui.shore()
        st.title("No results yet")
        st.write("The pipeline has not been run. From the repository folder, run "
                 "`python -m altair_post all`.")
    else:
        if found["data_kind"] == "synthetic":
            st.error("Synthetic test data. Nothing on this page was measured.")
        page.run()
        st.markdown("&nbsp;", unsafe_allow_html=True)
        ui.note("Team ALTAIR, CanSat Bahrain 2026. Data: Copernicus Sentinel-2, USGS Landsat, "
                f"ESA WorldCover. Built {found['built_at'][:10]} from code version "
                f"{found['git_commit']}.")
except data.DataProblem as problem:
    st.error(str(problem))
