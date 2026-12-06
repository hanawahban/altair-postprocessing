"""Colours, CSS, banner, shoreline, tables, class key, chart style and map drawing."""

import base64
import io
from pathlib import Path

import altair as alt
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

from data import contracts

HERE = Path(__file__).parent

NAVY, BLUE, GOLD = "#13213C", "#1D5D90", "#E5AE41"  # team colours from the MCR
NIGHT = "#101C36"                                    # header and home banner
SEA, SHALLOW, SAND = "#1F6091", "#3E8F8C", "#E2C48A"  # the shoreline edge
MUTED, RULE = "#586378", "#DFE4EC"
HEIGHT_LINE, TEMPERATURE_LINE, PRESSURE_LINE = "#2E8577", "#B0604A", BLUE

CSS = f"""
<style>
  [data-testid="stMain"] {{ overflow-x: clip; container-type: inline-size; }}
  .block-container {{ max-width: 1080px; padding-top: 3.75rem; }}
  header[data-testid="stHeader"] {{ background: {NIGHT}; }}
  header[data-testid="stHeader"] button, header[data-testid="stHeader"] button span {{ color: #fff; }}
  img.stLogo {{ height: 2.9rem; max-width: none; }}
  [data-testid="stTopNavLink"] {{ background: transparent !important; border-radius: 0; }}
  [data-testid="stTopNavLink"] * {{ color: #C5D0E4 !important; }}
  [data-testid="stTopNavLink"][aria-current="page"] {{ box-shadow: inset 0 -2px 0 {GOLD}; }}
  [data-testid="stTopNavLink"][aria-current="page"] * {{ color: #fff !important; }}

  [data-testid="stSidebarNavLink"] {{ background: transparent !important; border-radius: 0; }}
  [data-testid="stSidebarNavLink"][aria-current="page"] {{ box-shadow: inset 3px 0 0 {GOLD}; }}

  /* full-width pieces that break out of the text column */
  .bleed {{ width: 100cqw; margin-left: calc(50% - 50cqw); }}
  .banner {{ background: {NIGHT}; }}
  .banner .inner {{
    max-width: 1080px; margin: 0 auto; padding: 1.8rem 5rem .6rem; box-sizing: border-box;
    display: flex; align-items: center; justify-content: space-between; gap: 2rem;
  }}
  .banner h1 {{ color: #fff; font: 600 2.2rem Montserrat, sans-serif; max-width: none; line-height: 1.18; padding: 0; margin: 0 0 1rem; }}
  .banner p {{ color: #C5D0E4; max-width: 46ch; margin: 0; }}
  .banner img {{ width: 340px; max-width: 40%; }}
  /* banner with a real satellite photo fading into the night colour on the left */
  .banner.photo {{ position: relative; overflow: hidden; min-height: 380px; }}
  .banner.photo .inner {{ position: relative; z-index: 1; min-height: 380px; padding: 2rem 5rem; }}
  .banner.photo .inner > div {{ max-width: 46%; }}
  .banner.photo .land {{
    position: absolute; top: 0; right: 0; bottom: 0; width: 64%; max-width: none;
    object-fit: cover; object-position: 50% 45%;
    -webkit-mask-image: linear-gradient(to right, transparent 0%, #000 55%);
    mask-image: linear-gradient(to right, transparent 0%, #000 55%);
  }}
  .banner.photo .credit {{
    position: absolute; right: 1rem; bottom: .5rem; z-index: 2; margin: 0; max-width: none;
    color: #fff; font-size: .72rem; text-shadow: 0 0 4px #000, 0 0 2px #000;
  }}
  .shore {{ display: block; height: 54px; }}
  .stMain h1 {{ max-width: 22ch; line-height: 1.2; }}
  .stMain h2 {{ margin-top: 2rem; }}
  @media (max-width: 640px) {{
    .banner .inner {{ flex-direction: column-reverse; align-items: flex-start; gap: .8rem; padding: 1rem 1rem .6rem; }}
    .banner h1 {{ font-size: 1.8rem; }}
    .banner img {{ width: 210px; max-width: 70%; align-self: center; }}
    .banner.photo .land {{ width: 100%; opacity: .55; -webkit-mask-image: none; mask-image: none; }}
    .banner.photo .inner > div {{ max-width: none; }}
    .banner.photo .inner {{ min-height: 300px; padding: 1.4rem 1rem; }}
    .stMain h1 {{ font-size: 1.9rem; }}
    .shore {{ height: 34px; }}
  }}

  [data-testid="stImage"] img, [data-testid="stImageContainer"] img {{ border-radius: 0; }}
  p {{ max-width: 70ch; }}
  .scroll {{ overflow-x: auto; }}
  table.plain {{ width: 100%; border-collapse: collapse; margin: .4rem 0 1rem; }}
  table.plain th, table.plain td {{
    text-align: left; padding: .55rem .8rem .55rem 0;
    border: none; border-bottom: 1px solid {RULE}; vertical-align: top;
  }}
  table.plain th {{ font-weight: 600; border-bottom: 2px solid {NAVY}; }}
  table.plain tr {{ border: none; }}
  .key span {{ margin-right: 1.4rem; white-space: nowrap; }}
  div.key {{ margin-bottom: .6rem; display: flex; flex-wrap: wrap; row-gap: .3rem; }}
  .key i {{ display: inline-block; width: .8rem; height: .8rem; margin-right: .4rem; }}
  .bar {{ display: inline-block; height: .7rem; margin-right: .6rem; }}
  .note {{ color: {MUTED}; font-size: .95rem; }}
</style>
"""


def data_uri(svg):
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


# The edge under each banner: open sea, shallows, then new sand.
SHORE = data_uri(
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 54' preserveAspectRatio='none'>"
    f"<path fill='{SAND}' d='M0 0H1200V34C1060 50 930 30 780 40S520 56 380 42S130 36 0 48Z'/>"
    f"<path fill='{SHALLOW}' d='M0 0H1200V25C1070 40 920 20 770 30S520 46 370 32S130 25 0 38Z'/>"
    f"<path fill='{NIGHT}' d='M0 0H1200V14C1060 30 920 8 760 19S520 35 360 20S130 13 0 27Z'/>"
    "</svg>"
)


def shore():
    """Thin shoreline under the header, for the inner pages."""
    st.html(f"<div class='bleed'><img class='shore' style='width:100%' src='{SHORE}' alt=''></div>")


def jpeg_uri(picture):
    """A picture array as a small JPEG data address, for use inside the page."""
    buffer = io.BytesIO()
    Image.fromarray(np.asarray(picture)[:, :, :3]).save(buffer, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def banner(picture=None, credit=""):
    """Large banner for the first page. picture: the exported satellite photo, if any."""
    words = ("<div><h1>How has reclamation<br>changed Bahrain's coast?</h1>"
             "<p>We compare years of satellite records with photos from our own CanSat, "
             "dropped from a tower, to see what changed and what a closer view adds.</p></div>")
    if picture is not None:
        st.html(
            "<div class='bleed'><div class='banner photo'>"
            f"<img class='land' src='{jpeg_uri(picture)}' alt='Satellite photo of Bahrain Bay'>"
            f"<div class='inner'>{words}</div>"
            f"<p class='credit'>{escape(credit)}</p></div></div>")
        return
    emblem = data_uri((HERE / "assets" / "altair_emblem.svg").read_text())
    st.html(
        "<div class='bleed'><div class='banner'><div class='inner'>" + words +
        f"<img src='{emblem}' alt='ALTAIR emblem: an eagle under a star, circled by a satellite'>"
        "</div></div>"
        f"<img class='shore' style='width:100%' src='{SHORE}' alt=''></div>"
    )


def escape(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def table(headers, rows):
    """rows hold ready-made HTML: escape any text taken from files first."""
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    st.markdown(
        f"<div class='scroll'><table class='plain'><thead><tr>{head}</tr></thead>"
        f"<tbody>{body}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def swatch(name):
    return (f"<span class='key'><i style='background:{contracts.CLASS_COLOURS[name]}'></i>"
            f"{contracts.CLASS_LABELS[name]}</span>")


def class_key(names=tuple(contracts.CLASS_IDS)):
    st.markdown("<div class='key'>" + "".join(swatch(n) for n in names) + "</div>",
                unsafe_allow_html=True)


def note(text):
    st.markdown(f"<p class='note'>{text}</p>", unsafe_allow_html=True)


def rgb(colour):
    return [int(colour[i:i + 2], 16) for i in (1, 3, 5)]


def paint(classes):
    """Colour a class-number image. 0 (no data) is white."""
    lookup = np.full((len(contracts.CLASS_IDS) + 1, 3), 255, np.uint8)
    for name, value in contracts.CLASS_IDS.items():
        lookup[value] = rgb(contracts.CLASS_COLOURS[name])
    return Image.fromarray(lookup[np.asarray(classes)])


def enlarge(image, width=900):
    factor = max(round(width / image.width), 1)
    return image.resize((image.width * factor, image.height * factor), Image.Resampling.NEAREST)


def scale_bar(image, metres_per_pixel):
    """Draw a bar of a round length in the lower left corner."""
    image = image.convert("RGB")
    span = image.width * metres_per_pixel
    length = max([v for v in (10, 20, 50, 100, 200, 500, 1000, 2000) if v <= span / 4], default=10)
    pixels = length / metres_per_pixel
    draw = ImageDraw.Draw(image)
    size = max(image.width // 40, 12)
    font = ImageFont.load_default(size=size)
    text = f"{length / 1000:g} km" if length >= 1000 else f"{length} m"
    x, y = size, image.height - size
    draw.rectangle([x - size // 2, y - 2 * size, x + pixels + size // 2, y + size // 2], fill="white")
    draw.line([(x, y), (x + pixels, y)], fill=NAVY, width=max(size // 4, 2))
    draw.text((x, y - 1.7 * size), text, fill=NAVY, font=font)
    return image


def style_chart(chart):
    return (
        chart.configure(font="Source Sans Pro, Source Sans 3, sans-serif", background="#FFFFFF")
        .configure_view(strokeWidth=0)
        .configure_axis(
            domain=False, ticks=False, gridColor=RULE, labelColor=MUTED,
            titleColor=MUTED, labelFontSize=13, titleFontSize=13, titleFontWeight="normal",
            labelPadding=8,
        )
    )


def show_chart(chart):
    st.altair_chart(style_chart(chart), theme=None, width="stretch")


def dots(frame, column, title, colour):
    """Every reading as a dot. Nothing is smoothed or joined."""
    st.markdown(f"**{title}**")
    if frame[column].isna().all():
        st.write("Not measured.")
        return
    chart = (
        alt.Chart(frame.dropna(subset=[column]))
        .mark_circle(color=colour, size=14, opacity=0.9)
        .encode(
            x=alt.X("clock:T", title=None, axis=alt.Axis(format="%H:%M:%S", grid=False, labelOverlap=True)),
            y=alt.Y(f"{column}:Q", title=None, scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip("clock:T", title="Time", format="%H:%M:%S"),
                     alt.Tooltip(f"{column}:Q", title=title, format=".2f")],
        )
        .properties(height=190)
    )
    show_chart(chart)
