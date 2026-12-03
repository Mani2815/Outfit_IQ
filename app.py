"""OutfitIQ's Streamlit dashboard, including image upload and camera capture."""
from __future__ import annotations

import colorsys
from io import BytesIO
from time import perf_counter

import pandas as pd
import streamlit as st
from PIL import Image

from outfitiq import hexcode, hue_name, hue_rgb, palette_diagnostics, report


st.set_page_config(page_title="OutfitIQ", page_icon="🎨", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #f8fafc 0%, #eef3f8 100%); color: #172a42; }
    [data-testid="stMain"] h1, [data-testid="stMain"] h2, [data-testid="stMain"] h3,
    [data-testid="stMain"] p, [data-testid="stMain"] label, [data-testid="stMain"] [data-testid="stMarkdownContainer"] {
        color: #172a42 !important;
    }
    [data-testid="stSidebar"] { background: #18263a; }
    [data-testid="stSidebar"] * { color: #f5f8fb; }
    .hero { background: linear-gradient(118deg, #172a42, #2f617b); border-radius: 22px;
            padding: 2rem 2.25rem; color: white; margin: .3rem 0 1.5rem; }
    .hero h1 { color: white !important; margin: 0; font-size: 2.7rem; }
    .hero p { color: #d8e7f0 !important; margin: .4rem 0 0; font-size: 1.1rem; }
    .section-label { color: #203852; font-weight: 700; letter-spacing: .05em; text-transform: uppercase;
                      font-size: .78rem; margin-bottom: .2rem; }
    .palette-card, .tip-card { background: white; color: #172a42 !important; border: 1px solid #dce5ed; border-radius: 14px;
                                padding: 1rem 1.1rem; box-shadow: 0 2px 8px rgba(24, 38, 58, .06); }
    .palette-colour { height: 48px; border-radius: 9px; border: 1px solid rgba(0,0,0,.15); margin-bottom: .5rem; }
    .suggestion-card { min-height: 150px; box-sizing: border-box; border-radius: 14px; padding: 1rem; border: 1px solid rgba(0,0,0,.15);
                       box-shadow: 0 3px 8px rgba(24,38,58,.12); overflow-wrap: break-word; line-height: 1.45; }
    .suggestion-card span { display: inline-block; }
    button[data-baseweb="tab"] { color: #203852 !important; font-weight: 700; }
    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
        background: #ffffff !important; border: 1.5px dashed #6e9aab !important; border-radius: 12px !important;
    }
    [data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] * { color: #172a42 !important; }
    [data-testid="stFileUploader"] button { background: #23718a !important; color: #ffffff !important; }
    [data-testid="stAlert"] { background: #e7f2f6 !important; border: 1px solid #bad6e2 !important; color: #17384a !important; }
    [data-testid="stAlert"] * { color: #17384a !important; }
    [data-testid="stCameraInput"] { max-width: 760px; margin: 0 auto; }
    [data-testid="stCameraInput"] video { max-height: 440px; object-fit: contain; }
    .stButton button, .stDownloadButton button { background: #23718a; color: white; border: none; border-radius: 9px;
                                                  font-weight: 700; padding: .55rem 1rem; }
</style>
""", unsafe_allow_html=True)


def display_analysis(source: Image.Image, clusters: int) -> None:
    """Run the colour analysis and draw the explainable dashboard sections."""
    started = perf_counter()
    centres, shares, diagnostics = palette_diagnostics(source, clusters)
    elapsed_ms = (perf_counter() - started) * 1000
    main = centres[0]
    hue = colorsys.rgb_to_hsv(*(main / 255))[0] * 360
    suggestions = [hue_rgb(hue + 180), hue_rgb(hue + 30), hue_rgb(hue + 120)]

    st.markdown('<div class="section-label">Your analysis</div>', unsafe_allow_html=True)
    image_col, palette_col = st.columns([1.08, 1], gap="large")
    with image_col:
        st.subheader("Your outfit")
        st.image(source, width="stretch")
    with palette_col:
        st.subheader("Detected palette")
        for colour, share in zip(centres, shares):
            c = tuple(map(int, colour))
            st.markdown(f'<div class="palette-card"><div class="palette-colour" style="background:rgb{c};"></div>'
                        f'<b>{hexcode(colour)}</b><span style="float:right">{share:.1f}%</span></div><div style="height:.55rem"></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-label" style="margin-top:1.25rem">Palette coverage graph</div>', unsafe_allow_html=True)
    chart_data = pd.DataFrame({"Colour": [hexcode(colour) for colour in centres], "Coverage (%)": shares.round(1)})
    st.bar_chart(chart_data, x="Colour", y="Coverage (%)", horizontal=True, color="#23718A")

    st.markdown('<div class="section-label" style="margin-top:1.25rem">Model diagnostics</div>', unsafe_allow_html=True)
    metric_1, metric_2, metric_3, metric_4 = st.columns(4)
    metric_1.metric("Model", "K-means")
    metric_2.metric("Clusters (K)", clusters)
    metric_3.metric("Analysis time", f"{elapsed_ms:.0f} ms")
    metric_4.metric("Pixels sampled", f"{diagnostics['sampled_pixels']:,}")
    with st.expander("How it works, technical details, and model performance"):
        st.markdown("""
1. **Prepare image:** the input is converted to RGB; near-white background pixels are filtered to reduce studio-background bias.
2. **Cluster colours:** the unsupervised K-means model groups the remaining RGB pixels into *K* colour centres. A fixed random seed makes the example reproducible.
3. **Rank palette:** groups are sorted by pixel coverage, then displayed as HEX colours and percentages in the graph above.
4. **Recommend accents:** the leading RGB colour is converted to HSV hue. OutfitIQ calculates complementary (+180°), analogous (+30°), and triadic (+120°) accent hues.
        """)
        st.markdown(f"**Diagnostic quality indicators:** foreground pixels: {diagnostics['foreground_ratio']:.1f}% of the image; within-cluster mean squared error: {diagnostics['within_cluster_mse']:.0f}. Lower MSE means sampled colours are more compact around their cluster centres.")
        st.info("K-means is an unsupervised colour-clustering model, not an image-classification model. Therefore it has no classification accuracy score; the displayed time, coverage, and within-cluster error are transparent diagnostics rather than a claimed accuracy percentage.")

    st.markdown('<div class="section-label" style="margin-top:1.5rem">Colour compatibility</div>', unsafe_allow_html=True)
    st.subheader("Try one of these accent directions")
    labels = ["Complementary", "Analogous", "Triadic"]
    notes = ["High-contrast and striking", "Warm and low-contrast", "Balanced and vivid"]
    cols = st.columns(3, gap="medium")
    for column, label, note, colour in zip(cols, labels, notes, suggestions):
        c = tuple(map(int, colour))
        luminance = .299*c[0] + .587*c[1] + .114*c[2]
        ink = "#17212d" if luminance > 155 else "white"
        with column:
            st.markdown(f'<div class="suggestion-card" style="background:rgb{c}; color:{ink};"><b>{label} accent</b><br>'
                        f'<span style="font-size:1.35rem; font-weight:800">{hexcode(colour)}</span><br><span>{note}</span></div>', unsafe_allow_html=True)

    st.markdown('<div class="tip-card" style="margin-top:1.4rem"><b>Why this works</b><br>'
                f'The main detected colour is <b>{hue_name(hue)} ({hexcode(main)})</b>. Complementary accents lie opposite it on the colour wheel; analogous and triadic options offer more harmonious or more energetic combinations.</div>', unsafe_allow_html=True)
    output = report(source, centres, shares)
    buffer = BytesIO(); output.save(buffer, format="PNG")
    st.download_button("Download analysis report (PNG)", buffer.getvalue(), "outfitiq_analysis.png", "image/png", use_container_width=True)


st.markdown('<div class="hero"><h1>OutfitIQ</h1><p>Turn an outfit image into an explainable colour story and confident accent ideas.</p></div>', unsafe_allow_html=True)
with st.sidebar:
    st.header("Analysis settings")
    clusters = st.slider("Dominant colours (K)", min_value=2, max_value=8, value=4,
                         help="How many representative colour groups should OutfitIQ find?")
    st.divider()
    st.markdown("**For clearer results**")
    st.caption("Use even lighting, a focused garment, and a simple light background.")

upload_tab, camera_tab = st.tabs(["Upload an image", "Use live camera"])
source_file = None
with upload_tab:
    st.write("Choose a JPG or PNG from your device.")
    source_file = st.file_uploader("Clothing image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
with camera_tab:
    st.write("Take a clear photo of the outfit. Your browser may ask permission to use the camera.")
    camera_file = st.camera_input("Capture outfit image")
    if camera_file is not None:
        source_file = camera_file

st.divider()
st.markdown('<div class="section-label">About the model</div>', unsafe_allow_html=True)
st.subheader("How OutfitIQ works")
flow_1, flow_2, flow_3 = st.columns(3, gap="medium")
with flow_1:
    st.markdown('<div class="palette-card"><b>1. Prepare</b><br>Converts the image to RGB and filters near-white background pixels.</div>', unsafe_allow_html=True)
with flow_2:
    st.markdown('<div class="palette-card"><b>2. Cluster</b><br>K-means groups similar garment pixels into K representative colours.</div>', unsafe_allow_html=True)
with flow_3:
    st.markdown('<div class="palette-card"><b>3. Explain</b><br>Coverage, HEX values, and colour-wheel accents turn clusters into useful suggestions.</div>', unsafe_allow_html=True)
st.caption("Model: deterministic, unsupervised K-means colour clustering. After analysis, the app shows a coverage graph, processing time, sampled-pixel count, and within-cluster MSE. These are diagnostic indicators, not a classification-accuracy score.")

if source_file is None:
    st.info("Choose **Upload an image** or **Use live camera** to begin. The included input_outfit.png is available for a quick demo.")
else:
    try:
        display_analysis(Image.open(source_file).convert("RGB"), clusters)
    except Exception as exc:
        st.error(f"The image could not be analysed: {exc}")
