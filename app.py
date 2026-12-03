"""OutfitIQ's Streamlit dashboard, including image upload and camera capture."""
from __future__ import annotations

import colorsys
from io import BytesIO
from time import perf_counter

import pandas as pd
import streamlit as st
from PIL import Image

from outfitiq import cluster_feature_map, hexcode, hue_name, hue_rgb, palette_diagnostics, report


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
    [data-testid="stMainBlockContainer"] { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1180px; }
    .hero { background: linear-gradient(118deg, #172a42, #2f617b); border-radius: 20px;
            padding: 1.35rem 1.75rem; color: white; margin: .15rem 0 1.15rem; }
    .hero h1 { color: white !important; margin: 0; font-size: 2.25rem; line-height: 1.1; }
    .hero p { color: #d8e7f0 !important; margin: .35rem 0 0; font-size: 1.03rem; max-width: 48rem; }
    .hero-kicker { color: #9fd0df !important; letter-spacing: .09em; text-transform: uppercase; font-size: .72rem; font-weight: 800; margin-bottom: .35rem !important; }
    .section-label { color: #203852; font-weight: 700; letter-spacing: .05em; text-transform: uppercase;
                      font-size: .78rem; margin-bottom: .2rem; }
    .palette-card, .tip-card { background: white; color: #172a42 !important; border: 1px solid #dce5ed; border-radius: 14px;
                                padding: 1rem 1.1rem; box-shadow: 0 2px 8px rgba(24, 38, 58, .06); }
    .start-panel { background: rgba(255,255,255,.76); border: 1px solid #d8e4ed; border-radius: 16px;
                   padding: 1.15rem 1.2rem .25rem; box-shadow: 0 4px 16px rgba(24,38,58,.05); }
    .source-hint { color: #60758a !important; margin: -.1rem 0 .45rem; font-size: .94rem; }
    .step-card { height: 100%; background: #fff; border: 1px solid #dce5ed; border-radius: 12px; padding: .85rem 1rem; }
    .step-number { color: #23718a !important; font-size: .74rem; letter-spacing: .07em; font-weight: 800; text-transform: uppercase; }
    .step-card b { display: block; margin: .16rem 0; }
    .palette-colour { height: 48px; border-radius: 9px; border: 1px solid rgba(0,0,0,.15); margin-bottom: .5rem; }
    .suggestion-card { min-height: 150px; box-sizing: border-box; border-radius: 14px; padding: 1rem; border: 1px solid rgba(0,0,0,.15);
                       box-shadow: 0 3px 8px rgba(24,38,58,.12); overflow-wrap: break-word; line-height: 1.45; }
    .suggestion-card span { display: inline-block; }
    button[data-baseweb="tab"] { color: #203852 !important; font-weight: 700; padding: .5rem 1rem; }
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
    image_col, palette_col = st.columns([1.25, 1], gap="large")
    with image_col:
        original_col, preview_col = st.columns(2, gap="small")
        with original_col:
            st.subheader("Your outfit")
            st.image(source, width="stretch")
        with preview_col:
            st.subheader("K-means feature map")
            st.image(cluster_feature_map(source, centres), width="stretch")
            st.caption("Each retained RGB pixel is replaced by its assigned learned colour centre. The neutral area is filtered background.")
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

    st.markdown('<div class="section-label" style="margin-top:1.25rem">Model performance visualizations</div>', unsafe_allow_html=True)
    st.caption("Live diagnostic profile for this image. K-means is unsupervised, so these charts report clustering quality and runtime rather than a classification-accuracy score.")
    profile_ks = sorted({2, clusters, 4, 6, 8})
    profile_rows = []
    for profile_k in profile_ks:
        profile_started = perf_counter()
        _, _, profile_diagnostics = palette_diagnostics(source, profile_k)
        profile_rows.append({
            "K (colours)": profile_k,
            "Within-cluster MSE": round(profile_diagnostics["within_cluster_mse"], 1),
            "Runtime (ms)": round((perf_counter() - profile_started) * 1000, 1),
        })
    profile = pd.DataFrame(profile_rows).set_index("K (colours)")
    quality_col, runtime_col, coverage_col = st.columns(3, gap="medium")
    with quality_col:
        st.markdown("**Clustering quality**")
        st.line_chart(profile[["Within-cluster MSE"]], color="#23718A", height=220)
        st.caption("Lower MSE = tighter colour groups.")
    with runtime_col:
        st.markdown("**Processing time**")
        st.bar_chart(profile[["Runtime (ms)"]], color="#4F84A0", height=220)
        st.caption("Measured on the current image and device.")
    with coverage_col:
        st.markdown("**Image coverage**")
        coverage = pd.DataFrame({"Share (%)": [diagnostics["foreground_ratio"], 100 - diagnostics["foreground_ratio"]]}, index=["Clothing / foreground", "Filtered background"])
        st.bar_chart(coverage, color="#7BAF9E", height=220)
        st.caption("Shows how much of the image informed the palette.")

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


def remember_image_source(widget_key: str) -> None:
    """Keep a camera or upload image available after Streamlit reruns the page."""
    image_file = st.session_state.get(widget_key)
    if image_file is not None:
        st.session_state["analysis_source_bytes"] = image_file.getvalue()


st.markdown('''<div class="hero">
    <p class="hero-kicker">Explainable colour analysis</p>
    <h1>OutfitIQ</h1>
    <p>Upload an outfit image and get a clear dominant palette, coverage graph, and colour-theory accent ideas.</p>
</div>''', unsafe_allow_html=True)
with st.sidebar:
    st.header("OutfitIQ")
    page = st.radio("Navigate", ["Analyse outfit", "About project"], label_visibility="collapsed")
    st.divider()
    st.header("Analysis settings")
    clusters = st.slider("Dominant colours (K)", min_value=2, max_value=8, value=4,
                         help="How many representative colour groups should OutfitIQ find?")
    st.divider()
    st.markdown("**For clearer results**")
    st.caption("Use even lighting, a focused garment, and a simple light background.")

source_file = None
if page == "Analyse outfit":
    st.markdown('<div class="start-panel"><div class="section-label">Start an analysis</div><h3 style="margin:.1rem 0 .15rem">Choose an image source</h3><p class="source-hint">Use one focused outfit image. Upload a saved photo or capture one with your camera.</p></div>', unsafe_allow_html=True)
    camera_tab, upload_tab = st.tabs(["📷  Use live camera", "⇧  Upload a photo"])
    with camera_tab:
        st.caption("Take a clear photo of the outfit. Your browser may ask permission to use the camera.")
        st.camera_input("Capture outfit image", key="camera_capture", on_change=remember_image_source,
                        args=("camera_capture",))
    with upload_tab:
        st.file_uploader("⇧  Upload a JPG or PNG", type=["jpg", "jpeg", "png"], key="photo_upload",
                         on_change=remember_image_source, args=("photo_upload",))
    saved_source = st.session_state.get("analysis_source_bytes")
    if saved_source is not None:
        source_file = BytesIO(saved_source)

if page == "About project":
    st.markdown('<div class="section-label">Project guide</div>', unsafe_allow_html=True)
    st.subheader("What is OutfitIQ?")
    st.write("OutfitIQ is an explainable computer-vision application that analyses a clothing image, identifies its dominant colours, and recommends compatible accent colours. It makes each recommendation understandable by showing the detected palette, colour coverage, HEX codes, and the colour-theory relationship behind the suggestion.")

    st.subheader("How it works")
    flow_1, flow_2, flow_3 = st.columns(3, gap="medium")
    with flow_1:
        st.markdown('<div class="palette-card"><b>1. Prepare image</b><br>Converts the image to RGB and filters near-white background pixels.</div>', unsafe_allow_html=True)
    with flow_2:
        st.markdown('<div class="palette-card"><b>2. Cluster colours</b><br>K-means groups similar garment pixels into K representative colours.</div>', unsafe_allow_html=True)
    with flow_3:
        st.markdown('<div class="palette-card"><b>3. Explain results</b><br>Coverage, HEX values, and colour-wheel accents turn clusters into useful suggestions.</div>', unsafe_allow_html=True)

    with st.expander("Technical details and model performance", expanded=True):
        st.markdown("""
        - **Model:** deterministic, unsupervised K-means colour clustering.
        - **Image processing:** Pillow converts uploaded JPG/PNG images to RGB; NumPy represents the image as pixel data.
        - **Background handling:** near-white pixels are filtered so a plain studio background does not dominate the palette.
        - **Colour theory:** the leading hue generates complementary (+180°), analogous (+30°), and triadic (+120°) accents.
        - **Diagnostics after analysis:** palette coverage graph, analysis time, number of sampled pixels, foreground ratio, and within-cluster mean squared error (MSE).
        """)
        st.info("K-means is not an image-classification model, so it has no classification-accuracy score. Lower within-cluster MSE indicates sampled colours are more compact around their colour centres.")

    detail_left, detail_right = st.columns(2, gap="large")
    with detail_left:
        st.subheader("Input requirements")
        st.markdown("""
        - Use a JPG or PNG image.
        - Keep clothing large and clearly visible in the frame.
        - Prefer even lighting, visible colours, and a simple light background.
        - Avoid strong filters, heavy shadows, multiple people, or busy backgrounds.
        """)
    with detail_right:
        st.subheader("What the app produces")
        st.markdown("""
        - Dominant palette with HEX values and pixel coverage.
        - Bar graph of detected colour coverage.
        - Complementary, analogous, and triadic accent options.
        - A downloadable PNG analysis report with an explanation.
        """)

    st.subheader("Project scope and included files")
    st.write("The prototype analyses visible colour distribution; it does not identify garments, fabric type, body shape, skin tone, or personal style. The project folder includes `app.py` (Streamlit UI), `outfitiq.py` (K-means analysis), `requirements.txt`, a README, and example input/output images.")

if page == "Analyse outfit" and source_file is None:
    st.markdown('<div class="section-label" style="margin-top:1.3rem">For the best result</div>', unsafe_allow_html=True)
    tip_1, tip_2, tip_3 = st.columns(3, gap="medium")
    with tip_1:
        st.markdown('<div class="step-card"><span class="step-number">01 · frame</span><b>Focus on the outfit</b><span>Keep the clothing large and easy to see.</span></div>', unsafe_allow_html=True)
    with tip_2:
        st.markdown('<div class="step-card"><span class="step-number">02 · light</span><b>Use even lighting</b><span>Natural or balanced light reveals true colours.</span></div>', unsafe_allow_html=True)
    with tip_3:
        st.markdown('<div class="step-card"><span class="step-number">03 · background</span><b>Keep it simple</b><span>A plain background reduces unwanted colours.</span></div>', unsafe_allow_html=True)
    st.caption("Quick demo: upload the included `input_outfit.png` file from the project folder.")
elif page == "Analyse outfit":
    try:
        display_analysis(Image.open(source_file).convert("RGB"), clusters)
    except Exception as exc:
        st.error(f"The image could not be analysed: {exc}")
