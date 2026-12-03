# OutfitIQ

OutfitIQ is an explainable computer-vision Streamlit application for clothing colour analysis. It extracts a dominant palette from a JPG/PNG outfit photograph using a self-contained K-means implementation and turns the leading colour into complementary, analogous and triadic accent suggestions.

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

In the browser, use either **Upload an image** or **Use live camera**, choose the number of dominant colours (K), review the visual explanation, and download the generated PNG report. The camera option uses Streamlit's `st.camera_input` and will request browser camera permission only when you activate it. For command-line testing, `outfitiq.py` remains available:

```bash
python outfitiq.py --input input_outfit.png --output output_analysis.png --clusters 4
```

Use a well-lit clothing photograph with the garment filling most of the frame. A plain or uncluttered background improves the palette because the program filters near-white background pixels rather than identifying garments semantically.
