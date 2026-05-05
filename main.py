# app_beautiful_ui.py
"""
Pet Breed Finder — Beautiful Streamlit UI (light theme, black text)
- Model path: /mnt/data/best_model.keras
- classes.json must be next to this file
- Banner uses uploaded image at /mnt/data/0f6802dd-9ab0-4f0d-937b-3bdc8276bd4c.png (alias banner.jpg fallback)
- No Grad-CAM; simple, clean UI with prediction and CSV export.
"""

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps, __version__ as PILLOW_VERSION
import json
import io
import os
import matplotlib.pyplot as plt

# -----------------------
# PAGE CONFIG — must be first Streamlit call
# -----------------------
st.set_page_config(page_title="Pet Breed Finder — Classifier", layout="wide")

# -----------------------
# CSS (light theme, black text)
# -----------------------
css = """
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');

/* Global font & text color (black) */
html, body, [class^="css"]  {
    font-family: 'Inter', sans-serif;
    color: black !important;
}

/* Theme accents (dog colors) */
:root{
  --accent: #3B82F6;     /* blue */
  --accent-2: #F97316;   /* orange */
  --glass-bg: rgba(255,255,255,0.85);
  --glass-border: rgba(0,0,0,0.08);
  --card-radius: 14px;
  --card-padding: 18px;
  --muted: rgba(0,0,0,0.60);
}

/* Main background (light) */
section.main > div {
    background: transparent !important;
}
main, section.main {
    background: linear-gradient(180deg, #ffffff 0%, #f6f7f9 50%, #eef0f2 100%) !important;
    background-attachment: fixed !important;
}


/* Sidebar background (light) */
section[data-testid="stSidebar"] > div {
    background: rgba(255,255,255,0.95) !important;
    backdrop-filter: blur(4px);
    border-right: 1px solid rgba(0,0,0,0.06);
    color: black !important;
}

/* Card style (light glass) */
.card {
    background: var(--glass-bg);
    backdrop-filter: blur(6px);
    border-radius: var(--card-radius);
    padding: var(--card-padding);
    border: 1px solid var(--glass-border);
    box-shadow: 0 8px 20px rgba(0,0,0,0.06);
    color: black !important;
}

/* Hero */
.hero {
    padding: 22px;
    margin-bottom: 18px;
    border-radius: 14px;
    background: linear-gradient(90deg, rgba(59,130,246,0.08), rgba(249,115,22,0.06));
    box-shadow: 0 8px 30px rgba(0,0,0,0.06);
    display:flex;
    gap:14px;
    align-items:center;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(90deg, var(--accent), var(--accent-2));
    border-radius: 10px;
    border: none;
    color: white !important;
    padding: 8px 14px;
    font-weight: 700;
    box-shadow: 0 4px 12px rgba(0,0,0,0.12);
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.98);
    padding: 12px;
    border-radius: 10px;
    border: 1px solid rgba(0,0,0,0.06);
    color: black !important;
}

/* Subtle text */
.subtle { color: var(--muted) !important; font-size:13px; }

/* Footer */
.app-footer { color: rgba(0,0,0,0.6); font-size: 13px; padding: 14px 0; text-align:center; }

</style>
"""
st.markdown(css, unsafe_allow_html=True)

# -----------------------
# Banner configuration
# -----------------------
# Use the uploaded file path as the banner image URL per your environment.

LOCAL_BANNER = os.path.abspath("banner.jpg")
UPLOADED_BANNER = "banner.jpg"

if os.path.exists(LOCAL_BANNER):
    BANNER_PATH = LOCAL_BANNER
elif os.path.exists(UPLOADED_BANNER):
    BANNER_PATH = UPLOADED_BANNER
else:
    BANNER_PATH = None

if BANNER_PATH:
    banner_html = f'''
        <img src="file://{BANNER_PATH}" 
             style="width:100%; max-height:180px; object-fit:cover;
                    border-radius:14px; box-shadow:0 8px 20px rgba(0,0,0,0.10);">
    '''
else:
    banner_html = '''
        <div style="
            width:72px;height:72px;border-radius:12px;
            background:linear-gradient(135deg,#3B82F6,#F97316);
            display:flex;align-items:center;justify-content:center;">
            <span style="font-size:34px;color:white">🐶</span>
        </div>
    '''

# -----------------------
# Hero HTML (light theme, black text)
# -----------------------
st.markdown(
    f"""
    <div class="hero card">
      <div>{banner_html}</div>
      <div style="flex:1">
        <h1 style="margin:0; font-size:26px; color:black;">Pet Breed Finder — Classifier</h1>
        <div class="subtle" style="margin-top:6px; color:var(--muted);">Upload a dog photo and get predictions across 120 breeds. Clean, production-ready UI.</div>
      </div>
      <div style="flex:0 0 240px; text-align:right;">
        <div class="subtle" style="font-size:12px; color:var(--muted);">Model</div>
        <div style="font-weight:700; color:black;">MobileNetV2 (Deployed)</div>
        <div style="height:6px;"></div>
        <div style="font-size:12px;" class="subtle">PIL: {PILLOW_VERSION}</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------
# Config & model loading
# -----------------------
MODEL_PATH = "best_model.keras"   # path to your saved model
CLASSES_PATH = "classes.json"
DEFAULT_TARGET_SIZE = (224, 224)
TOP_K_DEFAULT = 5

@st.cache_resource
def load_model(path=MODEL_PATH):
    return tf.keras.models.load_model(path)

@st.cache_resource
def load_classes(path=CLASSES_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

# Load model & classes with error handling
try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load model at {MODEL_PATH}: {e}")
    st.stop()

try:
    class_names = load_classes()
except Exception as e:
    st.error(f"Could not load classes.json at {CLASSES_PATH}: {e}")
    st.stop()

# Get model input target size (H, W) robustly
def get_model_target_size(model):
    try:
        input_shape = model.input_shape
        if isinstance(input_shape, list):
            input_shape = input_shape[0]
        if len(input_shape) == 4:
            # channels-last: (None, H, W, C)
            if input_shape[1] is not None and input_shape[2] is not None:
                return (int(input_shape[1]), int(input_shape[2]))
            # channels-first: (None, C, H, W)
            if input_shape[2] is not None and input_shape[3] is not None:
                return (int(input_shape[2]), int(input_shape[3]))
    except Exception:
        pass
    return DEFAULT_TARGET_SIZE

TARGET_SIZE = get_model_target_size(model)

# Pillow resampling compatibility
from PIL import Image as PILImage
try:
    Resampling = PILImage.Resampling
except AttributeError:
    class _Res:
        LANCZOS = PILImage.LANCZOS
        BILINEAR = PILImage.BILINEAR
    Resampling = _Res()

# Preprocess function (resizes to model target size and scales to [0,1])
def preprocess_pil(img_pil, target_size=TARGET_SIZE):
    if img_pil.mode != "RGB":
        img_pil = img_pil.convert("RGB")
    img_resized = ImageOps.fit(img_pil, target_size, method=Resampling.LANCZOS)
    arr = np.array(img_resized).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

# Prediction utility
def predict_image(img_pil, top_k=TOP_K_DEFAULT):
    x = preprocess_pil(img_pil)
    preds = model.predict(x)[0]
    top_idx = preds.argsort()[-top_k:][::-1]
    results = [(class_names[i], float(preds[i]), int(i)) for i in top_idx]
    return results, preds

# -----------------------
# Layout: main two columns
# -----------------------
left_col, right_col = st.columns([2, 1], gap="large")

with left_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Upload an Image")
    st.markdown('<div class="subtle">JPG / PNG — Camera photos recommended</div>', unsafe_allow_html=True)

    # File uploader (single or multiple)
    uploaded_files = st.file_uploader("Drag & drop or browse", type=["jpg", "jpeg", "png"], accept_multiple_files=True)

    # Camera input for demos
    use_camera = st.checkbox("Use camera input (demo)", value=False)
    cam_img = None
    if use_camera:
        cam_img = st.camera_input("Take a photo")

    st.write("")  # spacing

    # Top-K selector & predict button
    col1, col2 = st.columns([1, 1])
    with col1:
        top_k = st.slider("Top-K", min_value=1, max_value=10, value=TOP_K_DEFAULT)
    with col2:
        predict_btn = st.button("Predict", help="Run model on the uploaded image(s)")

    st.markdown('</div>', unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Model Info")
    st.markdown(f"**Model path:** `{MODEL_PATH.split(os.sep)[-1]}`  \n**Input size:** {TARGET_SIZE}  \n**Classes:** {len(class_names)}")
    if st.button("Show model summary"):
        stream = io.StringIO()
        model.summary(print_fn=lambda x: stream.write(x + "\n"))
        st.code(stream.getvalue(), language="text")
    st.markdown("---")
    st.subheader("Tips")
    st.markdown("""
    - Upload clear images (dog centered, good lighting).
    - If confidence is low (< 40%), try cropping the dog tightly.
    - Use camera input for quick live demos.
    """)
    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------
# Result display helper
# -----------------------
def display_prediction_card(img_pil, results, preds, image_name="image"):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    cols = st.columns([1, 2])
    with cols[0]:
        st.image(img_pil, use_container_width=True, width=320)
    with cols[1]:
        st.markdown("### Predictions")
        for name, prob, idx in results:
            percent = prob * 100
            st.markdown(f"**{name}** — {percent:.2f}%")
        # Bar chart for top-K
        bars = {r[0]: r[1] for r in results[::-1]}
        st.bar_chart(data=bars, height=200)

        # Download CSV of top-K
        import pandas as pd
        df = pd.DataFrame({
            "class": [r[0] for r in results],
            "probability": [r[1] for r in results]
        })
        csv_buf = df.to_csv(index=False).encode('utf-8')
        st.download_button(f"Download {image_name} results (CSV)", data=csv_buf, file_name=f"{image_name}_prediction.csv", mime="text/csv")

    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------
# Prediction flow
# -----------------------
def handle_single_image(uploaded, name="image"):
    # uploaded can be BytesIO, UploadedFile or camera bytes
    try:
        if isinstance(uploaded, bytes):
            img = Image.open(io.BytesIO(uploaded))
        else:
            img = Image.open(uploaded)
    except Exception as e:
        st.error(f"Could not open image {name}: {e}")
        return

    st.subheader("Input Image")
    st.image(img, use_container_width=True)

    # predict
    try:
        with st.spinner("Running model..."):
            results, preds = predict_image(img, top_k=top_k)
    except ValueError as e:
        st.error("Shape mismatch detected when calling model.predict.")
        st.error(f"Model expects input shape: {model.input_shape}")
        st.error(f"Image after preprocessing has shape: {preprocess_pil(img).shape}")
        st.error(f"Full error: {e}")
        return

    display_prediction_card(img, results, preds, image_name=name)

    # low confidence suggestion
    if results[0][1] < 0.4:
        st.info("Low confidence. Try cropping the dog more tightly or use a clearer photo.")

# If predict button clicked, run on camera image first (if used) else on uploaded_files
if predict_btn:
    if use_camera and cam_img is not None:
        handle_single_image(cam_img, name="camera_image")
    elif uploaded_files and len(uploaded_files) > 0:
        # multiple files: run sequentially
        for f in uploaded_files:
            fname = getattr(f, "name", "image")
            handle_single_image(f, name=os.path.splitext(fname)[0])
    else:
        st.warning("Please upload one or more images or use the camera input, then click Predict.")

# -----------------------
# Footer
# -----------------------
st.markdown('<div class="app-footer">Made with ❤️ — Pet Breed Finder • Streamlit</div>', unsafe_allow_html=True)