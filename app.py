# app.py

import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import io
import os
import pandas as pd

# -----------------------
# Page Config
# -----------------------
st.set_page_config(
    page_title="Pet Breed Finder",
    page_icon="dog",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------
# Custom CSS — Modern Glassmorphism + Pet Theme
# -----------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Poppins', sans-serif;
        color: #1e1e1e;
    }

    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #e4edf5 100%);
        background-attachment: fixed;
    }

    .stApp {
        background: transparent;
    }

    /* Glass Card */
    .glass-card {
        background: rgba(255, 255, 255, 0.92);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.3);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
        padding: 24px;
        margin-bottom: 24px;
        transition: all 0.3s ease;
    }

    .glass-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.15);
    }

    /* Hero Header */
    .hero-title {
        font-size: 42px;
        font-weight: 700;
        background: linear-gradient(90deg, #3b82f6, #f97316);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }

    .hero-subtitle {
        font-size: 18px;
        color: #555;
        margin: 12px 0 0 0;
    }

    /* Paw animation */
    .paw-print {
        font-size: 36px;
        animation: bounce 2s infinite;
    }

    @keyframes bounce {
        0%, 20%, 50%, 80%, 100% { transform: translateY(0); }
        40% { transform: translateY(-15px); }
        60% { transform: translateY(-10px); }
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #3b82f6, #f97316);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 10px 24px;
        font-weight: 600;
        box-shadow: 0 4px 15px rgba(59, 130, 246, 0.4);
        transition: all 0.3s;
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(59, 130, 246, 0.5);
    }

    /* File uploader */
    section[data-testid="stFileUploader"] {
        border: 2px dashed #3b82f6;
        border-radius: 16px;
        background: rgba(59, 130, 246, 0.05);
    }

    /* Success & info */
    .stSuccess { border-radius: 12px; padding: 16px; }

    /* Footer */
    .footer {
        text-align: center;
        padding: 30px;
        color: #888;
        font-size: 14px;
        margin-top: 50px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------
# Hero Section (No Banner!)
# -----------------------
st.markdown("""
<div class="glass-card" style="text-align:center; padding:40px 20px;">
    <div class="paw-print">🐾</div>
    <h1 class="hero-title">Pet Breed Finder</h1>
    <p class="hero-subtitle">Upload a photo of your dog and discover its breed instantly • 120+ breeds supported</p>
</div>
""", unsafe_allow_html=True)

# -----------------------
# Model & Classes Loading
# -----------------------
MODEL_PATH = "best_model.keras"
CLASSES_PATH = "classes.json"
TOP_K = 5

@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASSES_PATH, "r", encoding="utf-8") as f:
        classes = json.load(f)
    return model, classes

try:
    model, class_names = load_model_and_classes()
    TARGET_SIZE = model.input_shape[1:3]  # (H, W)
except Exception as e:
    st.error(f"Failed to load model or classes.json: {e}")
    st.stop()

# -----------------------
# Preprocessing
# -----------------------
def preprocess_image(img):
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize(TARGET_SIZE)
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

def predict(img, top_k=TOP_K):
    x = preprocess_image(img)
    preds = model.predict(x, verbose=0)[0]
    top_indices = preds.argsort()[-top_k:][::-1]
    results = [(class_names[i], float(preds[i])) for i in top_indices]
    return results, preds

# -----------------------
# Sidebar
# -----------------------
with st.sidebar:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("### Model Info")
    st.write(f"**Model:** MobileNetV2")
    st.write(f"**Input Size:** {TARGET_SIZE}")
    st.write(f"**Breeds:** {len(class_names)}")
    
    if st.button("Show Model Summary"):
        with st.expander("Model Architecture", expanded=True):
            stream = io.StringIO()
            model.summary(print_fn=lambda x: stream.write(x + "\n"))
            st.code(stream.getvalue(), language="text")
    
    st.markdown("### Tips")
    st.write("""
    - Use clear, well-lit photos
    - Center the dog in frame
    - Avoid multiple dogs or heavy filters
    """)
    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------
# Main App
# -----------------------
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("Upload Dog Photo(s)")

    uploaded_files = st.file_uploader(
        "Choose image(s)", 
        type=["png", "jpg", "jpeg"], 
        accept_multiple_files=True,
        help="Supports multiple images"
    )

    use_camera = st.toggle("Use Camera (Live Demo)")
    camera_image = st.camera_input("Take a photo", disabled=not use_camera)

    top_k = st.slider("Show Top K Breeds", 1, 10, 5)
    predict_btn = st.button("Predict Breeds", type="primary", use_container_width=True)
    
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("How It Works")
    st.write("""
    This app uses a fine-tuned **MobileNetV2** model trained on 120+ dog breeds.
    It analyzes visual features like ear shape, fur pattern, muzzle length, and more.
    """)
    st.image("doggies.jpg", 
         caption="Trained on breeds like these!", 
         use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------
# Prediction Logic
# -----------------------
if predict_btn:
    images_to_process = []

    if use_camera and camera_image:
        images_to_process.append(("Camera Photo", camera_image))
    elif uploaded_files:
        images_to_process.extend([(f.name, f) for f in uploaded_files])
    else:
        st.warning("Please upload an image or use the camera first!")
        st.stop()

    for name, file in images_to_process:
        with st.container():
            st.markdown(f"### {name}")
            cols = st.columns([1, 2])

            # Load image
            try:
                image = Image.open(file)
            except Exception as e:
                st.error(f"Can't open {name}: {e}")
                continue

            with cols[0]:
                st.image(image, caption="Uploaded Image", use_column_width=True)

            with cols[1]:
                with st.spinner("Analyzing breed..."):
                    results, _ = predict(image, top_k=top_k)

                st.success("**Top Predictions**")
                for breed, confidence in results:
                    st.markdown(f"**{breed}**")
                    st.progress(confidence)
                    st.caption(f"{confidence:.1%}")

                # CSV Export
                df = pd.DataFrame(results, columns=["Breed", "Confidence"])
                csv = df.to_csv(index=False).encode()
                st.download_button(
                    "Download Results (CSV)",
                    csv,
                    f"{os.path.splitext(name)[0]}_breeds.csv",
                    "text/csv"
                )

            st.divider()

# -----------------------
# Footer
# -----------------------
st.markdown("""
<div class="footer">
    Made with <strong style="color:#f97316">❤</strong> for dog lovers • 
    <strong>Pet Breed Finder</strong> • Powered by Streamlit + TensorFlow
</div>
""", unsafe_allow_html=True)