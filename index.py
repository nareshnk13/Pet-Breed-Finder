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
# Page Configure
# -----------------------
st.set_page_config(
    page_title="Pet Breed Finder",
    page_icon="Paw",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Hide deprecation banners
st.markdown("<style>div[data-testid='stDecoration']{display:none}</style>", unsafe_allow_html=True)

# -----------------------
# Custom CSS (your beautiful design)
# -----------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');
    html, body, [class*="css"] {font-family: 'Poppins', sans-serif;}
    .main > div, section.main, [data-testid="stAppViewContainer"] {
        background: linear-gradient(140deg, #FFF3E0 0%, #FFEDD5 35%, #FED7AA 70%, #FFF3E0 100%) !important;
        background-size: 300% 300% !important;
        animation: gentleGlow 20s ease infinite !important;
        background-attachment: fixed !important;
    }
    @keyframes gentleGlow {
        0%   {background-position: 0% 50%;}
        50%  {background-position: 100% 50%;}
        100% {background-position: 0% 50%;}
    }       
    section[data-testid="stFileUploader"]:hover {
        box-shadow: 0 12px 35px rgba(245, 158, 11, 0.25) !important;
        transform: translateY(-4px) !important;
    }
    
    /* Text inside uploader */
    section[data-testid="stFileUploader"] label {
        color: #92400E !important;                /* Warm brown text */
        font-weight: 600 !important;
        font-size: 16px !important;
    }
    
    section[data-testid="stFileUploader"] p {
        color: #B45309 !important;                 /* Slightly lighter amber */
        font-size: 14px !important;
    }
        
    .glass-card {
        background: rgba(255,255,255,0.94); backdrop-filter: blur(12px); border-radius: 20px;
        border: 1px solid rgba(255,255,255,0.3); box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        padding: 28px; margin-bottom: 24px; transition: all 0.3s;
    }
    .glass-card:hover {transform: translateY(-6px); box-shadow: 0 20px 40px rgba(0,0,0,0.15);}
    .hero-title {
        font-size: 48px; font-weight: 800;
        background: linear-gradient(90deg, #6b46c1, #f97316);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    @keyframes bounce {0%,20%,50%,80%,100%{transform:translateY(0)} 40%{transform:translateY(-20px)} 60%{transform:translateY(-10px)}}
    .paw-print {font-size: 52px; animation: bounce 2.5s infinite;}
    .stButton>button {background: linear-gradient(90deg, #6b46c1, #f97316)!important; border-radius: 14px!important; padding: 12px 28px!important;}
</style>
""", unsafe_allow_html=True)

# -----------------------
# Hero
# -----------------------
st.markdown("""
<div class="glass-card" style="text-align:center; padding:60px 20px;">
    <div class="paw-print">🐾</div>
    <h1 class="hero-title">Pet Breed Finder</h1>
    <p style="font-size:19px; color:#555; margin-top:16px;">
        Upload a photo of your dog and discover its breed instantly • <strong style="color:#d97706">120+ breeds</strong> supported
    </p>
</div>
""", unsafe_allow_html=True)

# -----------------------
# Load Breed Model
# -----------------------
@st.cache_resource
def load_breed_model():
    model = tf.keras.models.load_model("best_model.keras")
    with open("classes.json", "r", encoding="utf-8") as f:
        classes = json.load(f)
    return model, classes

model, class_names = load_breed_model()
TARGET_SIZE = model.input_shape[1:3]
DOG_CONFIDENCE_THRESHOLD = 0.40  # Tune this: lower = stricter "dog" check

# -----------------------
# Breed Prediction + "Is it a Dog?" Check
# -----------------------
def predict_breed_with_check(img, top_k=5):
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize(TARGET_SIZE)
    arr = np.array(img).astype("float32") / 255.0
    arr = np.expand_dims(arr, 0)
    preds = model.predict(arr, verbose=0)[0]
    
    # Check if it's a dog: top confidence must be > threshold
    top_conf = np.max(preds)
    is_dog_flag = top_conf > DOG_CONFIDENCE_THRESHOLD
    
    # Get top breeds regardless
    idx = preds.argsort()[-top_k:][::-1]
    results = [(class_names[i].replace("_", " "), float(preds[i])) for i in idx]
    
    return is_dog_flag, top_conf, results

# -----------------------
# Layout
# -----------------------
col1, col2 = st.columns([2, 1])

with col1:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("Upload Dog Photo(s)")
    uploaded_files = st.file_uploader("Choose image(s)", type=["png","jpg","jpeg"], accept_multiple_files=True)
    use_camera = st.toggle("Use Camera")
    camera_image = st.camera_input("Take a photo", disabled=not use_camera)
    top_k = st.slider("Show Top Breeds", 1, 10, 5)
    predict_btn = st.button("Predict Breeds", type="primary", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("How It Works")
    st.write("This app uses a fine-tuned **MobileNetV2** model trained on 120+ dog breeds. It analyzes visual features like ear shape, fur pattern, muzzle length, and more. **Smart Two Step:** Checks confidence first if too low, it's probably not a dog! Then identifies its breed with fine-tuned model.")
    st.image("doggies.jpg", caption="Trained on 120+ pure breeds", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# -----------------------
# Prediction with Dog Check
# -----------------------
# -----------------------
# Prediction with Smart Layout 
# -----------------------
if predict_btn:
    images = []
    if use_camera and camera_image:
        images.append(("Camera Photo", camera_image))
    elif uploaded_files:
        images.extend([(f.name, f) for f in uploaded_files])
    else:
        st.warning("Please upload or take a photo first!")
        st.stop()

    for name, file in images:
        st.markdown(f"### {name}")
        image = Image.open(file)

        # Always show the image first (full width, no empty column)
        st.image(image, caption="Your photo", use_container_width=True)

        with st.spinner("Analyzing..."):
            is_dog_flag, dog_conf, results = predict_breed_with_check(image, top_k)

        if not is_dog_flag:
            st.error("This doesn't look like a dog!")
            st.info(f"Top breed confidence: **{dog_conf:.1%}** — too low! Maybe a cat, human, or something else?")
            
        else:
            st.success(f"Dog detected! (Confidence: {dog_conf:.1%})")
            st.markdown("### Top Predictions")
            for breed, conf in results:
                st.markdown(f"**{breed.title()}**")
                st.progress(conf)
                st.caption(f"{conf:.1%}")

            df = pd.DataFrame(results, columns=["Breed", "Confidence"])
            csv = df.to_csv(index=False).encode()
            st.download_button(
                "Download Results as CSV",
                csv,
                f"{name.split('.')[0]}_breeds.csv",
                "text/csv"
            )
        st.divider()

# -----------------------
# Footer
# -----------------------
st.markdown("""
<div style="text-align:center; padding:60px; color:#888; font-size:15px;">
    Made with <span style="color:#f97316; font-size:20px;">Love</span> for dog lovers • 
    Now with <strong>Smart 'Not-a-Dog' Protection</strong>!
</div>
""", unsafe_allow_html=True)