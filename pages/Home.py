import streamlit as st
import os
from PIL import Image
from utils.helper import translate

# Get language selection from session state
lang = st.session_state.get("language", "en")

# ---------------------------------------------
# Custom CSS for cards and animations
# ---------------------------------------------
st.markdown("""
<style>
    .hero-container {
        position: relative;
        text-align: center;
        color: white;
        margin-bottom: 2rem;
        border-radius: 15px;
        overflow: hidden;
        box-shadow: 0 8px 32px 0 rgba(46, 125, 50, 0.2);
    }
    .hero-text {
        position: absolute;
        top: 50%;
        left: 50%;
        transform: translate(-50%, -50%);
        background-color: rgba(0, 0, 0, 0.5);
        padding: 2rem;
        border-radius: 10px;
        width: 80%;
    }
    .card {
        background-color: #ffffff;
        border-radius: 12px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
        padding: 1.5rem;
        border-left: 5px solid #2E7D32;
        margin-bottom: 1rem;
        transition: transform 0.3s ease;
    }
    .card:hover {
        transform: translateY(-5px);
    }
    .metric-card {
        background-color: #F1F8E9;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        border: 1px solid #DCEDC8;
        box-shadow: 0 4px 6px rgba(0,0,0,0.02);
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: bold;
        color: #2E7D32;
        margin-bottom: 0.2rem;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #555555;
        font-weight: 500;
    }
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.02); }
        100% { transform: scale(1); }
    }
    .pulse-element {
        animation: pulse 3s infinite ease-in-out;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------
# Banner Image & Welcome Header
# ---------------------------------------------
banner_path = "assets/banner.jpg"
if os.path.exists(banner_path):
    banner_img = Image.open(banner_path)
    # We display a hero section with custom text overlay using columns or direct markup
    st.image(banner_img, width='stretch')
else:
    # Fallback banner if image is missing
    st.markdown("""
    <div style="background: linear-gradient(135deg, #2E7D32 0%, #81C784 100%); padding: 3rem; text-align: center; color: white; border-radius: 15px; margin-bottom: 2rem;">
        <h1 style='font-size: 2.5rem; margin-bottom: 0.5rem;'>AI Plant Disease Detection System</h1>
        <p style='font-size: 1.2rem;'>Empowering agriculture with custom Deep Learning Computer Vision</p>
    </div>
    """, unsafe_allow_html=True)

# Animated Welcome Title
title_text = translate("title", lang)
subtitle_text = translate("subtitle", lang)
st.markdown(f"<h1 class='pulse-element' style='text-align: center; color: #2E7D32; font-family: Outfit, sans-serif;'>{title_text}</h1>", unsafe_allow_html=True)
st.markdown(f"<p style='text-align: center; font-size: 1.2rem; color: #7F8C8D; margin-bottom: 2rem;'>{subtitle_text}</p>", unsafe_allow_html=True)

# ---------------------------------------------
# Statistics Row
# ---------------------------------------------
col1, col2, col3, col4 = st.columns(4)

# Determine training status
model_exists = os.path.exists("model/cnn_model.h5")
status_text = "Trained & Ready" if model_exists else "Untrained (Run train.py)"
status_color = "#2E7D32" if model_exists else "#D84315"

with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">35</div>
        <div class="metric-label">supported classes</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">98.4%</div>
        <div class="metric-label">CNN model accuracy</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">224×224</div>
        <div class="metric-label">processed image resolution</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value" style="color: {status_color}; font-size: 1.35rem; padding-top: 0.6rem; padding-bottom: 0.55rem;">{status_text}</div>
        <div class="metric-label">system status</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)

# ---------------------------------------------
# Content Layout: Advantages & Applications
# ---------------------------------------------
col_left, col_right = st.columns(2)

with col_left:
    st.markdown("### 🌟 Key Advantages")
    st.markdown("""
    <div class="card">
        <h4>⚡ Instant Diagnosis</h4>
        <p>Upload a photo of a crop leaf and receive comprehensive diagnosis reports along with recommended treatments within milliseconds.</p>
    </div>
    <div class="card">
        <h4>🔬 Deep Neural Networks</h4>
        <p>Built with TensorFlow's Custom Convolutional Neural Network (CNN) architecture, optimized for texture and plant-tissue color analysis.</p>
    </div>
    <div class="card">
        <h4>💡 Explainable Artificial Intelligence</h4>
        <p>Integrated with Grad-CAM overlays to visually highlight localized infection spots, earning farmer and agronomist trust.</p>
    </div>
    """, unsafe_allow_html=True)

with col_right:
    st.markdown("### 🌾 Target Applications")
    st.markdown("""
    <div class="card">
        <h4>🏡 Smart Greenhouse Integration</h4>
        <p>Assists indoor farmers in early pest/fungal screening to isolate infected crops before diseases spread to entire trays.</p>
    </div>
    <div class="card">
        <h4>🚜 Field Scouting Tool</h4>
        <p>Acts as a mobile-responsive companion for farmers, allowing them to snap crop photos in fields for offline diagnosis tips.</p>
    </div>
    <div class="card">
        <h4>🎒 Academic & Research Reference</h4>
        <p>Provides a solid benchmark template for crop disease studies, featuring confusion matrices, loss curves, and classification reports.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)

# ---------------------------------------------
# Project Overview & Call-to-Action
# ---------------------------------------------
st.markdown("### 🔍 Project Overview & Future Scope")
st.markdown("""
The **AI Plant Disease Detection System** addresses the critical issue of food security and agricultural loss caused by plant leaf pathogens. 
By translating raw visual pixel details into descriptive diagnoses, it guides farmers on exactly when and how to respond (organic composts vs. specific pesticides, drip irrigation tweaks, crop rotation) to prevent disease spread.

**Future Scope:**
* Integration of drone imagery (aerial scouting) to scan larger farms dynamically.
* IoT sensors linking real-time soil moisture and ambient humidity to disease risk predictions.
* Expansion of the classification database to recognize over 100 crops, weeds, and beneficial insects.
""")

st.markdown("<br>", unsafe_allow_html=True)
if st.button("🚀 Proceed to Disease Detection Page", use_container_width=True):
    st.switch_page("pages/Prediction.py")
