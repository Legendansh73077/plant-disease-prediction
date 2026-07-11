import streamlit as st
import os
import time
import subprocess
import pandas as pd
import numpy as np
import cv2
import plotly.express as px
from PIL import Image
from predict import predict_leaf_disease, load_prediction_model, load_class_names
from utils.helper import (
    get_gradcam_heatmap, 
    overlay_heatmap, 
    log_prediction, 
    generate_pdf_report, 
    translate,
    get_hardware_diagnostics
)
from utils.disease_info import get_disease_info

# Initialize session state variables
lang = st.session_state.get("language", "en")
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

# Page custom CSS
st.markdown("""
<style>
    .report-card {
        background-color: #F8F9FA;
        border-radius: 12px;
        padding: 1.5rem;
        margin-bottom: 1.5rem;
        border-left: 5px solid #2E7D32;
    }
    .badge-healthy {
        background-color: #E8F5E9;
        color: #2E7D32;
        padding: 0.3rem 0.8rem;
        border-radius: 50px;
        font-weight: bold;
        display: inline-block;
    }
    .badge-diseased {
        background-color: #FFEBEE;
        color: #C62828;
        padding: 0.3rem 0.8rem;
        border-radius: 50px;
        font-weight: bold;
        display: inline-block;
    }
    .grid-label {
        font-weight: bold;
        color: #555555;
    }
    .grid-val {
        color: #2C3E50;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------
# Cached model loaders
# ---------------------------------------------
@st.cache_resource
def get_cached_model(model_path="model/cnn_model.h5"):
    return load_prediction_model(model_path)

@st.cache_resource
def get_cached_class_names(json_path="model/class_names.json"):
    return load_class_names(json_path)

# Verify if model is ready on disk
model_exists = os.path.exists("model/cnn_model.h5")
model = None
index_to_class = None

# Header
st.title(f"🔍 {translate('detect', lang)}")
st.markdown("---")

# ---------------------------------------------
# Trigger training if model is missing
# ---------------------------------------------
if not model_exists:
    st.warning("⚠️ Trained model file `model/cnn_model.h5` was not found.")
    st.info("The application requires a trained model to run diagnostics. You can train the CNN model immediately in **Demo Mode (Synthetic Dataset)** right from this page.")
    
    if st.button("🚀 Train Model Now (Demo Mode)", use_container_width=True):
        progress_bar = st.progress(0)
        status_text = st.empty()
        log_container = st.empty()
        
        status_text.write("Initializing model training pipeline...")
        progress_bar.progress(10)
        
        # We invoke train.py as a subprocess to keep the Streamlit thread stable
        # and capture output in real-time
        try:
            # Run train.py
            process = subprocess.Popen(
                ["python", "train.py"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                shell=True
            )
            
            # Read stdout line-by-line
            logs = []
            while True:
                line = process.stdout.readline()
                if not line and process.poll() is not None:
                    break
                if line:
                    logs.append(line.strip())
                    # Display the last 10 lines of logs
                    log_container.code("\n".join(logs[-12:]))
                    
                    if "Starting training" in line:
                        progress_bar.progress(30)
                        status_text.write("Compiling Custom CNN and starting epochs...")
                    elif "Epoch 1/" in line:
                        progress_bar.progress(50)
                    elif "Epoch 2/" in line:
                        progress_bar.progress(70)
                    elif "TRAINING PROCESS COMPLETED" in line:
                        progress_bar.progress(95)
                        
            rc = process.poll()
            if rc == 0:
                progress_bar.progress(100)
                status_text.success("🎉 CNN Model trained and saved successfully! Reloading weights...")
                st.cache_resource.clear()  # Clear streamlit resource cache
                time.sleep(2)
                st.rerun()
            else:
                st.error(f"Training failed with return code: {rc}")
        except Exception as ex:
            st.error(f"Failed to launch training script: {ex}")
            
    st.stop()

# Load cached resources
try:
    model = get_cached_model()
    index_to_class = get_cached_class_names()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# ---------------------------------------------
# Input Layout (Upload or Webcam)
# ---------------------------------------------
input_col, help_col = st.columns([2, 1])

uploaded_file = None
webcam_file = None
image = None

with input_col:
    input_mode = st.radio("Choose Input Method:", ["Upload Image File", "Use Web Camera"], horizontal=True)
    
    if input_mode == "Upload Image File":
        uploaded_file = st.file_uploader(
            translate("upload_btn", lang), 
            type=["jpg", "jpeg", "png"],
            help="Supported formats: JPG, JPEG, PNG. Max size: 10MB."
        )
    else:
        webcam_file = st.camera_input(translate("webcam_btn", lang))

with help_col:
    st.markdown("#### ⚙️ Hardware Details")
    diag = get_hardware_diagnostics()
    if diag["gpu_available"]:
        st.success(f"🟢 {translate('gpu_detected', lang)}")
        st.caption(f"Backend: GPU Acceleration ({diag['gpu_count']} available)")
    else:
        st.info(f"⚪ {translate('cpu_mode', lang)}")
        st.caption("Backend: CPU Fallback Execution")
        
    st.markdown("#### 📜 Security Rules")
    st.caption("✓ Files are verified locally.\n✓ Max file size allowed: 10 MB.\n✓ Non-leaf images will result in poor confidence mapping.")

# Standardize selected image
file_to_process = uploaded_file if input_mode == "Upload Image File" else webcam_file

if file_to_process is not None:
    # Validate file size (10 MB = 10 * 1024 * 1024 bytes)
    file_to_process.seek(0, os.SEEK_END)
    file_size = file_to_process.tell()
    file_to_process.seek(0) # Reset pointer
    
    if file_size > 10 * 1024 * 1024:
        st.error("❌ File size exceeds the 10 MB security limit. Please upload a compressed image.")
        st.stop()

    try:
        image = Image.open(file_to_process)
        st.image(image, caption="Uploaded Crop Leaf Preview", width=350)
    except Exception:
        st.error("❌ Unsupported or corrupted image file format.")
        st.stop()

# ---------------------------------------------
# Trigger Diagnose
# ---------------------------------------------
if image is not None:
    col_pred, col_reset = st.columns([1, 1])
    
    with col_pred:
        run_prediction = st.button(f"🔍 {translate('predict_btn', lang)}", type="primary", use_container_width=True)
    with col_reset:
        reset_page = st.button(f"🔄 {translate('reset_btn', lang)}", use_container_width=True)
        if reset_page:
            st.rerun()
            
    if run_prediction:
        with st.spinner(translate("processing", lang)):
            # Save temporary image for predict module
            temp_path = "temp_inference_image.jpg"
            # Convert RGBA to RGB if necessary
            img_rgb = image.convert("RGB")
            img_rgb.save(temp_path)
            
            # Predict
            start_time = time.time()
            pred_results = predict_leaf_disease(
                image_path=temp_path, 
                model=model, 
                index_to_class=index_to_class
            )
            prediction_time = time.time() - start_time
            
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
            class_name = pred_results["class_name"]
            confidence = pred_results["confidence"]
            probabilities = pred_results["probabilities"]
            
            # Log prediction to CSV
            info = get_disease_info(class_name)
            log_prediction(
                image_name=file_to_process.name if hasattr(file_to_process, "name") else "webcam_capture.jpg",
                plant_name=info["plant"],
                disease_name=info["disease"],
                status=info["status"],
                confidence=confidence
            )
            
            # Trigger Success Toast
            st.toast(f"Diagnosis completed in {prediction_time:.3f} seconds!", icon="🌱")
            
        # ---------------------------------------------
        # Output Metrics Dashboard
        # ---------------------------------------------
        st.subheader("📊 Diagnosis Summary")
        
        if info["status"] == "Invalid" or class_name == "Background___non_leaf":
            st.error("❌ **Invalid Image Detected:** The uploaded image does not appear to contain a crop leaf. The system identified this as a background, hand, or non-plant object. Please upload a clear photo of a crop leaf.")
            
            col_res1, col_res2 = st.columns(2)
            with col_res1:
                st.markdown(f"**Classification:** Non-Leaf / Background")
                st.markdown(f"**Confidence:** {confidence * 100:.2f}%")
                st.progress(int(confidence * 100))
                st.markdown(f"**Inference Latency:** {prediction_time:.3f} s")
            with col_res2:
                top_indices = np.argsort(probabilities)[-5:][::-1]
                top_classes = [index_to_class[idx].replace("___", " - ").replace("_", " ") for idx in top_indices]
                top_probs = [probabilities[idx] * 100 for idx in top_indices]
                
                chart_df = pd.DataFrame({"Class": top_classes, "Probability (%)": top_probs})
                fig = px.bar(
                    chart_df, 
                    x="Probability (%)", 
                    y="Class", 
                    orientation="h",
                    color="Probability (%)",
                    color_continuous_scale="reds",
                    title="Top 5 Prediction Probability Map"
                )
                fig.update_layout(height=250, margin=dict(l=0, r=0, t=30, b=0), showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
        else:
            col_res1, col_res2 = st.columns(2)
            
            with col_res1:
                status_badge = (
                    f"<span class='badge-healthy'>{translate('status_healthy', lang)}</span>" 
                    if info["status"] == "Healthy" 
                    else f"<span class='badge-diseased'>{translate('status_diseased', lang)}</span>"
                )
                st.markdown(f"**Crop Type:** {info['plant']}")
                st.markdown(f"**Condition:** {info['disease']} {status_badge}", unsafe_allow_html=True)
                st.markdown(f"**Scientific Name:** *{info['scientific_name']}*")
                st.markdown(f"**Inference Latency:** {prediction_time:.3f} s")
                
                # Confidence meter
                st.markdown(f"**{translate('confidence', lang)}:** {confidence * 100:.2f}%")
                st.progress(int(confidence * 100))
                
            with col_res2:
                # Probability Bar Chart for top classes
                top_indices = np.argsort(probabilities)[-5:][::-1]
                top_classes = [index_to_class[idx].replace("___", " - ").replace("_", " ") for idx in top_indices]
                top_probs = [probabilities[idx] * 100 for idx in top_indices]
                
                chart_df = pd.DataFrame({"Class": top_classes, "Probability (%)": top_probs})
                fig = px.bar(
                    chart_df, 
                    x="Probability (%)", 
                    y="Class", 
                    orientation="h",
                    color="Probability (%)",
                    color_continuous_scale="greens" if info["status"] == "Healthy" else "oranges",
                    title="Top 5 Prediction Probability Map"
                )
                fig.update_layout(height=250, margin=dict(l=0, r=0, t=30, b=0), showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
                
            # ---------------------------------------------
            # Detailed Agronomic Report
            # ---------------------------------------------
            st.markdown("---")
            st.subheader(f"📋 {translate('details_title', lang)}")
            
            col_tab1, col_tab2 = st.columns(2)
            
            with col_tab1:
                st.markdown(f"""
                <div class="report-card">
                    <h5>📖 Description</h5>
                    <p>{info['description']}</p>
                </div>
                <div class="report-card" style="border-left-color: #D84315;">
                    <h5>⚠️ Symptoms</h5>
                    <p>{info['symptoms']}</p>
                </div>
                <div class="report-card" style="border-left-color: #FBC02D;">
                    <h5>🔍 Root Causes</h5>
                    <p>{info['causes']}</p>
                </div>
                <div class="report-card" style="border-left-color: #0288D1;">
                    <h5>💧 Irrigation Advice</h5>
                    <p>{info['irrigation']}</p>
                </div>
                """, unsafe_allow_html=True)
                
            with col_tab2:
                st.markdown(f"""
                <div class="report-card">
                    <h5>🌿 Organic Remedies</h5>
                    <p>{info['organic_remedies']}</p>
                </div>
                <div class="report-card" style="border-left-color: #D84315;">
                    <h5>🧪 Chemical Controls</h5>
                    <p>{info['chemical_remedies']}</p>
                </div>
                <div class="report-card" style="border-left-color: #FBC02D;">
                    <h5>💊 Recommended Pesticides</h5>
                    <p>{info['pesticides']}</p>
                </div>
                <div class="report-card" style="border-left-color: #7B1FA2;">
                    <h5>🍂 Fertilizer & Crop Rotation</h5>
                    <p><b>Fertilizer:</b> {info['fertilizer']}<br><br><b>Rotation:</b> {info['crop_rotation']}</p>
                </div>
                """, unsafe_allow_html=True)
                
            # Weather & Harvest Tips
            st.info(f"⛅ **Weather Affinity:** {info['weather']} | 🌾 **Harvest Guidelines:** {info['harvest_advice']}")
            
            # ---------------------------------------------
            # PDF Report Compilation
            # ---------------------------------------------
            st.markdown("---")
            pdf_path = "plant_diagnostic_report.pdf"
            success = generate_pdf_report(info, confidence, pdf_path)
            
            if success:
                with open(pdf_path, "rb") as pdf_file:
                    pdf_bytes = pdf_file.read()
                st.download_button(
                    label=f"📥 {translate('download_pdf', lang)}",
                    data=pdf_bytes,
                    file_name=f"Plant_Report_{info['plant'].replace(' ', '_')}_{info['disease'].replace(' ', '_')}.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )
                # Remove local pdf file after offering download
                try:
                    os.remove(pdf_path)
                except Exception:
                    pass
            else:
                st.caption("PDF creation is disabled. Make sure `reportlab` is installed correctly in requirements.")
