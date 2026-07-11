import streamlit as st
import pandas as pd
import plotly.express as px
from utils.disease_info import DISEASE_KNOWLEDGE, get_disease_info

# Initialize language settings
lang = st.session_state.get("language", "en")

st.title("📊 Dataset Information")
st.markdown("---")

# ---------------------------------------------
# PlantVillage Dataset Overview
# ---------------------------------------------
st.subheader("Overview of PlantVillage")
st.markdown("""
The **PlantVillage dataset** is a globally recognized open-access database of crop leaf images. 
It contains over **54,300 images** of healthy and diseased crop leaves across **14 crop species** and **38 distinct classes** (e.g. bacterial spots, rusts, blights, healthy tissues).
Our customized implementation covers the principal classes including:
* **Pome Fruits**: Apple (Scab, Black Rot, Rust, Healthy)
* **Stone Fruits**: Cherry (Powdery Mildew, Healthy), Peach (Bacterial Spot, Healthy)
* **Berries**: Blueberry (Healthy), Strawberry (Leaf Scorch, Healthy)
* **Cereals**: Corn (Cercospora Spot, Common Rust, Northern Blight, Healthy)
* **Vineyards**: Grape (Black Rot, Esca/Measles, Leaf Blight, Healthy)
* **Citrus**: Orange (Citrus Greening/Haunglongbing)
* **Nightshades/Vegetables**: Pepper (Bacterial Spot, Healthy), Potato (Early Blight, Late Blight, Healthy), Tomato (10 classes: bacterial, early/late blight, mold, mosaic, yellow leaf curl, spider mites, target spot, septoria, healthy)
""")

# ---------------------------------------------
# Visual Statistics Plots
# ---------------------------------------------
st.markdown("### 📊 Distribution of Classes by Crop Species")

# Compute class counts grouped by crop
crop_counts = {}
for class_name in DISEASE_KNOWLEDGE.keys():
    crop = class_name.split("___")[0]
    crop_counts[crop] = crop_counts.get(crop, 0) + 1

crop_df = pd.DataFrame({
    "Crop Species": [k.replace("_", " ") for k in crop_counts.keys()],
    "Number of Classes": list(crop_counts.values())
}).sort_values(by="Number of Classes", ascending=False)

fig = px.bar(
    crop_df,
    x="Number of Classes",
    y="Crop Species",
    orientation="h",
    color="Number of Classes",
    color_continuous_scale="greens",
    labels={"Number of Classes": "Classes count in CNN classifier"},
    title="Number of CNN Classes per Crop Type"
)
fig.update_layout(height=350, margin=dict(l=0, r=0, t=40, b=0))
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------
# Searchable Disease Directory
# ---------------------------------------------
st.markdown("---")
st.subheader("📚 Interactive Disease Knowledge Base")
st.markdown("Select any crop disease class below to explore its details directly from the knowledge dictionary:")

# Dropdown list of classes
class_list = sorted(list(DISEASE_KNOWLEDGE.keys()))
readable_classes = [c.replace("___", " - ").replace("_", " ") for c in class_list]

selected_readable = st.selectbox("Search / Select Class:", readable_classes)
selected_index = readable_classes.index(selected_readable)
selected_class_key = class_list[selected_index]

# Load and show info
info = get_disease_info(selected_class_key)

# Render card
status_color = "#2E7D32" if info["status"] == "Healthy" else "#C62828"
st.markdown(f"""
<div style="background-color: #F1F8E9; border-radius: 12px; padding: 1.5rem; border-left: 6px solid {status_color}; margin-top: 1rem;">
    <h3 style="color: #1B5E20; margin-top: 0;">{info['plant']} - {info['disease']} ({info['status']})</h3>
    <p><b>Scientific Name:</b> <i>{info['scientific_name']}</i></p>
    <hr style="border-top: 1px solid #C5E1A5; margin: 10px 0;">
    <p><b>Description:</b> {info['description']}</p>
    <p><b>Symptoms:</b> {info['symptoms']}</p>
    <p><b>Causes:</b> {info['causes']}</p>
    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-top: 15px;">
        <div style="background-color: #E8F5E9; padding: 10px; border-radius: 8px;">
            <b style="color: #2E7D32;">🌿 Organic Remedies:</b><br>{info['organic_remedies']}
        </div>
        <div style="background-color: #FFEBEE; padding: 10px; border-radius: 8px;">
            <b style="color: #C62828;">🧪 Chemical Solutions:</b><br>{info['chemical_remedies']}
        </div>
    </div>
    <div style="margin-top: 15px; font-size: 0.95rem;">
        <p><b>Watering (Irrigation):</b> {info['irrigation']}</p>
        <p><b>Fertilizers:</b> {info['fertilizer']}</p>
        <p><b>Weather Conditions:</b> {info['weather']}</p>
    </div>
</div>
""", unsafe_allow_html=True)
