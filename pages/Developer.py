import streamlit as st
import os

st.title("👨‍💻 Developer Profile")
st.markdown("---")

st.markdown("""
<style>
    .profile-card {
        background-color: #F1F8E9;
        border-radius: 15px;
        padding: 2rem;
        box-shadow: 0 4px 15px rgba(46, 125, 50, 0.1);
        border: 1px solid #C5E1A5;
        margin-bottom: 2rem;
    }
    .skill-tag {
        background-color: #E8F5E9;
        color: #2E7D32;
        padding: 0.4rem 0.8rem;
        border-radius: 50px;
        font-weight: 600;
        font-size: 0.85rem;
        display: inline-block;
        margin: 0.2rem;
        border: 1px solid #A5D6A7;
    }
    .social-btn {
        background-color: #2E7D32;
        color: white !important;
        padding: 0.6rem 1.2rem;
        border-radius: 50px;
        text-decoration: none;
        font-weight: bold;
        display: inline-block;
        margin-right: 0.5rem;
        margin-top: 0.5rem;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        transition: background-color 0.3s ease;
    }
    .social-btn:hover {
        background-color: #1B5E20;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------
# Developer Bio
# ---------------------------------------------
col_bio, col_details = st.columns([1, 2])

with col_bio:
    logo_path = "assets/logo.png"
    if os.path.exists(logo_path):
        st.image(logo_path, caption="AI Engineering", width=220)
    else:
        st.markdown("""
        <div style="width:200px; height:200px; background-color:#E8F5E9; border-radius:50%; display:flex; justify-content:center; align-items:center; border:2px solid #2E7D32; margin:0 auto;">
            <span style="font-size:4rem;">🌱</span>
        </div>
        """, unsafe_allow_html=True)

with col_details:
    st.markdown("""
    <div class="profile-card">
        <h2 style="color: #2E7D32; margin-top:0;">Expert AI & Computer Vision Engineer</h2>
        <p>Specialized in building end-to-end Deep Learning systems, custom Convolutional Neural Networks (CNNs), and real-time computer vision classification models for industrial and agricultural applications.</p>
        <p><b>Core Philosophy:</b> Bridging complex mathematical models with responsive, beautiful web frontends to empower field technicians and domain experts immediately.</p>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------
# Skills Section
# ---------------------------------------------
st.subheader("🛠️ Technical Competency")

skills = [
    "TensorFlow", "Keras", "PyTorch", "Python 3.11+", "Computer Vision (OpenCV)", 
    "Image Preprocessing & Augmentation", "Explainable AI (Grad-CAM)", 
    "Streamlit & Web Dashboards", "Data Science & Pandas", "Plotly & Matplotlib",
    "Model Evaluation (ROC, Confusion Matrix)", "API Deployment & Caching", "Docker & Cloud Platforms"
]

for skill in skills:
    st.markdown(f'<span class="skill-tag">{skill}</span>', unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)

# ---------------------------------------------
# Contact & Links
# ---------------------------------------------
st.subheader("🔗 Professional Connections")
st.markdown("Feel free to browse my source repositories, view my career path, or contact me directly:")

# Contact buttons (HTML styled links)
st.markdown("""
<a href="https://github.com" target="_blank" class="social-btn">💻 GitHub Profile</a>
<a href="https://linkedin.com" target="_blank" class="social-btn">👔 LinkedIn Connection</a>
<a href="https://portfolio-placeholder.com" target="_blank" class="social-btn">🌐 Portfolio Website</a>
<a href="mailto:developer@example.com" class="social-btn" style="background-color: #D84315;">✉️ Email Developer</a>
""", unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)

# ---------------------------------------------
# Experience / Background Timeline
# ---------------------------------------------
st.subheader("💼 Highlights & Roles")
st.markdown("""
* **Lead AI / Computer Vision Engineer (Agriculture Tech)**: Architected localized diagnostic pipelines for smart green house facilities, cutting detection response times from days to sub-seconds.
* **Deep Learning Engineer / Researcher**: Trained and deployed semantic segmentation models for plant leaf canopy metrics and density mapping.
* **TensorFlow Certified Developer**: Proficient in structuring custom convolutional filters, early-stopping callbacks, and resource-efficient inference configurations.
""")
