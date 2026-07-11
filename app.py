import streamlit as st
import os

# Initialize session state variables if they do not exist
if "language" not in st.session_state:
    st.session_state.language = "en"

# Set global page configuration (must be called as the very first Streamlit command)
st.set_page_config(
    page_title="AI Plant Care - Crop Disease Detection",
    page_icon="🍃",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------
# Unified Sidebar Branding
# ---------------------------------------------
logo_path = "assets/logo.png"
if os.path.exists(logo_path):
    st.sidebar.image(logo_path, width='stretch')
else:
    st.sidebar.markdown(
        "<h2 style='text-align: center; color: #2E7D32; margin-bottom: 0;'>🌱 AI Plant Care</h2>", 
        unsafe_allow_html=True
    )
    
st.sidebar.markdown(
    "<p style='text-align: center; font-size: 0.85rem; color: #7F8C8D; margin-top: 5px; margin-bottom: 15px;'>"
    "Deep Learning Plant Diagnostics</p>", 
    unsafe_allow_html=True
)
st.sidebar.markdown("<hr style='margin: 5px 0 15px 0;'>", unsafe_allow_html=True)

# ---------------------------------------------
# Navigation Router
# ---------------------------------------------
# Configure page routes
# This maps the page files to titles and icons in the sidebar menu
pages = [
    st.Page("pages/Home.py", title="Home", icon="🏠"),
    st.Page("pages/Prediction.py", title="Disease Detection", icon="🔍"),
    st.Page("pages/Dataset.py", title="Dataset Information", icon="📊"),
    st.Page("pages/Performance.py", title="Model Performance", icon="📈"),
    st.Page("pages/About.py", title="About Project", icon="ℹ️"),
    st.Page("pages/Developer.py", title="Developer Profile", icon="👨‍💻"),
    st.Page("pages/Settings.py", title="Settings", icon="⚙️")
]

# Run the navigation controller
pg = st.navigation(pages)
pg.run()
