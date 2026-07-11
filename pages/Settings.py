import streamlit as st
import os
import pandas as pd
from utils.helper import (
    translate, 
    get_prediction_history, 
    clear_prediction_history, 
    get_hardware_diagnostics
)

# Load current language
lang = st.session_state.get("language", "en")

st.title(f"⚙️ {translate('settings', lang)}")
st.markdown("---")

# ---------------------------------------------
# Localization Language Settings
# ---------------------------------------------
st.subheader("🌐 Localization")
selected_lang = st.selectbox(
    translate("lang_select", lang),
    options=["English (EN)", "हिन्दी (HI)"],
    index=0 if lang == "en" else 1
)

new_lang = "en" if "English" in selected_lang else "hi"
if new_lang != lang:
    st.session_state.language = new_lang
    st.toast("Language updated / भाषा बदली गई!", icon="🌐")
    st.rerun()

# ---------------------------------------------
# Prediction History Operations
# ---------------------------------------------
st.markdown("---")
st.subheader("📜 System Logs & History")
st.markdown("All completed diagnostic predictions are stored in a local tracking ledger (`prediction_history.csv`).")

history_df = get_prediction_history()

if not history_df.empty:
    st.dataframe(history_df, use_container_width=True)
    
    # Action buttons
    col_dl, col_clr = st.columns(2)
    
    with col_dl:
        csv_bytes = history_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            label=f"📥 {translate('download_csv', lang)}",
            data=csv_bytes,
            file_name="Plant_Prediction_History.csv",
            mime="text/csv",
            use_container_width=True
        )
        
    with col_clr:
        if st.button(f"🗑️ {translate('clear_history', lang)}", type="secondary", use_container_width=True):
            clear_prediction_history()
            st.success("Log history database purged successfully.")
            st.rerun()
else:
    st.info("No prediction history recorded yet. Go to the Disease Detection page to diagnose a leaf.")

# ---------------------------------------------
# Hardware Engine settings
# ---------------------------------------------
st.markdown("---")
st.subheader("⚡ Inference Engine Hardware")

diag = get_hardware_diagnostics()

st.markdown(f"**Execution Backend:** `{diag['backend']}`")
st.markdown(f"**TensorFlow Core Version:** `{diag['tf_version']}`")

if diag["gpu_available"]:
    st.success("GPU acceleration is active. The system will leverage CUDA/DirectML cores for high-speed forward passes.")
    st.write("**Identified Devices:**")
    for name in diag["gpu_names"]:
        st.caption(f"- {name}")
else:
    st.info("Currently executing on standard CPU cores.")
    st.caption("GPU acceleration was not found. If this is a machine with a graphics card, verify CUDA/cuDNN installation or run: `pip install tensorflow-gpu` (for older versions) or ensure GPU drivers are linked.")
