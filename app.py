import streamlit as st

st.set_page_config(
    page_title="BirdSense",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.ui_common import apply_theme, render_sidebar

apply_theme()
render_sidebar()

st.markdown('<div class="main-title">🐦 BirdSense</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Robust and Explainable Deep Learning for Bird Species Classification</div>',
    unsafe_allow_html=True,
)
st.write("")
st.success("Use the navigation menu in the sidebar to explore the application.")
st.markdown("### Application modules")
cols = st.columns(4)
modules = [
    ("📊 Dashboard", "Project overview and recent activity"),
    ("🎙️ Bird Identification", "Upload audio and classify a recording"),
    ("📋 Prediction Results", "Review species and segment predictions"),
    ("🧠 Explainable AI", "Inspect Log-Mel, PCEN and Grad-CAM"),
    ("🐦 Bird Explorer", "Browse the 22 supported bird classes"),
    ("🕘 Prediction History", "Review predictions from this session"),
    ("📈 Model Performance", "Review model configurations and available metrics"),
    ("ℹ️ About Project", "Project methodology and technical details"),
]
for i, (name, description) in enumerate(modules):
    with cols[i % 4]:
        st.markdown(f"**{name}**")
        st.caption(description)

st.info("Start with **Bird Identification** to upload a WAV, MP3, FLAC or OGG recording.")
