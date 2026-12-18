import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from src.ui_common import apply_theme, render_sidebar, require_result, get_engine, plot_feature, plot_gradcam

st.set_page_config(page_title="Explainable AI | BirdSense", page_icon="ðŸ§ ", layout="wide")
apply_theme(); render_sidebar()
st.title("ðŸ§  Explainable AI")
st.caption("Inspect the audio features and Grad-CAM explanation for a prediction.")
result = require_result()
features = result["features"]
idx = st.selectbox("Select audio segment", range(len(features)), format_func=lambda x: f"Segment {x+1}")
feature = features[idx]
a, b = st.columns(2)
with a:
    st.subheader("Log-Mel spectrogram")
    fig = plot_feature(feature[0], "Log-Mel Spectrogram")
    st.pyplot(fig); plt.close(fig)
with b:
    st.subheader("PCEN spectrogram")
    fig = plot_feature(feature[1], "Per-Channel Energy Normalization")
    st.pyplot(fig); plt.close(fig)
st.divider()
st.subheader("Grad-CAM")
st.write("Grad-CAM highlights time-frequency regions that influenced the selected model's output. It is an explanatory visualization, not proof that a highlighted region is a bird vocalization.")
if st.button("Generate Grad-CAM heatmap", type="primary", use_container_width=True):
    try:
        with st.spinner("Generating Grad-CAM..."):
            target = int(np.argmax(result["recording_probabilities"]))
            heatmap = get_engine().generate_gradcam(feature, result["model_name"], target_class=target)
            st.session_state["bird_gradcam"] = heatmap
            st.session_state["bird_gradcam_segment"] = idx
    except Exception as exc:
        st.error(f"Grad-CAM generation failed: {exc}")
        st.exception(exc)
if st.session_state.get("bird_gradcam") is not None and st.session_state.get("bird_gradcam_segment") == idx:
    fig = plot_gradcam(st.session_state["bird_gradcam"])
    st.pyplot(fig); plt.close(fig)
    st.success("Grad-CAM heatmap generated successfully.")

