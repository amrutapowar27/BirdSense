import streamlit as st
from src.ui_common import apply_theme, render_sidebar, MODEL_NAMES, run_prediction, render_prediction_summary, plot_waveform
import matplotlib.pyplot as plt

st.set_page_config(page_title="Bird Identification | BirdSense", page_icon="ðŸŽ™ï¸", layout="wide")
apply_theme(); render_sidebar()
st.title("ðŸŽ™ï¸ Bird Identification")
st.caption("Upload a recording and classify it using a trained model.")
model = st.selectbox("Choose a trained model", MODEL_NAMES, index=7)
file = st.file_uploader("Select a bird audio recording", type=["wav", "mp3", "flac", "ogg"])
if file:
    audio_bytes = file.getvalue()
    st.audio(audio_bytes)
    st.write(f"**File:** {file.name}  Â·  **Size:** {len(audio_bytes)/(1024*1024):.2f} MB")
    if st.button("ðŸ” Analyze Recording", type="primary", use_container_width=True):
        try:
            with st.spinner(f"Analyzing with {model}..."):
                result = run_prediction(audio_bytes, file.name, model)
            st.success("Classification completed successfully!")
            render_prediction_summary(result)
            fig = plot_waveform(result["waveform"], result["sample_rate"])
            st.pyplot(fig); plt.close(fig)
            st.info("Open Prediction Results and Explainable AI from the sidebar to inspect the full analysis.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.exception(exc)
else:
    st.info("Upload a WAV, MP3, FLAC or OGG file to begin.")

