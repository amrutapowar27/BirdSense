import streamlit as st
from src.ui_common import apply_theme, render_sidebar, MODEL_NAMES, SPECIES

st.set_page_config(page_title="About Project | BirdSense", page_icon="ℹ️", layout="wide")
apply_theme(); render_sidebar()
st.title("ℹ️ About BirdSense")
st.markdown("### Project objective")
st.write(
    "BirdSense is a robust and explainable deep-learning application "
    "for bird species classification using audio recordings. It provides "
    "recording-level and segment-level predictions, audio-feature "
    "visualizations, and Grad-CAM-based explanations."
)
st.markdown("### Audio preprocessing")
for item in ["Input audio is converted to mono.", "Sampling rate: 32,000 Hz.", "Audio is divided into 5-second segments.", "Each segment is represented using Log-Mel and PCEN features.", "Feature tensor shape: 2 × 128 × 501." ]:
    st.markdown(f"- {item}")
st.markdown("### Deep-learning models")
st.write("The application provides eight trained model checkpoints:")
for name in MODEL_NAMES:
    st.markdown(f"- {name}")
st.markdown("### Dataset classes")
st.write(f"The classifier predicts among {len(SPECIES)} bird species.")
st.markdown("### Explainability")
st.write("Grad-CAM is used to visualize time-frequency regions associated with the model's selected class score. The visualization should be interpreted as a model explanation aid, not as a biological verification of the sound source.")
st.markdown("### Technology stack")
st.write("Python · PyTorch · TorchAudio · Librosa · NumPy · Pandas · Matplotlib · Streamlit")
