import streamlit as st
from src.ui_common import apply_theme, render_sidebar, current_result, MODEL_NAMES

st.set_page_config(page_title="Dashboard | BirdSense", page_icon="📊", layout="wide")
apply_theme(); render_sidebar()
st.title("📊 Dashboard")
st.caption("BirdSense | Robust and Explainable Deep Learning for Bird Species Classification")
history = st.session_state.get("bird_history", [])
last = current_result()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Supported species", "22")
c2.metric("Trained models", len(MODEL_NAMES))
c3.metric("Predictions this session", len(history))
c4.metric("Latest prediction", last["predicted_species"] if last else "—")
st.divider()
st.subheader("Latest classification")
if last:
    a, b, c = st.columns(3)
    a.metric("Species", last["predicted_species"])
    b.metric("Confidence", f"{last['confidence']*100:.2f}%")
    c.metric("Model", last["model_name"])
    st.write(f"**Audio:** {st.session_state.get('bird_filename', 'Uploaded recording')}")
else:
    st.info("No recordings analyzed in this session yet. Start from Bird Identification.")
st.subheader("Project pipeline")
st.markdown("1. Upload a bird recording.\n2. Convert audio to mono 32 kHz.\n3. Divide the recording into 5-second segments.\n4. Extract Log-Mel and PCEN features.\n5. Classify with one of eight ResNet models.\n6. Inspect segment predictions and Grad-CAM explanations.")
