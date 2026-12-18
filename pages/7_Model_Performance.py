import streamlit as st
import pandas as pd
from src.ui_common import apply_theme, render_sidebar, MODEL_NAMES

st.set_page_config(page_title="Model Performance | BirdSense", page_icon="📈", layout="wide")
apply_theme(); render_sidebar()
st.title("📈 Model Performance")
st.caption("Model inventory and verified evaluation metrics.")
st.subheader("Available trained models")
st.dataframe(pd.DataFrame({"Model": MODEL_NAMES}), use_container_width=True, hide_index=True)
st.divider()
st.subheader("Verified recording-level test results")
# Verified recording-level test results for all supplied model evaluations.
metrics = {
    MODEL_NAMES[0]: {"Recording accuracy (%)": 95.2569, "Recording macro-F1": 0.9529},
    MODEL_NAMES[1]: {"Recording accuracy (%)": 95.8498, "Recording macro-F1": 0.9585},
    MODEL_NAMES[2]: {"Recording accuracy (%)": 96.2451, "Recording macro-F1": 0.9625},
    MODEL_NAMES[3]: {"Recording accuracy (%)": 96.0474, "Recording macro-F1": 0.9604},
    MODEL_NAMES[4]: {"Recording accuracy (%)": 96.0474, "Recording macro-F1": 0.9609},
    MODEL_NAMES[5]: {"Recording accuracy (%)": 57.5099, "Recording macro-F1": 0.5619},
    MODEL_NAMES[6]: {"Recording accuracy (%)": 96.2451, "Recording macro-F1": 0.9624},
    MODEL_NAMES[7]: {"Recording accuracy (%)": 97.63, "Recording macro-F1": 0.9763},
}
rows = []
for name in MODEL_NAMES:
    m = metrics.get(name)
    rows.append({
        "Model": name,
        "Recording accuracy (%)": m["Recording accuracy (%)"] if m else "Not supplied",
        "Recording macro-F1": m["Recording macro-F1"] if m else "Not supplied",
    })
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
st.info("The displayed metrics represent the recording-level test performance of all eight trained models, evaluated on 506 test recordings across 22 bird species.")
st.caption("Do not compare metrics produced from different test manifests or evaluation protocols as if they were the same experiment.")
