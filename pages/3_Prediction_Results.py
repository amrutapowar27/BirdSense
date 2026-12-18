import json
import streamlit as st
import matplotlib.pyplot as plt
from src.ui_common import apply_theme, render_sidebar, require_result, render_prediction_summary, segment_dataframe, report_dict

st.set_page_config(page_title="Prediction Results | BirdSense", page_icon="ðŸ“‹", layout="wide")
apply_theme(); render_sidebar()
st.title("ðŸ“‹ Prediction Results")
result = require_result()
render_prediction_summary(result)
st.divider()
st.subheader("Top 5 species predictions")
top = result["top5"]
import pandas as pd
top_df = pd.DataFrame([{"Species": x["species"], "Probability (%)": round(x["probability"]*100, 2)} for x in top])
a, b = st.columns(2)
a.dataframe(top_df, use_container_width=True, hide_index=True)
b.bar_chart(top_df.set_index("Species"), y="Probability (%)")
st.divider()
st.subheader("Segment-wise predictions")
segments = segment_dataframe(result)
st.dataframe(segments, use_container_width=True, hide_index=True)
st.divider()
st.subheader("Download classification report")
report = report_dict(result, st.session_state.get("bird_filename", "recording"))
a, b = st.columns(2)
a.download_button("â¬‡ Download JSON report", json.dumps(report, indent=2), "bird_classification_report.json", "application/json", use_container_width=True)
b.download_button("â¬‡ Download segment CSV", segments.to_csv(index=False), "bird_segment_predictions.csv", "text/csv", use_container_width=True)

