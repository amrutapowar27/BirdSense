import streamlit as st
import pandas as pd
from src.ui_common import apply_theme, render_sidebar

st.set_page_config(page_title="Prediction History | BirdSense", page_icon="ðŸ•˜", layout="wide")
apply_theme(); render_sidebar()
st.title("ðŸ•˜ Prediction History")
st.caption("Predictions recorded during the current Streamlit session.")
history = st.session_state.get("bird_history", [])
if not history:
    st.info("No prediction history yet. Analyze a recording from Bird Identification.")
else:
    df = pd.DataFrame([{k: v for k, v in row.items() if k != "file_hash"} for row in history])
    st.metric("Total predictions", len(df))
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button("â¬‡ Download history CSV", df.to_csv(index=False), "bird_prediction_history.csv", "text/csv")
    if st.button("Clear session history", type="secondary"):
        st.session_state["bird_history"] = []
        st.success("Session history cleared.")
        st.rerun()
st.caption("History is stored in Streamlit session state. It is not a permanent database and may reset when the session ends.")

