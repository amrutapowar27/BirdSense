import streamlit as st
import pandas as pd
from src.ui_common import apply_theme, render_sidebar, SPECIES

st.set_page_config(page_title="Bird Explorer | BirdSense", page_icon="ðŸ¦", layout="wide")
apply_theme(); render_sidebar()
st.title("ðŸ¦ Bird Explorer")
st.caption("Explore the 22 species supported by the trained classifier.")
query = st.text_input("Search species", placeholder="Type a bird species name...")
filtered = [s for s in SPECIES if query.lower() in s.lower()]
st.metric("Matching species", len(filtered))
cols = st.columns(3)
for i, name in enumerate(filtered):
    with cols[i % 3]:
        st.markdown(f"**{i+1}. {name}**")
        st.caption("Supported classification label")
if not filtered:
    st.warning("No species matched your search.")
st.divider()
st.subheader("Complete class index")
st.dataframe(pd.DataFrame({"Class index": range(len(SPECIES)), "Species": SPECIES}), use_container_width=True, hide_index=True)
st.caption("This page lists the classifier's output classes; it does not provide an independent ornithological species guide.")

