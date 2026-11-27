"""Hinglish AI Analyzer - Streamlit entry point.   Run:  streamlit run app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import streamlit as st

st.set_page_config(page_title="Hinglish AI Analyzer", page_icon="💬", layout="wide")

pages = [
    st.Page("pages/0_Home_Dashboard.py", title="Home", icon="🏠", default=True),
    st.Page("pages/1_Text_Analyzer.py", title="Text Analyzer", icon="🔎"),
    st.Page("pages/2_Model_Comparison.py", title="Model Comparison", icon="📊"),
    st.Page("pages/3_Dataset_Explorer.py", title="Dataset Explorer", icon="🗂️"),
    st.Page("pages/4_About_Project.py", title="About Project", icon="📘"),
]
st.sidebar.markdown("### Hinglish AI Analyzer")
st.sidebar.caption("Sentiment + hate speech detection for code-mixed text. Classical ML, fully explainable.")
st.navigation(pages).run()
