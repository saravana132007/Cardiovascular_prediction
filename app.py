"""
CardioVision AI - Cardiovascular Disease Prediction & Decision Support System
Main Entrypoint and Navigation Router
"""

import os
import streamlit as st

from src.predict import CardiovascularPredictor
from ui.styles import apply_custom_css
from ui.components import render_hero_header
from ui.pages.predictor import render_predictor_page
from ui.pages.batch import render_batch_page
from ui.pages.explore import render_explore_page
from ui.pages.model import render_model_page
from ui.pages.learn import render_learn_page
from ui.pages.about import render_about_page

# 1. Page Configuration
st.set_page_config(
    page_title="CardioVision AI | Cardiovascular Risk Analytics",
    page_icon=":material/vital_signs:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Inject Modern CSS Styles
apply_custom_css()


# 3. Cache Singleton Inference Predictor
@st.cache_resource(show_spinner="Loading trained machine learning model artifacts...")
def get_predictor():
    """Initializes and caches the central CardiovascularPredictor."""
    try:
        return CardiovascularPredictor(model_dir="models")
    except Exception as e:
        st.error(f"Failed to load trained model: {e}")
        return None


predictor = get_predictor()

# 4. Global Hero Header
render_hero_header(
    model_name="Random Forest",
    accuracy=73.3,
    roc_auc=0.7992,
    records=70000
)

# 5. Sidebar Navigation
with st.sidebar:
    st.markdown("""
    <div class="brand-logo-container">
        <div class="brand-logo-icon">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline>
            </svg>
        </div>
        <div>
            <div style="font-size: 1.15rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.2;">CardioVision AI</div>
            <div style="font-size: 0.72rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em; font-weight: 600;">Clinical Decision Support</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    nav_selection = st.radio(
        "Navigation",
        [
            "Patient Risk Assessment",
            "Batch Cohort Screening",
            "Interactive Data Explorer",
            "Model Benchmarks & Thresholds",
            "Clinical Reference & Prevention",
            "About & Methodology"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("<div style='font-size: 0.78rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b; margin-bottom: 8px;'>System Status</div>", unsafe_allow_html=True)

    if predictor is not None:
        st.markdown(f"""
        <div class="status-badge">
            <span class="status-dot"></span>
            <span>Online: {predictor.model_name}</span>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="status-badge" style="background: rgba(239, 68, 68, 0.1); border-color: rgba(239, 68, 68, 0.3); color: #ef4444;">
            <span class="status-dot status-dot-red"></span>
            <span>Offline: Artifacts Missing</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    st.caption("Cohort: 70,000 Patient Records")
    st.caption("Architecture: Scikit-Learn Ensemble")
    st.caption("Privacy: In-Memory Non-Persistent")

# 6. Page Routing
if predictor is None:
    st.warning("Model artifacts missing in `models/`. Please execute `python main.py` in your terminal to train and serialize the model files.")
else:
    if nav_selection == "Patient Risk Assessment":
        render_predictor_page(predictor)
    elif nav_selection == "Batch Cohort Screening":
        render_batch_page(predictor)
    elif nav_selection == "Interactive Data Explorer":
        render_explore_page()
    elif nav_selection == "Model Benchmarks & Thresholds":
        render_model_page(predictor)
    elif nav_selection == "Clinical Reference & Prevention":
        render_learn_page()
    elif nav_selection == "About & Methodology":
        render_about_page()

# 7. Global Application Footer
st.markdown("""
<div class="app-footer">
    <b>CardioVision AI Analytics</b> • Academic & Clinical Decision Support System<br>
    Built with Python, Streamlit, Scikit-Learn & Plotly • Strictly Non-Persistent Local Session
</div>
""", unsafe_allow_html=True)
