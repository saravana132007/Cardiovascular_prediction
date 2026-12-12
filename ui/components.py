"""
Reusable UI Components for Cardiovascular Disease Prediction Web Application.
Provides Plotly gauge, visual scales, factor attribution charts, and clinical notices
using crisp vector SVG icons and high-end healthcare dashboard design.
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np


def render_hero_header(model_name="Random Forest", accuracy=73.3, roc_auc=0.799, records=70000):
    """Renders the gradient hero header with crisp vector SVG logo and 4 headline stat cards."""
    html_content = f"""
    <div class="hero-container">
        <div class="hero-header-top">
            <div class="hero-ecg-icon">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline>
                </svg>
            </div>
            <div>
                <h1 class="hero-title">CardioVision AI Analytics</h1>
            </div>
        </div>
        <div class="hero-subtitle">
            Cardiovascular risk stratification and explainable clinical decision support powered by ensemble machine learning on 70,000 patient examinations.
        </div>
        <div class="hero-metrics">
            <div class="hero-stat-card">
                <div class="hero-stat-value">{accuracy:.1f}%</div>
                <div class="hero-stat-label">Model Test Accuracy</div>
            </div>
            <div class="hero-stat-card">
                <div class="hero-stat-value">{roc_auc:.4f}</div>
                <div class="hero-stat-label">Area Under ROC (AUC)</div>
            </div>
            <div class="hero-stat-card">
                <div class="hero-stat-value">{records:,}</div>
                <div class="hero-stat-label">Derivation Cohort Records</div>
            </div>
            <div class="hero-stat-card">
                <div class="hero-stat-value">5 Models</div>
                <div class="hero-stat-label">Cross-Benchmarked (RF, LR, DT, KNN, SVM)</div>
            </div>
        </div>
    </div>
    """
    st.markdown(html_content, unsafe_allow_html=True)


def render_gauge_chart(probability_pct, risk_tier, risk_color):
    """
    Renders an interactive Plotly semicircular gauge showing risk probability
    with the 4 color zones (Green, Yellow, Orange, Red) and risk tier label.
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability_pct,
        number={
            "suffix": "%",
            "font": {"size": 44, "color": risk_color, "family": "Plus Jakarta Sans"}
        },
        title={
            "text": f"<b>{risk_tier.upper()}</b><br><span style='font-size:12px;color:#64748b;'>Estimated 10-Yr Cardiovascular Risk Probability</span>",
            "font": {"size": 15, "family": "Plus Jakarta Sans"}
        },
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1.5, "tickcolor": "#94a3b8", "ticks": "outside"},
            "bar": {"color": risk_color, "thickness": 0.28},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 25], "color": "#d1fae5"},    # Low (soft emerald)
                {"range": [25, 50], "color": "#fef3c7"},   # Moderate (soft amber)
                {"range": [50, 75], "color": "#ffedd5"},   # High (soft orange)
                {"range": [75, 100], "color": "#fee2e2"}   # Critical (soft red)
            ],
            "threshold": {
                "line": {"color": "#0f172a", "width": 3},
                "thickness": 0.8,
                "value": probability_pct
            }
        }
    ))

    fig.update_layout(
        height=270,
        margin=dict(l=20, r=20, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans"}
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_bp_scale(ap_hi, ap_lo):
    """
    Visual BP category bar highlighting AHA stages:
    Normal (<120 & <80) | Elevated (120-129 & <80) | Stage 1 (130-139 or 80-89) | Stage 2 (>=140 or >=90)
    """
    if ap_hi >= 140 or ap_lo >= 90:
        stage = "Stage 2 Hypertension"
        color = "#ef4444"
    elif ap_hi >= 130 or ap_lo >= 80:
        stage = "Stage 1 Hypertension"
        color = "#f97316"
    elif ap_hi >= 120 and ap_lo < 80:
        stage = "Elevated Blood Pressure"
        color = "#f59e0b"
    else:
        stage = "Normal Blood Pressure"
        color = "#10b981"

    html = f"""
    <div style="background: rgba(148, 163, 184, 0.08); border-radius: 10px; padding: 12px 16px; margin: 8px 0 16px 0; border: 1px solid rgba(148, 163, 184, 0.15);">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
            <span style="font-size: 0.80rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b;">AHA Blood Pressure Spectrum</span>
            <span style="font-size: 0.82rem; font-weight: 700; color: {color};">{stage} ({ap_hi:.0f}/{ap_lo:.0f} mmHg)</span>
        </div>
        <div style="height: 8px; border-radius: 4px; display: flex; overflow: hidden; background: #e2e8f0; position: relative;">
            <div style="flex: 1; background: #10b981;" title="Normal (<120/<80)"></div>
            <div style="flex: 1; background: #f59e0b;" title="Elevated (120-129/<80)"></div>
            <div style="flex: 1; background: #f97316;" title="Stage 1 (130-139/80-89)"></div>
            <div style="flex: 1; background: #ef4444;" title="Stage 2 (≥140/≥90)"></div>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.70rem; color: #94a3b8; margin-top: 4px;">
            <span>Normal</span>
            <span>Elevated</span>
            <span>Stage 1</span>
            <span>Stage 2</span>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_bmi_scale(bmi):
    """
    Visual BMI scale highlighting WHO categories:
    Underweight (<18.5) | Normal (18.5-24.9) | Overweight (25-29.9) | Obese (>=30)
    """
    if bmi < 18.5:
        cat = "Underweight"
        color = "#0284c7"
    elif bmi < 25.0:
        cat = "Normal Weight"
        color = "#10b981"
    elif bmi < 30.0:
        cat = "Overweight"
        color = "#f59e0b"
    else:
        cat = "Obese"
        color = "#ef4444"

    html = f"""
    <div style="background: rgba(148, 163, 184, 0.08); border-radius: 10px; padding: 12px 16px; margin: 8px 0 16px 0; border: 1px solid rgba(148, 163, 184, 0.15);">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px;">
            <span style="font-size: 0.80rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b;">WHO BMI Spectrum</span>
            <span style="font-size: 0.82rem; font-weight: 700; color: {color};">{cat} ({bmi:.1f} kg/m²)</span>
        </div>
        <div style="height: 8px; border-radius: 4px; display: flex; overflow: hidden; background: #e2e8f0;">
            <div style="flex: 1; background: #0284c7;" title="Underweight (<18.5)"></div>
            <div style="flex: 1.5; background: #10b981;" title="Normal (18.5-24.9)"></div>
            <div style="flex: 1.5; background: #f59e0b;" title="Overweight (25-29.9)"></div>
            <div style="flex: 1.5; background: #ef4444;" title="Obese (≥30)"></div>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.70rem; color: #94a3b8; margin-top: 4px;">
            <span>&lt;18.5</span>
            <span>18.5 - 24.9</span>
            <span>25 - 29.9</span>
            <span>≥30.0</span>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_factor_contributions_chart(contributions):
    """
    Renders a horizontal Plotly bar chart displaying each factor's contribution
    to this prediction (positive = elevates risk, negative = protective).
    """
    if not contributions:
        st.info("Feature contributions not available for this prediction.")
        return

    items = sorted(contributions.items(), key=lambda x: abs(x[1]), reverse=True)
    items = items[:8]
    items = items[::-1]

    labels = [x[0] for x in items]
    values = [x[1] for x in items]
    colors = ["#ef4444" if v >= 0 else "#10b981" for v in values]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker=dict(color=colors, line=dict(color="rgba(0,0,0,0.12)", width=1)),
        text=[f"{v:+.3f}" for v in values],
        textposition="outside",
        hoverinfo="y+x"
    ))

    fig.update_layout(
        title={
            "text": "<b>Primary Factor Drivers for This Patient</b><br><span style='font-size:11px;color:#64748b;'>Red = Elevates Risk | Green = Protective / Lowers Risk</span>",
            "font": {"size": 13, "family": "Plus Jakarta Sans"}
        },
        height=320,
        margin=dict(l=10, r=40, t=50, b=30),
        xaxis=dict(title="Relative Attribution Score (SHAP / Deviation)", zeroline=True, zerolinecolor="#94a3b8"),
        yaxis=dict(autorange=True),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans"}
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_what_if_delta(original_prob, new_prob):
    """
    Displays the before and after risk comparison with delta metric and comparison bar.
    """
    delta = round(new_prob - original_prob, 1)

    col_d1, col_d2, col_d3 = st.columns(3)
    with col_d1:
        st.metric(label="Baseline Risk", value=f"{original_prob:.1f}%")
    with col_d2:
        st.metric(label="Modified Risk", value=f"{new_prob:.1f}%")
    with col_d3:
        st.metric(
            label="Risk Reduction Impact",
            value=f"{delta:+.1f}%",
            delta=f"{delta:+.1f}%",
            delta_color="inverse"
        )

    fig = go.Figure(go.Bar(
        x=["Original Profile", "Simulated Profile"],
        y=[original_prob, new_prob],
        marker=dict(color=["#94a3b8", "#0d9488" if new_prob <= original_prob else "#ef4444"]),
        text=[f"{original_prob:.1f}%", f"{new_prob:.1f}%"],
        textposition="outside"
    ))
    fig.update_layout(
        height=180,
        yaxis=dict(range=[0, 100], title="Risk Probability (%)"),
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Plus Jakarta Sans"}
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def render_disclaimer_card():
    """Renders the standard responsible-AI medical disclaimer card with SVG shield alert icon."""
    st.markdown("""
    <div class="disclaimer-card">
        <div class="disclaimer-title">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#b45309" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">
                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
                <line x1="12" y1="8" x2="12" y2="12"/>
                <line x1="12" y1="16" x2="12.01" y2="16"/>
            </svg>
            <span>Responsible AI & Medical Practice Notice</span>
        </div>
        This application is an educational, research, and clinical screening decision-support aid.
        It does not formulate a definitive medical diagnosis and cannot substitute for professional clinical judgment,
        laboratory biomarkers, or emergency medical care. Please consult a qualified healthcare provider for personalized medical evaluation.
    </div>
    """, unsafe_allow_html=True)


def render_model_limitations():
    """Renders the model limitations expander with transparent performance reporting."""
    with st.expander("Model Limitations & Clinical Scope"):
        st.markdown("""
        - **Cross-Validated Accuracy (~73.3%)**: While providing high statistical discriminative power ($AUC \\approx 0.80$), ~27% of complex cases may fall outside standard tree thresholds.
        - **Data Source & Demographic Scope**: Derived from 70,000 eastern European patient examinations. Biases may exist regarding dietary patterns, genetic predispositions, and recording habits.
        - **Absence of Specialized Cardiac Biomarkers**: Does not incorporate high-sensitivity cardiac troponin, coronary artery calcium (CAC) scoring, or 12-lead ECG telemetry.
        - **Zero Persistence Guarantee**: No patient data entered into this platform is stored, transmitted, or logged outside of your active browser session.
        """)


def render_privacy_note():
    """Renders a concise privacy note with an SVG lock indicator."""
    st.markdown("""
    <div style="font-size: 0.82rem; color: #64748b; display: flex; align-items: center; gap: 8px; margin-top: 8px;">
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#64748b" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">
            <rect x="3" y="11" width="18" height="11" rx="2" ry="2"/>
            <path d="M7 11V7a5 5 0 0 1 10 0v4"/>
        </svg>
        <span><b>Privacy Guarantee</b>: Patient vitals and uploaded files are processed strictly in-memory and discarded upon session termination.</span>
    </div>
    """, unsafe_allow_html=True)
