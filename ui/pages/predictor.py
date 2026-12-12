"""
Cardiovascular Disease Risk Predictor Page
Provides comprehensive patient evaluation, explainable AI factor drivers,
what-if lifestyle intervention simulations, cohort comparisons, and PDF reporting.
"""

import streamlit as st
import pandas as pd
import numpy as np
import io

from utils.helpers import get_example_patient, EXAMPLE_PATIENTS
from utils.report_generator import generate_patient_pdf_report
from ui.components import (
    render_gauge_chart,
    render_bp_scale,
    render_bmi_scale,
    render_factor_contributions_chart,
    render_what_if_delta,
    render_disclaimer_card,
    render_model_limitations,
    render_privacy_note
)


def render_predictor_page(predictor):
    st.subheader("Comprehensive Patient Cardiovascular Assessment")
    st.write("Input patient demographics, vital signs, and behavioral indicators to estimate 10-year cardiovascular risk probability.")

    # Initialize session history
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []

    # Initialize patient form state if not present
    if "patient_input" not in st.session_state:
        st.session_state["patient_input"] = get_example_patient("Case B: Borderline Moderate-Risk Male")

    # Presets row
    st.markdown("<div style='font-size: 0.85rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b; margin-bottom: 8px;'>Preconfigured Clinical Presets</div>", unsafe_allow_html=True)
    col_p1, col_p2, col_p3, col_p4 = st.columns(4)

    with col_p1:
        if st.button("Case A: Low-Risk Female", use_container_width=True):
            st.session_state["patient_input"] = get_example_patient("Case A: Low-Risk Young Female")
            st.rerun()

    with col_p2:
        if st.button("Case B: Moderate-Risk Male", use_container_width=True):
            st.session_state["patient_input"] = get_example_patient("Case B: Borderline Moderate-Risk Male")
            st.rerun()

    with col_p3:
        if st.button("Case C: High-Risk Senior", use_container_width=True):
            st.session_state["patient_input"] = get_example_patient("Case C: High-Risk Hypertensive Senior Male")
            st.rerun()

    with col_p4:
        if st.button("Reset Default Inputs", use_container_width=True):
            st.session_state["patient_input"] = {
                "age_years": 50, "gender": 2, "height": 170, "weight": 75.0,
                "ap_hi": 125, "ap_lo": 80, "cholesterol": 1, "gluc": 1,
                "smoke": 0, "alco": 0, "active": 1
            }
            st.rerun()

    patient = st.session_state["patient_input"]
    st.markdown("---")

    # Clinical Input Form
    with st.form("patient_clinical_form"):
        col_c1, col_c2, col_c3 = st.columns(3)

        with col_c1:
            st.markdown("##### Demographics & Anthropometrics")
            age = st.slider("Chronological Age (Years)", min_value=25, max_value=85, value=int(patient.get("age_years", 50)), step=1)
            gender_label = st.radio("Biological Sex", ["Female", "Male"], index=0 if patient.get("gender", 1) == 1 else 1, horizontal=True)
            gender = 1 if gender_label == "Female" else 2
            height = st.number_input("Height (cm)", min_value=120, max_value=220, value=int(patient.get("height", 170)), step=1)
            weight = st.number_input("Body Weight (kg)", min_value=35.0, max_value=200.0, value=float(patient.get("weight", 75.0)), step=0.5)

            # Live BMI preview
            live_bmi = round(weight / ((height / 100) ** 2), 2)
            render_bmi_scale(live_bmi)

        with col_c2:
            st.markdown("##### Hemodynamics & Blood Pressure")
            ap_hi = st.slider("Systolic Blood Pressure (ap_hi mmHg)", min_value=80, max_value=220, value=int(patient.get("ap_hi", 125)), step=1)
            ap_lo = st.slider("Diastolic Blood Pressure (ap_lo mmHg)", min_value=40, max_value=140, value=int(patient.get("ap_lo", 80)), step=1)
            render_bp_scale(ap_hi, ap_lo)

        with col_c3:
            st.markdown("##### Metabolic Markers & Lifestyle")
            chol_opts = ["1: Normal (<200 mg/dL)", "2: Above Normal (200-239)", "3: Well Above Normal (≥240)"]
            chol_idx = min(max(patient.get("cholesterol", 1) - 1, 0), 2)
            chol_str = st.selectbox("Serum Cholesterol Level", chol_opts, index=chol_idx)
            cholesterol = int(chol_str[0])

            gluc_opts = ["1: Normal (<100 mg/dL)", "2: Above Normal (100-125)", "3: Well Above Normal (≥126)"]
            gluc_idx = min(max(patient.get("gluc", 1) - 1, 0), 2)
            gluc_str = st.selectbox("Blood Glucose Level", gluc_opts, index=gluc_idx)
            gluc = int(gluc_str[0])

            smoke = 1 if st.checkbox("Current Tobacco Smoker", value=bool(patient.get("smoke", 0))) else 0
            alco = 1 if st.checkbox("Regular Alcohol Intake (≥2 drinks/day)", value=bool(patient.get("alco", 0))) else 0
            active = 1 if st.checkbox("Physically Active (≥150 min/week)", value=bool(patient.get("active", 1))) else 0

        submit_btn = st.form_submit_button("Calculate Cardiovascular Risk Assessment", type="primary", use_container_width=True)

    # Process Form
    current_patient_dict = {
        "age_years": age, "gender": gender, "height": height, "weight": weight,
        "ap_hi": ap_hi, "ap_lo": ap_lo, "cholesterol": cholesterol, "gluc": gluc,
        "smoke": smoke, "alco": alco, "active": active
    }
    st.session_state["patient_input"] = current_patient_dict

    # Check for valid systolic/diastolic relationship
    if ap_lo >= ap_hi:
        st.error(f"Invalid Blood Pressure Configuration: Diastolic pressure ({ap_lo} mmHg) cannot be equal to or higher than systolic ({ap_hi} mmHg). Please adjust values.", icon=":material/error:")
        return

    # Run Prediction
    with st.spinner("Analyzing hemodynamic telemetry and computing risk attribution..."):
        try:
            result = predictor.predict(current_patient_dict)
            st.session_state["latest_result"] = result
            if submit_btn:
                st.toast("Cardiovascular evaluation completed successfully.", icon=":material/check_circle:")
                # Append to session history (capped at 50)
                history_record = current_patient_dict.copy()
                history_record["risk_probability"] = f"{result['probability_percent']}%"
                history_record["risk_tier"] = result["risk_tier"]
                st.session_state["prediction_history"].insert(0, history_record)
                if len(st.session_state["prediction_history"]) > 50:
                    st.session_state["prediction_history"].pop()
        except Exception as e:
            st.error(f"Prediction error encountered: {str(e)}")
            return

    # Render Results Section
    st.markdown("### Assessment Findings & Risk Stratification")
    res_col1, res_col2 = st.columns([1, 1.1])

    with res_col1:
        render_gauge_chart(result["probability_percent"], result["risk_tier"], result["risk_color"])
        st.caption(f"{result['risk_description']}")

    with res_col2:
        st.markdown("#### Flagged Clinical Risk Indicators")
        if result["flagged_risk_factors"]:
            for f in result["flagged_risk_factors"]:
                st.markdown(f'<div class="flagged-item-box">{f}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="healthy-item-box">No critical biometric or lifestyle risk factors were flagged in this examination.</div>', unsafe_allow_html=True)

        st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
        st.markdown("#### Clinical Guidance & Suggested Interventions")
        for idx, rec in enumerate(result["clinical_recommendations"], 1):
            st.markdown(f"**{idx}.** {rec}")

    st.markdown("---")

    # Two column analytics: Explainable AI & Cohort Comparison
    an_col1, an_col2 = st.columns(2)

    with an_col1:
        st.markdown("#### Why This Result? (Factor Attributions)")
        render_factor_contributions_chart(result["factor_contributions"])

    with an_col2:
        st.markdown("#### Compare With People Like You")
        cohort = predictor.get_cohort_comparison(current_patient_dict)
        if cohort:
            st.markdown(f"Benchmarked against **{cohort['cohort_name']}** within the derivation cohort:")

            c_m1, c_m2 = st.columns(2)
            with c_m1:
                st.metric(
                    label="Cohort Average CVD Prevalence",
                    value=f"{cohort['cohort_cvd_rate']:.1f}%",
                    delta=f"{result['probability_percent'] - cohort['cohort_cvd_rate']:+.1f}% vs Cohort",
                    delta_color="inverse"
                )
                st.metric(
                    label="Cohort Avg Systolic BP",
                    value=f"{cohort['cohort_avg_ap_hi']:.0f} mmHg",
                    delta=f"{ap_hi - cohort['cohort_avg_ap_hi']:+.0f} mmHg",
                    delta_color="inverse"
                )
            with c_m2:
                st.metric(
                    label="Cohort Avg Diastolic BP",
                    value=f"{cohort['cohort_avg_ap_lo']:.0f} mmHg",
                    delta=f"{ap_lo - cohort['cohort_avg_ap_lo']:+.0f} mmHg",
                    delta_color="inverse"
                )
                st.metric(
                    label="Cohort Avg BMI",
                    value=f"{cohort['cohort_avg_bmi']:.1f} kg/m²",
                    delta=f"{result['calculated_bmi'] - cohort['cohort_avg_bmi']:+.1f} kg/m²",
                    delta_color="inverse"
                )
        else:
            st.info("Cohort comparison statistics currently unavailable for this demographic bracket.")

    st.markdown("---")

    # Interactive What-If Intervention Simulator
    st.markdown("### What-If Clinical Intervention Simulator")
    st.write("Simulate the preventive impact of lifestyle and therapeutic modifications (weight reduction, blood pressure control, smoking cessation):")

    sim_c1, sim_c2 = st.columns([1.2, 1])

    with sim_c1:
        sim_quit_smoke = st.checkbox("Quit Tobacco Smoking", value=(smoke == 0), disabled=(smoke == 0))
        sim_become_active = st.checkbox("Adopt Recommended Exercise Routine", value=True)
        sim_wt_loss = st.slider("Simulate Weight Reduction (kg)", min_value=0.0, max_value=25.0, value=4.0 if result["calculated_bmi"] >= 25 else 0.0, step=0.5)
        sim_bp_drop = st.slider("Simulate Systolic BP Reduction (mmHg)", min_value=0, max_value=40, value=15 if ap_hi >= 130 else 0, step=1)

        sim_patient = current_patient_dict.copy()
        if smoke == 1 and sim_quit_smoke:
            sim_patient["smoke"] = 0
        if sim_become_active:
            sim_patient["active"] = 1
        sim_patient["weight"] = max(35.0, weight - sim_wt_loss)
        sim_patient["ap_hi"] = max(80, ap_hi - sim_bp_drop)
        if sim_patient["ap_lo"] >= sim_patient["ap_hi"]:
            sim_patient["ap_lo"] = sim_patient["ap_hi"] - 15

    with sim_c2:
        try:
            sim_result = predictor.predict(sim_patient)
            render_what_if_delta(result["probability_percent"], sim_result["probability_percent"])
            if sim_result["probability_percent"] < result["probability_percent"]:
                st.success(f"Simulated interventions reduce risk tier to **{sim_result['risk_tier']}**.", icon=":material/trending_down:")
        except Exception:
            st.info("Simulated parameters must maintain valid physiological ranges.")

    st.markdown("---")

    # PDF Report Generation & Session History
    rep_col1, rep_col2 = st.columns([1, 1.2])

    with rep_col1:
        st.markdown("#### Clinical Summary Report")
        st.write("Generate and download a comprehensive, one-page PDF cardiovascular evaluation report:")
        try:
            pdf_bytes = generate_patient_pdf_report(current_patient_dict, result)
            st.download_button(
                label="Download Clinical PDF Report",
                data=pdf_bytes,
                file_name=f"cardio_risk_report_{gender_label.lower()}_{age}y.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        except Exception as e:
            st.error(f"Error generating PDF report: {e}")

    with rep_col2:
        st.markdown("#### Active Session Assessment History")
        history = st.session_state.get("prediction_history", [])
        if history:
            df_hist = pd.DataFrame(history)
            st.dataframe(df_hist[["age_years", "ap_hi", "ap_lo", "risk_probability", "risk_tier"]], height=130, use_container_width=True)
            csv_hist = df_hist.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Export Session History (CSV)",
                data=csv_hist,
                file_name="cardio_session_history.csv",
                mime="text/csv",
                use_container_width=True
            )
        else:
            st.caption("No assessments recorded in current session yet.")

    # Disclaimers and Limitations
    render_disclaimer_card()
    render_model_limitations()
    render_privacy_note()
