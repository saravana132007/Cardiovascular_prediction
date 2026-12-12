"""
Cardiovascular Disease Batch Prediction Page
Allows bulk screening of multiple patient records from uploaded CSV files.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import io

from utils.helpers import generate_batch_template_csv, validate_batch_dataframe
from ui.components import render_disclaimer_card, render_privacy_note


def render_batch_page(predictor):
    st.subheader("Cohort & Batch Patient Screening")
    st.write("Upload a CSV file containing patient clinical records for rapid batch risk stratification and screening triage.")

    # Template download button
    col_t1, col_t2 = st.columns([1, 2])
    with col_t1:
        template_bytes = generate_batch_template_csv()
        st.download_button(
            label="Download Batch CSV Template",
            data=template_bytes,
            file_name="cardio_batch_sample_template.csv",
            mime="text/csv",
            use_container_width=True
        )
    with col_t2:
        st.caption("The template contains the required clinical columns: `age_years, gender, height, weight, ap_hi, ap_lo, cholesterol, gluc, smoke, alco, active`.")

    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Upload Cohort CSV File for Processing",
        type=["csv"],
        help="Upload standard comma-separated or semicolon-separated patient data."
    )

    if uploaded_file is None:
        st.info("Upload a patient CSV file or download the sample template above to test batch evaluation.", icon=":material/info:")
        render_disclaimer_card()
        render_privacy_note()
        return

    # Read uploaded CSV
    try:
        first_line = uploaded_file.readline().decode("utf-8")
        delimiter = ";" if ";" in first_line and "," not in first_line else ","
        uploaded_file.seek(0)
        df_upload = pd.read_csv(uploaded_file, sep=delimiter)
        st.success(f"Successfully loaded file with **{len(df_upload):,} records**.")
    except Exception as e:
        st.error(f"Error parsing uploaded CSV file: {str(e)}")
        return

    # Validate Schema
    is_valid, error_msgs, cleaned_df = validate_batch_dataframe(df_upload)

    if not is_valid:
        st.error("Data Validation Failed:", icon=":material/error:")
        for err in error_msgs:
            st.markdown(f"- {err}")
        st.warning("Please correct the issues in your CSV and re-upload.")
        return

    st.markdown("##### Uploaded Data Preview")
    st.dataframe(cleaned_df.head(), use_container_width=True)

    if st.button("Execute Cohort Risk Predictions", type="primary", use_container_width=True):
        results = []
        progress_bar = st.progress(0)
        total = len(cleaned_df)

        with st.spinner(f"Evaluating {total} patient records against Random Forest classifier..."):
            for i, row in cleaned_df.iterrows():
                p_dict = row.to_dict()
                try:
                    pred_res = predictor.predict(p_dict)
                    row_copy = p_dict.copy()
                    row_copy["estimated_risk_pct"] = pred_res["probability_percent"]
                    row_copy["risk_tier"] = pred_res["risk_tier"]
                    row_copy["calculated_bmi"] = pred_res["calculated_bmi"]
                    row_copy["flagged_count"] = len(pred_res["flagged_risk_factors"])
                    results.append(row_copy)
                except Exception:
                    continue

                if (i + 1) % max(1, total // 20) == 0:
                    progress_bar.progress((i + 1) / total)

            progress_bar.progress(1.0)

        df_results = pd.DataFrame(results)
        st.session_state["batch_results"] = df_results
        st.toast(f"Successfully screened {len(df_results)} patient records.", icon=":material/check_circle:")

    # Display results if available
    if "batch_results" in st.session_state and not st.session_state["batch_results"].empty:
        df_res = st.session_state["batch_results"]
        st.markdown("### Cohort Screening Results & Risk Stratification")

        # Metric summary row
        total_p = len(df_res)
        high_risk_count = (df_res["estimated_risk_pct"] >= 50.0).sum()
        high_risk_pct = (high_risk_count / total_p) * 100
        avg_risk = df_res["estimated_risk_pct"].mean()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Screened", f"{total_p:,}")
        m2.metric("Mean Risk Score", f"{avg_risk:.1f}%")
        m3.metric("Elevated / Critical Risk", f"{high_risk_count:,}", f"{high_risk_pct:.1f}%")
        m4.metric("Low / Moderate Risk", f"{total_p - high_risk_count:,}")

        # Summary Visualizations
        chart_c1, chart_c2 = st.columns(2)

        with chart_c1:
            tier_counts = df_res["risk_tier"].value_counts().reset_index()
            tier_counts.columns = ["Risk Tier", "Count"]
            colors = {
                "Low Estimated Risk": "#10b981",
                "Moderate Estimated Risk": "#f59e0b",
                "Elevated Estimated Risk": "#f97316",
                "Critical Estimated Risk": "#ef4444"
            }
            fig_pie = px.pie(
                tier_counts, 
                names="Risk Tier", 
                values="Count",
                color="Risk Tier",
                color_discrete_map=colors,
                title="Cohort Risk Stratification Breakdown",
                hole=0.45
            )
            fig_pie.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10), font={"family": "Plus Jakarta Sans"})
            st.plotly_chart(fig_pie, use_container_width=True)

        with chart_c2:
            fig_hist = px.histogram(
                df_res, 
                x="estimated_risk_pct", 
                nbins=20,
                color="risk_tier",
                color_discrete_map=colors,
                title="Risk Probability Density Distribution",
                labels={"estimated_risk_pct": "Estimated Risk Probability (%)"}
            )
            fig_hist.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10), font={"family": "Plus Jakarta Sans"})
            st.plotly_chart(fig_hist, use_container_width=True)

        # Full Table View
        st.markdown("#### Detailed Patient Cohort Register")
        st.dataframe(df_res, use_container_width=True)

        # Download Result CSV
        csv_out = df_res.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Complete Screening Results (CSV)",
            data=csv_out,
            file_name="cardiovascular_cohort_screening_results.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True
        )

    render_disclaimer_card()
    render_privacy_note()
