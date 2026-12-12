"""
Cardiovascular Disease Interactive Data Explorer Page
Provides dynamic Plotly charts with interactive demographic and lifestyle filters,
plus fallbacks to static publication PNGs.
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from ui.components import render_disclaimer_card


@st.cache_data
def load_explorer_data():
    """Loads parquet sample if available; otherwise falls back to CSV."""
    if os.path.exists("data/sample.parquet"):
        return pd.read_parquet("data/sample.parquet")
    elif os.path.exists("cardio_train (1).csv"):
        from src.data_preprocessing import load_raw_data, preprocess_data
        return preprocess_data(load_raw_data(), drop_id=True, verbose=False)
    return None


def render_explore_page():
    st.subheader("Interactive Clinical Data & Population Explorer")
    st.write("Filter, explore, and analyze clinical trends, biomarker impacts, and hemodynamic correlations across patient cohorts.")

    df = load_explorer_data()
    if df is None:
        st.error("No dataset found. Please ensure `cardio_train (1).csv` is present.")
        return

    # Interactive Filters Section
    st.markdown("<div style='font-size: 0.85rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: #64748b; margin-bottom: 8px;'>Population Cohort Filters</div>", unsafe_allow_html=True)
    f_col1, f_col2, f_col3, f_col4 = st.columns(4)

    with f_col1:
        min_age, max_age = int(df["age_years"].min()), int(df["age_years"].max())
        age_range = st.slider("Age Filter", min_value=min_age, max_value=max_age, value=(35, 65))

    with f_col2:
        gender_filter = st.selectbox("Biological Sex", ["All Patients", "Female (1)", "Male (2)"])

    with f_col3:
        smoke_filter = st.selectbox("Smoking Status", ["All", "Non-Smoker (0)", "Smoker (1)"])

    with f_col4:
        active_filter = st.selectbox("Physical Activity", ["All", "Active (1)", "Sedentary (0)"])

    # Apply filters
    filtered_df = df[(df["age_years"] >= age_range[0]) & (df["age_years"] <= age_range[1])].copy()

    if gender_filter == "Female (1)":
        filtered_df = filtered_df[filtered_df["gender"] == 1]
    elif gender_filter == "Male (2)":
        filtered_df = filtered_df[filtered_df["gender"] == 2]

    if smoke_filter == "Non-Smoker (0)":
        filtered_df = filtered_df[filtered_df["smoke"] == 0]
    elif smoke_filter == "Smoker (1)":
        filtered_df = filtered_df[filtered_df["smoke"] == 1]

    if active_filter == "Active (1)":
        filtered_df = filtered_df[filtered_df["active"] == 1]
    elif active_filter == "Sedentary (0)":
        filtered_df = filtered_df[filtered_df["active"] == 0]

    st.caption(f"Displaying **{len(filtered_df):,}** matching patient examinations out of {len(df):,} sample records.")
    st.markdown("---")

    # Chart Selection Tabs
    tab_corr, tab_bp, tab_age, tab_bio, tab_lifestyle, tab_png = st.tabs([
        "Correlation Matrix",
        "Blood Pressure Distributions",
        "Age & Disease Progression",
        "Cholesterol & Glucose",
        "BMI & Lifestyle Factors",
        "Static Publication Archive"
    ])

    # 1. Interactive Correlation Heatmap
    with tab_corr:
        st.markdown("#### Interactive Feature Correlation Heatmap")
        corr_cols = ["age_years", "gender", "height", "weight", "bmi", "ap_hi", "ap_lo", "pulse_pressure", "map", "cholesterol", "gluc", "smoke", "alco", "active", "cardio"]
        corr_df = filtered_df[corr_cols].corr().round(3)

        fig_corr = px.imshow(
            corr_df,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="RdBu_r",
            zmin=-0.8,
            zmax=0.8,
            title="Pearson Correlation Coefficients with Cardiovascular Disease (cardio)"
        )
        fig_corr.update_layout(height=550, margin=dict(l=20, r=20, t=50, b=20), font={"family": "Plus Jakarta Sans"})
        st.plotly_chart(fig_corr, use_container_width=True)

    # 2. Blood Pressure Dynamics
    with tab_bp:
        st.markdown("#### Systolic & Diastolic Blood Pressure Dynamics")
        col_b1, col_b2 = st.columns(2)

        with col_b1:
            fig_ap_hi = px.histogram(
                filtered_df,
                x="ap_hi",
                color="cardio",
                barmode="overlay",
                nbins=40,
                color_discrete_map={0: "#10b981", 1: "#ef4444"},
                title="Systolic BP (ap_hi) Distribution by Cardiovascular Status",
                labels={"ap_hi": "Systolic Blood Pressure (mmHg)", "cardio": "Disease"}
            )
            fig_ap_hi.update_layout(height=380, legend=dict(title="Status", labels=dict(map={"0": "Healthy", "1": "Disease"})))
            st.plotly_chart(fig_ap_hi, use_container_width=True)

        with col_b2:
            # BP Stage rate analysis
            df_bp_stage = filtered_df.copy()
            conditions = [
                (df_bp_stage["ap_hi"] >= 140) | (df_bp_stage["ap_lo"] >= 90),
                (df_bp_stage["ap_hi"] >= 130) | (df_bp_stage["ap_lo"] >= 80),
                (df_bp_stage["ap_hi"] >= 120) & (df_bp_stage["ap_lo"] < 80)
            ]
            stages = ["Stage 2 HTN", "Stage 1 HTN", "Elevated"]
            df_bp_stage["BP_Category"] = np.select(conditions, stages, default="Normal")
            bp_agg = df_bp_stage.groupby("BP_Category", observed=False)["cardio"].mean().reset_index()
            bp_agg["CVD_Rate"] = (bp_agg["cardio"] * 100).round(1)

            order = ["Normal", "Elevated", "Stage 1 HTN", "Stage 2 HTN"]
            bp_agg["BP_Category"] = pd.Categorical(bp_agg["BP_Category"], categories=order, ordered=True)
            bp_agg = bp_agg.sort_values("BP_Category")

            fig_bp_rate = px.bar(
                bp_agg,
                x="BP_Category",
                y="CVD_Rate",
                text="CVD_Rate",
                color="CVD_Rate",
                color_continuous_scale="Reds",
                title="Cardiovascular Disease Prevalence by AHA Blood Pressure Stage (%)",
                labels={"CVD_Rate": "CVD Rate (%)", "BP_Category": "Blood Pressure Stage"}
            )
            fig_bp_rate.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_bp_rate.update_layout(height=380, yaxis=dict(range=[0, 100]))
            st.plotly_chart(fig_bp_rate, use_container_width=True)

    # 3. Age & Disease Progression
    with tab_age:
        st.markdown("#### Chronological Age & Cardiovascular Risk Progression")
        df_age = filtered_df.copy()
        df_age["Age_Decade"] = pd.cut(df_age["age_years"], bins=[25, 40, 50, 60, 70, 85], labels=["<40", "40-49", "50-59", "60-69", "70+"])
        age_agg = df_age.groupby("Age_Decade", observed=False)["cardio"].agg(["count", "mean"]).reset_index()
        age_agg["CVD_Rate"] = (age_agg["mean"] * 100).round(1)

        fig_age = px.line(
            age_agg,
            x="Age_Decade",
            y="CVD_Rate",
            markers=True,
            title="CVD Risk Trajectory Across Age Brackets",
            labels={"Age_Decade": "Age Bracket", "CVD_Rate": "CVD Rate (%)"}
        )
        fig_age.update_traces(line=dict(color="#0d9488", width=3), marker=dict(size=10, color="#ef4444"))
        fig_age.update_layout(height=400, yaxis=dict(range=[0, 100], title="Prevalence Rate (%)"))
        st.plotly_chart(fig_age, use_container_width=True)

    # 4. Biomarkers (Cholesterol & Glucose)
    with tab_bio:
        st.markdown("#### Serum Cholesterol and Glucose Impact")
        col_g1, col_g2 = st.columns(2)

        with col_g1:
            df_chol = filtered_df.copy()
            chol_names = {1: "1: Normal", 2: "2: Above Normal", 3: "3: Well Above Normal"}
            df_chol["Chol_Label"] = df_chol["cholesterol"].map(chol_names)
            chol_agg = df_chol.groupby("Chol_Label", observed=False)["cardio"].mean().reset_index()
            chol_agg["Rate"] = (chol_agg["cardio"] * 100).round(1)

            fig_chol = px.bar(
                chol_agg,
                x="Chol_Label",
                y="Rate",
                text="Rate",
                color="Rate",
                color_continuous_scale="Oranges",
                title="CVD Rate Across Cholesterol Tiers (%)",
                labels={"Rate": "CVD Rate (%)"}
            )
            fig_chol.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_chol.update_layout(height=380, yaxis=dict(range=[0, 100]))
            st.plotly_chart(fig_chol, use_container_width=True)

        with col_g2:
            df_gluc = filtered_df.copy()
            gluc_names = {1: "1: Normal", 2: "2: Above Normal", 3: "3: Well Above Normal"}
            df_gluc["Gluc_Label"] = df_gluc["gluc"].map(gluc_names)
            gluc_agg = df_gluc.groupby("Gluc_Label", observed=False)["cardio"].mean().reset_index()
            gluc_agg["Rate"] = (gluc_agg["cardio"] * 100).round(1)

            fig_gluc = px.bar(
                gluc_agg,
                x="Gluc_Label",
                y="Rate",
                text="Rate",
                color="Rate",
                color_continuous_scale="Purples",
                title="CVD Rate Across Glucose Tiers (%)",
                labels={"Rate": "CVD Rate (%)"}
            )
            fig_gluc.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_gluc.update_layout(height=380, yaxis=dict(range=[0, 100]))
            st.plotly_chart(fig_gluc, use_container_width=True)

    # 5. BMI & Lifestyle
    with tab_lifestyle:
        st.markdown("#### Anthropometric & Lifestyle Risk Factors")
        c_l1, c_l2 = st.columns(2)

        with c_l1:
            df_bmi = filtered_df.copy()
            cat_map = {0: "Underweight (<18.5)", 1: "Normal (18.5-24.9)", 2: "Overweight (25-29.9)", 3: "Obese (≥30)"}
            df_bmi["BMI_Tier"] = df_bmi["bmi_category"].map(cat_map)
            bmi_agg = df_bmi.groupby("BMI_Tier", observed=False)["cardio"].mean().reset_index()
            bmi_agg["CVD_Rate"] = (bmi_agg["cardio"] * 100).round(1)

            fig_bmi = px.bar(
                bmi_agg,
                x="BMI_Tier",
                y="CVD_Rate",
                text="CVD_Rate",
                color="CVD_Rate",
                color_continuous_scale="Tealgrn",
                title="CVD Rate by WHO Body Mass Index Class (%)",
                labels={"CVD_Rate": "CVD Rate (%)"}
            )
            fig_bmi.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_bmi.update_layout(height=380, yaxis=dict(range=[0, 100]))
            st.plotly_chart(fig_bmi, use_container_width=True)

        with c_l2:
            df_life = filtered_df.copy()
            life_stats = [
                {"Factor": "Non-Smoker", "CVD Rate": round(df_life[df_life["smoke"] == 0]["cardio"].mean() * 100, 1)},
                {"Factor": "Smoker", "CVD Rate": round(df_life[df_life["smoke"] == 1]["cardio"].mean() * 100, 1)},
                {"Factor": "Active", "CVD Rate": round(df_life[df_life["active"] == 1]["cardio"].mean() * 100, 1)},
                {"Factor": "Sedentary", "CVD Rate": round(df_life[df_life["active"] == 0]["cardio"].mean() * 100, 1)}
            ]
            df_ls = pd.DataFrame(life_stats)
            fig_ls = px.bar(
                df_ls,
                x="Factor",
                y="CVD Rate",
                text="CVD Rate",
                color="Factor",
                title="Cardiovascular Disease Prevalence by Lifestyle Habit (%)",
                labels={"CVD Rate": "CVD Rate (%)"}
            )
            fig_ls.update_traces(texttemplate="%{text}%", textposition="outside")
            fig_ls.update_layout(height=380, yaxis=dict(range=[0, 100]), showlegend=False)
            st.plotly_chart(fig_ls, use_container_width=True)

    # 6. Static Publication PNG Fallback
    with tab_png:
        st.markdown("#### High-Resolution Publication Visualizations (PNG Archive)")
        st.write("Browse the 300 DPI publication plots generated during the training pipeline:")

        plot_files = [
            ("07_correlation_matrix.png", "Comprehensive Pearson Correlation Matrix"),
            ("01_target_distribution.png", "Cardiovascular Disease Target Class Balance"),
            ("02_age_analysis.png", "Chronological Age Density & Risk Progression"),
            ("03_blood_pressure_analysis.png", "Systolic & Diastolic Blood Pressure Violin Analysis"),
            ("04_cholesterol_glucose_impact.png", "Serum Cholesterol & Glucose Impact"),
            ("05_lifestyle_factors.png", "Behavioral Lifestyle Risk Factors"),
            ("06_bmi_analysis.png", "Body Mass Index & Obesity Relationship")
        ]

        for fname, title in plot_files:
            fpath = os.path.join("visualizations", fname)
            if os.path.exists(fpath):
                st.markdown(f"##### {title}")
                st.image(fpath, use_container_width=True)
                st.markdown("---")

    render_disclaimer_card()
