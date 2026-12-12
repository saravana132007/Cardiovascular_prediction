"""
Cardiovascular Health Knowledge Base & Prevention Guide
Provides color-coded clinical reference standards (AHA BP, WHO BMI, Lipids)
and evidence-based lifestyle intervention protocols.
"""

import streamlit as st
import pandas as pd
from ui.components import render_disclaimer_card


def render_learn_page():
    st.subheader("Clinical Reference Standards & Cardiovascular Prevention")
    st.write("Understand clinical biomarker classifications, arterial mechanisms, and evidence-based preventive lifestyle guidelines.")

    tab_bp, tab_bmi, tab_lipids, tab_prevent = st.tabs([
        "Blood Pressure (AHA/ACC)",
        "Body Mass Index (WHO)",
        "Lipids & Glucose Metabolism",
        "Evidence-Based Prevention Protocols"
    ])

    # 1. Blood Pressure Standards
    with tab_bp:
        st.markdown("#### American Heart Association (AHA / ACC) Blood Pressure Guidelines")
        st.write("Blood pressure is recorded as systolic (pressure when heart contracts) over diastolic (pressure between beats).")

        bp_table = [
            {"Category": "Normal", "Systolic (mmHg)": "< 120", "And / Or": "AND", "Diastolic (mmHg)": "< 80", "Clinical Status": "Optimal hemodynamic state", "Color": "#10b981"},
            {"Category": "Elevated", "Systolic (mmHg)": "120 - 129", "And / Or": "AND", "Diastolic (mmHg)": "< 80", "Clinical Status": "Lifestyle intervention recommended", "Color": "#f59e0b"},
            {"Category": "Hypertension Stage 1", "Systolic (mmHg)": "130 - 139", "And / Or": "OR", "Diastolic (mmHg)": "80 - 89", "Clinical Status": "Medication + lifestyle therapy", "Color": "#f97316"},
            {"Category": "Hypertension Stage 2", "Systolic (mmHg)": "≥ 140", "And / Or": "OR", "Diastolic (mmHg)": "≥ 90", "Clinical Status": "Intensive dual pharmacotherapy", "Color": "#ef4444"},
            {"Category": "Hypertensive Crisis", "Systolic (mmHg)": "> 180", "And / Or": "AND/OR", "Diastolic (mmHg)": "> 120", "Clinical Status": "Immediate emergency care required", "Color": "#991b1b"}
        ]
        df_bp = pd.DataFrame(bp_table)
        st.dataframe(df_bp[["Category", "Systolic (mmHg)", "And / Or", "Diastolic (mmHg)", "Clinical Status"]], use_container_width=True)

        st.markdown("""
        ##### Vascular Mechanics of Hypertension
        Chronic elevated blood pressure induces **micro-tears in arterial endothelial linings**, prompting macrophages and oxidized LDL particles to aggregate into atherosclerotic plaques.
        Over time, arterial lumens narrow, increasing cardiac afterload and elevating the risk of myocardial infarction and ischemic stroke.
        """)

    # 2. BMI Standards
    with tab_bmi:
        st.markdown("#### World Health Organization (WHO) Adult BMI Standards")
        st.write("Body Mass Index is calculated as: $\\text{BMI} = \\frac{\\text{Weight (kg)}}{[\\text{Height (m)}]^2}$")

        bmi_table = [
            {"Category": "Underweight", "BMI Range (kg/m²)": "< 18.5", "Cardiovascular Impact": "Possible nutritional deficiency", "Accent": "Blue"},
            {"Category": "Normal Weight", "BMI Range (kg/m²)": "18.5 - 24.9", "Cardiovascular Impact": "Lowest baseline coronary risk", "Accent": "Green"},
            {"Category": "Overweight", "BMI Range (kg/m²)": "25.0 - 29.9", "Cardiovascular Impact": "Moderate elevation in vascular resistance", "Accent": "Amber"},
            {"Category": "Class 1 Obesity", "BMI Range (kg/m²)": "30.0 - 34.9", "Cardiovascular Impact": "Substantial left ventricular remodeling", "Accent": "Orange"},
            {"Category": "Class 2 & 3 Obesity", "BMI Range (kg/m²)": "≥ 35.0", "Cardiovascular Impact": "Severe systemic inflammation and cardiometabolic syndrome", "Accent": "Red"}
        ]
        st.dataframe(pd.DataFrame(bmi_table), use_container_width=True)

    # 3. Cholesterol & Glucose Standards
    with tab_lipids:
        st.markdown("#### Serum Lipids & Fasting Glucose Clinical Reference")

        col_lip1, col_lip2 = st.columns(2)

        with col_lip1:
            st.markdown("##### Total Cholesterol Tiers (Clinical Scale)")
            chol_data = [
                {"Level": "1: Normal", "Serum Level": "< 200 mg/dL (< 5.2 mmol/L)", "CVD Risk": "~44% Cohort Rate"},
                {"Level": "2: Above Normal", "Serum Level": "200 - 239 mg/dL (5.2 - 6.2 mmol/L)", "CVD Risk": "~67% Cohort Rate"},
                {"Level": "3: Well Above", "Serum Level": "≥ 240 mg/dL (≥ 6.2 mmol/L)", "CVD Risk": "~76% Cohort Rate"}
            ]
            st.dataframe(pd.DataFrame(chol_data), use_container_width=True)
            st.caption("Excess low-density lipoprotein (LDL) forms lipid cores in coronary arteries.")

        with col_lip2:
            st.markdown("##### Fasting Blood Sugar Classifications")
            gluc_data = [
                {"Level": "1: Normal", "Fasting Glucose": "< 100 mg/dL (< 5.6 mmol/L)", "Condition": "Euglycemia"},
                {"Level": "2: Above Normal", "Fasting Glucose": "100 - 125 mg/dL (5.6 - 6.9 mmol/L)", "Condition": "Impaired Fasting Glucose (Pre-diabetes)"},
                {"Level": "3: Well Above", "Fasting Glucose": "≥ 126 mg/dL (≥ 7.0 mmol/L)", "Condition": "Provisional Diabetes Mellitus"}
            ]
            st.dataframe(pd.DataFrame(gluc_data), use_container_width=True)
            st.caption("Hyperglycemia induces advanced glycation end-products (AGEs) that stiffen coronary walls.")

    # 4. Evidence-Based Prevention Protocols
    with tab_prevent:
        st.markdown("#### Evidence-Based Cardiovascular Prevention Protocols")

        p_col1, p_col2 = st.columns(2)

        with p_col1:
            st.markdown("""
            ##### 1. The DASH Dietary Protocol
            - **Sodium Restriction**: Limit daily sodium to $< 2,300$ mg (ideally $< 1,500$ mg for hypertensive patients).
            - **Potassium & Magnesium**: Consume leafy greens, bananas, legumes, and nuts to encourage vasodilation.
            - **Saturated Fat Reduction**: Substitute red meat and butter with extra virgin olive oil and wild-caught fatty fish (Omega-3 fatty acids).
            
            ##### 2. Aerobic Exercise Guidelines (WHO/AHA)
            - **Moderate Intensity**: Minimum **150-300 minutes/week** of brisk walking, cycling, or swimming.
            - **Vigorous Intensity**: Or **75-150 minutes/week** of running or HIIT workouts.
            - **Resistance Training**: Moderate muscle-strengthening exercises on 2 or more days per week.
            """)

        with p_col2:
            st.markdown("""
            ##### 3. Smoking Cessation & Arterial Recovery
            - **20 Minutes Post-Cessation**: Heart rate and blood pressure drop toward baseline.
            - **12 Hours**: Carbon monoxide levels in bloodstream normalize.
            - **1 Year**: Excess risk of coronary heart disease drops by 50%.
            - **5-15 Years**: Stroke risk decreases to that of a lifelong non-smoker.
            
            ##### 4. Weight Management & Adiposity
            - Every **5 kg reduction in body weight** produces an average **4-5 mmHg reduction in systolic blood pressure**.
            - Caloric moderation reduces circulating systemic inflammatory markers (hs-CRP, IL-6, TNF-alpha).
            """)

    render_disclaimer_card()
