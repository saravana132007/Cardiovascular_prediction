"""
About the Project & Machine Learning Methodology
Details dataset origins, preprocessing pipeline, model selection rationale, and clinical limitations.
"""

import streamlit as st
from ui.components import render_disclaimer_card, render_model_limitations


def render_about_page():
    st.subheader("CardioVision AI Architecture & Clinical Methodology")
    st.write("An academic and clinical data science exploration into cardiovascular risk estimation using classical and ensemble machine learning algorithms.")

    st.markdown(r"""
    ### 1. Derivation Dataset Specifications
    - **Source**: 70,000 anonymized patient examination records from the Kaggle Cardiovascular Disease Dataset.
    - **Target Variable (`cardio`)**: Binary classification (0 = Healthy, 1 = Documented Cardiovascular Disease).
    - **Class Balance**: 34,979 negative (49.97%) and 35,021 positive (50.03%) — an evenly balanced clinical dataset.
    - **Missing Values**: 0 missing or null entries across all 13 initial attributes.

    ---

    ### 2. Clinical Data Preprocessing Pipeline
    1. **Deduplication**: Identified and pruned 24 duplicate patient examination records.
    2. **Age Transformation**: Converted `age` from raw days to chronological years ($Age / 365.25$).
    3. **Hemodynamic & Physiological Range Cleaning**:
       - Filtered measurement and data-entry errors (e.g. negative blood pressure readings, values up to 16,000 mmHg).
       - Enforced physiological consistency ($ap\_hi > ap\_lo$, where systolic pressure must strictly exceed diastolic pressure).
       - Cleaned extreme anthropometric outliers ($120 \le \text{height} \le 220$ cm; $35 \le \text{weight} \le 200$ kg).
       - Retained **68,553 clean, physiologically plausible examinations (97.93%)**.
    4. **Feature Engineering**:
       - **Body Mass Index (BMI)**: Weight in kg divided by height in meters squared.
       - **Pulse Pressure**: $\text{Systolic BP} - \text{Diastolic BP}$, representing arterial stiffness.
       - **Mean Arterial Pressure (MAP)**: $\text{Diastolic BP} + \frac{\text{Pulse Pressure}}{3}$, representing perfusion pressure to vital organs.

    ---

    ### 3. Algorithm Selection & Benchmarking Strategy
    As mandated by project requirements, 5 distinct supervised classification families were rigorously evaluated on identical stratified 80/20 train/test splits (54,842 training samples, 13,711 test samples) with strict pre-scaling isolation:

    1. **Random Forest (RF) — Selected Champion Model**:
       - *Why Chosen*: Achieved top cross-validated test accuracy (**73.31%**) and highest discrimination (**ROC-AUC = 0.7992**).
       - Ensembles of de-correlated decision trees capture non-linear synergies between systolic blood pressure, age, cholesterol, and BMI without overfitting.
    2. **K-Nearest Neighbor (KNN, k=25)**:
       - Accurate local neighborhood discrimination (72.92% accuracy, 0.7879 AUC) but slower inference latency on large production datasets.
    3. **Decision Trees (DT, depth=8)**:
       - Highly interpretable tree boundaries (72.90% accuracy, 0.7922 AUC).
    4. **Logistic Regression (LR, L2 Regularized)**:
       - Rapid linear baseline (72.68% accuracy, 0.7912 AUC) confirming that blood pressure and age have strong monotonic relationships with disease.
    5. **Support Vector Machines (Linear/Calibrated SVC)**:
       - Maximizes margin hyperplane separating classes (72.61% accuracy, 0.7910 AUC).

    ---

    ### 4. Transparent Discussion of Model Accuracy (~73.3%)
    In medical screening from non-invasive, low-cost examination features (blood pressure cuff, scale, and basic questionnaires), **73.3% test accuracy and ~0.80 ROC-AUC** represents a strong statistical signal.
    Coronary artery disease is biologically multifactorial; factors such as genetics, coronary calcification, and micro-vascular inflammation cannot be observed from cuff blood pressure alone.
    """)

    render_disclaimer_card()
    render_model_limitations()
