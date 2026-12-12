"""
========================================================================================
            CARDIOVASCULAR DISEASE PREDICTION - END-TO-END PIPELINE
========================================================================================
Project Goals (from Project Specifications):
 1. Perform data pre-processing operations (duplicates, outliers, feature engineering).
 2. Draw all essential plots for data analysis and clinical insights.
 3. Show correlation matrix of features according to the datasets.
 4. Find accuracy levels of ML techniques: SVM, KNN, DT, LR, RF.
 5. Build and export the best Machine Learning model for cardiovascular disease detection.
========================================================================================
"""

import sys
import os
import time

# Ensure src is on python path
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from src.data_preprocessing import load_raw_data, preprocess_data
from src.eda_visualization import generate_all_visualizations
from src.model_training import run_full_training_pipeline
from src.predict import CardiovascularPredictor


def main():
    print("=" * 80)
    print("               CARDIOVASCULAR DISEASE PREDICTION PROJECT")
    print("=" * 80)
    start_total = time.time()

    # -------------------------------------------------------------------------
    # STEP 1: DATA PREPROCESSING OPERATIONS
    # -------------------------------------------------------------------------
    print("\n[STEP 1/5] Executing Data Preprocessing & Feature Engineering...")
    raw_df = load_raw_data("cardio_train (1).csv")
    clean_df = preprocess_data(raw_df, drop_id=True, verbose=True)

    # -------------------------------------------------------------------------
    # STEP 2: DATA ANALYSIS & VISUALIZATION (DRAW ALL POSSIBLE PLOTS)
    # -------------------------------------------------------------------------
    print("\n[STEP 2/5] Generating Clinical Data Visualizations & Statistical Insights...")
    top_correlations = generate_all_visualizations(clean_df, output_dir="visualizations")

    # -------------------------------------------------------------------------
    # STEP 3: FEATURE CORRELATION MATRIX ANALYSIS
    # -------------------------------------------------------------------------
    print("\n[STEP 3/5] Correlation Matrix Summary:")
    print("Top factors correlated with Cardiovascular Disease:")
    for feature, corr_val in top_correlations.head(7).items():
        print(f"  - {feature:<16}: r = {corr_val:+.4f}")

    # -------------------------------------------------------------------------
    # STEP 4 & 5: MACHINE LEARNING BENCHMARKING & BEST MODEL BUILDING
    # -------------------------------------------------------------------------
    print("\n[STEP 4 & 5] Training & Evaluating 5 Machine Learning Algorithms...")
    print("Algorithms: SVM, KNN, Decision Trees, Logistic Regression, Random Forest")
    comparison_df, best_name, best_clf, scaler, feature_names = run_full_training_pipeline(clean_df)

    # -------------------------------------------------------------------------
    # CLINICAL PREDICTION DEMONSTRATION
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("              CLINICAL PREDICTION DEMONSTRATION ON TEST PROFILES")
    print("=" * 80)
    predictor = CardiovascularPredictor(model_dir="models")

    patient_cases = [
        {
            "case_name": "Case A: Low-Risk Young Healthy Female",
            "profile": {
                "age_years": 32, "gender": 1, "height": 165, "weight": 58,
                "ap_hi": 110, "ap_lo": 70, "cholesterol": 1, "gluc": 1,
                "smoke": 0, "alco": 0, "active": 1
            }
        },
        {
            "case_name": "Case B: Borderline Moderate-Risk Middle-Aged Male",
            "profile": {
                "age_years": 50, "gender": 2, "height": 175, "weight": 84,
                "ap_hi": 135, "ap_lo": 85, "cholesterol": 2, "gluc": 1,
                "smoke": 1, "alco": 0, "active": 1
            }
        },
        {
            "case_name": "Case C: High-Risk Hypertensive Senior Male",
            "profile": {
                "age_years": 62, "gender": 2, "height": 170, "weight": 96,
                "ap_hi": 165, "ap_lo": 105, "cholesterol": 3, "gluc": 2,
                "smoke": 1, "alco": 1, "active": 0
            }
        }
    ]

    for case in patient_cases:
        print(f"\n--- {case['case_name']} ---")
        p = case["profile"]
        print(f"Patient Stats: Age={p['age_years']}, BP={p['ap_hi']}/{p['ap_lo']}, BMI={round(p['weight']/((p['height']/100)**2), 1)}, Chol={p['cholesterol']}, Smoker={p['smoke']}")
        result = predictor.predict(p)
        print(f"Diagnosis Outcome : {result['prediction']}")
        print(f"Risk Probability  : {result['probability_percent']}% ({result['risk_tier']})")
        print(f"Risk Factors      : {', '.join(result['flagged_risk_factors']) if result['flagged_risk_factors'] else 'None'}")
        print(f"Action Advised    : {result['clinical_recommendations'][0]}")

    elapsed_total = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"  SUCCESS: PIPELINE COMPLETED IN {elapsed_total:.1f} SECONDS!")
    print(f"  Best Model Selected: {best_name}")
    print(f"  Visualizations Saved : ./visualizations/ (11 high-res PNG plots)")
    print(f"  Model Artifacts Saved: ./models/")
    print("=" * 80)


if __name__ == "__main__":
    main()
