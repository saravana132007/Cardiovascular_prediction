"""
Utility helpers for Cardiovascular Disease Prediction Application.
"""

import io
import pandas as pd


EXAMPLE_PATIENTS = {
    "Case A: Low-Risk Young Female": {
        "age_years": 32,
        "gender": 1,          # Female
        "height": 165,        # cm
        "weight": 58,         # kg
        "ap_hi": 110,         # mmHg
        "ap_lo": 70,          # mmHg
        "cholesterol": 1,     # Normal
        "gluc": 1,            # Normal
        "smoke": 0,           # Non-smoker
        "alco": 0,            # Non-drinker
        "active": 1           # Active
    },
    "Case B: Borderline Moderate-Risk Male": {
        "age_years": 50,
        "gender": 2,          # Male
        "height": 175,        # cm
        "weight": 84,         # kg
        "ap_hi": 135,         # mmHg
        "ap_lo": 85,          # mmHg
        "cholesterol": 2,     # Above normal
        "gluc": 1,            # Normal
        "smoke": 1,           # Smoker
        "alco": 0,            # Non-drinker
        "active": 1           # Active
    },
    "Case C: High-Risk Hypertensive Senior Male": {
        "age_years": 62,
        "gender": 2,          # Male
        "height": 170,        # cm
        "weight": 96,         # kg
        "ap_hi": 165,         # mmHg
        "ap_lo": 105,         # mmHg
        "cholesterol": 3,     # Well above normal
        "gluc": 2,            # Above normal
        "smoke": 1,           # Smoker
        "alco": 1,            # Alcohol intake
        "active": 0           # Inactive
    }
}


def get_example_patient(case_name):
    """Returns a deep copy of an example patient profile."""
    return EXAMPLE_PATIENTS.get(case_name, EXAMPLE_PATIENTS["Case A: Low-Risk Young Female"]).copy()


def generate_batch_template_csv():
    """Generates a downloadable sample CSV template for batch predictions."""
    template_data = [
        {"patient_id": "PT-001", "age_years": 52, "gender": 2, "height": 172, "weight": 82, "ap_hi": 138, "ap_lo": 88, "cholesterol": 2, "gluc": 1, "smoke": 0, "alco": 0, "active": 1},
        {"patient_id": "PT-002", "age_years": 38, "gender": 1, "height": 162, "weight": 56, "ap_hi": 115, "ap_lo": 75, "cholesterol": 1, "gluc": 1, "smoke": 0, "alco": 0, "active": 1},
        {"patient_id": "PT-003", "age_years": 64, "gender": 2, "height": 168, "weight": 92, "ap_hi": 160, "ap_lo": 100, "cholesterol": 3, "gluc": 2, "smoke": 1, "alco": 1, "active": 0},
        {"patient_id": "PT-004", "age_years": 47, "gender": 1, "height": 160, "weight": 68, "ap_hi": 128, "ap_lo": 82, "cholesterol": 1, "gluc": 1, "smoke": 0, "alco": 0, "active": 1},
        {"patient_id": "PT-005", "age_years": 58, "gender": 2, "height": 176, "weight": 88, "ap_hi": 145, "ap_lo": 92, "cholesterol": 2, "gluc": 2, "smoke": 1, "alco": 0, "active": 0}
    ]
    df_template = pd.DataFrame(template_data)
    csv_buffer = io.StringIO()
    df_template.to_csv(csv_buffer, index=False)
    return csv_buffer.getvalue().encode("utf-8")


def validate_batch_dataframe(df):
    """
    Validates uploaded CSV file against required clinical schema and ranges.
    Returns (is_valid: bool, error_messages: list, cleaned_df: pd.DataFrame).
    """
    required_cols = ["age_years", "gender", "height", "weight", "ap_hi", "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active"]
    errors = []

    # Check for missing required columns
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        # Check if 'age' in days was provided instead of age_years
        if "age" in df.columns and "age_years" in missing:
            df["age_years"] = (df["age"] / 365.25).round(1)
            missing.remove("age_years")

    if missing:
        errors.append(f"Missing required columns: {', '.join(missing)}")
        return False, errors, df

    # Type casting and sanity checks
    cleaned = df.copy()
    try:
        cleaned["age_years"] = pd.to_numeric(cleaned["age_years"])
        cleaned["gender"] = pd.to_numeric(cleaned["gender"]).astype(int)
        cleaned["height"] = pd.to_numeric(cleaned["height"])
        cleaned["weight"] = pd.to_numeric(cleaned["weight"])
        cleaned["ap_hi"] = pd.to_numeric(cleaned["ap_hi"])
        cleaned["ap_lo"] = pd.to_numeric(cleaned["ap_lo"])
        cleaned["cholesterol"] = pd.to_numeric(cleaned["cholesterol"]).astype(int)
        cleaned["gluc"] = pd.to_numeric(cleaned["gluc"]).astype(int)
        cleaned["smoke"] = pd.to_numeric(cleaned["smoke"]).astype(int)
        cleaned["alco"] = pd.to_numeric(cleaned["alco"]).astype(int)
        cleaned["active"] = pd.to_numeric(cleaned["active"]).astype(int)
    except Exception as e:
        errors.append(f"Data type conversion error: {str(e)}")
        return False, errors, df

    # Check for invalid blood pressure relationship
    bp_invalids = (cleaned["ap_lo"] >= cleaned["ap_hi"]).sum()
    if bp_invalids > 0:
        errors.append(f"Found {bp_invalids} rows where Diastolic BP >= Systolic BP. Systolic must be strictly higher.")

    # Check ranges
    if (cleaned["ap_hi"] < 60).any() or (cleaned["ap_hi"] > 260).any():
        errors.append("Some Systolic BP (ap_hi) values fall outside physiological bounds (60-260 mmHg).")

    if (cleaned["ap_lo"] < 30).any() or (cleaned["ap_lo"] > 180).any():
        errors.append("Some Diastolic BP (ap_lo) values fall outside physiological bounds (30-180 mmHg).")

    if (cleaned["cholesterol"] < 1).any() or (cleaned["cholesterol"] > 3).any():
        errors.append("Cholesterol values must be integers between 1 and 3 (1: Normal, 2: Above, 3: Well Above).")

    if (cleaned["gender"].isin([1, 2]) == False).any():
        errors.append("Gender values must be 1 (Female) or 2 (Male).")

    is_valid = len(errors) == 0
    return is_valid, errors, cleaned
