"""
Unit & Integration Tests for Cardiovascular Disease Predictor
Executes automated test coverage for input validation, feature order,
risk tier categorization, and clinical recommendations using pytest.
"""

import pytest
import os
import sys

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.predict import CardiovascularPredictor
from utils.helpers import get_example_patient, validate_batch_dataframe
import pandas as pd


@pytest.fixture(scope="module")
def predictor():
    """Initializes and provides the predictor fixture."""
    return CardiovascularPredictor(model_dir="models")


def test_predictor_initialization(predictor):
    """Verifies that the model and metadata load properly."""
    assert predictor is not None
    assert predictor.model is not None
    assert len(predictor.feature_names) == 14
    assert predictor.feature_names == [
        "age_years", "gender", "height", "weight", "ap_hi", "ap_lo",
        "cholesterol", "gluc", "smoke", "alco", "active", "bmi", "pulse_pressure", "map"
    ]


def test_valid_prediction_structure(predictor):
    """Ensures predict() returns a complete diagnostic dictionary with all expected keys."""
    patient = {
        "age_years": 52, "gender": 2, "height": 170, "weight": 78,
        "ap_hi": 135, "ap_lo": 85, "cholesterol": 2, "gluc": 1,
        "smoke": 0, "alco": 0, "active": 1
    }
    result = predictor.predict(patient)

    assert "prediction" in result
    assert "probability_percent" in result
    assert 0.0 <= result["probability_percent"] <= 100.0
    assert "risk_tier" in result
    assert "risk_color" in result
    assert "calculated_bmi" in result
    assert "flagged_risk_factors" in result
    assert "clinical_recommendations" in result
    assert "factor_contributions" in result
    assert isinstance(result["factor_contributions"], dict)
    assert len(result["factor_contributions"]) > 0


def test_risk_tier_boundaries(predictor):
    """Verifies the four risk tiers according to probability thresholds."""
    # Healthy young profile should yield Low or Moderate Risk
    young_healthy = {
        "age_years": 29, "gender": 1, "height": 165, "weight": 52,
        "ap_hi": 105, "ap_lo": 68, "cholesterol": 1, "gluc": 1,
        "smoke": 0, "alco": 0, "active": 1
    }
    res_healthy = predictor.predict(young_healthy)
    assert res_healthy["risk_level"] in ["low", "moderate"]
    assert res_healthy["probability_percent"] < 50.0

    # High-risk profile (elderly, stage 2 hypertension, obese, cholesterol 3, smoker)
    senior_hypertensive = {
        "age_years": 64, "gender": 2, "height": 168, "weight": 98,
        "ap_hi": 170, "ap_lo": 110, "cholesterol": 3, "gluc": 2,
        "smoke": 1, "alco": 1, "active": 0
    }
    res_high = predictor.predict(senior_hypertensive)
    assert res_high["risk_level"] in ["high", "critical"]
    assert res_high["probability_percent"] >= 50.0


def test_invalid_blood_pressure_validation(predictor):
    """Ensures ValueError is raised when diastolic BP >= systolic BP."""
    inverted_bp = {
        "age_years": 50, "gender": 1, "height": 165, "weight": 70,
        "ap_hi": 110, "ap_lo": 130,  # Diastolic > Systolic
        "cholesterol": 1, "gluc": 1, "smoke": 0, "alco": 0, "active": 1
    }
    with pytest.raises(ValueError) as excinfo:
        predictor.predict(inverted_bp)
    assert "strictly higher" in str(excinfo.value)


def test_physiological_bounds_validation(predictor):
    """Ensures impossible values trigger ValueError."""
    extreme_systolic = {
        "age_years": 50, "gender": 1, "height": 165, "weight": 70,
        "ap_hi": 500, "ap_lo": 80,  # 500 mmHg impossible
        "cholesterol": 1, "gluc": 1, "smoke": 0, "alco": 0, "active": 1
    }
    with pytest.raises(ValueError):
        predictor.predict(extreme_systolic)


def test_cohort_comparison(predictor):
    """Verifies that cohort demographic benchmark retrieval functions properly."""
    patient = {"gender": 1, "age_years": 45}
    cohort = predictor.get_cohort_comparison(patient)

    if cohort is not None:
        assert cohort["gender"] == "Female"
        assert cohort["age_band"] == "40-49"
        assert "cohort_cvd_rate" in cohort
        assert "cohort_avg_ap_hi" in cohort


def test_batch_validation_helper():
    """Verifies batch CSV schema validation."""
    valid_data = pd.DataFrame([{
        "age_years": 50, "gender": 1, "height": 165, "weight": 65,
        "ap_hi": 120, "ap_lo": 80, "cholesterol": 1, "gluc": 1,
        "smoke": 0, "alco": 0, "active": 1
    }])
    is_valid, errors, _ = validate_batch_dataframe(valid_data)
    assert is_valid is True
    assert len(errors) == 0

    # Inverted BP batch row
    invalid_data = pd.DataFrame([{
        "age_years": 50, "gender": 1, "height": 165, "weight": 65,
        "ap_hi": 80, "ap_lo": 120,
        "cholesterol": 1, "gluc": 1, "smoke": 0, "alco": 0, "active": 1
    }])
    is_valid_inv, errors_inv, _ = validate_batch_dataframe(invalid_data)
    assert is_valid_inv is False
    assert any("Diastolic BP >= Systolic BP" in e for e in errors_inv)
