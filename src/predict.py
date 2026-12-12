"""
Cardiovascular Disease Prediction - Inference & Clinical Recommendation Module
Provides centralized prediction, risk stratification, SHAP/heuristic factor attributions,
cohort comparisons, and personalized clinical guidance.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd

MODEL_DIR = "models"


class CardiovascularPredictor:
    """
    Centralized Inference Engine for Cardiovascular Risk Estimation.
    Reused across the CLI, Web App, Batch Inference, and Test Suite.
    """

    def __init__(self, model_dir=MODEL_DIR):
        self.model_dir = model_dir
        self.model_path = os.path.join(model_dir, "best_cardio_model.joblib")
        self.scaler_path = os.path.join(model_dir, "scaler.joblib")
        self.meta_path = os.path.join(model_dir, "model_metadata.json")
        self.summary_path = os.path.join(model_dir, "dataset_summary.json")

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Trained model not found at: {self.model_path}. Run 'python main.py' first.")

        self.model = joblib.load(self.model_path)
        self.scaler = joblib.load(self.scaler_path)

        with open(self.meta_path, "r") as f:
            self.metadata = json.load(f)

        self.feature_names = self.metadata.get("feature_names", [
            "age_years", "gender", "height", "weight", "ap_hi", "ap_lo",
            "cholesterol", "gluc", "smoke", "alco", "active", "bmi", "pulse_pressure", "map"
        ])
        self.model_name = self.metadata.get("model_name", "Random Forest (RF)")
        self.requires_scaling = any(k in self.model_name for k in ["LR", "KNN", "SVM"])

        # Load summary cohort statistics if available
        self.summary_data = {}
        if os.path.exists(self.summary_path):
            try:
                with open(self.summary_path, "r") as f:
                    self.summary_data = json.load(f)
            except Exception:
                self.summary_data = {}

        # Default feature baselines (medians) for factor deviations
        self.feature_medians = self.summary_data.get("feature_medians", {
            "age_years": 54.0, "gender": 1.0, "height": 165.0, "weight": 72.0,
            "ap_hi": 120.0, "ap_lo": 80.0, "cholesterol": 1.0, "gluc": 1.0,
            "smoke": 0.0, "alco": 0.0, "active": 1.0, "bmi": 26.3,
            "pulse_pressure": 40.0, "map": 93.3
        })

        # Initialize SHAP explainer lazily for Random Forest
        self._shap_explainer = None
        self._shap_initialized = False

    def validate_inputs(self, patient_dict):
        """
        Validates clinical inputs and raises ValueError with clear actionable messaging.
        """
        ap_hi = float(patient_dict.get("ap_hi", 120))
        ap_lo = float(patient_dict.get("ap_lo", 80))

        if ap_lo >= ap_hi:
            raise ValueError(
                f"Systolic blood pressure ({ap_hi} mmHg) must be strictly higher than diastolic ({ap_lo} mmHg)."
            )
        if ap_hi < 60 or ap_hi > 260:
            raise ValueError(f"Systolic blood pressure ({ap_hi} mmHg) is outside physiological range (60-260 mmHg).")
        if ap_lo < 30 or ap_lo > 180:
            raise ValueError(f"Diastolic blood pressure ({ap_lo} mmHg) is outside physiological range (30-180 mmHg).")

        height = float(patient_dict.get("height", 165))
        if height < 90 or height > 240:
            raise ValueError(f"Height ({height} cm) is outside plausible range (90-240 cm).")

        weight = float(patient_dict.get("weight", 70))
        if weight < 25 or weight > 250:
            raise ValueError(f"Weight ({weight} kg) is outside plausible range (25-250 kg).")

    def preprocess_patient(self, patient_dict):
        """
        Validates inputs, computes engineered biometric features, and returns DataFrame
        with the exact training feature order.
        """
        self.validate_inputs(patient_dict)
        p = patient_dict.copy()

        # Age conversion
        if "age_years" not in p:
            if "age" in p:
                p["age_years"] = round(p["age"] / 365.25, 1) if p["age"] > 120 else float(p["age"])
            else:
                p["age_years"] = 50.0

        # BMI
        if "bmi" not in p:
            h_m = float(p["height"]) / 100.0
            p["bmi"] = round(float(p["weight"]) / (h_m ** 2), 2)

        # Pulse Pressure & MAP
        p["pulse_pressure"] = float(p["ap_hi"]) - float(p["ap_lo"])
        p["map"] = round(float(p["ap_lo"]) + (p["pulse_pressure"] / 3.0), 2)

        # Build single-row DataFrame with strict column order
        row = {feat: [p[feat]] for feat in self.feature_names}
        return pd.DataFrame(row)

    def _get_shap_explainer(self):
        """Initializes SHAP TreeExplainer safely."""
        if not self._shap_initialized:
            try:
                import shap
                # Only use TreeExplainer if model is tree/forest
                if hasattr(self.model, "estimators_"):
                    self._shap_explainer = shap.TreeExplainer(self.model)
            except Exception:
                self._shap_explainer = None
            self._shap_initialized = True
        return self._shap_explainer

    def calculate_factor_contributions(self, df_patient):
        """
        Computes per-factor contributions to the risk prediction.
        Tries SHAP TreeExplainer first; falls back to feature importance * deviation.
        Returns a dict of {feature_label: contribution_score_signed}.
        """
        feature_labels = {
            "ap_hi": "Systolic Blood Pressure",
            "ap_lo": "Diastolic Blood Pressure",
            "map": "Mean Arterial Pressure (MAP)",
            "pulse_pressure": "Pulse Pressure",
            "age_years": "Age (Chronological)",
            "cholesterol": "Serum Cholesterol",
            "bmi": "Body Mass Index (BMI)",
            "weight": "Body Weight",
            "gluc": "Blood Glucose",
            "smoke": "Tobacco Smoking",
            "active": "Physical Activity",
            "alco": "Alcohol Consumption",
            "height": "Height",
            "gender": "Biological Sex"
        }

        contributions = {}
        explainer = self._get_shap_explainer()

        # Strategy A: SHAP TreeExplainer
        if explainer is not None:
            try:
                shap_vals = explainer.shap_values(df_patient)
                # shap_values for binary classifier can be a list of 2 arrays or a 3D array
                if isinstance(shap_vals, list) and len(shap_vals) == 2:
                    vals = shap_vals[1][0]  # Positive class (cardio = 1)
                elif hasattr(shap_vals, "shape") and len(shap_vals.shape) == 3:
                    vals = shap_vals[0, :, 1]
                else:
                    vals = np.array(shap_vals).flatten()

                for col, val in zip(self.feature_names, vals):
                    lbl = feature_labels.get(col, col)
                    contributions[lbl] = round(float(val), 4)
                return contributions
            except Exception:
                pass  # Fallback to Strategy B

        # Strategy B: Fallback heuristic (Importance x Standardized Deviation from Median)
        importances = getattr(self.model, "feature_importances_", None)
        if importances is None:
            importances = [1.0 / len(self.feature_names)] * len(self.feature_names)

        # Approximate feature scales for normalization
        scales = {
            "ap_hi": 15.0, "ap_lo": 10.0, "map": 12.0, "pulse_pressure": 12.0,
            "age_years": 7.0, "cholesterol": 0.6, "bmi": 4.5, "weight": 14.0,
            "gluc": 0.5, "smoke": 0.3, "active": 0.4, "alco": 0.2, "height": 8.0, "gender": 0.5
        }

        for col, imp in zip(self.feature_names, importances):
            val = float(df_patient[col].iloc[0])
            median = self.feature_medians.get(col, val)
            scale = scales.get(col, 1.0)
            
            # Directional adjustment: being active is protective (higher = lower risk)
            if col == "active":
                direction = -1.0 if val == 1 else 1.0
                score = direction * imp * 0.5
            else:
                deviation = (val - median) / scale
                score = deviation * imp

            lbl = feature_labels.get(col, col)
            contributions[lbl] = round(float(score), 4)

        return contributions

    def predict(self, patient_dict):
        """
        Executes full clinical risk prediction pipeline.
        Returns probability, tier, color, flagged factors, recommendations, and factor contributions.
        """
        df_patient = self.preprocess_patient(patient_dict)

        X_eval = self.scaler.transform(df_patient) if self.requires_scaling else df_patient

        pred_code = int(self.model.predict(X_eval)[0])

        if hasattr(self.model, "predict_proba"):
            probability = float(self.model.predict_proba(X_eval)[0][1])
        else:
            probability = 1.0 if pred_code == 1 else 0.0

        prob_pct = round(probability * 100, 1)

        # Responsible-AI Risk Stratification (Green / Yellow / Orange / Red)
        if probability < 0.25:
            risk_tier = "Low Estimated Risk"
            risk_color = "#10b981"  # Emerald Green
            risk_level = "low"
            risk_desc = "Patient profile is predominantly within normal cardiovascular parameters."
        elif probability < 0.50:
            risk_tier = "Moderate Estimated Risk"
            risk_color = "#f59e0b"  # Amber Yellow
            risk_level = "moderate"
            risk_desc = "Mild elevation detected in selected hemodynamic or metabolic indicators."
        elif probability < 0.75:
            risk_tier = "Elevated Estimated Risk"
            risk_color = "#f97316"  # Orange
            risk_level = "high"
            risk_desc = "Significant risk factors detected. Clinical evaluation and lifestyle modifications recommended."
        else:
            risk_tier = "Critical Estimated Risk"
            risk_color = "#ef4444"  # Red
            risk_level = "critical"
            risk_desc = "High-risk cardiovascular profile. Comprehensive physician evaluation strongly advised."

        # Flagged Clinical Risk Factors
        ap_hi = float(patient_dict["ap_hi"])
        ap_lo = float(patient_dict["ap_lo"])
        bmi = float(df_patient["bmi"].iloc[0])
        chol = int(patient_dict.get("cholesterol", 1))
        gluc = int(patient_dict.get("gluc", 1))
        smoke = int(patient_dict.get("smoke", 0))
        alco = int(patient_dict.get("alco", 0))
        active = int(patient_dict.get("active", 1))

        flagged_risks = []
        if ap_hi >= 140 or ap_lo >= 90:
            flagged_risks.append(f"Stage 2 Hypertension ({ap_hi:.0f}/{ap_lo:.0f} mmHg)")
        elif ap_hi >= 130 or ap_lo >= 80:
            flagged_risks.append(f"Stage 1 Hypertension ({ap_hi:.0f}/{ap_lo:.0f} mmHg)")
        elif ap_hi >= 120 and ap_lo < 80:
            flagged_risks.append(f"Elevated Blood Pressure ({ap_hi:.0f}/{ap_lo:.0f} mmHg)")

        if bmi >= 30:
            flagged_risks.append(f"Obesity: BMI = {bmi:.1f} kg/m²")
        elif bmi >= 25:
            flagged_risks.append(f"Overweight: BMI = {bmi:.1f} kg/m²")

        if chol == 3:
            flagged_risks.append("Well Above Normal Serum Cholesterol (Level 3)")
        elif chol == 2:
            flagged_risks.append("Above Normal Serum Cholesterol (Level 2)")

        if gluc > 1:
            flagged_risks.append(f"Elevated Blood Glucose (Level {gluc})")

        if smoke == 1:
            flagged_risks.append("Active Tobacco Smoking")
        if alco == 1:
            flagged_risks.append("Regular Alcohol Intake")
        if active == 0:
            flagged_risks.append("Physical Inactivity (Sedentary Routine)")

        # Clinical Guidance & Interventions
        recommendations = []
        if ap_hi >= 130 or ap_lo >= 80:
            recommendations.append("Adopt a DASH (Dietary Approaches to Stop Hypertension) diet low in sodium.")
        if bmi >= 25:
            recommendations.append("Target a 5-10% body weight reduction through caloric moderation.")
        if chol > 1:
            recommendations.append("Reduce saturated fats and request a comprehensive lipid panel.")
        if smoke == 1:
            recommendations.append("Enroll in smoking cessation counseling to reduce acute arterial stiffness.")
        if active == 0:
            recommendations.append("Engage in at least 150 minutes of moderate aerobic activity weekly.")
        if not recommendations:
            recommendations.append("Continue balanced nutrition, active lifestyle, and annual health screenings.")

        # Compute factor contributions
        contributions = self.calculate_factor_contributions(df_patient)

        return {
            "prediction": risk_tier,
            "prediction_code": pred_code,
            "probability_percent": prob_pct,
            "probability_decimal": probability,
            "risk_tier": risk_tier,
            "risk_level": risk_level,
            "risk_color": risk_color,
            "risk_description": risk_desc,
            "calculated_bmi": bmi,
            "pulse_pressure": float(df_patient["pulse_pressure"].iloc[0]),
            "map": float(df_patient["map"].iloc[0]),
            "flagged_risk_factors": flagged_risks,
            "clinical_recommendations": recommendations,
            "factor_contributions": contributions,
            "model_used": self.model_name
        }

    def get_cohort_comparison(self, patient_dict):
        """
        Retrieves population statistics for patients in the same age band and gender.
        """
        gender = int(patient_dict.get("gender", 1))
        age = float(patient_dict.get("age_years", 50))

        if age < 40:
            band = "30-39"
        elif age < 50:
            band = "40-49"
        elif age < 60:
            band = "50-59"
        else:
            band = "60-69"

        cohort_key = f"gender_{gender}_age_{band}"
        cohort_info = self.summary_data.get("cohorts", {}).get(cohort_key, None)

        if not cohort_info:
            return None

        gender_name = "Female" if gender == 1 else "Male"
        return {
            "cohort_name": f"{gender_name}s aged {band}",
            "gender": gender_name,
            "age_band": band,
            "cohort_cvd_rate": cohort_info.get("cvd_rate", 50.0),
            "cohort_avg_ap_hi": cohort_info.get("mean_ap_hi", 128.0),
            "cohort_avg_ap_lo": cohort_info.get("mean_ap_lo", 81.0),
            "cohort_avg_bmi": cohort_info.get("mean_bmi", 27.5),
            "cohort_smoke_pct": cohort_info.get("smoke_pct", 8.8),
            "cohort_active_pct": cohort_info.get("active_pct", 80.0)
        }


if __name__ == "__main__":
    predictor = CardiovascularPredictor()
    sample = {
        "age_years": 52, "gender": 2, "height": 170, "weight": 82,
        "ap_hi": 140, "ap_lo": 90, "cholesterol": 2, "gluc": 1,
        "smoke": 0, "alco": 0, "active": 1
    }
    res = predictor.predict(sample)
    print("Probability:", res["probability_percent"])
    print("Tier:", res["risk_tier"])
    print("Contributions:", res["factor_contributions"])
