"""
Cardiovascular Disease Prediction - Data Preprocessing Module
Handles data loading, validation, outlier removal, and feature engineering.
"""

import os
import pandas as pd
import numpy as np


def load_raw_data(filepath="cardio_train (1).csv"):
    """
    Load raw cardiovascular dataset. Supports fallback naming.
    """
    if not os.path.exists(filepath):
        # Alternative path check
        alt_paths = ["cardio_train.csv", "data/cardio_train.csv", "cardio_train (1).csv"]
        for alt in alt_paths:
            if os.path.exists(alt):
                filepath = alt
                break

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found at: {filepath}")

    print(f"[INFO] Loading dataset from: {filepath}")
    df = pd.read_csv(filepath, sep=";")
    print(f"[INFO] Raw dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def preprocess_data(df, drop_id=True, verbose=True):
    """
    Performs comprehensive data preprocessing:
    1. Removes duplicates
    2. Drops non-predictive columns (id)
    3. Converts age from days to years
    4. Calculates Body Mass Index (BMI)
    5. Engineers clinical features: Pulse Pressure and Mean Arterial Pressure (MAP)
    6. Filters physiological anomalies and extreme outliers in blood pressure, height, weight
    """
    initial_rows = len(df)
    df_clean = df.copy()

    # 1. Remove duplicate records (ignoring ID if present)
    cols_to_check = [col for col in df_clean.columns if col != "id"]
    dup_count = df_clean.duplicated(subset=cols_to_check).sum()
    if dup_count > 0:
        df_clean = df_clean.drop_duplicates(subset=cols_to_check).reset_index(drop=True)
        if verbose:
            print(f"[PREPROCESSING] Removed {dup_count} duplicate rows.")

    # 2. Drop ID column if requested
    if drop_id and "id" in df_clean.columns:
        df_clean = df_clean.drop(columns=["id"])
        if verbose:
            print("[PREPROCESSING] Dropped 'id' column.")

    # 3. Feature Engineering: Age in years
    # Age is originally recorded in days
    df_clean["age_years"] = (df_clean["age"] / 365.25).round(1)

    # 4. Feature Engineering: Body Mass Index (BMI = kg / m^2)
    df_clean["bmi"] = (df_clean["weight"] / ((df_clean["height"] / 100) ** 2)).round(2)

    # BMI Category (WHO criteria)
    # 0: Underweight (<18.5), 1: Normal (18.5-24.9), 2: Overweight (25-29.9), 3: Obese (>=30)
    df_clean["bmi_category"] = pd.cut(
        df_clean["bmi"],
        bins=[0, 18.5, 24.9, 29.9, 100],
        labels=[0, 1, 2, 3],
        right=False
    ).astype(float)

    # 5. Feature Engineering: Pulse Pressure & Mean Arterial Pressure (MAP)
    # Pulse pressure = Systolic - Diastolic
    df_clean["pulse_pressure"] = df_clean["ap_hi"] - df_clean["ap_lo"]
    # MAP = Diastolic + (Pulse Pressure / 3)
    df_clean["map"] = (df_clean["ap_lo"] + (df_clean["pulse_pressure"] / 3.0)).round(2)

    # 6. Physiological Outlier Filtering:
    # Based on clinical guidelines (AHA / ESC):
    # - Systolic BP (ap_hi): 70 to 240 mmHg
    # - Diastolic BP (ap_lo): 40 to 160 mmHg
    # - ap_hi > ap_lo (Systolic must be strictly higher than Diastolic)
    # - Height: 120 cm to 220 cm (remove data entry errors like 55cm or 250cm)
    # - Weight: 35 kg to 200 kg
    # - BMI: 12 to 60 kg/m^2
    valid_mask = (
        (df_clean["ap_hi"] >= 70) & (df_clean["ap_hi"] <= 240) &
        (df_clean["ap_lo"] >= 40) & (df_clean["ap_lo"] <= 160) &
        (df_clean["ap_hi"] > df_clean["ap_lo"]) &
        (df_clean["height"] >= 120) & (df_clean["height"] <= 220) &
        (df_clean["weight"] >= 35) & (df_clean["weight"] <= 200) &
        (df_clean["bmi"] >= 12) & (df_clean["bmi"] <= 60)
    )

    df_clean = df_clean[valid_mask].reset_index(drop=True)
    retained_rows = len(df_clean)
    removed_rows = initial_rows - retained_rows
    retention_pct = (retained_rows / initial_rows) * 100

    if verbose:
        print(f"[PREPROCESSING] Outliers removed: {removed_rows} rows.")
        print(f"[PREPROCESSING] Cleaned dataset shape: {df_clean.shape} ({retention_pct:.2f}% retained)")
        print(f"[PREPROCESSING] Target class distribution: {dict(df_clean['cardio'].value_counts())}")

    return df_clean


if __name__ == "__main__":
    raw_df = load_raw_data()
    clean_df = preprocess_data(raw_df)
    print("\nSample Preprocessed Data:")
    print(clean_df.head())
