"""
Cardiovascular Disease Prediction - Exploratory Data Analysis & Visualization Module
Generates comprehensive clinical data visualizations and saves them to disk.
"""

import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless file saving
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


# Set elegant visualization style
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 15,
    "figure.autolayout": True
})

OUTPUT_DIR = "visualizations"


def ensure_output_dir(directory=OUTPUT_DIR):
    os.makedirs(directory, exist_ok=True)
    return directory


def plot_target_distribution(df, output_dir=OUTPUT_DIR):
    """Visualizes target variable balance (Cardiovascular Disease presence vs absence)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    counts = df["cardio"].value_counts()
    labels = ["Healthy (No CVD)", "Cardiovascular Disease"]
    colors = ["#2ecc71", "#e74c3c"]
    
    # Donut chart
    axes[0].pie(
        counts, 
        labels=labels, 
        autopct="%1.1f%%", 
        startangle=90, 
        colors=colors,
        wedgeprops=dict(width=0.4, edgecolor='white', linewidth=2),
        textprops={'fontsize': 12, 'weight': 'bold'}
    )
    axes[0].set_title("Target Distribution Proportion (Cardio)", pad=15)

    # Bar chart
    bars = axes[1].bar(labels, counts.values, color=colors, width=0.5, edgecolor="black", linewidth=1.2)
    axes[1].set_title("Target Class Frequency", pad=15)
    axes[1].set_ylabel("Number of Patients")
    axes[1].grid(axis="y", linestyle="--", alpha=0.7)
    
    for bar in bars:
        yval = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2.0, yval + 500, f"{yval:,}", ha="center", va="bottom", weight="bold")

    plt.suptitle("Cardiovascular Disease (Target) Balance Analysis", fontsize=15, weight="bold")
    filepath = os.path.join(output_dir, "01_target_distribution.png")
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {filepath}")


def plot_age_distribution_and_risk(df, output_dir=OUTPUT_DIR):
    """Examines patient age distribution and CVD risk across age brackets."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    
    # Histogram / KDE of age in years
    df_age = df.copy()
    df_age["Diagnosis"] = df_age["cardio"].map({0: "Healthy (0)", 1: "Disease (1)"})
    sns.histplot(
        data=df_age, 
        x="age_years", 
        hue="Diagnosis", 
        bins=30, 
        kde=True, 
        palette={"Healthy (0)": "#2ecc71", "Disease (1)": "#e74c3c"}, 
        ax=axes[0],
        element="step",
        stat="density",
        common_norm=False
    )
    axes[0].set_title("Age Distribution by Cardiovascular Diagnosis")
    axes[0].set_xlabel("Age (Years)")
    axes[0].set_ylabel("Density")

    # Age group risk percentage
    df_temp = df.copy()
    bins = [30, 40, 45, 50, 55, 60, 65]
    labels = ["30-39", "40-44", "45-49", "50-54", "55-59", "60-65"]
    df_temp["age_group"] = pd.cut(df_temp["age_years"], bins=bins, labels=labels, right=False)
    
    risk_by_age = df_temp.groupby("age_group", observed=False)["cardio"].mean() * 100
    bars = axes[1].bar(risk_by_age.index.astype(str), risk_by_age.values, color="#e67e22", edgecolor="black", width=0.6)
    axes[1].set_title("CVD Prevalence Rate Across Age Groups")
    axes[1].set_xlabel("Age Group (Years)")
    axes[1].set_ylabel("CVD Prevalence (%)")
    axes[1].set_ylim(0, 100)
    axes[1].axhline(50, color="gray", linestyle="--", alpha=0.7, label="Baseline (50%)")
    axes[1].legend()

    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2.0, h + 2, f"{h:.1f}%", ha="center", va="bottom", weight="bold")

    plt.suptitle("Age Factor and Cardiovascular Disease Risk", fontsize=15, weight="bold")
    filepath = os.path.join(output_dir, "02_age_analysis.png")
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {filepath}")


def plot_blood_pressure_analysis(df, output_dir=OUTPUT_DIR):
    """Visualizes Systolic (ap_hi) and Diastolic (ap_lo) blood pressure distributions and violin plots."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    df_plot = df.copy()
    df_plot["Diagnosis"] = df_plot["cardio"].map({0: "Healthy (0)", 1: "Cardiovascular Disease (1)"})
    pal = {"Healthy (0)": "#2ecc71", "Cardiovascular Disease (1)": "#e74c3c"}

    # Violin plot for Systolic BP
    sns.violinplot(
        data=df_plot, 
        x="Diagnosis", 
        y="ap_hi", 
        hue="Diagnosis",
        legend=False,
        ax=axes[0], 
        palette=pal,
        inner="quartile"
    )
    axes[0].set_title("Systolic Blood Pressure (ap_hi) vs Disease")
    axes[0].set_xlabel("Clinical Diagnosis")
    axes[0].set_ylabel("Systolic BP (mmHg)")
    axes[0].set_ylim(80, 200)

    # Violin plot for Diastolic BP
    sns.violinplot(
        data=df_plot, 
        x="Diagnosis", 
        y="ap_lo", 
        hue="Diagnosis",
        legend=False,
        ax=axes[1], 
        palette=pal,
        inner="quartile"
    )
    axes[1].set_title("Diastolic Blood Pressure (ap_lo) vs Disease")
    axes[1].set_xlabel("Clinical Diagnosis")
    axes[1].set_ylabel("Diastolic BP (mmHg)")
    axes[1].set_ylim(50, 130)

    plt.suptitle("Blood Pressure Profile (Systolic & Diastolic) Impact", fontsize=15, weight="bold")
    filepath = os.path.join(output_dir, "03_blood_pressure_analysis.png")
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {filepath}")


def plot_cholesterol_and_glucose_impact(df, output_dir=OUTPUT_DIR):
    """Examines clinical biomarkers: Cholesterol and Glucose levels."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    chol_map = {1: "1: Normal", 2: "2: Above Normal", 3: "3: Well Above"}
    gluc_map = {1: "1: Normal", 2: "2: Above Normal", 3: "3: Well Above"}
    
    df_temp = df.copy()
    df_temp["cholesterol_lbl"] = df_temp["cholesterol"].map(chol_map)
    df_temp["gluc_lbl"] = df_temp["gluc"].map(gluc_map)

    # Cholesterol vs CVD
    chol_rates = df_temp.groupby("cholesterol_lbl", observed=False)["cardio"].mean() * 100
    bars1 = axes[0].bar(chol_rates.index, chol_rates.values, color=["#3498db", "#f39c12", "#e74c3c"], width=0.55, edgecolor="black")
    axes[0].set_title("Cardiovascular Disease Rate by Cholesterol Level")
    axes[0].set_ylabel("CVD Prevalence (%)")
    axes[0].set_ylim(0, 100)
    for bar in bars1:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2.0, h + 2, f"{h:.1f}%", ha="center", va="bottom", weight="bold")

    # Glucose vs CVD
    gluc_rates = df_temp.groupby("gluc_lbl", observed=False)["cardio"].mean() * 100
    bars2 = axes[1].bar(gluc_rates.index, gluc_rates.values, color=["#1abc9c", "#f39c12", "#c0392b"], width=0.55, edgecolor="black")
    axes[1].set_title("Cardiovascular Disease Rate by Glucose Level")
    axes[1].set_ylabel("CVD Prevalence (%)")
    axes[1].set_ylim(0, 100)
    for bar in bars2:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width()/2.0, h + 2, f"{h:.1f}%", ha="center", va="bottom", weight="bold")

    plt.suptitle("Clinical Biomarkers: Cholesterol and Glucose Disease Correlation", fontsize=15, weight="bold")
    filepath = os.path.join(output_dir, "04_cholesterol_glucose_impact.png")
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {filepath}")


def plot_lifestyle_factors(df, output_dir=OUTPUT_DIR):
    """Analyzes behavioral lifestyle factors: Smoking, Alcohol, Physical Activity."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Smoking
    smoke_risk = df.groupby("smoke")["cardio"].mean() * 100
    axes[0].bar(["Non-Smoker", "Smoker"], smoke_risk.values, color=["#27ae60", "#e74c3c"], width=0.5, edgecolor="black")
    axes[0].set_title("Smoking Status vs CVD")
    axes[0].set_ylabel("CVD Rate (%)")
    axes[0].set_ylim(0, 100)
    for i, v in enumerate(smoke_risk.values):
        axes[0].text(i, v + 2, f"{v:.1f}%", ha="center", weight="bold")

    # Alcohol
    alco_risk = df.groupby("alco")["cardio"].mean() * 100
    axes[1].bar(["No Alcohol", "Consumes Alcohol"], alco_risk.values, color=["#2980b9", "#d35400"], width=0.5, edgecolor="black")
    axes[1].set_title("Alcohol Intake vs CVD")
    axes[1].set_ylabel("CVD Rate (%)")
    axes[1].set_ylim(0, 100)
    for i, v in enumerate(alco_risk.values):
        axes[1].text(i, v + 2, f"{v:.1f}%", ha="center", weight="bold")

    # Physical Activity
    active_risk = df.groupby("active")["cardio"].mean() * 100
    axes[2].bar(["Inactive", "Physically Active"], active_risk.values, color=["#e74c3c", "#2ecc71"], width=0.5, edgecolor="black")
    axes[2].set_title("Physical Activity vs CVD")
    axes[2].set_ylabel("CVD Rate (%)")
    axes[2].set_ylim(0, 100)
    for i, v in enumerate(active_risk.values):
        axes[2].text(i, v + 2, f"{v:.1f}%", ha="center", weight="bold")

    plt.suptitle("Lifestyle Risk Factors: Smoking, Alcohol Consumption, and Physical Activity", fontsize=15, weight="bold")
    filepath = os.path.join(output_dir, "05_lifestyle_factors.png")
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {filepath}")


def plot_bmi_and_body_composition(df, output_dir=OUTPUT_DIR):
    """Examines BMI distribution and CVD prevalence across WHO BMI classifications."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # BMI Distribution
    sns.kdeplot(data=df[df["cardio"] == 0]["bmi"], label="Healthy (0)", color="#2ecc71", fill=True, alpha=0.3, ax=axes[0])
    sns.kdeplot(data=df[df["cardio"] == 1]["bmi"], label="Cardio Disease (1)", color="#e74c3c", fill=True, alpha=0.3, ax=axes[0])
    axes[0].set_title("Body Mass Index (BMI) Density Distribution")
    axes[0].set_xlabel("BMI (kg/m²)")
    axes[0].set_xlim(15, 50)
    axes[0].axvline(25, color="orange", linestyle="--", label="Overweight Threshold (25)")
    axes[0].axvline(30, color="red", linestyle="--", label="Obese Threshold (30)")
    axes[0].legend()

    # BMI Category CVD rate
    cat_names = {0: "Underweight\n(<18.5)", 1: "Normal\n(18.5-24.9)", 2: "Overweight\n(25-29.9)", 3: "Obese\n(≥30)"}
    df_temp = df.copy()
    df_temp["bmi_lbl"] = df_temp["bmi_category"].map(cat_names)
    order = [cat_names[0], cat_names[1], cat_names[2], cat_names[3]]
    bmi_risk = df_temp.groupby("bmi_lbl", observed=False)["cardio"].mean().reindex(order) * 100

    bars = axes[1].bar(bmi_risk.index, bmi_risk.values, color=["#3498db", "#2ecc71", "#f39c12", "#e74c3c"], width=0.6, edgecolor="black")
    axes[1].set_title("CVD Rate Across WHO BMI Categories")
    axes[1].set_ylabel("CVD Prevalence (%)")
    axes[1].set_ylim(0, 100)
    for bar in bars:
        h = bar.get_height()
        if not np.isnan(h):
            axes[1].text(bar.get_x() + bar.get_width()/2.0, h + 2, f"{h:.1f}%", ha="center", va="bottom", weight="bold")

    plt.suptitle("Body Mass Index (BMI) & Obesity Relationship with Heart Disease", fontsize=15, weight="bold")
    filepath = os.path.join(output_dir, "06_bmi_analysis.png")
    plt.savefig(filepath, dpi=300)
    plt.close()
    print(f"[EDA] Saved: {filepath}")


def plot_correlation_matrix(df, output_dir=OUTPUT_DIR):
    """Generates the full Pearson correlation matrix heatmap required by the project specifications."""
    # Select key numerical and clinical features
    corr_cols = [
        "age_years", "gender", "height", "weight", "bmi", 
        "ap_hi", "ap_lo", "pulse_pressure", "map", 
        "cholesterol", "gluc", "smoke", "alco", "active", "cardio"
    ]
    corr_matrix = df[corr_cols].corr()

    fig, ax = plt.subplots(figsize=(13, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(
        corr_matrix, 
        mask=mask, 
        cmap=cmap, 
        vmax=0.8, 
        vmin=-0.8, 
        center=0,
        square=True, 
        linewidths=.8, 
        cbar_kws={"shrink": .8, "label": "Pearson Correlation Coefficient"},
        annot=True, 
        fmt=".2f",
        ax=ax,
        annot_kws={"size": 9, "weight": "semibold"}
    )
    
    ax.set_title("Comprehensive Feature Correlation Matrix Heatmap", fontsize=16, weight="bold", pad=20)
    filepath = os.path.join(output_dir, "07_correlation_matrix.png")
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[EDA] Saved: {filepath}")

    # Top correlations with target variable 'cardio'
    cardio_corr = corr_matrix["cardio"].drop("cardio").sort_values(ascending=False)
    print("\n[EDA] Feature Correlation with Target ('cardio'):")
    print(cardio_corr.to_string())
    return cardio_corr


def generate_all_visualizations(df, output_dir=OUTPUT_DIR):
    """Executes all EDA plotting functions and saves all charts."""
    ensure_output_dir(output_dir)
    print(f"[EDA] Generating full exploratory visualization suite into '{output_dir}/'...")
    plot_target_distribution(df, output_dir)
    plot_age_distribution_and_risk(df, output_dir)
    plot_blood_pressure_analysis(df, output_dir)
    plot_cholesterol_and_glucose_impact(df, output_dir)
    plot_lifestyle_factors(df, output_dir)
    plot_bmi_and_body_composition(df, output_dir)
    top_corr = plot_correlation_matrix(df, output_dir)
    print("[EDA] All visualizations created successfully!")
    return top_corr


if __name__ == "__main__":
    from data_preprocessing import load_raw_data, preprocess_data
    raw = load_raw_data()
    clean = preprocess_data(raw)
    generate_all_visualizations(clean)
