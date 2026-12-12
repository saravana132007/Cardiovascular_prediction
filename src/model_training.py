"""
Cardiovascular Disease Prediction - Model Training & Evaluation Module
Trains, evaluates, and benchmarks 5 Machine Learning algorithms:
1. Support Vector Machines (SVM)
2. K-Nearest Neighbor (KNN)
3. Decision Trees (DT)
4. Logistic Regression (LR)
5. Random Forest (RF)
Selects and exports the best model for clinical production.
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

OUTPUT_DIR = "visualizations"
MODEL_DIR = "models"


def ensure_dirs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)


def prepare_features_and_target(df):
    """
    Selects clinical and engineered predictor features and target.
    """
    feature_cols = [
        "age_years", "gender", "height", "weight", "ap_hi", "ap_lo",
        "cholesterol", "gluc", "smoke", "alco", "active", "bmi", "pulse_pressure", "map"
    ]
    # Filter features that exist in df
    available_features = [f for f in feature_cols if f in df.columns]
    X = df[available_features].copy()
    y = df["cardio"].copy()
    return X, y, available_features


def split_and_scale_data(X, y, test_size=0.2, random_state=42):
    """
    Strict Featurization Ordering:
    Splits dataset into Train and Test BEFORE fitting the scaler
    to prevent data leakage.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)

    print(f"[DATA SPLIT] Training samples: {X_train.shape[0]:,}, Testing samples: {X_test.shape[0]:,}")
    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler


def initialize_candidate_models():
    """
    Configures the 5 required Machine Learning models with robust parameters.
    """
    models = {
        "Logistic Regression (LR)": {
            "model": LogisticRegression(max_iter=1000, C=1.0, random_state=42),
            "use_scaled": True
        },
        "Decision Trees (DT)": {
            "model": DecisionTreeClassifier(max_depth=8, min_samples_split=25, min_samples_leaf=10, random_state=42),
            "use_scaled": False
        },
        "Random Forest (RF)": {
            "model": RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_split=20, random_state=42, n_jobs=-1),
            "use_scaled": False
        },
        "K-Nearest Neighbor (KNN)": {
            "model": KNeighborsClassifier(n_neighbors=25, weights="uniform", n_jobs=-1),
            "use_scaled": True
        },
        "Support Vector Machines (SVM)": {
            # Calibrated LinearSVC provides linear SVM hyperplane with probability calibration
            "model": CalibratedClassifierCV(LinearSVC(max_iter=2500, random_state=42, dual=False)),
            "use_scaled": True
        }
    }
    return models


def train_and_evaluate_all_models(models, X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test):
    """
    Trains each of the 5 models, measures inference & training time,
    computes evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC),
    and records predictions.
    """
    results = []
    trained_estimators = {}
    test_predictions = {}
    test_probabilities = {}

    print("\n" + "="*80)
    print("           TRAINING & BENCHMARKING MACHINE LEARNING MODELS")
    print("="*80)

    for name, config in models.items():
        print(f"\n--> Training: {name}...")
        clf = config["model"]
        use_scaled = config["use_scaled"]

        X_tr = X_train_scaled if use_scaled else X_train
        X_te = X_test_scaled if use_scaled else X_test

        start_time = time.time()
        clf.fit(X_tr, y_train)
        train_time = time.time() - start_time

        # Predictions
        y_pred = clf.predict(X_te)
        test_predictions[name] = y_pred

        # Probabilities for ROC
        if hasattr(clf, "predict_proba"):
            y_prob = clf.predict_proba(X_te)[:, 1]
        elif hasattr(clf, "decision_function"):
            y_prob = clf.decision_function(X_te)
        else:
            y_prob = y_pred
        test_probabilities[name] = y_prob

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        trained_estimators[name] = clf

        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "ROC-AUC": auc,
            "Training Time (s)": round(train_time, 2)
        })

        print(f"    Accuracy : {acc*100:.2f}% | F1-Score: {f1*100:.2f}% | ROC-AUC: {auc:.4f} | Time: {train_time:.2f}s")

    comparison_df = pd.DataFrame(results).sort_values(by="Accuracy", ascending=False).reset_index(drop=True)
    return comparison_df, trained_estimators, test_predictions, test_probabilities


def plot_model_comparison(comparison_df, output_dir=OUTPUT_DIR):
    """
    Generates a visual comparison bar chart across all evaluated models.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Accuracy Comparison
    df_sorted = comparison_df.sort_values(by="Accuracy", ascending=True)
    colors = ["#3498db" if i < len(df_sorted)-1 else "#2ecc71" for i in range(len(df_sorted))]
    bars = axes[0].barh(df_sorted["Model"], df_sorted["Accuracy"] * 100, color=colors, edgecolor="black", height=0.55)
    axes[0].set_xlim(60, 80)
    axes[0].set_xlabel("Accuracy (%)")
    axes[0].set_title("Machine Learning Models Accuracy Comparison", weight="bold")
    axes[0].grid(axis="x", linestyle="--", alpha=0.7)

    for bar in bars:
        w = bar.get_width()
        axes[0].text(w + 0.3, bar.get_y() + bar.get_height()/2.0, f"{w:.2f}%", va="center", weight="bold")

    # Multi-metric Comparison (F1, Precision, Recall, ROC-AUC)
    metrics_melt = comparison_df.melt(
        id_vars=["Model"], 
        value_vars=["Accuracy", "F1-Score", "Precision", "Recall", "ROC-AUC"], 
        var_name="Metric", 
        value_name="Score"
    )
    sns.barplot(data=metrics_melt, x="Score", y="Model", hue="Metric", ax=axes[1], palette="tab10")
    axes[1].set_xlim(0.60, 0.85)
    axes[1].set_xlabel("Metric Score")
    axes[1].set_ylabel("")
    axes[1].set_title("Comprehensive Multi-Metric Comparison", weight="bold")
    axes[1].legend(loc="lower right")

    plt.suptitle("Comparative Evaluation of Various Machine Learning Techniques", fontsize=15, weight="bold")
    filepath = os.path.join(output_dir, "08_model_accuracy_comparison.png")
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[MODEL] Saved comparison plot: {filepath}")


def plot_roc_curves(test_probabilities, y_test, output_dir=OUTPUT_DIR):
    """
    Plots overlaid ROC curves for all 5 machine learning models.
    """
    plt.figure(figsize=(9, 7))
    palette = sns.color_palette("Set2", n_colors=len(test_probabilities))

    for idx, (name, y_prob) in enumerate(test_probabilities.items()):
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})", linewidth=2.2, color=palette[idx])

    plt.plot([0, 1], [0, 1], "k--", label="Random Chance (AUC = 0.5000)", alpha=0.7)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=12)
    plt.title("Receiver Operating Characteristic (ROC) Curves Comparison", fontsize=14, weight="bold")
    plt.legend(loc="lower right", frameon=True, fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)

    filepath = os.path.join(output_dir, "09_roc_curves_comparison.png")
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[MODEL] Saved ROC curves: {filepath}")


def plot_confusion_matrix_and_report(best_name, best_clf, X_test_eval, y_test, output_dir=OUTPUT_DIR):
    """
    Plots the confusion matrix and prints classification report for the best model.
    """
    y_pred = best_clf.predict(X_test_eval)
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt="d", 
        cmap="Blues", 
        cbar=False,
        xticklabels=["Healthy (0)", "Disease (1)"],
        yticklabels=["Healthy (0)", "Disease (1)"],
        annot_kws={"size": 14, "weight": "bold"}
    )
    plt.title(f"Confusion Matrix - Best Model ({best_name})", fontsize=13, weight="bold")
    plt.xlabel("Predicted Clinical Diagnosis", fontsize=11)
    plt.ylabel("Actual Diagnosis", fontsize=11)

    filepath = os.path.join(output_dir, "10_best_model_confusion_matrix.png")
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[MODEL] Saved confusion matrix: {filepath}")

    print("\n[EVALUATION] Detailed Classification Report for Best Model:")
    print(classification_report(y_test, y_pred, target_names=["Healthy (0)", "Cardiovascular Disease (1)"]))


def plot_feature_importance(best_clf, feature_names, best_name, output_dir=OUTPUT_DIR):
    """
    Plots feature importance rankings for tree-based models or coefficients for linear models.
    """
    if hasattr(best_clf, "feature_importances_"):
        importances = best_clf.feature_importances_
        title = f"Feature Importance Ranking ({best_name})"
        xlabel = "Gini Relative Importance"
    elif hasattr(best_clf, "coef_"):
        importances = np.abs(best_clf.coef_[0])
        title = f"Feature Absolute Coefficient Weights ({best_name})"
        xlabel = "Absolute Coefficient Magnitude"
    else:
        return

    feat_df = pd.DataFrame({"Feature": feature_names, "Importance": importances})
    feat_df = feat_df.sort_values(by="Importance", ascending=True)

    plt.figure(figsize=(10, 6))
    bars = plt.barh(feat_df["Feature"], feat_df["Importance"], color="#16a085", edgecolor="black", height=0.6)
    plt.xlabel(xlabel, fontsize=12)
    plt.title(title, fontsize=14, weight="bold")
    plt.grid(axis="x", linestyle="--", alpha=0.7)

    for bar in bars:
        w = bar.get_width()
        plt.text(w + 0.002, bar.get_y() + bar.get_height()/2.0, f"{w:.4f}", va="center", fontsize=9, weight="bold")

    filepath = os.path.join(output_dir, "11_feature_importance.png")
    plt.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[MODEL] Saved feature importance plot: {filepath}")


def save_best_model_and_artifacts(best_name, best_clf, scaler, feature_names, model_dir=MODEL_DIR):
    """
    Exports the trained best model, scaler, and metadata for production deployment.
    """
    ensure_dirs()
    model_path = os.path.join(model_dir, "best_cardio_model.joblib")
    scaler_path = os.path.join(model_dir, "scaler.joblib")
    meta_path = os.path.join(model_dir, "model_metadata.json")

    joblib.dump(best_clf, model_path)
    joblib.dump(scaler, scaler_path)

    metadata = {
        "model_name": best_name,
        "feature_names": feature_names,
        "target": "cardio",
        "export_timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=4)

    print(f"\n[EXPORT] Best model saved to: {model_path}")
    print(f"[EXPORT] Feature scaler saved to: {scaler_path}")
    print(f"[EXPORT] Metadata saved to: {meta_path}")


def run_full_training_pipeline(df):
    """
    Orchestrates end-to-end model training, evaluation, comparison, and persistence.
    """
    ensure_dirs()
    X, y, feature_names = prepare_features_and_target(df)
    X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, scaler = split_and_scale_data(X, y)

    candidate_models = initialize_candidate_models()
    comparison_df, estimators, test_preds, test_probs = train_and_evaluate_all_models(
        candidate_models, X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test
    )

    # Save comparison table
    comp_csv = os.path.join(MODEL_DIR, "model_comparison.csv")
    comparison_df.to_csv(comp_csv, index=False)
    print(f"\n[MODEL] Model comparison saved to: {comp_csv}")
    print("\n" + "="*80)
    print("                     MODEL PERFORMANCE COMPARISON")
    print("="*80)
    print(comparison_df.to_string(index=False))

    # Plots
    plot_model_comparison(comparison_df)
    plot_roc_curves(test_probs, y_test)

    # Best Model Selection
    best_model_row = comparison_df.iloc[0]
    best_name = best_model_row["Model"]
    best_clf = estimators[best_name]
    use_scaled = candidate_models[best_name]["use_scaled"]
    X_test_eval = X_test_scaled if use_scaled else X_test

    print(f"\n[SELECTION] Best performing technique: '{best_name}' with {best_model_row['Accuracy']*100:.2f}% Accuracy!")

    plot_confusion_matrix_and_report(best_name, best_clf, X_test_eval, y_test)
    plot_feature_importance(best_clf, feature_names, best_name)
    save_best_model_and_artifacts(best_name, best_clf, scaler, feature_names)

    return comparison_df, best_name, best_clf, scaler, feature_names


if __name__ == "__main__":
    from data_preprocessing import load_raw_data, preprocess_data
    raw = load_raw_data()
    clean = preprocess_data(raw)
    run_full_training_pipeline(clean)
