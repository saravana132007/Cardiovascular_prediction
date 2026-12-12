# CardioVision AI - Cardiovascular Disease Prediction & Clinical Decision Support

An enterprise-grade, portfolio-quality Health Analytics web application and machine learning pipeline for cardiovascular disease risk stratification. Built using **Python**, **Scikit-Learn**, **Streamlit**, and **Plotly** on a derivation cohort of **70,000 patient examinations**.

---

## Key Application Modules

### 1. Individual Risk Assessment
- **Semicircular Risk Gauge**: Real-time Plotly indicator with the 4 standardized clinical risk zones (*Low*, *Moderate*, *Elevated*, *Critical*).
- **Interactive Visual Scales**:
  - **AHA Blood Pressure Spectrum**: Dynamic categorization into Normal, Elevated, Stage 1, and Stage 2 Hypertension.
  - **WHO Body Mass Index (BMI) Spectrum**: Live visual indicator across Underweight, Normal, Overweight, and Obese ranges.
- **Explainable AI (XAI) "Why This Result?"**:
  - Horizontal bar chart attributing risk to individual clinical factors using **SHAP TreeExplainer** (with graceful fallback to normalized median deviations).
- **Interactive What-If Intervention Simulator**:
  - Live sliders to simulate the impact of lifestyle modifications (smoking cessation, weight loss, blood pressure control, aerobic exercise) showing before/after risk delta.
- **"Compare With People Like You"**:
  - Benchmarks the patient's vitals against the statistical average of peers in the derivation cohort matching their specific age band and biological sex.
- **Downloadable Clinical PDF Report**:
  - Standardized 1-page clinical summary generated with `fpdf2` containing patient vitals, risk tier, flagged indicators, customized lifestyle recommendations, and medical disclaimers.
- **Session Assessment History**:
  - In-memory history table of all evaluations performed during the active session with CSV export.

### 2. Cohort Batch Screening
- Upload CSV cohorts with automatic delimiter detection (comma or semicolon).
- Rigorous data validation checking for missing columns, data types, and physiological bounds ($ap\_hi > ap\_lo$).
- Downloadable sample batch CSV template (`cardio_batch_sample_template.csv`).
- Cohort risk distribution breakdown (interactive Plotly donut and histogram).
- Export complete screening results with risk tiers to CSV.

### 3. Interactive Population Data Explorer
- Dynamic Plotly charts with multi-variable cohort filters (Age range, Biological Sex, Smoking habit, Physical activity).
- Interactive Pearson correlation heatmap with hover telemetry.
- Systolic and Diastolic blood pressure box/violin comparisons between healthy and diseased individuals.
- Risk prevalence curves across age brackets, WHO BMI categories, and clinical cholesterol tiers.
- High-resolution (300 DPI) publication PNG archive viewer.

### 4. Model Benchmarking & Decision Threshold Tuning
- Cross-algorithm performance comparison table:
  - **Random Forest (RF)**: **73.31% Accuracy** | **0.7992 ROC-AUC**
  - **K-Nearest Neighbor (KNN)**: 72.92% Accuracy | 0.7879 ROC-AUC
  - **Decision Trees (DT)**: 72.90% Accuracy | 0.7922 ROC-AUC
  - **Logistic Regression (LR)**: 72.68% Accuracy | 0.7912 ROC-AUC
  - **Support Vector Machines (SVM)**: 72.61% Accuracy | 0.7910 ROC-AUC
- Interactive diagnostic ROC-AUC curves for all 5 models.
- **Clinical Decision Threshold Slider** (0.10 to 0.90): Live Precision vs. Recall vs. F1-score trade-off simulation with clinical commentary explaining why high screening sensitivity (recall) is prioritized to prevent false negatives.

### 5. Clinical Knowledge Base
- Reference standards for American Heart Association (AHA/ACC 2017) blood pressure categories.
- World Health Organization (WHO) Body Mass Index classifications.
- Lipid panel and fasting blood glucose risk tiers.
- Evidence-based prevention protocols (DASH dietary sodium guidelines, aerobic activity quotas, and smoking cessation recovery timeline).

### 6. Methodology & Responsible AI
- Full derivation cohort specifications (70,000 records).
- Preprocessing methodology and feature engineering derivations.
- Transparent reporting of the ~73.3% accuracy threshold and clinical limitations.
- Zero-persistence privacy guarantee (all processing occurs in-memory).

---

## Architecture & Codebase Structure

```
Cardiovascular prediction project/
│
├── app.py                         # Streamlit application entrypoint & sidebar router
├── main.py                        # Pipeline runner (EDA, training, validation, export)
├── requirements.txt               # Dependencies
├── .gitignore                     # Git exclusions (.venv, caches, etc.)
│
├── .streamlit/
│   └── config.toml                # Streamlit clinical design theme & typography
│
├── src/                           # Core analytical modules
│   ├── data_preprocessing.py      # Cleaning, physiological filters, and feature engineering
│   ├── eda_visualization.py       # High-resolution seaborn/matplotlib plots
│   ├── model_training.py          # 5-algorithm cross-validation & ROC serialization
│   └── predict.py                 # CardiovascularPredictor singleton with SHAP & fallbacks
│
├── ui/                            # Clean presentation layer
│   ├── styles.py                  # Design system, CSS variables, and vector SVG styling
│   ├── components.py              # Plotly gauge, visual scales, SVG hero header, disclaimers
│   └── pages/                     # Modular multi-page application views
│       ├── predictor.py           # Individual assessment & What-If simulator
│       ├── batch.py               # Cohort CSV screening & triage
│       ├── explore.py             # Interactive population Plotly explorer
│       ├── model.py               # Benchmarking, ROC curves & threshold calibration
│       ├── learn.py               # AHA/WHO clinical standards & DASH guidelines
│       └── about.py               # Dataset methodology & limitations
│
├── utils/                         # Operational helper utilities
│   ├── helpers.py                 # Presets, CSV template generator, schema validation
│   └── report_generator.py        # 1-page clinical PDF report generator (fpdf2)
│
├── data/                          # Data store
│   └── sample.parquet             # Anonymized 5,000-row sample for fast data exploration
│
├── models/                        # Serialized artifacts
│   ├── best_cardio_model.joblib   # Trained Random Forest classifier
│   ├── scaler.joblib              # Fitted StandardScaler
│   ├── model_metadata.json        # Training hyperparameters & metrics
│   ├── model_comparison.csv       # 5-model benchmark metrics table
│   ├── roc_data.json              # Precomputed ROC coordinates for all models
│   └── dataset_summary.json       # Population cohort averages for benchmarking
│
├── tests/                         # Automated test suite
│   └── test_predictor.py          # Pytest validation for predictor & batch schema
│
└── visualizations/                # Generated 300 DPI publication plots (01-11)
```

---

## Installation & Local Execution

### 1. Prerequisites
- Python 3.10 - 3.14
- Git

### 2. Clone Repository & Setup Virtual Environment
```bash
# Clone repository
git clone https://github.com/yourusername/cardiovascular-prediction.git
cd cardiovascular-prediction

# Create isolated virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# Upgrade pip and install dependencies
pip install -r requirements.txt
```

### 3. Run Pipeline (Optional if artifacts exist)
```bash
python main.py
```

### 4. Launch the Web Application
```bash
streamlit run app.py
```
Open your web browser at `http://localhost:8501`.

---

## Automated Test Verification

Run the test suite with `pytest`:
```bash
pytest tests/ -v
```

All 7 core test cases will execute:
1. Model loading and pipeline initialization.
2. Input preprocessing and 14-feature schema alignment.
3. Prediction output format and dictionary schema.
4. Risk tier calibration and probability bounds ($0.0 \le P \le 1.0$).
5. Hemodynamic consistency ($ap\_hi > ap\_lo$).
6. Factor contribution attribution (SHAP TreeExplainer or heuristic fallback).
7. Batch CSV uploader validation and range checking.

---

## Deployment to Streamlit Community Cloud

1. Initialize git and commit:
   ```bash
   git init
   git add .
   git commit -m "feat: complete modern CardioVision AI analytics platform"
   ```
2. Push to GitHub:
   ```bash
   git branch -M main
   git remote add origin https://github.com/<your-username>/cardiovascular-risk-ai.git
   git push -u origin main
   ```
3. Log in to [Streamlit Community Cloud](https://share.streamlit.io).
4. Click **New app**, select your repository and set `app.py` as the main file path.
5. Deploy!

---

## Academic & Clinical Disclaimer

This application is developed strictly for research, educational, and computational screening demonstration purposes. It does not provide medical diagnoses and cannot substitute for individualized physician evaluation, diagnostic laboratory tests, or urgent cardiac intervention.
