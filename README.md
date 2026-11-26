HEAD
# Adult-Census-Income
This project builds a machine learning classification model to predict whether an individual's annual income exceeds $50,000 based on census data (1994). The goal was not just to maximize predictive performance, but to build a fully auditable, reproducible, and ethically conscious data science pipeline.

# Adult Census Income Prediction

## 📌 Project Overview

This project builds a machine learning classification model to predict whether an individual's annual income exceeds $50,000 based on census data (1994). The goal was not just to maximize predictive performance, but to build a fully auditable, reproducible, and ethically conscious data science pipeline.

**TL;DR:** RandomForest (F1 0.72, PR-AUC 0.81, ROC-AUC 0.92) outperformed the Logistic Regression baseline (+4% F1). Missingness (MNAR) was handled as an explicit category; `race` was ethically excluded; threshold was tuned out-of-fold to prevent leakage. The production-ready pipeline is saved as a `.joblib` file.

## 📊 Problem Definition
- **Business Context:** Income prediction is central to credit risk assessment, marketing segmentation, and public policy targeting.
- **Problem Type:** Supervised binary classification.
- **Target Variable:** `income` (`<=50K` or `>50K`). The positive class (`>50K`) represents ~24% of the data.
- **Predictors:** 14 attributes (6 numeric, 8 categorical) including age, education, occupation, marital status, and capital gains/losses.
- **Success Metrics:** F1-Score and PR-AUC (due to class imbalance). Accuracy is not used because a dummy model predicting `<=50K` would achieve 76% accuracy but be useless for the business.
- **Ethical Constraints:** `race` was excluded (LGPD compliance, risk of algorithmic discrimination). `sex` was kept (predictive in this dataset) but flagged as a sensitive attribute requiring fairness audits in production.

## 🛠️ Methodology & Key Decisions

### Data Cleaning & Missing Values
- **Missing Markers:** The original dataset encodes missing values as `?`. These were replaced with the explicit category `'Unknown'` rather than dropped.
- **Rationale (MNAR):** The missingness is **MNAR** (Missing Not At Random). For example, `workclass = 'Unknown'` has a `>50K` rate of 10.4% (lift 0.43), well below the 24.1% average. Dropping these rows would have removed predictive signal, not noise.

### Feature Engineering & Ablation
- **`race` (Excluded):** Removed due to LGPD (sensitive data) and the ethical risk of algorithmic discrimination. Performance does not justify the ethical cost.
- **`fnlwgt` (Dropped):** It is a sampling weight, not an individual characteristic.
- **`education_num` (Ordinal):** 16 discrete levels, monotonically increasing with income (lift 0.24 → 3.06). Treated as numeric.
- **`relationship` (Dropped):** Redundant with `marital_status` (98% of `Married-civ-spouse` are `Husband`/`Wife`).
- **Capital Features (V3):** `capital_gain` and `capital_loss` are mutually exclusive (intersection = 0). An ablation study tested four representations; V3 (`has_capital` + `capital_gain_log` + `capital_loss_log`) maintained performance with fewer features and less multicollinearity.
- **`native_country` (Grouped):** Reduced from 42 categories to `US`, `Mexico`, `Other`, and `Unknown`. Only `Mexico` showed discriminative power (lift 0.21).

## 🏆 Results (Test Set)

The official model is a **RandomForestClassifier** (200 trees, `min_samples_leaf=5`, `class_weight='balanced'`).

| Metric | Logistic Regression (Baseline) | Random Forest (Official) |
| :--- | :--- | :--- |
| **F1-Score** | 0.6825 | **0.7199** |
| **PR-AUC** | 0.7631 | **0.8103** |
| **ROC-AUC** | 0.9042 | **0.9207** |
| Precision | 0.5775 | **0.6731** |
| Recall | **0.8342** | 0.7736 |
| Threshold | 0.50 | 0.58 |

**Key Takeaway:** The Random Forest outperformed the linear baseline in F1 (+0.03) and PR-AUC (+0.05), indicating that non-linear interactions (e.g., the inverted-U shape of `age` vs. income) are relevant. The threshold was optimized on out-of-fold train predictions (0.58) and applied blindly to the untouched test set.

## 🧠 Model Card

- **Model:** RandomForestClassifier (`n_estimators=200`, `min_samples_leaf=5`, `class_weight='balanced'`)
- **Artifact:** `Models/adult_income_rf_pipeline.joblib`
- **Preprocessing:** Included in the pipeline (OneHotEncoder, log-transformed capital features, no scaling for RF).
- **Test Metrics:** F1 = 0.72 | PR-AUC = 0.81 | ROC-AUC = 0.92
- **Optimal Threshold:** 0.58 (chosen via out-of-fold predictions on the training set).
- **Limitations:**
  - Data is from 1994; patterns may not reflect the current job market.
  - `sex` is a sensitive attribute retained for predictive power; production use would require a fairness audit.
  - The model is predictive, not causal. "Being female" correlates with lower income in this dataset; it does not imply causation.
- **Usage:**
  ```python
  import joblib
  model = joblib.load('Models/adult_income_rf_pipeline.joblib')
  prediction = model.predict(df_new)

## 📓 Notebooks

| Notebook | Description | Content |
| --- | --- | --- |
| `01_EDA.ipynb` | Exploratory data analysis | Missing values (MNAR), bivariate analysis with lift, ethical decisions (`race`, `sex`), capital feature engineering |
| `02_modeling.ipynb` | Modeling and evaluation | Pipelines (Random Forest), capital ablation study, threshold tuning, final comparison, model saving |

**How to reproduce:**
```bash
git clone <repo>
cd <repo>
pip install -r requirements.txt
jupyter notebook
```

## 📁 Repository Structure

```
├── data/
│   └── Adult_Census_Income.csv
│   └── Adult_Census_Income_Clean.csv
│   └── Adult_Census_Income_PreGrouping.csv
├── Models/
│   └── adult_income_rf_pipeline.joblib
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 02_modeling.ipynb
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

```
import joblib
import pandas as pd

# Load the saved pipeline
model = joblib.load('Models/adult_income_rf_pipeline.joblib')

# Example: a new individual (same columns as training data)
new_data = pd.DataFrame([{
    'age': 35, 'workclass': 'Private', 'education_num': 10,
    'marital_status': 'Married-civ-spouse', 'occupation': 'Exec-managerial',
    'sex': 'Male', 'capital_gain': 0, 'capital_loss': 0,
    'hours_per_week': 40, 'native_country': 'US',
    # ... (include all required columns)
}])

prediction = model.predict(new_data)
print(f"Predicted income: {'>50K' if prediction[0] == 1 else '<=50K'}")
```

## ⚠️ Limitations & Possible Next Steps
- Small Dataset (for some subgroups): Categories like Never-worked (n=7) and Without-pay (n=14) are retained as residual categories but have negligible impact.

- Threshold Tuning: The optimal threshold (0.58) was chosen via cross-validation on the training set. In production, the threshold should be aligned with the business cost of false positives vs. false negatives.

- Fairness: sex is retained with a note. A production system would require evaluating demographic parity and equalized odds, and potentially mitigating bias.

- Next Steps: Explore Gradient Boosting (XGBoost/LightGBM) with proper regularization; implement SHAP for model explainability; deploy the pipeline via Streamlit for interactive predictions.
 d50e2aa (feat: initial commit - adult income prediction pipeline)
