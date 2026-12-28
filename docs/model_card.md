# Model Card: E-Commerce Purchase-Intent Classifier

## 1. Model Details
- **Model Type:** `XGBClassifier` inside a scikit-learn `Pipeline` (`BehaviouralFeatureEngineer` -> `ColumnTransformer` -> `XGBClassifier`)
- **Artifact:** `models/best_pipeline.joblib` (registered in MLflow Model Registry as `purchase-intent-classifier` v1)
- **Operating Threshold:** `0.35` (selected via expected business-value optimization using `conversion_value = $100.00` and `intervention_cost = $8.00`)
- **Random Seed:** `42`

## 2. Intended Use & Out-of-Scope Uses
- **Intended Use:** Real-time and batch scoring of anonymised e-commerce browsing sessions to help growth/CRO teams target conversion interventions (e.g., discount nudges, free-shipping banners, remarketing) where expected net value is positive.
- **Out-of-Scope Uses:**
  - Individual user profiling, credit/pricing discrimination, or linking predictions to personally identifiable information (PII).
  - Automated high-stakes decisions without human/business-owner oversight on intervention budgets.

## 3. Dataset Summary & Privacy Framing
- **Dataset:** `dataset/ecommerce_sessions.csv` (12,000 sessions, 17 raw input features + binary `Converted` target, 0 missing values, 0 duplicates).
- **Class Balance:** ~15.72% positive (`Converted = 1`), ~84.28% negative (`Converted = 0`).
- **Privacy:** Session records are anonymised behavioural aggregates. No PII is stored or used; the system must never be connected to personal identity fields in production.

## 4. Evaluation Metrics (XGBoost)
- **5-Fold Stratified CV (Train Split):**
  - PR-AUC: `0.8486`
  - ROC-AUC: `0.9681`
  - Recall: `0.9251` | Precision: `0.5986` | F1: `0.7268` | Accuracy: `0.8906`
- **Held-Out Test Split (at Optimal Threshold `0.35`):**
  - PR-AUC: `0.8660`
  - ROC-AUC: `0.9726`
  - Recall: `0.9629` | Precision: `0.5517` | F1: `0.7014` | Accuracy: `0.8713`
  - Confusion Matrix: `[[1728, 295], [14, 363]]` (TN=1728, FP=295, FN=14, TP=363)
  - Net Business Value: `$31,036.00` on held-out test split (`$124,360.00` OOF on train split)

## 5. Explainability Highlights
- **Global (SHAP TreeExplainer):** `PageValues`, `Month`, `ExitRates`, `ProductRelated_Duration`, and `BounceExitDiff` are among the strongest global drivers of purchase-intent predictions.
- **Local (SHAP + LIME):** Every `/predict` API call returns the top 5 SHAP feature contributions (`pushes_toward_purchase` vs. `pushes_away_from_purchase`). `LimeTabularExplainer` provides an independent local surrogate check in `notebooks/04_xai.ipynb`.

## 6. Limitations & Deployment-Leakage Risk (`PageValues`)
- **`PageValues` Leakage Risk:** `PageValues` is the single strongest predictor, but it partly reflects pages visited close to checkout. If the model is deployed to score **early/mid-session** before checkout-adjacent pages are reached, `PageValues` may be zero or unavailable, causing live performance to drop relative to offline metrics. An ablation without `PageValues` is recommended before early-session deployment.
- **Unknown Categories:** Unseen `OperatingSystems`, `Browser`, `Region`, `TrafficType`, `Month`, or `VisitorType` values are ignored by `OneHotEncoder(handle_unknown="ignore")`, so predictions for novel categories fall back to numeric/other signals.
- **Threshold Sensitivity:** The `0.35` threshold depends on `conversion_value=$100` and `intervention_cost=$8`; if campaign economics change, re-run threshold optimization.
