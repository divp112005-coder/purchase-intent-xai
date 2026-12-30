# E-Commerce Purchase-Intent Prediction with Explainable AI

An end-to-end, production-style machine learning system that predicts whether an online shopping session will end in a purchase, explains every prediction with **SHAP** and **LIME**, optimizes the decision threshold for business value, and serves predictions through a **FastAPI** service and a **6-section Streamlit dashboard**.

**🎥 Demo Video:** [Watch the Walkthrough](https://drive.google.com/file/d/1WwCm9j_Bx6JzQ4BoGZLs_8n73M1dSBNF/view?usp=drive_link)

---

## Business Problem & Value

Only **15.72%** of sessions in `dataset/ecommerce_sessions.csv` (12,000 sessions) end in a purchase. A naive model predicting "no purchase" achieves 84.3% accuracy and captures zero buyers. Growth and CRO teams need to:
1. Identify high-intent sessions reliably (**PR-AUC** and **Recall** first).
2. Understand *why* a session is predicted to convert (SHAP + LIME).
3. Choose an operating threshold from **business economics** (`conversion_value = $100`, `intervention_cost = $8`), rather than defaulting to `0.50`.

---

## System Architecture

```mermaid
flowchart LR
    A["Raw CSV (12k sessions)"] --> B["Loader & Schema Validation"]
    B --> C["BehaviouralFeatureEngineer (7 features)"]
    C --> D["ColumnTransformer (OHE + log1p + RobustScaler)"]
    D --> E["6-Model Stratified CV + MLflow"]
    E --> F["Best Pipeline (XGBoost @ threshold=0.35)"]
    F --> G["FastAPI (/health, /predict, /docs) + Cached SHAP"]
    G --> H["Streamlit 6-Section Dashboard"]
```

### Session Workflow

```mermaid
flowchart LR
    S1["Session CSV / JSON Row"] --> S2["BehaviouralFeatureEngineer + ColumnTransformer"]
    S2 --> S3["XGBoost + Cached TreeExplainer (SHAP)"]
    S3 --> S4["FastAPI POST /predict"]
    S4 --> S5["Streamlit Dashboard (Gauge + Top Drivers)"]
```

---

## Key Results (5-Fold Stratified CV & Held-Out Test)

| Model | CV PR-AUC | CV ROC-AUC | CV Recall | Test PR-AUC | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Winner)** | **0.8486** | **0.9681** | **0.9251** | **0.8660** | **0.9726** |
| CatBoost | 0.8478 | 0.9675 | 0.8973 | 0.8637 | 0.9718 |
| LightGBM | 0.8477 | 0.9672 | 0.9152 | 0.8611 | 0.9713 |
| LogisticRegression | 0.8325 | 0.9660 | 0.9244 | 0.8409 | 0.9704 |
| RandomForest | 0.8212 | 0.9605 | 0.8887 | 0.8314 | 0.9658 |
| DecisionTree | 0.7914 | 0.9490 | 0.9072 | 0.8263 | 0.9602 |

- **Value-Based Threshold (`0.35`):** On the held-out test split (2,400 sessions), **XGBoost** at `threshold = 0.35` achieves **Recall = 0.9629**, **Precision = 0.5517**, **F1 = 0.7014**, confusion matrix `[[1728, 295], [14, 363]]`, and **$31,036.00 net business value**.

---

## Repository Structure

```text
purchase-intent-xai/
├── config/config.yaml              # Single source of truth for paths, features, seed, business params
├── dataset/                        # ecommerce_sessions.csv + data_dictionary.csv
├── notebooks/
│   ├── 01_eda.ipynb                # Conversion rate, seasonality, correlations, Plotly cohort chart
│   ├── 02_features.ipynb           # Behavioural features + model & permutation importance
│   ├── 03_modeling.ipynb           # Imbalance benchmark, 6-model CV, PR & business-value curves
│   └── 04_xai.ipynb                # Global & local SHAP, LIME comparison, PageValues leakage audit
├── src/
│   ├── config/settings.py          # Typed YAML settings loader
│   ├── data/loader.py              # CSV ingestion & strict schema/dtype validation
│   ├── features/engineering.py     # Leakage-free BehaviouralFeatureEngineer
│   ├── preprocessing/pipeline.py   # ColumnTransformer + Pipeline + joblib persistence
│   ├── models/                     # baseline.py, evaluate.py, trainer.py (OOP + MLflow)
│   ├── explain/explainer.py        # Cached SHAP TreeExplainer + LIME wrapper
│   ├── api/                        # FastAPI app.py + Pydantic schemas.py
│   └── utils/logger.py             # Structured logging (zero print() calls)
├── dashboard/app.py                # 6-section interactive Streamlit dashboard
├── models/                         # Saved best_pipeline.joblib + model_metadata.json
├── tests/                          # pytest suite (loader, features, pipeline, trainer, XAI, API)
├── docker/                         # Dockerfile.api, Dockerfile.dashboard, docker-compose.yml
├── docs/                           # model_card.md, aws_deployment.md
└── .github/workflows/ci.yml        # GitHub Actions CI (ruff, black, pytest)
```

---

## Local Quickstart

```bash
# 1. Create and activate virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. (Optional) Re-run training, threshold tuning, and MLflow logging
python -m src.models.trainer

# 3. Start FastAPI service (port 8000, Swagger docs at /docs)
uvicorn src.api.app:app --host 0.0.0.0 --port 8000

# 4. Start Streamlit dashboard (port 8501)
streamlit run dashboard/app.py --server.port 8501

# 5. (Optional) Launch MLflow UI
mlflow ui --backend-store-uri mlruns --port 5000
```

---

## Docker Compose Quickstart

```bash
docker compose -f docker/docker-compose.yml up --build
```
- **API & OpenAPI Docs:** `http://localhost:8000/docs` (health check: `GET /health`)
- **Streamlit Dashboard:** `http://localhost:8501`

---

## User Guide

- **API Docs (`/docs`):** Test `GET /health` and `POST /predict` interactively with Pydantic schema validation and SHAP top contributors.
- **Overview & Live Predictor (Tabs 1–2):** Inspect headline KPIs, monthly/visitor cohorts, and score single sessions live with a probability gauge and local SHAP drivers.
- **Explainability & Threshold Explorer (Tabs 3–4):** View top 15 global SHAP features and adjust `conversion_value`, `intervention_cost`, and `decision_threshold` in real time.
- **Model Comparison & Model Card (Tabs 5–6):** Compare all 6 models, inspect the test confusion matrix, and review limitations (`PageValues` leakage audit).

---

## CI/CD & Cloud Deployment

- **GitHub Actions (`.github/workflows/ci.yml`):** Automatically runs `ruff check src tests dashboard`, `black --check src tests dashboard`, and `pytest` on pushes and pull requests to `main`.
- **AWS Deployment:** See [docs/aws_deployment.md](docs/aws_deployment.md) for ECR image build/push commands and ECS Fargate / EC2 configuration.
- **Responsible AI & Limitations:** See [docs/model_card.md](docs/model_card.md) for intended use, privacy framing, and the `PageValues` deployment-leakage analysis.
