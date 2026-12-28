# TabularAI — AutoML Copilot for Tabular Data

> Guided AutoML assistant: upload a CSV/Excel/Parquet file and get a trained, evaluated and explained model — no code required.

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red)](https://streamlit.io)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange)](https://scikit-learn.org)

---

## Overview

TabularAI walks a non-expert user through the full tabular ML lifecycle inside a single Streamlit chat interface: data loading, target analysis, preprocessing, model search, evaluation and natural-language explanations.

## Pipeline

```
Upload (CSV / XLSX / Parquet / JSON)
  → Automatic task detection (classification / regression)
  → EDA: statistics, distributions, missing values
  → Preprocessing: encoding, scaling, resampling (SMOTE & variants)
  → AutoML search: Optuna Bayesian, grid or random search over a model zoo
  → Evaluation: accuracy, F1, AUC-ROC, RMSE… + over/under-fitting detection
  → Explanation: feature importance + templated insights
```

## Model zoo

- **Classification** — LogisticRegression, RandomForest, GradientBoosting, SVC, KNN, (+ optional XGBoost, LightGBM)
- **Regression** — Linear/Ridge/Lasso, RandomForest, GradientBoosting, (+ optional XGBoost, LightGBM)

## Features

- Guided step-by-step sidebar with a persistent chat assistant
- Optuna Bayesian hyperparameter optimization (25 trials max, time-bounded)
- Markdown report download after the pipeline
- Sample HR dataset (`demo_data.csv`) for quick demos
- Handles class imbalance via SMOTE / over / under-sampling
- Overfitting & underfitting diagnostics on train/test metrics
- Feature importance extraction and plain-language explanations
- Optional LLM explanations (Ollama / OpenAI / Mistral / template fallback)
- Dockerfile + QUICKSTART.md included
- Sample datasets generator (`datasets/`) for quick demos

## Installation

```bash
git clone https://github.com/KalsoumDS/ChatAutoML-Bot-Streamlit.git
cd ChatAutoML-Bot-Streamlit
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Tests

```bash
pytest tests/ -v
```

CI runs `ruff` lint + `pytest` on Python 3.10/3.11 via GitHub Actions.

## Technologies

Python, scikit-learn, pandas, XGBoost, LightGBM, imbalanced-learn, Streamlit, Plotly, theme-kit.

## Author

Oumou Kaltoum Sall — Data Scientist & ML Engineer  
[Portfolio](https://portfolio-oumou-kaltoum.vercel.app) · [GitHub](https://github.com/KalsoumDS)
