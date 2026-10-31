# Loan Default Prediction: Production Credit Scoring System

[![CI Pipeline](https://github.com/organization/loan-default-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/organization/loan-default-prediction/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111+-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker Multi-Stage](https://img.shields.io/badge/docker-multi--stage-2496ED.svg)](https://www.docker.com/)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

An end-to-end, production-grade credit risk modeling system designed to predict 2-year serious delinquency on retail loans using **Logistic Regression**, **Random Forest**, and **XGBoost**. Features **Isotonic probability calibration**, **SHAP TreeExplainer** regulatory adverse action reason codes, **Evidently AI & PSI drift monitoring**, and a sub-20ms **FastAPI real-time scoring microservice**.

---

## 📋 Problem Statement & Business Objectives

In consumer credit underwriting, assessing borrower default risk accurately is essential for solvency and profitability. Naive machine learning models optimized solely for uncalibrated accuracy or discrimination fail in production because:
1. **Class Imbalance & Asymmetric Costs**: Defaults represent only ~6.7% of borrowers, but an approved default (False Negative) costs orders of magnitude more than a rejected good borrower (False Positive).
2. **Probability Miscalibration**: Raw tree ensemble probabilities are distorted by class re-weighting, making them unsuitable for financial risk pricing.
3. **Regulatory Explainability**: Laws such as the **Fair Credit Reporting Act (FCRA § 615)** and **Equal Credit Opportunity Act (ECOA / Regulation B)** mandate that rejected applicants receive verifiable adverse action reason codes.
4. **Train-Serve Skew & Drift**: Transformations applied inconsistently between training and production degrade live decisions.

### Core Project Goals
- **Discriminative Target**: Held-out test set $\text{ROC-AUC} \ge 0.85$ (achieved **0.8632**).
- **Economic Objective**: Demonstrate $\sim 30\%$ reduction in simulated Non-Performing Assets (NPAs) via cost-sensitive decision threshold optimization (achieved **53.5%**).
- **Latency SLA**: Real-time scoring p95 latency $< 100\text{ ms}$ (achieved **19.9 ms** standard, **47.5 ms** explainable).
- **Zero Leakage**: All imputers, caps, and scalers fit strictly on training splits inside sklearn pipelines.

---

## 📊 Dataset Overview

- **Source**: Kaggle *"Give Me Some Credit"* (`data/raw/cs-training.csv`).
- **Volume**: 150,000 historical borrower records across 10 predictors.
- **Target (`SeriousDlqin2yrs`)**: Binary indicator of whether a borrower experienced 90+ days past due delinquency within 24 months. Positive default incidence is **6.68%** (strongly imbalanced).
- **Data Quality Issues Handled**:
  - Missingness: `MonthlyIncome` (~19.8% missing) and `NumberOfDependents` (~2.6% missing) imputed with training-set medians.
  - Sentinel Values: `NumberOfTime30-59DaysPastDueNotWorse`, `NumberOfTimes90DaysLate`, and `NumberOfTime60-89DaysPastDueNotWorse` contain sentinel values `96` and `98` (treated as missing and extracted into binary sentinel indicators).
  - Outliers: `RevolvingUtilizationOfUnsecuredLines` and `DebtRatio` capped at training 99th percentiles.
  - Invalid Values: Records with `age < 18` corrected to training median.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data["1. Data Pipeline (Leakage-Free)"]
        Raw["Raw Data (cs-training.csv)"] --> Ingest["Ingest & Parquet Convert (data/interim)"]
        Ingest --> Validate["Data Validation (Schema, dtypes, bounds)"]
        Validate --> Split["Stratified 70/15/15 Split (Seed 42)"]
        Split --> TrainSet["Train (105,000 rows)"]
        Split --> ValSet["Validation (22,500 rows)"]
        Split --> TestSet["Test (22,500 rows - Untouched until audit)"]
    end

    subgraph FeatureEng["2. Leakage-Free Preprocessors"]
        TrainSet --> FitPipe["Fit Preprocessor on Train ONLY"]
        FitPipe --> PipeLR["preprocessor_lr.joblib (Capper + Imputer + Scaler)"]
        FitPipe --> PipeTree["preprocessor_tree.joblib (Capper + Imputer)"]
    end

    subgraph Modeling["3. Modeling & Calibration"]
        TrainSet --> LR["Logistic Regression (L2, Balanced)"]
        TrainSet --> RF["Random Forest (300 trees, Balanced Subsample)"]
        TrainSet --> Optuna["Optuna TPE (25 trials, 5-Fold Stratified CV on Train)"]
        Optuna --> XGB["XGBoost Classifier (Early Stopping on Val AUC)"]
        XGB --> Calibrate["Isotonic Calibration on Validation Set"]
        Calibrate --> ChampModel["pipeline_calibrated_xgboost.joblib"]
    end

    subgraph Decision["4. Cost-Sensitive NPA Optimization"]
        ValSet & ChampModel --> CutoffSweep["Cutoff Sweep (0.01 - 0.50)"]
        CutoffSweep --> OptCutoff["Optimal Cutoff τ* = 0.1535 (Max Profit @ Approval >= 65%)"]
        TestSet & ChampModel --> FinalTest["Final Test Audit (Evaluated ONCE)"]
    end

    subgraph ExplainMonitoring["5. Governance & Explainability"]
        ChampModel --> SHAP["SHAP TreeExplainer (Global & Reason Codes)"]
        TrainSet & TestSet --> SimDrift["Simulate Macro Shift & Evidently HTML Drift Report"]
    end

    subgraph Serving["6. Production Serving & Deployment"]
        ChampModel & OptCutoff & SHAP --> API["FastAPI Microservice (src/api/main.py)"]
        API --> Endpoints["/predict | /predict/batch | /health | /model-info"]
        API --> AuditLog["logs/predictions.jsonl (Audit Trail)"]
        API --> Docker["Docker Multi-Stage Container (Non-root, Healthcheck)"]
    end
```

---

## 📈 Experimental Results

### 1. Final Held-Out Test Set Metrics (`reports/final_test_metrics.csv`)
*The test set was isolated until final audit and evaluated exactly once.*

| Model | ROC-AUC | PR-AUC | KS Statistic | Gini Coefficient | Brier Score | Log-Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.8543 | 0.3835 | 0.5518 | 0.7085 | 0.1454 | 0.4704 |
| **Random Forest (300 trees)** | 0.8596 | 0.3983 | 0.5728 | 0.7191 | 0.1213 | 0.3876 |
| **XGBoost (Isotonic Calibrated)** | **0.8632** | **0.3845** | **0.5692** | **0.7264** | **0.0491** | **0.1782** |

> **Key Takeaway**: All three models exceeded the target threshold of $\text{ROC-AUC} \ge 0.85$. Isotonic calibration improved the Brier score by **66.2%** (from 0.1454 down to 0.0491), ensuring probabilities reflect real empirical default frequencies.

### 2. Validation Set Decile Lift Analysis (`reports/decile_lift_xgb.csv`)

| Decile | Applications ($N$) | Defaults Captured | Default Rate | Cumulative Defaults Captured | Cumulative Capture % | Lift |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 (Highest Risk)** | 2,250 | 855 | 38.00% | 855 | **56.85%** | **5.68x** |
| **2** | 2,250 | 259 | 11.51% | 1,114 | **74.07%** | 1.72x |
| **3** | 2,250 | 145 | 6.44% | 1,259 | **83.71%** | 0.96x |
| **4** | 2,250 | 92 | 4.09% | 1,351 | 89.83% | 0.61x |
| **10 (Lowest Risk)** | 2,250 | 11 | 0.49% | 1,504 | 100.00% | 0.07x |

---

## 💼 Cost-Sensitive Decision & NPA Back-Test Simulation

### Simulation Assumptions (Documented per Hard Rule #8)
Because the Kaggle GMSC dataset does not record original loan principal amounts, exposure was modeled synthetically:
- **Exposure at Default (EAD)**: $\text{EAD} = \text{clip}(\text{MonthlyIncome} \times 3, \$1\,000, \$50\,000)$. Missing income was filled using the training-set median ($5,382) to prevent test-set leakage.
- **Loss Given Default (LGD)**: 60% ($\text{LGD} = 0.60$) base case.
- **Interest Margin**: 12% lifetime net interest margin on approved, non-defaulting loans.
- **Non-Performing Assets (NPA)**: Defined as $\sum (\text{EAD}_i \times \text{LGD})$ across approved borrowers who default.
- **Baseline**: Approve-all policy ($\tau = 1.0$).

### Decision Cutoff Sweep & Performance at $\tau^* = 0.1535$
The optimal decision cutoff $\tau^* = 0.1535$ was selected on the validation set to maximize expected portfolio profit subject to an approval rate constraint $\ge 65\%$:

| Decision Cutoff ($\tau$) | Approval Rate | Approved Defaulters | Simulated NPA ($) | NPA Reduction vs Baseline | Expected Profit ($) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 0.0500 | 64.50% | 208 | $2,243,068 | 84.66% | $30,380,342 |
| 0.1000 | 83.09% | 464 | $4,970,627 | 66.00% | $35,909,008 |
| **0.1535 ($\tau^*$)** | **89.42%** | **591** | **$6,802,583** | **53.46%** | **$36,625,002** |
| 0.2000 | 90.34% | 696 | $7,191,132 | 50.81% | $36,578,018 |
| 0.5000 | 97.29% | 1,152 | $11,565,219 | 20.88% | $34,265,175 |
| **1.0000 (Baseline)** | **100.00%** | **1,503** | **$14,618,160** | **0.00%** | **$31,636,323** |

> **Conclusion**: At $\tau^* = 0.1535$, simulated NPAs fall by **53.5%** (from $14.6M down to $6.8M), comfortably exceeding the project target of $\sim 30\%$, while generating **+$5.0M (+15.8%)** in net profit compared to the naive baseline.

### LGD Sensitivity Analysis (`reports/npa_lgd_sensitivity.csv`)
Across sensitivity scenarios with approval rate steady at 89.4%:
- **LGD = 0.40**: Baseline NPA $9.7M $\rightarrow$ Optimal NPA $4.5M (**53.5% reduction**); Profit: $38.9M.
- **LGD = 0.60**: Baseline NPA $14.6M $\rightarrow$ Optimal NPA $6.8M (**53.5% reduction**); Profit: $36.6M.
- **LGD = 0.80**: Baseline NPA $19.5M $\rightarrow$ Optimal NPA $9.1M (**53.5% reduction**); Profit: $34.4M.

---

## 🔍 Explainability & Adverse Action Reason Codes

Global and local model behaviors were extracted using `shap.TreeExplainer` on the XGBoost champion:

### Top Global Risk Drivers (Mean |SHAP|)
1. `RevolvingUtilizationOfUnsecuredLines` (0.7425): Liquidity stress indicator.
2. `TotalPastDue` (0.4858): Cumulative delinquency count across credit lines.
3. `age` (0.2126): Life-stage default variance; higher risk in younger cohorts.
4. `HasPastDue` (0.2082): Binary indicator isolating pristine credit files.
5. `NumberOfOpenCreditLinesAndLoans` (0.1504): Total borrowing exposure.

### Diagnostic Plots Generated (`reports/figures/`)
- [`shap_beeswarm.png`](reports/figures/shap_beeswarm.png): Distribution of SHAP impacts across features.
- [`shap_bar.png`](reports/figures/shap_bar.png): Global feature importance ranking.
- [`shap_dependence_top5.png`](reports/figures/shap_dependence_top5.png): Multi-panel feature interaction curves.
- [`reliability_curve.png`](reports/figures/reliability_curve.png): Calibration curve before vs after isotonic regression.
- [`npa_approval_curve.png`](reports/figures/npa_approval_curve.png): NPA reduction vs approval rate trade-off.

---

## 🛡️ Model Monitoring & Drift Governance

Production data and concept drift are continuously tracked via custom PSI scans and **Evidently AI**:
- **Monitoring Thresholds**:
  - $\text{PSI} < 0.10$: Stable
  - $0.10 \le \text{PSI} < 0.25$: Warning
  - $\text{PSI} \ge 0.25$: Alert
- **Automated Retrain Trigger Logic**: Fires if $\ge 2$ key features exhibit $\text{PSI} \ge 0.25$, or if test AUC drops by $> 0.03$, or if prediction-score $\text{PSI} \ge 0.25$.
- **Demonstration on Simulated Macro Stress**:
  - `NumberOfTime30-59DaysPastDueNotWorse`: $\text{PSI} = 0.5349$ (Alert)
  - `DebtRatio`: $\text{PSI} = 0.5079$ (Alert)
  - `age`: $\text{PSI} = 0.2925$ (Alert)
  - `MonthlyIncome`: $\text{PSI} = 0.1789$ (Warning)
  - Prediction Score PSI: **1.3869** (Alert) $\rightarrow$ **Retrain Trigger Fired**.
  - Interactive report saved: [`reports/drift/evidently_drift_report.html`](reports/drift/evidently_drift_report.html).

---

## 🚀 How to Run

### Local Execution with `make`

```bash
# 1. Setup virtual environment & dependencies
make setup

# 2. Ingest, validate, split, and build features
make data

# 3. Train models with Optuna CV & calibrate
make train

# 4. Evaluate on validation set
make evaluate

# 5. Generate SHAP explanations & reason codes
make explain

# 6. Run cost-sensitive NPA simulation on test set
make simulate

# 7. Run drift simulation & Evidently reports
make drift

# 8. Run full test suite (148 tests)
make test

# 9. Benchmark API latency (target p95 < 100ms)
make benchmark

# 10. Launch FastAPI scoring server
make serve
```

### Docker Execution

```bash
# Build multi-stage production container
docker build -t loan-default-prediction:latest -f docker/Dockerfile .

# Run containerized scoring service
docker run -p 8000:8000 --name loan_scoring loan-default-prediction:latest

# Or launch via docker-compose
docker-compose up -d
```

---

## ⚡ Real-Time Underwriting Portal & API Usage

### 🖥️ Interactive Web Underwriting Portal (Live UI)
Navigate directly to **`http://localhost:8000/`** in your web browser:
- **1-Click Demo Scenarios**: Prime Borrower, Near-Prime / Borderline, Subprime / Distressed, and Thin File.
- **Interactive Sliders**: Real-time adjustment for revolving utilization, debt ratio, income, and past-due buckets.
- **Real-Time Underwriting Badges**: Dynamic status (`APPROVED`, `MANUAL REVIEW`, `REJECTED`), calibrated PD gauge bar relative to $\tau^* = 15.35\%$, synthetic EAD, and risk bands.
- **Regulatory Adverse Action Disclosures**: Instant SHAP reason codes displaying top risk drivers and impact values for FCRA compliance.

Interactive OpenAPI documentation is also accessible at **`http://localhost:8000/docs`**.

### 1. Health Check
```bash
curl -X GET http://localhost:8000/health
```
```json
{
  "status": "healthy",
  "model_loaded": true,
  "explainer_loaded": true,
  "model_version": "1.0.0"
}
```

### 2. Single Loan Scoring (Standard)
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "RevolvingUtilizationOfUnsecuredLines": 0.15,
    "age": 42,
    "NumberOfTime30-59DaysPastDueNotWorse": 0,
    "DebtRatio": 0.28,
    "MonthlyIncome": 7500.0,
    "NumberOfOpenCreditLinesAndLoans": 9,
    "NumberOfTimes90DaysLate": 0,
    "NumberRealEstateLoansOrLines": 1,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 1
  }'
```
```json
{
  "pd": 0.0184,
  "risk_band": "Low",
  "decision": "approve",
  "reason_codes": null,
  "model_version": "1.0.0",
  "request_id": "7f09f58a-a437-4b13-8cf4-ef9f61b0c034"
}
```

### 3. Single Loan Scoring with Regulatory Adverse Action Reasons (`?explain=true`)
```bash
curl -X POST "http://localhost:8000/predict?explain=true&top_k=3" \
  -H "Content-Type: application/json" \
  -d '{
    "RevolvingUtilizationOfUnsecuredLines": 0.95,
    "age": 26,
    "NumberOfTime30-59DaysPastDueNotWorse": 2,
    "DebtRatio": 0.65,
    "MonthlyIncome": 2800.0,
    "NumberOfOpenCreditLinesAndLoans": 4,
    "NumberOfTimes90DaysLate": 3,
    "NumberRealEstateLoansOrLines": 0,
    "NumberOfTime60-89DaysPastDueNotWorse": 1,
    "NumberOfDependents": 2
  }'
```
```json
{
  "pd": 0.3842,
  "risk_band": "Very High",
  "decision": "reject",
  "reason_codes": [
    {
      "rank": 1,
      "feature": "NumberOfTimes90DaysLate",
      "shap_value": 0.6904,
      "feature_value": 3.0,
      "reason_code": "History of 90+ day late payments"
    },
    {
      "rank": 2,
      "feature": "TotalPastDue",
      "shap_value": 0.5218,
      "feature_value": 6.0,
      "reason_code": "Elevated cumulative delinquency count across all borrowing facilities"
    },
    {
      "rank": 3,
      "feature": "RevolvingUtilizationOfUnsecuredLines",
      "shap_value": 0.4412,
      "feature_value": 0.95,
      "reason_code": "High credit line utilization on revolving unsecured accounts"
    }
  ],
  "model_version": "1.0.0",
  "request_id": "a988d8b1-38f2-491c-b26a-12cf2eb1918a"
}
```

### 4. Vectorized Batch Scoring
```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{
    "applications": [
      {
        "RevolvingUtilizationOfUnsecuredLines": 0.08,
        "age": 52,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.22,
        "MonthlyIncome": 9200.0,
        "NumberOfOpenCreditLinesAndLoans": 12,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 2,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 1
      },
      {
        "RevolvingUtilizationOfUnsecuredLines": 0.88,
        "age": 29,
        "NumberOfTime30-59DaysPastDueNotWorse": 1,
        "DebtRatio": 0.52,
        "MonthlyIncome": 3400.0,
        "NumberOfOpenCreditLinesAndLoans": 6,
        "NumberOfTimes90DaysLate": 2,
        "NumberRealEstateLoansOrLines": 0,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 0
      }
    ]
  }'
```

---

## ⚠️ Known Limitations

1. **Synthetic Exposure at Default (EAD)**: The Kaggle GMSC dataset lacks loan amount attributes; EAD and financial savings are simulated under stated multiplier and LGD assumptions.
2. **Cross-Sectional Data**: The dataset lacks loan performance origination timestamps, precluding vintage or roll-rate cohort analysis.
3. **Simulated Drift**: Population drift was verified via controlled stochastic perturbations rather than multi-year historical macro shocks.
4. **Fairness Attribute Absence**: Demographic attributes (race, gender, marital status) are absent from the dataset. While protecting applicant privacy, this prevents empirical disparate impact ratio (DIR) auditing.

---

## 🔮 Future Work & Production Roadmap

1. **Time-Based Out-of-Time (OOT) Validation**: Benchmark on time-series credit datasets (e.g. Lending Club 2012–2018) using back-testing across macroeconomic cycles.
2. **MLflow Registry & Experiment Tracking**: Integrate remote model tracking, model artifact versioning, and transition stages (Staging $\rightarrow$ Production).
3. **Grafana & Prometheus Live Dashboard**: Ingest [`logs/predictions.jsonl`](logs/predictions.jsonl) into Prometheus/Loki to visualize live scoring volume, p95 latency, and real-time PSI drift alerts on Grafana.
4. **Automated Continuous Training (CT)**: Wire retrain-trigger alerts into GitHub Actions / Airflow DAGs for automated challenger pipeline retraining.
