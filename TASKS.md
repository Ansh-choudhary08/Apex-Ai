# Project Execution Roadmap & Tasks Checklist

## Project: Production-Grade Loan Default Prediction System
- **Target Metric**: Held-out Test Set ROC-AUC >= 0.85
- **Business Goal**: Demonstrate ~30% simulated NPA reduction via cost-sensitive decision threshold optimization
- **Split Strategy**: Stratified 70/15/15 (Train/Validation/Test, Seed 42, Test set touched once at the end)

---

### [x] Phase 0: Repository Scaffolding & Infrastructure
- [x] Create modular repository directory hierarchy (`data/`, `notebooks/`, `reports/`, `models/`, `src/`, `tests/`, `configs/`, `docker/`, `.github/workflows/`)
- [x] Configure pinned dependencies in `requirements.txt` and `pyproject.toml`
- [x] Establish centralized system configuration in `configs/config.yaml`
- [x] Setup `.gitignore`, `Makefile`, and CI automation workflow (`.github/workflows/ci.yml`)
- [x] Configure Docker containerization (`docker/Dockerfile`, `docker/docker-compose.yml`)
- [x] Create initial pytest test harness (`tests/conftest.py`, `tests/test_scaffolding.py`)
- [x] Create `TASKS.md` roadmap

---

### [x] Phase 1: Data Ingestion, Schema Validation & Stratified Splitting
- [x] Raw data ingestion module (`src/data/ingest.py`) for `data/raw/cs-training.csv` (index dropped, Parquet output)
- [x] Data validation and integrity checks (`src/data/validate.py` detecting sentinels 96/98, invalid age < 18, null patterns, dtypes)
- [x] Strict stratified 70/15/15 train/validation/test split (`src/data/split.py`) with seed 42
- [x] Export split partitions to Parquet (`data/processed/{train,val,test}.parquet`)
- [x] Comprehensive exploratory data analysis script (`src/data/eda.py`) and notebook (`notebooks/01_eda.ipynb`)
- [x] Diagnostic figures generated in `reports/figures/` (class balance, missingness, distributions, cohorts, correlations)
- [x] Unit test suite (`tests/test_data.py`) covering ingestion, validation assertions, and splitting integrity (17/17 tests passing)

---

### [x] Phase 2: Leakage-Free Preprocessing & Feature Engineering Pipeline
- [x] SentinelHandler: replaces 96/98 with NaN + adds binary flag columns per column (`src/features/transformers.py`)
- [x] QuantileCapper: fits 99th percentile cap on training data only; clips val/test at training bounds
- [x] AgeValidator: replaces age < 18 with training-median of valid-age rows
- [x] FeatureEngineer: computes TotalPastDue, HasPastDue, HasMissingIncome, IncomePerDependent, DebtToIncomeProxy
- [x] Log1pTransformer: applies log1p to skewed columns; propagates NaN unchanged
- [x] LR pipeline: sentinel → age → cap → engineer → log1p → median impute → StandardScaler (`src/features/build_features.py`)
- [x] Tree pipeline: sentinel → age → cap → engineer → median impute (no scale) (`src/features/build_features.py`)
- [x] Fitted pipelines serialised to `models/preprocessor_lr.joblib` and `models/preprocessor_tree.joblib`
- [x] Unit tests covering single-row inference, no-leakage cap assertion, serialisation roundtrip (`tests/test_features.py`)

---

### [x] Phase 3: Model Training, Validation Evaluation & Isotonic Calibration
- [x] Implement training harness with Optuna hyperparameter optimization (`src/models/train.py`)
- [x] Train Logistic Regression (L2, class_weight balanced)
- [x] Train Random Forest (300 trees, min_samples_leaf=50, class_weight balanced_subsample)
- [x] Train XGBoost (`tree_method='hist'`, scale_pos_weight, learning_rate=0.03, early stopping on validation AUC)
- [x] Run Optuna (25 trials, 5-fold stratified CV on train partition only)
- [x] Validation evaluation (`src/models/evaluate.py`):
  - ROC-AUC: LR=0.8599, RF=0.8687, XGB=0.8707 (Champion)
  - PR-AUC, KS statistic, Gini coefficient, Brier score, Log-Loss
  - Decile/lift table generated: 5.68x lift in Decile 1 (captures 56.85% of defaulters)
  - Diagnostic curves saved (`reports/figures/roc_curves.png`, `pr_curves.png`, `ks_plot_champion.png`)
- [x] Isotonic probability calibration on validation split (`src/models/calibrate.py`):
  - Brier score dropped from 0.1404 to 0.0481 (65.8% reduction)
  - Log-loss dropped from 0.4421 to 0.1734 (60.8% reduction)
  - Reliability curve saved (`reports/figures/reliability_curve.png`)
- [x] Production pipeline saved to `models/pipeline_calibrated_xgboost.joblib` & `models/champion_pipeline.joblib`
- [x] Model test suite (`tests/test_models.py`): 21/21 tests passing (AUC >= 0.82 gate, leakage ceiling < 0.90 guard)

---

### [x] Phase 4: Model Explainability (SHAP) & Adverse Action Reason Codes
- [x] Implement `src/explain/shap_utils.py` using `shap.TreeExplainer` on the XGBoost champion
- [x] Compute global feature importance on validation sample (1,000 samples)
- [x] Generate and save diagnostic figures:
  - Beeswarm summary plot: `reports/figures/shap_beeswarm.png`
  - Mean |SHAP| bar plot: `reports/figures/shap_bar.png`
  - Top 5 individual feature dependence plots: `reports/figures/shap_dependence_{1..5}_*.png`
  - Combined top 5 multi-panel dependence figure: `reports/figures/shap_dependence_top5.png`
- [x] Implement regulatory Adverse Action generator `get_reason_codes(row, top_k=3)`:
  - Maps top positive risk contributions (SHAP > 0) to human-readable underwriting messages
  - Supports `dict`, `pd.Series`, and `pd.DataFrame` single-row inputs
- [x] Comprehensive test suite (`tests/test_explain.py`): 10/10 tests passing
  - Verifies reason code extraction and formatting on high-risk profiles
  - Proves SHAP direction satisfies credit domain physics (more past-due -> higher SHAP risk; higher revolving utilization -> higher SHAP risk)
- [x] Explainability note saved to `reports/feature_importance_note.md` analyzing top risk drivers

---

### [x] Phase 5: Cost-Sensitive Business Evaluation & NPA Back-Test
- [x] Implement `src/models/threshold.py`: EAD computation, per-cutoff metrics, sweep, optimal selection, LGD sensitivity table
- [x] Implement `src/models/npa_simulation.py`: end-to-end orchestrator (test metrics + NPA simulation)
- [x] Synthetic EAD documented: `clip(MonthlyIncome × 3, $1K, $50K)`; missing income filled with training-set median ($5,382)
- [x] Cutoff sweep [0.01, 0.50] — 100 steps; optimal τ\*=0.1535 maximises profit subject to approval ≥ 65%
- [x] Final test-set metrics (ONE-TIME, never touched before):
  - Logistic Regression: ROC-AUC=0.8543  PR-AUC=0.3835  KS=0.5518  Gini=0.7085
  - Random Forest:       ROC-AUC=0.8596  PR-AUC=0.3983  KS=0.5728  Gini=0.7191
  - XGBoost (calibrated): ROC-AUC=**0.8632**  PR-AUC=0.3845  KS=0.5692  Brier=**0.0491**
  - [PASS] Champion test AUC 0.8632 >= 0.85 target
- [x] NPA reduction at τ\*=0.1535: **53.5%** (baseline $14.6M → $6.8M) — exceeds 30% target
- [x] Portfolio profit at τ\*: **$36.6M** vs approve-all baseline $31.6M (+15.8%)
- [x] LGD sensitivity (approval rate stable at 89.4% across all LGD values):
  - LGD=0.40: NPA $9.7M → $4.5M (−53.5%), profit $38.9M
  - LGD=0.60: NPA $14.6M → $6.8M (−53.5%), profit $36.6M
  - LGD=0.80: NPA $19.5M → $9.1M (−53.5%), profit $34.4M
- [x] Saved: `reports/final_test_metrics.csv`, `reports/npa_cutoff_sweep.csv`, `reports/npa_lgd_sensitivity.csv`
- [x] Figures: `npa_approval_curve.png`, `npa_profit_curve.png`, `npa_lgd_sensitivity.png`
- [x] Test suite (`tests/test_threshold.py`): 29/29 passed; full suite 107/107 passed

---

### [x] Phase 6: Data & Concept Drift Monitoring
- [x] Implement `src/monitoring/psi.py`: quantile binning, categorical PSI, zero-bin epsilon, KS & Chi-square tests
- [x] Implement `src/monitoring/drift_report.py`: dataset PSI scan, score PSI, retrain-trigger evaluator, summary plot & CSV
- [x] Implement `src/monitoring/simulate_drift.py`: macroeconomic & demographic shift generator, custom & Evidently HTML reports
- [x] Output artifacts generated in `reports/drift/`:
  - `psi_report_simulated_shift.csv`: feature PSI rankings (3 alerts: `NumberOfTime30-59DaysPastDueNotWorse`=0.535, `DebtRatio`=0.508, `age`=0.293; 1 warning: `MonthlyIncome`=0.179)
  - `psi_chart_simulated_shift.png`: horizontal bar chart color-coded by severity (stable, warning, alert)
  - `evidently_drift_report.html`: full Evidently AI data quality and drift interactive dashboard
- [x] Retrain trigger validation: fires condition A (>= 2 key features with PSI >= 0.25) and condition C (score PSI = 1.387 >= 0.25)
- [x] Test suite (`tests/test_monitoring.py`): 27/27 passed (PSI identical ~ 0, PSI shifted > 0.25, KS/chi2 tests, retrain trigger logic, artifact checks); full suite 134/134 passed

---

### [x] Phase 7: Real-Time Scoring API (FastAPI) & Latency Benchmarking
- [x] Implement `src/api/schemas.py`: strict Pydantic v2 schemas (`LoanApplication`, `BatchLoanApplication`, `PredictionResponse`, `ReasonCode`, `HealthResponse`, `ModelInfoResponse`)
- [x] Implement `src/api/predictor.py`: `LoanPredictor` loads preprocessor, calibrated model, and pre-builds `shap.TreeExplainer` ONCE at startup
- [x] Implement `src/api/main.py`:
  - `POST /predict`: real-time scoring returning calibrated PD, risk band (Low/Medium/High/Very High), decision (approve/review/reject), model version
  - `POST /predict?explain=true`: returns FCRA/ECOA regulatory adverse action reason codes
  - `POST /predict/batch`: vectorized batch scoring
  - `GET /health` & `GET /model-info`: readiness/liveness diagnostics and operational metadata
  - `X-Request-ID` correlation middleware & latency tracking
  - Structured audit trail logging to `logs/predictions.jsonl`
  - Custom 422 validation error formatting with clear field-level details
- [x] Latency benchmarking (`scripts/benchmark_api.py`):
  - Standard scoring (`/predict`): **p50 = 16.76 ms**, **p95 = 19.91 ms** (Target: < 100 ms — **EXCEEDED, 5x faster**)
  - Explainable scoring (`/predict?explain=true`): **p50 = 39.67 ms**, **p95 = 47.46 ms** (well within SLA)
- [x] Test suite (`tests/test_api.py`): 14/14 passed; full suite **148/148 passed**

---

### [x] Phase 8: Containerization, CI/CD Pipeline & Production Documentation Wrap-Up
- [x] Multi-stage `docker/Dockerfile` (`python:3.11-slim`, non-root user `appuser`, curl healthcheck, uvicorn entrypoint)
- [x] `docker/docker-compose.yml` and root `docker-compose.yml` with port mapping, volume mounts, and health probes
- [x] `.github/workflows/ci.yml`: automated workflow executing ruff lint -> pytest -> docker build
- [x] Standardized `Makefile` providing `setup`, `data`, `train`, `evaluate`, `explain`, `simulate`, `drift`, `serve`, `test`, `benchmark`
- [x] Comprehensive `README.md`: problem statement, dataset, Mermaid architecture diagram, results table, NPA simulation with assumptions, drift demo, curl examples, limitations, and future roadmap
- [x] Production `MODEL_CARD.md`: intended use, training data, evaluation metrics, calibration analysis, SHAP explainability, fairness limitations (no protected attributes, proxy prevention), failure modes, and monitoring/retrain plan
- [x] Verified full test suite across all 8 phases: **148 / 148 tests passing**; ruff linter **0 errors**
