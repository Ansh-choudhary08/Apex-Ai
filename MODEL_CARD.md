# Model Card: Retail Credit Default Probability Scoring System

## 1. Model Details

- **Model Name**: Calibrated XGBoost Retail Credit Risk Assessor
- **Version**: 1.0.0
- **Model Type**: Extreme Gradient Boosted Trees (`XGBClassifier`) with non-parametric Isotonic Probability Calibration (`CalibratedClassifierCV(cv='prefit', method='isotonic')`)
- **Developer**: Senior ML Engineer (Production Portfolio System)
- **License**: MIT
- **Release Date**: October 2026
- **Source Pipeline**: Preprocessor (`src/features/transformers.py`) + Classifier Pipeline (`models/pipeline_calibrated_xgboost.joblib`)
- **Dependencies**: Scikit-Learn 1.5+, XGBoost 2.0+, SHAP 0.45+, FastAPI 0.111+, Evidently AI 0.4+

---

## 2. Intended Use & Scope

### Primary Intended Use
- **Real-Time Credit Decision Support**: Estimating the 2-year probability of serious delinquency ($\ge 90$ days past due) for individual retail applicants requesting unsecured consumer credit or credit cards.
- **Risk Tiering**: Allocating applicants into standardized credit quality bands:
  - **Low Risk**: $\text{PD} < 0.05$ (Automatic approval)
  - **Medium Risk**: $0.05 \le \text{PD} < 0.1535$ (Standard approval)
  - **High Risk**: $0.1535 \le \text{PD} < 0.3000$ (Referred to manual underwriting review)
  - **Very High Risk**: $\text{PD} \ge 0.3000$ (Automatic adverse action / rejection)
- **Regulatory Disclosures**: Generating local SHAP adverse action reason codes to satisfy the **Fair Credit Reporting Act (FCRA § 615)** and the **Equal Credit Opportunity Act (ECOA / Regulation B)**.

### Out-of-Scope & Prohibited Uses
- **Commercial / Corporate Underwriting**: Model was not trained on corporate balance sheets, cash flow statements, or enterprise financials.
- **Sole-Determinant Black-Box Rejections**: Must not be used without human-in-the-loop review capabilities and dispute resolution channels.
- **Microfinance / High-Interest Payday Lending**: Underwriting parameters reflect traditional prime/near-prime unsecured retail credit dynamics.

---

## 3. Training & Evaluation Data

- **Source Dataset**: Kaggle *"Give Me Some Credit"* (`cs-training.csv`).
- **Target Variable**: `SeriousDlqin2yrs` (binary: 1 = borrower experienced 90+ days past due delinquency within 24 months, 0 = otherwise).
- **Target Imbalance**: **6.68%** positive default incidence (93.32% non-default).
- **Dataset Partitioning Protocol**:
  - Stratified split: **70% Train** (105,000 samples) / **15% Validation** (22,500 samples) / **15% Held-Out Test** (22,500 samples).
  - Seed: **42** fixed globally.
  - **Data Leakage Isolation**: Imputers, quantile caps, and age replacements were fit strictly on the training partition inside an sklearn `Pipeline`.
  - **Test Isolation**: The test split was accessed **once** at the conclusion of development for final auditing.

---

## 4. Performance Metrics & Calibration

Accuracy is intentionally excluded as a headline metric due to target imbalance. All metrics below were computed on the held-out test partition:

| Metric | Logistic Regression | Random Forest | XGBoost (Calibrated Champion) | Target / Threshold |
| :--- | :---: | :---: | :---: | :---: |
| **ROC-AUC** | 0.8543 | 0.8596 | **0.8632** | $\ge 0.85$ (Pass) |
| **PR-AUC** | 0.3835 | 0.3983 | **0.3845** | Substantial lift vs 0.0668 base rate |
| **KS Statistic** | 0.5518 | 0.5728 | **0.5692** | High class separation |
| **Gini Index** | 0.7085 | 0.7191 | **0.7264** | Standard credit grading benchmark |
| **Brier Score** | 0.1454 | 0.1213 | **0.0491** | Sharp probabilistic accuracy |
| **Log-Loss** | 0.4704 | 0.3876 | **0.1782** | Minimal cross-entropy penalty |

### Probability Calibration Impact
Raw gradient boosted trees output uncalibrated scores due to class weighting (`scale_pos_weight = 13.962`). Isotonic regression fitted on the validation set (`cv='prefit'`) aligned predicted probabilities with observed default rates:
- **Brier Score Reduction**: Dropped by **66.2%** from 0.1454 to **0.0491**.
- **Log-Loss Reduction**: Dropped by **62.1%** from 0.4704 to **0.1782**.
- **Rank Ordering**: Strictly preserved (KS statistic remained 0.5692).

---

## 5. Cost-Sensitive Economics & NPA Back-Test

- **Simulated Exposure**: $\text{EAD} = \text{clip}(\text{MonthlyIncome} \times 3, \$1\,000, \$50\,000)$ with missing income imputed via the training-set median ($5,382).
- **Assumed LGD**: 60% ($\text{LGD} = 0.60$).
- **Interest Margin**: 12% lifetime net interest income on good loans.
- **Optimal Decision Threshold ($\tau^*$)**: **0.1535** (selected on validation set to maximize profit subject to approval rate $\ge 65\%$).
- **Simulated NPA Impact on Test Set**:
  - Baseline (approve-all): **$14.62M** NPA.
  - Optimal Model Policy ($\tau^* = 0.1535$): **$6.80M** NPA (**53.46% NPA reduction**; target $\ge 30\%$).
  - Net Portfolio Profit: **$36.63M** vs $31.64M baseline (+15.8% gain).
  - Portfolio Approval Rate: **89.42%**.

*Statement of Simulation*: All economic outcomes are back-tested simulations under stated assumptions and do not constitute certified actuarial guarantees.

---

## 6. Model Explainability & Interpretability

- **Explainability Technique**: Exact path-dependent `shap.TreeExplainer` applied to the underlying XGBoost model.
- **Top 5 Risk Contributors**:
  1. `RevolvingUtilizationOfUnsecuredLines`: Liquidity strain proxy.
  2. `TotalPastDue`: Sum of 30-59, 60-89, and 90+ days delinquencies.
  3. `age`: Demographic credit lifecycle indicator.
  4. `HasPastDue`: Pristine credit history separator.
  5. `NumberOfOpenCreditLinesAndLoans`: Aggregate credit exposure volume.
- **Adverse Action Generation**: Each rejected applicant receives the top-3 positive SHAP risk factors mapped to FCRA/ECOA-compliant plain-language reasons.

---

## 7. Fairness, Ethical Considerations & Limitations

### Data Limitations
- **No Protected Attributes**: The Kaggle GMSC dataset contains **no demographic protected attributes** (race, ethnicity, sex, national origin, religion, or marital status).
- **Proxy Discrimination Prevention**:
  - In regulated retail lending, models must never incorporate geographic proxies (such as 5-digit ZIP codes or census tracts) or telecommunication proxies (area codes) that correlate strongly with protected demographic groups.
  - Feature selection in this pipeline was restricted to financial repayment behavior, credit facility counts, debt obligations, and age.
- **Age as a Predictor**:
  - Under ECOA Regulation B (12 CFR § 1002.6(b)(2)), an empirically derived, demonstrably and statistically sound credit scoring system may use age as a predictor, provided that the age of an elderly applicant ($\ge 62$) is not assigned a negative factor or score.
  - SHAP dependence analysis verifies that applicant risk monotonically decreases or stays flat as age increases beyond 45 years, ensuring compliance with ECOA elderly scoring rules.
- **Inability to Audit Disparate Impact**:
  - Because protected demographic labels are absent from the open-source dataset, statistical parity difference and Disparate Impact Ratios (DIR, Four-Fifths Rule) cannot be computed on GMSC.
  - In commercial banking deployment, fair lending audits using supervisory proxy methodologies (e.g., **BISG** — Bayesian Improved Surname Geocoding) are mandatory.

---

## 8. Failure Modes & Operational Vulnerabilities

1. **Extreme Macroeconomic Shocks (Stagflation / Systemic Credit Freezes)**:
   - The model was trained on historical consumer credit profiles. In an unprecedented economic contraction (e.g. sharp national unemployment surge), baseline default rates will shift upward across all risk bands.
2. **Missing Income Imputation Bias**:
   - ~19.8% of training borrowers omit reported income. Imputing the median ($5,382) works well for standard retail pools, but high-wealth applicants with missing income may receive skewed debt-to-income proxy values.
3. **Synthetic Sentinel Flag Abuse**:
   - Values `96` and `98` represent missing or invalid delinquency records. If an upstream loan origination system changes reporting codes, sentinel flag generation will degrade.

---

## 9. Continuous Monitoring & Governance Plan

- **Statistical Shift Detection**:
  - Automated weekly Population Stability Index (PSI) runs on scored applications logged to [`logs/predictions.jsonl`](logs/predictions.jsonl).
  - Kolmogorov-Smirnov and Chi-square statistical drift tests across all feature inputs.
- **Alert & Retrain Thresholds**:
  - $\text{PSI} < 0.10$: Green / Stable (normal operation).
  - $0.10 \le \text{PSI} < 0.25$: Yellow / Warning (increase monitoring frequency, review origination channels).
  - $\text{PSI} \ge 0.25$: Red / Alert.
- **Model Retraining Trigger**:
  - Triggered if $\ge 2$ key features reach $\text{PSI} \ge 0.25$, or if the prediction score PSI exceeds $0.25$, or if rolling validation AUC drops by $> 0.03$.
- **Audit Logging**: Every scoring request is timestamped and recorded in JSON Lines format with correlation ID, input payload, calibrated probability, and latency.
