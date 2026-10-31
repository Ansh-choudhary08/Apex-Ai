# Credit Risk Feature Importance & SHAP Interpretability Note

**Model Analyzed**: XGBoost Champion (Early-Stopping Iteration 292, Validation AUC = 0.8707)  
**Methodology**: TreeExplainer (exact path-dependent SHAP values on validation partition)

---

## 1. Top Feature Importance Ranking (Mean |SHAP|)

| Rank | Feature | Mean |SHAP| Impact | Underwriting Domain Rationale |
| :---: | :--- | :---: | :--- |
| **1** | `RevolvingUtilizationOfUnsecuredLines` | **0.7425** | Primary liquidity / leverage proxy. High utilization on revolving credit cards indicates cash-flow distress. |
| **2** | `TotalPastDue` | **0.4858** | Cumulative historical delinquency indicator. Past repayment behavior is the strongest predictor of future default. |
| **3** | `age` | **0.2126** | Age profile. Younger borrowers statistically experience higher employment volatility and have thinner credit files. |
| **4** | `HasPastDue` | **0.2082** | Binary delinquency flag. Differentiates pristine credit files from any historical blemish. |
| **5** | `NumberOfOpenCreditLinesAndLoans` | **0.1504** | Total credit lines. Reflects exposure breadth and overall borrowing activity. |

---

## 2. Domain Sensibility Assessment

Does the XGBoost model's feature prioritization align with established retail credit underwriting logic? **Yes, strongly.**

1. **Revolving Line Utilization (`RevolvingUtilizationOfUnsecuredLines`)**:
   - In standard credit scoring (e.g., FICO / VantageScore), credit utilization carries ~30% of total score weight.
   - The SHAP beeswarm shows an abrupt upward inflection once utilization exceeds 0.50–0.80, accurately capturing liquidity distress.

2. **Delinquency Metrics (`TotalPastDue`, `HasPastDue`, `NumberOfTimes90DaysLate`)**:
   - Severe late payments (90+ days) and aggregate delinquency counts push SHAP values strongly positive (increasing default log-odds).
   - Borrowers with zero past-due occurrences receive consistently negative SHAP adjustments (protective / prime tier credit).

3. **Demographic and Debt Burden Factors (`age`, `DebtRatio`, `IncomePerDependent`)**:
   - SHAP dependence plots confirm monotonicity: higher debt burden and lower income-per-dependent push default probability upwards.
   - Older borrowers exhibit lower default log-odds, stabilizing after age ~45–50.

---

## 3. Regulatory Compliance: Adverse Action Reason Codes

Under the **Fair Credit Reporting Act (FCRA § 615)** and the **Equal Credit Opportunity Act (ECOA / Regulation B)**, lenders rejecting or adverse-actioning an applicant must disclose the top key factors that adversely affected the credit score.

Using `get_reason_codes(row, top_k=3)`, each rejected applicant is provided human-readable, auditable reason codes derived from their individual positive SHAP contributions (e.g., *"High credit line utilization on revolving unsecured accounts"* or *"History of 90+ day late payments"*), ensuring compliance with model explainability mandates.
