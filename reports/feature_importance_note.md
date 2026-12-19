# XGBoost feature importance

Mean absolute SHAP values on the validation sample measure average impact on the raw model score in log-odds. They do not show direction or causation.

| Rank | Feature | Mean absolute SHAP |
| ---: | --- | ---: |
| 1 | TotalPastDue | 0.7106 |
| 2 | RevolvingUtilizationOfUnsecuredLines | 0.7082 |
| 3 | age | 0.1974 |
| 4 | NumberOfOpenCreditLinesAndLoans | 0.1395 |
| 5 | HasPastDue | 0.1347 |
| 6 | DebtRatio | 0.1030 |
| 7 | NumberOfTimes90DaysLate | 0.0863 |
| 8 | NumberRealEstateLoansOrLines | 0.0794 |
| 9 | DebtToIncomeProxy | 0.0759 |
| 10 | MonthlyIncome | 0.0635 |
| 11 | IncomePerDependent | 0.0472 |
| 12 | NumberOfTime30-59DaysPastDueNotWorse | 0.0379 |
| 13 | HasMissingIncome | 0.0263 |
| 14 | NumberOfTime60-89DaysPastDueNotWorse | 0.0261 |
| 15 | NumberOfDependents | 0.0124 |
| 16 | NumberOfTime30-59DaysPastDueNotWorse__sentinel_flag | 0.0095 |
| 17 | NumberOfTimes90DaysLate__sentinel_flag | 0.0010 |
| 18 | NumberOfTime60-89DaysPastDueNotWorse__sentinel_flag | 0.0004 |
