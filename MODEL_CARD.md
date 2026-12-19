# Apex AI model card

**Intended use** — Reproducible demonstration of probability estimation, calibration, explanation and simulated decision policies. Use fictional inputs. The service has not been validated for real lending, consumer notices, financial forecasts or automated decisions affecting people.

## Data and target

The [Give Me Some Credit training dataset](https://www.kaggle.com/c/GiveMeSomeCredit/data) has 150,000 historical rows. The target `SeriousDlqin2yrs` represents serious delinquency within two years. It is used as a default proxy. The CSV omits actual principal, realized loss and review outcomes.

| Partition | Rows | Positive outcomes | Role |
| --- | ---: | ---: | --- |
| Training | 105,000 | 7,018 | Learn preprocessing, tune on training folds and fit models |
| Validation | 22,500 | 1,504 | Early stopping, isotonic calibration and policy selection |
| Test | 22,500 | 1,504 | Report model metrics and the fixed policy |

The split is stratified with seed 42. It does not simulate deployment on a later time period. The historical test sample was inspected in earlier project versions. Results from this corrected pipeline still need independent confirmation on new data.

## Training and scoring

Run `python -m src.bootstrap --trials 1 --reports` with the [local setup](README.md#run-locally) to reproduce the reference experiment. The quick budget evaluates one Optuna configuration with five folds. It provides no evidence of superiority over other hyperparameters. Larger budgets are supported.

The input contains age, income, dependents, revolving utilization, debt ratio, open credit lines, real estate loans and three delinquency counts. The fitted pipeline adds three sentinel flags and five engineered features. It uses training statistics for caps and imputation. The API validates age and numeric ranges. The estimator uses class weighting and early stopping. The fitted isotonic calibrator maps model scores to probabilities.

## Reference test results

| Estimator | ROC-AUC | Average precision | Brier | Log loss |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.8543 | 0.3835 | 0.1454 | 0.4704 |
| Random forest | 0.8596 | 0.3983 | 0.1213 | 0.3876 |
| Calibrated XGBoost | 0.8615 | 0.3798 | 0.0494 | 0.1793 |

See [full test results](reports/final_test_metrics.csv). Random forest leads on average precision. Only XGBoost received post-training calibration. The validation reliability plot reuses calibration data, so it is a fit diagnostic. The test Brier score measures probability error on separate rows.

## Policy simulation

The [validation sweep](reports/npa_cutoff_sweep.csv) maximizes simulated profit subject to a minimum 65% approval fraction. The threshold is frozen before evaluating test rows. The reference run selects **0.1436**. The demo API uses that fixed setting and a separate review boundary of **0.30**. Rerunning experiments never changes the API policy automatically.

| Assumption or result | Value |
| --- | --- |
| Exposure proxy | Three times monthly income, bounded to $1,000–$50,000, with training median for missing income |
| Loss given default | 60% of exposure, with [40% and 80% sensitivity checks](reports/npa_lgd_sensitivity.csv) |
| Revenue proxy | 12% of exposure for approved non-events |
| Approve-all loss proxy | $14,651,602.20 |
| Approved at fixed threshold | 19,860 including 612 positive outcomes |
| Fixed-threshold loss proxy | $6,495,720.00 |
| Simulated relative reduction | 55.67% |

The [test row](reports/npa_test_policy.csv) treats all non-approved rows as generating zero profit or loss. Its `npa_usd` field measures modeled loss. It cannot quantify actual non-performing asset balances, realized savings or the impact of human review.

## Explanation, monitoring and limits

- [SHAP results](reports/feature_importance_note.md) describe the base tree score in log-odds before calibration. Related features can share importance. Contributions cannot establish a cause, guarantee a change in outcome or support formal adverse-action notices.
- [Drift results](reports/drift/psi_report_simulated_shift.csv) use an intentionally shifted sample. Alerts on three key features demonstrate the offline checks. No live population is being monitored.
- Age is used directly. The model may reproduce historical inequities or rely on proxies. Neither overall AUC nor the absence of a column demonstrates fairness. Subgroup performance and uncertainty require separate evaluation.
- Training and calibration depend on historical class proportions. Changes in data quality, population or economic conditions can alter probability reliability. Missing-value patterns and extreme inputs deserve separate monitoring.
- Model version `1.0.0` is a configured label. It is not a unique identifier for a retraining run. Local and container builds train independently. See the [release checklist](TASKS.md) before considering broader use.
