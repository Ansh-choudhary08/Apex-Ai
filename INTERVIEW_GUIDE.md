# Apex AI · Interview and learning guide

Start with [the setup guide](README.md). Use the explanations here to practice, then close this file and explain the project in your own words. Only claim work you actually did and can demonstrate. If a tool helped generate or debug the implementation, describe how you verified it.

## 1. What problem does the project solve?

Imagine a spreadsheet with one row per person. Ten columns describe credit usage, income, age, household size and payment history. An eleventh column records whether serious delinquency occurred within two years. Given a new row without that last column, can we estimate the chance that the answer would be yes?

That is **supervised binary classification**. Supervised means the historical examples include answers. Binary means the answer is either 0 or 1. The model produces a probability. A separate piece of application code compares that probability with thresholds to produce a simulated action.

| Term | Meaning in Apex |
| --- | --- |
| Observation | One row in `cs-training.csv` |
| Feature or X | An input such as age, debt ratio or a late payment count |
| Target or y | `SeriousDlqin2yrs`, with 1 for the event and 0 otherwise |
| Fit | Learn values or rules from examples, such as a median or a tree split |
| Transform | Apply learned preprocessing to another set of rows |
| Inference | Use a fitted model to score a new row |
| Parameter | A learned value such as a regression coefficient |
| Hyperparameter | A setting chosen before fitting, such as the maximum tree depth |
| Generalization | Performance on previously unseen examples |
| Artifact | A saved output such as a fitted pipeline, plot or CSV |

## 2. What to say in an interview

### 30-second introduction

> Apex AI is a credit risk simulator. It uses 150,000 historical records to estimate the probability of serious delinquency within two years. The project compares three classifiers, calibrates the XGBoost scores and exposes predictions through FastAPI and a dashboard. The reference run achieved a test ROC-AUC of 0.8615. The part I would highlight is the separation between the probability model and the policy that converts a score into a simulated action.

### Two-minute walkthrough

> The dataset has an imbalance problem. Only about 6.7% of records have the positive outcome, so a model that predicted zero for everyone would look about 93% accurate while missing every positive case. That is why I look at ranking, positive-class performance and probability quality separately.
>
> The pipeline removes an export index, checks the data and creates stratified training, validation and test splits. It flags unusual late-payment codes, handles missing income and creates features such as total late payments. I can trace those steps through the same saved pipeline used for serving.
>
> Logistic regression is the linear baseline. Random forest averages trees, and XGBoost builds trees sequentially to improve earlier predictions. Optuna evaluates settings using five training folds. The quick run evaluates only one configuration. Early stopping uses validation performance, and isotonic calibration maps the scores to estimated event probabilities.
>
> On the test data, calibrated XGBoost led on ROC-AUC and Brier score. Random forest achieved better average precision. That trade-off is important because different metrics answer different questions.
>
> A separate simulation selects a cutoff on validation data and then measures the fixed policy on test data. The dataset lacks actual exposure amounts, so the financial outputs are hypothetical. The web interface displays the estimated probability and positive SHAP contributions. Docker trains its own models during the build. Before real use I would need newer independent data, subgroup testing, operational controls and human review.

### A concrete debugging story

Use this example once you have reproduced it. Explain which parts you investigated personally.

- **Situation** — The original model card claimed that the threshold came from validation. The implementation swept cutoffs using test labels.
- **Problem** — Picking the most profitable cutoff from the same cases used to report performance can favor a lucky result.
- **Correction** — In [npa_simulation.py](src/models/npa_simulation.py), follow the validation sweep through `select_optimal_cutoff`. The test file is read after selection. Only one policy row is written for test.
- **Evidence** — Compare [the validation sweep](reports/npa_cutoff_sweep.csv) with [the test row](reports/npa_test_policy.csv). The selected cutoff is 0.1436. The old experiment already inspected this historical test set, so a genuinely fresh external sample is still needed.
- **Follow-up** — Validation also serves early stopping and calibration. With more data, separate those stages or use out-of-fold estimates. Never keep changing the model to improve a known test result.

## 3. Architecture you should be able to draw

```text
CSV → checks → stratified split
  train → preprocessing → three classifiers → XGBoost
  validation → early stopping → calibration → policy selection
  test → final model metrics and fixed-policy simulation

Browser → FastAPI → schema validation → saved pipeline → calibrated score
                                       ├─ policy → action and risk band
                                       └─ tree explainer → positive contributions
Separately, training data + shifted sample → drift report
```

**Trace a real request.** In [index.html](src/api/static/index.html), the form divides the utilization percentage by 100. [schemas.py](src/api/schemas.py) checks the request and translates field names. [main.py](src/api/main.py) loads the predictor when the service starts. [predictor.py](src/api/predictor.py) scores a DataFrame, assigns a band and optionally computes SHAP values. A single prediction uses the batch path with one record. The response returns as JSON. Editing a field invalidates the old dashboard result.

### Why each technology is here

| Technology | Why it fits | What to demonstrate |
| --- | --- | --- |
| Python 3.11 | One language for data preparation, training, tests and serving | Create a virtual environment and run a module with `-m` |
| pandas and NumPy | Named tabular columns and efficient numeric arrays | Read a CSV, count missing values and compute a label mean |
| PyArrow and Parquet | Typed columnar files for repeated training reads | Open `data/processed/train.parquet` and inspect types |
| scikit-learn | Common estimator API, pipelines, cross-validation and metrics | Explain `fit`, `transform` and `predict_proba` |
| Logistic regression | Simple linear relationship in log-odds, useful baseline | Explain coefficients, scaling and the sigmoid |
| Random forest | Combines many independently fitted trees to reduce variance | Explain bootstrapping and feature sampling |
| XGBoost | Learns nonlinear interactions with sequential boosted trees | Explain learning rate, tree depth and early stopping |
| Optuna | Automates evaluating hyperparameter choices against a metric | Contrast one trial with a multi-trial search |
| Isotonic calibration | Learns a non-decreasing score-to-probability mapping | Explain why a ranking can be good while probabilities are poor |
| SHAP TreeExplainer | Breaks a tree score into feature contributions | Explain one row versus global mean absolute contributions |
| SciPy and Matplotlib | Distribution tests and diagnostic plots | Open the drift chart and identify shifted features |
| FastAPI, Pydantic, Uvicorn | HTTP routes, input checks, generated API docs and serving process | Send a valid request and an invalid one returning 422 |
| HTML, CSS and JavaScript | Responsive form served by the API with no separate frontend build | Explain how `fetch` sends JSON and renders results |
| Joblib and YAML | Persist fitted Python objects and configure paths and policies | Find the calibrated model and decision threshold |
| Pytest, Ruff and GitHub Actions | Automated checks for behavior and code quality | Run a single test, explain its assertion and read the CI workflow |
| Docker and Compose | Package Python and system dependencies with CPU-trained artifacts | Explain build stages, loopback port mapping and health checks |

## 4. Understand the data and model

### What changed between the raw row and the model?

- There are 150,000 rows, 10,026 positives and 139,974 negatives. A 70/15/15 split gives 105,000 training rows and 22,500 each for validation and test. Stratification keeps event rates similar. Seed 42 makes the split repeatable.
- Roughly 19.82% of income values and 2.62% of dependent counts are missing. Training medians fill missing numeric values. A flag preserves whether income was missing.
- Codes 96 and 98 in three late-payment columns are treated as special values. The pipeline flags them before replacing them. One invalid historical age is repaired with the training median. The API rejects new ages below 18.
- The 99th-percentile caps for utilization and debt ratio limit extreme inputs. Learn these limits from training rows. Fitting on all rows would expose future distributions.
- Ten raw features become eighteen through three special-value flags and five engineered features. Read [transformers.py](src/features/transformers.py). The five are `HasMissingIncome`, `TotalPastDue`, `HasPastDue`, `IncomePerDependent` and `DebtToIncomeProxy`. The last one divides an existing ratio by income plus one. Treat it as a heuristic and test whether removing it improves generalization.
- A preprocessor fitted on the training split is saved with the final classifier. During tuning, cross-validation clones and fits preprocessing inside each training fold. This keeps held-out folds out of the learned medians and caps.

### Learn the algorithms in this order

1. **Logistic regression.** Multiply each feature by a coefficient, sum them with an intercept and apply `1 / (1 + exp(-z))`. The result is between 0 and 1. Regularization discourages excessively large coefficients.
2. **Decision tree.** Each split asks a question about a feature. Following the answers reaches a leaf. A very deep tree may memorize training examples.
3. **Random forest.** Fit trees on different resamples and feature subsets. Average their probability estimates. This often makes predictions less sensitive to any one tree.
4. **Gradient boosting.** Each new tree uses loss gradients to improve the current ensemble. Learning rate controls each step. Early stopping halts training when validation performance stops improving.
5. **Class weighting.** The positive class receives greater weight during fitting. XGBoost uses roughly 14 negatives per positive. This changes the loss and can distort raw probabilities.
6. **Calibration.** For many examples assigned about 10% risk, a well-calibrated model should observe about 10% events. Isotonic calibration learns a monotonic step function. It can tie previously distinct scores and overfit on small samples.

### Metrics without jargon

| Metric | Question it answers | Reference result |
| --- | --- | --- |
| ROC-AUC | How often does a random positive rank above a random negative, allowing half credit for ties? | 0.8615 for calibrated XGBoost |
| Precision | Of the flagged cases, how many were positive? | 892 / 2,640 ≈ 33.8% |
| Recall | Of all positives, how many were flagged? | 892 / 1,504 ≈ 59.3% |
| Average precision | How well does precision hold up as we seek more positives across thresholds? | 0.3798 for calibrated XGBoost versus 0.3983 for random forest |
| Brier score | What is the mean squared error between probabilities and 0/1 outcomes? | 0.0494, lower is better |
| Log loss | How costly are wrong, very confident predictions? | 0.1793, lower is better |
| KS | What is the largest separation between the two cumulative score distributions? | 0.5649 |
| Gini | How far is ranking above chance on a rescaled AUC scale? | 2 × AUC − 1 ≈ 0.7229 |

For precision and recall, **flagged** means a score of at least 14.36%, including both review and reject. The counts come from the reference test report and 1,504 observed test positives. At this cutoff the confusion matrix is:

| Observed outcome | Flagged | Below cutoff |
| --- | ---: | ---: |
| Serious delinquency | 892 true positives | 612 false negatives |
| No serious delinquency | 1,748 false positives | 19,248 true negatives |

Try deriving all four numbers from the CSV. An interviewer may ask how 86% AUC can coexist with 34% precision. AUC compares rankings across thresholds. Precision depends on the chosen threshold and the low base rate.

**Check a simple baseline.** A constant probability of 0.06684 has Brier score near `p × (1 − p) = 0.0624` on a sample with that prevalence. The reference calibrated score is lower. Comparing it only with the two uncalibrated, weighted baselines would exaggerate what we know about the algorithms themselves.

### Why the simulated loss is only an illustration

The dataset lacks actual loan exposure. The simulation uses three times monthly income, clipped between $1,000 and $50,000, with missing income replaced by the training median. It assumes a 60% loss given default and a 12% margin for approved non-events. A hypothetical $10,000 exposure contributes $1,200 for a good outcome or a $6,000 loss for a default. Non-approved rows contribute zero.

The project calls the summed simulated loss `npa_usd`. This is a loss proxy. It does not measure actual non-performing asset balances. The simulation searches validation cutoffs for the highest modeled profit subject to at least 65% approval. The fixed test policy approved 88.27% and gave 55.67% lower modeled loss than approving every row. Never present that as real money saved.

### SHAP and monitoring

**Local explanation** means the contribution for one row. **Global importance** averages absolute contributions across a sample. In the [reference ranking](reports/feature_importance_note.md), total late payments and revolving utilization were largest. A positive contribution raises raw log-odds relative to the model baseline. Calibration happens separately. Contributions do not add directly to the final probability. Related features can share credit.

**Drift** means a distribution has changed. Population Stability Index compares proportions in reference and current bins. The project also uses statistical tests such as Kolmogorov–Smirnov. A deliberate shift triggered alerts for age, debt ratio and 30–59 day late counts. A drift alert calls for investigation. Only newly observed outcomes can tell us whether ranking or calibration actually worsened. This demo runs offline and does not automatically retrain.

## 5. Learn from zero

Use these milestones in order. Spend longer on a topic if you cannot do the exercise without copying. The links lead to source material, while the exercises use this project.

| Stage | Learn | Practical checkpoint |
| --- | --- | --- |
| 1. Python and terminal | [Python tutorial](https://docs.python.org/3/tutorial/), functions, dictionaries, loops, imports, classes, exceptions and virtual environments | Read one applicant dictionary and write a function that validates its fields |
| 2. Data handling | [NumPy basics](https://numpy.org/doc/stable/user/absolute_beginners.html) and [pandas tutorials](https://pandas.pydata.org/docs/getting_started/intro_tutorials/index.html) | Calculate shape, event rate, missingness and a median from the CSV |
| 3. Math foundations | [Google ML Crash Course](https://developers.google.com/machine-learning/crash-course), fractions, conditional probability, mean, variance, vectors, log-odds, gradients and loss | Explain why a 93.3% accurate classifier can be useless |
| 4. First classifier | [scikit-learn getting started](https://scikit-learn.org/stable/getting_started.html) | Fit a small logistic regression on training data and score validation rows |
| 5. Evaluation | [Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html), [cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html) and [leakage pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) | Draw the confusion matrix and move a threshold using validation rows only |
| 6. Tree ensembles | [Boosted trees](https://xgboost.readthedocs.io/en/stable/tutorials/model.html) and [Optuna introduction](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/001_first.html) | Explain bagging versus boosting. Read one Optuna trial and find what it optimized |
| 7. Probabilities and explanations | [Calibration guide](https://scikit-learn.org/stable/modules/calibration.html) and [SHAP documentation](https://shap.readthedocs.io/en/latest/) | Explain the reliability curve and why a SHAP value of +0.5 is not a 50-point increase |
| 8. APIs | [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/) | Run single and batch calls. Send invalid input and explain the 422 response |
| 9. Testing and packaging | [Pytest introduction](https://docs.pytest.org/en/stable/getting-started.html), [Docker basics](https://docs.docker.com/get-started/) and [Git book](https://git-scm.com/book/en/v2) | Add a test, build the container, read its logs and show that it becomes healthy |
| 10. ML operations | [Drift implementation](src/monitoring/drift_report.py) and [model card](MODEL_CARD.md) | Explain one alert, one data limitation and what you would monitor after deployment |

### Your first hands-on ML exercise

After local setup, save this as `practice.py` in the project root and run it with the project interpreter. This small exercise leaves the project artifacts untouched.

```python
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

train = pd.read_parquet("data/processed/train.parquet")
val = pd.read_parquet("data/processed/val.parquet")
target = "SeriousDlqin2yrs"
columns = ["age", "MonthlyIncome", "NumberOfOpenCreditLinesAndLoans"]

print(train.shape, train[target].mean())
print(train[columns].isna().mean())
model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                      LogisticRegression(max_iter=1000))
model.fit(train[columns], train[target])
probability = model.predict_proba(val[columns])[:, 1]
print("Validation AUC", roc_auc_score(val[target], probability))
for cutoff in (0.05, 0.10, 0.20):
    print(cutoff, "fraction flagged", (probability >= cutoff).mean())
```

Predict what will happen to the fraction flagged as the cutoff rises, then run the code. Explain why `[:, 1]` selects the event probability. Add one feature and compare validation AUC. Leave the test set alone while experimenting.

## 6. Interview questions worth rehearsing

**Why use a model instead of a fixed rule?** A model can learn interactions from labeled examples. Rules still have a place in policy. In this demo they map a probability to a simulated action.

**Why use XGBoost if random forest wins on average precision?** The reference XGBoost model ranks cases well and has the best measured probability error. For a task focused on the very highest-risk cases, I would also calibrate random forest and compare both at the same review capacity.

**Why does a high AUC fail to prove readiness?** It says little about calibration, a particular cutoff, subgroup errors or performance on a future population.

**Would you deploy this for real credit decisions?** No. Age is a feature, data is historical, outcomes are proxies and subgroup performance needs review. A real system would need independent validation, governance, monitored human review and secure handling of sensitive records.

**What can break in deployment?** An incompatible dependency, missing model, changed feature order, invalid request or shifted input distribution. Explain how the pinned environment, bootstrap process, schema, readiness checks, tests and drift reports help detect different failures.

**Why can local and Docker scores differ?** The two environments train independently. Package builds, numerical libraries and hardware can affect fitted trees. For a controlled release, train once and deploy the same reviewed, versioned artifact everywhere.

**What would you change next?** Use separate calibration and policy data, evaluate time-based generalization, compare equally calibrated models, measure subgroup errors with confidence intervals and track model versions independently of application versions.

## 7. Resume readiness

Before listing this as an ML project, make sure you can do these without a script.

- [ ] Run it from a clean checkout locally and with Docker.
- [ ] Explain the target, inputs, missing values, label imbalance and split.
- [ ] Train the small practice classifier and explain every line.
- [ ] Compare the three models and explain why the winner depends on the metric.
- [ ] Calculate precision and recall, then explain calibration and leakage.
- [ ] Show where an API request becomes a prediction and what the SHAP numbers mean.
- [ ] Write one test yourself and explain a defect it would catch.
- [ ] Describe which parts you authored, what you adapted, what assistance you used and how you checked the output.

### Resume wording

Use only the lines that reflect your own work. If your contribution was mostly integration, lead with that.

- Integrated a calibrated XGBoost model into a FastAPI credit risk simulator with single and batch inference, SHAP explanations and a responsive dashboard.
- Evaluated three classifiers on 150,000 historical records with stratified splits. The reference calibrated model achieved 0.8615 test ROC-AUC and a 0.0494 Brier score.
- Automated CPU training and container readiness checks with Docker and GitHub Actions, with regression tests for prediction consistency and threshold selection.

Avoid claims of real financial savings, regulatory approval, live bank deployment or 86% accuracy. Keep a small change you personally implemented ready to discuss.
