# Apex Underwrite AI

A browser-based credit risk simulator with a Python training pipeline, a FastAPI service and model explanations. Start with a fictional profile, change one field and inspect how the estimated probability of serious delinquency changes over a two-year horizon.

[Run locally](#run-locally) · [Run with Docker](#run-with-docker) · [Use the dashboard](#use-the-dashboard) · [Call the API](#call-the-api) · [Model card](MODEL_CARD.md) · [Interview and learning guide](INTERVIEW_GUIDE.md)

![Apex dashboard showing an example assessment, probability gauge and SHAP contributions](docs/dashboard.png)

> This is an educational portfolio project. Use fictional inputs only. The simulated labels are unsuitable for real lending, and SHAP explanations do not establish causality or regulatory compliance.

## Start here

You need Git and either **Python 3.11** or **Docker with Compose v2**. The first installation needs internet access. The repository includes the training CSV. Both routes create their own model artifacts, so you can start from a fresh clone.

```sh
git clone https://github.com/Ansh-choudhary08/Apex-Ai.git
cd Apex-Ai
```

Already have the code? Open a terminal in the directory containing `pyproject.toml` and `docker-compose.yml`. Run every command from that directory. The folder name can differ from the GitHub name.

## Run locally

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 -m src.bootstrap --trials 1 --reports
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

If the Python launcher is missing, use `python -m venv .venv` after confirming `python --version` shows 3.11. The explicit path above works without running an activation script.

### macOS or Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m src.bootstrap --trials 1 --reports
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

On macOS, install OpenMP with `brew install libomp` if XGBoost reports a missing `libomp.dylib`. On Debian or Ubuntu, a missing `libgomp.so.1` requires the `libgomp1` package.

Open [the simulator](http://127.0.0.1:8000/) once Uvicorn reports startup complete. Stop it with **Ctrl+C**. On later runs, only repeat the Uvicorn command using the same environment.

**What gets built?** Bootstrap validates the dataset, writes Parquet splits, fits preprocessors, trains three models and calibrates XGBoost. `--reports` also generates validation metrics, a test evaluation, SHAP plots and a simulated drift report. Omit it for a quicker dashboard-only setup. Rebuilding overwrites generated models and reports. Stop the server first and restart it afterward.

## Run with Docker

Start Docker Desktop in Linux container mode or use Docker Engine with the Compose plugin. No host Python environment is needed.

```sh
docker compose up --build -d --wait
docker compose ps
docker compose logs --tail 50 scoring-api
```

Open [the dashboard](http://127.0.0.1:8000/) or [health check](http://127.0.0.1:8000/health). The first build downloads Python packages and trains models on CPU. Later builds reuse unchanged layers. If your Compose version lacks `--wait`, omit it and check `docker compose ps` until the service is healthy.

```sh
# Follow logs. Ctrl+C stops log streaming.
docker compose logs -f scoring-api

# Stop and remove this project's container and network.
docker compose down

# Start the built image again.
docker compose up -d --wait
```

To change the host port or tuning budget, set `APEX_PORT` or `TRIALS` before building. The defaults are `8000` and `1`. Example overrides for a single shell session follow.

```powershell
# PowerShell
$env:APEX_PORT = "8080"
$env:TRIALS = "5"
docker compose up -d --build --wait
```

```bash
# macOS or Linux
APEX_PORT=8080 TRIALS=5 docker compose up -d --build --wait
```

Use [port 8080](http://127.0.0.1:8080/) with those overrides. Use only one server per port.

**Docker without Compose**

```sh
docker build -f docker/Dockerfile --build-arg TRIALS=1 -t apex-ai:local .
docker run --rm -p 127.0.0.1:8000:8000 apex-ai:local
```

The multi-stage build trains from the bundled CSV, then copies serving models into the non-root runtime image. Host model files, personal logs, virtual environments and training rows are excluded from the runtime image. Compose binds the published port to loopback. Container audit logs are ephemeral. Use local training for reports you want to keep.

## Use the dashboard

1. Open [Apex](http://127.0.0.1:8000/) and wait for **Model online**.
2. Choose **Steady payments**, **High utilization** or **Missed payments**. Click **Run assessment**.
3. Read the probability, risk band and simulated action. Positive SHAP values identify features that raised the underlying tree score relative to its baseline. They are in log-odds, so adding them to the displayed probability would be incorrect.
4. Change a single field and score again. Edits clear the previous result. **Reset** restores the first sample.
5. Try leaving income or dependents blank to exercise missing-value handling.

The form takes revolving utilization in percent. Enter `35` for 35%. The API expects `0.35`. Debt ratio is a decimal in both interfaces.

| Calibrated probability | Band | Demo action |
| --- | --- | --- |
| Below 5% | Low | Approve |
| 5% to below 14.36% | Medium | Approve |
| 14.36% to below 30% | High | Manual review |
| 30% and above | Very high | Reject |

The reference threshold comes from the one-trial validation sweep. The review boundary is a separate demo setting. See [config.yaml](configs/config.yaml). Training does not silently change the API policy. A different run can produce different scores and cutoffs.

## Call the API

Open [Swagger UI](http://127.0.0.1:8000/docs), expand **POST /predict**, select **Try it out**, set `explain` to `true` and execute the provided example. [OpenAPI JSON](http://127.0.0.1:8000/openapi.json) provides the machine-readable schema.

| Method | Route | Purpose |
| --- | --- | --- |
| GET | `/` | Dashboard with bundled styles and JavaScript |
| GET | `/health` | Model and explainer readiness |
| GET | `/model-info` | Model version, calibration, thresholds and feature metadata |
| POST | `/predict` | Score one record |
| POST | `/predict/batch` | Score 1–1,000 records in input order |

### Cross-platform API example

Save this as `demo.py` in a separate terminal and run `python demo.py` with Python 3.11. It uses the standard library and works against either server.

```python
import json
from urllib.request import Request, urlopen

base = "http://127.0.0.1:8000"
sample = {
    "age": 48,
    "monthly_income": 8500,
    "number_of_dependents": 1,
    "debt_ratio": 0.22,
    "revolving_utilization": 0.08,
    "num_open_credit_lines": 8,
    "num_real_estate_loans": 1,
    "num_30_59_days_past_due": 0,
    "num_60_89_days_past_due": 0,
    "num_90_days_late": 0,
}

def score(path, payload):
    request = Request(
        base + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=30) as response:
        return json.load(response)

print(score("/predict?explain=true&top_k=3", sample))
other = dict(sample, num_90_days_late=2)
print(score("/predict/batch", {"applications": [sample, other]}))
```

Both routes accept snake_case fields and the original CSV feature names. `explain` defaults to false. `top_k` ranges from 1 to 5 and defaults to 3. Fewer reasons may be returned if fewer features increased risk. A batch returns `total_count` and `predictions`.

- `pd` is a probability between 0 and 1. For example, `0.08` means 8%.
- `decision` and `risk_band` apply the configured boundaries to the unrounded probability.
- `reason_codes` contains feature names, transformed feature values, signed contributions and readable labels when explanations are enabled.
- `model_version` and `request_id` identify the response. Check `X-Request-ID` and `X-Process-Time-Ms` in response headers.
- HTTP 422 means an input failed validation. Check `details` for the field and reason. Examples include an age outside 18–120, negative counts, unknown keys and an empty batch. See [schemas.py](src/api/schemas.py) for exact bounds.

## How the model works

The [Give Me Some Credit dataset](https://www.kaggle.com/c/GiveMeSomeCredit/data) contains 150,000 records. `SeriousDlqin2yrs` marks serious delinquency over two years. There are 10,026 positive labels (6.684%). This outcome is a proxy for default. The CSV contains no actual loan balances or realized portfolio profits. Review the source terms before redistributing data.

```mermaid
flowchart LR
    A[CSV] --> B[Validation and stratified split]
    B --> C[Train 70%]
    C --> D[Preprocessing and model fitting]
    D --> E[XGBoost]
    B --> F[Validation 15%]
    F --> G[Early stopping and isotonic calibration]
    E --> G
    G --> H[Validation policy sweep]
    H --> I[Fixed cutoff evaluation]
    B --> J[Test 15%]
    J --> I
    G --> K[FastAPI and dashboard]
    E --> L[Tree SHAP]
    L --> K
```

1. **Data** — Remove the export index and stratify by the label with seed 42. Training uses 105,000 rows. Validation and test contain 22,500 each.
2. **Features** — Flag special delinquency values 96 and 98, repair invalid historical ages, cap extreme ratios, engineer aggregates and impute missing values. Ten raw inputs become 18 model features. The linear baseline also uses log transforms and scaling.
3. **Training** — Compare weighted logistic regression, random forest and histogram-based XGBoost. Optuna evaluates XGBoost settings with five stratified training folds. Each fold fits its own preprocessing. Early stopping uses validation AUC.
4. **Calibration** — Fit an isotonic mapping on validation data to convert scores into estimated probabilities. Inspect [test metrics](reports/final_test_metrics.csv) separately from [validation metrics](reports/model_comparison.csv).
5. **Simulation** — Choose a cutoff on validation data, then evaluate that one cutoff on test data. The binary simulation treats all non-approved records as declined. It does not model the outcome or cost of manual review.
6. **Monitoring** — Compare training distributions with a deliberately shifted sample. PSI and statistical tests flag distribution changes. The example raises a retraining signal without retraining automatically.

### Reference run

The checked-in reports use a single Optuna trial on Python 3.11. This exercises the training path and does not constitute a broad hyperparameter search. Platform, dependency and training differences can change results.

| Test model | ROC-AUC ↑ | Average precision ↑ | Brier score ↓ |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.8543 | 0.3835 | 0.1454 |
| Random forest | 0.8596 | **0.3983** | 0.1213 |
| Calibrated XGBoost | **0.8615** | 0.3798 | **0.0494** |

Random forest leads on average precision. Only XGBoost received explicit calibration, which matters when comparing probability errors. The CSV calls average precision `pr_auc`. ROC-AUC measures ranking and is not classification accuracy.

The [validation sweep](reports/npa_cutoff_sweep.csv) selected 0.1436. The [test simulation](reports/npa_test_policy.csv) approved 19,860 of 22,500 records, including 612 positives. Its modeled loss was 55.67% below the approve-all baseline. This is a hypothetical calculation. The [model card](MODEL_CARD.md) details assumptions and evaluation limits.

## Development and verification

Use the activated local environment. On Windows, substitute `.\.venv\Scripts\python.exe` for `python` if needed. Use `-X utf8` for terminals with limited Unicode support.

```sh
python -m pip check
python -m ruff check src tests configs scripts
python -m pytest -v
python scripts/benchmark_api.py --n-requests 100
```

Run bootstrap with `--reports` first. Integration tests need trained files, processed rows and plots. The optional Evidently HTML check can skip on a clean install. The benchmark uses an in-process test client, so it excludes network overhead. CI builds artifacts, runs lint and tests, then builds the Docker image and checks readiness.

For a larger experiment, run `python -m src.bootstrap --trials 25 --reports`. The default local budget is 25 if `--trials` is omitted. To rerun individual stages in order, use the following commands.

```sh
python -m src.data.ingest
python -m src.data.validate
python -m src.data.split
python -m src.features.build_features
python -m src.models.train --n-optuna-trials 1
python -m src.models.calibrate
python -m src.models.evaluate
python -m src.models.npa_simulation
python -m src.explain.shap_utils
python -m src.monitoring.simulate_drift --no-evidently
```

| Location | Contents |
| --- | --- |
| `configs/config.yaml` | Data paths, split ratios, simulation assumptions and API policy |
| `src/data`, `src/features` | CSV validation, exploratory analysis, splits and reusable transformers |
| `src/models` | Estimators, calibration, metrics and policy simulation |
| `src/explain`, `src/monitoring` | SHAP rankings and simulated drift diagnostics |
| `src/api` | FastAPI, validation schemas, inference and web interface |
| `models/`, `data/processed/` | Generated model artifacts and Parquet splits, excluded from Git |
| `reports/` | Reference CSVs, SHAP note, figures and drift outputs |
| `tests/`, `scripts/` | Unit and integration checks, latency benchmark |
| `notebooks/` | Exploratory analysis. Install the optional kernel with `python -m pip install ".[notebook]"` |
| `pyproject.toml` | Python version, direct package pins and optional extras |

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| Missing `.joblib` or Parquet file | Run bootstrap from the repository root and wait for calibration to complete. |
| `numpy.dtype size changed` | Create a fresh 3.11 virtual environment, install the project requirements in it and rebuild models with the same interpreter. |
| Port already in use | Stop the other instance or use `--port 8080` locally or `APEX_PORT` in Compose. |
| Docker cannot connect | Start Docker Desktop, select Linux containers and check `docker info`. |
| Container fails readiness | Run `docker compose logs --tail 100 scoring-api`. Rebuild after configuration changes. |
| Old result after retraining | Restart the local server. Docker trains independently, so rebuild its image to update its model. |

## Operating limits

The dashboard runs locally without third-party frontend assets. Successful prediction audit entries contain a request ID, timing, endpoint and counts. Keep request IDs free of personal data. The API does not provide user accounts or public access controls. Keep it on loopback. Load only trusted joblib files.

Before any real deployment, obtain independent recent data, validate subgroup outcomes and calibration, define review and appeal procedures, establish data permissions and retention, and add authenticated access, service monitoring, versioned releases and rollback. See [remaining work](TASKS.md).
