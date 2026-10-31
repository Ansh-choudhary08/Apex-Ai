.PHONY: help setup data train evaluate explain simulate drift serve test benchmark lint format docker-build docker-run clean

PYTHON ?= python
PIP ?= $(PYTHON) -m pip
PORT ?= 8000

help:
	@echo "Loan Default Prediction Pipeline Makefile"
	@echo "-----------------------------------------"
	@echo "  setup        : Install pinned dependencies from requirements.txt"
	@echo "  data         : Run raw ingestion, data validation, stratified split, and feature build"
	@echo "  train        : Train LR, RF, XGBoost with Optuna CV and fit isotonic calibration"
	@echo "  evaluate     : Evaluate models on validation split and generate comparison tables"
	@echo "  explain      : Generate global SHAP beeswarm/bar and top dependence plots"
	@echo "  simulate     : Run cost-sensitive NPA back-test and cutoff sweep on test set"
	@echo "  drift        : Run macroeconomic drift simulation and generate Evidently HTML report"
	@echo "  serve        : Launch FastAPI real-time scoring API service"
	@echo "  test         : Execute full pytest test suite"
	@echo "  benchmark    : Benchmark API scoring latency (500 requests, target p95 < 100ms)"
	@echo "  lint         : Lint code with ruff"
	@echo "  format       : Autoformat code with ruff"
	@echo "  docker-build : Build multi-stage production Docker image"
	@echo "  docker-run   : Run containerized scoring service locally"
	@echo "  clean        : Remove cache artifacts, logs, and compiled bytecode"

setup:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

data:
	$(PYTHON) -m src.data.ingest --config configs/config.yaml
	$(PYTHON) -m src.data.validate --config configs/config.yaml
	$(PYTHON) -m src.data.split --config configs/config.yaml
	$(PYTHON) -m src.features.build_features --config configs/config.yaml

train:
	$(PYTHON) -m src.models.train --config configs/config.yaml
	$(PYTHON) -m src.models.calibrate --config configs/config.yaml

evaluate:
	$(PYTHON) -m src.models.evaluate --config configs/config.yaml

explain:
	$(PYTHON) -m src.explain.shap_utils --config configs/config.yaml

simulate:
	$(PYTHON) -m src.models.npa_simulation --config configs/config.yaml

drift:
	$(PYTHON) -m src.monitoring.simulate_drift --config configs/config.yaml

serve:
	$(PYTHON) -m uvicorn src.api.main:app --host 0.0.0.0 --port $(PORT) --reload

test:
	$(PYTHON) -m pytest -v tests/

benchmark:
	$(PYTHON) scripts/benchmark_api.py --n-requests 500

lint:
	$(PYTHON) -m ruff check src tests configs scripts

format:
	$(PYTHON) -m ruff format src tests configs scripts
	$(PYTHON) -m ruff check --fix src tests configs scripts

docker-build:
	docker build -t loan-default-prediction:latest -f docker/Dockerfile .

docker-run:
	docker run -p $(PORT):8000 --name loan_default_scoring loan-default-prediction:latest

clean:
	@find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@rm -rf .pytest_cache .ruff_cache htmlcov .coverage 2>/dev/null || true
