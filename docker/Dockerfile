FROM python:3.11-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml ./
RUN --mount=type=cache,target=/root/.cache/pip python -c "import tomllib, subprocess; deps=tomllib.load(open('pyproject.toml','rb'))['project']['dependencies']; subprocess.run(['pip','install',*deps],check=True)"
COPY configs configs

FROM base AS training
COPY src/__init__.py src/utils.py src/bootstrap.py src/
COPY src/data src/data
COPY src/features src/features
COPY src/models src/models
COPY data/raw/cs-training.csv data/raw/
ARG TRIALS=1
RUN mkdir -p data/interim data/processed reports/figures models && python -m src.bootstrap --trials "$TRIALS"

FROM base AS runtime
COPY src src
RUN useradd -m -u 1001 appuser && mkdir logs && chown appuser logs
COPY --from=training /app/models/pipeline_xgb.joblib /app/models/pipeline_calibrated_xgboost.joblib /app/models/
USER appuser
EXPOSE 8000
HEALTHCHECK --start-period=30s --interval=15s --timeout=5s CMD python -c "import urllib.request,json; assert json.load(urllib.request.urlopen('http://localhost:8000/health',timeout=4))['status']=='healthy'"
CMD ["uvicorn","src.api.main:app","--host","0.0.0.0","--port","8000"]
