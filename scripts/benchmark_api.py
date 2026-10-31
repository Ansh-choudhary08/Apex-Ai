"""API Latency Benchmark: Measure p50 and p95 latency over 500 requests.

Target: p95 latency < 100 ms.
Evaluates both standard credit scoring (/predict) and explainable scoring (/predict?explain=true).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from src.api.main import app  # noqa: E402
from src.utils import setup_logger  # noqa: E402

logger = setup_logger("scripts.benchmark_api")

SAMPLE_APPLICANTS: list[dict[str, Any]] = [
    {
        "RevolvingUtilizationOfUnsecuredLines": 0.15,
        "age": 42,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.28,
        "MonthlyIncome": 7200.0,
        "NumberOfOpenCreditLinesAndLoans": 10,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 1,
    },
    {
        "RevolvingUtilizationOfUnsecuredLines": 0.85,
        "age": 28,
        "NumberOfTime30-59DaysPastDueNotWorse": 1,
        "DebtRatio": 0.55,
        "MonthlyIncome": 3800.0,
        "NumberOfOpenCreditLinesAndLoans": 5,
        "NumberOfTimes90DaysLate": 1,
        "NumberRealEstateLoansOrLines": 0,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 2,
    },
    {
        "RevolvingUtilizationOfUnsecuredLines": 0.05,
        "age": 61,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "DebtRatio": 0.12,
        "MonthlyIncome": 11000.0,
        "NumberOfOpenCreditLinesAndLoans": 14,
        "NumberOfTimes90DaysLate": 0,
        "NumberRealEstateLoansOrLines": 2,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfDependents": 0,
    },
]


def run_latency_benchmark(
    n_requests: int = 500,
    explain: bool = False,
    endpoint: str = "/predict",
) -> dict[str, float]:
    """Run sequential benchmark requests and compute latency percentiles."""
    url = f"{endpoint}?explain={'true' if explain else 'false'}"
    latencies: list[float] = []

    with TestClient(app) as client:
        # Warm-up request
        client.post(url, json=SAMPLE_APPLICANTS[0])

        logger.info(
            "Starting benchmark: %d requests against %s (explain=%s) …",
            n_requests,
            endpoint,
            explain,
        )

        for i in range(n_requests):
            payload = SAMPLE_APPLICANTS[i % len(SAMPLE_APPLICANTS)]
            t0 = time.perf_counter()
            resp = client.post(url, json=payload)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if resp.status_code != 200:
                logger.error("Request %d failed with status %d: %s", i, resp.status_code, resp.text)
                continue

            latencies.append(elapsed_ms)

    lat_arr = np.array(latencies)
    stats = {
        "count": len(lat_arr),
        "mean_ms": float(np.mean(lat_arr)),
        "p50_ms": float(np.percentile(lat_arr, 50)),
        "p90_ms": float(np.percentile(lat_arr, 90)),
        "p95_ms": float(np.percentile(lat_arr, 95)),
        "p99_ms": float(np.percentile(lat_arr, 99)),
        "max_ms": float(np.max(lat_arr)),
    }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FastAPI scoring endpoint latency.")
    parser.add_argument("--n-requests", type=int, default=500, help="Number of test requests.")
    parser.add_argument("--target-p95", type=float, default=100.0, help="Target p95 latency in ms.")
    args = parser.parse_args()

    print(f"\n{'=' * 65}")
    print(f"REAL-TIME SCORING API LATENCY BENCHMARK ({args.n_requests} requests)")
    print(f"{'=' * 65}")

    # 1. Standard scoring benchmark (no SHAP explanation)
    stats_std = run_latency_benchmark(n_requests=args.n_requests, explain=False)
    print("\n--- Standard Scoring (/predict) ---")
    print(f"  Requests completed : {stats_std['count']}")
    print(f"  Mean latency       : {stats_std['mean_ms']:.2f} ms")
    print(f"  p50 (median)       : {stats_std['p50_ms']:.2f} ms")
    print(f"  p90                : {stats_std['p90_ms']:.2f} ms")
    print(f"  p95                : {stats_std['p95_ms']:.2f} ms  (Target: < {args.target_p95:.1f} ms)")
    print(f"  p99                : {stats_std['p99_ms']:.2f} ms")
    print(f"  Max latency        : {stats_std['max_ms']:.2f} ms")

    # 2. Explainable scoring benchmark (with SHAP TreeExplainer reason codes)
    stats_exp = run_latency_benchmark(n_requests=min(args.n_requests, 200), explain=True)
    print("\n--- Explainable Scoring (/predict?explain=true) ---")
    print(f"  Requests completed : {stats_exp['count']}")
    print(f"  Mean latency       : {stats_exp['mean_ms']:.2f} ms")
    print(f"  p50 (median)       : {stats_exp['p50_ms']:.2f} ms")
    print(f"  p90                : {stats_exp['p90_ms']:.2f} ms")
    print(f"  p95                : {stats_exp['p95_ms']:.2f} ms")
    print(f"  p99                : {stats_exp['p99_ms']:.2f} ms")

    # Check SLA target
    target_met = stats_std["p95_ms"] < args.target_p95
    print("\n" + "=" * 65)
    if target_met:
        print(f"PASS: Standard scoring p95 latency ({stats_std['p95_ms']:.2f} ms) is well within target (< {args.target_p95:.1f} ms)!")
    else:
        print(f"FAIL: Standard scoring p95 latency ({stats_std['p95_ms']:.2f} ms) exceeded target ({args.target_p95:.1f} ms).")
    print("=" * 65 + "\n")

    if not target_met:
        sys.exit(1)


if __name__ == "__main__":
    main()
