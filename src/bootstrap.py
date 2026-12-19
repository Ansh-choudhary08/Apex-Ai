"""Build local artifacts from the repository CSV in dependency order."""

import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=25)
    parser.add_argument("--reports", action="store_true", help="Generate evaluation, SHAP and drift reports")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    modules = [
        "data.ingest", "data.validate", "data.split", "features.build_features",
        "models.train", "models.calibrate",
    ]
    if args.reports:
        modules.extend(["models.evaluate", "models.npa_simulation", "explain.shap_utils", "monitoring.simulate_drift"])
    for module in modules:
        command = [sys.executable, "-X", "utf8", "-m", f"src.{module}"]
        if module == "models.train":
            command.extend(["--n-optuna-trials", str(args.trials)])
        if module == "monitoring.simulate_drift":
            command.append("--no-evidently")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
