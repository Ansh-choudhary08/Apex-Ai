"""Exploratory Data Analysis script generating publication-grade diagnostic plots for credit risk analysis."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for server/script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.utils import load_config, setup_logger

logger = setup_logger("src.data.eda")

# Set aesthetic styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
PALETTE = ["#2b5c8f", "#d95f02", "#7570b3", "#e7298a", "#1b9e77"]


def plot_class_balance(df: pd.DataFrame, target_col: str, output_path: Path) -> None:
    """Plot target class distribution showing sample counts and percentage default rate."""
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    counts = df[target_col].value_counts()
    percentages = df[target_col].value_counts(normalize=True) * 100

    bars = ax.bar(
        [0, 1],
        [counts.get(0, 0), counts.get(1, 0)],
        color=[PALETTE[0], PALETTE[1]],
        width=0.55,
        edgecolor="black",
        linewidth=0.8,
    )

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Non-Default (0)", "Serious Default (1)"], fontsize=11, fontweight="medium")
    ax.set_ylabel("Borrower Count", fontsize=11)
    ax.set_title("Target Class Imbalance (SeriousDlqin2yrs)", fontsize=13, fontweight="bold", pad=12)

    # Annotate bars with counts and percentages
    for bar, pct in zip(bars, [percentages.get(0, 0), percentages.get(1, 0)], strict=False):
        height = bar.get_height()
        ax.annotate(
            f"{int(height):,}\n({pct:.2f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_ylim(0, max(counts.values) * 1.15)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    logger.info("Saved class balance plot to: %s", output_path)


def plot_missingness(df: pd.DataFrame, output_path: Path) -> None:
    """Plot missingness percentage across all features."""
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    missing_pct = (df.isna().sum() / len(df)) * 100
    missing_pct = missing_pct.sort_values(ascending=False)

    colors = [PALETTE[1] if v > 0 else PALETTE[0] for v in missing_pct.values]
    bars = ax.barh(missing_pct.index, missing_pct.values, color=colors, edgecolor="black", linewidth=0.6)

    ax.set_xlabel("Missing Percentage (%)", fontsize=11)
    ax.set_title("Missing Value Distribution per Feature", fontsize=13, fontweight="bold", pad=12)

    for bar in bars:
        width = bar.get_width()
        if width > 0:
            ax.annotate(
                f"{width:.2f}%",
                xy=(width, bar.get_y() + bar.get_height() / 2),
                xytext=(5, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_xlim(0, max(missing_pct.values.max() * 1.2, 5))
    plt.gca().invert_yaxis()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    logger.info("Saved missingness plot to: %s", output_path)


def plot_distributions(df: pd.DataFrame, output_path: Path) -> None:
    """Plot distribution histograms and boxplots for continuous variables."""
    key_features = [
        ("age", "Age (Years)", (18, 95)),
        ("MonthlyIncome", "Monthly Income ($)", (0, 25000)),
        ("DebtRatio", "Debt Ratio", (0, 2.5)),
        ("RevolvingUtilizationOfUnsecuredLines", "Revolving Utilization", (0, 2.0)),
        ("NumberOfOpenCreditLinesAndLoans", "Open Credit Lines & Loans", (0, 30)),
        ("NumberOfDependents", "Number of Dependents", (0, 8)),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(12, 11), dpi=300)
    axes = axes.flatten()

    for idx, (col, label, clip_range) in enumerate(key_features):
        ax = axes[idx]
        data = df[col].dropna()
        clipped_data = data.clip(clip_range[0], clip_range[1])

        sns.histplot(
            clipped_data,
            bins=35,
            kde=True,
            ax=ax,
            color=PALETTE[0],
            edgecolor="white",
            alpha=0.65,
        )
        median_val = data.median()
        ax.axvline(median_val, color=PALETTE[1], linestyle="--", linewidth=1.8, label=f"Median: {median_val:.1f}")

        ax.set_xlabel(label, fontsize=10)
        ax.set_ylabel("Frequency", fontsize=10)
        ax.set_title(f"Distribution of {label}", fontsize=11, fontweight="bold")
        ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    logger.info("Saved distributions plot to: %s", output_path)


def plot_default_rate_by_age_band(df: pd.DataFrame, target_col: str, output_path: Path) -> None:
    """Plot empirical default probability across applicant age cohorts."""
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

    # Create age bins
    age_bins = [0, 25, 35, 45, 55, 65, 120]
    age_labels = ["<25", "25-34", "35-44", "45-54", "55-64", "65+"]
    df_copy = df.copy()
    df_copy["age_band"] = pd.cut(df_copy["age"], bins=age_bins, labels=age_labels, right=False)

    cohort_stats = df_copy.groupby("age_band", observed=False)[target_col].agg(["mean", "count"]).reset_index()
    cohort_stats["default_pct"] = cohort_stats["mean"] * 100

    bars = ax.bar(
        cohort_stats["age_band"].astype(str),
        cohort_stats["default_pct"],
        color=PALETTE[0],
        edgecolor="black",
        linewidth=0.7,
        width=0.6,
    )

    ax.set_xlabel("Applicant Age Cohort", fontsize=11)
    ax.set_ylabel("Default Rate (%)", fontsize=11)
    ax.set_title("Empirical Default Rate by Age Cohort", fontsize=13, fontweight="bold", pad=12)

    for bar, count in zip(bars, cohort_stats["count"], strict=False):
        height = bar.get_height()
        ax.annotate(
            f"{height:.2f}%\n(N={count:,})",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_ylim(0, max(cohort_stats["default_pct"]) * 1.25)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    logger.info("Saved default rate by age band plot to: %s", output_path)


def plot_default_rate_by_delinquency(df: pd.DataFrame, target_col: str, output_path: Path) -> None:
    """Plot default rate across past-due delinquency counts and sentinel categories."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=300)

    delinq_cols = [
        ("NumberOfTime30-59DaysPastDueNotWorse", "30-59 Days Past Due"),
        ("NumberOfTime60-89DaysPastDueNotWorse", "60-89 Days Past Due"),
        ("NumberOfTimes90DaysLate", "90+ Days Late"),
    ]

    for idx, (col, title) in enumerate(delinq_cols):
        ax = axes[idx]
        df_copy = df.copy()

        # Categorize: 0, 1, 2, 3+, and Sentinels (96/98)
        def categorize_delinq(val: float) -> str:
            if val in [96, 98]:
                return "Sentinel (96/98)"
            elif val == 0:
                return "0"
            elif val == 1:
                return "1"
            elif val == 2:
                return "2"
            elif val >= 3:
                return "3+"
            return "Unknown"

        df_copy["delinq_cat"] = df_copy[col].apply(categorize_delinq)
        cat_order = ["0", "1", "2", "3+", "Sentinel (96/98)"]
        stats = df_copy.groupby("delinq_cat", observed=False)[target_col].agg(["mean", "count"]).reindex(cat_order).reset_index()
        stats["default_pct"] = stats["mean"] * 100

        colors = [PALETTE[0] if c != "Sentinel (96/98)" else PALETTE[1] for c in stats["delinq_cat"]]
        bars = ax.bar(stats["delinq_cat"], stats["default_pct"], color=colors, edgecolor="black", linewidth=0.7, width=0.55)

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Delinquency Occurrence", fontsize=10)
        ax.set_ylabel("Default Rate (%)" if idx == 0 else "", fontsize=10)

        for bar in bars:
            height = bar.get_height()
            if not np.isnan(height):
                ax.annotate(
                    f"{height:.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    fontweight="bold",
                )
        ax.set_ylim(0, max([h for h in stats["default_pct"] if not np.isnan(h)] or [100]) * 1.25)

    plt.suptitle("Empirical Default Rate by Past Due Counts & Sentinels", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    logger.info("Saved default rate by delinquency plot to: %s", output_path)


def plot_correlation_heatmap(df: pd.DataFrame, target_col: str, output_path: Path) -> None:
    """Plot correlation matrix across all numeric features and default target."""
    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)

    # Impute medians temporarily only for correlation visualization
    df_numeric = df.select_dtypes(include=[np.number]).fillna(df.median(numeric_only=True))
    corr = df_numeric.corr(method="spearman")

    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)

    sns.heatmap(
        corr,
        mask=mask,
        cmap=cmap,
        vmax=0.8,
        vmin=-0.4,
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.75, "label": "Spearman Correlation"},
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7.5},
        ax=ax,
    )

    ax.set_title("Spearman Rank Correlation Matrix", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    logger.info("Saved correlation heatmap to: %s", output_path)


def generate_all_eda_figures(df: pd.DataFrame, output_dir: Path, target_col: str = "SeriousDlqin2yrs") -> None:
    """Generate and save all diagnostic EDA figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Generating EDA figures in: %s", output_dir.resolve())

    plot_class_balance(df, target_col, output_dir / "01_class_balance.png")
    plot_missingness(df, output_dir / "02_missingness.png")
    plot_distributions(df, output_dir / "03_feature_distributions.png")
    plot_default_rate_by_age_band(df, target_col, output_dir / "04_default_rate_by_age_band.png")
    plot_default_rate_by_delinquency(df, target_col, output_dir / "05_default_rate_by_delinquency.png")
    plot_correlation_heatmap(df, target_col, output_dir / "06_correlation_heatmap.png")

    logger.info("All 6 EDA figures successfully generated.")


def main() -> None:
    """CLI entry point for generating EDA figures."""
    parser = argparse.ArgumentParser(description="Generate diagnostic EDA figures.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to project YAML configuration.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    interim_path = config["data"].get(
        "interim_path",
        Path(config["data"]["interim_dir"]) / "cs_training.parquet",
    )
    target_column = config["data"]["target_column"]
    figures_dir = Path("reports/figures")

    logger.info("Loading interim dataset from: %s", interim_path)
    df = pd.read_parquet(interim_path)
    generate_all_eda_figures(df, figures_dir, target_column)


if __name__ == "__main__":
    main()
