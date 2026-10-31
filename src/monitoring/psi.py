"""Population Stability Index (PSI) and related statistical drift helpers.

PSI measures how much a feature distribution has shifted between a reference
(training) dataset and a current (production) dataset.

Interpretation thresholds (industry standard):
  PSI < 0.10   → Stable: no meaningful shift
  0.10 <= PSI < 0.25 → Warning: moderate shift, monitor closely
  PSI >= 0.25  → Alert: significant shift, consider model retraining

Statistical helpers included:
  - Kolmogorov-Smirnov two-sample test  (for numeric features)
  - Chi-square goodness-of-fit test      (for categorical / binary features)

NOTE: All drift analysis here is demonstrated on *simulated* data shifts.
Real production monitoring should apply these methods to genuine incoming
scoring traffic compared against the training baseline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from src.utils import setup_logger

logger = setup_logger("src.monitoring.psi")

# PSI thresholds (industry standard)
PSI_STABLE  = 0.10
PSI_WARNING = 0.25

# Small epsilon to avoid log(0) in PSI calculation
_PSI_EPSILON = 1e-4


# ---------------------------------------------------------------------------
# Binning helpers
# ---------------------------------------------------------------------------

def _quantile_bins(
    reference: np.ndarray,
    n_bins: int = 10,
) -> np.ndarray:
    """Compute quantile-based bin edges from the reference distribution.

    Using quantile bins ensures that each bin has approximately equal counts
    in the reference dataset, which stabilises PSI for skewed distributions.

    Args:
        reference: 1-D array of reference feature values (NaN excluded internally).
        n_bins: Number of bins (default 10 for decile-based PSI).

    Returns:
        1-D sorted array of bin edges including -inf and +inf sentinels.
    """
    ref_clean = reference[~np.isnan(reference)]
    quantiles = np.linspace(0, 100, n_bins + 1)
    edges = np.unique(np.percentile(ref_clean, quantiles))
    # Ensure open boundaries so all values fall inside
    edges[0]  = -np.inf
    edges[-1] =  np.inf
    return edges


def _bin_counts(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Count observations per bin (NaN excluded).

    Args:
        values: Array of feature values.
        edges: Bin edges from ``_quantile_bins``.

    Returns:
        Integer count array of length ``len(edges) - 1``.
    """
    clean = values[~np.isnan(values)]
    counts, _ = np.histogram(clean, bins=edges)
    return counts


# ---------------------------------------------------------------------------
# PSI for a single numeric feature
# ---------------------------------------------------------------------------

def psi_numeric(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    epsilon: float = _PSI_EPSILON,
) -> tuple[float, pd.DataFrame]:
    """Compute PSI for a single numeric feature using quantile binning.

    PSI = sum_i [ (A_i - E_i) * ln(A_i / E_i) ]
    where A_i = actual (current) fraction in bin i
          E_i = expected (reference) fraction in bin i

    Args:
        reference: Reference (training) distribution values.
        current: Current (production / shifted) distribution values.
        n_bins: Number of quantile bins derived from the reference.
        epsilon: Small constant added to zero-frequency bins to avoid log(0).

    Returns:
        Tuple of (psi_value, detail_dataframe_with_per_bin_breakdown).
    """
    reference = np.asarray(reference, dtype=float)
    current   = np.asarray(current,   dtype=float)

    edges = _quantile_bins(reference, n_bins=n_bins)
    ref_counts = _bin_counts(reference, edges)
    cur_counts = _bin_counts(current,   edges)

    ref_total = ref_counts.sum()
    cur_total = cur_counts.sum()

    # Fraction per bin; add epsilon before normalising to avoid /0
    ref_pct = (ref_counts + epsilon) / (ref_total + epsilon * len(ref_counts))
    cur_pct = (cur_counts + epsilon) / (cur_total + epsilon * len(cur_counts))

    # Per-bin PSI contribution
    psi_bins = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    psi_total = float(psi_bins.sum())

    detail = pd.DataFrame({
        "bin_lo":       [e if np.isfinite(e) else None for e in edges[:-1]],
        "bin_hi":       [e if np.isfinite(e) else None for e in edges[1:]],
        "ref_count":    ref_counts,
        "cur_count":    cur_counts,
        "ref_pct":      np.round(ref_pct, 6),
        "cur_pct":      np.round(cur_pct, 6),
        "psi_contrib":  np.round(psi_bins, 6),
    })
    return psi_total, detail


# ---------------------------------------------------------------------------
# PSI for a categorical / binary feature
# ---------------------------------------------------------------------------

def psi_categorical(
    reference: np.ndarray,
    current: np.ndarray,
    epsilon: float = _PSI_EPSILON,
) -> tuple[float, pd.DataFrame]:
    """Compute PSI for a categorical or binary feature.

    Category fractions replace quantile bin fractions; logic is identical
    to the numeric case with bins replaced by category labels.

    Args:
        reference: Reference category values (strings or ints/floats treated as labels).
        current: Current category values.
        epsilon: Added to zero-frequency categories to avoid log(0).

    Returns:
        Tuple of (psi_value, detail_dataframe).
    """
    ref = pd.Series(reference).dropna()
    cur = pd.Series(current).dropna()

    categories = sorted(set(ref.unique()) | set(cur.unique()))
    ref_counts = np.array([float((ref == c).sum()) for c in categories])
    cur_counts = np.array([float((cur == c).sum()) for c in categories])

    ref_total = ref_counts.sum()
    cur_total = cur_counts.sum()

    ref_pct = (ref_counts + epsilon) / (ref_total + epsilon * len(categories))
    cur_pct = (cur_counts + epsilon) / (cur_total + epsilon * len(categories))

    psi_bins = (cur_pct - ref_pct) * np.log(cur_pct / ref_pct)
    psi_total = float(psi_bins.sum())

    detail = pd.DataFrame({
        "category":    categories,
        "ref_count":   ref_counts.astype(int),
        "cur_count":   cur_counts.astype(int),
        "ref_pct":     np.round(ref_pct, 6),
        "cur_pct":     np.round(cur_pct, 6),
        "psi_contrib": np.round(psi_bins, 6),
    })
    return psi_total, detail


# ---------------------------------------------------------------------------
# KS test helper
# ---------------------------------------------------------------------------

def ks_test(
    reference: np.ndarray,
    current: np.ndarray,
) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov test for numeric feature drift.

    Args:
        reference: Reference distribution values.
        current: Current distribution values.

    Returns:
        Tuple of (ks_statistic, p_value). Small p-value (< 0.05) indicates
        statistically significant distribution shift.
    """
    ref_clean = reference[~np.isnan(reference.astype(float))]
    cur_clean = current[~np.isnan(current.astype(float))]
    stat, pval = ks_2samp(ref_clean.astype(float), cur_clean.astype(float))
    return float(stat), float(pval)


# ---------------------------------------------------------------------------
# Chi-square test helper
# ---------------------------------------------------------------------------

def chi2_test(
    reference: np.ndarray,
    current: np.ndarray,
) -> tuple[float, float]:
    """Chi-square test of independence for categorical / binary feature drift.

    Builds a 2 × K contingency table (reference vs current rows,
    K categories as columns) and returns the test statistic and p-value.

    Args:
        reference: Reference category values.
        current: Current category values.

    Returns:
        Tuple of (chi2_statistic, p_value). Small p-value indicates drift.
    """
    ref_s = pd.Series(reference).dropna()
    cur_s = pd.Series(current).dropna()

    categories = sorted(set(ref_s.unique()) | set(cur_s.unique()))
    ref_counts = np.array([(ref_s == c).sum() for c in categories])
    cur_counts = np.array([(cur_s == c).sum() for c in categories])

    contingency = np.vstack([ref_counts, cur_counts])
    chi2, pval, _, _ = chi2_contingency(contingency)
    return float(chi2), float(pval)


# ---------------------------------------------------------------------------
# Full-dataset PSI scan
# ---------------------------------------------------------------------------

def compute_dataset_psi(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
    n_bins: int = 10,
    epsilon: float = _PSI_EPSILON,
) -> pd.DataFrame:
    """Compute PSI for all specified features and attach drift severity labels.

    Args:
        reference_df: Training / reference DataFrame.
        current_df: Current / production DataFrame.
        numeric_cols: List of numeric feature column names. If None, infers
            from reference_df dtypes (float64 / int64 columns).
        categorical_cols: List of categorical column names. If None, infers
            from reference_df dtypes (object / category / bool columns).
        n_bins: Number of quantile bins for numeric PSI.
        epsilon: Zero-bin regularisation constant.

    Returns:
        DataFrame with columns [feature, psi, severity, test_stat, p_value, test_type]
        sorted descending by PSI value.
    """
    if numeric_cols is None:
        numeric_cols = reference_df.select_dtypes(include=["float64", "float32", "int64", "int32"]).columns.tolist()
    if categorical_cols is None:
        categorical_cols = reference_df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

    all_cols = [(c, "numeric") for c in numeric_cols] + [(c, "categorical") for c in categorical_cols]
    rows = []

    for col, col_type in all_cols:
        if col not in reference_df.columns or col not in current_df.columns:
            logger.warning("Column '%s' not found in both datasets — skipping.", col)
            continue

        ref_vals = reference_df[col].values
        cur_vals = current_df[col].values

        try:
            if col_type == "numeric":
                psi_val, _ = psi_numeric(ref_vals, cur_vals, n_bins=n_bins, epsilon=epsilon)
                stat, pval = ks_test(ref_vals, cur_vals)
                test_type = "KS"
            else:
                psi_val, _ = psi_categorical(ref_vals, cur_vals, epsilon=epsilon)
                stat, pval = chi2_test(ref_vals, cur_vals)
                test_type = "chi2"
        except Exception as exc:
            logger.warning("Error computing PSI for '%s': %s — skipping.", col, exc)
            continue

        if psi_val < PSI_STABLE:
            severity = "stable"
        elif psi_val < PSI_WARNING:
            severity = "warning"
        else:
            severity = "alert"

        rows.append({
            "feature":    col,
            "psi":        round(psi_val, 6),
            "severity":   severity,
            "test_stat":  round(stat, 6),
            "p_value":    round(pval, 6),
            "test_type":  test_type,
        })

    df = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    logger.info(
        "PSI scan complete: %d stable | %d warning | %d alert",
        (df["severity"] == "stable").sum(),
        (df["severity"] == "warning").sum(),
        (df["severity"] == "alert").sum(),
    )
    return df

