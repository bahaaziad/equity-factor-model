"""
Utility functions for cross-sectional factor preprocessing.

Standard preprocessing pipeline (applied at each rebalancing date):
    1. Winsorize: clip extreme outliers at [p, 1-p] percentiles
    2. Neutralize: remove sector/industry effects (optional)
    3. Standardize: z-score to mean=0, std=1
    4. Rank-transform: map to uniform [0, 1] (robust alternative to z-score)

⭐ CRITIQUE ENTRETIEN [📊 SQUAREPOINT]:
    Q: "Why winsorize and not just remove outliers?"
    A: Removing outliers reduces sample size and creates selection bias.
       Winsorizing retains the observation but caps its influence. In cross-sectional
       regressions with 500+ stocks, a single extreme B/M ratio can dominate OLS.

    Q: "Z-score vs rank-transform — when do you prefer which?"
    A: Z-score: preserves the cardinal information (stock A has 2x the momentum of B).
       Rank: only preserves ordinal information (A > B). More robust to outliers and
       non-normal distributions. In practice, rank-transform often gives more stable
       factor premia because it's less sensitive to a few extreme signals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def winsorize(
    x: pd.Series | pd.DataFrame,
    lower: float = 0.01,
    upper: float = 0.99,
) -> pd.Series | pd.DataFrame:
    """Winsorize a cross-sectional Series or DataFrame.

    Clips values below the `lower` quantile and above the `upper` quantile.

    Parameters
    ----------
    x : pd.Series or pd.DataFrame
        Cross-sectional data.
    lower, upper : float
        Quantile thresholds (default 1st/99th percentile).

    Returns
    -------
    Same type as input, with extreme values clipped.
    """
    if isinstance(x, pd.DataFrame):
        return x.apply(lambda col: winsorize(col, lower, upper))

    lo = x.quantile(lower)
    hi = x.quantile(upper)
    return x.clip(lower=lo, upper=hi)


def standardize(x: pd.Series) -> pd.Series:
    """Cross-sectional z-score standardization.

    z_i = (x_i - mean(x)) / std(x)

    Returns
    -------
    pd.Series
        Mean ≈ 0, std ≈ 1.
    """
    mu = x.mean()
    sigma = x.std()
    if sigma < 1e-12:
        return x * 0.0  # constant factor → zero exposure
    return (x - mu) / sigma


def rank_transform(x: pd.Series) -> pd.Series:
    """Cross-sectional rank transform to [0, 1].

    Maps the smallest value to 0 and the largest to 1.
    Ties are averaged (method='average').

    Returns
    -------
    pd.Series
        Values in [0, 1].
    """
    ranks = x.rank(method="average", na_option="keep")
    n_valid = x.notna().sum()
    if n_valid <= 1:
        return ranks * 0.0
    return (ranks - 1) / (n_valid - 1)


def sector_neutralize(
    factor: pd.Series,
    sector_labels: pd.Series,
) -> pd.Series:
    """Remove sector effects from a cross-sectional factor.

    For each sector s:
        factor_neutral_i = factor_i - mean(factor | sector = s)

    This ensures the factor signal is not confounded with sector membership.

    Parameters
    ----------
    factor : pd.Series
        Raw factor exposures (index = tickers).
    sector_labels : pd.Series
        Sector assignment per ticker (same index).

    Returns
    -------
    pd.Series
        Sector-neutralized factor.

    ⭐ CRITIQUE ENTRETIEN [🏛️ CITADEL]:
        Q: "Your momentum factor is long tech, short energy. Is that alpha or sector bet?"
        A: Without neutralization, factor portfolios can have large sector tilts.
           Sector-neutralize first, then form portfolios → pure within-sector signal.
    """
    aligned = pd.DataFrame({"factor": factor, "sector": sector_labels}).dropna()
    sector_means = aligned.groupby("sector")["factor"].transform("mean")
    return (aligned["factor"] - sector_means).reindex(factor.index)


def fill_missing_factors(
    factor_panel: pd.DataFrame,
    method: str = "cross_sectional_median",
) -> pd.DataFrame:
    """Fill missing factor values.

    Parameters
    ----------
    factor_panel : pd.DataFrame
        (N x K) factor matrix for a single date. Rows = stocks, columns = factors.
    method : str
        "cross_sectional_median": fill with the median of the factor across stocks.
        "zero": fill with 0 (neutral exposure).

    Returns
    -------
    pd.DataFrame
        Same shape, NaN replaced.
    """
    if method == "cross_sectional_median":
        return factor_panel.fillna(factor_panel.median())
    elif method == "zero":
        return factor_panel.fillna(0.0)
    else:
        raise ValueError(f"Unknown fill method: {method}")
