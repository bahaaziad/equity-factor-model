"""
Portfolio construction from cross-sectional return predictions.

Implements:
    - Quantile (decile) long-short portfolios
    - Equal-weighted and value-weighted schemes
    - Transaction cost modeling
    - Turnover computation

⭐ CRITIQUE ENTRETIEN [LES DEUX]:
    Q: "Why long-short and not long-only?"
    A: Long-short isolates the factor premium from the market return. A long-only
       portfolio's return = market beta * market return + factor alpha. Long-short
       (approximately) neutralizes market exposure, giving a cleaner estimate of
       whether the factor predicts returns cross-sectionally.

    Q: "Equal-weighted vs value-weighted — which is more informative?"
    A: Equal-weighted: gives each stock the same weight → tilts toward small caps
       where anomalies are stronger (but less capacity).
       Value-weighted: weights by market cap → more realistic, less exposed to
       microstructure noise, represents actual investable capacity.
       Report both. If equal-weighted works but value-weighted doesn't, the factor
       may only work in small caps (capacity concern).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class PortfolioWeights:
    """Portfolio weights at a single rebalancing date."""

    long_weights: pd.Series     # ticker → weight (positive)
    short_weights: pd.Series    # ticker → weight (negative)
    date: pd.Timestamp


def construct_long_short(
    predicted_returns: pd.Series,
    n_quantiles: int = 10,
    weighting: str = "equal",
    market_caps: pd.Series | None = None,
) -> PortfolioWeights:
    """Construct a long-short portfolio from predicted returns.

    Parameters
    ----------
    predicted_returns : pd.Series
        Cross-sectional predicted returns (index = tickers).
    n_quantiles : int
        Number of quantile buckets (default 10 = deciles).
    weighting : str
        "equal" or "value".
    market_caps : pd.Series or None
        Required if weighting="value". Market caps per ticker.

    Returns
    -------
    PortfolioWeights
    """
    pred = predicted_returns.dropna().sort_values()
    n = len(pred)
    if n < 2 * n_quantiles:
        logger.warning("Only %d stocks — not enough for %d quantiles", n, n_quantiles)

    # Assign quantile labels
    quantile_size = n // n_quantiles
    long_tickers = pred.index[-quantile_size:]    # top decile
    short_tickers = pred.index[:quantile_size]    # bottom decile

    if weighting == "equal":
        long_w = pd.Series(1.0 / len(long_tickers), index=long_tickers)
        short_w = pd.Series(-1.0 / len(short_tickers), index=short_tickers)
    elif weighting == "value":
        if market_caps is None:
            raise ValueError("market_caps required for value weighting")
        long_mcap = market_caps.loc[long_tickers].clip(lower=0)
        short_mcap = market_caps.loc[short_tickers].clip(lower=0)
        long_w = long_mcap / long_mcap.sum()
        short_w = -(short_mcap / short_mcap.sum())
    else:
        raise ValueError(f"Unknown weighting: {weighting}")

    return PortfolioWeights(
        long_weights=long_w,
        short_weights=short_w,
        date=pd.Timestamp.now(),  # to be set by caller
    )


def compute_turnover(
    weights_prev: pd.Series,
    weights_new: pd.Series,
) -> float:
    """Compute one-way turnover between two weight vectors.

    Turnover = (1/2) Σ_i |w_i^{new} - w_i^{prev}|

    The factor 1/2 converts two-way to one-way turnover.

    Parameters
    ----------
    weights_prev, weights_new : pd.Series
        Portfolio weight vectors (index = tickers). Missing tickers treated as 0.

    Returns
    -------
    float
        One-way turnover ∈ [0, 1].
    """
    all_tickers = weights_prev.index.union(weights_new.index)
    w_prev = weights_prev.reindex(all_tickers, fill_value=0.0)
    w_new = weights_new.reindex(all_tickers, fill_value=0.0)
    return float(0.5 * np.abs(w_new - w_prev).sum())


def apply_transaction_costs(
    gross_return: float,
    turnover: float,
    cost_bps: float = 5.0,
) -> float:
    """Subtract transaction costs from gross portfolio return.

    Net return = gross return - 2 * turnover * cost_bps / 10000
    Factor 2: buy side + sell side.

    Parameters
    ----------
    gross_return : float
        Gross portfolio return for the period.
    turnover : float
        One-way turnover for the period.
    cost_bps : float
        One-way transaction cost in basis points (default 5).

    Returns
    -------
    float
        Net return after costs.
    """
    cost = 2.0 * turnover * cost_bps / 10_000
    return gross_return - cost
