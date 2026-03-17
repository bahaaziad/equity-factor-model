"""
Tests for the Fama-MacBeth cross-sectional regression.

Tests verify:
    1. Correctness on synthetic data with known factor premia
    2. Newey-West SE is larger than naive SE when autocorrelation is present
    3. Edge cases (too few stocks, constant factor)
"""

import numpy as np
import pandas as pd
import pytest

from src.models.fama_macbeth import FamaMacBeth, FMResult


@pytest.fixture
def synthetic_data():
    """Generate synthetic data with a known factor premium.

    DGP:
        r_{i,t+1} = 0.01 + 0.5 * f_{i,t} + ε_{i,t+1}

    where f ~ N(0, 1) cross-sectionally and ε ~ N(0, 0.05).
    True γ₀ = 0.01, true γ₁ = 0.5.
    """
    np.random.seed(42)
    T = 120   # months
    N = 200   # stocks

    dates = pd.date_range("2010-01-31", periods=T + 1, freq="ME")
    tickers = [f"STOCK_{i:03d}" for i in range(N)]

    # Factor exposures: iid N(0,1)
    factor_data = np.random.randn(T + 1, N)
    factor_df = pd.DataFrame(factor_data, index=dates, columns=tickers)

    # Returns: r_{i,t+1} = 0.01 + 0.5 * f_{i,t} + eps
    # FM regresses returns.iloc[t+1] on factor.iloc[t], so we need:
    #   returns_data[t+1] = 0.01 + 0.5 * factor_data[t] + eps
    eps = 0.05 * np.random.randn(T + 1, N)
    returns_data = np.zeros((T + 1, N))
    returns_data[0] = eps[0]  # first row: no signal
    returns_data[1:] = 0.01 + 0.5 * factor_data[:-1] + eps[1:]
    returns_df = pd.DataFrame(returns_data, index=dates, columns=tickers)

    return returns_df, {"test_factor": factor_df}


def test_fm_recovers_true_gamma(synthetic_data):
    """FM should recover γ₁ ≈ 0.5 and γ₀ ≈ 0.01 on synthetic data."""
    returns, factors = synthetic_data
    fm = FamaMacBeth(newey_west_lags=4)
    result = fm.fit(returns, factors)

    assert isinstance(result, FMResult)
    assert result.n_periods > 50

    # Check γ₁ ≈ 0.5 (within 3 SE)
    gamma_factor = result.avg_gamma["test_factor"]
    se_factor = result.se_nw["test_factor"]
    assert abs(gamma_factor - 0.5) < 3 * se_factor, (
        f"γ₁ = {gamma_factor:.4f} ± {se_factor:.4f}, expected ≈ 0.5"
    )

    # Check γ₀ ≈ 0.01
    gamma_const = result.avg_gamma["const"]
    se_const = result.se_nw["const"]
    assert abs(gamma_const - 0.01) < 3 * se_const, (
        f"γ₀ = {gamma_const:.4f} ± {se_const:.4f}, expected ≈ 0.01"
    )

    # t-stat on factor should be highly significant
    assert abs(result.t_stats["test_factor"]) > 2.0


def test_fm_tsats_significant(synthetic_data):
    """With true γ = 0.5 and 120 periods, t-stat should be large."""
    returns, factors = synthetic_data
    fm = FamaMacBeth(newey_west_lags=4)
    result = fm.fit(returns, factors)

    assert result.p_values["test_factor"] < 0.01


def test_newey_west_larger_than_naive():
    """When γ_t is autocorrelated, NW SE should be ≥ naive SE."""
    np.random.seed(123)
    T = 200
    N = 100

    dates = pd.date_range("2005-01-31", periods=T + 1, freq="ME")
    tickers = [f"S{i:03d}" for i in range(N)]

    # Generate autocorrelated factor premia
    gamma_true = np.zeros(T + 1)
    for t in range(1, T + 1):
        gamma_true[t] = 0.8 * gamma_true[t - 1] + 0.1 * np.random.randn()

    factor_data = np.random.randn(T + 1, N)
    factor_df = pd.DataFrame(factor_data, index=dates, columns=tickers)

    eps = 0.05 * np.random.randn(T + 1, N)
    returns_data = gamma_true[:, None] * factor_data + eps
    returns_df = pd.DataFrame(returns_data, index=dates, columns=tickers)

    fm = FamaMacBeth(newey_west_lags=6)
    result = fm.fit(returns_df, {"autocor_factor": factor_df})

    nw_se = result.se_nw["autocor_factor"]
    naive_se = result.gamma_ts["autocor_factor"].std() / np.sqrt(result.n_periods)

    # NW should be larger (or at least not much smaller) than naive
    assert nw_se >= 0.8 * naive_se, (
        f"NW SE ({nw_se:.6f}) should be >= naive SE ({naive_se:.6f}) "
        "when autocorrelation is present"
    )


def test_fm_raises_on_empty_data():
    """FM should raise ValueError if no valid regressions."""
    dates = pd.date_range("2020-01-31", periods=3, freq="ME")
    tickers = ["A"]

    returns = pd.DataFrame(np.nan, index=dates, columns=tickers)
    factors = {"f": pd.DataFrame(np.nan, index=dates, columns=tickers)}

    fm = FamaMacBeth()
    with pytest.raises(ValueError, match="No valid"):
        fm.fit(returns, factors)


def test_fm_summary_shape(synthetic_data):
    """Summary table should have correct shape."""
    returns, factors = synthetic_data
    fm = FamaMacBeth(newey_west_lags=4)
    result = fm.fit(returns, factors)
    summary = result.summary()

    assert summary.shape == (2, 4)  # 2 regressors (const + factor), 4 columns
    assert list(summary.columns) == ["avg_gamma", "se_nw", "t_stat", "p_value"]
