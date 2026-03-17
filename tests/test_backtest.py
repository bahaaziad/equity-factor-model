"""
Tests for backtest portfolio construction and performance analytics.
"""

import numpy as np
import pandas as pd
import pytest

from src.backtest.portfolio import (
    construct_long_short,
    compute_turnover,
    apply_transaction_costs,
)
from src.backtest.performance import PerformanceAnalyzer


class TestPortfolioConstruction:

    def test_long_short_weights_sum(self):
        """Long weights sum to 1, short weights sum to -1."""
        pred = pd.Series(np.random.randn(100), index=[f"S{i}" for i in range(100)])
        pw = construct_long_short(pred, n_quantiles=10, weighting="equal")
        assert abs(pw.long_weights.sum() - 1.0) < 1e-10
        assert abs(pw.short_weights.sum() + 1.0) < 1e-10

    def test_long_has_highest_predicted(self):
        """Long portfolio should contain the stocks with highest predicted returns."""
        pred = pd.Series(range(100), index=[f"S{i}" for i in range(100)], dtype=float)
        pw = construct_long_short(pred, n_quantiles=10, weighting="equal")
        # Top decile = S90..S99
        for ticker in pw.long_weights.index:
            assert int(ticker[1:]) >= 90

    def test_short_has_lowest_predicted(self):
        pred = pd.Series(range(100), index=[f"S{i}" for i in range(100)], dtype=float)
        pw = construct_long_short(pred, n_quantiles=10, weighting="equal")
        for ticker in pw.short_weights.index:
            assert int(ticker[1:]) < 10


class TestTurnover:

    def test_identical_portfolios_zero_turnover(self):
        w = pd.Series([0.5, 0.5], index=["A", "B"])
        assert compute_turnover(w, w) == 0.0

    def test_complete_rebalance_full_turnover(self):
        w_old = pd.Series([1.0, 0.0], index=["A", "B"])
        w_new = pd.Series([0.0, 1.0], index=["A", "B"])
        assert compute_turnover(w_old, w_new) == pytest.approx(1.0)

    def test_new_stock_entry(self):
        """Adding a stock not in previous portfolio."""
        w_old = pd.Series([1.0], index=["A"])
        w_new = pd.Series([0.5, 0.5], index=["A", "B"])
        turn = compute_turnover(w_old, w_new)
        # |0.5-1.0| + |0.5-0| = 1.0, /2 = 0.5
        assert turn == pytest.approx(0.5)


class TestTransactionCosts:

    def test_zero_turnover_no_cost(self):
        assert apply_transaction_costs(0.01, turnover=0.0, cost_bps=5) == 0.01

    def test_positive_cost(self):
        net = apply_transaction_costs(0.01, turnover=0.5, cost_bps=10)
        # cost = 2 * 0.5 * 10/10000 = 0.001
        assert net == pytest.approx(0.01 - 0.001)


class TestPerformanceAnalyzer:

    def test_sharpe_on_constant_returns(self):
        """Constant positive returns → infinite Sharpe (or very large)."""
        r = pd.Series([0.01] * 60)
        pa = PerformanceAnalyzer(periods_per_year=12)
        metrics = pa.compute_all(r)
        assert metrics["sharpe"] > 10  # effectively infinite

    def test_zero_returns_zero_sharpe(self):
        r = pd.Series([0.0] * 60)
        pa = PerformanceAnalyzer(periods_per_year=12)
        metrics = pa.compute_all(r)
        assert metrics["sharpe"] == 0.0

    def test_max_drawdown_is_negative(self):
        np.random.seed(42)
        r = pd.Series(0.001 + 0.05 * np.random.randn(120))
        pa = PerformanceAnalyzer()
        metrics = pa.compute_all(r)
        assert metrics["max_drawdown"] <= 0

    def test_win_rate_reasonable(self):
        np.random.seed(42)
        r = pd.Series(0.005 + 0.03 * np.random.randn(120))
        pa = PerformanceAnalyzer()
        metrics = pa.compute_all(r)
        assert 0 <= metrics["win_rate"] <= 1

    def test_monthly_table_shape(self):
        dates = pd.date_range("2020-01-31", periods=24, freq="ME")
        r = pd.Series(np.random.randn(24) * 0.01, index=dates)
        pa = PerformanceAnalyzer()
        table = pa.monthly_returns_table(r)
        assert table.shape[0] == 2  # 2 years
        assert table.shape[1] == 12  # 12 months
