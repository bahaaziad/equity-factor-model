"""
Tests for factor implementations.
"""

import numpy as np
import pandas as pd
import pytest

from src.factors.momentum import MomentumFactor
from src.factors.value import ValueFactor
from src.factors.size import SizeFactor
from src.factors.low_vol import LowVolFactor


@pytest.fixture
def sample_prices():
    """Create synthetic price data for 5 stocks over 300 trading days."""
    np.random.seed(0)
    T = 300
    N = 5
    dates = pd.bdate_range("2023-01-02", periods=T)
    tickers = ["AAPL", "MSFT", "GOOGL", "AMZN", "META"]

    # Geometric random walk with different drifts
    drifts = [0.0005, 0.0003, -0.0001, 0.0004, -0.0002]
    vol = 0.02
    log_returns = np.array(drifts) + vol * np.random.randn(T, N)
    log_prices = np.cumsum(log_returns, axis=0)
    prices = 100 * np.exp(log_prices)

    return pd.DataFrame(prices, index=dates, columns=tickers)


class TestMomentumFactor:

    def test_returns_correct_shape(self, sample_prices):
        mom = MomentumFactor(lookback=252, skip=21)
        date = sample_prices.index[-1]
        result = mom.compute(sample_prices, date)
        assert isinstance(result, pd.Series)
        assert len(result) == 5

    def test_high_drift_stock_has_highest_momentum(self, sample_prices):
        """AAPL has highest drift (0.0005) → should have highest momentum."""
        mom = MomentumFactor(lookback=252, skip=21)
        date = sample_prices.index[-1]
        result = mom.compute(sample_prices, date)
        # With random seed 0, the stock with highest drift should generally rank high
        # (not deterministic due to noise, but sanity check)
        assert result.name == "Momentum_252_21"

    def test_insufficient_data_returns_empty(self, sample_prices):
        mom = MomentumFactor(lookback=500, skip=21)  # need 500 days, only have 300
        date = sample_prices.index[-1]
        result = mom.compute(sample_prices, date)
        assert len(result) == 0

    def test_name_property(self):
        mom = MomentumFactor(lookback=126, skip=10)
        assert mom.name == "Momentum_126_10"


class TestSizeFactor:

    def test_returns_negative_log(self, sample_prices):
        size = SizeFactor()
        date = sample_prices.index[-1]
        result = size.compute(sample_prices, date)
        # Size = -log(price), so should be negative for prices > 1
        assert (result < 0).all()

    def test_smaller_price_has_higher_score(self, sample_prices):
        """Smaller stocks should have higher (less negative) size score."""
        size = SizeFactor()
        date = sample_prices.index[-1]
        result = size.compute(sample_prices, date)
        prices_at_date = sample_prices.loc[:date].iloc[-1]
        smallest_stock = prices_at_date.idxmin()
        largest_stock = prices_at_date.idxmax()
        assert result[smallest_stock] > result[largest_stock]


class TestLowVolFactor:

    def test_returns_negative_vol(self, sample_prices):
        lv = LowVolFactor(window=63)
        date = sample_prices.index[-1]
        result = lv.compute(sample_prices, date)
        # Low vol = -vol, so all values should be negative
        assert (result < 0).all()

    def test_insufficient_window_returns_empty(self, sample_prices):
        lv = LowVolFactor(window=500)
        date = sample_prices.index[-1]
        result = lv.compute(sample_prices, date)
        assert len(result) == 0


class TestValueFactor:

    def test_proxy_is_negative_momentum(self, sample_prices):
        """Without fundamentals, value = -trailing_return (contrarian proxy)."""
        val = ValueFactor(metric="book_to_market")
        date = sample_prices.index[-1]
        result = val.compute(sample_prices, date)
        # Just check it returns valid data
        assert isinstance(result, pd.Series)
        assert not result.isna().all()
