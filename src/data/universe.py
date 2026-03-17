"""
Universe construction and filtering.

Applies standard filters to avoid biases:
    - Survivorship bias mitigation (use point-in-time constituents if available)
    - Liquidity filter (minimum market cap, minimum trading days)
    - Price filter (exclude penny stocks)
    - Look-ahead bias prevention (filter applied at each rebalancing date using only past data)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class UniverseFilter:
    """Filter the investable universe at each rebalancing date.

    Parameters
    ----------
    min_market_cap : float
        Minimum market capitalisation in USD (default 1e9 = $1B).
    min_trading_days : int
        Minimum number of non-NaN trading days in the lookback window (default 252).
    price_floor : float
        Minimum stock price to avoid penny stocks (default 5.0).

    ⭐ CRITIQUE ENTRETIEN — Common pitfalls:
        1. Survivorship bias: using today's index constituents to backtest the past.
           Fix: use point-in-time membership lists, or at minimum acknowledge the bias.
        2. Look-ahead bias: filtering on future data (e.g. "stocks that survived until 2024").
           Fix: apply filters using only data available at each rebalancing date t.
    """

    def __init__(
        self,
        min_market_cap: float = 1e9,
        min_trading_days: int = 252,
        price_floor: float = 5.0,
    ) -> None:
        self.min_market_cap = min_market_cap
        self.min_trading_days = min_trading_days
        self.price_floor = price_floor

    def apply(
        self,
        prices: pd.DataFrame,
        market_caps: pd.DataFrame | None,
        date: pd.Timestamp,
        lookback: int = 252,
    ) -> list[str]:
        """Return the list of eligible tickers at a given rebalancing date.

        Parameters
        ----------
        prices : pd.DataFrame
            Full price panel (T x N).
        market_caps : pd.DataFrame or None
            Market cap panel (T x N). If None, market cap filter is skipped.
        date : pd.Timestamp
            The rebalancing date (only data up to this date is used).
        lookback : int
            Number of trading days to look back for the trading-days filter.

        Returns
        -------
        list[str]
            Tickers passing all filters.
        """
        # Restrict to data available at `date` (no look-ahead)
        hist_prices = prices.loc[:date]

        # --- Filter 1: sufficient trading history ---
        lookback_prices = hist_prices.iloc[-lookback:]
        valid_days = lookback_prices.notna().sum()
        pass_trading = valid_days[valid_days >= self.min_trading_days].index.tolist()

        # --- Filter 2: price floor ---
        last_price = hist_prices.iloc[-1]
        pass_price = last_price[last_price >= self.price_floor].dropna().index.tolist()

        # --- Filter 3: market cap ---
        if market_caps is not None:
            hist_mcap = market_caps.loc[:date]
            last_mcap = hist_mcap.iloc[-1]
            pass_mcap = last_mcap[last_mcap >= self.min_market_cap].dropna().index.tolist()
        else:
            pass_mcap = pass_trading  # no filter if data unavailable

        # Intersection of all filters
        eligible = sorted(set(pass_trading) & set(pass_price) & set(pass_mcap))
        logger.info("Universe at %s: %d stocks (from %d)", date.date(), len(eligible), len(prices.columns))
        return eligible
