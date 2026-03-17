"""
Data loader for equity returns and fundamental data.

Sources:
    - Yahoo Finance (via yfinance): daily prices, market caps
    - Kenneth French Data Library (via pandas-datareader): Fama-French factors, risk-free rate
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import pandas_datareader.data as pdr

logger = logging.getLogger(__name__)


class PriceLoader:
    """Download and cache daily adjusted close prices from Yahoo Finance.

    Parameters
    ----------
    cache_dir : Path or str
        Directory to store cached parquet files. Created if it doesn't exist.

    Example
    -------
    >>> loader = PriceLoader(cache_dir="data/cache")
    >>> prices = loader.get_prices(["AAPL", "MSFT"], start="2010-01-01", end="2023-12-31")
    >>> prices.shape  # (T, 2) — daily adjusted close
    """

    def __init__(self, cache_dir: str | Path = "data/cache") -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_prices(
        self,
        tickers: list[str],
        start: str,
        end: str,
        field: str = "Adj Close",
    ) -> pd.DataFrame:
        """Fetch adjusted close prices, with local caching.

        Parameters
        ----------
        tickers : list[str]
            Equity tickers (e.g. ["AAPL", "MSFT"]).
        start, end : str
            Date range in "YYYY-MM-DD" format.
        field : str
            Price field to extract (default "Adj Close").

        Returns
        -------
        pd.DataFrame
            Index = DatetimeIndex, columns = tickers. NaN for missing days.
        """
        cache_path = self.cache_dir / f"prices_{start}_{end}.parquet"

        if cache_path.exists():
            logger.info("Loading cached prices from %s", cache_path)
            prices = pd.read_parquet(cache_path)
            # Check if all requested tickers are in cache
            missing = set(tickers) - set(prices.columns)
            if not missing:
                return prices[tickers]
            logger.info("Cache miss for %d tickers, re-downloading", len(missing))

        logger.info("Downloading prices for %d tickers from Yahoo Finance", len(tickers))
        raw = yf.download(tickers, start=start, end=end, auto_adjust=False, progress=False)

        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw[field]
        else:
            # Single ticker case
            prices = raw[[field]].rename(columns={field: tickers[0]})

        prices.to_parquet(cache_path)
        return prices

    def compute_returns(
        self,
        prices: pd.DataFrame,
        period: str = "daily",
    ) -> pd.DataFrame:
        """Compute simple returns from prices.

        Parameters
        ----------
        prices : pd.DataFrame
            Adjusted close prices (T x N).
        period : str
            "daily" for daily returns, "monthly" for monthly returns.

        Returns
        -------
        pd.DataFrame
            Simple returns r_{t} = P_t / P_{t-1} - 1.
        """
        if period == "monthly":
            prices = prices.resample("ME").last()

        returns = prices.pct_change().iloc[1:]  # drop first NaN row
        return returns


class FrenchDataLoader:
    """Load Fama-French factor data from Kenneth French's data library.

    Provides:
        - Market excess return (Mkt-RF)
        - SMB, HML, RMW, CMA (Fama-French 5 factors)
        - Risk-free rate (RF)
        - Momentum factor (Mom)

    Example
    -------
    >>> ff = FrenchDataLoader()
    >>> factors = ff.get_ff5_monthly()
    >>> factors.columns  # ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'RF']
    """

    @staticmethod
    def get_ff5_monthly(start: str = "2005-01", end: str = "2024-12") -> pd.DataFrame:
        """Fetch Fama-French 5 factors (monthly).

        Returns
        -------
        pd.DataFrame
            Monthly factor returns in decimal (not percent).
            Index = PeriodIndex (monthly).
        """
        ff5 = pdr.DataReader(
            "F-F_Research_Data_5_Factors_2x3", "famafrench", start=start, end=end
        )
        df = ff5[0] / 100.0  # convert from percent to decimal
        logger.info("Loaded FF5 factors: %d months", len(df))
        return df

    @staticmethod
    def get_momentum_monthly(start: str = "2005-01", end: str = "2024-12") -> pd.DataFrame:
        """Fetch Fama-French momentum factor (monthly).

        Returns
        -------
        pd.DataFrame
            Single-column DataFrame with 'Mom' factor returns in decimal.
        """
        mom = pdr.DataReader(
            "F-F_Momentum_Factor", "famafrench", start=start, end=end
        )
        df = mom[0] / 100.0
        df.columns = ["Mom"]
        logger.info("Loaded Momentum factor: %d months", len(df))
        return df

    @staticmethod
    def get_risk_free_monthly(start: str = "2005-01", end: str = "2024-12") -> pd.Series:
        """Extract monthly risk-free rate from FF5 data.

        Returns
        -------
        pd.Series
            Monthly risk-free rate in decimal.
        """
        ff5 = FrenchDataLoader.get_ff5_monthly(start, end)
        return ff5["RF"]
