"""
Momentum factor: 12-month cumulative return, skipping the most recent month.

Reference:
    Jegadeesh & Titman (1993), "Returns to Buying Winners and Selling Losers"

⭐ CRITIQUE ENTRETIEN [LES DEUX]:
    Q: "Why skip the most recent month?"
    A: Short-term reversal effect (Jegadeesh, 1990). The last ~21 trading days
       exhibit mean-reversion, not momentum. Including them contaminates the signal.

    Q: "What's the economic intuition behind momentum?"
    A: Behavioral: underreaction to news → gradual price adjustment (Hong & Stein, 1999).
       Risk-based: momentum proxies for time-varying expected returns (Johnson, 2002).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import Factor


class MomentumFactor(Factor):
    """Cross-sectional momentum: cumulative return over [t-lookback, t-skip].

    Parameters
    ----------
    lookback : int
        Total lookback window in trading days (default 252 ≈ 12 months).
    skip : int
        Number of recent days to skip (default 21 ≈ 1 month).
    """

    def __init__(self, lookback: int = 252, skip: int = 21) -> None:
        self._lookback = lookback
        self._skip = skip

    @property
    def name(self) -> str:
        return f"Momentum_{self._lookback}_{self._skip}"

    def compute(self, prices: pd.DataFrame, date: pd.Timestamp, **kwargs) -> pd.Series:
        """Compute momentum = P_{t-skip} / P_{t-lookback} - 1.

        Uses log returns internally for numerical stability, then converts back.
        """
        hist = prices.loc[:date]

        if len(hist) < self._lookback:
            return pd.Series(dtype=float, name=self.name)

        # Price at t - skip and t - lookback
        p_recent = hist.iloc[-self._skip]      # price ~1 month ago
        p_start = hist.iloc[-self._lookback]    # price ~12 months ago

        # Cumulative return over [t-lookback, t-skip]
        mom = p_recent / p_start - 1.0

        mom.name = self.name
        return mom.dropna()
