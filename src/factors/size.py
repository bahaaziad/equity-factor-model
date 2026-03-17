"""
Size factor: negative log market capitalisation (small = high expected return).

Reference:
    Banz (1981), "The Relationship Between Return and Market Value of Common Stocks"

Convention: sign flipped so that positive exposure = predicted higher return (small cap).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import Factor


class SizeFactor(Factor):
    """Negative log market cap factor.

    If market_caps DataFrame is not available, uses price as a (very crude) proxy.
    """

    @property
    def name(self) -> str:
        return "Size_neg_log_mcap"

    def compute(self, prices: pd.DataFrame, date: pd.Timestamp, **kwargs) -> pd.Series:
        market_caps: pd.DataFrame | None = kwargs.get("market_caps")

        if market_caps is not None:
            hist_mcap = market_caps.loc[:date]
            mcap = hist_mcap.iloc[-1]
        else:
            # Crude proxy: use price (shares outstanding missing)
            mcap = prices.loc[:date].iloc[-1]

        size = -np.log(mcap.clip(lower=1.0))  # flip sign: small → high score
        size.name = self.name
        return size.dropna()
