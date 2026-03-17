"""
Low-Volatility factor: negative realised volatility (low vol = high expected return).

Reference:
    Ang, Hodrick, Xing & Zhang (2006), "The Cross-Section of Volatility and Expected Returns"

The low-vol anomaly: stocks with lower volatility earn higher risk-adjusted returns.
This contradicts CAPM (which predicts higher beta → higher return) and is one of the
most robust anomalies in the cross-section.

⭐ CRITIQUE ENTRETIEN [LES DEUX]:
    Q: "Isn't low-vol just a bet on rates / a duration play?"
    A: Partially. Low-vol stocks tend to be bond-like (utilities, staples). But the anomaly
       persists after controlling for sector, suggesting a behavioral component (lottery
       preference, leverage constraints — Frazzini & Pedersen, 2014).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import Factor


class LowVolFactor(Factor):
    """Negative realised volatility over a rolling window.

    Parameters
    ----------
    window : int
        Number of trading days for vol estimation (default 63 ≈ 3 months).
    annualize : bool
        Whether to annualize (multiply by sqrt(252)). Default True.
    """

    def __init__(self, window: int = 63, annualize: bool = True) -> None:
        self._window = window
        self._annualize = annualize

    @property
    def name(self) -> str:
        return f"LowVol_{self._window}d"

    def compute(self, prices: pd.DataFrame, date: pd.Timestamp, **kwargs) -> pd.Series:
        hist = prices.loc[:date]
        if len(hist) < self._window + 1:
            return pd.Series(dtype=float, name=self.name)

        # Daily returns over the window
        window_prices = hist.iloc[-(self._window + 1):]
        rets = window_prices.pct_change().iloc[1:]

        vol = rets.std()
        if self._annualize:
            vol *= np.sqrt(252)

        low_vol = -vol  # flip: low vol → high score
        low_vol.name = self.name
        return low_vol.dropna()
