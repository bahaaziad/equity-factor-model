"""
Value factor: Book-to-Market ratio (B/M) or Earnings-to-Price (E/P).

Reference:
    Fama & French (1992), "The Cross-Section of Expected Stock Returns"

⭐ CRITIQUE ENTRETIEN [🏛️ CITADEL]:
    Q: "Value has underperformed for a decade. Is the factor dead?"
    A: Crowding + duration mismatch (growth stocks = long-duration assets, compressed
       by low rates). Post-2022 rate normalization → value is recovering. Key: factor
       timing ≠ factor existence. The Fama-MacBeth risk premium may have a time-varying
       component — doesn't mean expected premium is zero.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import Factor


class ValueFactor(Factor):
    """Book-to-Market (or E/P) cross-sectional factor.

    Note: Requires a `fundamentals` DataFrame passed via kwargs.
    If unavailable, uses inverse of trailing 12-month return as a crude proxy
    (contrarian value).

    Parameters
    ----------
    metric : str
        "book_to_market" or "earnings_to_price". Default "book_to_market".
    """

    def __init__(self, metric: str = "book_to_market") -> None:
        self._metric = metric

    @property
    def name(self) -> str:
        return f"Value_{self._metric}"

    def compute(self, prices: pd.DataFrame, date: pd.Timestamp, **kwargs) -> pd.Series:
        """Compute value factor at date.

        If fundamentals DataFrame is provided in kwargs['fundamentals'],
        use B/M or E/P. Otherwise, fall back to crude contrarian proxy.
        """
        fundamentals: pd.DataFrame | None = kwargs.get("fundamentals")

        if fundamentals is not None and self._metric in fundamentals.columns:
            # Use actual fundamental data (point-in-time)
            fund_at_date = fundamentals.loc[:date].iloc[-1]
            value = fund_at_date  # already a cross-section
        else:
            # Crude proxy: negative momentum (contrarian)
            # Low past return ≈ "cheap" relative to peers
            hist = prices.loc[:date]
            if len(hist) < 252:
                return pd.Series(dtype=float, name=self.name)
            trailing_ret = hist.iloc[-1] / hist.iloc[-252] - 1.0
            value = -trailing_ret  # flip sign: low return → high value score

        value.name = self.name
        return value.dropna()
