"""
Quality factor: Return on Equity (ROE) or gross profitability.

Reference:
    Novy-Marx (2013), "The Other Side of Value: The Gross Profitability Premium"
    Fama & French (2015) — RMW factor (Robust Minus Weak profitability)

⭐ CRITIQUE ENTRETIEN [📊 SQUAREPOINT]:
    Q: "How do you handle the lag in fundamental data?"
    A: Accounting data has a reporting lag (10-K filed ~60-90 days after fiscal year-end).
       Must use point-in-time data: only use a filing after its report date, not its period-end.
       In backtesting, we lag fundamentals by at least 1 quarter to avoid look-ahead bias.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import Factor


class QualityFactor(Factor):
    """Quality factor based on ROE or gross profitability.

    Requires `fundamentals` DataFrame in kwargs with a 'roe' or 'gross_profit_margin' column.
    If unavailable, returns an empty Series (factor is dropped from regression).
    """

    def __init__(self, metric: str = "roe") -> None:
        self._metric = metric

    @property
    def name(self) -> str:
        return f"Quality_{self._metric}"

    def compute(self, prices: pd.DataFrame, date: pd.Timestamp, **kwargs) -> pd.Series:
        fundamentals: pd.DataFrame | None = kwargs.get("fundamentals")

        if fundamentals is None or self._metric not in fundamentals.columns:
            return pd.Series(dtype=float, name=self.name)

        # Use most recent available data as of `date` (with built-in lag)
        fund_at_date = fundamentals.loc[:date]
        if fund_at_date.empty:
            return pd.Series(dtype=float, name=self.name)

        quality = fund_at_date[self._metric].iloc[-1]
        quality.name = self.name
        return quality.dropna()
