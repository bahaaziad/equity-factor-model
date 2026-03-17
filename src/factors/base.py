"""
Abstract base class for all factor implementations.

Every factor must implement `compute()` which returns a cross-sectional
Series of factor exposures at a given date.

Design rationale:
    - Each factor is a standalone class → easy to add/remove factors
    - Uniform interface → factors are plug-and-play in the regression pipeline
    - `compute()` receives only data available up to `date` → no look-ahead bias by construction
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Factor(ABC):
    """Abstract base class for cross-sectional equity factors.

    Subclasses must implement:
        - `compute(prices, date, **kwargs) -> pd.Series`
        - `name` property

    Convention:
        Positive factor value = predicted higher future return.
        (Flip sign in subclass if needed, e.g. for size where small = high return.)
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable factor name (e.g. 'Momentum_12_1')."""
        ...

    @abstractmethod
    def compute(
        self,
        prices: pd.DataFrame,
        date: pd.Timestamp,
        **kwargs,
    ) -> pd.Series:
        """Compute cross-sectional factor exposures at a given date.

        Parameters
        ----------
        prices : pd.DataFrame
            Full price history (T x N). Implementation must only use data up to `date`.
        date : pd.Timestamp
            The observation date.
        **kwargs
            Additional data (e.g. fundamentals DataFrame).

        Returns
        -------
        pd.Series
            Index = tickers, values = raw factor exposures.
            NaN for stocks where the factor cannot be computed.
        """
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
