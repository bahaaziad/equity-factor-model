"""
Performance analytics for backtested portfolio returns.

Computes:
    - Annualized return, volatility, Sharpe ratio
    - Maximum drawdown and drawdown duration
    - Newey-West t-statistic on mean return (is alpha significantly ≠ 0?)
    - Skewness, kurtosis (tail risk)
    - Calmar ratio (return / max drawdown)

⭐ CRITIQUE ENTRETIEN [LES DEUX]:
    Q: "Your backtest shows Sharpe = 1.5. Do you trust it?"
    A: Probably overstated. Common sources of inflated backtested Sharpe:
       1. Survivorship bias (backtest on survivors only)
       2. Transaction costs underestimated (especially in small caps)
       3. Look-ahead bias in factor construction or hyperparameter tuning
       4. Data-mining: tested 100 factors, reported the best one
       Rule of thumb (Harvey, Liu & Zhu, 2016): a factor needs t-stat > 3.0
       (not 2.0) to be considered significant after multiple testing correction.

    Q: "How do you compute the Sharpe ratio for a long-short portfolio?"
    A: SR = E[r_LS] / σ(r_LS). Since the portfolio is dollar-neutral (long $1,
       short $1), there's no capital invested → the return IS the excess return.
       No need to subtract the risk-free rate (it cancels in long - short).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


class PerformanceAnalyzer:
    """Compute standard performance metrics on a return series.

    Parameters
    ----------
    periods_per_year : int
        Number of return observations per year (12 for monthly, 252 for daily).
    """

    def __init__(self, periods_per_year: int = 12) -> None:
        self.periods_per_year = periods_per_year

    def compute_all(self, returns: pd.Series) -> dict[str, float]:
        """Compute all metrics. Returns a flat dict.

        Parameters
        ----------
        returns : pd.Series
            Period returns (e.g. monthly).

        Returns
        -------
        dict[str, float]
        """
        r = returns.dropna()
        T = len(r)
        if T < 2:
            return {"error": np.nan}

        ann_factor = self.periods_per_year

        mean_ret = r.mean()
        std_ret = r.std(ddof=1)

        ann_return = mean_ret * ann_factor
        ann_vol = std_ret * np.sqrt(ann_factor)
        sharpe = ann_return / ann_vol if ann_vol > 0 else 0.0

        # Max drawdown
        cumulative = (1 + r).cumprod()
        running_max = cumulative.cummax()
        drawdowns = cumulative / running_max - 1
        max_dd = drawdowns.min()

        # Calmar ratio
        calmar = ann_return / abs(max_dd) if max_dd != 0 else 0.0

        # Newey-West t-stat on mean return
        t_stat_nw = self._nw_tstat(r.values, max_lag=int(np.floor(T ** (1 / 3))))

        # Higher moments
        skew = float(sp_stats.skew(r.values))
        kurt = float(sp_stats.kurtosis(r.values))  # excess kurtosis

        # Win rate
        win_rate = (r > 0).mean()

        return {
            "ann_return": float(ann_return),
            "ann_vol": float(ann_vol),
            "sharpe": float(sharpe),
            "max_drawdown": float(max_dd),
            "calmar": float(calmar),
            "t_stat_nw": float(t_stat_nw),
            "skewness": skew,
            "excess_kurtosis": kurt,
            "win_rate": float(win_rate),
            "n_periods": T,
        }

    @staticmethod
    def _nw_tstat(x: np.ndarray, max_lag: int) -> float:
        """Newey-West t-statistic for H₀: E[x] = 0.

        Parameters
        ----------
        x : np.ndarray
            Time series of observations.
        max_lag : int
            Truncation lag for Bartlett kernel.

        Returns
        -------
        float
            t-statistic.
        """
        T = len(x)
        mean = x.mean()
        demean = x - mean

        # Lag-0 variance
        gamma_0 = np.sum(demean ** 2) / T

        # Bartlett-weighted autocovariances
        S = gamma_0
        for j in range(1, max_lag + 1):
            w_j = 1.0 - j / (max_lag + 1)
            gamma_j = np.sum(demean[j:] * demean[:-j]) / T
            S += 2 * w_j * gamma_j

        var_mean = S / T
        se = np.sqrt(max(var_mean, 1e-20))
        return float(mean / se)

    @staticmethod
    def monthly_returns_table(returns: pd.Series) -> pd.DataFrame:
        """Create a year × month return heatmap table.

        Parameters
        ----------
        returns : pd.Series
            Monthly returns with DatetimeIndex.

        Returns
        -------
        pd.DataFrame
            Rows = years, columns = months (1–12). Values = returns.
        """
        df = returns.to_frame("ret")
        df["year"] = df.index.year
        df["month"] = df.index.month
        return df.pivot(index="year", columns="month", values="ret")
