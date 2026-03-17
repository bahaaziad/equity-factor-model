"""
Fama-MacBeth (1973) cross-sectional regression with Newey-West standard errors.

This is the central statistical engine of the factor model.

=== METHODOLOGY ===

Two-pass procedure:
    Pass 1 (cross-sectional, at each date t):
        r_{i,t+1} = γ₀,t + Σ_k γ_{k,t} · f_{i,k,t} + ε_{i,t+1}

        where f_{i,k,t} = stock i's exposure to factor k (e.g. momentum score),
        and r_{i,t+1} = realised return over [t, t+1].

    Pass 2 (time-series aggregation):
        γ̂_k = (1/T) Σ_t γ_{k,t}     (average factor risk premium)
        se(γ̂_k) = Newey-West adjusted standard error

⭐ CRITIQUE ENTRETIEN [🏛️ CITADEL]:
    Q: "Why not just run a pooled panel regression?"
    A: Pooled OLS assumes i.i.d. errors. In the cross-section of returns, errors are
       cross-sectionally correlated (common factors!). FM naturally handles this because
       each γ_t is estimated from a single cross-section, and we only aggregate over time.

    Q: "Why Newey-West?"
    A: The time series {γ_{k,t}} may be serially correlated (e.g. monthly factor premia
       are persistent). OLS standard errors on the time-series mean would be biased downward,
       leading to inflated t-stats. Newey-West corrects for autocorrelation up to L lags.

    Q: "What's the EIV (errors-in-variables) problem in FM?"
    A: In pass 1, factor exposures f_{i,k,t} are estimated (not observed). This introduces
       measurement error → attenuation bias on γ_k. Shanken (1992) correction adjusts
       the standard errors. For portfolio-level analysis, EIV is less severe.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

logger = logging.getLogger(__name__)


@dataclass
class FMResult:
    """Container for Fama-MacBeth regression results.

    Attributes
    ----------
    gamma_ts : pd.DataFrame
        Time series of cross-sectional regression coefficients (T x K+1).
        Columns: ['const', factor_1, ..., factor_K].
    avg_gamma : pd.Series
        Time-series average of each γ_k.
    se_nw : pd.Series
        Newey-West standard errors.
    t_stats : pd.Series
        t-statistics = avg_gamma / se_nw.
    p_values : pd.Series
        Two-sided p-values.
    n_periods : int
        Number of cross-sectional regressions.
    avg_r_squared : float
        Average cross-sectional R² across all periods.
    """

    gamma_ts: pd.DataFrame
    avg_gamma: pd.Series
    se_nw: pd.Series
    t_stats: pd.Series
    p_values: pd.Series
    n_periods: int
    avg_r_squared: float

    def summary(self) -> pd.DataFrame:
        """Return a summary table akin to statsmodels output."""
        return pd.DataFrame({
            "avg_gamma": self.avg_gamma,
            "se_nw": self.se_nw,
            "t_stat": self.t_stats,
            "p_value": self.p_values,
        })


class FamaMacBeth:
    """Fama-MacBeth cross-sectional regression.

    Parameters
    ----------
    newey_west_lags : int
        Number of lags for the Newey-West HAC estimator (default 6).
        Rule of thumb: floor(T^{1/3}) or 0.75 * T^{1/3}.
    add_intercept : bool
        Whether to add a constant term in the cross-sectional regression (default True).

    Example
    -------
    >>> fm = FamaMacBeth(newey_west_lags=6)
    >>> result = fm.fit(returns, factor_panel)
    >>> print(result.summary())
    """

    def __init__(self, newey_west_lags: int = 6, add_intercept: bool = True) -> None:
        self.newey_west_lags = newey_west_lags
        self.add_intercept = add_intercept

    def fit(
        self,
        returns: pd.DataFrame,
        factor_exposures: dict[str, pd.DataFrame],
    ) -> FMResult:
        """Run the full Fama-MacBeth procedure.

        Parameters
        ----------
        returns : pd.DataFrame
            Forward returns panel (T x N). Entry [t, i] = r_{i, t→t+1}.
        factor_exposures : dict[str, pd.DataFrame]
            Mapping factor_name → DataFrame (T x N) of cross-sectional exposures.
            Each DataFrame should be aligned with `returns` (same index and columns).

        Returns
        -------
        FMResult
            Full regression output with Newey-West adjusted inference.
        """
        factor_names = list(factor_exposures.keys())
        dates = returns.index
        tickers = returns.columns

        gamma_records: list[dict[str, float]] = []
        r_squareds: list[float] = []

        for t_idx in range(len(dates) - 1):
            date = dates[t_idx]

            # --- Dependent variable: forward return ---
            y = returns.iloc[t_idx + 1]  # r_{i, t+1}

            # --- Regressors: factor exposures at date t ---
            X_dict = {}
            for fname in factor_names:
                X_dict[fname] = factor_exposures[fname].iloc[t_idx]

            X = pd.DataFrame(X_dict)

            # Align: keep only stocks with non-NaN y and all factors
            valid = y.dropna().index.intersection(X.dropna().index)
            if len(valid) < max(len(factor_names) + 2, 30):
                continue  # not enough stocks for meaningful regression

            y_valid = y.loc[valid].values
            X_valid = X.loc[valid].values

            # Add intercept
            if self.add_intercept:
                X_valid = np.column_stack([np.ones(len(valid)), X_valid])
                cols = ["const"] + factor_names
            else:
                cols = factor_names

            # --- OLS: γ_t = (X'X)^{-1} X'y ---
            try:
                gamma_t, residuals, rank, sv = np.linalg.lstsq(X_valid, y_valid, rcond=None)
            except np.linalg.LinAlgError:
                continue

            gamma_records.append(dict(zip(cols, gamma_t)))

            # R² for this cross-section
            y_hat = X_valid @ gamma_t
            ss_res = np.sum((y_valid - y_hat) ** 2)
            ss_tot = np.sum((y_valid - y_valid.mean()) ** 2)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            r_squareds.append(r2)

        # --- Pass 2: aggregate γ_t over time ---
        gamma_ts = pd.DataFrame(gamma_records)
        T = len(gamma_ts)

        if T == 0:
            raise ValueError("No valid cross-sectional regressions were computed.")

        avg_gamma = gamma_ts.mean()
        se_nw = self._newey_west_se(gamma_ts, self.newey_west_lags)
        t_stats = avg_gamma / se_nw
        p_values = 2 * (1 - sp_stats.t.cdf(np.abs(t_stats), df=T - 1))

        return FMResult(
            gamma_ts=gamma_ts,
            avg_gamma=avg_gamma,
            se_nw=pd.Series(se_nw, index=avg_gamma.index),
            t_stats=pd.Series(t_stats, index=avg_gamma.index),
            p_values=pd.Series(p_values, index=avg_gamma.index),
            n_periods=T,
            avg_r_squared=float(np.mean(r_squareds)),
        )

    @staticmethod
    def _newey_west_se(gamma_ts: pd.DataFrame, max_lag: int) -> np.ndarray:
        """Compute Newey-West HAC standard errors for the time-series mean.

        For each factor k, the variance of γ̄_k is:

            Var(γ̄_k) = (1/T²) [ Σ_t (γ_{k,t} - γ̄_k)²
                         + 2 Σ_{j=1}^{L} w_j Σ_{t=j+1}^{T} (γ_{k,t} - γ̄_k)(γ_{k,t-j} - γ̄_k) ]

        where w_j = 1 - j/(L+1) is the Bartlett kernel weight.

        Parameters
        ----------
        gamma_ts : pd.DataFrame
            (T x K) time series of coefficients.
        max_lag : int
            Truncation lag L.

        Returns
        -------
        np.ndarray
            Standard errors (length K).
        """
        T, K = gamma_ts.shape
        values = gamma_ts.values
        mean = values.mean(axis=0)
        demean = values - mean

        # Lag-0 autocovariance
        S = (demean.T @ demean) / T  # (K x K)

        # Add lagged autocovariances with Bartlett weights
        for j in range(1, max_lag + 1):
            w_j = 1.0 - j / (max_lag + 1)
            cov_j = (demean[j:].T @ demean[:-j]) / T
            S += w_j * (cov_j + cov_j.T)

        # Variance of the mean = S / T
        var_mean = np.diag(S) / T
        se = np.sqrt(np.maximum(var_mean, 0.0))
        return se
