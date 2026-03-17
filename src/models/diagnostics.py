"""
Regression diagnostics for cross-sectional and time-series regressions.

Implements:
    1. VIF (Variance Inflation Factor) — detects multicollinearity
    2. Breusch-Pagan test — detects heteroskedasticity
    3. Durbin-Watson statistic — detects first-order autocorrelation
    4. Condition number — numerical stability of X'X

⭐ CRITIQUE ENTRETIEN [🏛️ CITADEL]:
    Q: "Your factor model has 5 factors. How do you check for multicollinearity?"
    A: Compute the VIF for each factor. VIF_k = 1 / (1 - R²_k), where R²_k is the
       R² from regressing factor k on all other factors. Rule of thumb: VIF > 5–10
       signals problematic collinearity. Fix: drop one factor, combine via PCA, or
       use Ridge (which is inherently robust to collinearity via ℓ₂ shrinkage).

    Q: "What happens to OLS if errors are heteroskedastic?"
    A: OLS estimator β̂ is still unbiased and consistent, but standard errors are
       WRONG (usually too small → inflated t-stats → false discoveries).
       Fix: use White (1980) heteroskedasticity-consistent standard errors, or GLS.

    Q: "Durbin-Watson = 1.2. Is that a problem?"
    A: DW ∈ [0, 4]. DW = 2 means no autocorrelation. DW < 2 → positive autocorrelation.
       DW = 1.2 → moderate positive autocorrelation in residuals. For Fama-MacBeth,
       this motivates Newey-West correction on the γ_t time series.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

logger = logging.getLogger(__name__)


@dataclass
class DiagnosticsResult:
    """Container for regression diagnostics."""

    vif: pd.Series                # VIF per factor
    condition_number: float       # condition number of X'X
    breusch_pagan_stat: float     # BP test statistic
    breusch_pagan_pvalue: float   # BP p-value
    durbin_watson: float          # DW statistic


def compute_vif(X: pd.DataFrame) -> pd.Series:
    """Compute Variance Inflation Factor for each column of X.

    VIF_k = 1 / (1 - R²_k)

    where R²_k is from regressing X_k on all other columns of X.

    Parameters
    ----------
    X : pd.DataFrame
        (N x K) factor exposure matrix. Should NOT include intercept.

    Returns
    -------
    pd.Series
        VIF for each factor. Index = column names.
    """
    X_arr = X.values
    n, K = X_arr.shape
    vifs = np.zeros(K)

    for k in range(K):
        y_k = X_arr[:, k]
        X_others = np.delete(X_arr, k, axis=1)
        X_others = np.column_stack([np.ones(n), X_others])  # add intercept

        beta, _, _, _ = np.linalg.lstsq(X_others, y_k, rcond=None)
        y_hat = X_others @ beta
        ss_res = np.sum((y_k - y_hat) ** 2)
        ss_tot = np.sum((y_k - y_k.mean()) ** 2)

        r_sq = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
        vifs[k] = 1.0 / (1.0 - r_sq) if r_sq < 1.0 else np.inf

    return pd.Series(vifs, index=X.columns, name="VIF")


def breusch_pagan_test(residuals: np.ndarray, X: np.ndarray) -> tuple[float, float]:
    """Breusch-Pagan test for heteroskedasticity.

    H₀: Var(ε_i) = σ² (homoskedasticity)
    H₁: Var(ε_i) = h(X_i'α) for some function h (heteroskedasticity)

    Test procedure:
        1. Run auxiliary regression: ε̂² = X α + u
        2. BP = n · R² of auxiliary regression ~ χ²(K)

    Parameters
    ----------
    residuals : np.ndarray
        OLS residuals (length N).
    X : np.ndarray
        Regressor matrix (N x K), including intercept.

    Returns
    -------
    tuple[float, float]
        (BP statistic, p-value).
    """
    n = len(residuals)
    e_sq = residuals ** 2

    # Auxiliary regression: e² on X
    beta_aux, _, _, _ = np.linalg.lstsq(X, e_sq, rcond=None)
    e_sq_hat = X @ beta_aux
    ss_reg = np.sum((e_sq_hat - e_sq.mean()) ** 2)
    ss_tot = np.sum((e_sq - e_sq.mean()) ** 2)

    r_sq_aux = ss_reg / ss_tot if ss_tot > 0 else 0.0
    K = X.shape[1] - 1  # exclude intercept from degrees of freedom

    bp_stat = n * r_sq_aux
    p_value = 1.0 - sp_stats.chi2.cdf(bp_stat, df=K)
    return float(bp_stat), float(p_value)


def durbin_watson(residuals: np.ndarray) -> float:
    """Durbin-Watson statistic for first-order autocorrelation.

    DW = Σ_{t=2}^{T} (e_t - e_{t-1})² / Σ_{t=1}^{T} e_t²

    DW ≈ 2(1 - ρ̂₁) where ρ̂₁ is the first-order autocorrelation.
    DW = 2 → no autocorrelation, DW < 2 → positive, DW > 2 → negative.
    """
    diff = np.diff(residuals)
    return float(np.sum(diff ** 2) / np.sum(residuals ** 2))


def condition_number(X: np.ndarray) -> float:
    """Condition number of X'X (measures numerical stability).

    High condition number (> 30) indicates near-singular design matrix,
    often caused by multicollinearity.
    """
    XtX = X.T @ X
    eigenvalues = np.linalg.eigvalsh(XtX)
    eigenvalues = eigenvalues[eigenvalues > 0]
    if len(eigenvalues) < 2:
        return np.inf
    return float(np.sqrt(eigenvalues.max() / eigenvalues.min()))


def full_diagnostics(
    y: np.ndarray,
    X: np.ndarray,
    factor_names: list[str],
) -> DiagnosticsResult:
    """Run all diagnostics on a single cross-sectional regression.

    Parameters
    ----------
    y : np.ndarray
        Dependent variable (length N).
    X : np.ndarray
        Regressor matrix (N x K+1), first column = intercept.
    factor_names : list[str]
        Names for columns 1..K of X (excluding intercept).

    Returns
    -------
    DiagnosticsResult
    """
    # OLS
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ beta

    # VIF on factors only (exclude intercept)
    X_factors = pd.DataFrame(X[:, 1:], columns=factor_names)
    vif = compute_vif(X_factors)

    # Breusch-Pagan
    bp_stat, bp_pval = breusch_pagan_test(residuals, X)

    # Durbin-Watson
    dw = durbin_watson(residuals)

    # Condition number
    cond = condition_number(X)

    return DiagnosticsResult(
        vif=vif,
        condition_number=cond,
        breusch_pagan_stat=bp_stat,
        breusch_pagan_pvalue=bp_pval,
        durbin_watson=dw,
    )
