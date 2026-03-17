"""
Regularized cross-sectional return prediction: Ridge, Lasso, Elastic Net.

Replaces OLS in the Fama-MacBeth cross-sectional step with a penalized regression.
Hyperparameter λ is selected via expanding-window time-series cross-validation
(no look-ahead bias).

⭐ CRITIQUE ENTRETIEN [🏛️ CITADEL]:
    Q: "Ridge vs Lasso — when do you use which?"
    A: Ridge (ℓ₂): shrinks all coefficients toward zero but never exactly to zero.
       Best when all factors carry some information (no sparsity).
       Lasso (ℓ₁): drives some coefficients exactly to zero → automatic factor selection.
       Best when you suspect many factors are noise.
       Elastic Net: convex combination, gets both shrinkage and sparsity.

    Q: "How do you avoid look-ahead in the CV?"
    A: Standard k-fold CV is INVALID for time series (shuffles temporal order).
       We use expanding-window CV: train on [1, ..., t], validate on [t+1, ..., t+h].
       The validation set is always in the future relative to training.

    Q: "What's the bias-variance tradeoff with λ?"
    A: λ → 0: OLS (low bias, high variance, overfits in high-dimensional cross-sections).
       λ → ∞: all γ → 0 (high bias, zero variance, predicts the mean).
       Optimal λ minimizes out-of-sample MSE.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


@dataclass
class RegularizedResult:
    """Container for regularized cross-sectional regression output."""

    gamma_ts: pd.DataFrame
    best_alphas: list[float]
    avg_gamma: pd.Series
    n_periods: int


class RegularizedFM:
    """Regularized Fama-MacBeth: Ridge, Lasso, or Elastic Net.

    Parameters
    ----------
    method : str
        "ridge", "lasso", or "elastic_net".
    alpha_grid : list[float]
        Candidate regularization strengths.
    cv_expanding_min : int
        Minimum number of periods in the expanding training window (default 24).
    l1_ratio : float
        Elastic Net mixing parameter (only if method="elastic_net"). 1=Lasso, 0=Ridge.
    """

    def __init__(
        self,
        method: str = "ridge",
        alpha_grid: list[float] | None = None,
        cv_expanding_min: int = 24,
        l1_ratio: float = 0.5,
    ) -> None:
        self.method = method
        self.alpha_grid = alpha_grid or [0.001, 0.01, 0.1, 1.0, 10.0]
        self.cv_expanding_min = cv_expanding_min
        self.l1_ratio = l1_ratio

    def _get_model(self, alpha: float):
        """Instantiate the sklearn model for the given alpha."""
        if self.method == "ridge":
            return Ridge(alpha=alpha, fit_intercept=True)
        elif self.method == "lasso":
            return Lasso(alpha=alpha, fit_intercept=True, max_iter=5000)
        elif self.method == "elastic_net":
            return ElasticNet(alpha=alpha, l1_ratio=self.l1_ratio, fit_intercept=True)
        else:
            raise ValueError(f"Unknown method: {self.method}")

    def select_alpha_expanding_cv(
        self,
        returns_list: list[np.ndarray],
        factors_list: list[np.ndarray],
    ) -> float:
        """Select optimal α via expanding-window cross-validation.

        Parameters
        ----------
        returns_list : list of np.ndarray
            Cross-sectional return vectors, one per period.
        factors_list : list of np.ndarray
            Factor exposure matrices, one per period.

        Returns
        -------
        float
            Best alpha (lowest average out-of-sample MSE).
        """
        T = len(returns_list)
        if T < self.cv_expanding_min + 1:
            return self.alpha_grid[len(self.alpha_grid) // 2]  # fallback: median

        mse_by_alpha = {a: [] for a in self.alpha_grid}

        for val_t in range(self.cv_expanding_min, T):
            # Train on [0, ..., val_t - 1], validate on val_t
            y_val = returns_list[val_t]
            X_val = factors_list[val_t]

            # Pool all training cross-sections
            y_train = np.concatenate(returns_list[:val_t])
            X_train = np.vstack(factors_list[:val_t])

            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_val_s = scaler.transform(X_val)

            for alpha in self.alpha_grid:
                model = self._get_model(alpha)
                model.fit(X_train_s, y_train)
                pred = model.predict(X_val_s)
                mse = np.mean((y_val - pred) ** 2)
                mse_by_alpha[alpha].append(mse)

        avg_mse = {a: np.mean(v) for a, v in mse_by_alpha.items()}
        best_alpha = min(avg_mse, key=avg_mse.get)
        logger.info("Best alpha for %s: %.4f (avg MSE: %.6f)", self.method, best_alpha, avg_mse[best_alpha])
        return best_alpha

    def fit(
        self,
        returns: pd.DataFrame,
        factor_exposures: dict[str, pd.DataFrame],
    ) -> RegularizedResult:
        """Run regularized cross-sectional regressions with CV-selected α.

        Parameters & returns follow the same interface as FamaMacBeth.fit().
        """
        factor_names = list(factor_exposures.keys())
        dates = returns.index

        # Prepare aligned data
        y_list, X_list = [], []
        for t_idx in range(len(dates) - 1):
            y = returns.iloc[t_idx + 1]
            X = pd.DataFrame({fn: factor_exposures[fn].iloc[t_idx] for fn in factor_names})
            valid = y.dropna().index.intersection(X.dropna().index)
            if len(valid) < len(factor_names) + 2:
                continue
            y_list.append(y.loc[valid].values)
            X_list.append(X.loc[valid].values)

        # Select alpha
        best_alpha = self.select_alpha_expanding_cv(y_list, X_list)

        # Re-run with best alpha on each cross-section
        gamma_records = []
        for t_idx in range(len(y_list)):
            scaler = StandardScaler()
            X_s = scaler.fit_transform(X_list[t_idx])
            model = self._get_model(best_alpha)
            model.fit(X_s, y_list[t_idx])

            gamma_t = dict(zip(factor_names, model.coef_))
            gamma_t["const"] = model.intercept_
            gamma_records.append(gamma_t)

        gamma_ts = pd.DataFrame(gamma_records)
        return RegularizedResult(
            gamma_ts=gamma_ts,
            best_alphas=[best_alpha],
            avg_gamma=gamma_ts.mean(),
            n_periods=len(gamma_ts),
        )
