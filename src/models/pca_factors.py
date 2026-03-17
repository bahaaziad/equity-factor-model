"""
Statistical factor extraction via PCA on the return covariance matrix.

Extracts K latent factors from the cross-section of returns, without
imposing economic structure (unlike Fama-French which pre-specifies factors).

⭐ CRITIQUE ENTRETIEN [📊 SQUAREPOINT]:
    Q: "PCA factors vs fundamental factors — pros and cons?"
    A: PCA: + data-driven, captures whatever drives covariance.
            - no economic interpretation, unstable (rotation problem),
              requires large T relative to N (curse of dimensionality).
       Fundamental: + interpretable, stable over time.
                    - may miss latent drivers, specification risk.
       In practice: use PCA as a diagnostic. If PC1-PC5 explain most variance,
       check whether they correlate with known factors (market, size, value...).

    Q: "How many PCs do you keep?"
    A: Scree plot + eigenvalue > 1 rule (Kaiser), or explained variance threshold
       (e.g. 80%). More rigorously: Bai & Ng (2002) information criteria for
       determining the number of factors in large panels.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


@dataclass
class PCAResult:
    """Output of PCA factor analysis."""

    loadings: pd.DataFrame          # (N x K) factor loadings
    factor_returns: pd.DataFrame    # (T x K) factor return series
    explained_variance_ratio: np.ndarray
    n_components: int


class PCAFactorExtractor:
    """Extract statistical factors from the return covariance matrix.

    Parameters
    ----------
    n_components : int or None
        Number of principal components to retain. If None, auto-select via
        explained variance threshold.
    variance_threshold : float
        Cumulative explained variance threshold for auto-selection (default 0.8).
    """

    def __init__(
        self,
        n_components: int | None = None,
        variance_threshold: float = 0.8,
    ) -> None:
        self.n_components = n_components
        self.variance_threshold = variance_threshold

    def fit(self, returns: pd.DataFrame) -> PCAResult:
        """Run PCA on the (standardized) return matrix.

        Parameters
        ----------
        returns : pd.DataFrame
            (T x N) return panel. NaN rows/columns are dropped.

        Returns
        -------
        PCAResult
        """
        # Drop stocks with too many NaNs, then forward-fill remaining
        clean = returns.dropna(axis=1, thresh=int(0.8 * len(returns)))
        clean = clean.fillna(0.0)

        scaler = StandardScaler()
        R = scaler.fit_transform(clean.values)  # (T x N), standardised

        # Determine n_components
        if self.n_components is None:
            pca_full = PCA().fit(R)
            cumvar = np.cumsum(pca_full.explained_variance_ratio_)
            k = int(np.searchsorted(cumvar, self.variance_threshold)) + 1
            k = max(k, 1)
            logger.info("Auto-selected %d PCs (%.1f%% variance)", k, cumvar[k - 1] * 100)
        else:
            k = self.n_components

        pca = PCA(n_components=k)
        factor_returns = pca.fit_transform(R)  # (T x k)

        factor_names = [f"PC{i+1}" for i in range(k)]
        loadings = pd.DataFrame(
            pca.components_.T,
            index=clean.columns,
            columns=factor_names,
        )
        factor_ret_df = pd.DataFrame(
            factor_returns,
            index=clean.index,
            columns=factor_names,
        )

        return PCAResult(
            loadings=loadings,
            factor_returns=factor_ret_df,
            explained_variance_ratio=pca.explained_variance_ratio_,
            n_components=k,
        )
