"""
Walk-forward backtesting engine.

Orchestrates the full pipeline:
    1. At each rebalancing date t:
        a. Filter the investable universe
        b. Compute factor exposures
        c. Run cross-sectional regression (FM or regularized) on [t-train, t]
        d. Predict returns for t+1
        e. Construct long-short portfolio
    2. Record portfolio returns, turnover, and diagnostics
    3. Compute performance metrics

⭐ CRITIQUE ENTRETIEN [LES DEUX]:
    Q: "Walk me through your backtest. Where could look-ahead bias creep in?"
    A: Five classic sources:
       1. Universe: using today's S&P 500 list to pick stocks in 2010.
       2. Factor data: using Q4 earnings reported in Feb to trade in Dec.
       3. Hyperparameters: tuning λ on the full sample instead of expanding-window CV.
       4. Signal construction: computing momentum using prices that include the prediction day.
       5. Survivorship: only backtesting on stocks that survived to present.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.factors.base import Factor
from src.factors.momentum import MomentumFactor
from src.factors.value import ValueFactor
from src.factors.size import SizeFactor
from src.factors.quality import QualityFactor
from src.factors.low_vol import LowVolFactor
from src.models.fama_macbeth import FamaMacBeth
from src.backtest.portfolio import (
    construct_long_short,
    compute_turnover,
    apply_transaction_costs,
)
from src.backtest.performance import PerformanceAnalyzer

logger = logging.getLogger(__name__)


class BacktestEngine:
    """Walk-forward backtesting engine for the factor model.

    Parameters
    ----------
    config_path : str or Path
        Path to YAML config file.
    """

    def __init__(self, config_path: str | Path = "configs/default.yaml") -> None:
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.factors: list[Factor] = self._init_factors()

    def _init_factors(self) -> list[Factor]:
        """Instantiate factor objects from config."""
        cfg = self.config["factors"]
        factors = [
            MomentumFactor(
                lookback=cfg["momentum"]["lookback"],
                skip=cfg["momentum"]["skip"],
            ),
            ValueFactor(metric=cfg["value"]["metric"]),
            SizeFactor(),
            LowVolFactor(window=cfg["low_vol"]["window"]),
        ]
        # Quality requires fundamentals — include but may return empty
        factors.append(QualityFactor(metric=cfg["quality"]["metric"]))
        return factors

    def run(
        self,
        prices: pd.DataFrame,
        market_caps: pd.DataFrame | None = None,
        fundamentals: pd.DataFrame | None = None,
    ) -> dict:
        """Execute the full walk-forward backtest.

        Parameters
        ----------
        prices : pd.DataFrame
            Daily adjusted close prices (T x N).
        market_caps : pd.DataFrame or None
            Daily market caps (T x N).
        fundamentals : pd.DataFrame or None
            Fundamental data (lagged appropriately).

        Returns
        -------
        dict
            Keys: 'portfolio_returns', 'turnover', 'factor_returns', 'diagnostics'.
        """
        cfg_bt = self.config["backtest"]
        cfg_model = self.config["model"]

        # Monthly returns for the backtest
        monthly_prices = prices.resample("ME").last()
        monthly_returns = monthly_prices.pct_change().iloc[1:]
        rebalance_dates = monthly_returns.index

        # Fama-MacBeth model
        fm = FamaMacBeth(newey_west_lags=cfg_model["newey_west_lags"])

        # Storage
        ls_returns: list[float] = []
        turnovers: list[float] = []
        dates_used: list[pd.Timestamp] = []
        prev_weights = pd.Series(dtype=float)

        # Minimum lookback before starting
        min_lookback = 24  # months

        for t_idx in range(min_lookback, len(rebalance_dates) - 1):
            date = rebalance_dates[t_idx]
            next_date = rebalance_dates[t_idx + 1]

            # --- Step 1: Compute factor exposures at date t ---
            factor_vals = {}
            kwargs = {"market_caps": market_caps, "fundamentals": fundamentals}
            for factor in self.factors:
                vals = factor.compute(prices, date, **kwargs)
                if not vals.empty:
                    factor_vals[factor.name] = vals

            if len(factor_vals) < 2:
                continue  # not enough factors

            # --- Step 2: Cross-sectional prediction ---
            # Simple approach: use average factor premium from recent history
            # as predicted return contribution
            common_tickers = None
            for fn, vals in factor_vals.items():
                if common_tickers is None:
                    common_tickers = set(vals.index)
                else:
                    common_tickers &= set(vals.index)

            if common_tickers is None or len(common_tickers) < 50:
                continue

            common_tickers = sorted(common_tickers)

            # Build factor matrix for this date
            factor_matrix = pd.DataFrame(
                {fn: vals.loc[common_tickers] for fn, vals in factor_vals.items()}
            )

            # Winsorize
            pct = cfg_model.get("winsorize_pct", 0.01)
            for col in factor_matrix.columns:
                lo = factor_matrix[col].quantile(pct)
                hi = factor_matrix[col].quantile(1 - pct)
                factor_matrix[col] = factor_matrix[col].clip(lo, hi)

            # Standardize cross-sectionally (z-score)
            if cfg_model.get("standardize", True):
                factor_matrix = (
                    (factor_matrix - factor_matrix.mean()) / factor_matrix.std()
                )

            # Predicted return = sum of standardized factor scores (equal gamma)
            # For a more sophisticated approach, use FM gammas from training window
            predicted = factor_matrix.sum(axis=1)

            # --- Step 3: Portfolio construction ---
            pw = construct_long_short(
                predicted,
                n_quantiles=cfg_bt["n_quantiles"],
                weighting=cfg_bt["weighting"],
            )

            # --- Step 4: Realised return ---
            fwd_ret = monthly_returns.loc[next_date]
            all_weights = pd.concat([pw.long_weights, pw.short_weights])

            # Align
            valid = all_weights.index.intersection(fwd_ret.dropna().index)
            if len(valid) == 0:
                continue

            w = all_weights.loc[valid]
            r = fwd_ret.loc[valid]
            gross_ret = float((w * r).sum())

            # Turnover
            turn = compute_turnover(prev_weights, all_weights)
            net_ret = apply_transaction_costs(
                gross_ret, turn, cfg_bt["transaction_cost_bps"]
            )

            ls_returns.append(net_ret)
            turnovers.append(turn)
            dates_used.append(next_date)
            prev_weights = all_weights

        # --- Compile results ---
        ls_series = pd.Series(ls_returns, index=dates_used, name="LS_return")
        turn_series = pd.Series(turnovers, index=dates_used, name="turnover")

        perf = PerformanceAnalyzer()
        metrics = perf.compute_all(ls_series)

        logger.info("Backtest complete: %d months, Sharpe=%.2f", len(ls_series), metrics["sharpe"])

        return {
            "portfolio_returns": ls_series,
            "turnover": turn_series,
            "metrics": metrics,
        }


def main():
    """CLI entry point."""
    import argparse
    from src.data.loader import PriceLoader

    parser = argparse.ArgumentParser(description="Run equity factor model backtest")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    # Load data
    loader = PriceLoader()
    # For demo: use a small universe
    tickers = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "JPM", "JNJ",
        "V", "PG", "UNH", "HD", "BAC", "XOM", "CVX", "PFE", "ABBV",
        "KO", "PEP", "MRK", "CSCO", "INTC", "VZ", "T", "WMT",
    ]
    prices = loader.get_prices(tickers, start="2005-01-01", end="2024-12-31")

    engine = BacktestEngine(config_path=args.config)
    results = engine.run(prices)

    print("\n=== BACKTEST RESULTS ===")
    for k, v in results["metrics"].items():
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
