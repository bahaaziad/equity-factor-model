# Equity Factor Model — Cross-Sectional Return Prediction & Portfolio Construction

A research-grade equity factor model implementing Fama-MacBeth cross-sectional regressions, regularized return prediction (Ridge/Lasso), and PCA-based statistical factors. Built for transparency, reproducibility, and extensibility.

## Key Features

- **Factor zoo construction**: Momentum (12-1), Value (B/M), Size (log mcap), Quality (ROE), Low-Vol (realized & idiosyncratic)
- **Fama-MacBeth regression** with Newey-West standard errors and proper lag structure
- **Regularized models**: Ridge, Lasso, and Elastic Net with time-series cross-validation (expanding window, no look-ahead)
- **PCA factor extraction**: statistical factors from the covariance matrix of returns, compared against fundamental factors
- **Regression diagnostics**: VIF (multicollinearity), Breusch-Pagan (heteroskedasticity), Durbin-Watson (autocorrelation)
- **Walk-forward backtesting engine**: long-short decile portfolios, transaction cost modeling, turnover analysis
- **Performance analytics**: annualized Sharpe, max drawdown, Newey-West t-stats on alphas, factor exposure decomposition

## Quick Start

```bash
pip install -e .
python -m src.backtest.engine --config configs/default.yaml
```

## Methodology

### Cross-Sectional Regression (Fama-MacBeth, 1973)

At each date $t$, run the cross-sectional OLS:

$$r_{i,t+1} = \gamma_{0,t} + \sum_{k=1}^{K} \gamma_{k,t} \, f_{i,k,t} + \varepsilon_{i,t+1}$$

where $f_{i,k,t}$ is stock $i$'s exposure to factor $k$ at time $t$. The factor risk premium is estimated as:

$$\hat{\gamma}_k = \frac{1}{T} \sum_{t=1}^{T} \hat{\gamma}_{k,t}$$

with Newey-West adjusted standard errors to account for serial correlation in $\{\hat{\gamma}_{k,t}\}$.

### Regularized Extensions

Replace OLS with Ridge ($\ell_2$) or Lasso ($\ell_1$) penalty:

$$\hat{\boldsymbol{\gamma}}_t = \arg\min_{\boldsymbol{\gamma}} \left\| \mathbf{r}_{t+1} - \mathbf{F}_t \boldsymbol{\gamma} \right\|_2^2 + \lambda \, \Omega(\boldsymbol{\gamma})$$

Hyperparameter $\lambda$ selected via expanding-window time-series CV (no future data leakage).

### Portfolio Construction

1. At each rebalancing date, rank stocks by predicted return $\hat{r}_{i,t+1}$
2. Go long top decile, short bottom decile (equal- or value-weighted)
3. Subtract transaction costs (configurable, default 5 bps per leg)

## Project Structure

```
src/
├── data/          # Data loading (Yahoo Finance, Kenneth French)
├── factors/       # Factor construction (modular, each factor = 1 class)
├── models/        # FM regression, Ridge/Lasso, PCA, diagnostics
├── backtest/      # Walk-forward engine, portfolio construction, perf analytics
└── utils/         # Winsorize, neutralize, rank-transform
```

## Results Summary

> _To be populated after running the backtest._

| Factor     | Avg γ (bps/mo) | t-stat (NW) | Sharpe (L/S) |
|------------|----------------|-------------|--------------|
| Momentum   |                |             |              |
| Value      |                |             |              |
| Size       |                |             |              |
| Quality    |                |             |              |
| Low-Vol    |                |             |              |
| Combined   |                |             |              |

## References

- Fama, E. F., & MacBeth, J. D. (1973). Risk, return, and equilibrium: Empirical tests. *Journal of Political Economy*.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*.
- Jegadeesh, N., & Titman, S. (1993). Returns to buying winners and selling losers. *Journal of Finance*.
- Asness, C. S., Moskowitz, T. J., & Pedersen, L. H. (2013). Value and momentum everywhere. *Journal of Finance*.

## Author

Bahaa Ziad — École des Ponts ParisTech / M2 Probabilités & Finance (El Karoui)
