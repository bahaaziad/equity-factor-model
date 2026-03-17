# Methodology — Equity Factor Model

## 1. Problem Statement

We seek to explain and predict the cross-section of equity returns using observable firm characteristics (factors). The central question: **do certain stock attributes (momentum, value, size, quality, volatility) carry a risk premium?**

This is both a test of asset pricing theory and a practical tool for portfolio construction.

## 2. Data

| Source | Data | Frequency |
|--------|------|-----------|
| Yahoo Finance | Adjusted close prices, volume | Daily |
| Kenneth French Data Library | FF5 factors, momentum, risk-free rate | Monthly |
| (Optional) Compustat/WRDS | Book value, earnings, ROE | Quarterly |

**Universe**: S&P 500 constituents (with survivorship bias caveat). Filtered for minimum market cap ($1B), minimum trading history (252 days), and price floor ($5).

## 3. Factor Construction

All factors are computed cross-sectionally at each monthly rebalancing date $t$, using only information available at $t$.

### 3.1 Momentum (MOM 12-1)

$$\text{MOM}_{i,t} = \frac{P_{i, t-21}}{P_{i, t-252}} - 1$$

Skip the most recent month to avoid short-term reversal contamination (Jegadeesh, 1990).

### 3.2 Value (B/M)

$$\text{VAL}_{i,t} = \frac{\text{Book}_{i,t-\Delta}}{\text{Market}_{i,t}}$$

where $\Delta$ accounts for the reporting lag (at least 1 quarter). Without fundamental data, we use the contrarian proxy $\text{VAL}_{i,t} = -r_{i,[t-252,t]}$.

### 3.3 Size

$$\text{SIZE}_{i,t} = -\log(\text{MarketCap}_{i,t})$$

Negative sign: small cap → higher predicted return.

### 3.4 Quality (ROE)

$$\text{QUAL}_{i,t} = \text{ROE}_{i,t-\Delta}$$

Uses lagged fundamental data to prevent look-ahead.

### 3.5 Low Volatility

$$\text{LVOL}_{i,t} = -\hat{\sigma}_{i,t}$$

where $\hat{\sigma}_{i,t}$ is the annualised realised volatility over the trailing 63 trading days.

## 4. Preprocessing Pipeline

At each date $t$, for each factor:

1. **Winsorize** at the 1st/99th percentile to limit outlier influence.
2. **Sector-neutralize** (optional): subtract the sector mean to isolate within-sector signal.
3. **Standardize**: z-score to $\mu = 0, \sigma = 1$.

Alternative: rank-transform to $[0, 1]$ for robustness.

## 5. Cross-Sectional Regression

### 5.1 Fama-MacBeth (1973)

**Pass 1** — At each $t$, run cross-sectional OLS:

$$r_{i,t+1} = \gamma_{0,t} + \sum_{k=1}^{K} \gamma_{k,t} \, z_{i,k,t} + \varepsilon_{i,t+1}$$

where $z_{i,k,t}$ is the standardised factor exposure.

**Pass 2** — Aggregate over time:

$$\hat{\gamma}_k = \frac{1}{T} \sum_{t=1}^{T} \hat{\gamma}_{k,t}, \qquad \text{SE}(\hat{\gamma}_k) = \text{NW}(\{\hat{\gamma}_{k,t}\}_{t=1}^{T})$$

Newey-West (1987) with Bartlett kernel, truncation lag $L = \lfloor T^{1/3} \rfloor$.

### 5.2 Regularized Extensions

Replace OLS with Ridge ($\ell_2$), Lasso ($\ell_1$), or Elastic Net:

$$\hat{\boldsymbol{\gamma}}_t = \arg\min_{\boldsymbol{\gamma}} \left\| \mathbf{r}_{t+1} - \mathbf{Z}_t \boldsymbol{\gamma} \right\|_2^2 + \lambda \, \Omega(\boldsymbol{\gamma})$$

Hyperparameter $\lambda$ selected via **expanding-window time-series CV** to prevent look-ahead bias.

### 5.3 PCA Statistical Factors

Extract $K$ principal components from the $(T \times N)$ standardised return matrix. Compare the statistical factors against fundamental factors (do PCs correlate with Momentum, Value, etc.?).

## 6. Portfolio Construction

1. At each $t$, predict $\hat{r}_{i,t+1}$ using the cross-sectional model.
2. Sort stocks into deciles by $\hat{r}$.
3. Go **long** top decile, **short** bottom decile.
4. Weighting: equal-weighted (baseline) or value-weighted.
5. Subtract transaction costs: $\text{net} = \text{gross} - 2 \cdot \text{turnover} \cdot c$, with $c = 5$ bps per leg.

## 7. Performance Evaluation

| Metric | Formula | Interpretation |
|--------|---------|---------------|
| Annualised Sharpe | $\text{SR} = \frac{\mu_{LS} \cdot 12}{\sigma_{LS} \cdot \sqrt{12}}$ | Risk-adjusted return (> 0.5 is decent) |
| Max Drawdown | $\text{MDD} = \min_t \left(\frac{V_t}{\max_{s \leq t} V_s} - 1\right)$ | Worst peak-to-trough loss |
| NW t-stat | $t = \frac{\hat{\gamma}_k}{\text{SE}_{NW}}$ | Significance of factor premium |
| Turnover | $\frac{1}{2}\sum_i |w_i^{new} - w_i^{old}|$ | Monthly rebalancing cost driver |

**Multiple testing correction**: Following Harvey, Liu & Zhu (2016), we require $|t| > 3.0$ (not 2.0) to declare a factor significant, given the number of factors tested.

## 8. Diagnostics

- **VIF**: detect multicollinearity between factors (threshold: VIF < 5).
- **Breusch-Pagan**: test for heteroskedasticity in cross-sectional residuals.
- **Durbin-Watson**: test for autocorrelation in the $\gamma_t$ time series.
- **Condition number**: numerical stability of the design matrix.

## 9. Known Limitations

1. **Survivorship bias**: using current S&P 500 list for historical backtest.
2. **Simplified transaction costs**: flat 5 bps ignores market impact, which scales with position size.
3. **No fundamental data**: Value and Quality factors use crude proxies.
4. **No short-sale constraints**: real-world shorting costs and availability ignored.
5. **Monthly rebalancing**: misses intra-month signals and assumes perfect execution at month-end.

## References

- Fama, E. F., & MacBeth, J. D. (1973). Risk, return, and equilibrium. *JPE*.
- Newey, W. K., & West, K. D. (1987). A simple, positive semi-definite, HAC covariance matrix. *Econometrica*.
- Jegadeesh, N., & Titman, S. (1993). Returns to buying winners and selling losers. *JF*.
- Ang, A. et al. (2006). The cross-section of volatility and expected returns. *JF*.
- Novy-Marx, R. (2013). The other side of value. *JFE*.
- Harvey, C. R., Liu, Y., & Zhu, H. (2016). ...and the cross-section of expected returns. *RFS*.
- Frazzini, A., & Pedersen, L. H. (2014). Betting against beta. *JFE*.
