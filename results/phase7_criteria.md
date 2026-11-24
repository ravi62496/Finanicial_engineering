# Phase 7: Real-Market Data Evaluation - Success Criteria & Evaluation Protocol

**Date**: 2026-11-24  
**Status**: Pre-registered protocol committed before any backtest execution.  

---

## Success Criteria

### Item 2: Pricing at Window-A Parameters (Simulated Multi-Asset Benchmarks)
- **Relative Duality Gap**:
  $$\text{rel\_gap} = \frac{\hat{U} - \hat{L}}{(\hat{L} + \hat{U}) / 2} < 0.5\%$$
  across both Bermudan Max-Call and Bermudan Basket Put.
- **Lower Bound Consistency vs Longstaff-Schwartz (LSM)**:
  $$\hat{L}_{\text{DOS}} \ge \hat{V}_{\text{LSM}} - 2 \cdot \text{SE}_{\text{LSM}}$$
  confirming policy quality matches or exceeds traditional polynomial regression.
- **Multi-Seed Training Stability**:
  Seed standard deviation of $\hat{L}$ across 3 independent random seeds must satisfy:
  $$\frac{\text{std}(\hat{L})}{\text{mean}(\hat{L})} < 0.1\%$$

### Item 3: Policy Backtest on Real Window-B Paths
- **Headline Result**: Non-overlapping 1-year windows.
- **Secondary Result**: Monthly rolling 1-year windows.
- **Metric**: Realized discounted payoff difference:
  $$\Delta_{\text{DOS-Hold}} = \text{Payoff}_{\text{DOS}} - \text{Payoff}_{\text{Hold}}$$
  evaluated with block bootstrap 95% confidence intervals (resampling whole windows for non-overlapping, 12-month blocks for rolling).
- **Significance Criterion**: Claim statistical significance only if the 95% bootstrap confidence interval strictly excludes 0. If 0 is included, report strictly: *"No statistically significant difference"*.

### Item 4: Stress Tests (Return Bootstrap & Heston Stochastic Volatility)
- **Criterion**: DOS realized mean payoff stays $\ge$ hold-to-maturity under:
  1. Bootstrapped real market returns (resampling joint monthly return blocks from Window B).
  2. Heston stochastic-volatility simulator ($v_0 = \theta = \sigma_A^2, \kappa = 2.0, \xi = 0.5, \rho_{sv} = -0.7$).
- **Reporting**: Report the payoff drop relative to the baseline Black-Scholes model value; if DOS underperforms hold-to-maturity, document the magnitude and economic driver.

### Item 5: Listed American Option (AAPL Put Snapshot)
- **Algorithm Error**: DOS price within $0.5\%$ of the discrete Bermudan binomial tree evaluated on the same $N=24$ exercise dates:
  $$\frac{|\hat{V}_{\text{DOS}} - V_{\text{Bermudan Tree}}|}{V_{\text{Bermudan Tree}}} \le 0.5\%$$
- **Model Error**: Report median absolute error (MAE) vs market mid-quote across all qualifying strikes:
  $$\text{MAE} = \text{median}_k |V_{\text{DOS}}(K_k) - \text{Mid}_k|$$
  and test whether $\text{MAE} \le \text{median}_k (\text{Half-Spread}_k)$.

---

*Any amendment to these pre-registered criteria must be documented as a dated addendum below.*
