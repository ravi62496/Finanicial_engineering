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

## Addendum (2026-11-24)
- **Multi-Seed Stability Estimation Variance (Item 2)**:
  The multi-seed standard deviation criterion ($\frac{\text{std}(\hat{L})}{\text{mean}(\hat{L})} < 0.10\%$) is evaluated over $N=3$ random seeds.
  From finite-sample normal theory, the sample standard deviation with 2 degrees of freedom has an estimation standard error of:
  $$\text{SE}(s) \approx \frac{\sigma}{\sqrt{2(N-1)}} = \frac{\sigma}{2} = 50\%$$
  Consequently, measuring sample standard deviations near $0.10\%$ (observed: $0.104\%$ on Max-Call and $0.123\%$ on Basket Put) carries substantial estimation noise, even though absolute variation across seeds is small ($\$0.020$ on Max-Call, $\$0.008$ on Basket Put). The criterion remains strictly unchanged and is marked NOT MET.
- **Risk-Free Rate Sensitivity Proxy**:
  Due to FRED network export timeouts, the risk-free rate series used is the 13-week Treasury Bill index (^IRX) downloaded via yfinance, and is labeled "13-week T-bill (^IRX)".

## Addendum (2026-11-25)
- **Item 3b (Real-World Drift Policy Exploration)**:
  Item 3b is exploratory, no pass/fail criterion.
- **Item 4 (Stress Tests — Scenarios & Criterion)**:
  Evaluated on 100,000 simulated paths per scenario for both saved risk-neutral policies (seed 1001) and real-world-drift policies (seed 1001):
  - **(a) Bootstrap of real returns**: 1-year paths built from 12 randomly drawn blocks of 21 trading days of joint 5-stock log returns from Window B.
  - **(a2) Centered bootstrap**: Same 21-day block bootstrap, subtracting each stock's Window-B mean log return and adding the risk-neutral log drift, isolating fat tails and volatility clustering from drift.
  - **(b) Heston stochastic volatility**: Per-stock Heston model with $v_0 = \theta = \sigma_A^2$, $\kappa = 2.0$, $\xi = 0.5$, $\rho_{sv} = -0.7$ under risk-neutral drift, simulated via full-truncation Euler on 252 daily steps with correlated asset shocks.
  - **Pre-registered Criterion**: DOS realized mean payoff $\ge$ Hold-to-Maturity mean payoff in (a), (a2), and (b); report where it is not, and by how much.
- **Item 4 Scenario (a3) (Exploratory)**:
  Centered 21-day block bootstrap with each stock's centered log returns rescaled to match its Window-A annualized volatility $\sigma_{A,i}$, plus exact empirical cumulant martingale drift correction. Exploratory, no pass/fail criterion.
- **Item 5 (Listed American Option — AAPL 2027-02-19 Puts, Live Snapshot 2026-11-25 12:27:03 EST)**:
  Pre-registered criteria unchanged: (i) Algorithm Error: $|\hat{V}_{\text{DOS}} - V_{\text{Bermudan Tree}}| / V_{\text{Bermudan Tree}} \le 0.5\%$ on $N=24$ exercise dates; (ii) Model Error: report median absolute error (MAE) vs market mid-quote across qualifying strikes (90–110% of spot, `bid > 0`, `(ask - bid)/mid <= 20%`, `openInterest >= 100`) and test whether $\text{MAE} \le \text{median}(\text{Half-Spread})$. Calibrated at ATM strike `350.0` using 2400-step binomial American tree (`^IRX = 4.153%`, TTM dividend yield).

