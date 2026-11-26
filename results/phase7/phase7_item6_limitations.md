# Phase 7 Item 6: Limitations & Scope of Empirical Findings

**Date**: 2026-11-26  
**Sources**: All numbers cited below are drawn directly from `results/phase7/` CSVs.

---

## 1. Methodological & Data Limitations

1. **Constant-Volatility Assumption**:
   The baseline Black-Scholes model assumes constant volatility $\sigma_i$. In reality, market volatility changes over time and across strikes:
   - *Across time* (`item4_annualized_volatilities.csv`): XOM's annualized volatility rose from `0.1748` in Window A to `0.3098` in Window B, and AAPL's rose from `0.2550` to `0.3051`.
   - *Across strikes* (`phase7_item5_aapl_puts.csv`, `phase7_item5_summary.csv`): Live AAPL `2027-02-19` puts exhibit a clear implied volatility skew from `33.13%` ($K=320.0$) down to `26.34%` ($K=380.0$). Constant-volatility Black-Scholes calibrated at ATM (`28.99%`) incurs an out-of-sample `MAE` of `$1.3054` (`2.09` IV percentage points), exceeding the `$0.3375` median half-spread.

2. **Risk-Neutral vs Real-World Drift**:
   No-arbitrage option pricing replaces each stock's expected return with the risk-free rate minus dividend yield ($r - \delta_i$), whereas actual equities carry a positive risk premium (`item3_model_vs_realized_payoff.csv`):
   - For **Max-Call**, the risk-neutral Item 2 model price is `19.6593`, while expected hold-to-maturity payoff rises to `41.6881` under Window-A drift, `50.4174` under Window-B drift, and `61.0639` realized in Window B.
   - For **Basket Put**, the risk-neutral model price is `6.7848`, dropping to `1.5396` (Window-A drift), `0.7494` (Window-B drift), and `0.0000` realized.

3. **Window-A vs Window-B Volatility Shift**:
   When stress-tested on Window-B 21-day blocks with exact risk-neutral drift (`phase7_item4_summary.csv`), the risk-neutral Max-Call policy (`RN_seed1001`) underperformed Hold by `-0.1031` in `(a2)` (Window-B volatility), but outperformed Hold by `+0.0990` in `(a3)` when volatility was rescaled back to Window-A levels. Thus, regime shifts in volatility directly affect early-exercise thresholds.

4. **Small Sample Size ($K=7$ Independent Backtest Windows) & Drift Noise**:
   Window B (1,985 trading days) yields only `7` non-overlapping 1-year windows (`phase7_item3_summary.csv`). Consequently, 95% bootstrap confidence intervals are wide (e.g., `[-15.0872, +0.8997]` for Max-Call `DOS - Hold`, resulting in `"No statistically significant difference"`). Meanwhile, `83` rolling windows overlap by up to 11 months. Furthermore, 7-year historical drift estimates have large standard errors (`window_a_vs_b_drifts.csv`: `±0.0562` to `±0.0966` per year), exemplified by XOM flipping from `-0.0332` in Window A to `+0.1031` in Window B.

5. **One-Day Option Snapshot**:
   Historical option chains are unavailable in `yfinance`. Item 5 evaluates a single intraday snapshot (`2026-11-25 12:27:03 EST`, `Spot = 351.76`, `T = 0.235616` years) across `7` qualifying strikes (`phase7_item5_aapl_puts.csv`), which cannot test dynamic delta-hedging P&L over time.

6. **Dividend & Interest-Rate Approximations**:
   Direct FRED exports (`DGS1`, `DGS3MO`) timed out, requiring `^IRX` (13-week T-bill index) as a proxy (`r = 0.00476` in Window A, `r = 0.04153` in Item 5). Dividends are modeled as constant continuous yields (`0.0172`–`0.0322` in Window A; `0.003042` TTM for AAPL in Item 5) rather than discrete ex-dividend dates.

7. **Yahoo Finance Data Quality**:
   While daily equity histories had `0` missing values across `3,745` rows (`data_quality_summary.csv`), off-hours `yfinance` option downloads returned `bid = 0.0` across all `66` contracts (`2026-11-24`), requiring a live US-market-hours re-download to obtain valid two-sided quotes.

8. **DOS Bounds Certify Only Inside the Assumed Model**:
   In Item 2 (`phase7_item2_summary.csv`), DOS achieved tight duality gaps of `0.006%` to `0.229%` inside the calibrated Black-Scholes model. However, those primal-dual bounds do **not** guarantee outperformance if the real world follows a different process—for example, `RN_seed1001` trailed Hold by `-4.9422` under Window-B real-return bootstrap `(a)` (`phase7_item4_summary.csv`).

---

## 2. Plain-Language Summary: What This Does and Does Not Show

**What this evaluation DOES show**:
- The Deep Optimal Stopping (DOS) neural network solves Bermudan optimal-stopping problems accurately inside the assumed model: it matches the 24-date Bermudan binomial tree on live AAPL strikes within **`0.0118%`** (Item 5; differing from the continuous-exercise American tree by `0.08%–0.12%`, the discretization effect of 24 dates) and achieves `0.006%–0.229%` duality gaps on 5-asset real-parameter benchmarks (Item 2).
- When fed a different drift or volatility model (such as real-world drift in Item 3b or Heston stochastic volatility in Item 4), DOS adapts its stopping boundary sensibly: holding longer when stocks trend up and exercising puts promptly during crashes when positive drift erodes put value.

**What this evaluation DOES NOT show**:
- It does **not** show that a risk-neutral option-pricing rule is a profitable directional trading strategy against hold-to-maturity in a real-world bull market (over `7` independent windows, `DOS - Hold` shows no statistically significant difference, and under real-return bootstrap `(a)` Max-Call `RN_seed1001` trails Hold by `-$4.9422`).
- It does **not** show that constant-volatility Black-Scholes matches live option prices across strikes: because real markets price an implied volatility skew (`33.13%` downside vs `26.34%` upside), constant-volatility DOS misses out-of-the-money and in-the-money AAPL market mids by a median of `$1.31` (`2.09` IV points).
