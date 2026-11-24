# Phase 7 Item 3: Real-Market Data Out-of-Sample Policy Backtest

**Date**: 2026-11-24 (Updated 2026-11-25)  
**Source Files**:  
- Run Log: `results/runs/phase7_item3_runs.csv`
- Statistical Summary: `results/phase7/phase7_item3_summary.csv`
- Non-overlapping Trades: `results/phase7/window_b_nonoverlapping_trades.csv`
- Rolling Trades: `results/phase7/window_b_rolling_trades.csv`

---

## 1. Executive Summary & Finance Concepts

This experiment takes the optimal exercise policies trained on Window-A simulated models (2012–2018 parameters) and tests them **out-of-sample** on actual historical stock prices during Window B (January 2019 to November 2026, comprising 1,985 trading days).

### Financial Concepts Defined:
- **Out-of-Sample Backtest**: Testing a strategy on data from a time period that was never used during training or calibration. This proves whether the rule genuinely works or just memorized old patterns.
- **Bermudan Max-Call Option**: An option on a basket of 5 stocks (AAPL, MSFT, JPM, XOM, JNJ) that allows the buyer to exercise on any of the 12 monthly dates and receive the payoff $\max(0, \max_i S_i - 100)$.
- **Bermudan Basket Put Option**: An option that pays $\max(0, 100 - \bar{S})$ where $\bar{S}$ is the average price of the 5 stocks. It is insurance against a general market drop.
- **Hold-to-Maturity (European Style)**: A benchmark strategy where the holder never exercises early, holding until the final expiration date $N=12$.
- **Myopic Strategy**: A "greedy" strategy that exercises at the very first date where the option has any positive profit ($> 0$), ignoring future upside.
- **Hindsight Best**: An omniscient theoretical upper benchmark that exercises at whichever single date happened to yield the highest profit in hindsight.
- **Discounting**: Expressing future cash flows in present-day dollars using the risk-free interest rate ($r = 0.476\%$).
- **Bootstrap 95% Confidence Interval**: A statistical technique that resamples the historical windows 10,000 times to determine if performance differences are statistically meaningful or merely due to small sample luck. Per pre-registered criteria, significance is evaluated using **unrounded** 95% CI bounds: if 0 is included, there is no statistically significant difference.

---

## 2. Headline Result: Non-Overlapping 1-Year Windows ($K = 7$ Independent Periods)

Window B spans 1,985 trading days, which contains exactly $\lfloor 1985 / 252 \rfloor = 7$ full non-overlapping 252-day windows ($N=12$ monthly exercise dates every 21 trading days).

### Strategy Performance Comparison (Mean Discounted Payoffs):

*Note on Basket Put*: **The basket-put backtest is uninformative because hold-to-maturity pays `$0.00` in all 7 independent windows.** For Basket Put Myopic vs DOS, the unrounded 95% bootstrap CI for $\Delta_{\text{Myopic-Hold}}$ is `[+0.0040, +0.5236]` (or `[-0.5236, -0.0040]` for $\Delta_{\text{DOS-Myopic}}$), which barely excludes 0 only because 3 of 7 windows had small positive early dips; we label this **"not claimed"** rather than statistically significant.

| Product | Strategy | Mean Payoff ($) | Bootstrap SE | 95% Bootstrap CI | $\Delta$ vs Hold | 95% CI of $\Delta$ (Unrounded) | Wins / Ties / Losses vs Hold | Pre-Registered Status |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Max Call** | **DOS Policy (Seed 1001)** | **56.33** | 6.84 | [43.64, 70.77] | -4.73 | [-15.0872, +0.8997] | **1W / 5T / 1L** | **No statistically significant difference** |
| Max Call | Hold-to-Maturity | 61.06 | 6.70 | [48.49, 74.67] | 0.00 | — | Baseline | Baseline |
| Max Call | Myopic Strategy | 15.15 | 2.87 | [10.12, 21.59] | -45.91 | [-59.60, -32.81] | 0W / 0T / 7L | Statistically Inferior |
| Max Call | Hindsight Best | 64.06 | 6.84 | [50.83, 77.79] | +3.00 | [+0.00, +8.80] | 5W / 2T / 0L | Theoretical Upper Bound |
| **Basket Put** | **DOS Policy (Seed 1001)** | **0.00** | 0.00 | [0.00, 0.00] | 0.00 | [0.0000, 0.0000] | **0W / 7T / 0L** | **No statistically significant difference** (uninformative) |
| Basket Put | Hold-to-Maturity | 0.00 | 0.00 | [0.00, 0.00] | 0.00 | — | Baseline | Baseline |
| Basket Put | Myopic Strategy | 0.20 | 0.14 | [0.00, 0.52] | +0.20 | [+0.0040, +0.5236] | 3W / 4T / 0L | **not claimed** (uninformative backtest) |
| Basket Put | Hindsight Best | 5.84 | 3.01 | [0.98, 12.21] | +5.84 | [+0.98, +12.21] | 3W / 4T / 0L | Theoretical Upper Bound |

*(Note: Rounded 2-decimal CI summary for Max-Call DOS - Hold is `[-15.09, +0.90]`.)*

### Multi-Seed Robustness (Max-Call, Non-Overlapping):
- **Seed 1001**: Mean DOS Payoff = `$56.33$`, $\Delta_{\text{DOS-Hold}} = -\$4.73$ (`[-15.0872, +0.8997]`), `1W / 5T / 1L` $\rightarrow$ **No statistically significant difference**
- **Seed 2002**: Mean DOS Payoff = `$57.13$`, $\Delta_{\text{DOS-Hold}} = -\$3.94$ (`[-12.7105, +0.8997]`), `1W / 5T / 1L` $\rightarrow$ **No statistically significant difference**
- **Seed 3003**: Mean DOS Payoff = `$59.33$`, $\Delta_{\text{DOS-Hold}} = -\$1.73$ (`[-6.0914, +0.8997]`), `1W / 5T / 1L` $\rightarrow$ **No statistically significant difference**

---

## 3. Per-Window Stock Returns & Payoff Drivers ($K = 7$ Windows)

From `results/phase7/window_b_nonoverlapping_max_call.csv`:

| Window | Dates | AAPL | MSFT | JPM | XOM | JNJ | Max-Call End Driver | Hold ($) | DOS 1001 ($\tau$) | Early-Exercise Outcome & Driver |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| `window_00` | 2019-01-02 to 2020-01-02 | +90.19% | +58.84% | +42.07% | +1.74% | +14.26% | **AAPL** (+90.19%) | 89.76 | 89.76 ($\tau=12$) | Held to maturity (Tie) |
| `window_01` | 2020-01-02 to 2020-12-31 | +76.71% | +38.48% | -9.94% | -41.86% | +7.82% | **AAPL** (+76.71%) | 76.35 | 78.45 ($\tau=8$) | **Win (+2.10)**: Exercised on **AAPL** peak (+78.70% at $\tau=8$) |
| `window_02` | 2020-12-31 to 2021-12-31 | +33.82% | +51.21% | +24.62% | +48.45% | +8.70% | **MSFT** (+51.21%) | 50.97 | 50.97 ($\tau=12$) | Held to maturity (Tie) |
| `window_03` | 2021-12-31 to 2023-01-03 | -29.57% | -28.76% | -14.67% | +74.06% | +4.16% | **XOM** (+74.06%) | 73.71 | 38.51 ($\tau=6$) | **Loss (-35.20)**: Exercised early on **XOM** (+38.60% at $\tau=6$) and missed XOM's H2 2022 surge to +74.06% |
| `window_04` | 2023-01-03 to 2024-01-04 | +45.45% | +53.58% | +26.86% | -3.93% | -9.85% | **MSFT** (+53.58%) | 53.32 | 53.32 ($\tau=12$) | Held to maturity (Tie) |
| `window_05` | 2024-01-04 to 2025-01-06 | +34.68% | +16.28% | +40.51% | +5.30% | -10.56% | **JPM** (+40.51%) | 40.32 | 40.32 ($\tau=12$) | Held to maturity (Tie) |
| `window_06` | 2025-01-06 to 2026-01-08 | +5.73% | +11.75% | +36.93% | +14.08% | +43.22% | **JNJ** (+43.22%) | 43.01 | 43.01 ($\tau=12$) | Held to maturity (Tie) |

---

## 4. Model Price vs Realized Payoff (Risk-Neutral vs Real-World Drift)

To understand why the realized payoffs in Window B (`$61.06` for Max-Call Hold, `$0.00` for Basket-Put Hold) differ sharply from the Item 2 model prices (`$19.66` and `$6.78`), we compare the risk-neutral model price against expected hold-to-maturity payoffs (2,000,000 Monte Carlo paths) under three drift regimes:

| Product | Item 2 Model Price (Risk-Neutral) | (i) Model Hold-to-Maturity (Risk-Neutral Drift) | (ii) Model Hold-to-Maturity (Window-A Real-World Drift) | (iii) Model Hold-to-Maturity (Window-B Realized Mean Drift) | Realized Mean Hold Payoff (Window B, $K=7$) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **Max Call** | **19.6593** | 19.5719 ($\pm$ 0.0136) | 41.6881 ($\pm$ 0.0191) | 50.4174 ($\pm$ 0.0215) | **61.0639** |
| **Basket Put** | **6.7848** | 6.7888 ($\pm$ 0.0059) | 1.5396 ($\pm$ 0.0029) | 0.7494 ($\pm$ 0.0020) | **0.0000** |

*Risk-Neutral Pricing vs Real-World Outcomes*:  
Option pricing models (Item 2) do not use historical stock returns to predict where stocks will go. Instead, by no-arbitrage theory, they replace each stock's expected return with the **risk-free interest rate** ($r = 0.476\%$, minus dividends) — this is called the **risk-neutral world**. That is why the risk-neutral model prices Max-Call at `19.66` and Basket Put at `6.78`. In the **real world** (Window A and Window B), equities carry a large positive equity risk premium, growing at roughly $+10\%$ to $+28\%$ per year. Under positive real-world drift, the Max-Call expected payoff jumps to `41.69`–`50.42` (and realized `61.06` in Window B's tech/energy boom), while the Basket Put expected payoff shrinks toward zero (`1.54` under Window A drift, `0.75` under Window B drift, and `0.00` realized).

---

## 5. Secondary Result: Monthly Rolling 1-Year Windows ($M = 83$ Overlapping Windows)

*Note on Overlap*: Monthly rolling windows start every 21 trading days. Because consecutive windows share up to 11 months of identical market prices, observations are serially correlated. A 12-month moving block bootstrap is applied to preserve serial dependence.

| Product | Strategy | Mean Payoff ($) | Block Bootstrap SE | 95% Block Bootstrap CI | $\Delta$ vs Hold | 95% CI of $\Delta$ (Unrounded) | Wins / Ties / Losses vs Hold | Status |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Max Call** | **DOS Policy (Seed 1001)** | **53.00** | 5.89 | [41.48, 64.54] | -2.88 | [-5.9687, +0.4000] | **14W / 44T / 25L** | **No statistically significant difference** |
| Max Call | Hold-to-Maturity | 55.89 | 5.92 | [44.19, 67.30] | 0.00 | — | Baseline | Baseline |
| Max Call | Myopic Strategy | 10.22 | 0.67 | [9.25, 11.85] | -45.67 | [-56.51, -34.80] | 0W / 0T / 83L | Statistically Inferior |
| Max Call | Hindsight Best | 61.27 | 7.02 | [47.96, 75.46] | +5.38 | [+2.13, +9.64] | 43W / 40T / 0L | Theoretical Upper Bound |
| **Basket Put** | **DOS Policy (Seed 1001)** | **0.10** | 0.06 | [0.00, 0.21] | 0.00 | [0.0000, 0.0000] | **0W / 83T / 0L** | **No statistically significant difference** |
| Basket Put | Hold-to-Maturity | 0.10 | 0.06 | [0.00, 0.21] | 0.00 | — | Baseline | Baseline |
| Basket Put | Myopic Strategy | 2.52 | 0.69 | [1.39, 4.10] | +2.42 | [+1.3191, +4.0208] | 46W / 35T / 2L | **not claimed** (overlapping & mostly OTM) |
| Basket Put | Hindsight Best | 4.47 | 1.21 | [2.48, 7.23] | +4.37 | [+2.38, +7.13] | 46W / 37T / 0L | Theoretical Upper Bound |
