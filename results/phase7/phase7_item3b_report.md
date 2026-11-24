# Phase 7 Item 3b (Exploratory): Real-World Drift Policy Training & Backtest

**Date**: 2026-11-25  
**Status**: **Exploratory** (no pass/fail criterion, per addendum in `results/phase7_criteria.md`).  
**Source Files**:  
- Run Log: `results/runs/phase7_item3b_runs.csv`
- Summary: `results/phase7/phase7_item3b_summary.csv`
- Per-Window Trades: `results/phase7/window_b_nonoverlapping_item3b_trades.csv`
- Window-A Log-Drifts: `results/phase7/window_a_log_drifts.csv`

---

## 1. Window-A Real-World Drift Estimation & Uncertainty

For each stock, we estimate the annualized log-drift from Window A (2012-01-03 to 2018-12-31) as $\hat{\mu}_{\log, A} = \text{mean}(\Delta \log \text{Close}) \times 252$:

| Ticker | Window-A Annualized Log-Drift | 7-Year Estimation SE ($\pm$ per year) |
|:---:|:---:|:---:|
| **AAPL** | +0.1415 (+14.15%) | $\pm$ 0.0966 ($\pm$ 9.66%) |
| **MSFT** | +0.1910 (+19.10%) | $\pm$ 0.0874 ($\pm$ 8.74%) |
| **JPM** | +0.1470 (+14.70%) | $\pm$ 0.0827 ($\pm$ 8.27%) |
| **XOM** | -0.0332 (-3.32%) | $\pm$ 0.0667 ($\pm$ 6.67%) |
| **JNJ** | +0.0963 (+9.63%) | $\pm$ 0.0562 ($\pm$ 5.62%) |

> [!WARNING]
> **Large Estimation Error**: A 7-year sample mean return has a very large estimation error — roughly **$\pm 6$ to $10$ percentage points per year per stock** ($\pm 0.0562$ to $\pm 0.0966$). Unlike volatility and correlations, historical drift is notoriously noisy and unstable across regimes.

---

## 2. Out-of-Sample Evaluation on Window B ($K = 7$ Non-Overlapping Windows)

We trained a second DOS policy per product (9,000 steps, warm start, linear LR decay, seed 1001) on simulated Black-Scholes paths using $\hat{\mu}_{\log, A}$ as the log-drift per stock while keeping Window-A volatilities, correlations, $r=0.00476$, and dividends unchanged.

### Summary Comparison (Seed 1001, 10,000-Resample Bootstrap 95% CIs):

| Product | RW-DOS Mean ($) | RN-DOS Mean ($) | Hold Mean ($) | RW-DOS vs Hold (95% CI) | W / T / L vs Hold | RW-DOS vs RN-DOS (95% CI) | W / T / L vs RN-DOS |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Max Call** | **58.1390** | 56.3348 | 61.0639 | **-2.9249** ([-8.7748, 0.0000]) | **0W / 6T / 1L** | **+1.8042** ([-0.8997, +6.3124]) | **1W / 5T / 1L** |
| **Basket Put** | **3.5062** | 0.0000 | 0.0000 | **+3.5062** ([+0.8058, +6.8603]) | **3W / 4T / 0L** | **+3.5062** ([+0.8058, +6.8603]) | **3W / 4T / 0L** |

### Per-Window Breakdown (`window_b_nonoverlapping_item3b_trades.csv`):

#### Max Call
| Window | Dates | Hold ($) | RN-DOS ($\tau$) | RW-DOS ($\tau$) | Difference (RW - RN) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| `window_00` | 2019-01-02 to 2020-01-02 | 89.7629 | 89.7629 ($\tau=12$) | 89.7629 ($\tau=12$) | 0.0000 |
| `window_01` | 2020-01-02 to 2020-12-31 | 76.3495 | 78.4488 ($\tau=8$) | 76.3495 ($\tau=12$) | -2.0993 |
| `window_02` | 2020-12-31 to 2021-12-31 | 50.9662 | 50.9662 ($\tau=12$) | 50.9662 ($\tau=12$) | 0.0000 |
| `window_03` | 2021-12-31 to 2023-01-03 | 73.7127 | 38.5093 ($\tau=6$) | 53.2382 ($\tau=8$) | +14.7289 |
| `window_04` | 2023-01-03 to 2024-01-04 | 53.3227 | 53.3227 ($\tau=12$) | 53.3227 ($\tau=12$) | 0.0000 |
| `window_05` | 2024-01-04 to 2025-01-06 | 40.3187 | 40.3187 ($\tau=12$) | 40.3187 ($\tau=12$) | 0.0000 |
| `window_06` | 2025-01-06 to 2026-01-08 | 43.0149 | 43.0149 ($\tau=12$) | 43.0149 ($\tau=12$) | 0.0000 |

#### Basket Put
| Window | Dates | Hold ($) | RN-DOS ($\tau$) | RW-DOS ($\tau$) | Difference (RW - RN) |
|:---:|:---:|:---:|:---:|:---:|:---:|
| `window_00` | 2019-01-02 to 2020-01-02 | 0.0000 | 0.0000 ($\tau=12$) | 0.0000 ($\tau=12$) | 0.0000 |
| `window_01` | 2020-01-02 to 2020-12-31 | 0.0000 | 0.0000 ($\tau=12$) | **7.1637** ($\tau=2$) | **+7.1637** |
| `window_02` | 2020-12-31 to 2021-12-31 | 0.0000 | 0.0000 ($\tau=12$) | 0.0000 ($\tau=12$) | 0.0000 |
| `window_03` | 2021-12-31 to 2023-01-03 | 0.0000 | 0.0000 ($\tau=12$) | **5.6405** ($\tau=6$) | **+5.6405** |
| `window_04` | 2023-01-03 to 2024-01-04 | 0.0000 | 0.0000 ($\tau=12$) | 0.0000 ($\tau=12$) | 0.0000 |
| `window_05` | 2024-01-04 to 2025-01-06 | 0.0000 | 0.0000 ($\tau=12$) | 0.0000 ($\tau=12$) | 0.0000 |
| `window_06` | 2025-01-06 to 2026-01-08 | 0.0000 | 0.0000 ($\tau=12$) | **11.7394** ($\tau=3$) | **+11.7394** |

---

## 3. Economic Interpretation

- **Why Risk-Neutral vs Real-World Policies Differ**:
  - Under **risk-neutral pricing** (Item 2/3), expected stock growth is set to $r - \delta_i \approx -1\%\text{ to }-2\%$ per year. Therefore, a put holder expects stocks to stay flat or drift down slightly and waits, whereas a call holder is slightly more willing to cash out early.
  - Under **positive real-world drift** (Item 3b, $\sim +10\%$ to $+19\%$ per year for AAPL/MSFT/JPM/JNJ), stocks are expected to climb over time:
    - For **Max-Call**, waiting is more valuable, so `RW-DOS` holds longer (6 of 7 windows to $\tau=12$, and $\tau=8$ instead of $\tau=6$ in `window_03`), raising mean payoff from `56.33` to `58.14`.
    - For **Basket Put**, positive drift erodes put value over time (stocks tend to recover from dips). Consequently, `RW-DOS` learns to exercise **promptly during mid-year market sell-offs** (`window_01` at $\tau=2$, `window_03` at $\tau=6$, `window_06` at $\tau=3$), capturing `$3.51` mean payoff vs `$0.00` for both `RN-DOS` and `Hold`.
