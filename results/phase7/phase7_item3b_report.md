# Phase 7 Item 3b (Exploratory): Real-World Drift Policy Training & Backtest

**Date**: 2026-11-25  
**Status**: **Exploratory** (no pass/fail criterion, per addendum in `results/phase7_criteria.md`).  
**Source Files**:  
- Run Log: `results/runs/phase7_item3b_runs.csv`
- All-Seeds Summary: `results/phase7/phase7_item3b_all_seeds_summary.csv`
- Drift Comparison: `results/phase7/window_a_vs_b_drifts.csv`
- Non-Overlapping Trades: `results/phase7/window_b_nonoverlapping_item3b_all_seeds.csv`
- Rolling Trades: `results/phase7/window_b_rolling_item3b_all_seeds.csv`

---

## 1. Window-A Real-World Drift vs Window-B Mean Return (The Exxon Case)

For each stock, we estimate the annualized log-drift from Window A (2012-01-03 to 2018-12-31) as $\hat{\mu}_{\log, A} = \text{mean}(\Delta \log \text{Close}) \times 252$, and compare it to Window B (2019-01-02 to 2026-11-23):

| Ticker | Window-A Log-Drift | 7-Year Estimation SE | Window-B Log-Drift | Window-B Mean 1-Yr Return ($K=7$) |
|:---:|:---:|:---:|:---:|:---:|
| **AAPL** | +0.1415 (+14.15%) | $\pm$ 0.0966 | +0.2768 (+27.68%) | +0.3672 (+36.72%) |
| **MSFT** | +0.1910 (+19.10%) | $\pm$ 0.0874 | +0.2011 (+20.11%) | +0.2877 (+28.77%) |
| **JPM** | +0.1470 (+14.70%) | $\pm$ 0.0827 | +0.1473 (+14.73%) | +0.2091 (+20.91%) |
| **XOM** | **-0.0332** (-3.32%) | $\pm$ 0.0667 | **+0.1031** (+10.31%) | **+0.1398** (+13.98%) |
| **JNJ** | +0.0963 (+9.63%) | $\pm$ 0.0562 | +0.0951 (+9.51%) | +0.0825 (+8.25%) |

> [!WARNING]
> **Large Estimation Error & The Exxon (XOM) Case**: A 7-year sample mean return has a large estimation error — roughly **$\pm 6$ to $10$ percentage points per year per stock** ($\pm 0.0562$ to $\pm 0.0966$). **Exxon (XOM)** illustrates this vividly: during Window A (2012–2018), oil prices slumped and XOM had a *negative* annualized log-drift (`-0.0332`, or `-3.32%/yr`). In Window B (2019–2026), however, XOM reversed to `+0.1031` log-drift (`+13.98%` mean 1-year return, including `+74.06%` in 2022). Using historical sample means as forward drift estimates is therefore notoriously noisy.

---

## 2. All-Seeds Evaluation: Non-Overlapping ($K=7$) & Rolling ($M=83$) Windows

*Structural Note on Basket Put*: **When hold-to-maturity pays `0.0000` (as in all 7 non-overlapping Basket Put windows), an early-exercise strategy cannot lose** (any positive early exercise is a win, and otherwise it ties at 0). Thus, Basket Put wins in the non-overlapping sample (`3W / 4T / 0L`) are **structural**.

### Summary Across All 3 Seeds (`phase7_item3b_all_seeds_summary.csv`):

| Product | Window Type | Seed | Hold Mean | RN-DOS Mean | RW-DOS Mean | RW vs Hold (95% CI) | W/T/L vs Hold | RW vs RN (95% CI) | W/T/L vs RN |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **max_call** | non_overlapping ($K=7$) | 1001 | 61.0639 | 56.3348 | **58.1390** | -2.9249 (`[-8.7748, 0.0000]`) | 0W/6T/1L | +1.8042 (`[-0.8997, 6.3124]`) | 1W/5T/1L |
| **max_call** | non_overlapping ($K=7$) | 2002 | 61.0639 | 57.1270 | **61.0639** | 0.0000 (`[0.0000, 0.0000]`) | 0W/7T/0L | +3.9369 (`[-0.8997, 12.7105]`) | 1W/5T/1L |
| **max_call** | non_overlapping ($K=7$) | 3003 | 61.0639 | 59.3334 | **57.6824** | -3.3816 (`[-10.1447, 0.0000]`) | 0W/6T/1L | -1.6510 (`[-4.3532, 0.0000]`) | 0W/5T/2L |
| **max_call** | rolling ($M=83$) | 1001 | 55.8870 | 53.0047 | **54.7373** | -1.1497 (`[-3.6963, 0.1914]`) | 3W/73T/7L | +1.7325 (`[-0.8799, 3.9088]`) | 19W/47T/17L |
| **max_call** | rolling ($M=83$) | 2002 | 55.8870 | 53.0872 | **55.8870** | 0.0000 (`[0.0000, 0.0000]`) | 0W/83T/0L | +2.7998 (`[-0.3919, 6.3454]`) | 23W/46T/14L |
| **max_call** | rolling ($M=83$) | 3003 | 55.8870 | 53.2638 | **54.7769** | -1.1101 (`[-3.3879, 0.0111]`) | 1W/74T/8L | +1.5131 (`[-1.2830, 3.8731]`) | 17W/47T/19L |
| **basket_put** | non_overlapping ($K=7$) | 1001 | 0.0000 | 0.0000 | **3.5062** | +3.5062 (`[0.8058, 6.8603]`) | 3W/4T/0L | +3.5062 (`[0.8058, 6.8603]`) | 3W/4T/0L |
| **basket_put** | non_overlapping ($K=7$) | 2002 | 0.0000 | 0.0000 | **3.5062** | +3.5062 (`[0.8058, 6.8603]`) | 3W/4T/0L | +3.5062 (`[0.8058, 6.8603]`) | 3W/4T/0L |
| **basket_put** | non_overlapping ($K=7$) | 3003 | 0.0000 | 0.0000 | **3.5062** | +3.5062 (`[0.8058, 6.8603]`) | 3W/4T/0L | +3.5062 (`[0.8058, 6.8603]`) | 3W/4T/0L |
| **basket_put** | rolling ($M=83$) | 1001 | 0.0970 | 0.0970 | **3.6014** | +3.5043 (`[1.7070, 5.8882]`) | 33W/50T/0L | +3.5043 (`[1.7070, 5.8882]`) | 33W/50T/0L |
| **basket_put** | rolling ($M=83$) | 2002 | 0.0970 | 0.0970 | **3.6014** | +3.5043 (`[1.7070, 5.8882]`) | 33W/50T/0L | +3.5043 (`[1.7070, 5.8882]`) | 33W/50T/0L |
| **basket_put** | rolling ($M=83$) | 3003 | 0.0970 | 0.0970 | **3.6014** | +3.5043 (`[1.7070, 5.8882]`) | 33W/50T/0L | +3.5043 (`[1.7070, 5.8882]`) | 33W/50T/0L |

*(Note: Rolling windows overlap and use a 12-month moving block bootstrap.)*
