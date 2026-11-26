# Phase 7 Item 1: Real-Market Data Quality Audit and Window-A Parameter Estimation

**Date**: 2026-11-24  
**Data Sources**: yfinance (daily split-adjusted and unadjusted prices, dividends, actions); FRED Treasury 1-Year Rate (fallback ^IRX).  
**Underlying CSV Sources**:
- `results/phase7/data_quality_summary.csv`
- `results/phase7/window_a_parameters.csv`
- `results/phase7/window_a_correlation_matrix.csv`
- `results/runs/phase7_item1_runs.csv`

---

## 1. Data Quality and Summary Statistics (2012-01-03 to 2026-11-23)

| Ticker | Total Trading Days | Start Date | End Date | NaN Count (Close) | NaN Count (Adj Close) | Window A Days | Avg Days/Year (Window A) | Min Close ($) | Max Close ($) | Mean Close ($) |
|:------:|:------------------:|:----------:|:--------:|:-----------------:|:---------------------:|:-------------:|:------------------------:|:-------------:|:-------------:|:--------------:|
| **AAPL** | 3745 | 2012-01-03 | 2026-11-23 | 0 | 0 | 1760 | 251.43 | 13.9475 | 356.2700 | 102.2600 |
| **MSFT** | 3745 | 2012-01-03 | 2026-11-23 | 0 | 0 | 1760 | 251.43 | 26.3700 | 555.8000 | 190.8864 |
| **JPM**  | 3745 | 2012-01-03 | 2026-11-23 | 0 | 0 | 1760 | 251.43 | 31.0000 | 365.1800 | 127.7997 |
| **XOM**  | 3745 | 2012-01-03 | 2026-11-23 | 0 | 0 | 1760 | 251.43 | 31.4500 | 187.2500 | 90.2212 |
| **JNJ**  | 3745 | 2012-01-03 | 2026-11-23 | 0 | 0 | 1760 | 251.43 | 61.7800 | 285.7500 | 138.0168 |

### Stock Split Audit: AAPL 4-for-1 Split on August 31, 2020
- **Pre-Split (2020-08-28)**: Split-adjusted Close = `$124.81`, Adj Close = `$120.86`
- **Split Date (2020-08-31)**: Split-adjusted Close = `$129.04`, Adj Close = `$124.96`, Split Ratio = `4.0`
- **Realized 1-Day Log Return**: `+3.33%`
- **Audit Finding**: `Close` and `Adj Close` are consistently split-adjusted across historical boundaries. Zero artificial split plunges (such as -75%) exist in the return series.

---

## 2. Window-A Estimated Model Parameters (2012-01-01 to 2018-12-31)

Sample size: $T = 1759$ daily log return observations across 7 calendar years ($251.43 \approx 252$ trading days/year).  
Risk-free rate: Average 1-year Treasury rate over Window A is $r = 0.476\%$ ($0.00476$).

| Ticker | Annualized Volatility $\sigma$ | Volatility (%) | Window A Avg Div Yield (%) | 2012 Div Yield (%) | Window B TTM Div Yield (%) | Risk-Free Rate $r$ (%) | Volatility Out of Range? |
|:------:|:------------------------------:|:--------------:|:--------------------------:|:------------------:|:--------------------------:|:----------------------:|:------------------------:|
| **AAPL** | 0.2550 | 25.50% | 1.72% | 1.29% | 1.79% | 0.476% | No |
| **MSFT** | 0.2306 | 23.06% | 2.38% | 3.10% | 1.70% | 0.476% | No |
| **JPM**  | 0.2182 | 21.82% | 2.52% | 3.29% | 2.50% | 0.476% | No |
| **XOM**  | 0.1748 | 17.48% | 3.22% | 2.53% | 4.63% | 0.476% | No |
| **JNJ**  | 0.1481 | 14.81% | 2.84% | 3.64% | 2.77% | 0.476% | **FLAG: < 15%** |

---

## 3. Shrunk Asset Correlation Matrix (Ledoit-Wolf Shrinkage)

Shrinkage intensity: $\alpha = 0.0138$.  
Target matrix: Scaled identity matrix (constant correlation / diagonal shrinkage).

| Ticker | AAPL | MSFT | JPM | XOM | JNJ |
|:------:|:----:|:----:|:---:|:---:|:---:|
| **AAPL** | 1.0000 | 0.3998 | 0.3215 | 0.2733 | 0.2362 |
| **MSFT** | 0.3998 | 1.0000 | 0.4288 | 0.3712 | 0.3619 |
| **JPM**  | 0.3215 | 0.4288 | 1.0000 | 0.4849 | 0.4015 |
| **XOM**  | 0.2733 | 0.3712 | 0.4849 | 1.0000 | 0.4302 |
| **JNJ**  | 0.2362 | 0.3619 | 0.4015 | 0.4302 | 1.0000 |

- **Minimum off-diagonal correlation**: `0.2362` (AAPL - JNJ)
- **Maximum off-diagonal correlation**: `0.4849` (JPM - XOM)
- **Mean off-diagonal correlation**: `0.3709`
- **Range Check**: All off-diagonal correlations strictly fall within the typical range $[0.10, 0.80]$.
