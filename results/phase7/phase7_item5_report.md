# Phase 7 Item 5: Listed American Option Pricing (AAPL 2027-02-19 Puts)

**Date**: 2026-11-26  
**Snapshot**: `2026-11-25 12:27:03 EST` (`AAPL` Spot = `$351.76`, Expiry = `2027-02-19`, $T = 86/365 = 0.235616$ yrs)  
**Market Inputs**: Risk-free rate $r = 4.153\%$ (`^IRX`, `0.04153`), AAPL TTM dividend yield $\delta = 0.3042\%$ (`0.003042`).  
**ATM Calibration**: At strike $K = 350.0$ (`mid = $17.450`), a 2400-step binomial American put tree yields $\sigma_{\text{ATM}} = 28.9902\%$ (`0.289902`).  
**Source Files**: `results/phase7/phase7_item5_aapl_puts.csv`, `results/phase7/phase7_item5_summary.csv`, `results/runs/phase7_item5_runs.csv`.

---

## 1. (i) Algorithm Error: DOS ($N=24$) vs Binomial Trees

| Strike $K$ | Moneyness ($K/S_0$) | DOS Lower $\hat{L}$ | DOS Upper $\hat{U}$ | DOS Point ($\hat{L}+\hat{U})/2$ | 24-Date Bermudan Tree ($M=2400$) | 2400-Step American Tree | Algorithm Error (%) | Criterion ($\le 0.5\%$) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 320.0 | 0.9097 | 6.3452 | 6.3529 | **6.3491** | 6.3491 | 6.3565 | **0.0002%** | **PASS** |
| 330.0 | 0.9381 | 9.2432 | 9.2513 | **9.2473** | 9.2473 | 9.2575 | **0.0008%** | **PASS** |
| 340.0 | 0.9666 | 12.9243 | 12.9354 | **12.9298** | 12.9296 | 12.9430 | **0.0019%** | **PASS** |
| 350.0 *(ATM)* | 0.9950 | 17.4292 | 17.4371 | **17.4332** | 17.4333 | 17.4500 | **0.0008%** | **PASS** |
| 360.0 | 1.0234 | 22.7522 | 22.7720 | **22.7621** | 22.7594 | 22.7796 | **0.0118%** | **PASS** |
| 370.0 | 1.0519 | 28.8688 | 28.9002 | **28.8845** | 28.8848 | 28.9081 | **0.0009%** | **PASS** |
| 380.0 | 1.0803 | 35.7314 | 35.7661 | **35.7488** | 35.7518 | 35.7787 | **0.0083%** | **PASS** |

- **Result**: Maximum algorithm error across all 7 strikes is **`0.0118%`** (well within the `0.5%` pre-registered limit).

---

## 2. (ii) Model Error: DOS vs Market Mid-Quotes (Volatility Skew)

| Strike $K$ | Moneyness | DOS Point ($) | Market Mid ($) | Half-Spread ($) | Price Error (DOS - Mid) | Market IV (%) | DOS IV (%) | IV Error (pp) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 320.0 | 0.9097 | 6.3491 | 8.4750 | 0.2250 | **-2.1259** | 33.13% | 28.98% | **-4.16 pp** |
| 330.0 | 0.9381 | 9.2473 | 11.0500 | 0.3500 | **-1.8027** | 32.07% | 28.97% | **-3.10 pp** |
| 340.0 | 0.9666 | 12.9298 | 13.5250 | 0.3250 | **-0.5952** | 29.90% | 28.97% | **-0.93 pp** |
| 350.0 *(ATM)* | 0.9950 | 17.4332 | 17.4500 | 0.4000 | **-0.0168** | 28.99% | 28.97% | **-0.03 pp** |
| 360.0 | 1.0234 | 22.7621 | 21.7000 | 0.2500 | **+1.0621** | 27.39% | 28.96% | **+1.58 pp** |
| 370.0 | 1.0519 | 28.8845 | 28.2000 | 0.7500 | **+0.6845** | 27.90% | 28.95% | **+1.05 pp** |
| 380.0 | 1.0803 | 35.7488 | 34.2000 | 1.1500 | **+1.5488** | 26.34% | 28.94% | **+2.61 pp** |

- **Summary Metrics (`phase7_item5_summary.csv`)**:
  - **Out-of-Sample 6 Strikes**: $\text{MAE} = \mathbf{\$1.3054}$ vs $\text{median(Half-Spread)} = \$0.3375$ ($\text{MAE} \le \text{Half-Spread}$: **False**); median IV error = **`2.09` pp**.
  - **All 7 Strikes**: $\text{MAE} = \mathbf{\$1.0621}$ vs $\text{median(Half-Spread)} = \$0.3500$ (**False**); median IV error = **`1.58` pp**.
- **Interpretation**: DOS solves the Black-Scholes PDE/optimal-stopping problem to within `0.0118%` of the exact binomial tree (Algorithm Error $\approx 0$). The `$1.31` pricing discrepancy against live market quotes is **Model Error** caused by the **equity implied volatility skew**: the market prices downside crash protection ($K=320$) at `33.13%` IV and upside puts ($K=380$) at `26.34%` IV, whereas constant-volatility Black-Scholes uses a flat `28.99%` IV across all strikes.
