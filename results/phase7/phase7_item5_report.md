# Phase 7 Item 5: Listed American Option Pricing (AAPL 2027-02-19 Puts)

**Date**: 2026-11-26  
**Snapshot**: `2026-11-25 12:27:03 EST` (`AAPL` Spot = `$351.76`, Expiry = `2027-02-19`, $T = 86/365 = 0.235616$ yrs)  
**Market Inputs**: Risk-free rate $r = 4.153\%$ (`^IRX`, `0.04153`), AAPL TTM dividend yield $\delta = 0.3042\%$ (`0.003042`).  
**ATM Calibration**: At strike $K = 350.0$ (`mid = $17.450`), a 2400-step binomial American put tree yields $\sigma_{\text{ATM}} = 28.9902\%$ (`0.289902`).  
**Source Files**: `results/phase7/phase7_item5_aapl_puts.csv`, `results/phase7/phase7_item5_summary.csv`, `results/runs/phase7_item5_runs.csv`.

*Independence Note*: **All 7 strikes use the exact same RNG seed (`1001`, i.e., `1001` train, `2001` lower bound, `3001` upper bound), so the 7 strikes share the same simulated random paths and are not independent statistical evidence.**

---

## 1. (i) Algorithm Error: DOS ($N=24$) vs Binomial Trees

| Strike $K$ | Moneyness | DOS $\hat{L}$ ($\pm \text{SE}_L$) | DOS $\hat{U}$ ($\pm \text{SE}_U$) | 24-Date Bermudan Tree | $\hat{L} - \text{Berm}$ (%) | $\hat{U} - \text{Berm}$ (%) | 95% CI $[L-1.96\text{SE}_L, U+1.96\text{SE}_U]$ | Tree in CI? | DOS Point Err (%) | American Tree ($M=2400$) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 320.0 | 0.9097 | 6.3452 ($\pm$0.00664) | 6.3529 ($\pm$0.00336) | 6.3491 | -0.0039 (-0.061%) | +0.0038 (+0.060%) | [6.3322, 6.3595] | **Yes** | 0.0002% | 6.3565 |
| 330.0 | 0.9381 | 9.2432 ($\pm$0.00804) | 9.2513 ($\pm$0.00403) | 9.2473 | -0.0041 (-0.044%) | +0.0040 (+0.043%) | [9.2275, 9.2592] | **Yes** | 0.0008% | 9.2575 |
| 340.0 | 0.9666 | 12.9243 ($\pm$0.00946) | 12.9354 ($\pm$0.00465) | 12.9296 | -0.0053 (-0.041%) | +0.0058 (+0.045%) | [12.9058, 12.9445] | **Yes** | 0.0019% | 12.9430 |
| 350.0 *(ATM)* | 0.9950 | 17.4292 ($\pm$0.01087) | 17.4371 ($\pm$0.00532) | 17.4333 | -0.0041 (-0.024%) | +0.0038 (+0.022%) | [17.4079, 17.4475] | **Yes** | 0.0008% | 17.4500 |
| 360.0 | 1.0234 | 22.7522 ($\pm$0.01223) | 22.7720 ($\pm$0.00609) | 22.7594 | -0.0072 (-0.032%) | +0.0126 (+0.055%) | [22.7282, 22.7839] | **Yes** | 0.0118% | 22.7796 |
| 370.0 | 1.0519 | 28.8688 ($\pm$0.01322) | 28.9002 ($\pm$0.00639) | 28.8848 | -0.0160 (-0.055%) | +0.0154 (+0.053%) | [28.8429, 28.9127] | **Yes** | 0.0009% | 28.9081 |
| 380.0 | 1.0803 | 35.7314 ($\pm$0.01406) | 35.7661 ($\pm$0.00692) | 35.7518 | -0.0204 (-0.057%) | +0.0143 (+0.040%) | [35.7039, 35.7797] | **Yes** | 0.0083% | 35.7787 |

- **Bermudan vs American Discretization**: DOS matches the 24-date Bermudan tree within **`0.0118%`** (and for every strike, $\hat{L} < \text{BermTree} < \hat{U}$ with the Bermudan tree strictly inside the 95% CI). It differs from the 2,400-step American (continuous-exercise) tree by **`0.075%`–`0.116%`** (`0.08%–0.12%`), which is the time-discretization effect of restricting exercise to 24 dates.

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
- **Interpretation**: DOS solves the 24-date Black-Scholes optimal-stopping problem within `0.0118%` of the exact binomial tree. The `$1.31` discrepancy against live market quotes is **Model Error** caused by the **equity implied volatility skew**: the market prices downside puts ($K=320$) at `33.13%` IV and upside puts ($K=380$) at `26.34%` IV, whereas constant-volatility Black-Scholes uses a flat `28.99%` IV.
