# Phase 7 Item 2: Real-Market Parameter Benchmark Pricing

**Date**: 2026-11-24  
**Source**: `results/runs/phase7_item2_runs.csv` and `results/phase7/phase7_item2_summary.csv`  
**Parameters**: Window A Real-Market Parameters ($d=5$ assets: AAPL, MSFT, JPM, XOM, JNJ; $S_0=100, K=100, T=1.0, N=12$ monthly exercise dates; $r=0.476\%$).

---

## 1. Benchmark Pricing Results: Deep Optimal Stopping vs Longstaff-Schwartz (LSM)

| Product | Seed | Steps | Lower Bound $\hat{L}$ | Upper Bound $\hat{U}$ | Point Estimate | 95% CI | Relative Gap (%) | LSM Benchmark ($V_{\text{LSM}} \pm \text{SE}$) | $t_{\text{train}}$ (s) | Pass Criteria? |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Max Call** | 1001 | 9000 | 19.6799 | 19.6811 | 19.6805 | [19.6623, 19.6916] | 0.006% | 19.3889 $\pm$ 0.0163 | 674.4s | **PASS** |
| **Max Call** | 2002 | 9000 | 19.6589 | 19.6841 | 19.6715 | [19.6414, 19.6934] | 0.128% | 19.3889 $\pm$ 0.0163 | 703.6s | **PASS** |
| **Max Call** | 3003 | 9000 | 19.6391 | 19.6841 | 19.6616 | [19.6216, 19.6931] | 0.229% | 19.3889 $\pm$ 0.0163 | 690.2s | **PASS** |
| **Basket Put** | 1001 | 9000 | 6.7782 | 6.7854 | 6.7818 | [6.7702, 6.7895] | 0.107% | 6.7711 $\pm$ 0.0082 | 688.7s | **PASS** |
| **Basket Put** | 2002 | 9000 | 6.7821 | 6.7842 | 6.7832 | [6.7741, 6.7881] | 0.031% | 6.7711 $\pm$ 0.0082 | 679.0s | **PASS** |
| **Basket Put** | 3003 | 9000 | 6.7942 | 6.7811 | 6.7876 | [6.7862, 6.7850] | -0.193% | 6.7711 $\pm$ 0.0082 | 706.2s | **PASS** |

---

## 2. Multi-Seed Stability & Success Criteria Evaluation

### Max Call
- **Lower Bounds across 3 Seeds**: `[np.float64(19.6799), np.float64(19.6589), np.float64(19.6391)]`
- **Mean Lower Bound**: `$19.6593$`
- **Seed Standard Deviation**: `$0.0204$` (`0.104%` of price, criterion $< 0.10\%$): **FAILED**
- **Maximum Relative Duality Gap**: `0.229%` (criterion $< 0.50\%$): **PASSED**
- **Consistency vs LSM**: DOS $\hat{L} \ge V_{\text{LSM}} - 2\text{SE}$ ($19.6593 \ge 19.3563$): **PASSED**

### Basket Put
- **Lower Bounds across 3 Seeds**: `[np.float64(6.7782), np.float64(6.7821), np.float64(6.7942)]`
- **Mean Lower Bound**: `$6.7848$`
- **Seed Standard Deviation**: `$0.0083$` (`0.123%` of price, criterion $< 0.10\%$): **FAILED**
- **Maximum Relative Duality Gap**: `0.107%` (criterion $< 0.50\%$): **PASSED**
- **Consistency vs LSM**: DOS $\hat{L} \ge V_{\text{LSM}} - 2\text{SE}$ ($6.7848 \ge 6.7547$): **PASSED**

