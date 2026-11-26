# Phase 7 Item 4: Stress Tests, Martingale Verification, & Volatility Analysis

**Date**: 2026-11-25  
**Source Files**:  
- Summary: `results/phase7/phase7_item4_summary.csv`
- Martingale Checks (1M paths): `results/phase7/item4_martingale_tests.csv`
- Annualized Volatilities: `results/phase7/item4_annualized_volatilities.csv`
- Heston $\xi$ Sanity Test: `results/phase7/item4_heston_xi_sanity.csv`
- Runner Logs: `results/runs/phase7_item4_runs.csv`

> [!NOTE]
> **Errata**: The initial `(a2)` centered bootstrap result (`DOS - Hold = -0.4861` for `RN_seed1001`) was invalid due to a centering bug (using Window-A variance $-\frac{1}{2}\sigma_A^2$ instead of the empirical Window-B block cumulant, which left a $+1\%$ to $+4\%$ upward drift bias on the paths) and has been superseded by the exact martingale-centered `(a2)` result (`DOS - Hold = -0.1031`).

---

## 1. Exact Scenario Formulations & Martingale Equations

1. **(a) Bootstrap of Real Returns (`a_real_bootstrap`)**:
   1-year paths ($N=12$) built from 12 random 21-day blocks of joint 5-stock Window-B log returns. Preserves real-world equity drift (hence not a risk-neutral martingale).
2. **(a2) Centered Bootstrap (`a2_centered_bootstrap`)**:
   *Why initial naive centering failed*: Using Window-A variance ($-\frac{1}{2}\sigma_{A,i}^2$) fails the martingale test ($z = 38\text{--}128$) because Window-B has higher volatility (e.g., XOM $31.37\%$ vs $17.48\%$) and non-Gaussian block tails.
   *Exact centering formula*: For each 21-day block sum $b_{m,i}$ ($m=1\dots M$), we apply the exact empirical cumulant martingale adjustment:
   $$\text{block\_adj}_i = \frac{r - \delta_i}{12} - \log\left(\frac{1}{M}\sum_{m=1}^M \exp(b_{m,i})\right)$$
   This incorporates the exact **Window-B 21-day block variance and higher cumulants**, guaranteeing $\mathbb{E}[\exp(-(r-\delta_i)t_n) S_{t_n}^i] = 100$ at every step.
3. **(a3) Rescaled Centered Bootstrap (`a3_rescaled_centered_bootstrap`, Exploratory)**:
   Subtracts each stock's Window-B daily mean log return, rescales daily deviations so the 21-day block volatility matches Window-A $\sigma_{A,i}$, and applies the exact empirical cumulant martingale adjustment above.
4. **(b) Heston Stochastic Volatility (`b_heston_sv`)**:
   Per-stock Heston with $v_{i,0} = \theta_i = \sigma_{A,i}^2$, $\kappa = 2.0$, $\xi = 0.5$, $\rho_{sv} = -0.7$, simulated via **full-truncation Euler** ($v_t^+ = \max(v_t, 0)$) on **252 daily steps** ($\Delta t = 1/252$):
   - **Heston log-drift**: $(r - \delta_i - \frac{1}{2}v_{i,t}^+)\Delta t$
   - **Correlation**: Asset shocks $Z_t^S = \epsilon_t^S L_{\text{corr}}^T$ use the Window-A Cholesky factor; each stock's variance shock is $Z_{i,t}^v = \rho_{sv} Z_{i,t}^S + \sqrt{1 - \rho_{sv}^2}\,\epsilon_{i,t}^v$.

---

## 2. Martingale Tests (1,000,000 Paths) & Annualized Volatilities

### 1,000,000-Path Martingale Verification (`item4_martingale_tests.csv`)
Check: $\mathbb{E}[\exp(-(r - \delta_i)T) S_T^i] = 100.0000$ within 4 SE ($|z| < 4.0$).

| Scenario | AAPL ($z$) | MSFT ($z$) | JPM ($z$) | XOM ($z$) | JNJ ($z$) | All Stocks Pass 4 SE? |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `(a)` Real Bootstrap *(real-world drift)* | 139.4477 (1019.53) | 129.2814 (895.22) | 123.0487 (728.77) | 120.4652 (552.42) | 114.6336 (708.39) | N/A (Real Drift) |
| `(a2)` Centered Bootstrap (Exact RN) | 99.9997 (0.01) | 100.0232 (0.92) | 99.9568 (1.68) | 99.9586 (1.35) | 100.0136 (0.75) | **PASS (5/5)** |
| `(a3)` Rescaled Vol-A Bootstrap (Exact RN) | 99.9939 (0.24) | 99.9984 (0.07) | 99.9787 (1.00) | 99.9886 (0.67) | 100.0027 (0.18) | **PASS (5/5)** |
| `(b)` Heston Stochastic Volatility | 99.9838 (0.68) | 100.0225 (1.05) | 99.9861 (0.69) | 99.9988 (0.07) | 100.0036 (0.26) | **PASS (5/5)** |

### Annualized Volatility Comparison (`item4_annualized_volatilities.csv`)

| Ticker | Window A ($\sigma_A$) | Window B (Daily Ann.) | `(a2)` Centered Bootstrap | `(a3)` Rescaled Bootstrap | `(b)` Heston SV |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **AAPL** | 0.2550 | 0.3051 | 0.2765 | 0.2549 | 0.2681 |
| **MSFT** | 0.2306 | 0.2921 | 0.2499 | 0.2307 | 0.2421 |
| **JPM** | 0.2182 | 0.2921 | 0.2646 | 0.2180 | 0.2295 |
| **XOM** | 0.1748 | 0.3098 | 0.3137 | 0.1749 | 0.1841 |
| **JNJ** | 0.1481 | 0.1957 | 0.1775 | 0.1481 | 0.1554 |

---

## 3. Stress Test Results ($100,000$ Paths per Scenario, `phase7_item4_summary.csv`)

### Max Call (Item 2 Model Value $\hat{L}_{1001} = 19.6799$)

| Policy | Scenario | DOS Mean ($\pm$ SE) | Hold Mean ($\pm$ SE) | Myopic Mean ($\pm$ SE) | DOS - Hold ($\pm$ Paired SE) | DOS mean minus Item 2 $\hat{L}_{1001}$ | Criterion Status |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `RN_seed1001` | (a) Real Bootstrap | 54.1564 ($\pm$0.0848) | 59.0986 ($\pm$0.1069) | 9.8957 ($\pm$0.0179) | **-4.9422** ($\pm$0.0540) | +34.4765 | **NOT MET (-4.9422)** |
| `RN_seed1001` | (a2) Centered Bootstrap | 25.8833 ($\pm$0.0636) | 25.9864 ($\pm$0.0734) | 7.9837 ($\pm$0.0166) | **-0.1031** ($\pm$0.0364) | +6.2034 | **NOT MET (-0.1031)** |
| `RN_seed1001` | (a3) Rescaled Vol-A *(Exploratory)* | 20.4505 ($\pm$0.0536) | 20.3515 ($\pm$0.0575) | 6.4466 ($\pm$0.0136) | **+0.0990** ($\pm$0.0216) | +0.7706 | **EXPLORATORY (+0.0990)** |
| `RN_seed1001` | (b) Heston SV | 16.3863 ($\pm$0.0391) | 16.3338 ($\pm$0.0399) | 5.8502 ($\pm$0.0118) | **+0.0525** ($\pm$0.0094) | -3.2936 | **MET** |
| `RW_seed1001` | (a) Real Bootstrap | 58.6616 ($\pm$0.1046) | 59.0986 ($\pm$0.1069) | 9.8957 ($\pm$0.0179) | **-0.4370** ($\pm$0.0202) | +38.9817 | **NOT MET (-0.4370)** |
| `RW_seed1001` | (a2) Centered Bootstrap | 26.0217 ($\pm$0.0714) | 25.9864 ($\pm$0.0734) | 7.9837 ($\pm$0.0166) | **+0.0354** ($\pm$0.0178) | +6.3418 | **MET** |
| `RW_seed1001` | (a3) Rescaled Vol-A *(Exploratory)* | 20.3564 ($\pm$0.0574) | 20.3515 ($\pm$0.0575) | 6.4466 ($\pm$0.0136) | **+0.0049** ($\pm$0.0038) | +0.6765 | **EXPLORATORY (+0.0049)** |
| `RW_seed1001` | (b) Heston SV | 16.3344 ($\pm$0.0399) | 16.3338 ($\pm$0.0399) | 5.8502 ($\pm$0.0118) | **+0.0006** ($\pm$0.0009) | -3.3455 | **MET (within noise)** |

### Basket Put (Item 2 Model Value $\hat{L}_{1001} = 6.7782$)

| Policy | Scenario | DOS Mean ($\pm$ SE) | Hold Mean ($\pm$ SE) | Myopic Mean ($\pm$ SE) | DOS - Hold ($\pm$ Paired SE) | DOS mean minus Item 2 $\hat{L}_{1001}$ | Criterion Status |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `RN_seed1001` | (a) Real Bootstrap | 1.2855 ($\pm$0.0148) | 1.2855 ($\pm$0.0148) | 2.1277 ($\pm$0.0138) | **+0.0000** ($\pm$0.0000) | -5.4927 | **TIE (policy never exercises early)** |
| `RN_seed1001` | (a2) Centered Bootstrap | 7.2521 ($\pm$0.0314) | 7.2521 ($\pm$0.0314) | 3.1466 ($\pm$0.0140) | **+0.0000** ($\pm$0.0000) | +0.4739 | **TIE (policy never exercises early)** |
| `RN_seed1001` | (a3) Rescaled Vol-A *(Exploratory)* | 6.0795 ($\pm$0.0261) | 6.0795 ($\pm$0.0261) | 2.6223 ($\pm$0.0112) | **+0.0000** ($\pm$0.0000) | -0.6987 | **EXPLORATORY (TIE: policy never exercises early)** |
| `RN_seed1001` | (b) Heston SV | 5.9656 ($\pm$0.0270) | 5.9656 ($\pm$0.0270) | 2.5947 ($\pm$0.0084) | **+0.0000** ($\pm$0.0000) | -0.8126 | **TIE (policy never exercises early)** |
| `RW_seed1001` | (a) Real Bootstrap | 2.5684 ($\pm$0.0173) | 1.2855 ($\pm$0.0148) | 2.1277 ($\pm$0.0138) | **+1.2829** ($\pm$0.0139) | -4.2098 | **MET** |
| `RW_seed1001` | (a2) Centered Bootstrap | 5.6898 ($\pm$0.0189) | 7.2521 ($\pm$0.0314) | 3.1466 ($\pm$0.0140) | **-1.5623** ($\pm$0.0239) | -1.0884 | **NOT MET (-1.5623)** |
| `RW_seed1001` | (a3) Rescaled Vol-A *(Exploratory)* | 4.9719 ($\pm$0.0161) | 6.0795 ($\pm$0.0261) | 2.6223 ($\pm$0.0112) | **-1.1075** ($\pm$0.0193) | -1.8063 | **EXPLORATORY (-1.1075)** |
| `RW_seed1001` | (b) Heston SV | 4.6027 ($\pm$0.0125) | 5.9656 ($\pm$0.0270) | 2.5947 ($\pm$0.0084) | **-1.3629** ($\pm$0.0224) | -2.1755 | **NOT MET (-1.3629)** |

---

## 4. Heston Volatility-of-Volatility ($\xi$) Sanity Test (`item4_heston_xi_sanity.csv`)

Setting $\xi = 0.01$ (nearly deterministic volatility) confirms that the Max-Call value returns toward the Black-Scholes value (`19.5719` for Hold). At $100,000$ paths, Hold was `19.3977` vs `19.5719` (a `0.9%` / `2.9 SE` Monte Carlo fluctuation). Re-running $\xi = 0.01$ at $400,000$ paths yields Hold = `19.5003` ($\pm 0.0301$) and DOS = `19.5744` ($\pm 0.0284$):

| $\xi$ (vol-of-vol) | Paths ($N$) | Hold Mean ($\pm$ SE) | DOS Mean ($\pm$ SE) | DOS - Hold |
|:---:|:---:|:---:|:---:|:---:|
| **0.01** | 100,000 | 19.3977 ($\pm$0.0600) | 19.5207 ($\pm$0.0567) | +0.1231 |
| **0.01** | 400,000 | 19.5003 ($\pm$0.0301) | 19.5744 ($\pm$0.0284) | +0.0741 |
| **0.10** | 100,000 | 18.7560 ($\pm$0.0547) | 18.8724 ($\pm$0.0525) | +0.1164 |
| **0.25** | 100,000 | 17.7384 ($\pm$0.0476) | 17.8265 ($\pm$0.0462) | +0.0881 |
| **0.50** | 100,000 | 16.3338 ($\pm$0.0399) | 16.3863 ($\pm$0.0391) | +0.0525 |
