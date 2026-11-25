# Phase 7 Item 4: Stress Tests (Return Bootstrap & Heston Stochastic Volatility)

**Date**: 2026-11-25  
**Source Files**:  
- Summary: `results/phase7/phase7_item4_summary.csv`
- Runner Logs: `results/runs/phase7_item4_runs.csv`

---

## 1. Stress Test Scenarios & Numerical Schemes ($100,000$ Paths Each)

We evaluate the saved **Risk-Neutral (`RN_seed1001`)** and **Real-World-Drift (`RW_seed1001`)** DOS policies against Hold-to-Maturity and Myopic on 100,000 simulated 1-year paths ($N=12$ monthly exercise dates) per scenario:

1. **(a) Bootstrap of Real Returns (`a_real_bootstrap`)**:
   1-year paths constructed by drawing 12 independent blocks of 21 consecutive trading days (with replacement) from the joint 5-stock daily log returns of Window B (2019-01-02 to 2026-11-23). Preserves real-world equity drift, fat tails, volatility clustering, and cross-stock tail dependence.
2. **(a2) Centered Bootstrap (`a2_centered_bootstrap`)**:
   Identical 21-day block bootstrap, except we subtract each stock's Window-B mean daily log return and add its risk-neutral daily log-drift $(r - \delta_i - \frac{1}{2}\sigma_{A,i}^2)/252$. This isolates fat tails and volatility clustering from drift.
3. **(b) Heston Stochastic Volatility (`b_heston_sv`)**:
   Per-stock Heston model with $v_{i,0} = \theta_i = \sigma_{A,i}^2$, mean-reversion speed $\kappa = 2.0$, vol-of-vol $\xi = 0.5$, and leverage correlation $\rho_{sv} = -0.7$ under risk-neutral drift $r - \delta_i$.
   - *Discretization*: **Full-truncation Euler** scheme on **252 daily steps** ($\Delta t = 1/252$, 21 daily steps per exercise date), where $v^+ = \max(v, 0)$.
   - *Correlation*: Asset Brownian shocks $Z_t^S$ are correlated across the 5 stocks via the Window-A Cholesky factor $L_{\text{corr}}$ ($Z_t^S = \epsilon_t^S L_{\text{corr}}^T$). Each stock's variance shock is correlated with its own asset shock via $Z_{i,t}^v = \rho_{sv} Z_{i,t}^S + \sqrt{1 - \rho_{sv}^2}\,\epsilon_{i,t}^v$.

**Pre-Registered Criterion**: DOS realized mean payoff $\ge$ Hold-to-Maturity mean payoff in `(a)`, `(a2)`, and `(b)`.

---

## 2. Stress Test Results (`phase7_item4_summary.csv`)

### Max Call (Item 2 Model Value $\hat{L}_{1001} = 19.6799$)

| Policy | Scenario | DOS Mean ($\pm$ SE) | Hold Mean ($\pm$ SE) | Myopic Mean ($\pm$ SE) | DOS - Hold ($\pm$ Paired SE) | Drop vs Model $\hat{L}_{1001}$ | Criterion Status |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `RN_seed1001` | (a) Real Return Bootstrap | 54.1565 ($\pm$0.0848) | 59.0986 ($\pm$0.1069) | 9.8957 ($\pm$0.0179) | **-4.9420** ($\pm$0.0540) | +34.4766 | **NOT MET (-4.9420)** |
| `RN_seed1001` | (a2) Centered Bootstrap | 27.6349 ($\pm$0.0650) | 28.1211 ($\pm$0.0766) | 8.1322 ($\pm$0.0167) | **-0.4861** ($\pm$0.0387) | +7.9550 | **NOT MET (-0.4861)** |
| `RN_seed1001` | (b) Heston SV | 16.3863 ($\pm$0.0391) | 16.3338 ($\pm$0.0399) | 5.8502 ($\pm$0.0118) | **+0.0525** ($\pm$0.0094) | -3.2936 | **MET** |
| `RW_seed1001` | (a) Real Return Bootstrap | 58.6616 ($\pm$0.1046) | 59.0986 ($\pm$0.1069) | 9.8957 ($\pm$0.0179) | **-0.4370** ($\pm$0.0202) | +38.9817 | **NOT MET (-0.4370)** |
| `RW_seed1001` | (a2) Centered Bootstrap | 28.0481 ($\pm$0.0738) | 28.1211 ($\pm$0.0766) | 8.1322 ($\pm$0.0167) | **-0.0730** ($\pm$0.0200) | +8.3682 | **NOT MET (-0.0730)** |
| `RW_seed1001` | (b) Heston SV | 16.3344 ($\pm$0.0399) | 16.3338 ($\pm$0.0399) | 5.8502 ($\pm$0.0118) | **+0.0006** ($\pm$0.0009) | -3.3455 | **MET** |

### Basket Put (Item 2 Model Value $\hat{L}_{1001} = 6.7782$)

| Policy | Scenario | DOS Mean ($\pm$ SE) | Hold Mean ($\pm$ SE) | Myopic Mean ($\pm$ SE) | DOS - Hold ($\pm$ Paired SE) | Drop vs Model $\hat{L}_{1001}$ | Criterion Status |
|:---:|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| `RN_seed1001` | (a) Real Return Bootstrap | 1.2855 ($\pm$0.0148) | 1.2855 ($\pm$0.0148) | 2.1277 ($\pm$0.0138) | **+0.0000** ($\pm$0.0000) | -5.4927 | **MET** |
| `RN_seed1001` | (a2) Centered Bootstrap | 6.4849 ($\pm$0.0302) | 6.4849 ($\pm$0.0302) | 3.0995 ($\pm$0.0141) | **+0.0000** ($\pm$0.0000) | -0.2933 | **MET** |
| `RN_seed1001` | (b) Heston SV | 5.9656 ($\pm$0.0270) | 5.9656 ($\pm$0.0270) | 2.5947 ($\pm$0.0084) | **+0.0000** ($\pm$0.0000) | -0.8126 | **MET** |
| `RW_seed1001` | (a) Real Return Bootstrap | 2.5684 ($\pm$0.0173) | 1.2855 ($\pm$0.0148) | 2.1277 ($\pm$0.0138) | **+1.2829** ($\pm$0.0139) | -4.2098 | **MET** |
| `RW_seed1001` | (a2) Centered Bootstrap | 5.4168 ($\pm$0.0190) | 6.4849 ($\pm$0.0302) | 3.0995 ($\pm$0.0141) | **-1.0681** ($\pm$0.0227) | -1.3614 | **NOT MET (-1.0681)** |
| `RW_seed1001` | (b) Heston SV | 4.6027 ($\pm$0.0125) | 5.9656 ($\pm$0.0270) | 2.5947 ($\pm$0.0084) | **-1.3629** ($\pm$0.0224) | -2.1755 | **NOT MET (-1.3629)** |

---

## 3. Economic Drivers of Pass/Fail Across Scenarios

- **Max Call in `(a)` Real Return Bootstrap (`NOT MET`)**: Window B carries $+10\text{--}28\%$ annualized real-world equity drift. The risk-neutral policy (`RN_seed1001`) assumes near-zero drift, so it exercises early and loses `-4.9420` vs Hold. Even `RW_seed1001` (trained on Window-A drift) underperforms Hold slightly (`-0.4370`) because Window B's tech/energy drift was higher than Window A's.
- **Max Call in `(a2)` Centered Bootstrap (`NOT MET` by `-0.4861`)**: Even with drift removed, Window B's higher realized volatility and fat-tailed rallies make holding slightly more valuable than Gaussian Black-Scholes predicts.
- **Max Call in `(b)` Heston SV (`MET`)**: Negative leverage correlation ($\rho_{sv} = -0.7$) dampens volatility when stocks rally, lowering the option value (`-3.2936` vs $\hat{L}_{1001}$). Both `RN_seed1001` (`+0.0525`) and `RW_seed1001` (`+0.0006`) beat Hold.
- **Basket Put (`RN_seed1001` `MET` in all 3; `RW_seed1001` `NOT MET` in `(a2)` and `(b)`)**: `RN_seed1001` holds to maturity (`DOS - Hold = 0.0000`), meeting the criterion in all 3 scenarios. Conversely, `RW_seed1001` expects positive drift and exercises puts early during dips: this **wins (`+1.2829`)** in `(a)` where positive drift exists, but **loses (`-1.0681` and `-1.3629`)** in `(a2)` and `(b)` where the simulated world has risk-neutral drift.
