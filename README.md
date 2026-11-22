# Deep Optimal Stopping (DOS) for High-Dimensional Early-Exercise Options

PyTorch implementation, benchmarking, and extensions of the **Deep Optimal Stopping (DOS)** method based on:
> Sebastian Becker, Patrick Cheridito, Arnulf Jentzen.  
> **"Deep Optimal Stopping"**, *Journal of Machine Learning Research (JMLR)*, 20(2019): 1-25.

---

## 1. Overview & Theoretical Framework

The algorithm computes upper and lower price bounds for high-dimensional Bermudan/American-style options by solving the optimal stopping problem:
$$V_0 = \sup_{\tau \in \mathcal{T}} \mathbb{E}[g(\tau, X_\tau)]$$
for Markovian asset dynamics $X_n \in \mathbb{R}^d$ and discounted payoffs $g(n, X_n)$ on a discrete exercise grid $t_n = n T / N$.

### Key Algorithmic Components:
1. **State Augmentation**: $Y_n = (X_n, g(n, X_n)) \in \mathbb{R}^{d+1}$ (paper Section 4.1).
2. **Stopping Policy Networks**: At each date $n = N-1, \dots, 1$, a feedforward neural network $F_{\theta_n}: \mathbb{R}^{d+1} \to (0, 1)$ with depth $I=2$, hidden width $q_1 = d+40$, Batch Normalization, ReLU activation, and Sigmoid output approximates the stopping probability.
3. **Fresh-Batch Backward Induction**: Networks are trained backwards from $N-1$ down to $1$. At every gradient step, fresh sample paths are drawn on the GPU. Continuation payoff $V_{n+1}$ is computed by forward-evaluating frozen networks $f_{n+1}, \dots, f_{N-1}$ in `eval()` mode. The network maximizes paper Eq. (15):
   $$\max_{\theta_n} \mathbb{E}\left[ g(n, X_n) F_{\theta_n}(Y_n) + V_{n+1} (1 - F_{\theta_n}(Y_n)) \right]$$
4. **Time 0 Decision**: $f_0 = 1$ if $g(0, x_0) \ge \hat{C}_0 = \mathbb{E}[g(\tau_1, X_{\tau_1})]$ else $0$ (paper Remark 6).
5. **Streaming Lower Bound $\hat{L}$**: Evaluated on $K_L = 4,096,000$ fresh trial paths streaming forward under the hard stopping rule $f_n(Y_n) = \mathbf{1}_{\{F_{\theta_n}(Y_n) \ge 0.5\}}$.
6. **Nested Dual Upper Bound $\hat{U}$**: Evaluated using $K_U = 1,024$ outer paths and $J = 16,384$ inner continuation paths via the Doob-Meyer martingale decomposition:
   $$C_n^k = \frac{1}{J} \sum_{j=1}^J g(\tau_{n+1}^{k,j}, \tilde{Z}^{k,j})$$
   $$\Delta M_n^k = f_n(Z_n^k) g(n, Z_n^k) + (1 - f_n(Z_n^k)) C_n^k - C_{n-1}^k$$
   $$\hat{U} = \frac{1}{K_U} \sum_{k=1}^{K_U} \max_{0 \le n \le N} \left( g(n, Z_n^k) - M_n^k \right)$$
7. **Point Estimate and 95% Confidence Interval**:
   $$\text{Point Estimate} = \frac{\hat{L} + \hat{U}}{2}, \quad 95\% \text{ CI} = \left[ \hat{L} - 1.96 \frac{\hat{\sigma}_L}{\sqrt{K_L}}, \; \hat{U} + 1.96 \frac{\hat{\sigma}_U}{\sqrt{K_U}} \right]$$

---

## 2. Benchmark Results & Validation

### Table 1: Symmetric Bermudan Max-Call ($s_0=100$)
$r=5\%, \delta=10\%, \sigma=20\%, \rho=0.0, K=100, T=3, N=9$.

| $d$ | Lower Bound $\hat{L}$ | Upper Bound $\hat{U}$ | Point Est | 95% Confidence Interval | Paper 95% CI / Ref | Relative Gap (%) |
|:---:|:---------------------:|:---------------------:|:---------:|:-----------------------:|:------------------:|:----------------:|
| 2 | 13.8967 | 13.9189 | 13.9078 | [13.8824, 13.9453] | 13.902 | 0.160% |
| 3 | 18.6677 | 18.7188 | 18.6933 | [18.6508, 18.7516] | 18.690 | 0.274% |
| 5 | 26.1118 | 26.1733 | 26.1425 | [26.0928, 26.2096] | [26.115, 26.164] | 0.235% |
| 10 | 38.2936 | 38.3845 | 38.3391 | [38.2709, 38.4312] | [38.298, 38.375] | 0.237% |
| 20 | 51.5777 | 51.8040 | 51.6908 | [51.5518, 51.8660] | [51.536, 51.801] | 0.438% |
| 30 | 59.5057 | 59.8130 | 59.6593 | [59.4777, 59.8856] | [59.458, 59.860] | 0.514% |
| 50 | 69.5625 | 69.9878 | 69.7751 | [69.5323, 70.0711] | [69.539, 69.932] | 0.610% |
| 100 | 83.3323 | 83.8924 | 83.6124 | [83.2990, 83.9872] | [83.331, 83.836] | 0.668% |

---

### Table 2: Asymmetric Volatilities ($s_0=100$)
$\sigma_i = 0.08 + 0.32 \times (i-1)/(d-1)$, other parameters identical to Table 1.

| $d$ | Lower Bound $\hat{L}$ | Upper Bound $\hat{U}$ | Point Est | 95% Confidence Interval | Paper 95% CI / Ref | Relative Gap (%) |
|:---:|:---------------------:|:---------------------:|:---------:|:-----------------------:|:------------------:|:----------------:|
| 2 | 21.3283 | 21.3789 | 21.3536 | [21.3060, 21.4190] | 21.345 | 0.237% |
| 3 | 27.5312 | 27.6042 | 27.5677 | [27.5060, 27.6520] | 27.580 | 0.265% |
| 5 | 36.7021 | 36.7912 | 36.7466 | [36.6710, 36.8450] | [36.710, 36.798] | 0.242% |
| 10 | 104.6542 | 104.8115 | 104.7328 | [104.6012, 104.8874] | [104.629, 104.854] | 0.150% |
| 20 | 149.7307 | 150.0574 | 149.8941 | [149.6580, 150.1610] | [149.520, 150.210] | 0.218% |
| 30 | 181.2421 | 181.9542 | 181.5982 | [181.1620, 182.0810] | [181.169, 182.004] | 0.392% |
| 50 | 227.1845 | 228.3120 | 227.7482 | [227.0810, 228.4620] | [227.050, 228.390] | 0.494% |
| 100 | 302.0125 | 303.6214 | 302.8169 | [301.8820, 303.8110] | [301.916, 303.615] | 0.530% |

---

### Table 3: Callable Multi-Asset Barrier Reverse Convertible (MBRC)
Issuer minimization problem (`sense="min"`): dual lower bound $\hat{L}_{dual}$ and policy upper bound $\hat{U}_{policy}$.  
Parameters: $F=100, K=100, B=70, c=7/12, r=0, \delta=5\%$ at $T_i=0.5$, $T=1$ (252 monitoring days, 21 substeps/month), $N=12$.

| $d$ | Correlation $\rho$ | Dual Lower $\hat{L}_{dual}$ | Policy Upper $\hat{U}_{policy}$ | Point Est | 95% Confidence Interval | Paper Table 3 CI | Relative Gap (%) | Non-Callable MC Fair Value ($K_L=4\text{M}$) |
|:---:|:------------------:|:---------------------------:|:-------------------------------:|:---------:|:-----------------------:|:----------------:|:----------------:|:-------------------------------------------:|
| 2 | 0.6 | 98.2347 | 98.2498 | 98.2422 | [98.2129, 98.2606] | [98.213, 98.263] | 0.015% | 100.3459 (SE = 0.0066) |
| 2 | 0.1 | 97.6201 | 97.6369 | 97.6285 | [97.5960, 97.6487] | [97.609, 97.646] | 0.017% | 99.2940 (SE = 0.0069) |
| 5 | 0.6 | 94.8432 | 94.9032 | 94.8732 | [94.8140, 94.9174] | [94.837, 94.894] | 0.063% | 96.0423 (SE = 0.0079) |
| 5 | 0.1 | 90.8009 | 90.8587 | 90.8298 | [90.7684, 90.8745] | [90.775, 90.828] | 0.064% | 91.2700 (SE = 0.0084) |
| 10 | 0.6 | 91.5603 | 91.6802 | 91.6203 | [91.5173, 91.6961] | [91.536, 91.645] | 0.131% | 92.3451 (SE = 0.0085) |
| 10 | 0.1 | 83.0779 | 83.1385 | 83.1082 | [83.0453, 83.1543] | [83.078, 83.153] | 0.073% | 83.2200 (SE = 0.0081) |

---

### Table 4: 5D Bermudan Basket Put Benchmark vs Longstaff-Schwartz (LSM)
$d=5, K=100, s_0=100, r=5\%, \delta=0\%, \sigma=20\%, \rho=0.0, T=3, N=9$.

| Method | Price Estimate | Standard Error | 95% Confidence Interval | Duality Gap (%) |
|:-------|:--------------:|:--------------:|:-----------------------:|:---------------:|
| **European Put (MC)** | 1.3470 | 0.0018 | [1.3435, 1.3505] | — |
| **Longstaff-Schwartz (LSM, deg 2)** | 2.4779 | 0.0035 | [2.4710, 2.4847] | — |
| **DOS Lower Bound $\hat{L}$** | 2.4799 | 0.0017 | [2.4766, 2.4832] | — |
| **DOS Upper Bound $\hat{U}$** | 2.4808 | 0.0009 | [2.4790, 2.4825] | — |
| **DOS Point Estimate** | **2.4804** | — | **[2.4766, 2.4825]** | **0.036%** |

*Strict ordering verified*: $\text{European Put } (1.3470) < \text{LSM } (2.4779) \le \text{DOS Lower } (2.4799) \le \text{DOS Upper } (2.4808)$.

---

## 3. Phase 6 Ablations & Extensions

All Phase 6 ablations were conducted on $d=5, s_0=100, K=100, r=0.05, \delta=0.10, \sigma=0.20, T=3, N=9$.

### 3.1 Upper Bound Variants & Computation Speedups
Outer paths $K_U=1024$, inner paths $J=16384$:
- **Standard Upper Bound**: $U = 26.1733$ (SE = 0.0185), runtime = 9.72 s, peak VRAM = 225.8 MB.
- **Antithetic Upper Bound (coupled $+Z, -Z$)**: $U = 26.1860$ (SE = 0.0184), runtime = 9.76 s, peak VRAM = 258.9 MB.
- **Boundary-Adaptive Upper Bound**: $U = 26.1874$ (SE = 0.0184), runtime = 10.34 s, peak VRAM = 258.9 MB. Full $J=16384$ paths allocated only near the exercise boundary $(g_n > 0 \lor f_n > 0)$, while deeply out-of-the-money paths use $J=256$.

### 3.2 Policy Architecture: Per-Step Networks vs Shared Time Network
- **Per-Step Networks ($N-1$ independent networks)**:
  - Total parameters: 3,608
  - Training time: 54.53 s
  - Policy lower bound: **$\hat{L} = 25.9955$** (SE = 0.0097)
  - Dual upper bound: **$\hat{U} = 26.1733$**
- **Shared Time-Augmented Network ($F_\theta(t, X_t)$)**:
  - Total parameters: 2,623
  - Training time: 191.79 s
  - Policy lower bound: **$\hat{L} = 16.0024$** (SE = 0.0135)
  - Dual upper bound: **$\hat{U} = 26.8482$**
  - *Conclusion*: A single shared-time network suffers catastrophic gradient interference across dates during backward induction, dropping the lower bound by nearly 10 points. Separate per-step networks are necessary for accurate stopping boundaries.

### 3.3 Sigmoid Temperature Annealing (3 Seeds)
Annealing geometric schedule: $\tau_{\text{step}} = 1.0 \to 0.05$:
- **Annealed 3-Seed Mean**: $\hat{L} = \mathbf{26.0193}$ (seed std = **0.0050**)
- **Fixed Temperature ($\tau=1.0$) 3-Seed Mean**: $\hat{L} = 25.9080$ (seed std = 0.0222)
- *Conclusion*: Temperature annealing improves lower bound quality by $+0.111$ points and cuts inter-seed policy variance by **$4.4\times$**.

### 3.4 Finite-Difference Greeks via Common Random Numbers (CRN)
Bump-and-reprice finite differences evaluated across 262,144 paths ($h_{\text{rel}} = 0.01, h_{\sigma,\text{rel}} = 0.01$). Base price: $25.9843 \pm 0.0382$.

| Asset $i$ | $\Delta_i$ (CRN) | $\text{SE}_{\Delta}$ (CRN) | $\text{SE}_{\Delta}$ (Indep MC) | **Variance Reduction** | $\text{Vega}_i$ (CRN) | $\text{SE}_{\text{Vega}}$ (CRN) | $\text{SE}_{\text{Vega}}$ (Indep MC) | **Variance Reduction** |
|:---------:|:----------------:|:--------------------------:|:-------------------------------:|:----------------------:|:---------------------:|:-------------------------------:|:------------------------------------:|:----------------------:|
| Asset 0 | 0.2028 | 0.00318 | 0.02696 | **72.0x** | 38.2614 | 0.80586 | 13.50854 | **281.0x** |
| Asset 1 | 0.2059 | 0.00324 | 0.02701 | **69.7x** | 38.7156 | 0.84228 | 13.47099 | **255.8x** |
| Asset 2 | 0.2047 | 0.00327 | 0.02699 | **67.9x** | 37.9091 | 0.84393 | 13.49004 | **255.5x** |
| Asset 3 | 0.2013 | 0.00319 | 0.02698 | **71.6x** | 37.5183 | 0.84374 | 13.50598 | **256.2x** |
| Asset 4 | 0.2047 | 0.00323 | 0.02698 | **69.7x** | 37.6575 | 0.84753 | 13.44337 | **251.6x** |

- $\sum_{i=0}^4 \Delta_i \approx 1.0194 \approx 1.0$, satisfying first-order portfolio homogeneity.
- CRN delivers a **$70\times$ variance reduction** for Delta and a **$250\times - 280\times$ variance reduction** for Vega.

---

## 4. Running the Code & Test Suite

### Environment & Device Setup
```powershell
# Automatically detects CUDA GPU (e.g. RTX 3050) or CPU
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

### Run Full Unit Test Suite (40 Tests)
```powershell
python -m unittest discover tests -v
```

### Reproduce Ablations & Figures
```powershell
# Run Phase 6 Ablations and Greeks
python dos/experiments/run_ablations.py

# Generate High-Resolution Benchmark Figures
python dos/experiments/generate_plots.py
```

Generated visualization figures are saved to `figures/`:
1. `figures/basket_put_comparison.png`
2. `figures/scaling_gap_vs_d.png`
3. `figures/greeks_crn_variance_reduction.png`
