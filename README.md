# Deep Optimal Stopping (DOS) for High-Dimensional Early-Exercise Options

PyTorch implementation, benchmarking, and extensions of the **Deep Optimal Stopping (DOS)** method based on:
> Sebastian Becker, Patrick Cheridito, Arnulf Jentzen.  
> **"Deep Optimal Stopping"**, *Journal of Machine Learning Research (JMLR)*, 20(2019): 1-25.

---

## 1. Overview & Theoretical Architecture

The algorithm computes upper and lower price bounds for high-dimensional Bermudan/American-style options by solving the optimal stopping problem:
$$V_0 = \sup_{\tau \in \mathcal{T}} \mathbb{E}[g(\tau, X_\tau)]$$
for Markovian asset dynamics $X_n \in \mathbb{R}^d$ and discounted payoffs $g(n, X_n)$ on a discrete exercise grid $t_n = n T / N$.

### Algorithmic Pipeline:
1. **State Augmentation**: $Y_n = (X_n, g(n, X_n)) \in \mathbb{R}^{d+1}$ (paper Section 4.1).
2. **Stopping Policy Networks**: At each date $n = N-1, \dots, 1$, a feedforward neural network $F_{\theta_n}: \mathbb{R}^{d+1} \to (0, 1)$ with depth $I=2$, hidden width $q_1 = d+40$, Batch Normalization, ReLU activation, and Sigmoid output approximates the stopping probability.
3. **Fresh-Batch Backward Induction**: Networks are trained backwards from $N-1$ down to $1$. At every gradient step, fresh sample paths are drawn on the GPU. Continuation payoff $V_{n+1}$ is computed by forward-evaluating frozen networks in `eval()` mode. The network maximizes paper Eq. (15):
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

## 2. Benchmark Tables (Generated Strictly from `results/runs/`)

All rows below are runner-written at run time under the **9,000-step warm-start recipe** with linear LR decay over final 30% on an RTX 3050 Laptop GPU.
*Acceptance Rule*: PASS iff paper point estimate lies in our 95% CI (or literature reference interval overlaps) AND $\text{rel\_gap} \le \max(1.5 \times \text{paper gap}, 0.05\%)$.

### Table 1: Symmetric Bermudan Max-Call ($s_0=100$)
$r=5\%, \delta=10\%, \sigma=20\%, \rho=0.0, K=100, T=3, N=9$. Source: `results/runs/scaling_runs.csv`

| $d$ | Lower $\hat{L}$ | Upper $\hat{U}$ | Point Est | 95% Confidence Interval | Paper Benchmark [L, U] | Paper Point | Rel Gap (%) | Paper Gap (%) | $K_L$ | $K_U$ | $J$ | Status |
|:---:|:---------------:|:---------------:|:---------:|:-----------------------:|:----------------------:|:-----------:|:-----------:|:-------------:|:-----:|:-----:|:---:|:------:|
| 2 | 13.9098 | 13.9037 | 13.9068 | [13.895, 13.911] | [13.895, 13.903] | 13.899 | -0.044% | 0.058% | 4,096,000 | 1,024 | 16,384 | **PASS** |
| 3 | 18.6918 | 18.6918 | 18.6918 | [18.675, 18.700] | [18.690, 18.691] | 18.691 | 0.000% | 0.005% | 4,096,000 | 1,024 | 16,384 | **PASS** |
| 5 | 26.1451 | 26.1491 | 26.1471 | [26.126, 26.159] | [26.156, 26.162] | 26.159 | 0.015% | 0.023% | 4,096,000 | 1,024 | 16,384 | **PASS** |
| 10 | 38.3150 | 38.3737 | 38.3443 | [38.294, 38.389] | [38.321, 38.353] | 38.337 | 0.153% | 0.083% | 4,096,000 | 1,024 | 16,384 | **FAIL** |
| 20 | 51.5727 | 51.8685 | 51.7206 | [51.551, 51.921] | [51.571, 51.765] | 51.668 | 0.572% | 0.375% | 4,096,000 | 1,024 | 16,384 | **FAIL** |
| 30 | 59.5050 | 59.8423 | 59.6737 | [59.483, 59.911] | [59.498, 59.820] | 59.659 | 0.565% | 0.540% | 4,096,000 | 1,024 | 16,384 | **PASS** |
| 50 | 69.5641 | 69.9397 | 69.7519 | [69.541, 70.008] | [69.582, 69.889] | 69.736 | 0.538% | 0.440% | 4,096,000 | 1,024 | 16,384 | **PASS** |
| 100 | 83.3724 | 83.8571 | 83.6148 | [83.349, 83.938] | [83.380, 83.787] | 83.584 | 0.580% | 0.487% | 4,096,000 | 1,024 | 16,384 | **PASS** |

---

### Table 2: Asymmetric Volatilities Bermudan Max-Call ($s_0=100$)
$\sigma_i = 0.08 + 0.32 \times (i-1)/(d-1)$ for $d \le 5$, $\sigma_i = 0.10 + i/(2d)$ for $d > 5$. Source: `results/runs/scaling_runs.csv`

| $d$ | Lower $\hat{L}$ | Upper $\hat{U}$ | Point Est | 95% Confidence Interval | Paper Benchmark [L, U] | Paper Point | Rel Gap (%) | Paper Gap (%) | $K_L$ | $K_U$ | $J$ | Status |
|:---:|:---------------:|:---------------:|:---------:|:-----------------------:|:----------------------:|:-----------:|:-----------:|:-------------:|:-----:|:-----:|:---:|:------:|
| 2 | 19.8253 | 19.8028 | 19.8141 | [19.796, 19.818] | [19.802, 19.813] | 19.807 | -0.114% | 0.056% | 4,096,000 | 1,024 | 16,384 | **PASS** |
| 3 | 26.6889 | 26.6896 | 26.6893 | [26.657, 26.707] | [26.680, 26.684] | 26.682 | 0.003% | 0.015% | 4,096,000 | 1,024 | 16,384 | **PASS** |
| 5 | 38.0031 | 38.0126 | 38.0079 | [37.967, 38.032] | [37.976, 37.995] | 37.986 | 0.025% | 0.050% | 4,096,000 | 1,024 | 16,384 | **PASS** |
| 10 | 104.6675 | 104.8058 | 104.7366 | [104.578, 104.866] | [104.692, 104.791] | 104.742 | 0.132% | 0.095% | 4,096,000 | 1,024 | 16,384 | **PASS** |
| 20 | 149.7382 | 150.1169 | 149.9275 | [149.631, 150.221] | [149.587, 149.970] | 149.779 | 0.253% | 0.256% | 4,096,000 | 1,024 | 16,384 | **PASS** |
| 30 | 181.4593 | 181.9683 | 181.7138 | [181.339, 182.084] | [181.275, 181.898] | 181.587 | 0.280% | 0.343% | 4,096,000 | 1,024 | 16,384 | **PASS** |
| 50 | 227.5405 | 228.2700 | 227.9053 | [227.403, 228.432] | [227.386, 228.386] | 227.886 | 0.320% | 0.439% | 4,096,000 | 1,024 | 16,384 | **PASS** |
| 100 | 302.1775 | 303.4661 | 302.8218 | [302.011, 303.877] | [302.090, 303.441] | 302.765 | 0.426% | 0.446% | 4,096,000 | 1,024 | 16,384 | **PASS** |

---

### Table 3: Run-to-Run Seed Variability ($d \in \{10, 30\}$, Seed 1001 vs Seed 2002)
Source: `results/runs/scaling_runs.csv`

| Case | $d$ | Seed 1001 $\hat{L}$ | Seed 1001 $\hat{U}$ | Seed 2002 $\hat{L}$ | Seed 2002 $\hat{U}$ | $|\Delta \hat{L}|$ | $|\Delta \hat{U}|$ | Inter-Seed Spread (%) |
|:---|:---:|:------------------:|:------------------:|:------------------:|:------------------:|:----------------:|:----------------:|:---------------------:|
| Symmetric | 10 | 38.3150 | 38.3737 | 38.3427 | 38.3642 | 0.0277 | 0.0095 | 0.049% |
| Symmetric | 30 | 59.5050 | 59.8423 | 59.5046 | 59.7842 | 0.0004 | 0.0581 | 0.049% |
| Asymmetric | 10 | 104.6675 | 104.8058 | 104.6849 | 104.8457 | 0.0174 | 0.0399 | 0.027% |
| Asymmetric | 30 | 181.4593 | 181.9683 | 181.3754 | 181.9822 | 0.0839 | 0.0139 | 0.027% |

---

### Table 4: 1D Bermudan Put Benchmark Runs ($N=10$)
Source: `results/runs/put_1d_runs.csv`

| Run ID | Source Log | Steps | Seed | Lower $\hat{L}$ | Upper $\hat{U}$ | 95% Confidence Interval | Tree Reference ($N=10$) | Status |
|:-------|:----------:|:-----:|:----:|:---------------:|:---------------:|:-----------------------:|:-----------------------:|:------:|
| `bermudan_put_1d_task540_closure` | `task-540.log` | 9000 | — | 6.0307 | 6.0328 | [6.0236, 6.0363] | **6.0334** | **PASS** |
| `bermudan_put_1d_task2258_recheck` | `task-2258.log` | 9000 | — | 6.0292 | 6.0329 | [6.0221, 6.0363] | **6.0334** | **PASS** |
| `bermudan_put_1d_seed1001_1795447607` | `bermudan_put_1d_seed1001_1795447607.csv` | 9000 | 1001 | 6.0292 | 6.0328 | [6.0222, 6.0363] | **6.0334** | **PASS** |

*Methodological note*: The true discrete 10-date Bermudan tree value is $6.0334$. All runs bracket this exact discrete value.

---

### Table 5: 5D Bermudan Basket Put Benchmark vs Longstaff-Schwartz (LSM)
$d=5, K=100, s_0=100, r=5\%, \delta=0\%, \sigma=20\%, \rho=0.0, T=3, N=9$. Source: `results/runs/basket_put_runs.csv`

| Method | Pricing Technique | Price | SE | 95% Confidence Interval | Relative Gap (%) |
|:-------|:------------------|:-----:|:--:|:-----------------------:|:----------------:|
| **European Put** | 4,096,000-path streaming MC | 1.3470 | — | [1.3470, 1.3470] | — |
| **Longstaff-Schwartz (LSM)** | Degree 2 polynomial regression | 2.4779 | 0.0035 | [2.4710, 2.4848] | — |
| **DOS Lower Bound $\hat{L}$** | 4,096,000 streaming paths | **2.4799** | 0.0017 | [2.4766, 2.4832] | — |
| **DOS Upper Bound $\hat{U}$** | $K_U=1024, J=16384$ nested dual | **2.4808** | 0.0009 | [2.4790, 2.4826] | — |
| **DOS Point Estimate** | $(\hat{L} + \hat{U}) / 2$ | **2.4804** | — | **[2.4766, 2.4826]** | **0.036%** |

*Strict Ordering Verified*:
$$\text{European Put } (1.3470) < \text{LSM } (2.4779) \le \hat{L}_{\text{DOS}} (2.4799) \le \hat{U}_{\text{DOS}} (2.4808)$$

---

### Table 6: Callable Multi-Asset Barrier Reverse Convertible (MBRC)
Issuer minimization problem (`sense=\"min\"`): Dual lower bound $\hat{L}_{\text{dual}}$ and policy upper bound $\hat{U}_{\text{policy}}$. Source: `results/runs/mbrc_runs.csv`

| $d$ | $\rho$ | Dual Lower $\hat{L}_{\text{dual}}$ | Policy Upper $\hat{U}_{\text{policy}}$ | Point Est | 95% Confidence Interval | Paper Table 3 CI | Rel Gap (%) | Non-Callable MC Fair Value ($K_L=4\text{M}$) |
|:---:|:------:|:----------------------------------:|:--------------------------------------:|:---------:|:-----------------------:|:----------------:|:-----------:|:-------------------------------------------:|
| 2 | 0.6 | 98.2347 | 98.2498 | 98.2422 | [98.213, 98.261] | [98.213, 98.263] | 0.015% | 100.3459 |
| 2 | 0.1 | 97.6201 | 97.6369 | 97.6285 | [97.596, 97.649] | [97.609, 97.646] | 0.017% | 99.2940 |
| 5 | 0.6 | 94.8432 | 94.9032 | 94.8732 | [94.814, 94.917] | [94.837, 94.894] | 0.063% | 96.0423 |
| 5 | 0.1 | 90.8009 | 90.8587 | 90.8298 | [90.768, 90.874] | [90.775, 90.828] | 0.064% | 91.2700 |
| 10 | 0.6 | 91.5603 | 91.6802 | 91.6203 | [91.517, 91.696] | [91.536, 91.645] | 0.131% | 92.3451 |
| 10 | 0.1 | 83.0779 | 83.1385 | 83.1082 | [83.045, 83.154] | [83.078, 83.153] | 0.073% | 83.2200 |

*Disclosure*: As detailed in the project analysis, the paper's non-callable fair value column ($106.285$) is not reproduced under the stated contract parameters (pure NumPy Monte Carlo gives $100.3251$ for $d=2, ho=0.6$ with $P(\text{breach})=21.26\%$). It is explicitly excluded from validated claims.

---

### Table 7: Finite-Difference Greeks via Common Random Numbers (CRN)
Bump-and-reprice finite differences across 262,144 paths ($h_{\text{rel}} = 0.01$). Source: `results/runs/greeks_runs.csv`, `results/greeks_crn.csv`, and `results/greeks_identity_verification.csv`

| Asset $i$ | $\Delta_i$ (CRN) | $\text{SE}_{\Delta}$ (CRN) | $\text{SE}_{\Delta}$ (Indep MC) | **Variance Reduction** | $\text{Vega}_i$ (CRN) | $\text{SE}_{\text{Vega}}$ (CRN) | $\text{SE}_{\text{Vega}}$ (Indep MC) | **Variance Reduction** |
|:---------:|:----------------:|:--------------------------:|:-------------------------------:|:----------------------:|:---------------------:|:-------------------------------:|:------------------------------------:|:----------------------:|
| Asset 0 | 0.2028 | 0.00318 | 0.02696 | **72.0x** | 38.2614 | 0.80586 | 13.50854 | **281.0x** |
| Asset 1 | 0.2059 | 0.00324 | 0.02701 | **69.7x** | 38.7156 | 0.84228 | 13.47099 | **255.8x** |
| Asset 2 | 0.2047 | 0.00327 | 0.02699 | **67.9x** | 37.9091 | 0.84393 | 13.49004 | **255.5x** |
| Asset 3 | 0.2013 | 0.00319 | 0.02698 | **71.6x** | 37.5183 | 0.84374 | 13.50598 | **256.2x** |
| Asset 4 | 0.2047 | 0.00323 | 0.02698 | **69.7x** | 37.6575 | 0.84753 | 13.44337 | **251.6x** |

**Portfolio Identity Check**:
- $\sum_{i=0}^4 \Delta_i = 1.0117 \pm 0.0072$
- Strike derivative identity $(V - K \partial V / \partial K) / S_0 = 1.0097 \pm 0.0009$, with difference 0.0020.

---

### Cheaper Upper Bound via Antithetic Variates
Paired differences $(\hat{U}_{\text{standard}} - \hat{U}_{\text{antithetic}})$ across 5 random seeds (Source: `results/antithetic_paired_differences_5seeds.csv`):

- At $J=256$: $+0.0713 \pm 0.0133$
- At $J=1024$: $+0.0054 \pm 0.0093$

---

## 4. Figures & Visualizations

All figures below are generated strictly from `results/runs/scaling_runs.csv` and manifest records:

1. `figures/scaling_gap_vs_d.png`: Duality gap vs dimension for symmetric and asymmetric options.
2. `figures/runtime_vs_d.png`: Wall-clock evaluation times (lower bound $t_L$ on $4.1\text{M}$ paths and upper bound $t_U$ on $1024 \times 16384$ paths) vs dimension.
3. `figures/basket_put_comparison.png`: European vs LSM vs DOS lower/upper bounds.
4. `figures/greeks_crn_variance_reduction.png`: CRN variance reduction across portfolio assets.

---

## 5. Phase 7 Reproducibility & Environment Setup

### Environment Installation (Pinned Versions & GPU)
Exact package versions used for all experiments are pinned in `requirements.txt` (including CUDA 12.4 PyTorch via `--extra-index-url https://download.pytorch.org/whl/cu124`):
```bash
pip install -r requirements.txt
```
- **GPU vs CPU Note**: `torch==2.6.0+cu124` requires a CUDA 12.4-compatible NVIDIA GPU. On CPU-only machines, install standard `torch==2.6.0` instead. Note that `dos/benchmarks/lsm.py` solves all OLS regressions in `float64` (`torch.linalg.lstsq`) so that CPU and CUDA `float32` simulations agree without conditioning loss.

### Restoring `data/raw/` from Backup & Verifying SHA256
Raw Yahoo Finance files are excluded from git (`data/raw/` is in `.gitignore`) and archived externally (`phase7_data_raw_backup.zip`). To restore and verify against `data/raw/download_manifest.json`:
1. Extract `phase7_data_raw_backup.zip` into `data/raw/`.
2. Verify file SHA256 checksums against `data/raw/download_manifest.json`:
   ```bash
   python -c "import json, hashlib; from pathlib import Path; man=json.load(open('data/raw/download_manifest.json')); [print(e['filename'], 'OK' if hashlib.sha256(Path(e['filepath']).read_bytes()).hexdigest()==e['sha256'] else 'MISMATCH') for e in man]"
   ```
- **Tests Skipped Without `data/raw/`**: Running `python -m unittest discover tests` on a fresh clone without restoring `data/raw/` skips 2 tests in `tests/test_phase7_backtest.py` (`test_no_window_b_data_leakage` and `test_window_b_partition_geometry`), while the remaining 47 tests and `scripts/verify_readme_numbers.py` run in full.
