# Deep Optimal Stopping for High-Dimensional Bermudan Options: Final Report

**Project**: Empirical & Numerical Evaluation of Deep Optimal Stopping (Becker, Cheridito, & Jentzen, *JMLR* 2019)  
**Scope**: Simulated Benchmarks (`v1.2-simulated`) and Real-Market Data Evaluation (`Phase 7`)  
**Verification**: Every empirical result below comes from a CSV in `results/`. 97 values are machine-checked by `scripts/verify_readme_numbers.py`; the rest are configuration constants, thresholds or derived ratios, listed in `results/FINAL_REPORT_unverified_tokens.csv`. A few Phase 5/6 manifests were reconstructed from run logs and are marked `reconstructed-from-log`.

---

## 1. The Problem

An **option** gives its holder the right, but not the obligation, to buy (**call**) or sell (**put**) an asset at a preset **strike price** ($K$). While a European option can only be exercised on its final expiration date, a **Bermudan option** can be exercised on any of $N$ preset dates (e.g., monthly), and an **American option** can be exercised at any time. Deciding *when* to exercise early is an **optimal stopping problem**: at each decision date, the holder must weigh the immediate cash payout against the expected future value of waiting.

In 1 dimension (a single stock), classic **binomial trees** solve this problem easily by working backward on a price grid. However, multi-asset options—such as a **Bermudan Max-Call** (which pays on the best performer among $d$ stocks) or a **Bermudan Basket Put** (which pays on the average of $d$ stocks)—suffer from the **curse of dimensionality**: a grid over $d = 5$ to $100$ stocks is computationally impossible.

---

## 2. The Method

**Deep Optimal Stopping (DOS)** replaces the impossible price grid with a sequence of small neural networks—one at each decision date $n = 1, \dots, N-1$. Working backward from maturity $N$ to date $1$:
1. At date $n$, the network takes the current stock prices and immediate payoff, and outputs a stopping probability $F_n \in (0, 1)$.
2. During training, a smooth ("soft") stopping rule lets gradients flow so the network maximizes expected discounted payoff on simulated price paths.
3. After training, the learned rule is converted to a crisp ("hard") `0` or `1` exercise decision and evaluated on **completely fresh** out-of-sample paths to produce two certified bounds:
   - **Primal Lower Bound ($\hat{L}$)**: $\hat{L}$ is an unbiased estimate of the value of the learned rule (evaluated on $K_L = 4,096,000$ independent paths), which is a lower bound on the true value.
   - **Dual Upper Bound ($\hat{U}$)**: The dual bound uses the learned hard stopping decisions and nested simulation ($K_U = 1,024$ outer paths with $J = 16,384$ nested continuation paths) to construct a martingale penalty, yielding an upper ceiling $\hat{U}$ above the true optimal price.
   - When $\hat{L}$ and $\hat{U}$ are close, the **relative duality gap** $(\hat{U} - \hat{L}) / ((\hat{L} + \hat{U})/2)$ certifies that the neural policy is near-optimal inside the assumed model.

---

## 3. Validation on Simulated Data (`v1.2-simulated`)

Before touching real market data, we reproduced the paper's simulated Black-Scholes benchmarks (9,000 steps per network, warm start across dates, linear 30% learning-rate decay, seed `1001`, `results/runs/scaling_runs.csv`):

- **Symmetric Bermudan Max-Call** ($d = 2$ to $100$ assets, vs Paper Table 1):
  - $d=5$: $\hat{L} = 26.1451$, $\hat{U} = 26.1491$ (gap `0.015%`; paper $L/U$ midpoint `26.159`, gap `0.023%`)
  - $d=10$: $\hat{L} = 38.3150$, $\hat{U} = 38.3737$ (gap `0.153%`; paper $L/U$ midpoint `38.337`, gap `0.083%` — **marginal miss**, exceeds $1.5\times$ paper gap)
  - $d=20$: $\hat{L} = 51.5727$, $\hat{U} = 51.8685$ (gap `0.572%`; paper $L/U$ midpoint `51.668`, gap `0.375%` — **marginal miss**, exceeds $1.5\times$ paper gap)
  - $d=50$: $\hat{L} = 69.5641$, $\hat{U} = 69.9397$ (gap `0.538%`; paper $L/U$ midpoint `69.736`, gap `0.440%`)
  - $d=100$: $\hat{L} = 83.3724$, $\hat{U} = 83.8571$ (gap `0.580%`; paper $L/U$ midpoint `83.584`, gap `0.487%`)
- **Asymmetric Bermudan Max-Call** ($d = 2$ to $100$ assets, vs Paper Table 2):
  - $d=2$: $\hat{L} = 19.8253$, $\hat{U} = 19.8028$ (gap `-0.114%`; printed paper point `19.808`, gap `0.056%` — **marginal bound inversion** within MC error)
  - $d=5$: $\hat{L} = 38.0031$, $\hat{U} = 38.0126$ (gap `0.025%`; printed paper point `37.985`, gap `0.050%`)
  - $d=100$: $\hat{L} = 302.1775$, $\hat{U} = 303.4661$ (gap `0.426%`; paper $L/U$ midpoint `302.765`, gap `0.446%`)
- **Seed-to-Seed Gaps ($d=10$, Seed 1001 vs Seed 2002)**: Symmetric $d=10$ gap `0.153%` (seed `1001`) vs `0.056%` (seed `2002`); Asymmetric $d=10$ gap `0.132%` (seed `1001`) vs `0.153%` (seed `2002` — **marginal miss**, `0.153%` vs `0.142%` limit).
- **Greeks Euler Identity** (`results/greeks_identity_verification.csv`): Using Common Random Numbers on $d=5$, the sum of asset deltas (`1.0117 +/- 0.00716`) matched the Euler homogeneity identity (`1.0097 +/- 0.00094`) within `0.00199` ($0.28\text{ SE}$).
- **Known Gaps in Simulated Benchmarks**:
  - Paper non-callable MBRC column (`106.285` at $d=2, \rho=0.6$) was not reproduced (`100.3459` in `results/runs/mbrc_runs.csv`, independently confirmed via NumPy).
  - MBRC runs used `3000` steps and 5D basket-put-vs-LSM used `3005` steps with cold start (rather than `9000` steps warm start).
  - Training-time variance: identical settings took about `390` s in one session and about `1,030` s in another, cause not established.
  - LSM regression (`dos/benchmarks/lsm.py`) must run in `float64`; CPU `float32` understated LSM by `1.5–2.9%`.

---

## 4. Phase 7: Real-Market Data Evaluation (Items 1–6)

> [!NOTE]
> **History Rewrite Provenance**: During final hygiene cleanup, `git filter-branch` purged raw Yahoo Finance CSVs from `v1.2-simulated..phase7` (leaving `v1-simulated`, `v1.1-simulated`, and `v1.2-simulated` untouched). Consequently, the `git_commit` hashes recorded at runtime inside `results/runs/phase7_*.csv` and the reproduction table below refer to the pre-filter commits; [results/runs/COMMIT_MAP.csv](results/runs/COMMIT_MAP.csv) maps every pre-filter hash to its corresponding rewritten commit.

The pre-registered criteria file (`results/phase7_criteria.md`) was committed (`a5b864a`) before any data download, and all later addenda are dated. To test DOS outside textbook inputs, we split daily equity data (`AAPL`, `MSFT`, `JPM`, `XOM`, `JNJ`) into two non-overlapping periods:
- **Window A (`2012-01-03` to `2018-12-31`)**: Used exclusively to estimate volatilities (`0.1481` to `0.2550`), Ledoit-Wolf shrunk correlations (`0.2362` to `0.4849`), average dividend yields (`0.0172` to `0.0322`), and the risk-free rate proxy (`^IRX`, `r = 0.00476`).
- **Window B (`2019-01-02` to `2026-11-23`, `1,985` trading days)**: Never used to train or estimate the policies; used to evaluate them and to build the stress-test scenarios (Item 4) and explanatory expectations (Item 3).

### Summary of Pre-Registered Criteria (`MET / NOT MET / TIE`)

| Phase 7 Item | Experiment / Test | Pre-Registered Criterion | Observed Result (from CSV) | Status |
|:---:|:---|:---|:---|:---|
| **Item 1** | Data & Parameter Audit | Clean series, split continuity, shrinkage corr | `0` NaNs across `3,745` rows; JNJ vol `0.1481` flagged `< 15%`; FRED timed out (`^IRX` fallback) | **COMPLETED** |
| **Item 2** | Max-Call Pricing (Window A) | Gap `< 0.5%`; $\hat{L} \ge V_{\text{LSM}} - 2\text{SE}$ | Max gap `0.229%`; $\hat{L}=19.6593 \ge 19.3563$ (Deg-2 LSM `19.3889`; Deg-3+max+payoff `19.6620`) | **MET** |
| **Item 2** | Basket-Put Pricing (Window A) | Gap `< 0.5%`; $\hat{L} \ge V_{\text{LSM}} - 2\text{SE}$ | Seeds 1001/2002 gap `0.107%`/`0.031%`; seed 3003 initial `-0.193%` (`INVERTED_BOUNDS_FLAG`; re-eval: 4 of 6 runs normal `0.048%–0.070%` and 2 of 6 inverted on same test seed) | **MET** *(seed 3003 flagged & re-eval)* |
| **Item 2** | Multi-Seed Stability (3 seeds) | $\text{std}(\hat{L}) / \text{mean}(\hat{L}) < 0.10\%$ | Max-Call `0.104%` (`0.0204`), Basket Put `0.123%` (`0.0083`) | **NOT MET** |
| **Item 3** | Max-Call Backtest ($K=7$ windows) | 95% bootstrap CI of $\text{DOS} - \text{Hold}$ excludes `0` | Seeds 1001/2002/3003: `-4.7292` `[-15.0872, +0.8997]`, `-3.9369` `[-12.7105, +0.8997]`, `-1.7306` `[-6.0914, +0.8997]` (`1W/5T/1L`) | **No statistically significant difference** |
| **Item 3** | Basket-Put Backtest ($K=7$ windows) | 95% bootstrap CI of $\text{DOS} - \text{Hold}$ excludes `0` | Hold = `0.0000` in all 7 windows; `0.0000`, CI `[0.0000, 0.0000]` (`0W/7T/0L`) | **No statistically significant difference** *(uninformative)* |
| **Item 3b** | Real-World Drift Policy *(Exploratory)* | Exploratory (no pass/fail criterion) | Max-Call RW means (1001/2002/3003): `58.1390`, `61.0639`, `57.6824` (Hold `61.0639`); Basket Put RW: `3.5062` across all 3 seeds (Hold `0.0000`, `3W/4T/0L`, structural) | **Exploratory (no pass/fail)** |
| **Item 4** | Max-Call Stress `(a)` Real Bootstrap | $\text{DOS mean} \ge \text{Hold mean}$ | `RN_seed1001`: `-4.9422` ($\pm 0.0540$); `RW_seed1001`: `-0.4370` ($\pm 0.0202$) | **NOT MET** |
| **Item 4** | Max-Call Stress `(a2)` Centered RN | $\text{DOS mean} \ge \text{Hold mean}$ | `RN_seed1001`: `-0.1031` ($\pm 0.0364$) [**NOT MET**]; `RW_seed1001`: `+0.0354` ($\pm 0.0178$) [**MET**] | **NOT MET (RN) / MET (RW)** |
| **Item 4** | Max-Call Stress `(b)` Heston SV | $\text{DOS mean} \ge \text{Hold mean}$ | `RN_seed1001`: `+0.0525` ($\pm 0.0094$) [**MET**]; `RW_seed1001`: `+0.0006` ($\pm 0.0009$) [**MET (within noise)**] | **MET** |
| **Item 4** | Basket-Put Stress `(a), (a2), (b)` | $\text{DOS mean} \ge \text{Hold mean}$ | `RN_seed1001`: `0.0000` in all 3 [**TIE (never exercises early)**]; `RW_seed1001`: `+1.2829` in `(a)` [**MET**], `-1.5623` in `(a2)` & `-1.3629` in `(b)` [**NOT MET**] | **TIE (RN) / Mixed (RW)** |
| **Item 5** | Listed AAPL Puts (Algorithm Error) | $|\text{DOS} - \text{BermTree}| / \text{BermTree} \le 0.5\%$ | Midpoint max error `0.0118%`; individual $\hat{L}$ / $\hat{U}$ errors max `0.061%` (`-0.061%` / `+0.060%` at $K=320$); `BermTree` inside 95% CI for all 7 | **MET** |
| **Item 5** | Listed AAPL Puts (Model Error) | Median absolute error $\le$ `median(Half-Spread)` | OOS 6 strikes: median absolute error `$1.3054` (`$1.31`, `2.09` IV pp) vs median half-spread `$0.3375` (`$0.34`) | **NOT MET** |

### Key Takeaways from Real-Data Testing
1. **Risk-Neutral Pricing vs Real-World Outcomes** (`item3_model_vs_realized_payoff.csv`): Risk-neutral pricing replaces stock growth with $r - \delta_i$, yielding an Item 2 Max-Call value of `19.6593` and Basket-Put value of `6.7848`. Under Window-B real-world equity drift, expected Max-Call hold payoff jumps to `50.4174` (`61.0639` realized) while Basket-Put drops to `0.7494` (`0.0000` realized).
2. **Algorithm Accuracy vs Model Error on Live AAPL Options** (`phase7_item5_aapl_puts.csv`): On the live `2026-11-25 12:27:03 EST` snapshot (`Spot = 351.76`, `^IRX = 4.153%`, $\sigma_{\text{ATM}} = 28.9902\%$), DOS matches the 24-date Bermudan binomial tree within **`0.0118%`** (midpoint) and **`0.061%`** (individual $\hat{L}/\hat{U}$ bounds) across all 7 qualifying strikes (`320–380`). It differs from the 2,400-step continuous-exercise American tree by **`0.075%–0.116%`** (`0.08%–0.12%`), which is the time-discretization effect of 24 exercise dates. All 7 strikes share the same RNG seed (`1001`), so they are not independent evidence. Against live market quotes, constant-volatility Black-Scholes misses by median absolute error `$1.3054` (model-error criterion **NOT MET**) because the market prices an implied volatility skew (`33.13%` at $K=320$ vs `26.34%` at $K=380$).
3. **Stress Tests & Martingale Verification** (`item4_martingale_tests.csv`, `item4_heston_xi_sanity.csv`): After fixing `(a2)` with exact empirical cumulant martingale centering, `(a2)`, exploratory `(a3)`, and Heston `(b)` all pass the 1,000,000-path 4-SE martingale test ($|z| \le 1.68$). In Heston with $\xi = 0.01$, 100,000 paths gave Hold = `19.3977` vs BS `19.5719` (`0.9%` / `2.9 SE`), and 400,000 paths gave Hold = `19.5003` ($\pm 0.0301$, still about `2.4 SE` below `19.5719`) and DOS = `19.5744` ($\pm 0.0284$). Rescaling `(a2)` down to Window-A volatility in `(a3)` flipped `RN_seed1001` Max-Call `DOS - Hold` from `-0.1031` to `+0.0990`, **consistent with** Window B's higher volatility (`item4_annualized_volatilities.csv`, e.g., XOM `0.3098` vs `0.1748`) driving the `(a2)` shortfall.

---

## 5. Limitations (`phase7_item6_limitations.md`)

1. **Constant Volatility**: Ignores time-varying volatility (XOM `0.1748` $\rightarrow$ `0.3098`) and strike skew (`33.13%` to `26.34%` on AAPL puts).
2. **Risk-Neutral vs Real-World Drift**: Risk-neutral policies assume near-zero drift and therefore exercise calls earlier than optimal in a bull market (`-4.9422` in `(a)`).
3. **Volatility Regime Shifts**: Window-B volatilities exceeded Window-A across all 5 stocks.
4. **Small Backtest Sample & Drift Noise**: Only `7` independent 1-year windows exist in Window B (`83` rolling windows overlap). Seven-year drift estimates carry `±0.0562` to `±0.0966` SE per year (e.g., XOM flipped from `-0.0332` in Window A to `+0.1031` in Window B).
5. **One-Day Option Snapshot**: Historical option chains are unavailable in `yfinance`, limiting Item 5 to a single snapshot without dynamic hedging P&L.
6. **Rate & Dividend Approximations**: `^IRX` replaced timed-out FRED series; dividends are modeled as continuous yields.
7. **Yahoo Data Quality**: Off-hours option queries returned zero bids, requiring live market-hours capture.
8. **In-Model Certification Only**: Tight duality gaps (`0.006%–0.229%`) certify optimality only inside the assumed model, not under real-world distribution shifts.

---

## 6. Reproduction Guide (`Table -> Script -> CSV -> Commit`)

| Report / Table | Runner Script | Output CSV(s) | Commit |
|:---|:---|:---|:---|
| Simulated Scaling | `dos/experiments/run_scaling.py` | `results/runs/scaling_runs.csv` | code frozen at `v1.2-simulated`, runs logged at `2c7940f` (dirty); `d=5` tag re-run matched |
| Greeks Identity | `scripts/compute_greeks_identity.py` | `results/greeks_identity_verification.csv` | `b461bc0` (`v1.2-simulated`) |
| Item 1 Data & Params | `dos/experiments/run_phase7_item1.py` | `results/phase7/window_a_parameters.csv`, `data_quality_summary.csv` | `fa75299` (`old: 94f8f0a`) |
| Item 2 Benchmarks | `dos/experiments/run_phase7_item2.py` | `results/phase7/phase7_item2_summary.csv`, `results/runs/phase7_item2_runs.csv` | `63b3cfb` (`old: e858dd1`) |
| Item 2 Seed 3003 Re-eval | `dos/experiments/reevaluate_basket_put_seed3003.py` | `results/phase7/basket_put_seed3003_reevaluation.csv` | `3d95f3f` (`old: 305e46b`) |
| Item 3 Backtest & Tables | `dos/experiments/run_phase7_item3.py`, `run_phase7_item3_tables.py` | `results/phase7/phase7_item3_summary.csv`, `item3_*.csv` | `8242aac` (`old: 59451f4`), `7d8f6e3` (`old: b933a94`) |
| Item 3b Exploratory | `dos/experiments/run_phase7_item3b.py`, `run_phase7_item3b_additions.py` | `results/phase7/phase7_item3b_all_seeds_summary.csv`, `window_a_vs_b_drifts.csv` | `5848fa1` (`old: 7a3dd68`), `7d8f6e3` (`old: b933a94`) |
| Item 4 Stress & Sanity | `dos/experiments/run_phase7_item4.py`, `run_phase7_heston_sanity.py` | `results/phase7/phase7_item4_summary.csv`, `item4_*.csv` | `04dfe0e` (`old: ee18d72`), `5c2278c` (`old: b083b59`) |
| Item 5 Listed AAPL Puts | `dos/experiments/run_phase7_item5.py` | `results/phase7/phase7_item5_aapl_puts.csv`, `phase7_item5_summary.csv` | `96740ae` (`old: e45ae57`; committed `54fed22` / `old: 11e89dd`) |
| Full Verification | `scripts/verify_readme_numbers.py` | Verifies README + Items 1–6 + `FINAL_REPORT.md` + adversarial check | `v2.1.3-final` |
