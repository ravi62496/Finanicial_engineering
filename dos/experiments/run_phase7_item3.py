"""Phase 7 Item 3: Real-Market Data Out-of-Sample Policy Backtest on Window B Paths.

Evaluates trained optimal stopping policies (headline seed 1001; robustness seeds 2002, 3003)
on historical stock price paths from Window B (2019-01-02 to 2026-11-23):
- Non-overlapping 252-trading-day windows (headline: 7 independent 1-year windows).
- Monthly rolling 252-trading-day windows (secondary: 83 overlapping 1-year windows).
- Strategies: DOS Policy, Hold-to-Maturity, Myopic (first positive payoff), and Hindsight Best.
- 10,000-resample bootstrap 95% confidence intervals for mean payoffs and differences.
- 12-month block bootstrap for rolling windows to account for overlapping data.
- Strict compliance with pre-registered criteria: if 95% CI includes 0, report
  "No statistically significant difference".
"""
import sys
import time
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dos.networks import StoppingNetwork
from dos.train import TrainedPolicy
from dos.products.max_call import BermudanMaxCall
from dos.products.basket_put import BermudanBasketPut


def get_git_info() -> Tuple[str, bool]:
    """Extract runtime git commit hash and dirty status."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, cwd=PROJECT_ROOT
        ).decode("ascii").strip()
    except Exception:
        commit = "unknown"
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, cwd=PROJECT_ROOT
        ).decode("ascii").strip()
        is_dirty = len(status) > 0
    except Exception:
        is_dirty = True
    return commit, is_dirty


def load_policy(ckpt_path: Path, device: torch.device) -> TrainedPolicy:
    """Load TrainedPolicy container from checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    d = ckpt["d"]
    networks = {}
    for n, sdict in ckpt["state_dicts"].items():
        net = StoppingNetwork(in_dim=d + 1, device=device)
        net.load_state_dict(sdict)
        net.eval()
        networks[int(n)] = net
    return TrainedPolicy(
        networks=networks,
        f0=ckpt["f0"],
        c0_hat=0.0,
        g0=0.0,
        loss_history={},
        gap_history={},
        training_time=0.0,
        sense="max",
    )


def run_window_simulation(
    prices_matrix: np.ndarray,
    dates_list: List[pd.Timestamp],
    start_indices: List[int],
    product,
    policies: Dict[int, TrainedPolicy],
    r_train: float,
    N: int = 12,
    step_days: int = 21,
) -> pd.DataFrame:
    """Simulate all strategies across specified window start indices."""
    records = []
    tickers = ["AAPL", "MSFT", "JPM", "XOM", "JNJ"]

    for w_idx, s_idx in enumerate(start_indices):
        start_date = dates_list[s_idx].strftime("%Y-%m-%d")
        end_date = dates_list[s_idx + N * step_days].strftime("%Y-%m-%d")

        # Initial prices S_0
        s0 = prices_matrix[s_idx]

        # Terminal prices S_12 for return computation
        s12 = prices_matrix[s_idx + N * step_days]
        stock_returns = (s12 - s0) / s0

        # Compute discounted payoffs at all 12 dates
        all_discounted_payoffs = []
        normalized_prices = []
        for n in range(1, N + 1):
            sn = prices_matrix[s_idx + n * step_days]
            xn = 100.0 * (sn / s0)
            normalized_prices.append(xn)
            xn_tensor = torch.tensor(xn, dtype=torch.float32).unsqueeze(0)
            pay_n = product.payoff(n, xn_tensor).item()
            all_discounted_payoffs.append(pay_n)

        # 1. Hold-to-maturity (forced exercise at date 12)
        payoff_hold = all_discounted_payoffs[-1]
        tau_hold = 12

        # 2. Myopic strategy: first date with immediate payoff > 0
        tau_myopic = 12
        payoff_myopic = all_discounted_payoffs[-1]
        for n in range(1, N + 1):
            if all_discounted_payoffs[n - 1] > 0.0:
                tau_myopic = n
                payoff_myopic = all_discounted_payoffs[n - 1]
                break

        # 3. Hindsight Best: maximum discounted payoff across all 12 dates
        payoff_hindsight = max(all_discounted_payoffs)
        tau_hindsight = int(np.argmax(all_discounted_payoffs) + 1)

        row = {
            "window_id": f"window_{w_idx:02d}",
            "start_idx": s_idx,
            "start_date": start_date,
            "end_date": end_date,
            "AAPL_ret": round(stock_returns[0], 4),
            "MSFT_ret": round(stock_returns[1], 4),
            "JPM_ret": round(stock_returns[2], 4),
            "XOM_ret": round(stock_returns[3], 4),
            "JNJ_ret": round(stock_returns[4], 4),
            "payoff_hold": round(payoff_hold, 4),
            "tau_hold": tau_hold,
            "payoff_myopic": round(payoff_myopic, 4),
            "tau_myopic": tau_myopic,
            "payoff_hindsight": round(payoff_hindsight, 4),
            "tau_hindsight": tau_hindsight,
        }

        # 4. DOS Policy for each seed
        for seed, policy in policies.items():
            stopped = False
            tau_dos = 12
            payoff_dos = all_discounted_payoffs[-1]

            for n in range(1, N):
                xn = normalized_prices[n - 1]
                xn_tensor = torch.tensor(xn, dtype=torch.float32).unsqueeze(0)
                yn = product.state(n, xn_tensor)
                with torch.no_grad():
                    dec = policy.hard_decision(n, yn).item()
                if dec == 1.0:
                    stopped = True
                    tau_dos = n
                    payoff_dos = all_discounted_payoffs[n - 1]
                    break

            row[f"payoff_dos_seed{seed}"] = round(payoff_dos, 4)
            row[f"tau_dos_seed{seed}"] = tau_dos

        records.append(row)

    return pd.DataFrame(records)


def compute_iid_bootstrap_ci(
    df: pd.DataFrame,
    col_dos: str,
    n_bootstraps: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute 10,000-resample percentile bootstrap 95% CIs for non-overlapping windows."""
    rng = np.random.default_rng(seed)
    n = len(df)

    dos = df[col_dos].values
    hold = df["payoff_hold"].values
    myopic = df["payoff_myopic"].values
    hindsight = df["payoff_hindsight"].values

    diff_hold = dos - hold
    diff_myopic = dos - myopic

    # Pre-generate bootstrap index matrix (n_bootstraps, n)
    indices = rng.integers(0, n, size=(n_bootstraps, n))

    boot_mean_dos = np.mean(dos[indices], axis=1)
    boot_mean_hold = np.mean(hold[indices], axis=1)
    boot_mean_myopic = np.mean(myopic[indices], axis=1)
    boot_mean_hindsight = np.mean(hindsight[indices], axis=1)
    boot_diff_hold = np.mean(diff_hold[indices], axis=1)
    boot_diff_myopic = np.mean(diff_myopic[indices], axis=1)

    return {
        "mean_dos": float(np.mean(dos)),
        "ci_dos_low": float(np.percentile(boot_mean_dos, 2.5)),
        "ci_dos_high": float(np.percentile(boot_mean_dos, 97.5)),
        "se_dos": float(np.std(boot_mean_dos)),
        "mean_hold": float(np.mean(hold)),
        "ci_hold_low": float(np.percentile(boot_mean_hold, 2.5)),
        "ci_hold_high": float(np.percentile(boot_mean_hold, 97.5)),
        "se_hold": float(np.std(boot_mean_hold)),
        "mean_myopic": float(np.mean(myopic)),
        "ci_myopic_low": float(np.percentile(boot_mean_myopic, 2.5)),
        "ci_myopic_high": float(np.percentile(boot_mean_myopic, 97.5)),
        "se_myopic": float(np.std(boot_mean_myopic)),
        "mean_hindsight": float(np.mean(hindsight)),
        "ci_hindsight_low": float(np.percentile(boot_mean_hindsight, 2.5)),
        "ci_hindsight_high": float(np.percentile(boot_mean_hindsight, 97.5)),
        "se_hindsight": float(np.std(boot_mean_hindsight)),
        "diff_hold": float(np.mean(diff_hold)),
        "ci_diff_hold_low": float(np.percentile(boot_diff_hold, 2.5)),
        "ci_diff_hold_high": float(np.percentile(boot_diff_hold, 97.5)),
        "se_diff_hold": float(np.std(boot_diff_hold)),
        "diff_myopic": float(np.mean(diff_myopic)),
        "ci_diff_myopic_low": float(np.percentile(boot_diff_myopic, 2.5)),
        "ci_diff_myopic_high": float(np.percentile(boot_diff_myopic, 97.5)),
        "se_diff_myopic": float(np.std(boot_diff_myopic)),
    }


def compute_block_bootstrap_ci(
    df: pd.DataFrame,
    col_dos: str,
    block_size: int = 12,
    n_bootstraps: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute 12-month moving block bootstrap 95% CIs for overlapping rolling windows."""
    rng = np.random.default_rng(seed)
    n = len(df)

    dos = df[col_dos].values
    hold = df["payoff_hold"].values
    myopic = df["payoff_myopic"].values
    hindsight = df["payoff_hindsight"].values

    diff_hold = dos - hold
    diff_myopic = dos - myopic

    # Number of blocks to cover n elements
    n_blocks = int(np.ceil(n / block_size))
    max_start = n - block_size + 1

    boot_diff_hold = np.zeros(n_bootstraps)
    boot_diff_myopic = np.zeros(n_bootstraps)
    boot_mean_dos = np.zeros(n_bootstraps)
    boot_mean_hold = np.zeros(n_bootstraps)
    boot_mean_myopic = np.zeros(n_bootstraps)
    boot_mean_hindsight = np.zeros(n_bootstraps)

    for b in range(n_bootstraps):
        starts = rng.integers(0, max_start, size=n_blocks)
        indices = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]

        boot_mean_dos[b] = np.mean(dos[indices])
        boot_mean_hold[b] = np.mean(hold[indices])
        boot_mean_myopic[b] = np.mean(myopic[indices])
        boot_mean_hindsight[b] = np.mean(hindsight[indices])
        boot_diff_hold[b] = np.mean(diff_hold[indices])
        boot_diff_myopic[b] = np.mean(diff_myopic[indices])

    return {
        "mean_dos": float(np.mean(dos)),
        "ci_dos_low": float(np.percentile(boot_mean_dos, 2.5)),
        "ci_dos_high": float(np.percentile(boot_mean_dos, 97.5)),
        "se_dos": float(np.std(boot_mean_dos)),
        "mean_hold": float(np.mean(hold)),
        "ci_hold_low": float(np.percentile(boot_mean_hold, 2.5)),
        "ci_hold_high": float(np.percentile(boot_mean_hold, 97.5)),
        "se_hold": float(np.std(boot_mean_hold)),
        "mean_myopic": float(np.mean(myopic)),
        "ci_myopic_low": float(np.percentile(boot_mean_myopic, 2.5)),
        "ci_myopic_high": float(np.percentile(boot_mean_myopic, 97.5)),
        "se_myopic": float(np.std(boot_mean_myopic)),
        "mean_hindsight": float(np.mean(hindsight)),
        "ci_hindsight_low": float(np.percentile(boot_mean_hindsight, 2.5)),
        "ci_hindsight_high": float(np.percentile(boot_mean_hindsight, 97.5)),
        "se_hindsight": float(np.std(boot_mean_hindsight)),
        "diff_hold": float(np.mean(diff_hold)),
        "ci_diff_hold_low": float(np.percentile(boot_diff_hold, 2.5)),
        "ci_diff_hold_high": float(np.percentile(boot_diff_hold, 97.5)),
        "se_diff_hold": float(np.std(boot_diff_hold)),
        "diff_myopic": float(np.mean(diff_myopic)),
        "ci_diff_myopic_low": float(np.percentile(boot_diff_myopic, 2.5)),
        "ci_diff_myopic_high": float(np.percentile(boot_diff_myopic, 97.5)),
        "se_diff_myopic": float(np.std(boot_diff_myopic)),
    }


def main():
    t_start_total = time.time()
    git_commit, git_dirty = get_git_info()
    device = torch.device("cpu")  # Eval on CPU is fast and deterministic

    models_dir = PROJECT_ROOT / "results" / "phase7" / "models"
    data_dir = PROJECT_ROOT / "data" / "raw"
    runs_dir = PROJECT_ROOT / "results" / "runs"
    phase7_dir = PROJECT_ROOT / "results" / "phase7"
    runs_dir.mkdir(parents=True, exist_ok=True)
    phase7_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PHASE 7 ITEM 3: REAL-MARKET DATA OUT-OF-SAMPLE POLICY BACKTEST")
    print(f"Git Commit: {git_commit} (dirty: {git_dirty})")
    print("=" * 80)

    # 1. Load Real Window-B Stock Price Data
    tickers = ["AAPL", "MSFT", "JPM", "XOM", "JNJ"]
    dfs = {}
    for t in tickers:
        p = data_dir / f"{t}.csv"
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}")
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        dfs[t] = df[df.index >= "2019-01-01"]

    dates = dfs["AAPL"].index
    n_days = len(dates)
    print(f"Window B: {n_days} trading days from {dates[0].date()} to {dates[-1].date()}")

    prices_matrix = np.column_stack([dfs[t]["Close"].values for t in tickers])

    # 2. Window Configurations
    window_len = 252
    step_days = 21
    N = 12
    r_train = 0.00476

    # Non-overlapping windows (headline)
    n_non_overlap = n_days // window_len
    non_overlap_starts = [k * window_len for k in range(n_non_overlap)]
    print(f"Non-overlapping windows: {n_non_overlap} full 1-year windows")

    # Rolling windows (secondary)
    max_rolling_start = n_days - window_len
    rolling_starts = [k * step_days for k in range(max_rolling_start // step_days + 1)]
    print(f"Monthly rolling windows: {len(rolling_starts)} overlapping 1-year windows")

    # 3. Products and Saved Policies
    products = {
        "max_call": BermudanMaxCall(d=5, K=100.0, r=r_train, T=1.0, N=N),
        "basket_put": BermudanBasketPut(d=5, K=100.0, r=r_train, T=1.0, N=N, mode="average"),
    }

    seeds = [1001, 2002, 3003]

    all_summary_rows = []
    all_runs_rows = []
    trade_files = {}

    for case, prod in products.items():
        print(f"\n" + "-" * 70)
        print(f"EVALUATING BACKTEST: {case.upper()}")
        print("-" * 70)

        # Load policies for all 3 seeds
        policies = {}
        for s in seeds:
            ckpt_path = models_dir / f"policy_{case}_seed{s}.pt"
            policies[s] = load_policy(ckpt_path, device)
            print(f"  Loaded saved policy for seed {s}: {ckpt_path.name}")

        # Simulate Non-overlapping windows
        df_non_overlap = run_window_simulation(
            prices_matrix, dates, non_overlap_starts, prod, policies, r_train, N=N, step_days=step_days
        )
        df_non_overlap["product"] = case
        df_non_overlap["window_type"] = "non_overlapping"
        trade_files[f"{case}_non_overlapping"] = df_non_overlap

        # Save product-specific non-overlapping trades
        df_non_overlap.to_csv(phase7_dir / f"window_b_nonoverlapping_{case}.csv", index=False)

        # Simulate Rolling windows
        df_rolling = run_window_simulation(
            prices_matrix, dates, rolling_starts, prod, policies, r_train, N=N, step_days=step_days
        )
        df_rolling["product"] = case
        df_rolling["window_type"] = "rolling"
        trade_files[f"{case}_rolling"] = df_rolling

        # Save product-specific rolling trades
        df_rolling.to_csv(phase7_dir / f"window_b_rolling_{case}.csv", index=False)

        # Bootstrap analysis for Headline (seed 1001) and Robustness (seeds 2002, 3003)
        for w_type, df_win, is_rolling in [
            ("non_overlapping", df_non_overlap, False),
            ("rolling", df_rolling, True),
        ]:
            for seed in seeds:
                start_dt = datetime.now()
                run_id = f"phase7_item3_{case}_{w_type}_seed{seed}_{int(time.time())}"
                col_dos = f"payoff_dos_seed{seed}"

                if not is_rolling:
                    stats = compute_iid_bootstrap_ci(df_win, col_dos, n_bootstraps=10000, seed=42)
                else:
                    stats = compute_block_bootstrap_ci(df_win, col_dos, block_size=12, n_bootstraps=10000, seed=42)

                end_dt = datetime.now()

                # Statistical Significance Criterion: strictly excludes 0
                sig_dos_hold = (stats["ci_diff_hold_low"] > 0) or (stats["ci_diff_hold_high"] < 0)
                sig_dos_myopic = (stats["ci_diff_myopic_low"] > 0) or (stats["ci_diff_myopic_high"] < 0)

                status_dos_hold = "Statistically Significant" if sig_dos_hold else "No statistically significant difference"
                status_dos_myopic = "Statistically Significant" if sig_dos_myopic else "No statistically significant difference"

                print(f"  [{case.upper()}] {w_type} (Seed {seed}):")
                print(f"    DOS Mean:      {stats['mean_dos']:.2f} (95% CI: [{stats['ci_dos_low']:.2f}, {stats['ci_dos_high']:.2f}])")
                print(f"    Hold Mean:     {stats['mean_hold']:.2f} (95% CI: [{stats['ci_hold_low']:.2f}, {stats['ci_hold_high']:.2f}])")
                print(f"    Myopic Mean:   {stats['mean_myopic']:.2f} (95% CI: [{stats['ci_myopic_low']:.2f}, {stats['ci_myopic_high']:.2f}])")
                print(f"    Hindsight Mean:{stats['mean_hindsight']:.2f} (95% CI: [{stats['ci_hindsight_low']:.2f}, {stats['ci_hindsight_high']:.2f}])")
                print(f"    DOS - Hold:    {stats['diff_hold']:.2f} (95% CI: [{stats['ci_diff_hold_low']:.2f}, {stats['ci_diff_hold_high']:.2f}]) -> {status_dos_hold}")
                print(f"    DOS - Myopic:  {stats['diff_myopic']:.2f} (95% CI: [{stats['ci_diff_myopic_low']:.2f}, {stats['ci_diff_myopic_high']:.2f}]) -> {status_dos_myopic}")

                row_summary = {
                    "product": case,
                    "window_type": w_type,
                    "seed": seed,
                    "num_windows": len(df_win),
                    "mean_dos": round(stats["mean_dos"], 4),
                    "se_dos": round(stats["se_dos"], 4),
                    "ci_dos_low": round(stats["ci_dos_low"], 4),
                    "ci_dos_high": round(stats["ci_dos_high"], 4),
                    "mean_hold": round(stats["mean_hold"], 4),
                    "se_hold": round(stats["se_hold"], 4),
                    "ci_hold_low": round(stats["ci_hold_low"], 4),
                    "ci_hold_high": round(stats["ci_hold_high"], 4),
                    "mean_myopic": round(stats["mean_myopic"], 4),
                    "se_myopic": round(stats["se_myopic"], 4),
                    "ci_myopic_low": round(stats["ci_myopic_low"], 4),
                    "ci_myopic_high": round(stats["ci_myopic_high"], 4),
                    "mean_hindsight": round(stats["mean_hindsight"], 4),
                    "se_hindsight": round(stats["se_hindsight"], 4),
                    "ci_hindsight_low": round(stats["ci_hindsight_low"], 4),
                    "ci_hindsight_high": round(stats["ci_hindsight_high"], 4),
                    "diff_dos_hold": round(stats["diff_hold"], 4),
                    "se_diff_hold": round(stats["se_diff_hold"], 4),
                    "ci_diff_hold_low": round(stats["ci_diff_hold_low"], 4),
                    "ci_diff_hold_high": round(stats["ci_diff_hold_high"], 4),
                    "status_dos_hold": status_dos_hold,
                    "diff_dos_myopic": round(stats["diff_myopic"], 4),
                    "se_diff_myopic": round(stats["se_diff_myopic"], 4),
                    "ci_diff_myopic_low": round(stats["ci_diff_myopic_low"], 4),
                    "ci_diff_myopic_high": round(stats["ci_diff_myopic_high"], 4),
                    "status_dos_myopic": status_dos_myopic,
                }
                all_summary_rows.append(row_summary)

                row_run = {
                    "run_id": run_id,
                    "git_commit": git_commit,
                    "git_dirty": str(git_dirty),
                    "start_time": start_dt.isoformat(),
                    "end_time": end_dt.isoformat(),
                    "case": case,
                    "window_type": w_type,
                    "seed": seed,
                    "num_windows": len(df_win),
                    "n_bootstraps": 10000,
                    "bootstrap_method": "block_12m" if is_rolling else "iid_window",
                    "mean_dos": round(stats["mean_dos"], 4),
                    "mean_hold": round(stats["mean_hold"], 4),
                    "mean_myopic": round(stats["mean_myopic"], 4),
                    "mean_hindsight": round(stats["mean_hindsight"], 4),
                    "diff_dos_hold": round(stats["diff_hold"], 4),
                    "ci_diff_hold_low": round(stats["ci_diff_hold_low"], 4),
                    "ci_diff_hold_high": round(stats["ci_diff_hold_high"], 4),
                    "diff_dos_myopic": round(stats["diff_myopic"], 4),
                    "ci_diff_myopic_low": round(stats["ci_diff_myopic_low"], 4),
                    "ci_diff_myopic_high": round(stats["ci_diff_myopic_high"], 4),
                    "sig_dos_hold": sig_dos_hold,
                    "sig_dos_myopic": sig_dos_myopic,
                    "provenance_type": "runner-written",
                    "source_log_path": f"results/runs/{run_id}.csv",
                    "notes": f"Phase 7 Item 3 out-of-sample backtest for {case} ({w_type}, seed {seed})",
                }
                all_runs_rows.append(row_run)

                # Write individual run CSV
                pd.DataFrame([row_run]).to_csv(runs_dir / f"{run_id}.csv", index=False)

    # 4. Save Combined Trades CSVs
    combined_non_overlap = pd.concat([trade_files["max_call_non_overlapping"], trade_files["basket_put_non_overlapping"]], ignore_index=True)
    combined_non_overlap.to_csv(phase7_dir / "window_b_nonoverlapping_trades.csv", index=False)

    combined_rolling = pd.concat([trade_files["max_call_rolling"], trade_files["basket_put_rolling"]], ignore_index=True)
    combined_rolling.to_csv(phase7_dir / "window_b_rolling_trades.csv", index=False)

    # 5. Save Summary CSV
    df_summary = pd.DataFrame(all_summary_rows)
    df_summary.to_csv(phase7_dir / "phase7_item3_summary.csv", index=False)

    # 6. Append to phase7_item3_runs.csv
    df_runs = pd.DataFrame(all_runs_rows)
    runs_file = runs_dir / "phase7_item3_runs.csv"
    if runs_file.exists():
        df_existing = pd.read_csv(runs_file)
        df_combined = pd.concat([df_existing, df_runs], ignore_index=True)
        df_combined.to_csv(runs_file, index=False)
    else:
        df_runs.to_csv(runs_file, index=False)

    print("\n" + "=" * 80)
    print("BACKTEST SIMULATION COMPLETED SUCCESSFULLY")
    print(f"Summary written to: {phase7_dir / 'phase7_item3_summary.csv'}")
    print(f"Runs written to:    {runs_file}")
    print(f"Total time elapsed: {time.time() - t_start_total:.2f} s")
    print("=" * 80)


if __name__ == "__main__":
    main()
