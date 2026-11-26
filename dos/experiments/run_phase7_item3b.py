"""Phase 7 Item 3b (Exploratory): Real-World Drift Policy Training and Window-B Backtest.

Exploratory experiment (no pass/fail criterion per addendum in results/phase7_criteria.md):
1. Computes Window-A (2012-2018) annualized log-drift per stock:
   mu_log_A = mean(diff(log(Close))) * 252.
   Documents estimation standard error (~ +/- 6 to 10 percentage points/year).
2. Trains a second DOS policy per product (Max-Call, Basket Put; 9000 steps, warm start,
   LR decay, seed 1001) on simulated paths with log-drift = mu_log_A (keeping Window-A
   volatilities, correlations, r = 0.00476, and dividends unchanged).
3. Evaluates the real-world-drift policy on the 7 non-overlapping Window-B paths against:
   - Hold-to-maturity
   - Risk-neutral DOS policy (Item 2/3, seed 1001)
   reporting window counts (wins/ties/losses) and 10,000-resample bootstrap 95% CIs.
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

from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.products.basket_put import BermudanBasketPut
from dos.train import train_stopping_policy, TrainedPolicy
from dos.networks import StoppingNetwork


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
    """Load TrainedPolicy container from saved checkpoint."""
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


def evaluate_policy_on_windows(
    prices_matrix: np.ndarray,
    dates_list: List[pd.Timestamp],
    start_indices: List[int],
    product,
    rn_policy: TrainedPolicy,
    rw_policy: TrainedPolicy,
    N: int = 12,
    step_days: int = 21,
) -> pd.DataFrame:
    """Evaluate hold, risk-neutral DOS, and real-world-drift DOS on non-overlapping windows."""
    records = []
    for w_idx, s_idx in enumerate(start_indices):
        start_date = dates_list[s_idx].strftime("%Y-%m-%d")
        end_date = dates_list[s_idx + N * step_days].strftime("%Y-%m-%d")
        s0 = prices_matrix[s_idx]
        s12 = prices_matrix[s_idx + N * step_days]
        stock_returns = (s12 - s0) / s0

        all_payoffs = []
        norm_prices = []
        for n in range(1, N + 1):
            sn = prices_matrix[s_idx + n * step_days]
            xn = 100.0 * (sn / s0)
            norm_prices.append(xn)
            xn_t = torch.tensor(xn, dtype=torch.float32).unsqueeze(0)
            all_payoffs.append(product.payoff(n, xn_t).item())

        payoff_hold = all_payoffs[-1]

        def run_policy(pol: TrainedPolicy) -> Tuple[float, int]:
            for n in range(1, N):
                xn_t = torch.tensor(norm_prices[n - 1], dtype=torch.float32).unsqueeze(0)
                yn = product.state(n, xn_t)
                with torch.no_grad():
                    if pol.hard_decision(n, yn).item() == 1.0:
                        return all_payoffs[n - 1], n
            return all_payoffs[-1], 12

        pay_rn, tau_rn = run_policy(rn_policy)
        pay_rw, tau_rw = run_policy(rw_policy)

        records.append({
            "window_id": f"window_{w_idx:02d}",
            "start_date": start_date,
            "end_date": end_date,
            "AAPL_ret": round(float(stock_returns[0]), 4),
            "MSFT_ret": round(float(stock_returns[1]), 4),
            "JPM_ret": round(float(stock_returns[2]), 4),
            "XOM_ret": round(float(stock_returns[3]), 4),
            "JNJ_ret": round(float(stock_returns[4]), 4),
            "payoff_hold": round(payoff_hold, 4),
            "payoff_rn_dos": round(pay_rn, 4),
            "tau_rn_dos": tau_rn,
            "payoff_rw_dos": round(pay_rw, 4),
            "tau_rw_dos": tau_rw,
        })
    return pd.DataFrame(records)


def bootstrap_comparison(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute mean(a - b), bootstrap SE, 95% percentile CI, and W/T/L counts."""
    rng = np.random.default_rng(seed)
    n = len(a)
    diff = a - b
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_diff = np.mean(diff[idx], axis=1)

    wins = int((diff > 1e-6).sum())
    ties = int((np.abs(diff) <= 1e-6).sum())
    losses = int((diff < -1e-6).sum())

    return {
        "mean_diff": float(np.mean(diff)),
        "se_diff": float(np.std(boot_diff)),
        "ci_low": float(np.percentile(boot_diff, 2.5)),
        "ci_high": float(np.percentile(boot_diff, 97.5)),
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def main():
    t_start_all = time.time()
    git_commit, git_dirty = get_git_info()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = PROJECT_ROOT / "data" / "raw"
    results_dir = PROJECT_ROOT / "results" / "phase7"
    models_dir = results_dir / "models"
    runs_dir = PROJECT_ROOT / "results" / "runs"
    models_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"PHASE 7 ITEM 3B (EXPLORATORY): REAL-WORLD DRIFT POLICY (Device: {device})")
    print(f"Git Commit: {git_commit} (dirty: {git_dirty})")
    print("=" * 80)

    # 1. Load Window A parameters & compute Window A annualized log-drifts
    tickers = ["AAPL", "MSFT", "JPM", "XOM", "JNJ"]
    df_params = pd.read_csv(results_dir / "window_a_parameters.csv")
    vols = df_params["annualized_volatility"].values
    divs = df_params["div_yield_window_a_avg"].values
    corr_mat = pd.read_csv(results_dir / "window_a_correlation_matrix.csv", index_col=0).values
    r_val = 0.00476

    win_a_log_drifts = []
    win_a_drift_ses = []
    dfs_b = {}
    for t in tickers:
        df_t = pd.read_csv(data_dir / f"{t}.csv", index_col=0, parse_dates=True)
        # Strictly <= 2018-12-31 for Window A drift estimation
        close_a = df_t.loc[df_t.index <= "2018-12-31", "Close"].values
        lr_a = np.diff(np.log(close_a))
        mu_a = float(np.mean(lr_a) * 252.0)
        se_a = float(np.std(lr_a, ddof=1) * np.sqrt(252.0) / np.sqrt(len(lr_a) / 252.0))
        win_a_log_drifts.append(mu_a)
        win_a_drift_ses.append(se_a)
        dfs_b[t] = df_t[df_t.index >= "2019-01-01"]

    print("Window-A Annualized Log-Drifts (mean daily log return * 252):")
    for t, mu, se in zip(tickers, win_a_log_drifts, win_a_drift_ses):
        print(f"  {t}: {mu:+.4f} (7-yr estimation SE ~ +/- {se:.4f})")

    # Window-B matrix
    dates_b = dfs_b["AAPL"].index
    prices_b = np.column_stack([dfs_b[t]["Close"].values for t in tickers])
    n_non_overlap = len(dates_b) // 252
    start_indices = [k * 252 for k in range(n_non_overlap)]

    # 2. Initialize Simulator with Window-A Real-World Log-Drift
    d = 5
    N_val = 12
    T_val = 1.0
    sim_rw = BlackScholesSimulator(
        d=d,
        s0=torch.full((d,), 100.0, device=device),
        r=r_val,
        delta=torch.tensor(divs, device=device, dtype=torch.float32),
        sigma=torch.tensor(vols, device=device, dtype=torch.float32),
        rho=torch.tensor(corr_mat, device=device, dtype=torch.float32),
        T=T_val,
        N=N_val,
        log_drift=torch.tensor(win_a_log_drifts, device=device, dtype=torch.float32),
        device=device,
    )

    train_cfg = {
        "training": {
            "steps_per_network": 9000,
            "batch_size": 8192,
            "lr": 0.001,
            "warm_start": True,
            "lr_decay": True,
        }
    }

    seed = 1001
    all_trades = []
    summary_rows = []
    runs_rows = []

    for case in ["max_call", "basket_put"]:
        print(f"\n" + "-" * 70)
        print(f"TRAINING EXPLORATORY REAL-WORLD DRIFT POLICY: {case.upper()} (Seed {seed})")
        print("-" * 70)

        prod_gpu = (
            BermudanMaxCall(d=d, K=100.0, r=r_val, T=T_val, N=N_val)
            if case == "max_call"
            else BermudanBasketPut(d=d, K=100.0, r=r_val, T=T_val, N=N_val, mode="average")
        )

        start_dt = datetime.now()
        run_id = f"phase7_item3b_{case}_rw_drift_seed{seed}_{int(time.time())}"
        g_train = torch.Generator(device=device.type).manual_seed(seed)

        t0_train = time.time()
        rw_policy = train_stopping_policy(sim_rw, prod_gpu, train_cfg, train_generator=g_train)
        t_train = time.time() - t0_train
        print(f"  Trained {case} real-world drift policy in {t_train:.2f} s")

        ckpt_save = models_dir / f"policy_rw_drift_{case}_seed{seed}.pt"
        torch.save({
            "case": case,
            "seed": seed,
            "d": d,
            "r": r_val,
            "divs": divs,
            "vols": vols,
            "corr_mat": corr_mat,
            "log_drift": np.array(win_a_log_drifts),
            "f0": rw_policy.f0,
            "state_dicts": {n: net.state_dict() for n, net in rw_policy.networks.items()},
        }, ckpt_save)

        # Evaluate on CPU on the 7 non-overlapping Window-B paths
        cpu_dev = torch.device("cpu")
        rn_policy = load_policy(models_dir / f"policy_{case}_seed{seed}.pt", cpu_dev)
        rw_policy_cpu = load_policy(ckpt_save, cpu_dev)

        df_trades = evaluate_policy_on_windows(
            prices_b, dates_b, start_indices, prod_gpu, rn_policy, rw_policy_cpu, N=N_val, step_days=21
        )
        df_trades["product"] = case
        all_trades.append(df_trades)

        pay_rw = df_trades["payoff_rw_dos"].values
        pay_rn = df_trades["payoff_rn_dos"].values
        pay_hold = df_trades["payoff_hold"].values

        comp_hold = bootstrap_comparison(pay_rw, pay_hold, n_boot=10000, seed=42)
        comp_rn = bootstrap_comparison(pay_rw, pay_rn, n_boot=10000, seed=42)

        end_dt = datetime.now()

        print(f"  [{case.upper()}] Mean Payoffs: RW-DOS={np.mean(pay_rw):.4f}, RN-DOS={np.mean(pay_rn):.4f}, Hold={np.mean(pay_hold):.4f}")
        print(f"    RW-DOS vs Hold:   {comp_hold['mean_diff']:+.4f}, 95% CI=[{comp_hold['ci_low']:.4f}, {comp_hold['ci_high']:.4f}], {comp_hold['wins']}W/{comp_hold['ties']}T/{comp_hold['losses']}L")
        print(f"    RW-DOS vs RN-DOS: {comp_rn['mean_diff']:+.4f}, 95% CI=[{comp_rn['ci_low']:.4f}, {comp_rn['ci_high']:.4f}], {comp_rn['wins']}W/{comp_rn['ties']}T/{comp_rn['losses']}L")

        summary_rows.append({
            "product": case,
            "seed": seed,
            "num_windows": len(df_trades),
            "mean_rw_dos": round(float(np.mean(pay_rw)), 4),
            "mean_rn_dos": round(float(np.mean(pay_rn)), 4),
            "mean_hold": round(float(np.mean(pay_hold)), 4),
            "diff_rw_vs_hold": round(comp_hold["mean_diff"], 4),
            "se_rw_vs_hold": round(comp_hold["se_diff"], 4),
            "ci_rw_vs_hold_low": round(comp_hold["ci_low"], 4),
            "ci_rw_vs_hold_high": round(comp_hold["ci_high"], 4),
            "wtl_rw_vs_hold": f"{comp_hold['wins']}W/{comp_hold['ties']}T/{comp_hold['losses']}L",
            "diff_rw_vs_rn": round(comp_rn["mean_diff"], 4),
            "se_rw_vs_rn": round(comp_rn["se_diff"], 4),
            "ci_rw_vs_rn_low": round(comp_rn["ci_low"], 4),
            "ci_rw_vs_rn_high": round(comp_rn["ci_high"], 4),
            "wtl_rw_vs_rn": f"{comp_rn['wins']}W/{comp_rn['ties']}T/{comp_rn['losses']}L",
            "criterion_status": "Exploratory (no pass/fail criterion)",
        })

        run_row = {
            "run_id": run_id,
            "git_commit": git_commit,
            "git_dirty": str(git_dirty),
            "start_time": start_dt.isoformat(),
            "end_time": end_dt.isoformat(),
            "case": case,
            "seed": seed,
            "steps": 9000,
            "warm_start": True,
            "lr_decay": "linear_30pct",
            "t_train": round(t_train, 2),
            "num_windows": len(df_trades),
            "mean_rw_dos": round(float(np.mean(pay_rw)), 4),
            "mean_rn_dos": round(float(np.mean(pay_rn)), 4),
            "mean_hold": round(float(np.mean(pay_hold)), 4),
            "diff_rw_vs_hold": round(comp_hold["mean_diff"], 4),
            "ci_rw_vs_hold_low": round(comp_hold["ci_low"], 4),
            "ci_rw_vs_hold_high": round(comp_hold["ci_high"], 4),
            "diff_rw_vs_rn": round(comp_rn["mean_diff"], 4),
            "ci_rw_vs_rn_low": round(comp_rn["ci_low"], 4),
            "ci_rw_vs_rn_high": round(comp_rn["ci_high"], 4),
            "provenance_type": "runner-written",
            "source_log_path": f"results/runs/{run_id}.csv",
            "notes": "Phase 7 Item 3b exploratory real-world Window-A drift policy",
        }
        runs_rows.append(run_row)
        pd.DataFrame([run_row]).to_csv(runs_dir / f"{run_id}.csv", index=False)

    # Save combined CSVs
    df_all_trades = pd.concat(all_trades, ignore_index=True)
    df_all_trades.to_csv(results_dir / "window_b_nonoverlapping_item3b_trades.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(results_dir / "phase7_item3b_summary.csv", index=False)

    runs_file = runs_dir / "phase7_item3b_runs.csv"
    df_runs = pd.DataFrame(runs_rows)
    if runs_file.exists():
        df_runs = pd.concat([pd.read_csv(runs_file), df_runs], ignore_index=True)
    df_runs.to_csv(runs_file, index=False)

    # Save Window-A drift table for report/verification
    df_drifts = pd.DataFrame({
        "ticker": tickers,
        "window_a_log_drift": [round(x, 4) for x in win_a_log_drifts],
        "window_a_drift_se": [round(x, 4) for x in win_a_drift_ses],
    })
    df_drifts.to_csv(results_dir / "window_a_log_drifts.csv", index=False)

    print(f"\nItem 3b completed in {time.time() - t_start_all:.2f} s.")


if __name__ == "__main__":
    main()
