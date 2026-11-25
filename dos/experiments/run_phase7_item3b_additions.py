"""Phase 7 Item 3b Additions: Train seeds 2002 & 3003 for RW-drift policies and evaluate
all 6 policies (RN and RW, 3 seeds each) on both non-overlapping (7) and rolling (83) windows.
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


def evaluate_all_policies(
    prices_matrix: np.ndarray,
    dates_list: List[pd.Timestamp],
    start_indices: List[int],
    product,
    rn_policies: Dict[int, TrainedPolicy],
    rw_policies: Dict[int, TrainedPolicy],
    N: int = 12,
    step_days: int = 21,
) -> pd.DataFrame:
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

        row = {
            "window_id": f"window_{w_idx:02d}",
            "start_date": start_date,
            "end_date": end_date,
            "AAPL_ret": round(float(stock_returns[0]), 4),
            "MSFT_ret": round(float(stock_returns[1]), 4),
            "JPM_ret": round(float(stock_returns[2]), 4),
            "XOM_ret": round(float(stock_returns[3]), 4),
            "JNJ_ret": round(float(stock_returns[4]), 4),
            "payoff_hold": round(payoff_hold, 4),
        }
        for s, pol in rn_policies.items():
            p, tau = run_policy(pol)
            row[f"payoff_rn_seed{s}"] = round(p, 4)
            row[f"tau_rn_seed{s}"] = tau
        for s, pol in rw_policies.items():
            p, tau = run_policy(pol)
            row[f"payoff_rw_seed{s}"] = round(p, 4)
            row[f"tau_rw_seed{s}"] = tau

        records.append(row)
    return pd.DataFrame(records)


def bootstrap_diff(
    a: np.ndarray,
    b: np.ndarray,
    is_rolling: bool,
    block_size: int = 12,
    n_boot: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(a)
    diff = a - b
    if not is_rolling:
        idx = rng.integers(0, n, size=(n_boot, n))
        boot_diff = np.mean(diff[idx], axis=1)
    else:
        n_blocks = int(np.ceil(n / block_size))
        max_start = n - block_size + 1
        boot_diff = np.zeros(n_boot)
        for k in range(n_boot):
            starts = rng.integers(0, max_start, size=n_blocks)
            idx = np.concatenate([np.arange(s, s + block_size) for s in starts])[:n]
            boot_diff[k] = np.mean(diff[idx])

    wins = int((diff > 1e-6).sum())
    ties = int((np.abs(diff) <= 1e-6).sum())
    losses = int((diff < -1e-6).sum())

    return {
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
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

    print("=" * 80)
    print(f"PHASE 7 ITEM 3B ADDITIONS: SEEDS 2002/3003 + 83 ROLLING WINDOWS (Device: {device})")
    print(f"Git Commit: {git_commit} (dirty: {git_dirty})")
    print("=" * 80)

    tickers = ["AAPL", "MSFT", "JPM", "XOM", "JNJ"]
    df_params = pd.read_csv(results_dir / "window_a_parameters.csv")
    vols = df_params["annualized_volatility"].values
    divs = df_params["div_yield_window_a_avg"].values
    corr_mat = pd.read_csv(results_dir / "window_a_correlation_matrix.csv", index_col=0).values
    r_val = 0.00476

    win_a_log_drifts = []
    win_a_drift_ses = []
    win_b_log_drifts = []
    win_b_mean_ann_ret = []
    dfs_b = {}

    for t in tickers:
        df_t = pd.read_csv(data_dir / f"{t}.csv", index_col=0, parse_dates=True)
        close_a = df_t.loc[df_t.index <= "2018-12-31", "Close"].values
        lr_a = np.diff(np.log(close_a))
        win_a_log_drifts.append(float(np.mean(lr_a) * 252.0))
        win_a_drift_ses.append(float(np.std(lr_a, ddof=1) * np.sqrt(252.0) / np.sqrt(len(lr_a) / 252.0)))

        close_b = df_t.loc[df_t.index >= "2019-01-01", "Close"].values
        lr_b = np.diff(np.log(close_b))
        win_b_log_drifts.append(float(np.mean(lr_b) * 252.0))
        # Mean simple 1-year return across 7 non-overlapping windows will be added below
        dfs_b[t] = df_t[df_t.index >= "2019-01-01"]

    dates_b = dfs_b["AAPL"].index
    prices_b = np.column_stack([dfs_b[t]["Close"].values for t in tickers])
    n_days = len(dates_b)

    non_overlap_starts = [k * 252 for k in range(n_days // 252)]
    rolling_starts = [k * 21 for k in range((n_days - 252) // 21 + 1)]

    # Compute mean Window-B 1-yr return over the 7 non-overlapping windows
    for idx_t, t in enumerate(tickers):
        rets_7 = [prices_b[s + 252, idx_t] / prices_b[s, idx_t] - 1.0 for s in non_overlap_starts]
        win_b_mean_ann_ret.append(float(np.mean(rets_7)))

    df_drifts = pd.DataFrame({
        "git_commit": git_commit,
        "git_dirty": str(git_dirty),
        "ticker": tickers,
        "window_a_log_drift": [round(x, 4) for x in win_a_log_drifts],
        "window_a_drift_se": [round(x, 4) for x in win_a_drift_ses],
        "window_b_log_drift": [round(x, 4) for x in win_b_log_drifts],
        "window_b_mean_1yr_return": [round(x, 4) for x in win_b_mean_ann_ret],
    })
    df_drifts.to_csv(results_dir / "window_a_vs_b_drifts.csv", index=False)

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

    all_seeds = [1001, 2002, 3003]
    new_seeds = [2002, 3003]
    runs_rows = []
    summary_rows = []
    non_overlap_trades_all = []
    rolling_trades_all = []

    for case in ["max_call", "basket_put"]:
        prod = (
            BermudanMaxCall(d=d, K=100.0, r=r_val, T=T_val, N=N_val)
            if case == "max_call"
            else BermudanBasketPut(d=d, K=100.0, r=r_val, T=T_val, N=N_val, mode="average")
        )

        # Train seeds 2002 and 3003 if not already trained
        for seed in new_seeds:
            ckpt_path = models_dir / f"policy_rw_drift_{case}_seed{seed}.pt"
            print(f"\n--> Training RW-drift {case.upper()} seed {seed}...")
            start_dt = datetime.now()
            run_id = f"phase7_item3b_{case}_rw_drift_seed{seed}_{int(time.time())}"
            g_train = torch.Generator(device=device.type).manual_seed(seed)

            t0 = time.time()
            rw_policy = train_stopping_policy(sim_rw, prod, train_cfg, train_generator=g_train)
            t_train = time.time() - t0
            end_dt = datetime.now()
            print(f"    Trained in {t_train:.2f} s")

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
            }, ckpt_path)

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
                "num_windows": 7,
                "provenance_type": "runner-written",
                "source_log_path": f"results/runs/{run_id}.csv",
                "notes": f"Phase 7 Item 3b exploratory RW-drift policy training seed {seed}",
            }
            runs_rows.append(run_row)
            pd.DataFrame([run_row]).to_csv(runs_dir / f"{run_id}.csv", index=False)

        # Evaluate all 6 policies on CPU
        cpu_dev = torch.device("cpu")
        rn_policies = {s: load_policy(models_dir / f"policy_{case}_seed{s}.pt", cpu_dev) for s in all_seeds}
        rw_policies = {s: load_policy(models_dir / f"policy_rw_drift_{case}_seed{s}.pt", cpu_dev) for s in all_seeds}

        df_no = evaluate_all_policies(prices_b, dates_b, non_overlap_starts, prod, rn_policies, rw_policies)
        df_no["product"] = case
        non_overlap_trades_all.append(df_no)

        df_ro = evaluate_all_policies(prices_b, dates_b, rolling_starts, prod, rn_policies, rw_policies)
        df_ro["product"] = case
        rolling_trades_all.append(df_ro)

        for w_type, df_w, is_roll in [("non_overlapping", df_no, False), ("rolling", df_ro, True)]:
            hold_vals = df_w["payoff_hold"].values
            for seed in all_seeds:
                rn_vals = df_w[f"payoff_rn_seed{seed}"].values
                rw_vals = df_w[f"payoff_rw_seed{seed}"].values

                c_rw_hold = bootstrap_diff(rw_vals, hold_vals, is_roll)
                c_rn_hold = bootstrap_diff(rn_vals, hold_vals, is_roll)
                c_rw_rn = bootstrap_diff(rw_vals, rn_vals, is_roll)

                summary_rows.append({
                    "git_commit": git_commit,
                    "git_dirty": str(git_dirty),
                    "product": case,
                    "window_type": w_type,
                    "seed": seed,
                    "num_windows": len(df_w),
                    "mean_hold": round(c_rw_hold["mean_b"], 4),
                    "mean_rn_dos": round(c_rn_hold["mean_a"], 4),
                    "mean_rw_dos": round(c_rw_hold["mean_a"], 4),
                    "diff_rn_vs_hold": round(c_rn_hold["mean_diff"], 4),
                    "ci_rn_vs_hold_low": round(c_rn_hold["ci_low"], 4),
                    "ci_rn_vs_hold_high": round(c_rn_hold["ci_high"], 4),
                    "wtl_rn_vs_hold": f"{c_rn_hold['wins']}W/{c_rn_hold['ties']}T/{c_rn_hold['losses']}L",
                    "diff_rw_vs_hold": round(c_rw_hold["mean_diff"], 4),
                    "ci_rw_vs_hold_low": round(c_rw_hold["ci_low"], 4),
                    "ci_rw_vs_hold_high": round(c_rw_hold["ci_high"], 4),
                    "wtl_rw_vs_hold": f"{c_rw_hold['wins']}W/{c_rw_hold['ties']}T/{c_rw_hold['losses']}L",
                    "diff_rw_vs_rn": round(c_rw_rn["mean_diff"], 4),
                    "ci_rw_vs_rn_low": round(c_rw_rn["ci_low"], 4),
                    "ci_rw_vs_rn_high": round(c_rw_rn["ci_high"], 4),
                    "wtl_rw_vs_rn": f"{c_rw_rn['wins']}W/{c_rw_rn['ties']}T/{c_rw_rn['losses']}L",
                })

    pd.concat(non_overlap_trades_all, ignore_index=True).to_csv(
        results_dir / "window_b_nonoverlapping_item3b_all_seeds.csv", index=False
    )
    pd.concat(rolling_trades_all, ignore_index=True).to_csv(
        results_dir / "window_b_rolling_item3b_all_seeds.csv", index=False
    )
    pd.DataFrame(summary_rows).to_csv(
        results_dir / "phase7_item3b_all_seeds_summary.csv", index=False
    )

    runs_file = runs_dir / "phase7_item3b_runs.csv"
    df_new_runs = pd.DataFrame(runs_rows)
    if runs_file.exists():
        df_new_runs = pd.concat([pd.read_csv(runs_file), df_new_runs], ignore_index=True)
    df_new_runs.to_csv(runs_file, index=False)

    print(f"\nItem 3b additions completed in {time.time() - t_start_all:.2f} s.")


if __name__ == "__main__":
    main()
