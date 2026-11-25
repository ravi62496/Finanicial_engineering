"""Phase 7 Item 4: Stress Tests (Return Bootstrap & Heston Stochastic Volatility).

Evaluates saved Risk-Neutral (seed 1001) and Real-World-Drift (seed 1001) DOS policies
against Hold-to-Maturity and Myopic on 100,000 simulated paths per scenario:
  (a)  Bootstrap of real returns: 12 random 21-day blocks of joint 5-stock Window-B log returns.
  (a2) Centered bootstrap: same 21-day blocks, subtracting Window-B mean log return and adding
       risk-neutral daily log-drift (r - delta_i - 0.5 * sigma_A_i^2)/252.
  (b)  Heston stochastic volatility: per-stock Heston with v0 = theta = sigma_A^2, kappa=2.0,
       xi=0.5, rho_sv=-0.7 under risk-neutral drift, simulated via full-truncation Euler
       on 252 daily steps (21 daily steps per exercise date) with correlated asset shocks.

Pre-registered criterion (results/phase7_criteria.md):
  DOS realized mean payoff >= Hold-to-Maturity mean payoff in (a), (a2), and (b).
"""
import sys
import math
import time
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dos.products.max_call import BermudanMaxCall
from dos.products.basket_put import BermudanBasketPut
from dos.train import TrainedPolicy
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


def simulate_block_bootstrap_paths(
    log_rets_b: torch.Tensor,
    n_paths: int,
    N: int = 12,
    block_len: int = 21,
    center_drift: torch.Tensor = None,
    seed: int = 4001,
) -> torch.Tensor:
    """Build (n_paths, N+1, d) paths from 12 random 21-day blocks of joint Window-B log returns."""
    device = log_rets_b.device
    d = log_rets_b.shape[1]
    n_days = log_rets_b.shape[0]
    max_start = n_days - block_len + 1

    if center_drift is not None:
        # Subtract Window-B daily mean log return and add target daily drift
        mean_b = log_rets_b.mean(dim=0, keepdim=True)
        lr_adj = log_rets_b - mean_b + center_drift.unsqueeze(0)
    else:
        lr_adj = log_rets_b

    # Precompute cumulative 21-day block log returns for every valid start index
    # block_sums shape: (max_start, d)
    cumsum = torch.cat([torch.zeros((1, d), device=device, dtype=lr_adj.dtype), torch.cumsum(lr_adj, dim=0)], dim=0)
    block_sums = cumsum[block_len:] - cumsum[:-block_len]  # (max_start, d)

    g = torch.Generator(device=device.type).manual_seed(seed)
    idx = torch.randint(0, max_start, (n_paths, N), generator=g, device=device)
    monthly_log_rets = block_sums[idx]  # (n_paths, N, d)

    cum_log_rets = torch.cumsum(monthly_log_rets, dim=1)
    paths = torch.empty((n_paths, N + 1, d), device=device, dtype=lr_adj.dtype)
    paths[:, 0, :] = 100.0
    paths[:, 1:, :] = 100.0 * torch.exp(cum_log_rets)
    return paths


def simulate_heston_paths(
    n_paths: int,
    r: float,
    delta: torch.Tensor,
    sigma_a: torch.Tensor,
    corr_mat: torch.Tensor,
    kappa: float = 2.0,
    xi: float = 0.5,
    rho_sv: float = -0.7,
    N: int = 12,
    steps_per_month: int = 21,
    seed: int = 4002,
) -> torch.Tensor:
    """Simulate 5D Heston stochastic volatility paths via full-truncation Euler on 252 daily steps.

    - v0 = theta = sigma_A^2
    - Asset Brownian shocks are correlated across the 5 stocks via Window-A Cholesky factor L_corr.
    - Volatility shocks per stock have correlation rho_sv = -0.7 with that stock's asset shock.
    """
    device = sigma_a.device
    dtype = sigma_a.dtype
    d = len(sigma_a)
    total_steps = N * steps_per_month  # 252
    dt = 1.0 / total_steps
    sqrt_dt = math.sqrt(dt)
    sqrt_one_minus_rho2 = math.sqrt(1.0 - rho_sv ** 2)

    L_corr = torch.linalg.cholesky(corr_mat)
    theta = sigma_a ** 2

    S = torch.full((n_paths, d), 100.0, device=device, dtype=dtype)
    v = theta.unsqueeze(0).repeat(n_paths, 1)

    paths = torch.empty((n_paths, N + 1, d), device=device, dtype=dtype)
    paths[:, 0, :] = 100.0

    g = torch.Generator(device=device.type).manual_seed(seed)

    for step in range(1, total_steps + 1):
        eps_s = torch.randn((n_paths, d), generator=g, device=device, dtype=dtype)
        eps_v = torch.randn((n_paths, d), generator=g, device=device, dtype=dtype)

        z_s = eps_s @ L_corr.T
        z_v = rho_sv * z_s + sqrt_one_minus_rho2 * eps_v

        v_pos = torch.clamp(v, min=0.0)
        sqrt_v_dt = torch.sqrt(v_pos) * sqrt_dt

        S = S * torch.exp((r - delta - 0.5 * v_pos) * dt + sqrt_v_dt * z_s)
        v = v + kappa * (theta - v_pos) * dt + xi * sqrt_v_dt * z_v

        if step % steps_per_month == 0:
            paths[:, step // steps_per_month, :] = S

    return paths


def evaluate_stress_scenario(
    paths: torch.Tensor,
    product,
    policy: TrainedPolicy,
    batch_size: int = 25000,
) -> Dict[str, float]:
    """Evaluate DOS, Hold-to-Maturity, and Myopic on pre-simulated paths."""
    n_paths, n_steps_plus1, _ = paths.shape
    N = n_steps_plus1 - 1
    device = paths.device

    dos_payoffs = torch.empty(n_paths, device=device, dtype=paths.dtype)
    hold_payoffs = torch.empty(n_paths, device=device, dtype=paths.dtype)
    myopic_payoffs = torch.empty(n_paths, device=device, dtype=paths.dtype)

    with torch.no_grad():
        for start in range(0, n_paths, batch_size):
            end = min(start + batch_size, n_paths)
            p_chunk = paths[start:end]
            m = end - start

            # Hold
            hold_chunk = product.payoff(N, p_chunk[:, N, :])
            hold_payoffs[start:end] = hold_chunk

            # DOS
            stopped_dos = torch.zeros(m, dtype=torch.bool, device=device)
            pay_dos = torch.zeros(m, dtype=paths.dtype, device=device)
            for n in range(1, N):
                y_n = product.state(n, p_chunk[:, n, :])
                dec = policy.hard_decision(n, y_n)
                mask = (dec == 1.0) & (~stopped_dos)
                if mask.any():
                    pay_dos[mask] = product.payoff(n, p_chunk[mask, n, :])
                    stopped_dos |= mask
                if stopped_dos.all():
                    break
            unstopped = ~stopped_dos
            if unstopped.any():
                pay_dos[unstopped] = hold_chunk[unstopped]
            dos_payoffs[start:end] = pay_dos

            # Myopic
            stopped_myo = torch.zeros(m, dtype=torch.bool, device=device)
            pay_myo = torch.zeros(m, dtype=paths.dtype, device=device)
            for n in range(1, N):
                imm = product.payoff(n, p_chunk[:, n, :])
                mask = (imm > 0.0) & (~stopped_myo)
                if mask.any():
                    pay_myo[mask] = imm[mask]
                    stopped_myo |= mask
                if stopped_myo.all():
                    break
            unstopped_m = ~stopped_myo
            if unstopped_m.any():
                pay_myo[unstopped_m] = hold_chunk[unstopped_m]
            myopic_payoffs[start:end] = pay_myo

    diff = dos_payoffs - hold_payoffs
    sqrt_n = math.sqrt(n_paths)
    return {
        "mean_dos": float(dos_payoffs.mean().item()),
        "se_dos": float(dos_payoffs.std(unbiased=True).item() / sqrt_n),
        "mean_hold": float(hold_payoffs.mean().item()),
        "se_hold": float(hold_payoffs.std(unbiased=True).item() / sqrt_n),
        "mean_myopic": float(myopic_payoffs.mean().item()),
        "se_myopic": float(myopic_payoffs.std(unbiased=True).item() / sqrt_n),
        "diff_dos_hold": float(diff.mean().item()),
        "paired_se_dos_hold": float(diff.std(unbiased=True).item() / sqrt_n),
    }


def main():
    t0_all = time.time()
    git_commit, git_dirty = get_git_info()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = PROJECT_ROOT / "data" / "raw"
    results_dir = PROJECT_ROOT / "results" / "phase7"
    models_dir = results_dir / "models"
    runs_dir = PROJECT_ROOT / "results" / "runs"

    print("=" * 80)
    print(f"PHASE 7 ITEM 4: STRESS TESTS (100,000 PATHS / SCENARIO, Device: {device})")
    print(f"Git Commit: {git_commit} (dirty: {git_dirty})")
    print("=" * 80)

    tickers = ["AAPL", "MSFT", "JPM", "XOM", "JNJ"]
    df_params = pd.read_csv(results_dir / "window_a_parameters.csv")
    vols = torch.tensor(df_params["annualized_volatility"].values, device=device, dtype=torch.float32)
    divs = torch.tensor(df_params["div_yield_window_a_avg"].values, device=device, dtype=torch.float32)
    corr_mat = torch.tensor(
        pd.read_csv(results_dir / "window_a_correlation_matrix.csv", index_col=0).values,
        device=device, dtype=torch.float32
    )
    r_val = 0.00476

    # Load Item 2 model values (L_hat for seed 1001)
    df_item2 = pd.read_csv(results_dir / "phase7_item2_summary.csv")
    l_hat_ref = {}
    for case in ["max_call", "basket_put"]:
        l_hat_ref[case] = float(df_item2[(df_item2["case"] == case) & (df_item2["seed"] == 1001)]["L"].iloc[0])

    # Load Window-B joint daily log returns
    b_closes = []
    for t in tickers:
        df_t = pd.read_csv(data_dir / f"{t}.csv", index_col=0, parse_dates=True)
        b_closes.append(df_t.loc[df_t.index >= "2019-01-01", "Close"].values)
    b_close_mat = np.column_stack(b_closes)
    log_rets_b_np = np.diff(np.log(b_close_mat), axis=0)
    log_rets_b = torch.tensor(log_rets_b_np, device=device, dtype=torch.float32)

    n_paths = 100000
    rn_daily_drift = (r_val - divs - 0.5 * (vols ** 2)) / 252.0

    # Generate paths for all 3 scenarios
    print("Simulating 100,000 paths for Scenario (a): Window-B Real Return Block Bootstrap...")
    paths_a = simulate_block_bootstrap_paths(log_rets_b, n_paths=n_paths, center_drift=None, seed=4001)

    print("Simulating 100,000 paths for Scenario (a2): Centered Block Bootstrap (RN drift)...")
    paths_a2 = simulate_block_bootstrap_paths(log_rets_b, n_paths=n_paths, center_drift=rn_daily_drift, seed=4002)

    print("Simulating 100,000 paths for Scenario (b): 5D Heston Stochastic Volatility (252 daily steps)...")
    paths_b = simulate_heston_paths(
        n_paths=n_paths, r=r_val, delta=divs, sigma_a=vols, corr_mat=corr_mat,
        kappa=2.0, xi=0.5, rho_sv=-0.7, N=12, steps_per_month=21, seed=4003
    )

    scenarios = [
        ("a_real_bootstrap", "Scenario (a): Real Return Bootstrap", paths_a),
        ("a2_centered_bootstrap", "Scenario (a2): Centered Bootstrap (RN Drift)", paths_a2),
        ("b_heston_sv", "Scenario (b): Heston Stochastic Volatility", paths_b),
    ]

    products = {
        "max_call": BermudanMaxCall(d=5, K=100.0, r=r_val, T=1.0, N=12),
        "basket_put": BermudanBasketPut(d=5, K=100.0, r=r_val, T=1.0, N=12, mode="average"),
    }

    summary_rows = []
    runs_rows = []

    for case, prod in products.items():
        rn_policy = load_policy(models_dir / f"policy_{case}_seed1001.pt", device)
        rw_policy = load_policy(models_dir / f"policy_rw_drift_{case}_seed1001.pt", device)

        for pol_type, pol in [("RN_seed1001", rn_policy), ("RW_seed1001", rw_policy)]:
            for scen_id, scen_label, paths in scenarios:
                start_dt = datetime.now()
                run_id = f"phase7_item4_{case}_{pol_type}_{scen_id}_{int(time.time())}"
                res = evaluate_stress_scenario(paths, prod, pol)
                end_dt = datetime.now()

                payoff_drop = res["mean_dos"] - l_hat_ref[case]
                criterion_met = res["mean_dos"] >= res["mean_hold"] - 1e-12
                status = "MET" if criterion_met else f"NOT MET ({res['diff_dos_hold']:+.4f})"

                print(f"  [{case.upper()} | {pol_type} | {scen_id}]: DOS={res['mean_dos']:.4f} (+/-{res['se_dos']:.4f}), Hold={res['mean_hold']:.4f} (+/-{res['se_hold']:.4f}), Myo={res['mean_myopic']:.4f}, DOS-Hold={res['diff_dos_hold']:+.4f} (+/-{res['paired_se_dos_hold']:.4f}), Drop vs L_hat={payoff_drop:+.4f} -> {status}")

                row = {
                    "run_id": run_id,
                    "git_commit": git_commit,
                    "git_dirty": str(git_dirty),
                    "start_time": start_dt.isoformat(),
                    "end_time": end_dt.isoformat(),
                    "product": case,
                    "policy": pol_type,
                    "scenario": scen_id,
                    "scenario_label": scen_label,
                    "n_paths": n_paths,
                    "item2_L_hat_1001": round(l_hat_ref[case], 4),
                    "mean_dos": round(res["mean_dos"], 4),
                    "se_dos": round(res["se_dos"], 4),
                    "mean_hold": round(res["mean_hold"], 4),
                    "se_hold": round(res["se_hold"], 4),
                    "mean_myopic": round(res["mean_myopic"], 4),
                    "se_myopic": round(res["se_myopic"], 4),
                    "diff_dos_hold": round(res["diff_dos_hold"], 4),
                    "paired_se_dos_hold": round(res["paired_se_dos_hold"], 4),
                    "payoff_drop_vs_model": round(payoff_drop, 4),
                    "criterion_met": criterion_met,
                    "criterion_status": status,
                    "provenance_type": "runner-written",
                    "source_log_path": f"results/runs/{run_id}.csv",
                }
                summary_rows.append(row)
                runs_rows.append(row)
                pd.DataFrame([row]).to_csv(runs_dir / f"{run_id}.csv", index=False)

    pd.DataFrame(summary_rows).to_csv(results_dir / "phase7_item4_summary.csv", index=False)
    runs_file = runs_dir / "phase7_item4_runs.csv"
    df_runs = pd.DataFrame(runs_rows)
    if runs_file.exists():
        df_runs = pd.concat([pd.read_csv(runs_file), df_runs], ignore_index=True)
    df_runs.to_csv(runs_file, index=False)

    print(f"\nItem 4 stress tests completed in {time.time() - t0_all:.2f} s.")


if __name__ == "__main__":
    main()
