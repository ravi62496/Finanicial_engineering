"""Phase 7 Item 4: Stress Tests (Return Bootstrap, Centered/Rescaled Bootstrap, & Heston SV).

Evaluates saved Risk-Neutral (seed 1001) and Real-World-Drift (seed 1001) DOS policies
against Hold-to-Maturity and Myopic on 100,000 simulated paths per scenario:
  (a)  Bootstrap of real returns: 12 random 21-day blocks of joint 5-stock Window-B log returns.
  (a2) Centered bootstrap: 21-day blocks with exact empirical cumulant martingale centering:
         block_adj_i = (r - delta_i)/12 - log(mean(exp(block_sums_i)))
       guaranteeing E[exp(-(r - delta_i)*T) * S_T^i] = 100 while preserving Window-B vol & fat tails.
  (a3) Rescaled centered bootstrap (exploratory): centered daily returns rescaled so 21-day block
       volatility matches Window-A sigma_A_i, plus exact empirical cumulant martingale centering.
  (b)  Heston stochastic volatility: per-stock Heston with v0 = theta = sigma_A^2, kappa=2.0,
       xi=0.5, rho_sv=-0.7 under risk-neutral drift (r - delta_i - v_t/2), simulated via
       full-truncation Euler on 252 daily steps with correlated asset shocks.

Also runs 1,000,000-path martingale verification tests for (a), (a2), (a3), and (b), and
records annualized volatilities for Window A, Window B, (a2), (a3), and (b).
"""
import sys
import math
import time
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple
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
    r: float,
    divs: torch.Tensor,
    N: int = 12,
    block_len: int = 21,
    center_rn: bool = False,
    rescale_vols: Optional[torch.Tensor] = None,
    seed: int = 4001,
) -> torch.Tensor:
    """Build (n_paths, N+1, d) paths from 12 random 21-day blocks of joint Window-B log returns.

    If rescale_vols is provided, centered daily returns are rescaled so 21-day block volatility
    matches rescale_vols (Window-A sigma_A).
    If center_rn is True, applies exact empirical cumulant martingale adjustment per block:
        block_adj_i = (r - delta_i) / N - log(mean(exp(block_sums_i)))
    so that E[exp(-(r - delta_i) * t_n) * S_{t_n}^i] = 100 exactly at all dates n.
    """
    device = log_rets_b.device
    d = log_rets_b.shape[1]
    lr64 = log_rets_b.double()

    if rescale_vols is not None:
        lr_c = lr64 - lr64.mean(dim=0, keepdim=True)
        cs_c = torch.cat([torch.zeros((1, d), device=device, dtype=torch.float64), torch.cumsum(lr_c, dim=0)], dim=0)
        bs_c = cs_c[block_len:] - cs_c[:-block_len]
        vol_b_block = bs_c.std(dim=0) * math.sqrt(float(N))
        lr64 = lr_c * (rescale_vols.double() / vol_b_block).unsqueeze(0)

    cumsum = torch.cat([torch.zeros((1, d), device=device, dtype=torch.float64), torch.cumsum(lr64, dim=0)], dim=0)
    block_sums = cumsum[block_len:] - cumsum[:-block_len]  # (max_start, d)

    if center_rn:
        log_e_exp = torch.log(torch.mean(torch.exp(block_sums), dim=0))
        block_adj = (r - divs.double()) / float(N) - log_e_exp
        block_sums = block_sums + block_adj.unsqueeze(0)

    adj_blocks = block_sums.float()
    max_start = adj_blocks.shape[0]

    g = torch.Generator(device=device.type).manual_seed(seed)
    idx = torch.randint(0, max_start, (n_paths, N), generator=g, device=device)
    monthly_log_rets = adj_blocks[idx]  # (n_paths, N, d)

    cum_log_rets = torch.cumsum(monthly_log_rets, dim=1)
    paths = torch.empty((n_paths, N + 1, d), device=device, dtype=torch.float32)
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
    seed: int = 4003,
) -> torch.Tensor:
    """Simulate 5D Heston stochastic volatility paths via full-truncation Euler on 252 daily steps.

    Log-drift per step: (r - delta_i - 0.5 * v_i^+) * dt
    Variance update:    v_{t+dt} = v_t + kappa*(theta_i - v_t^+)*dt + xi*sqrt(v_t^+ * dt)*Z_v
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


def run_martingale_and_vol_check(
    scen_id: str,
    paths: torch.Tensor,
    r: float,
    divs: torch.Tensor,
    tickers: list,
    git_commit: str,
    git_dirty: bool,
) -> Tuple[list, np.ndarray]:
    """Check E[exp(-(r - delta_i)*T) * S_T^i] = 100 within 4 SE and return annualized vols."""
    n_paths = paths.shape[0]
    S_T = paths[:, -1, :]
    disc_vec = torch.exp(-(r - divs) * 1.0)
    M_T = S_T * disc_vec.unsqueeze(0)
    mean_m = M_T.mean(dim=0).cpu().numpy()
    se_m = (M_T.std(dim=0, unbiased=True) / math.sqrt(n_paths)).cpu().numpy()
    z_scores = np.abs(mean_m - 100.0) / se_m
    ann_vols = torch.log(S_T / 100.0).std(dim=0, unbiased=True).cpu().numpy()

    rows = []
    for i, t in enumerate(tickers):
        rows.append({
            "git_commit": git_commit,
            "git_dirty": str(git_dirty),
            "scenario": scen_id,
            "ticker": t,
            "n_paths": n_paths,
            "expected_M_T": round(float(mean_m[i]), 4),
            "se_M_T": round(float(se_m[i]), 4),
            "z_score": round(float(z_scores[i]), 2),
            "pass_4se": bool(z_scores[i] < 4.0),
            "annualized_vol": round(float(ann_vols[i]), 4),
        })
    return rows, ann_vols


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

            hold_chunk = product.payoff(N, p_chunk[:, N, :])
            hold_payoffs[start:end] = hold_chunk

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
    print(f"PHASE 7 ITEM 4: MARTINGALE CHECKS (1M PATHS) & STRESS TESTS (100K PATHS) ({device})")
    print(f"Git Commit: {git_commit} (dirty: {git_dirty})")
    print("=" * 80)

    tickers = ["AAPL", "MSFT", "JPM", "XOM", "JNJ"]
    df_params = pd.read_csv(results_dir / "window_a_parameters.csv")
    vols_a = torch.tensor(df_params["annualized_volatility"].values, device=device, dtype=torch.float32)
    divs = torch.tensor(df_params["div_yield_window_a_avg"].values, device=device, dtype=torch.float32)
    corr_mat = torch.tensor(
        pd.read_csv(results_dir / "window_a_correlation_matrix.csv", index_col=0).values,
        device=device, dtype=torch.float32
    )
    r_val = 0.00476

    df_item2 = pd.read_csv(results_dir / "phase7_item2_summary.csv")
    l_hat_ref = {
        c: float(df_item2[(df_item2["case"] == c) & (df_item2["seed"] == 1001)]["L"].iloc[0])
        for c in ["max_call", "basket_put"]
    }

    b_closes = [
        pd.read_csv(data_dir / f"{t}.csv", index_col=0, parse_dates=True).loc["2019-01-01":, "Close"].values
        for t in tickers
    ]
    lr_b_np = np.diff(np.log(np.column_stack(b_closes)), axis=0)
    lr_b = torch.tensor(lr_b_np, device=device, dtype=torch.float32)
    vols_b_daily_ann = np.std(lr_b_np, axis=0, ddof=1) * math.sqrt(252.0)

    # 1. Run 1,000,000-path Martingale & Volatility tests
    n_mart = 1000000
    mart_rows = []
    vol_by_scen = {}

    for scen_id, fn_kwargs in [
        ("a_real_bootstrap", dict(kind="boot", center_rn=False, rescale_vols=None, seed=4001)),
        ("a2_centered_bootstrap", dict(kind="boot", center_rn=True, rescale_vols=None, seed=4002)),
        ("a3_rescaled_centered_bootstrap", dict(kind="boot", center_rn=True, rescale_vols=vols_a, seed=4004)),
        ("b_heston_sv", dict(kind="heston", seed=4003)),
    ]:
        if fn_kwargs["kind"] == "boot":
            p_m = simulate_block_bootstrap_paths(
                lr_b, n_paths=n_mart, r=r_val, divs=divs,
                center_rn=fn_kwargs["center_rn"], rescale_vols=fn_kwargs["rescale_vols"], seed=fn_kwargs["seed"]
            )
        else:
            p_m = simulate_heston_paths(
                n_paths=n_mart, r=r_val, delta=divs, sigma_a=vols_a, corr_mat=corr_mat, seed=fn_kwargs["seed"]
            )
        rows_m, ann_v = run_martingale_and_vol_check(scen_id, p_m, r_val, divs, tickers, git_commit, git_dirty)
        mart_rows.extend(rows_m)
        vol_by_scen[scen_id] = ann_v
        del p_m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    df_mart = pd.DataFrame(mart_rows)
    df_mart.to_csv(results_dir / "item4_martingale_tests.csv", index=False)
    print("\n1,000,000-Path Martingale Checks:")
    print(df_mart[["scenario", "ticker", "expected_M_T", "se_M_T", "z_score", "pass_4se", "annualized_vol"]].to_string(index=False))

    # Annualized volatility table
    vol_rows = []
    for i, t in enumerate(tickers):
        vol_rows.append({
            "git_commit": git_commit,
            "git_dirty": str(git_dirty),
            "ticker": t,
            "window_a_vol": round(float(vols_a[i].item()), 4),
            "window_b_vol": round(float(vols_b_daily_ann[i]), 4),
            "a2_centered_bootstrap_vol": round(float(vol_by_scen["a2_centered_bootstrap"][i]), 4),
            "a3_rescaled_bootstrap_vol": round(float(vol_by_scen["a3_rescaled_centered_bootstrap"][i]), 4),
            "b_heston_sv_vol": round(float(vol_by_scen["b_heston_sv"][i]), 4),
        })
    pd.DataFrame(vol_rows).to_csv(results_dir / "item4_annualized_volatilities.csv", index=False)

    # 2. Simulate 100,000 paths for Stress Tests (a), (a2), (a3), (b)
    n_paths = 100000
    paths_a = simulate_block_bootstrap_paths(lr_b, n_paths=n_paths, r=r_val, divs=divs, center_rn=False, seed=4001)
    paths_a2 = simulate_block_bootstrap_paths(lr_b, n_paths=n_paths, r=r_val, divs=divs, center_rn=True, seed=4002)
    paths_a3 = simulate_block_bootstrap_paths(lr_b, n_paths=n_paths, r=r_val, divs=divs, center_rn=True, rescale_vols=vols_a, seed=4004)
    paths_b = simulate_heston_paths(n_paths=n_paths, r=r_val, delta=divs, sigma_a=vols_a, corr_mat=corr_mat, seed=4003)

    scenarios = [
        ("a_real_bootstrap", "Scenario (a): Real Return Bootstrap", paths_a),
        ("a2_centered_bootstrap", "Scenario (a2): Centered Bootstrap (Exact RN)", paths_a2),
        ("a3_rescaled_centered_bootstrap", "Scenario (a3): Rescaled Vol-A Centered Bootstrap (Exploratory)", paths_a3),
        ("b_heston_sv", "Scenario (b): Heston Stochastic Volatility", paths_b),
    ]

    products = {
        "max_call": BermudanMaxCall(d=5, K=100.0, r=r_val, T=1.0, N=12),
        "basket_put": BermudanBasketPut(d=5, K=100.0, r=r_val, T=1.0, N=12, mode="average"),
    }

    summary_rows = []
    runs_rows = []

    print("\n100,000-Path Stress Test Evaluations:")
    for case, prod in products.items():
        rn_policy = load_policy(models_dir / f"policy_{case}_seed1001.pt", device)
        rw_policy = load_policy(models_dir / f"policy_rw_drift_{case}_seed1001.pt", device)

        for pol_type, pol in [("RN_seed1001", rn_policy), ("RW_seed1001", rw_policy)]:
            for scen_id, scen_label, paths in scenarios:
                start_dt = datetime.now()
                run_id = f"phase7_item4_{case}_{pol_type}_{scen_id}_{int(time.time())}"
                res = evaluate_stress_scenario(paths, prod, pol)
                end_dt = datetime.now()

                dos_minus_model = res["mean_dos"] - l_hat_ref[case]
                diff = res["diff_dos_hold"]

                if scen_id == "a3_rescaled_centered_bootstrap":
                    if abs(diff) < 1e-12:
                        status = "EXPLORATORY (TIE: policy never exercises early)"
                    else:
                        status = f"EXPLORATORY ({diff:+.4f})"
                    criterion_met = True
                else:
                    if abs(diff) < 1e-12:
                        status = "TIE (policy never exercises early)"
                        criterion_met = True
                    elif abs(diff) < res["paired_se_dos_hold"]:
                        status = "MET (within noise)"
                        criterion_met = True
                    elif diff > 0.0:
                        status = "MET"
                        criterion_met = True
                    else:
                        status = f"NOT MET ({diff:+.4f})"
                        criterion_met = False

                print(f"  [{case.upper()} | {pol_type} | {scen_id}]: DOS={res['mean_dos']:.4f}, Hold={res['mean_hold']:.4f}, DOS-Hold={diff:+.4f} (+/-{res['paired_se_dos_hold']:.4f}), DOS-L_hat={dos_minus_model:+.4f} -> {status}")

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
                    "diff_dos_hold": round(diff, 4),
                    "paired_se_dos_hold": round(res["paired_se_dos_hold"], 4),
                    "dos_minus_item2_L_hat": round(dos_minus_model, 4),
                    "criterion_met": criterion_met,
                    "criterion_status": status,
                    "provenance_type": "runner-written",
                    "source_log_path": f"results/runs/{run_id}.csv",
                }
                summary_rows.append(row)
                runs_rows.append(row)
                pd.DataFrame([row]).to_csv(runs_dir / f"{run_id}.csv", index=False)

    pd.DataFrame(summary_rows).to_csv(results_dir / "phase7_item4_summary.csv", index=False)
    pd.DataFrame(runs_rows).to_csv(runs_dir / "phase7_item4_runs.csv", index=False)
    print(f"\nItem 4 completed in {time.time() - t0_all:.2f} s.")


if __name__ == "__main__":
    main()
