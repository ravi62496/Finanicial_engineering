"""Runner for 1D Bermudan Put Benchmark.
Executes 1D Bermudan Put under paper settings and writes a runner-written row to results/runs/put_1d_runs.csv.
"""
import sys
import os
import time
import math
import subprocess
from datetime import datetime
from pathlib import Path
import pandas as pd
import torch

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dos.config.loader import resolve_device
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.american_put import BermudanPut1D
from dos.train import train_stopping_policy
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval
from dos.benchmarks.binomial_1d import price_bermudan_put_binomial


def get_git_info():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL).decode().strip()
        dirty = bool(status)
        return commit, dirty
    except Exception:
        return "", False


def run_1d_put_benchmark(seed: int = 1001, steps_per_net: int = 9000):
    start_dt = datetime.now()
    device = resolve_device("auto")
    print(f"===========================================================")
    print(f" 1D Bermudan Put Benchmark Runner (Device: {device})")
    print(f"===========================================================")

    git_commit, git_dirty = get_git_info()
    run_timestamp = int(time.time())
    run_id = f"bermudan_put_1d_seed{seed}_{run_timestamp}"

    # Parameters
    s0 = 100.0
    K = 100.0
    r = 0.05
    delta = 0.0
    sigma = 0.20
    T = 1.0
    N = 10
    K_L = 4096000
    K_U = 1024
    J = 16384

    tree_val = price_bermudan_put_binomial(s0=s0, K=K, r=r, delta=delta, sigma=sigma, T=T, N=N, M_total=5000)
    print(f"Exact discrete 10-date Binomial Tree reference: {tree_val:.4f}")

    sim = BlackScholesSimulator(d=1, s0=s0, r=r, delta=delta, sigma=sigma, rho=0.0, T=T, N=N, device=device)
    prod = BermudanPut1D(K=K, r=r, T=T, N=N)

    cfg = {
        "training": {
            "steps_per_network": steps_per_net,
            "batch_size": 8192,
            "lr": 0.001,
            "warm_start": True,
            "lr_decay": True,
            "hidden_dims": None,
        }
    }

    g_train = torch.Generator(device=device.type).manual_seed(seed)
    g_lower = torch.Generator(device=device.type).manual_seed(seed + 10000)
    g_upper = torch.Generator(device=device.type).manual_seed(seed + 20000)

    print(f"Training 9 stopping networks ({steps_per_net} steps each, warm start, LR decay)...")
    t0_train = time.time()
    policy = train_stopping_policy(sim, prod, cfg, train_generator=g_train)
    t_train = time.time() - t0_train
    print(f"Training completed in {t_train:.2f} s")

    print(f"Evaluating Lower Bound (K_L = {K_L:,})...")
    t0_l = time.time()
    res_l = compute_lower_bound(sim, prod, policy, k_l=K_L, batch_size=131072, generator=g_lower)
    t_l = time.time() - t0_l

    print(f"Evaluating Upper Bound (K_U = {K_U:,}, J = {J:,})...")
    t0_u = time.time()
    res_u = compute_upper_bound(sim, prod, policy, k_u=K_U, j=J, generator=g_upper)
    t_u = time.time() - t0_u

    ci_res = compute_confidence_interval(res_l, res_u, sense="max")
    end_dt = datetime.now()

    L = ci_res["lower_bound"]
    U = ci_res["upper_bound"]
    se_l = ci_res["se_lower"]
    se_u = ci_res["se_upper"]
    point = ci_res["point_estimate"]
    ci_low, ci_high = ci_res["ci_95"]
    rel_gap = ci_res["rel_gap"]

    print(f"\nResults for 1D Bermudan Put:")
    print(f"  Lower Bound L:  {L:.4f} (SE = {se_l:.4f}) in {t_l:.2f} s")
    print(f"  Upper Bound U:  {U:.4f} (SE = {se_u:.4f}) in {t_u:.2f} s")
    print(f"  Point Estimate: {point:.4f}")
    print(f"  95% CI:         [{ci_low:.4f}, {ci_high:.4f}]")
    print(f"  Tree Reference: {tree_val:.4f}")
    print(f"  Brackets Tree:  {ci_low <= tree_val <= ci_high}")
    print(f"  Relative Gap:   {rel_gap * 100:.3f}%")

    row_data = {
        "run_id": run_id,
        "git_commit": git_commit,
        "git_dirty": str(git_dirty),
        "start_time": start_dt.isoformat(),
        "end_time": end_dt.isoformat(),
        "case": "bermudan_put_1d",
        "d": 1,
        "seed": seed,
        "steps": steps_per_net,
        "warm_start": "True",
        "lr_decay": "linear_30pct",
        "K_L": K_L,
        "K_U": K_U,
        "J": J,
        "L": round(L, 4),
        "U": round(U, 4),
        "SE_L": round(se_l, 5),
        "SE_U": round(se_u, 5),
        "t_train": round(t_train, 2),
        "t_L": round(t_l, 2),
        "t_U": round(t_u, 2),
        "source_log": f"{run_id}.csv",
        "tree_ref": round(tree_val, 4),
        "ci_low": round(ci_low, 4),
        "ci_high": round(ci_high, 4),
        "notes": "1D discrete Bermudan Put runner-written execution from tag",
        "point": round(point, 4),
        "rel_gap": round(rel_gap, 5),
        "provenance_type": "runner-written",
        "source_log_path": f"results/runs/{run_id}.csv",
        "manifest_notes": "Live runner-written execution under tag v1.1-simulated",
    }

    runs_dir = Path("results/runs")
    runs_dir.mkdir(parents=True, exist_ok=True)
    
    # Save individual run file
    pd.DataFrame([row_data]).to_csv(runs_dir / f"{run_id}.csv", index=False)
    
    # Append to put_1d_runs.csv
    manifest_path = runs_dir / "put_1d_runs.csv"
    if manifest_path.exists():
        df_existing = pd.read_csv(manifest_path)
        df_new = pd.concat([df_existing, pd.DataFrame([row_data])], ignore_index=True)
    else:
        df_new = pd.DataFrame([row_data])
    df_new.to_csv(manifest_path, index=False)
    print(f"Saved run row to {manifest_path} and {runs_dir / f'{run_id}.csv'}")
    return row_data


if __name__ == "__main__":
    run_1d_put_benchmark()

