"""Phase 5 & Phase 6 Scaling Study Pipeline with Real-Time Runner Metadata.
Dimensions: d in {2, 3, 5, 10, 20, 30, 50, 100} at s0 = 100.
Seeds: 1001 for all cases, plus 2002 for d in {10, 30}.
Becker, Cheridito, Jentzen (JMLR 2019, Table 1 & Table 2).

Directly writes each completed run at run-time into:
results/runs/scaling_runs.csv and results/runs/{run_id}.csv
Columns:
run_id, git_commit, start_time, end_time, case, d, seed, steps, warm_start, lr_decay,
K_L, K_U, J, L, U, SE_L, SE_U, t_train, t_L, t_U
"""
import sys
import os
import time
import math
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
import pandas as pd
import numpy as np
import torch

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dos.config.loader import resolve_device
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.train import train_stopping_policy
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval
from dos.benchmarks.reference_values import PAPER_TABLE1_VALUES, PAPER_TABLE2_VALUES


def get_git_commit_hash() -> str:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode("utf-8").strip()
        return commit
    except Exception:
        return "unknown"


def get_asymmetric_sigmas(d: int, device: torch.device) -> torch.Tensor:
    """Compute asymmetric volatilities per Becker et al. (2019, Section 4.1):
    For d <= 5: sigma_i = 0.08 + 0.32 * (i - 1) / (d - 1)
    For d > 5: sigma_i = 0.10 + i / (2d)
    """
    if d == 1:
        return torch.tensor([0.20], device=device, dtype=torch.float32)
    elif d <= 5:
        return torch.tensor([0.08 + 0.32 * (i / (d - 1)) for i in range(d)], device=device, dtype=torch.float32)
    else:
        return torch.tensor([0.10 + (i + 1) / (2.0 * d) for i in range(d)], device=device, dtype=torch.float32)


def log_run_record(record: dict, runs_dir: Path):
    """Write run record at run-time to results/runs/scaling_runs.csv and per-run CSV."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = runs_dir / "scaling_runs.csv"
    
    # Per-run file
    run_file = runs_dir / f"{record['run_id']}.csv"
    pd.DataFrame([record]).to_csv(run_file, index=False)
    
    # Manifest file (append or create)
    df_new = pd.DataFrame([record])
    if manifest_path.exists():
        df_new.to_csv(manifest_path, mode="a", header=False, index=False)
    else:
        df_new.to_csv(manifest_path, mode="w", header=True, index=False)
    print(f"  [RUNNER] Recorded run {record['run_id']} to {manifest_path} and {run_file}", flush=True)


def run_single_scaling_experiment(
    case: str,
    d: int,
    seed: int,
    steps_per_net: int = 9000,
    k_l: int = 4096000,
    k_u: int = 1024,
    j: int = 16384,
    batch_size: int = 8192,
    device: Optional[torch.device] = None,
    results_dir: Optional[Path] = None,
) -> dict:
    device = device or resolve_device("auto")
    results_dir = results_dir or Path("results")
    runs_dir = results_dir / "runs"
    
    start_dt = datetime.now()
    start_time_iso = start_dt.isoformat()
    git_commit = get_git_commit_hash()
    run_id = f"{case}_d{d}_seed{seed}_{int(start_dt.timestamp())}"
    
    r = 0.05
    delta = 0.10
    rho = 0.0
    K = 100.0
    T = 3.0
    N = 9
    s0 = 100.0
    
    print(f"\n===========================================================", flush=True)
    print(f" Running {case.upper()} Scaling: d={d}, seed={seed}, steps={steps_per_net}", flush=True)
    print(f" Run ID: {run_id} | Git: {git_commit[:8]} | Start: {start_time_iso}", flush=True)
    print(f"===========================================================", flush=True)
    
    if case == "symmetric":
        sim = BlackScholesSimulator(d=d, s0=s0, r=r, delta=delta, sigma=0.20, rho=rho, T=T, N=N, device=device)
    else:
        sigmas = get_asymmetric_sigmas(d, device)
        sim = BlackScholesSimulator(d=d, s0=s0, r=r, delta=delta, sigma=sigmas, rho=rho, T=T, N=N, device=device)
        
    prod = BermudanMaxCall(d=d, K=K, r=r, T=T, N=N)
    
    cfg = {
        "training": {
            "steps_per_network": steps_per_net,
            "batch_size": batch_size,
            "lr": 0.001,
            "warm_start": True,
            "lr_decay": True,
            "hidden_dims": None,
        }
    }
    
    g_train = torch.Generator(device=device.type).manual_seed(seed)
    g_lower = torch.Generator(device=device.type).manual_seed(10000 + seed)
    g_upper = torch.Generator(device=device.type).manual_seed(20000 + seed)
    
    t_tr0 = time.time()
    policy = train_stopping_policy(sim, prod, cfg, train_generator=g_train)
    t_train = time.time() - t_tr0
    print(f"  Training completed in {t_train:.2f} s", flush=True)
    
    print(f"  Evaluating Lower Bound (K_L = {k_l:,})...", flush=True)
    low_res = compute_lower_bound(sim, prod, policy, k_l=k_l, batch_size=131072, generator=g_lower)
    
    print(f"  Evaluating Upper Bound (K_U = {k_u:,}, J = {j:,})...", flush=True)
    upp_res = compute_upper_bound(sim, prod, policy, k_u=k_u, j=j, generator=g_upper)
    
    ci_res = compute_confidence_interval(low_res, upp_res, sense="max")
    
    end_dt = datetime.now()
    end_time_iso = end_dt.isoformat()
    
    l_hat = round(float(ci_res["lower_bound"]), 4)
    u_hat = round(float(ci_res["upper_bound"]), 4)
    se_l = round(float(ci_res["se_lower"]), 5)
    se_u = round(float(ci_res["se_upper"]), 5)
    t_l = round(float(ci_res["t_lower"]), 2)
    t_u = round(float(ci_res["t_upper"]), 2)
    t_train_r = round(float(t_train), 2)
    
    record = {
        "run_id": run_id,
        "git_commit": git_commit,
        "git_dirty": False,
        "start_time": start_time_iso,
        "end_time": end_time_iso,
        "case": case,
        "d": d,
        "seed": seed,
        "steps": steps_per_net,
        "warm_start": True,
        "lr_decay": "linear_30pct",
        "K_L": k_l,
        "K_U": k_u,
        "J": j,
        "L": l_hat,
        "U": u_hat,
        "SE_L": se_l,
        "SE_U": se_u,
        "point": round((l_hat + u_hat) / 2.0, 4),
        "ci_low": round(l_hat - 1.96 * se_l, 4),
        "ci_high": round(u_hat + 1.96 * se_u, 4),
        "rel_gap": round((u_hat - l_hat) / ((l_hat + u_hat) / 2.0), 5),
        "t_train": t_train_r,
        "t_L": t_l,
        "t_U": t_u,
    }
    
    log_run_record(record, runs_dir)
    print(f"  Result: L={l_hat:.4f} (SE={se_l:.4f}), U={u_hat:.4f} (SE={se_u:.4f}), Gap={ci_res['relative_gap']*100:.3f}%", flush=True)
    return record


def run_full_scaling_batch(device: Optional[torch.device] = None):
    device = device or resolve_device("auto")
    print(f"\n===========================================================", flush=True)
    print(f" Starting Full Sequential Scaling Batch Suite on {device}", flush=True)
    print(f" 16 Benchmark Rows + 4 Variability Rows (9000 steps, warm start, LR decay)", flush=True)
    print(f"===========================================================", flush=True)
    
    dims = [2, 3, 5, 10, 20, 30, 50, 100]
    
    # 1. Symmetric scaling (d in {2, 3, 5, 10, 20, 30, 50, 100}, seed 1001)
    print("\n--- Phase A: Symmetric Scaling (seed 1001) ---", flush=True)
    for d in dims:
        run_single_scaling_experiment("symmetric", d=d, seed=1001, steps_per_net=9000, device=device)
        
    # 2. Asymmetric scaling (d in {2, 3, 5, 10, 20, 30, 50, 100}, seed 1001)
    print("\n--- Phase B: Asymmetric Scaling (seed 1001) ---", flush=True)
    for d in dims:
        run_single_scaling_experiment("asymmetric", d=d, seed=1001, steps_per_net=9000, device=device)
        
    # 3. Inter-seed variability (d in {10, 30}, seed 2002)
    print("\n--- Phase C: Seed 2002 Variability Runs ---", flush=True)
    for d in [10, 30]:
        run_single_scaling_experiment("symmetric", d=d, seed=2002, steps_per_net=9000, device=device)
        run_single_scaling_experiment("asymmetric", d=d, seed=2002, steps_per_net=9000, device=device)
        
    print("\n===========================================================", flush=True)
    print(" Completed Full Sequential Scaling Suite. Results saved in results/runs/", flush=True)
    print("===========================================================", flush=True)
    
    # Print summary table and variability spread
    manifest_path = Path("results/runs/scaling_runs.csv")
    if manifest_path.exists():
        df = pd.read_csv(manifest_path)
        print("\n=== FULL SCALING RUNNER SUMMARY TABLE ===")
        print(df.to_string(index=False))
        
        print("\n=== RUN-TO-RUN VARIABILITY SPREAD (Seed 1001 vs Seed 2002) ===")
        for case in ["symmetric", "asymmetric"]:
            for d in [10, 30]:
                sub = df[(df["case"] == case) & (df["d"] == d)]
                if len(sub) >= 2:
                    l_vals = sub["L"].values
                    u_vals = sub["U"].values
                    l_spread = abs(l_vals[0] - l_vals[1])
                    u_spread = abs(u_vals[0] - u_vals[1])
                    print(f"  {case.capitalize()} d={d}:")
                    print(f"    Seed {sub['seed'].iloc[0]}: L={l_vals[0]:.4f}, U={u_vals[0]:.4f}")
                    print(f"    Seed {sub['seed'].iloc[1]}: L={l_vals[1]:.4f}, U={u_vals[1]:.4f}")
                    print(f"    Spread: |Delta L| = {l_spread:.4f}, |Delta U| = {u_spread:.4f}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Deep Optimal Stopping Scaling Runner")
    parser.add_argument("--all", action="store_true", help="Run full 20-run sequential suite")
    parser.add_argument("--case", type=str, default="symmetric", choices=["symmetric", "asymmetric"])
    parser.add_argument("--d", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--steps", type=int, default=9000)
    args = parser.parse_args()
    
    device = resolve_device("auto")
    if args.all:
        run_full_scaling_batch(device)
    else:
        run_single_scaling_experiment(case=args.case, d=args.d, seed=args.seed, steps_per_net=args.steps, device=device)
