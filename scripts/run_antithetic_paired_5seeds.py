"""Antithetic vs Standard Upper Bound Paired Differences across 5 Seeds.
Compares standard nested upper bound vs antithetic nested upper bound on the exact same outer paths.
Evaluates J in {256, 1024} across seeds: 1001, 2002, 3003, 4004, 5005.
"""
import sys
from pathlib import Path
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import math
import torch
import numpy as np
import pandas as pd

from dos.config.loader import resolve_device
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.train import train_stopping_policy
from dos.bounds import compute_upper_bound
from dos.experiments.run_ablations import compute_upper_bound_antithetic

def run_paired_comparison():
    sys.stdout.reconfigure(line_buffering=True)
    device = resolve_device("auto")
    print(f"Running Antithetic Paired Differences on {device}...")
    
    d = 5
    s0 = 100.0
    r = 0.05
    delta = 0.10
    sigma = 0.20
    rho = 0.0
    T = 3.0
    N = 9
    K = 100.0
    
    sim = BlackScholesSimulator(d=d, s0=s0, r=r, delta=delta, sigma=sigma, rho=rho, T=T, N=N, device=device)
    prod = BermudanMaxCall(d=d, K=K, r=r, T=T, N=N)
    
    # Train policy
    print("Training reference policy (9000 steps, warm start, LR decay)...")
    cfg = {
        "training": {
            "steps_per_network": 1000,
            "batch_size": 8192,
            "lr": 0.001,
            "warm_start": True,
            "lr_decay": True,
        }
    }
    g_tr = torch.Generator(device=device.type).manual_seed(1001)
    policy = train_stopping_policy(sim, prod, cfg, train_generator=g_tr)
    
    seeds = [1001, 2002, 3003, 4004, 5005]
    k_u = 1024
    j_values = [256, 1024]
    
    summary_records = []
    
    for j in j_values:
        print(f"\n=======================================================")
        print(f" Evaluating J = {j} (K_U = {k_u}) across 5 Seeds")
        print(f"=======================================================")
        paired_diffs = []
        rows = []
        
        for s in seeds:
            # Outer paths generated from seed s
            g_out_std = torch.Generator(device=device.type).manual_seed(s)
            u_std, se_std, t_std, _ = compute_upper_bound(sim, prod, policy, k_u=k_u, j=j, generator=g_out_std)
            
            # Antithetic uses EXACT SAME outer path seed s
            g_out_anti = torch.Generator(device=device.type).manual_seed(s)
            u_anti, se_anti, t_anti, _ = compute_upper_bound_antithetic(sim, prod, policy, k_u=k_u, j=j, generator=g_out_anti)
            
            diff = u_std - u_anti
            paired_diffs.append(diff)
            
            print(f"  Seed {s}: U_std={u_std:.4f}, U_anti={u_anti:.4f} -> Diff (std - anti) = {diff:+.4f}")
            rows.append({
                "J": j,
                "seed": s,
                "U_standard": round(u_std, 4),
                "U_antithetic": round(u_anti, 4),
                "paired_diff": round(diff, 4),
            })
            
        mean_diff = float(np.mean(paired_diffs))
        std_diff = float(np.std(paired_diffs, ddof=1))
        se_diff = std_diff / math.sqrt(len(paired_diffs))
        
        print(f"\nJ = {j} Summary:")
        print(f"  Mean Paired Difference (std - anti) = {mean_diff:+.4f}")
        print(f"  Standard Error of Difference        = {se_diff:.4f}")
        print(f"  t-statistic                         = {mean_diff / se_diff:.2f}")
        
        summary_records.append({
            "J": j,
            "seed_1001_diff": round(paired_diffs[0], 4),
            "seed_2002_diff": round(paired_diffs[1], 4),
            "seed_3003_diff": round(paired_diffs[2], 4),
            "seed_4004_diff": round(paired_diffs[3], 4),
            "seed_5005_diff": round(paired_diffs[4], 4),
            "mean_paired_diff": round(mean_diff, 4),
            "se_paired_diff": round(se_diff, 4),
        })
        
    df_summary = pd.DataFrame(summary_records)
    out_path = Path("results/antithetic_paired_differences_5seeds.csv")
    df_summary.to_csv(out_path, index=False)
    print(f"\nSaved results to {out_path}")
    print(df_summary.to_string(index=False))

if __name__ == "__main__":
    run_paired_comparison()
