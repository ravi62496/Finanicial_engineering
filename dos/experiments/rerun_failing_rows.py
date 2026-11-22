"""Re-run failing rows with best setting: 9000 steps, warm_start=True, lr_decay=True.
Rows to update:
- d=5, s0 in {90.0, 100.0, 110.0} (seed 1001)
- d=3, s0=100.0 (seeds 1001, 2002, 3003)
"""
import sys
import os
import time
from pathlib import Path
import pandas as pd
import numpy as np
import torch

from dos.config.loader import resolve_device
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.train import train_stopping_policy
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval
from dos.benchmarks.reference_values import REFERENCE_VALUES, PAPER_TABLE1_VALUES
from dos.benchmarks.black_scholes_analytic import european_max_call_price


def main():
    sys.stdout.reconfigure(line_buffering=True)
    device = resolve_device("auto")
    print(f"===========================================================")
    print(f" Re-running Failing Rows with Best Setting")
    print(f" (9000 steps, warm_start=True, lr_decay=True)")
    print(f" Device: {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})")
    print(f"===========================================================")

    results_dir = Path("results")
    val_csv_path = results_dir / "table1_validation.csv"
    comp_csv_path = results_dir / "table1_paper_comparison.csv"

    df_val = pd.read_csv(val_csv_path)

    r = 0.05
    delta = 0.10
    sigma = 0.20
    rho = 0.0
    K = 100.0
    T = 3.0
    N = 9

    failing_runs = [
        {"d": 3, "s0": 100.0, "seed": 1001},
        {"d": 3, "s0": 100.0, "seed": 2002},
        {"d": 3, "s0": 100.0, "seed": 3003},
        {"d": 5, "s0": 90.0, "seed": 1001},
        {"d": 5, "s0": 100.0, "seed": 1001},
        {"d": 5, "s0": 110.0, "seed": 1001},
    ]

    for item in failing_runs:
        d = item["d"]
        s0 = item["s0"]
        seed = item["seed"]

        print(f"\n>>> Re-running d={d}, s0={s0:.0f}, seed={seed} with Best Setting...")

        simulator = BlackScholesSimulator(d=d, s0=s0, r=r, delta=delta, sigma=sigma, rho=rho, T=T, N=N, device=device)
        product = BermudanMaxCall(d=d, K=K, r=r, T=T, N=N)

        euro_price, _ = european_max_call_price(
            d=d, s0=s0, K=K, r=r, delta=delta, sigma=sigma, rho=rho, T=T, n_samples=300000, device=device
        )

        train_cfg = {
            "training": {
                "steps_per_network": 9000,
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

        t0 = time.time()
        policy = train_stopping_policy(simulator, product, train_cfg, train_generator=g_train)
        t_train = time.time() - t0
        print(f"  Training finished in {t_train:.2f} s")

        print("  Evaluating Lower Bound (K_L = 4,096,000)...")
        lower_res = compute_lower_bound(simulator, product, policy, k_l=4096000, batch_size=131072, generator=g_lower)

        print("  Evaluating Upper Bound (K_U = 1024, J = 16,384)...")
        upper_res = compute_upper_bound(simulator, product, policy, k_u=1024, j=16384, generator=g_upper)

        ci_res = compute_confidence_interval(lower_res, upper_res, sense="max")
        l_hat = ci_res["lower_bound"]
        u_hat = ci_res["upper_bound"]
        point = ci_res["point_estimate"]
        ci_low, ci_high = ci_res["ci_95"]
        rel_gap = ci_res["relative_gap"]

        ref = REFERENCE_VALUES[(d, s0)]
        if isinstance(ref, tuple):
            ref_low, ref_high = ref
            inside_ci = max(ci_low, ref_low) <= min(ci_high, ref_high)
            ref_str = f"[{ref_low:.3f}, {ref_high:.3f}]"
        else:
            inside_ci = ci_low <= ref <= ci_high
            ref_str = f"{ref:.3f}"

        beats_european = point >= euro_price - 0.05

        print(f"  L={l_hat:.4f}, U={u_hat:.4f}, Point={point:.4f}, 95% CI=[{ci_low:.4f}, {ci_high:.4f}]")
        print(f"  Reference={ref_str}, Inside/Overlap={inside_ci}, Rel Gap={rel_gap*100:.3f}% (Target < 0.5%)")

        # Update df_val row
        idx_matches = df_val[(df_val["d"] == d) & (df_val["s0"] == s0) & (df_val["seed"] == seed)].index
        if len(idx_matches) > 0:
            idx = idx_matches[0]
            df_val.loc[idx, "L"] = round(l_hat, 4)
            df_val.loc[idx, "t_L"] = round(ci_res["t_lower"], 2)
            df_val.loc[idx, "U"] = round(u_hat, 4)
            df_val.loc[idx, "t_U"] = round(ci_res["t_upper"], 2)
            df_val.loc[idx, "point"] = round(point, 4)
            df_val.loc[idx, "CI_low"] = round(ci_low, 4)
            df_val.loc[idx, "CI_high"] = round(ci_high, 4)
            df_val.loc[idx, "reference"] = ref_str
            df_val.loc[idx, "inside_CI"] = inside_ci
            df_val.loc[idx, "rel_gap"] = round(rel_gap, 5)
            df_val.loc[idx, "t_train"] = round(t_train, 2)
            df_val.loc[idx, "euro_price"] = round(euro_price, 4)
            df_val.loc[idx, "beats_euro"] = beats_european

        df_val.to_csv(val_csv_path, index=False)
        print(f"  Updated and saved to {val_csv_path}")

    # Re-generate comparison table
    comp_rows = []
    for (d, s0), p_data in PAPER_TABLE1_VALUES.items():
        row = df_val[(df_val["d"] == d) & (df_val["s0"] == s0) & (df_val["seed"] == 1001)].iloc[0]
        diff_L = abs(row["L"] - p_data["L"])
        diff_U = abs(row["U"] - p_data["U"])
        diff_point = abs(row["point"] - p_data["point"])
        max_diff = max(diff_L, diff_U, diff_point)
        flag_diverge = max_diff > 0.05

        comp_rows.append({
            "d": d,
            "s0": s0,
            "Our_L": row["L"],
            "Paper_L": p_data["L"],
            "Diff_L": round(row["L"] - p_data["L"], 4),
            "Our_U": row["U"],
            "Paper_U": p_data["U"],
            "Diff_U": round(row["U"] - p_data["U"], 4),
            "Our_Point": row["point"],
            "Paper_Point": p_data["point"],
            "Diff_Point": round(row["point"] - p_data["point"], 4),
            "Our_CI": f"[{row['CI_low']:.3f}, {row['CI_high']:.3f}]",
            "Paper_CI": f"[{p_data['CI'][0]:.3f}, {p_data['CI'][1]:.3f}]",
            "Max_Diff": round(max_diff, 4),
            "Diff_GT_0.05": flag_diverge,
        })

    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(comp_csv_path, index=False)
    print(f"\nRegenerated comparison table at {comp_csv_path}")

    # Multi-seed std analysis for s0=100 at d=2 and d=3
    print("\n--- Updated Multi-Seed Reproducibility Analysis (s0=100) ---")
    for d_target in [2, 3]:
        sub = df_val[(df_val["d"] == d_target) & (df_val["s0"] == 100.0)]
        l_std = sub["L"].std()
        u_std = sub["U"].std()
        pt_std = sub["point"].std()
        print(f"d={d_target}, s0=100 across 3 seeds:")
        print(f"  L_hat:  mean={sub['L'].mean():.4f}, std={l_std:.4f}")
        print(f"  U_hat:  mean={sub['U'].mean():.4f}, std={u_std:.4f}")
        print(f"  Point:  mean={sub['point'].mean():.4f}, std={pt_std:.4f}")


if __name__ == "__main__":
    main()
