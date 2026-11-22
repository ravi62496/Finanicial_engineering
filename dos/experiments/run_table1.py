"""Phase 4 Literature Benchmark Validation Pipeline (Table 1 Replication).
Becker, Cheridito, Jentzen (JMLR 2019, Section 4.1, Table 1).
"""
import sys
import os
import time
import math
from pathlib import Path
import pandas as pd
import numpy as np
import torch

from dos.config.loader import load_config, resolve_device, create_generators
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
    print(f" Phase 4 Benchmark Validation: Table 1 (d in {{2, 3, 5}})")
    print(f" Device: {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})")
    print(f"===========================================================")

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # Market parameters (Table 1)
    r = 0.05
    delta = 0.10
    sigma = 0.20
    rho = 0.0
    K = 100.0
    T = 3.0
    N = 9

    # Execution matrix:
    # d in {2, 3}: 3 seeds for s0=100; 1 seed for s0 in {90, 110}
    # d=5: 1 seed for all s0
    runs = [
        # d = 2
        {"d": 2, "s0": 90.0, "seeds": [1001]},
        {"d": 2, "s0": 100.0, "seeds": [1001, 2002, 3003]},
        {"d": 2, "s0": 110.0, "seeds": [1001]},
        # d = 3
        {"d": 3, "s0": 90.0, "seeds": [1001]},
        {"d": 3, "s0": 100.0, "seeds": [1001, 2002, 3003]},
        {"d": 3, "s0": 110.0, "seeds": [1001]},
        # d = 5
        {"d": 5, "s0": 90.0, "seeds": [1001]},
        {"d": 5, "s0": 100.0, "seeds": [1001]},
        {"d": 5, "s0": 110.0, "seeds": [1001]},
    ]

    records = []

    for item in runs:
        d = item["d"]
        s0 = item["s0"]
        seed_list = item["seeds"]

        # European floor price
        euro_price, euro_se = european_max_call_price(
            d=d, s0=s0, K=K, r=r, delta=delta, sigma=sigma, rho=rho, T=T, n_samples=300000, device=device
        )
        print(f"\n>>> Running d={d}, s0={s0:.0f} (European floor = {euro_price:.4f})")

        for seed in seed_list:
            print(f"  Training Seed {seed} (3000 + {d} = {3000+d} steps, batch 8192)...")
            simulator = BlackScholesSimulator(
                d=d, s0=s0, r=r, delta=delta, sigma=sigma, rho=rho, T=T, N=N, device=device
            )
            product = BermudanMaxCall(d=d, K=K, r=r, T=T, N=N)

            train_cfg = {
                "training": {
                    "steps_per_network": 3000 + d,
                    "batch_size": 8192,
                    "lr": 0.001,
                    "hidden_dims": None,
                }
            }

            g_train = torch.Generator(device=device.type).manual_seed(seed)
            g_lower = torch.Generator(device=device.type).manual_seed(seed + 10000)
            g_upper = torch.Generator(device=device.type).manual_seed(seed + 20000)

            t0 = time.time()
            policy = train_stopping_policy(simulator, product, train_cfg, train_generator=g_train)
            t_train = time.time() - t0

            # Lower bound (K_L = 4,096,000)
            print(f"    Evaluating Lower Bound (K_L = 4,096,000)...")
            lower_res = compute_lower_bound(
                simulator, product, policy, k_l=4096000, batch_size=131072, generator=g_lower
            )

            # Upper bound (K_U = 1024, J = 16384)
            print(f"    Evaluating Upper Bound (K_U = 1024, J = 16,384)...")
            upper_res = compute_upper_bound(
                simulator, product, policy, k_u=1024, j=16384, generator=g_upper
            )

            ci_res = compute_confidence_interval(lower_res, upper_res, sense="max")

            l_hat = ci_res["lower_bound"]
            u_hat = ci_res["upper_bound"]
            point = ci_res["point_estimate"]
            ci_low, ci_high = ci_res["ci_95"]
            rel_gap = ci_res["relative_gap"]

            # Reference comparison
            ref = REFERENCE_VALUES[(d, s0)]
            if isinstance(ref, tuple):
                # CI overlap check for d=5: [ci_low, ci_high] overlaps [ref[0], ref[1]]
                ref_low, ref_high = ref
                inside_ci = max(ci_low, ref_low) <= min(ci_high, ref_high)
                ref_str = f"[{ref_low:.3f}, {ref_high:.3f}]"
            else:
                inside_ci = ci_low <= ref <= ci_high
                ref_str = f"{ref:.3f}"

            # European floor check
            beats_european = point >= euro_price - 0.05

            print(f"    L={l_hat:.4f}, U={u_hat:.4f}, Point={point:.4f}, 95% CI=[{ci_low:.4f}, {ci_high:.4f}]")
            print(f"    Reference={ref_str}, Inside/Overlap={inside_ci}, Rel Gap={rel_gap*100:.3f}%, Beats Euro={beats_european}")

            records.append({
                "d": d,
                "s0": s0,
                "L": round(l_hat, 4),
                "t_L": round(ci_res["t_lower"], 2),
                "U": round(u_hat, 4),
                "t_U": round(ci_res["t_upper"], 2),
                "point": round(point, 4),
                "CI_low": round(ci_low, 4),
                "CI_high": round(ci_high, 4),
                "reference": ref_str,
                "inside_CI": inside_ci,
                "rel_gap": round(rel_gap, 5),
                "seed": seed,
                "t_train": round(t_train, 2),
                "euro_price": round(euro_price, 4),
                "beats_euro": beats_european,
            })

            # Incrementally save results so progress is never lost
            pd.DataFrame(records).to_csv(results_dir / "table1_validation.csv", index=False)

    # Save to table1_validation.csv
    df_val = pd.DataFrame(records)
    csv_path = results_dir / "table1_validation.csv"
    df_val.to_csv(csv_path, index=False)
    print(f"\nSaved validation results to {csv_path}")

    # =========================================================
    # Comparison Table against Becker et al. (2019) Table 1
    # =========================================================
    comp_rows = []
    for (d, s0), p_data in PAPER_TABLE1_VALUES.items():
        # Match from df_val (using seed 1001 for comparison)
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
    comp_csv_path = results_dir / "table1_paper_comparison.csv"
    df_comp.to_csv(comp_csv_path, index=False)
    print(f"Saved comparison to {comp_csv_path}")

    # Multi-seed std analysis for s0=100 at d=2 and d=3
    print("\n--- Multi-Seed Reproducibility Analysis (s0=100) ---")
    for d_target in [2, 3]:
        sub = df_val[(df_val["d"] == d_target) & (df_val["s0"] == 100.0)]
        l_std = sub["L"].std()
        u_std = sub["U"].std()
        pt_std = sub["point"].std()
        print(f"d={d_target}, s0=100 across 3 seeds:")
        print(f"  L_hat:  mean={sub['L'].mean():.4f}, std={l_std:.4f}")
        print(f"  U_hat:  mean={sub['U'].mean():.4f}, std={u_std:.4f}")
        print(f"  Point:  mean={sub['point'].mean():.4f}, std={pt_std:.4f}")

    return df_val, df_comp


if __name__ == "__main__":
    main()
