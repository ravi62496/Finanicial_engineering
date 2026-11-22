"""Callable MBRC Benchmark Closure & Validation Pipeline.
Becker, Cheridito, Jentzen (JMLR 2019, Section 4.2, Table 3).
Computes Non-Callable Fair Value with 4,096,000 Monte Carlo paths (+ SE).
Evaluates Policy Upper Bound and Dual Lower Bound with warm start and LR decay.
"""
import sys
import os
import time
import math
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import torch

from dos.config.loader import resolve_device
from dos.models.mbrc_simulator import MBRCSimulator
from dos.products.callable_mbrc import CallableMBRC
from dos.train import train_stopping_policy
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval
from dos.benchmarks.reference_values import PAPER_TABLE3_VALUES


def run_mbrc_closure():
    sys.stdout.reconfigure(line_buffering=True)
    device = resolve_device("auto")
    print("===========================================================")
    print(" Callable MBRC Benchmark Closure Validation (Table 3)")
    print(f" Device: {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})")
    print("===========================================================")

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    csv_path = results_dir / "mbrc_validation.csv"

    F = 100.0
    K = 100.0
    B = 70.0
    T = 1.0
    N = 12
    c = 7.0 / 12.0
    r = 0.0
    delta = 0.05
    T_i = 0.5
    sigma = 0.20
    substeps = 21

    test_matrix = [
        {"d": 2, "rho": 0.60},
        {"d": 2, "rho": 0.10},
        {"d": 5, "rho": 0.60},
        {"d": 5, "rho": 0.10},
        {"d": 10, "rho": 0.60},
        {"d": 10, "rho": 0.10},
    ]

    records = []
    steps_per_net = 3000
    batch_size = 8192

    for item in test_matrix:
        d = item["d"]
        rho = item["rho"]
        print(f"\n>>> Running Callable MBRC: d={d}, rho={rho} (steps={steps_per_net})...")

        simulator = MBRCSimulator(
            d=d, s0=F, r=r, sigma=sigma, rho=rho, barrier=B, T=T, N=N, substeps=substeps,
            dividend_rate=delta, dividend_time=T_i, device=device
        )
        product = CallableMBRC(d=d, F=F, K=K, B=B, c=c, r=r, T=T, N=N)

        # 1. Compute Non-Callable Fair Value via Monte Carlo (Paper Section 4.2, p. 19: 4,096,000 paths)
        print("  Computing Non-Callable Fair Value (4,096,000 paths)...")
        g_nc = torch.Generator(device=device.type).manual_seed(99000 + d * 10 + int(rho * 10))
        n_nc_paths = 4096000
        nc_chunk = 131072
        nc_sum = 0.0
        nc_sq_sum = 0.0
        nc_processed = 0
        t_nc0 = time.time()
        while nc_processed < n_nc_paths:
            cur_p = min(nc_chunk, n_nc_paths - nc_processed)
            p_paths = simulator.simulate_paths(cur_p, generator=g_nc)
            x_mat = p_paths[:, N, :]
            # Non-callable payoff at maturity N: sum_{m=1}^N c + terminal
            pay_nc = product.payoff(N, x_mat)
            nc_sum += pay_nc.sum().item()
            nc_sq_sum += (pay_nc ** 2).sum().item()
            nc_processed += cur_p
        t_nc = time.time() - t_nc0
        nc_mean = nc_sum / n_nc_paths
        nc_var = (nc_sq_sum - (nc_sum ** 2) / n_nc_paths) / (n_nc_paths - 1)
        nc_se = math.sqrt(max(0.0, nc_var)) / math.sqrt(n_nc_paths)
        print(f"  Non-Callable Fair Value: {nc_mean:.4f} +/- {1.96*nc_se:.4f} (SE={nc_se:.4f}, time={t_nc:.2f} s)")

        # 2. Train Callable MBRC Stopping Policy (Warm start + LR decay)
        train_cfg = {
            "training": {
                "steps_per_network": steps_per_net,
                "batch_size": batch_size,
                "lr": 0.001,
                "warm_start": True,
                "lr_decay": True,
                "hidden_dims": None,
            }
        }
        g_train = torch.Generator(device=device.type).manual_seed(1001)
        g_lower = torch.Generator(device=device.type).manual_seed(11001)
        g_upper = torch.Generator(device=device.type).manual_seed(21001)

        t_tr0 = time.time()
        policy = train_stopping_policy(simulator, product, train_cfg, train_generator=g_train)
        t_tr = time.time() - t_tr0
        print(f"  Trained 11 networks in {t_tr:.2f} s")

        # 3. Evaluate Bounds
        print("  Evaluating Policy Upper Bound (K_L = 4,096,000)...")
        lower_res = compute_lower_bound(simulator, product, policy, k_l=4096000, batch_size=131072, generator=g_lower)

        print("  Evaluating Dual Lower Bound (K_U = 1024, J = 1024)...")
        upper_res = compute_upper_bound(simulator, product, policy, k_u=1024, j=1024, generator=g_upper)

        ci_res = compute_confidence_interval(lower_res, upper_res, sense="min")
        l_hat = ci_res["lower_bound"]
        u_hat = ci_res["upper_bound"]
        point = ci_res["point_estimate"]
        ci_low, ci_high = ci_res["ci_95"]
        rel_gap = ci_res["relative_gap"]

        paper_entry = PAPER_TABLE3_VALUES.get((d, rho), {})
        paper_l = paper_entry.get("L", None)
        paper_u = paper_entry.get("U", None)
        paper_point = paper_entry.get("point", None)
        paper_ci = paper_entry.get("CI", (0.0, 0.0))
        paper_nc = paper_entry.get("non_callable", None)

        inside_ci = False
        if paper_l is not None and paper_u is not None:
            inside_ci = max(ci_low, paper_ci[0]) <= min(ci_high, paper_ci[1])

        print(f"  Dual L_hat={l_hat:.4f}, Policy U_hat={u_hat:.4f}, Point={point:.4f}, 95% CI=[{ci_low:.4f}, {ci_high:.4f}]")
        print(f"  Paper: L={paper_l}, U={paper_u}, Point={paper_point}, NC={paper_nc}, CI Overlap={inside_ci}, Rel Gap={rel_gap*100:.3f}%")

        records.append({
            "d": d,
            "rho": rho,
            "L_dual": round(l_hat, 4),
            "t_L": round(ci_res["t_upper"], 2),
            "U_policy": round(u_hat, 4),
            "t_U": round(ci_res["t_lower"], 2),
            "point": round(point, 4),
            "CI_low": round(ci_low, 4),
            "CI_high": round(ci_high, 4),
            "paper_L": paper_l,
            "paper_U": paper_u,
            "paper_point": paper_point,
            "paper_CI": f"[{paper_ci[0]:.3f}, {paper_ci[1]:.3f}]",
            "non_callable_MC": round(nc_mean, 4),
            "non_callable_SE": round(nc_se, 4),
            "paper_non_callable": paper_nc,
            "inside_CI": inside_ci,
            "rel_gap": round(rel_gap, 5),
            "steps_per_network": steps_per_net,
            "batch_size": batch_size,
            "warm_start": True,
            "lr_decay": True,
            "t_train": round(t_tr, 2),
        })
        pd.DataFrame(records).to_csv(csv_path, index=False)

    print(f"\nCallable MBRC closure complete. Saved to {csv_path}")


if __name__ == "__main__":
    run_mbrc_closure()
