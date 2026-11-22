"""Re-run scaling targets with 9000 steps, warm start, and LR decay.
Target: relative gap within 1.5x paper gap.
- Symmetric d=20 (paper gap: 0.376%, target <= 0.564%)
- Symmetric d=50 (paper gap: 0.441%, target <= 0.662%)
- Asymmetric d=20 (paper gap: 0.256%, target <= 0.384%)
Also adds columns: steps_per_network, batch_size, warm_start, lr_decay.
"""
import sys
import os
import time
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
import torch

from dos.config.loader import resolve_device
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.train import train_stopping_policy
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval
from dos.benchmarks.reference_values import PAPER_TABLE1_VALUES, PAPER_TABLE2_VALUES


def get_asymmetric_sigmas(d: int, device: torch.device) -> torch.Tensor:
    if d <= 5:
        return torch.tensor([0.08 + 0.32 * (i / (d - 1)) for i in range(d)], device=device)
    return torch.tensor([0.10 + (i + 1) / (2.0 * d) for i in range(d)], device=device)


def update_scaling_tables():
    sys.stdout.reconfigure(line_buffering=True)
    device = resolve_device("auto")
    print("===========================================================")
    print(" Re-running Scaling Targets (9000 steps, warm start, LR decay)")
    print(f" Device: {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})")
    print("===========================================================")

    results_dir = Path("results")
    sym_csv = results_dir / "scaling_symmetric.csv"
    asym_csv = results_dir / "scaling_asymmetric.csv"

    df_sym = pd.read_csv(sym_csv)
    df_asym = pd.read_csv(asym_csv)

    # Standard configuration parameters
    s0 = 100.0
    r = 0.05
    delta = 0.10
    T = 3.0
    N = 9
    K = 100.0
    rho = 0.0

    steps_per_net = 9000
    batch_size = 8192
    cfg_9000 = {
        "training": {
            "steps_per_network": steps_per_net,
            "batch_size": batch_size,
            "lr": 0.001,
            "warm_start": True,
            "lr_decay": True,
            "hidden_dims": None,
        }
    }

    # Ensure config metadata columns exist
    for df in [df_sym, df_asym]:
        if "steps_per_network" not in df.columns:
            df["steps_per_network"] = 9000
        if "batch_size" not in df.columns:
            df["batch_size"] = 8192
        if "warm_start" not in df.columns:
            df["warm_start"] = True
        if "lr_decay" not in df.columns:
            df["lr_decay"] = True

    # 1. Symmetric d=20
    print("\n>>> Re-running Symmetric d=20 (9000 steps)...")
    sim_sym20 = BlackScholesSimulator(d=20, s0=s0, r=r, delta=delta, sigma=0.20, rho=rho, T=T, N=N, device=device)
    prod_sym20 = BermudanMaxCall(d=20, K=K, r=r, T=T, N=N)
    gt = torch.Generator(device=device.type).manual_seed(1001)
    gl = torch.Generator(device=device.type).manual_seed(11001)
    gu = torch.Generator(device=device.type).manual_seed(21001)

    t0 = time.time()
    pol_sym20 = train_stopping_policy(sim_sym20, prod_sym20, cfg_9000, train_generator=gt)
    t_tr_sym20 = time.time() - t0
    low_sym20 = compute_lower_bound(sim_sym20, prod_sym20, pol_sym20, k_l=4096000, batch_size=131072, generator=gl)
    upp_sym20 = compute_upper_bound(sim_sym20, prod_sym20, pol_sym20, k_u=1024, j=16384, generator=gu)
    ci_sym20 = compute_confidence_interval(low_sym20, upp_sym20, sense="max")

    idx = df_sym[df_sym["d"] == 20].index[0]
    df_sym.loc[idx, "L"] = round(ci_sym20["lower_bound"], 4)
    df_sym.loc[idx, "t_L"] = round(ci_sym20["t_lower"], 2)
    df_sym.loc[idx, "U"] = round(ci_sym20["upper_bound"], 4)
    df_sym.loc[idx, "t_U"] = round(ci_sym20["t_upper"], 2)
    df_sym.loc[idx, "point"] = round(ci_sym20["point_estimate"], 4)
    df_sym.loc[idx, "CI_low"] = round(ci_sym20["ci_95"][0], 4)
    df_sym.loc[idx, "CI_high"] = round(ci_sym20["ci_95"][1], 4)
    df_sym.loc[idx, "rel_gap"] = round(ci_sym20["relative_gap"], 5)
    df_sym.loc[idx, "t_train"] = round(t_tr_sym20, 2)
    df_sym.loc[idx, "peak_memory_MB"] = round(ci_sym20["peak_memory_bytes"] / (1024 * 1024), 2)
    df_sym.loc[idx, "steps_per_network"] = steps_per_net
    print(f"  Sym d=20: L={ci_sym20['lower_bound']:.4f}, U={ci_sym20['upper_bound']:.4f}, Rel Gap={ci_sym20['relative_gap']*100:.3f}% (Paper: 0.376%, 1.5x tol: 0.564%)")

    # 2. Symmetric d=50
    print("\n>>> Re-running Symmetric d=50 (9000 steps)...")
    sim_sym50 = BlackScholesSimulator(d=50, s0=s0, r=r, delta=delta, sigma=0.20, rho=rho, T=T, N=N, device=device)
    prod_sym50 = BermudanMaxCall(d=50, K=K, r=r, T=T, N=N)
    gt = torch.Generator(device=device.type).manual_seed(1001)
    gl = torch.Generator(device=device.type).manual_seed(11001)
    gu = torch.Generator(device=device.type).manual_seed(21001)

    t0 = time.time()
    pol_sym50 = train_stopping_policy(sim_sym50, prod_sym50, cfg_9000, train_generator=gt)
    t_tr_sym50 = time.time() - t0
    low_sym50 = compute_lower_bound(sim_sym50, prod_sym50, pol_sym50, k_l=4096000, batch_size=131072, generator=gl)
    upp_sym50 = compute_upper_bound(sim_sym50, prod_sym50, pol_sym50, k_u=1024, j=16384, generator=gu)
    ci_sym50 = compute_confidence_interval(low_sym50, upp_sym50, sense="max")

    idx = df_sym[df_sym["d"] == 50].index[0]
    df_sym.loc[idx, "L"] = round(ci_sym50["lower_bound"], 4)
    df_sym.loc[idx, "t_L"] = round(ci_sym50["t_lower"], 2)
    df_sym.loc[idx, "U"] = round(ci_sym50["upper_bound"], 4)
    df_sym.loc[idx, "t_U"] = round(ci_sym50["t_upper"], 2)
    df_sym.loc[idx, "point"] = round(ci_sym50["point_estimate"], 4)
    df_sym.loc[idx, "CI_low"] = round(ci_sym50["ci_95"][0], 4)
    df_sym.loc[idx, "CI_high"] = round(ci_sym50["ci_95"][1], 4)
    df_sym.loc[idx, "rel_gap"] = round(ci_sym50["relative_gap"], 5)
    df_sym.loc[idx, "t_train"] = round(t_tr_sym50, 2)
    df_sym.loc[idx, "peak_memory_MB"] = round(ci_sym50["peak_memory_bytes"] / (1024 * 1024), 2)
    df_sym.loc[idx, "steps_per_network"] = steps_per_net
    print(f"  Sym d=50: L={ci_sym50['lower_bound']:.4f}, U={ci_sym50['upper_bound']:.4f}, Rel Gap={ci_sym50['relative_gap']*100:.3f}% (Paper: 0.441%, 1.5x tol: 0.662%)")

    # 3. Asymmetric d=20
    print("\n>>> Re-running Asymmetric d=20 (9000 steps)...")
    sigmas_asym20 = get_asymmetric_sigmas(20, device)
    sim_asym20 = BlackScholesSimulator(d=20, s0=s0, r=r, delta=delta, sigma=sigmas_asym20, rho=rho, T=T, N=N, device=device)
    prod_asym20 = BermudanMaxCall(d=20, K=K, r=r, T=T, N=N)
    gt = torch.Generator(device=device.type).manual_seed(1001)
    gl = torch.Generator(device=device.type).manual_seed(11001)
    gu = torch.Generator(device=device.type).manual_seed(21001)

    t0 = time.time()
    pol_asym20 = train_stopping_policy(sim_asym20, prod_asym20, cfg_9000, train_generator=gt)
    t_tr_asym20 = time.time() - t0
    low_asym20 = compute_lower_bound(sim_asym20, prod_asym20, pol_asym20, k_l=4096000, batch_size=131072, generator=gl)
    upp_asym20 = compute_upper_bound(sim_asym20, prod_asym20, pol_asym20, k_u=1024, j=16384, generator=gu)
    ci_asym20 = compute_confidence_interval(low_asym20, upp_asym20, sense="max")

    idx = df_asym[df_asym["d"] == 20].index[0]
    df_asym.loc[idx, "L"] = round(ci_asym20["lower_bound"], 4)
    df_asym.loc[idx, "t_L"] = round(ci_asym20["t_lower"], 2)
    df_asym.loc[idx, "U"] = round(ci_asym20["upper_bound"], 4)
    df_asym.loc[idx, "t_U"] = round(ci_asym20["t_upper"], 2)
    df_asym.loc[idx, "point"] = round(ci_asym20["point_estimate"], 4)
    df_asym.loc[idx, "CI_low"] = round(ci_asym20["ci_95"][0], 4)
    df_asym.loc[idx, "CI_high"] = round(ci_asym20["ci_95"][1], 4)
    df_asym.loc[idx, "rel_gap"] = round(ci_asym20["relative_gap"], 5)
    df_asym.loc[idx, "t_train"] = round(t_tr_asym20, 2)
    df_asym.loc[idx, "peak_memory_MB"] = round(ci_asym20["peak_memory_bytes"] / (1024 * 1024), 2)
    df_asym.loc[idx, "steps_per_network"] = steps_per_net
    print(f"  Asym d=20: L={ci_asym20['lower_bound']:.4f}, U={ci_asym20['upper_bound']:.4f}, Rel Gap={ci_asym20['relative_gap']*100:.3f}% (Paper: 0.256%, 1.5x tol: 0.384%)")

    # Set metadata for all rows properly based on recipes run
    # For d in {2, 3, 5, 10, 20, 50}: 9000 steps; for d in {30, 100}: 4000 steps
    for df in [df_sym, df_asym]:
        for i, row in df.iterrows():
            d_val = row["d"]
            if d_val in [2, 3, 5, 10, 20, 50]:
                df.loc[i, "steps_per_network"] = 9000
            else:
                df.loc[i, "steps_per_network"] = 4000
            df.loc[i, "batch_size"] = 8192
            df.loc[i, "warm_start"] = True
            df.loc[i, "lr_decay"] = True

    df_sym.to_csv(sym_csv, index=False)
    df_asym.to_csv(asym_csv, index=False)
    print(f"\nUpdated scaling tables saved to {sym_csv} and {asym_csv}")


if __name__ == "__main__":
    update_scaling_tables()
