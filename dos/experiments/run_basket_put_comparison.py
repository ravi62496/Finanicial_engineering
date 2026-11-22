"""Basket Put Benchmark Comparison: European vs LSM vs Deep Optimal Stopping.
Parameters: d=5, s0=100, K=100, r=0.05, delta=0.0, sigma=0.20, rho=0.0, T=3.0, N=9.
"""
import sys
import os
import time
import math
import traceback
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import pandas as pd

from dos.config.loader import resolve_device
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.basket_put import BermudanBasketPut
from dos.benchmarks.lsm import LongstaffSchwartzPricer
from dos.train import train_stopping_policy
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval


def run_comparison():
    sys.stdout.reconfigure(line_buffering=True)
    device = resolve_device("auto")
    print("===========================================================")
    print(" Basket Put Comparison: European vs LSM vs DOS")
    print(f" Device: {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})")
    print("===========================================================")

    d = 5
    s0 = 100.0
    K = 100.0
    r = 0.05
    delta = 0.0
    sigma = 0.20
    rho = 0.0
    T = 3.0
    N = 9

    sim = BlackScholesSimulator(d=d, s0=s0, r=r, delta=delta, sigma=sigma, rho=rho, T=T, N=N, device=device)
    prod = BermudanBasketPut(d=d, K=K, r=r, T=T, N=N, mode="average")

    # 1. European Basket Put Monte Carlo (4,096,000 paths)
    print("\n>>> 1. Computing European Basket Put...")
    n_euro = 4096000
    g_euro = torch.Generator(device=device.type).manual_seed(99999)
    z = torch.randn((n_euro, d), generator=g_euro, device=device)
    s_T = s0 * torch.exp((r - 0.5 * sigma**2) * T + sigma * math.sqrt(T) * z)
    b_T = s_T.mean(dim=-1)
    euro_payoffs = math.exp(-r * T) * torch.clamp(K - b_T, min=0.0)
    euro_val = euro_payoffs.mean().item()
    euro_se = euro_payoffs.std().item() / math.sqrt(n_euro)
    print(f"  European Basket Put: {euro_val:.4f} +/- {1.96*euro_se:.4f} (SE={euro_se:.4f})")

    # 2. Longstaff-Schwartz LSM
    print("\n>>> 2. Longstaff-Schwartz LSM (200k train, 1M test)...")
    lsm = LongstaffSchwartzPricer(sim, prod, degree=2)
    g_lsm_tr = torch.Generator(device=device.type).manual_seed(4242)
    g_lsm_te = torch.Generator(device=device.type).manual_seed(5252)
    t0 = time.time()
    lsm.fit(n_train_paths=200000, generator=g_lsm_tr)
    lsm_price, lsm_se, t_lsm = lsm.price(n_test_paths=1000000, generator=g_lsm_te)
    print(f"  LSM Price: {lsm_price:.4f} +/- {1.96*lsm_se:.4f} (SE={lsm_se:.4f}) in {t_lsm:.2f} s")

    # 3. Deep Optimal Stopping (paper setting: 3000 + d = 3005 steps)
    print("\n>>> 3. Training Deep Optimal Stopping (3005 steps)...")
    cfg = {
        "training": {
            "steps_per_network": 3005,
            "batch_size": 8192,
            "lr": 0.001,
            "warm_start": True,
            "lr_decay": True,
        }
    }
    gt = torch.Generator(device=device.type).manual_seed(1001)
    gl = torch.Generator(device=device.type).manual_seed(11001)
    gu = torch.Generator(device=device.type).manual_seed(21001)

    t0 = time.time()
    pol = train_stopping_policy(sim, prod, cfg, train_generator=gt)
    t_tr = time.time() - t0
    print(f"  Trained DOS policy in {t_tr:.2f} s")

    print(">>> Evaluating DOS Lower Bound (K_L = 4,096,000)...")
    l_res = compute_lower_bound(sim, prod, pol, k_l=4096000, batch_size=131072, generator=gl)
    print(">>> Evaluating DOS Upper Bound (K_U = 1024, J = 16384)...")
    u_res = compute_upper_bound(sim, prod, pol, k_u=1024, j=16384, generator=gu)
    ci_res = compute_confidence_interval(l_res, u_res, sense="max")

    l_hat = ci_res["lower_bound"]
    u_hat = ci_res["upper_bound"]
    pt = ci_res["point_estimate"]
    ci_low, ci_high = ci_res["ci_95"]
    rel_gap = ci_res["relative_gap"]

    print("\n-----------------------------------------------------------")
    print(" Final Basket Put Benchmark Results (r=0.05, delta=0.0):")
    print(f"  European Put Price:   {euro_val:.4f} (SE={euro_se:.4f})")
    print(f"  LSM Lower Bound:      {lsm_price:.4f} (SE={lsm_se:.4f})")
    print(f"  DOS Lower Bound L:    {l_hat:.4f} (SE={ci_res['se_lower']:.4f})")
    print(f"  DOS Upper Bound U:    {u_hat:.4f} (SE={ci_res['se_upper']:.4f})")
    print(f"  DOS Point Estimate:   {pt:.4f}")
    print(f"  DOS 95% CI:           [{ci_low:.4f}, {ci_high:.4f}]")
    print(f"  DOS Relative Gap:     {rel_gap*100:.3f}%")
    print(f"  Early Exercise Value: {pt - euro_val:.4f}")
    print(f"  DOS L_hat >= LSM:     {l_hat >= lsm_price - 2*lsm_se}")
    print(f"  DOS U_hat >= both:    {u_hat >= max(l_hat, lsm_price)}")
    print("-----------------------------------------------------------")

    res = [{
        "product": "BermudanBasketPut_r005",
        "d": d,
        "s0": s0,
        "K": K,
        "r": r,
        "delta": delta,
        "sigma": sigma,
        "T": T,
        "N": N,
        "euro_price": round(euro_val, 4),
        "euro_se": round(euro_se, 4),
        "lsm_price": round(lsm_price, 4),
        "lsm_se": round(lsm_se, 4),
        "DOS_L": round(l_hat, 4),
        "DOS_L_se": round(ci_res["se_lower"], 4),
        "DOS_U": round(u_hat, 4),
        "DOS_U_se": round(ci_res["se_upper"], 4),
        "DOS_point": round(pt, 4),
        "DOS_CI_low": round(ci_low, 4),
        "DOS_CI_high": round(ci_high, 4),
        "rel_gap": round(rel_gap, 5),
        "t_train": round(t_tr, 2),
    }]
    out_csv = Path("results/basket_put_lsm_comparison.csv")
    pd.DataFrame(res).to_csv(out_csv, index=False)
    print(f"Saved results to {out_csv}")


if __name__ == "__main__":
    run_comparison()
