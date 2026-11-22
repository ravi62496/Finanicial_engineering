"""Command line interface for pricing early-exercise options with Deep Optimal Stopping.
Becker, Cheridito, Jentzen (JMLR 2019).
"""
import argparse
import sys
import time
from pathlib import Path
import torch

from dos.config.loader import load_config, resolve_device, create_generators
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.products.american_put import BermudanPut1D
from dos.train import train_stopping_policy
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval


def build_product(prod_cfg: dict):
    """Instantiate product payoff from configuration dictionary."""
    name = prod_cfg.get("name", "max_call")
    d = int(prod_cfg.get("d", 2))
    K = float(prod_cfg.get("K", 100.0))
    r = float(prod_cfg.get("r", 0.05))
    T = float(prod_cfg.get("T", 3.0))
    N = int(prod_cfg.get("N", 9))

    if name == "max_call":
        return BermudanMaxCall(d=d, K=K, r=r, T=T, N=N)
    elif name in ["american_put", "bermudan_put"]:
        return BermudanPut1D(K=K, r=r, T=T, N=N)
    else:
        raise ValueError(f"Unknown product name: {name}")


def main():
    parser = argparse.ArgumentParser(description="Price early-exercise options with Deep Optimal Stopping.")
    parser.add_argument("--config", type=str, default="dos/config/dev.yaml", help="Path to runtime YAML config.")
    parser.add_argument("--product", type=str, default="dos/config/products/max_call.yaml", help="Path to product YAML config.")
    parser.add_argument("--d", type=int, default=None, help="Override asset dimension d.")
    parser.add_argument("--s0", type=float, default=None, help="Override spot price s0.")
    parser.add_argument("--device", type=str, default=None, help="Override target device (cpu/cuda).")
    args = parser.parse_args()

    cfg = load_config(args.config, args.product)
    if args.device is not None:
        cfg["resolved_device"] = resolve_device(args.device)
    device = cfg["resolved_device"]

    prod_cfg = cfg["product"]
    if args.d is not None:
        prod_cfg["d"] = args.d
    if args.s0 is not None:
        prod_cfg["s0"] = args.s0

    d = int(prod_cfg["d"])
    s0 = float(prod_cfg["s0"])
    r = float(prod_cfg.get("r", 0.05))
    delta = float(prod_cfg.get("delta", 0.10))
    sigma = float(prod_cfg.get("sigma", 0.20))
    rho = float(prod_cfg.get("rho", 0.0))
    T = float(prod_cfg.get("T", 3.0))
    N = int(prod_cfg.get("N", 9))
    substeps = int(prod_cfg.get("substeps", 1))

    print(f"===========================================================")
    print(f" Deep Optimal Stopping Option Pricing Pipeline")
    print(f"===========================================================")
    print(f"Product:        {prod_cfg.get('name', 'max_call')} (d={d}, K={prod_cfg.get('K', 100)}, T={T}, N={N})")
    print(f"Parameters:     s0={s0}, r={r}, delta={delta}, sigma={sigma}, rho={rho}")
    print(f"Device:         {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})")
    print(f"Config:         {args.config}")
    print(f"-----------------------------------------------------------")

    simulator = BlackScholesSimulator(
        d=d, s0=s0, r=r, delta=delta, sigma=sigma, rho=rho, T=T, N=N, substeps=substeps, device=device
    )
    product = build_product(prod_cfg)
    g_train, g_lower, g_upper = create_generators(cfg["seeds"], device)

    # 1. Train Stopping Policy
    print("Training stopping policy via backward induction...")
    t0 = time.time()
    policy = train_stopping_policy(simulator, product, cfg, train_generator=g_train)
    t_train = time.time() - t0
    print(f"Training completed in {t_train:.2f}s (Time 0 Decision f0 = {policy.f0}, C0_hat = {policy.c0_hat:.4f})")

    # 2. Lower Bound Estimation
    k_l = int(cfg["lower_bound"]["k_l"])
    batch_l = int(cfg["lower_bound"].get("batch_size", 100000))
    print(f"Computing Lower Bound (K_L = {k_l:,} paths, batch = {batch_l:,})...")
    lower_res = compute_lower_bound(simulator, product, policy, k_l=k_l, batch_size=batch_l, generator=g_lower)
    l_hat, se_l, t_l = lower_res
    print(f"Lower Bound:    {l_hat:.4f} +/- {1.96 * se_l:.4f} (SE = {se_l:.4f}, time = {t_l:.2f}s)")

    # 3. Upper Bound Estimation
    k_u = int(cfg["upper_bound"]["k_u"])
    j = int(cfg["upper_bound"]["j"])
    c_out = cfg["upper_bound"].get("chunk_outer", None)
    c_in = cfg["upper_bound"].get("chunk_inner", None)
    print(f"Computing Dual Upper Bound (K_U = {k_u:,}, J = {j:,})...")
    upper_res = compute_upper_bound(
        simulator, product, policy, k_u=k_u, j=j, chunk_outer=c_out, chunk_inner=c_in, generator=g_upper
    )
    u_hat, se_u, t_u, peak_mem = upper_res
    print(f"Upper Bound:    {u_hat:.4f} +/- {1.96 * se_u:.4f} (SE = {se_u:.4f}, time = {t_u:.2f}s, peak memory = {peak_mem / (1024*1024):.2f} MB)")

    # 4. Point Estimate & 95% Confidence Interval
    ci_res = compute_confidence_interval(lower_res, upper_res, sense=product.sense)

    print(f"===========================================================")
    print(f" Pricing Results Summary")
    print(f"===========================================================")
    print(f"Lower Bound (L_hat):     {ci_res['lower_bound']:.4f} (SE = {ci_res['se_lower']:.4f})")
    print(f"Upper Bound (U_hat):     {ci_res['upper_bound']:.4f} (SE = {ci_res['se_upper']:.4f})")
    print(f"Point Estimate:          {ci_res['point_estimate']:.4f}")
    print(f"95% Confidence Interval: [{ci_res['ci_95'][0]:.4f}, {ci_res['ci_95'][1]:.4f}]")
    print(f"Relative Bound Gap:      {ci_res['relative_gap'] * 100:.2f}%")
    print(f"Runtime (L / U / Total): {ci_res['t_lower']:.2f}s / {ci_res['t_upper']:.2f}s / {t_train + ci_res['t_lower'] + ci_res['t_upper']:.2f}s")
    print(f"Peak GPU VRAM Allocated: {ci_res['peak_memory_mb']:.2f} MB")
    print(f"===========================================================")

    return ci_res


if __name__ == "__main__":
    main()
