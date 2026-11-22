"""Phase 3 Dual Pricing Pipeline, Benchmarking, and Convergence Diagnostics.
Becker, Cheridito, Jentzen (JMLR 2019, Section 3.2 & 3.3).
"""
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch

from dos.config.loader import load_config, resolve_device, create_generators
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.train import train_stopping_policy
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval


def main():
    device = resolve_device("auto")
    print(f"Executing Phase 3 Pricing Pipeline on device: {device}")

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    d = 2
    s0 = 100.0
    r = 0.05
    delta = 0.10
    sigma = 0.20
    rho = 0.0
    T = 3.0
    N = 9
    K = 100.0
    lit_val = 13.902  # Andersen & Broadie (2004) binomial lattice reference

    simulator = BlackScholesSimulator(
        d=d, s0=s0, r=r, delta=delta, sigma=sigma, rho=rho, T=T, N=N, device=device
    )
    product = BermudanMaxCall(d=d, K=K, r=r, T=T, N=N)

    # ========================================================
    # 1. Dev Config Pricing Run (K_U = 128, J = 512)
    # ========================================================
    print("\n" + "=" * 60)
    print(" 1. DEV CONFIG PRICING RUN (K_U = 128, J = 512, K_L = 20,000)")
    print("=" * 60)
    dev_cfg = load_config("dos/config/dev.yaml", "dos/config/products/max_call.yaml")
    dev_cfg["training"]["steps_per_network"] = 150
    dev_cfg["training"]["batch_size"] = 2048
    dev_cfg["upper_bound"]["k_u"] = 128
    dev_cfg["upper_bound"]["j"] = 512
    dev_cfg["lower_bound"]["k_l"] = 20000

    g_t_dev, g_l_dev, g_u_dev = create_generators(dev_cfg["seeds"], device)

    t0 = time.time()
    policy_dev = train_stopping_policy(simulator, product, dev_cfg, train_generator=g_t_dev)
    t_train_dev = time.time() - t0

    lower_dev = compute_lower_bound(
        simulator, product, policy_dev, k_l=20000, batch_size=10000, generator=g_l_dev
    )
    upper_dev = compute_upper_bound(
        simulator, product, policy_dev, k_u=128, j=512, generator=g_u_dev
    )
    res_dev = compute_confidence_interval(lower_dev, upper_dev, sense="max")
    ci_dev = res_dev["ci_95"]
    inside_dev = ci_dev[0] <= lit_val <= ci_dev[1]

    print(f"Dev Lower Bound L_hat:    {res_dev['lower_bound']:.4f} (SE = {res_dev['se_lower']:.4f})")
    print(f"Dev Upper Bound U_hat:    {res_dev['upper_bound']:.4f} (SE = {res_dev['se_upper']:.4f})")
    print(f"Dev Point Estimate:       {res_dev['point_estimate']:.4f}")
    print(f"Dev 95% Confidence Int:   [{ci_dev[0]:.4f}, {ci_dev[1]:.4f}]")
    print(f"Literature 13.902 Inside? {inside_dev}")
    print(f"Relative Bound Gap:       {res_dev['relative_gap'] * 100:.2f}%")
    print(f"Timings (Train / L / U):  {t_train_dev:.2f}s / {res_dev['t_lower']:.2f}s / {res_dev['t_upper']:.2f}s")
    print(f"Peak GPU Memory:          {res_dev['peak_memory_mb']:.2f} MB")

    # ========================================================
    # 2. Paper Config Pricing Run (K_U = 1024, J = 16384, K_L = 4,096,000)
    # ========================================================
    print("\n" + "=" * 60)
    print(" 2. FULL PAPER CONFIG RUN (K_U = 1024, J = 16384, K_L = 4,096,000, 3002 steps)")
    print("=" * 60)
    paper_cfg = load_config("dos/config/paper.yaml", "dos/config/products/max_call.yaml")
    paper_cfg["training"]["steps_per_network"] = 3002
    paper_cfg["training"]["batch_size"] = 8192
    paper_cfg["lower_bound"]["k_l"] = 4096000
    paper_cfg["upper_bound"]["k_u"] = 1024
    paper_cfg["upper_bound"]["j"] = 16384

    g_t_paper, g_l_paper, g_u_paper = create_generators(paper_cfg["seeds"], device)

    t0 = time.time()
    policy_paper = train_stopping_policy(simulator, product, paper_cfg, train_generator=g_t_paper)
    t_train_paper = time.time() - t0
    print(f"Paper policy trained in {t_train_paper:.2f}s.")

    print("Computing Lower Bound on 4,096,000 paths...")
    lower_paper = compute_lower_bound(
        simulator, product, policy_paper, k_l=4096000, batch_size=131072, generator=g_l_paper
    )

    print("Computing Nested Dual Upper Bound on K_U = 1024, J = 16384...")
    upper_paper = compute_upper_bound(
        simulator, product, policy_paper, k_u=1024, j=16384, generator=g_u_paper
    )

    res_paper = compute_confidence_interval(lower_paper, upper_paper, sense="max")
    ci_paper = res_paper["ci_95"]
    inside_paper = ci_paper[0] <= lit_val <= ci_paper[1]

    print("\n" + "=" * 60)
    print(" FINAL PAPER PRICING RESULTS (d=2, s0=100)")
    print("=" * 60)
    print(f"Lower Bound (L_hat):      {res_paper['lower_bound']:.4f} (SE = {res_paper['se_lower']:.4f}) [Paper Table 1: 13.895]")
    print(f"Upper Bound (U_hat):      {res_paper['upper_bound']:.4f} (SE = {res_paper['se_upper']:.4f}) [Paper Table 1: 13.903]")
    print(f"Point Estimate:           {res_paper['point_estimate']:.4f} [Paper Table 1: 13.899]")
    print(f"95% Confidence Interval:  [{ci_paper[0]:.4f}, {ci_paper[1]:.4f}] [Paper Table 1: [13.880, 13.910]]")
    print(f"Reference Value 13.902:   {'INSIDE [ACCEPTED]' if inside_paper else 'OUTSIDE'}")
    print(f"Relative Bound Gap:       {res_paper['relative_gap'] * 100:.3f}% (Target < 0.50%)")
    print(f"Runtimes (Train / L / U): {t_train_paper:.2f}s / {res_paper['t_lower']:.2f}s / {res_paper['t_upper']:.2f}s [Paper tL=28.7s, tU=25.3s]")
    print(f"Peak GPU VRAM Allocated:  {res_paper['peak_memory_mb']:.2f} MB")
    print("=" * 60)

    # ========================================================
    # 3. Diagnostics: Convergence of Dual Gap vs J and vs K_U
    # ========================================================
    print("\n--- 3. Running Convergence Diagnostics: Gap vs J and vs K_U ---")
    j_values = [256, 512, 1024, 2048, 4096, 8192, 16384]
    u_vs_j = []
    g_diag = torch.Generator(device=device.type).manual_seed(9999)

    for j_val in j_values:
        u_val, se_val, _, _ = compute_upper_bound(
            simulator, product, policy_paper, k_u=256, j=j_val, generator=g_diag
        )
        u_vs_j.append((u_val, se_val))

    ku_values = [32, 64, 128, 256, 512, 1024]
    u_vs_ku = []
    for ku_val in ku_values:
        u_val, se_val, _, _ = compute_upper_bound(
            simulator, product, policy_paper, k_u=ku_val, j=2048, generator=g_diag
        )
        u_vs_ku.append((u_val, se_val))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Gap vs J
    u_vals_j = [item[0] for item in u_vs_j]
    se_vals_j = [item[1] for item in u_vs_j]
    gaps_j = [u - res_paper["lower_bound"] for u in u_vals_j]

    axes[0].plot(j_values, gaps_j, marker="o", color="#b2182b", lw=2, label=r"Dual Gap $\hat{U}(J) - \hat{L}$")
    axes[0].axhline(0.0, color="gray", linestyle="--", alpha=0.5)
    axes[0].set_xscale("log", base=2)
    axes[0].set_title(r"Dual Gap vs. Inner Continuation Paths $J$ ($K_U=256$)", fontsize=11)
    axes[0].set_xlabel("Number of Inner Paths $J$ (log scale)", fontsize=10)
    axes[0].set_ylabel(r"Bound Gap $\hat{U} - \hat{L}$", fontsize=10)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Gap vs K_U
    u_vals_ku = [item[0] for item in u_vs_ku]
    se_vals_ku = [item[1] for item in u_vs_ku]
    gaps_ku = [u - res_paper["lower_bound"] for u in u_vals_ku]

    axes[1].plot(ku_values, gaps_ku, marker="s", color="#2166ac", lw=2, label=r"Dual Gap $\hat{U}(K_U) - \hat{L}$")
    axes[1].axhline(0.0, color="gray", linestyle="--", alpha=0.5)
    axes[1].set_title(r"Dual Gap vs. Outer Paths $K_U$ ($J=2048$)", fontsize=11)
    axes[1].set_xlabel("Number of Outer Paths $K_U$", fontsize=10)
    axes[1].set_ylabel(r"Bound Gap $\hat{U} - \hat{L}$", fontsize=10)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    diag_path = results_dir / "gap_vs_J_and_KU.png"
    plt.savefig(diag_path, dpi=150)
    plt.close()
    print(f"Convergence diagnostic plot saved to {diag_path}")


if __name__ == "__main__":
    main()
