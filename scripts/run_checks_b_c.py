"""Script to generate exact numeric outputs for tests (b) and log-log gap vs J fit (c)."""
import time
import math
import numpy as np
import matplotlib.pyplot as plt
import torch

from dos.config.loader import resolve_device, create_generators
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.products.american_put import BermudanPut1D
from dos.benchmarks.binomial_1d import price_bermudan_put_binomial
from dos.train import train_stopping_policy, TrainedPolicy
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval


def run_checks_b_and_c():
    device = resolve_device("auto")
    print(f"Device: {device}")

    # =========================================================
    # Part (b) - Exact numeric outputs for Test (2), Test (4), Toy min
    # =========================================================
    print("--- Part (b): Exact Numeric Outputs for Test 2, Test 4, and Toy min ---")
    
    # 1. Test (2): 1D Bermudan put
    s0_1d, K_1d, r_1d, delta_1d, sigma_1d, T_1d, N_1d = 100.0, 100.0, 0.05, 0.0, 0.20, 1.0, 10
    sim_1d = BlackScholesSimulator(d=1, s0=s0_1d, r=r_1d, delta=delta_1d, sigma=sigma_1d, rho=0.0, T=T_1d, N=N_1d, device=device)
    prod_1d = BermudanPut1D(K=K_1d, r=r_1d, T=T_1d, N=N_1d)
    
    # Binomial tree price (M=5000)
    tree_price = price_bermudan_put_binomial(s0=s0_1d, K=K_1d, r=r_1d, delta=delta_1d, sigma=sigma_1d, T=T_1d, N=N_1d, M_total=5000)
    
    cfg_1d = {
        "training": {"steps_per_network": 150, "batch_size": 2048, "lr": 0.001, "hidden_dims": [32]},
        "lower_bound": {"k_l": 50000, "batch_size": 10000},
        "upper_bound": {"k_u": 256, "j": 1024, "chunk_outer": 32, "chunk_inner": 256},
        "seeds": {"train": 123, "lower_bound": 456, "upper_bound": 789}
    }
    g_t, g_l, g_u = create_generators(cfg_1d["seeds"], device)
    pol_1d = train_stopping_policy(sim_1d, prod_1d, cfg_1d, train_generator=g_t)
    low_1d = compute_lower_bound(sim_1d, prod_1d, pol_1d, k_l=50000, generator=g_l)
    upp_1d = compute_upper_bound(sim_1d, prod_1d, pol_1d, k_u=256, j=1024, generator=g_u)
    ci_1d = compute_confidence_interval(low_1d, upp_1d, sense="max")
    
    print(f"Test (2) 1D Bermudan Put:")
    print(f"  Settings: s0={s0_1d}, K={K_1d}, r={r_1d}, delta={delta_1d}, sigma={sigma_1d}, T={T_1d}, N={N_1d}")
    print(f"  Binomial Tree Price (M=5000): {tree_price:.4f}")
    print(f"  DOS L_hat: {ci_1d['lower_bound']:.4f} (SE={ci_1d['se_lower']:.4f})")
    print(f"  DOS U_hat: {ci_1d['upper_bound']:.4f} (SE={ci_1d['se_upper']:.4f})")
    print(f"  DOS 95% CI: [{ci_1d['ci_95'][0]:.4f}, {ci_1d['ci_95'][1]:.4f}]")
    print(f"  Tree price inside CI? {ci_1d['ci_95'][0] <= tree_price <= ci_1d['ci_95'][1]}")

    # 2. Test (4): Never-exercise policy vs European price
    sim_d2 = BlackScholesSimulator(d=2, s0=100.0, r=0.05, delta=0.10, sigma=0.20, rho=0.0, T=3.0, N=9, device=device)
    prod_d2 = BermudanMaxCall(d=2, K=100.0, r=0.05, T=3.0, N=9)
    
    class NeverStopPolicy(TrainedPolicy):
        def __init__(self):
            super().__init__(networks={}, f0=0, c0_hat=10.0, g0=0.0, loss_history={}, gap_history={}, training_time=0.0, sense="max")
        def hard_decision(self, n: int, y: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
            batch_shape = y.shape[:-1]
            if n < 9:
                return torch.zeros(batch_shape, device=y.device, dtype=y.dtype)
            return torch.ones(batch_shape, device=y.device, dtype=y.dtype)

    never_pol = NeverStopPolicy()
    g_never = torch.Generator(device=device.type).manual_seed(2026)
    upp_never = compute_upper_bound(sim_d2, prod_d2, never_pol, k_u=128, j=512, generator=g_never)
    print(f"\nTest (4) Never-Exercise Policy vs European Max-Call:")
    print(f"  European Max-Call Reference Price: ~11.1927")
    print(f"  Never-Exercise Dual U_hat: {upp_never[0]:.4f} (SE={upp_never[1]:.4f})")
    print(f"  U_hat >= European? {upp_never[0] >= 11.1927 - 0.2}")

    # 3. Toy problem for sense="min"
    low_toy = (100.0, 0.5, 1.0)
    upp_toy = (95.0, 0.4, 2.0, 1024)
    ci_toy = compute_confidence_interval(low_toy, upp_toy, sense="min")
    print(f"\nToy Problem for sense='min':")
    print(f"  Inputs: Policy Upper Bound = 100.0 (SE=0.5), Dual Lower Bound = 95.0 (SE=0.4)")
    print(f"  Resolved Lower Bound: {ci_toy['lower_bound']:.4f}")
    print(f"  Resolved Upper Bound: {ci_toy['upper_bound']:.4f}")
    print(f"  Resolved Point Estimate: {ci_toy['point_estimate']:.4f}")
    print(f"  Resolved 95% CI: [{ci_toy['ci_95'][0]:.4f}, {ci_toy['ci_95'][1]:.4f}]")

    # =========================================================
    # Part (c) - Log-Log Gap vs J fit with J in {256, 1024, 4096, 16384}
    # =========================================================
    print("\n--- Part (c): Fitting Log-Log Gap vs J ---")
    # Train a quick well-converged policy on d=2 (500 steps, batch 4096)
    cfg_paper_fast = {
        "training": {"steps_per_network": 600, "batch_size": 4096, "lr": 0.001},
        "seeds": {"train": 1001, "lower_bound": 2002, "upper_bound": 3003}
    }
    g_train, g_lower, g_upper = create_generators(cfg_paper_fast["seeds"], device)
    pol_d2 = train_stopping_policy(sim_d2, prod_d2, cfg_paper_fast, train_generator=g_train)
    
    # Accurate lower bound reference
    low_res = compute_lower_bound(sim_d2, prod_d2, pol_d2, k_l=200000, generator=g_lower)
    l_ref = low_res[0]
    print(f"Reference L_hat for gap: {l_ref:.4f}")

    j_targets = [256, 1024, 4096, 16384]
    gaps = []
    u_vals = []
    k_u_diag = 256

    for j_val in j_targets:
        gen_j = torch.Generator(device=device.type).manual_seed(9999)
        u_val, se_val, _, _ = compute_upper_bound(sim_d2, prod_d2, pol_d2, k_u=k_u_diag, j=j_val, generator=gen_j)
        gap = max(1e-4, u_val - l_ref)
        u_vals.append(u_val)
        gaps.append(gap)
        print(f"  J = {j_val:<5}: U_hat = {u_val:.4f}, gap = {gap:.4f}")

    # Log-log linear regression: log10(gap) = alpha * log10(J) + beta
    log_j = np.log10(j_targets)
    log_gap = np.log10(gaps)
    slope, intercept = np.polyfit(log_j, log_gap, 1)
    print(f"Fitted log-log regression: log10(gap) = {slope:.4f} * log10(J) + {intercept:.4f}")
    print(f"Measured convergence rate: gap proportional to J^({slope:.4f})")

    # Plot
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(j_targets, gaps, color="firebrick", s=50, zorder=3, label="Empirical Gaps")
    j_fit = np.logspace(np.log10(200), np.log10(20000), 100)
    gap_fit = 10 ** (slope * np.log10(j_fit) + intercept)
    ax.plot(j_fit, gap_fit, "b--", lw=1.8, label=f"Fit: Gap ~ J^({slope:.2f})")
    
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(rf"Log-Log Convergence of Dual Gap vs. $J$ (Slope = {slope:.2f})", fontsize=12)
    ax.set_xlabel("Inner Continuation Paths $J$ (log scale)", fontsize=11)
    ax.set_ylabel(r"Dual Gap $\hat{U}(J) - \hat{L}$ (log scale)", fontsize=11)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig("results/loglog_gap_vs_J.png", dpi=150)
    plt.close()
    print("Log-log plot saved to results/loglog_gap_vs_J.png")


if __name__ == "__main__":
    run_checks_b_and_c()
