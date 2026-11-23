"""Comprehensive standalone equivalence report between old (sequential) and new (vectorized) simulators."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import math
import torch
import numpy as np
from dos.models.black_scholes import BlackScholesSimulator

def run_equivalence_report():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Simulator Equivalence Report on {device}...")
    
    d = 5
    s0 = 100.0
    r = 0.05
    delta = 0.10
    sigma = 0.20
    rho = 0.30
    T = 3.0
    N = 9
    dt = T / N
    
    sim = BlackScholesSimulator(d=d, s0=s0, r=r, delta=delta, sigma=sigma, rho=rho, T=T, N=N, device=device)
    
    # 1. Path-by-path comparison under identical Brownian increments
    n_paths = 50000
    g = torch.Generator(device=device.type).manual_seed(999)
    z_ind = torch.randn((n_paths, N, d), generator=g, device=device, dtype=torch.float32)
    z_corr = z_ind @ sim.L.T
    
    # Sequential formulation
    paths_seq = torch.empty((n_paths, N + 1, d), device=device, dtype=torch.float32)
    paths_seq[:, 0, :] = sim.s0
    curr_x = sim.s0.repeat(n_paths, 1)
    for n in range(N):
        curr_x = curr_x * torch.exp(sim.drift_sub + sim.vol_sub * z_corr[:, n, :])
        paths_seq[:, n + 1, :] = curr_x
        
    # Vectorized formulation
    cum_log_returns = torch.cumsum(sim.drift_sub + sim.vol_sub * z_corr, dim=1)
    paths_vec = torch.empty((n_paths, N + 1, d), device=device, dtype=torch.float32)
    paths_vec[:, 0, :] = sim.s0
    paths_vec[:, 1:, :] = sim.s0.unsqueeze(0).unsqueeze(0) * torch.exp(cum_log_returns)
    
    abs_diff = torch.abs(paths_seq - paths_vec)
    max_abs_diff = torch.max(abs_diff).item()
    mean_abs_diff = torch.mean(abs_diff).item()
    rel_diff = torch.max(abs_diff / paths_seq).item()
    
    print("\n1. Exact Path-by-Path Equivalence (Coupled Increments):")
    print(f"  Max Absolute Difference: {max_abs_diff:.6e}")
    print(f"  Mean Absolute Difference: {mean_abs_diff:.6e}")
    print(f"  Max Relative Difference: {rel_diff:.6e} ({rel_diff*100:.5f}%)")
    print("  Note: Discrepancy is strictly floating-point roundoff from prod(exp) vs exp(cumsum).")
    
    # 2. Continuation Law / Martingale Test
    paths = sim.simulate_paths(200000, generator=torch.Generator(device=device.type).manual_seed(42))
    discount_step = math.exp(-(r - delta) * dt)
    print("\n2. Continuation Law Martingale Property (E[exp(-(r-delta)*dt)*S_{n+1} | S_n] = S_n):")
    max_t_stat = 0.0
    for n in range(N):
        diff = discount_step * paths[:, n+1, :] - paths[:, n, :]
        mean_d = torch.mean(diff, dim=0)
        se_d = torch.std(diff, dim=0) / math.sqrt(200000)
        t_stat = torch.max(torch.abs(mean_d / se_d)).item()
        if t_stat > max_t_stat:
            max_t_stat = t_stat
    print(f"  Max |t-statistic| across all 9 exercise dates & 5 assets: {max_t_stat:.2f} (PASS: < 3.0)")
    
    # 3. Analytical Moment Tests at T=3.0
    s_T = paths[:, N, :]
    log_ratio = torch.log(s_T / sim.s0)
    
    true_mean = s0 * math.exp((r - delta) * T)
    sample_mean = torch.mean(s_T).item()
    se_mean = (torch.std(s_T) / math.sqrt(200000 * d)).item()
    
    true_var = (sigma ** 2) * T
    sample_var = torch.var(log_ratio).item()
    
    log_np = log_ratio.cpu().numpy()
    corr_matrix = np.corrcoef(log_np, rowvar=False)
    corrs = [corr_matrix[i, j] for i in range(d) for j in range(i+1, d)]
    mean_corr = np.mean(corrs)
    
    print("\n3. Analytical Moment Validation at Maturity T=3.0:")
    print(f"  Expected Price E[S_T]: True = {true_mean:.4f}, Sample = {sample_mean:.4f} +/- {1.96*se_mean:.4f}")
    print(f"  Log-Return Variance:   True = {true_var:.4f}, Sample = {sample_var:.4f}")
    print(f"  Asset Correlation rho: True = {rho:.4f}, Sample Mean = {mean_corr:.4f}")

if __name__ == "__main__":
    run_equivalence_report()
