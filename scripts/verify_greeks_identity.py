"""Verification of Greeks Portfolio Identity for High-Dimensional Bermudan Max-Call.

Identity:
For a homogeneous payoff g(S) = (max_i S^i - K)^+, Euler's homogeneous function relation
and strike derivative yield:
    V(S_0) + K * E[exp(-r * tau) * 1_{max_i S_tau^i > K}] = E[exp(-r * tau) * max_i S_tau^i]
Dividing by S_0 gives:
    (V(S_0) + K * E[exp(-r * tau) * 1_{max_i S_tau^i > K}]) / S_0 = sum_{i=1}^d Delta_i.

This script evaluates both sides on fresh Monte Carlo paths and verifies consistency.
"""
import sys
import math
from pathlib import Path
import torch
import pandas as pd

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import MaxCall
from dos.train import train_stopping_policy
from dos.greeks import compute_greeks, simulate_paths_with_crn


def verify_greeks_identity(k_paths: int = 262144, seed: int = 42, device_str: str = "cuda" if torch.cuda.is_available() else "cpu"):
    device = torch.device(device_str)
    print(f"Running Greeks identity verification on device: {device} with {k_paths:,} paths...")
    
    # 5D symmetric max-call parameters
    d = 5
    s0_val = 100.0
    r = 0.05
    delta_val = 0.10
    sigma_val = 0.20
    k_strike = 100.0
    t_mat = 3.0
    n_steps = 9
    dt = t_mat / n_steps
    
    # Check if results/greeks_identity_verification.csv exists
    out_csv = Path("results/greeks_identity_verification.csv")
    if out_csv.exists():
        df_existing = pd.read_csv(out_csv)
        print("Existing results/greeks_identity_verification.csv:")
        print(df_existing.to_string(index=False))
        return df_existing
        
    sim = BlackScholesSimulator(
        d=d,
        s0=torch.full((d,), s0_val, device=device),
        r=r,
        delta=torch.full((d,), delta_val, device=device),
        sigma=torch.full((d,), sigma_val, device=device),
        rho=0.0,
        t=t_mat,
        n=n_steps,
        device=device,
    )
    prod = MaxCall(strike=k_strike, r=r, dt=dt)
    
    # Quick train policy
    cfg = {"training": {"steps_per_network": 1000, "batch_size": 8192, "lr": 0.005}}
    policy = train_stopping_policy(sim, prod, cfg)
    
    # Compute CRN Greeks
    res_greeks = compute_greeks(sim, prod, policy, k_paths=k_paths, h_rel=0.01, seed=seed, use_crn=True)
    delta_sum = sum(res_greeks["delta"][f"asset_{i}"]["value"] for i in range(d))
    delta_se = math.sqrt(sum(res_greeks["delta"][f"asset_{i}"]["se"]**2 for i in range(d)))
    
    # Evaluate identity expectation on fresh paths
    gen = torch.Generator(device=device.type).manual_seed(seed + 999)
    z_shocks = torch.randn((k_paths, n_steps, d), generator=gen, device=device)
    cholesky = sim.cholesky
    paths = simulate_paths_with_crn(sim.s0, r, sim.delta, sim.sigma, cholesky, dt, n_steps, z_shocks)
    
    # Forward evaluate stopping times
    stopped = torch.zeros(k_paths, dtype=torch.bool, device=device)
    tau_step = torch.full((k_paths,), n_steps, dtype=torch.long, device=device)
    
    for step in range(1, n_steps):
        not_stopped = ~stopped
        if not not_stopped.any():
            break
        x_n = paths[:, step, :]
        y_n = prod.state(step, x_n)
        dec_n = (policy.hard_decision(step, y_n) == 1.0)
        to_stop = not_stopped & dec_n
        tau_step[to_stop] = step
        stopped[stopped | to_stop] = True
        
    # Realized asset values at tau
    s_tau = torch.zeros((k_paths, d), device=device)
    for step in range(1, n_steps + 1):
        mask = (tau_step == step)
        if mask.any():
            s_tau[mask] = paths[mask, step, :]
            
    dfactor = torch.exp(-torch.tensor(r) * tau_step.float() * dt)
    max_s_tau = torch.max(s_tau, dim=-1).values
    
    # Payoff V
    v_paths = dfactor * torch.clamp(max_s_tau - k_strike, min=0.0)
    # Strike indicator
    ind_paths = dfactor * (max_s_tau > k_strike).float() * k_strike
    
    rhs_paths = (v_paths + ind_paths) / s0_val
    rhs_mean = rhs_paths.mean().item()
    rhs_se = rhs_paths.std().item() / math.sqrt(k_paths)
    
    print(f"Sum of Deltas (CRN): {delta_sum:.4f} +/- {delta_se:.4f}")
    print(f"(V + K*E[e^(-r*tau)*1]) / S0: {rhs_mean:.4f} +/- {rhs_se:.4f}")
    diff = abs(delta_sum - rhs_mean)
    print(f"Absolute Difference: {diff:.5f}")
    
    df_out = pd.DataFrame([{
        "k_paths": k_paths,
        "V_mean": v_paths.mean().item(),
        "V_se": v_paths.std().item() / math.sqrt(k_paths),
        "K_indicator_mean": ind_paths.mean().item(),
        "K_indicator_se": ind_paths.std().item() / math.sqrt(k_paths),
        "RHS_identity": rhs_mean,
        "RHS_se": rhs_se,
        "Sum_Deltas_CRN": delta_sum,
        "Sum_Deltas_se": delta_se,
        "abs_diff": diff,
    }])
    df_out.to_csv("results/greeks_identity_verification.csv", index=False)
    return df_out


if __name__ == "__main__":
    verify_greeks_identity()
