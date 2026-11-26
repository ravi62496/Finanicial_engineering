import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import math
import time
import torch
import pandas as pd

from dos.config.loader import resolve_device
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.train import train_stopping_policy
from dos.greeks import compute_greeks

device = resolve_device("auto")
d = 5
s0 = 100.0
r = 0.05
delta = 0.10
sigma = 0.20
rho = 0.0
T = 3.0
N = 9
K = 100.0

sim = BlackScholesSimulator(d=d, s0=s0, r=r, delta=delta, sigma=sigma, rho=rho, T=T, N=N, device=device)
prod = BermudanMaxCall(d=d, K=K, r=r, T=T, N=N)

# Train standard policy
cfg = {
    "training": {
        "steps_per_network": 1000,
        "batch_size": 8192,
        "lr": 0.001,
        "warm_start": True,
        "lr_decay": True,
    }
}
g_tr = torch.Generator(device=device.type).manual_seed(1001)
policy = train_stopping_policy(sim, prod, cfg, train_generator=g_tr)

# 1. Compute Deltas via CRN (262,144 paths)
k_paths = 262144
print("Computing Deltas via CRN...")
greeks_res = compute_greeks(sim, prod, policy, k_paths=k_paths, h_rel=0.01, seed=42, use_crn=True)

delta_vals = [greeks_res["delta"][f"asset_{i}"]["value"] for i in range(d)]
delta_ses = [greeks_res["delta"][f"asset_{i}"]["se"] for i in range(d)]

sum_delta = sum(delta_vals)
# For independent delta estimates across assets: sqrt(sum(se^2))
# Or sample SE of the sum if coupled:
se_sum_delta = math.sqrt(sum(s**2 for s in delta_ses))

print(f"CRN Deltas: {[round(x, 4) for x in delta_vals]}")
print(f"Sum of Deltas: {sum_delta:.4f} (SE = {se_sum_delta:.5f})")

# 2. Evaluate K * E[exp(-r * tau) * 1{max S_tau > K}] on fresh simulation paths
print(f"Evaluating K * E[exp(-r * tau) * 1{{max S_tau > K}}] on {k_paths} fresh paths...")
gen_fresh = torch.Generator(device=device.type).manual_seed(99999)

chunk_size = 131072
n_chunks = k_paths // chunk_size

v_list = []
k_ind_list = []
z_list = []

dt = T / N

for _ in range(n_chunks):
    paths = sim.simulate_paths(chunk_size, generator=gen_fresh)
    # paths shape: (chunk_size, N + 1, d)
    stopped = torch.zeros(chunk_size, dtype=torch.bool, device=device)
    tau = torch.full((chunk_size,), N, dtype=torch.long, device=device)
    
    for n in range(1, N):
        not_stopped = ~stopped
        if not not_stopped.any():
            break
        x_n = paths[:, n, :]
        y_n = prod.state(n, x_n)
        dec_n = (policy.hard_decision(n, y_n) == 1.0)
        to_stop = not_stopped & dec_n
        if to_stop.any():
            stopped[to_stop] = True
            tau[to_stop] = n
            
    # Compute discounted payoff and indicator at stopping time tau
    # t_tau = tau * dt
    t_tau = tau.float() * dt
    disc = torch.exp(-r * t_tau)
    
    # Gather S_tau
    batch_idx = torch.arange(chunk_size, device=device)
    s_tau = paths[batch_idx, tau, :]  # (chunk_size, d)
    max_s_tau, _ = torch.max(s_tau, dim=-1)
    
    in_the_money = (max_s_tau > K).float()
    payoff_tau = torch.clamp(max_s_tau - K, min=0.0)
    
    disc_payoff = disc * payoff_tau
    disc_indicator = disc * in_the_money
    k_term = K * disc_indicator
    
    z_batch = (disc_payoff + k_term) / s0
    
    v_list.append(disc_payoff)
    k_ind_list.append(k_term)
    z_list.append(z_batch)

v_all = torch.cat(v_list)
k_ind_all = torch.cat(k_ind_list)
z_all = torch.cat(z_list)

v_mean = v_all.mean().item()
v_se = v_all.std().item() / math.sqrt(k_paths)

k_ind_mean = k_ind_all.mean().item()
k_ind_se = k_ind_all.std().item() / math.sqrt(k_paths)

z_mean = z_all.mean().item()
z_se = z_all.std().item() / math.sqrt(k_paths)

print("\n=== GREEKS IDENTITY VERIFICATION RESULTS ===")
print(f"Option Value V:                       {v_mean:.4f} (SE = {v_se:.4f})")
print(f"K * E[exp(-r * tau) * 1{{max S > K}}]:   {k_ind_mean:.4f} (SE = {k_ind_se:.4f})")
print(f"RHS = (V + K * E[...]) / S0:          {z_mean:.4f} (SE = {z_se:.5f})")
print(f"LHS = Sum of Deltas (CRN):            {sum_delta:.4f} (SE = {se_sum_delta:.5f})")
print(f"Absolute Difference |LHS - RHS|:      {abs(sum_delta - z_mean):.5f}")
print(f"Diff in standard errors:              {abs(sum_delta - z_mean) / math.sqrt(z_se**2 + se_sum_delta**2):.2f} sigma")

df_out = pd.DataFrame([{
    "k_paths": k_paths,
    "V_mean": round(v_mean, 4),
    "V_se": round(v_se, 4),
    "K_indicator_mean": round(k_ind_mean, 4),
    "K_indicator_se": round(k_ind_se, 4),
    "RHS_identity": round(z_mean, 4),
    "RHS_se": round(z_se, 5),
    "Sum_Deltas_CRN": round(sum_delta, 4),
    "Sum_Deltas_se": round(se_sum_delta, 5),
    "abs_diff": round(abs(sum_delta - z_mean), 5),
}])
df_out.to_csv("results/greeks_identity_verification.csv", index=False)
print("Saved to results/greeks_identity_verification.csv")
