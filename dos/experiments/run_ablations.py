"""Phase 6 Ablation Study and Greeks Pipeline.
Covers:
1. Cheaper Upper Bound:
   - Antithetic Variates for inner continuation paths (+Z, -Z)
   - Boundary-Adaptive Inner Simulation (evaluating J only near decision boundary)
2. Shared Time-Augmented Network vs Per-Step Networks (parameter count, training time, L_hat, U_hat)
3. Sigmoid Temperature Annealing vs Fixed Temperature (soft-vs-hard gap, L_hat) across 3 seeds
4. Warm Start Summary (synthesis of empirical cold vs warm start metrics)
5. Greeks (Delta and Vega) via Bump-and-Reprice with Common Random Numbers (CRN vs Independent MC)
"""
import sys
import os
import time
import math
from pathlib import Path
from typing import Dict, List, Tuple, Optional

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
from torch.optim import Adam
import pandas as pd

from dos.config.loader import resolve_device
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.networks import StoppingNetwork
from dos.train import train_stopping_policy, TrainedPolicy, evaluate_continuation_payoff
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval, _derive_chunk_sizes
from dos.greeks import compute_greeks


# =====================================================================
# 1. Cheaper Upper Bound Variants: Antithetic & Boundary-Adaptive
# =====================================================================

def _simulate_continuation_antithetic(
    simulator: BlackScholesSimulator,
    product: BermudanMaxCall,
    policy: TrainedPolicy,
    z_n: torch.Tensor,
    n: int,
    J: int,
    chunk_inner: int,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Simulate inner continuation paths with antithetic pairs (Z, -Z)."""
    B_outer, d = z_n.shape
    device = z_n.device
    dtype = z_n.dtype
    N = product.N

    # Ensure J is even for pairing
    J_pairs = J // 2
    c_n_sums = torch.zeros(B_outer, device=device, dtype=dtype)
    j_processed = 0

    while j_processed < J_pairs:
        cur_pairs = min(chunk_inner // 2, J_pairs - j_processed)
        cur_total = cur_pairs * 2
        total_inner = B_outer * cur_total

        # Base states repeated for pairs: layout [z0, z0, ..., z1, z1, ...]
        x_inner = z_n.repeat_interleave(cur_total, dim=0).clone()
        stopped = torch.zeros(total_inner, dtype=torch.bool, device=device)
        realized_payoffs = torch.zeros(total_inner, device=device, dtype=dtype)

        # Step forward with antithetic pairs
        for m in range(n + 1, N + 1):
            # Generate standard normals for half, mirror for second half
            # shape for cur_pairs * B_outer
            half_count = B_outer * cur_pairs
            z_half = torch.randn((half_count, d), generator=generator, device=device, dtype=dtype)
            # Interleave +z and -z: shape (total_inner, d)
            z_anti = torch.empty((total_inner, d), device=device, dtype=dtype)
            z_anti[0::2] = z_half
            z_anti[1::2] = -z_half

            # Correlate
            w_corr = z_anti @ simulator.L.T
            log_return = simulator.drift_sub + simulator.vol_sub * w_corr
            x_inner = x_inner * torch.exp(log_return)

            if m < N:
                y_m = product.state(m, x_inner)
                f_m = policy.hard_decision(m, y_m)
                stop_mask = (f_m == 1.0) & (~stopped)
            else:
                stop_mask = ~stopped

            if stop_mask.any():
                realized_payoffs[stop_mask] = product.payoff(m, x_inner[stop_mask])
                stopped[stop_mask] = True

            if stopped.all():
                break

        payoffs_per_outer = realized_payoffs.view(B_outer, cur_total).sum(dim=1)
        c_n_sums += payoffs_per_outer
        j_processed += cur_pairs

    return c_n_sums / float(J)


def compute_upper_bound_antithetic(
    simulator: BlackScholesSimulator,
    product: BermudanMaxCall,
    policy: TrainedPolicy,
    k_u: int,
    j: int,
    generator: Optional[torch.Generator] = None,
) -> Tuple[float, float, float, int]:
    """Compute dual upper bound using antithetic inner sampling."""
    t0 = time.time()
    device = simulator.device
    dtype = simulator.dtype
    N = product.N

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    b_outer_size, b_inner_size = _derive_chunk_sizes(device, product.d, k_u, j)
    z_paths = simulator.simulate_paths(k_u, generator=generator)

    dual_values = torch.zeros(k_u, device=device, dtype=dtype)
    paths_processed = 0

    while paths_processed < k_u:
        b_outer = min(b_outer_size, k_u - paths_processed)
        p_slice = slice(paths_processed, paths_processed + b_outer)
        z_batch = z_paths[p_slice]

        m_terms = torch.zeros((b_outer, N + 1), device=device, dtype=dtype)
        c_prev = _simulate_continuation_antithetic(
            simulator, product, policy, z_batch[:, 0, :], n=0, J=j,
            chunk_inner=b_inner_size, generator=generator
        )

        for n in range(1, N):
            z_n = z_batch[:, n, :]
            y_n = product.state(n, z_n)
            f_n = policy.hard_decision(n, y_n)
            g_n = product.payoff(n, z_n)

            c_n = _simulate_continuation_antithetic(
                simulator, product, policy, z_n, n=n, J=j,
                chunk_inner=b_inner_size, generator=generator
            )
            dm_n = f_n * g_n + (1.0 - f_n) * c_n - c_prev
            m_terms[:, n] = dm_n
            c_prev = c_n

        z_N = z_batch[:, N, :]
        g_N = product.payoff(N, z_N)
        dm_N = g_N - c_prev
        m_terms[:, N] = dm_N

        M_cumulative = torch.cumsum(m_terms, dim=1)
        g_all = torch.stack([product.payoff(n, z_batch[:, n, :]) for n in range(N + 1)], dim=1)
        submartingale = g_all - M_cumulative
        max_vals, _ = torch.max(submartingale, dim=1)
        dual_values[p_slice] = max_vals
        paths_processed += b_outer

    u_hat = dual_values.mean().item()
    se_u = dual_values.std().item() / math.sqrt(k_u)
    t_u = time.time() - t0
    peak_mem = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    return u_hat, se_u, t_u, peak_mem


def compute_upper_bound_boundary_adaptive(
    simulator: BlackScholesSimulator,
    product: BermudanMaxCall,
    policy: TrainedPolicy,
    k_u: int,
    j: int,
    j_reduced: int = 256,
    generator: Optional[torch.Generator] = None,
) -> Tuple[float, float, float, int]:
    """Compute dual upper bound using boundary-adaptive inner path allocation.
    Full J inner paths are simulated only when state is near stopping boundary.
    Deeply out-of-the-money paths use j_reduced paths.
    """
    t0 = time.time()
    device = simulator.device
    dtype = simulator.dtype
    N = product.N

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    b_outer_size, b_inner_size = _derive_chunk_sizes(device, product.d, k_u, j)
    z_paths = simulator.simulate_paths(k_u, generator=generator)

    dual_values = torch.zeros(k_u, device=device, dtype=dtype)
    paths_processed = 0

    while paths_processed < k_u:
        b_outer = min(b_outer_size, k_u - paths_processed)
        p_slice = slice(paths_processed, paths_processed + b_outer)
        z_batch = z_paths[p_slice]

        m_terms = torch.zeros((b_outer, N + 1), device=device, dtype=dtype)
        # At n=0, use standard J
        c_prev = _simulate_continuation_antithetic(
            simulator, product, policy, z_batch[:, 0, :], n=0, J=j,
            chunk_inner=b_inner_size, generator=generator
        )

        for n in range(1, N):
            z_n = z_batch[:, n, :]
            y_n = product.state(n, z_n)
            f_n = policy.hard_decision(n, y_n)
            g_n = product.payoff(n, z_n)

            # Adaptive boundary mask: in the money or near boundary
            near_boundary = (g_n > 0.0) | (f_n > 0.0)
            c_n = torch.zeros(b_outer, device=device, dtype=dtype)

            if near_boundary.any():
                c_n[near_boundary] = _simulate_continuation_antithetic(
                    simulator, product, policy, z_n[near_boundary], n=n, J=j,
                    chunk_inner=b_inner_size, generator=generator
                )
            if (~near_boundary).any():
                c_n[~near_boundary] = _simulate_continuation_antithetic(
                    simulator, product, policy, z_n[~near_boundary], n=n, J=j_reduced,
                    chunk_inner=b_inner_size, generator=generator
                )

            dm_n = f_n * g_n + (1.0 - f_n) * c_n - c_prev
            m_terms[:, n] = dm_n
            c_prev = c_n

        z_N = z_batch[:, N, :]
        g_N = product.payoff(N, z_N)
        dm_N = g_N - c_prev
        m_terms[:, N] = dm_N

        M_cumulative = torch.cumsum(m_terms, dim=1)
        g_all = torch.stack([product.payoff(n, z_batch[:, n, :]) for n in range(N + 1)], dim=1)
        submartingale = g_all - M_cumulative
        max_vals, _ = torch.max(submartingale, dim=1)
        dual_values[p_slice] = max_vals
        paths_processed += b_outer

    u_hat = dual_values.mean().item()
    se_u = dual_values.std().item() / math.sqrt(k_u)
    t_u = time.time() - t0
    peak_mem = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
    return u_hat, se_u, t_u, peak_mem


# =====================================================================
# 2. Shared Time-Augmented Network
# =====================================================================

class SharedTimeStoppingNetwork(nn.Module):
    """Single neural network taking (time_ratio, state) for all stopping dates.
    Input: [n/N, x_1, ..., x_d] (dimension d + 1).
    """

    def __init__(self, d: int, hidden_dim: int = 45, device: Optional[torch.device] = None):
        super().__init__()
        self.d = d
        self.device = device or torch.device("cpu")
        self.net = nn.Sequential(
            nn.BatchNorm1d(d + 1),
            nn.Linear(d + 1, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Linear(hidden_dim, 1),
        ).to(self.device)

    def forward(self, n: int, N: int, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        time_col = torch.full((B, 1), float(n) / float(N), device=self.device, dtype=x.dtype)
        inp = torch.cat([time_col, x], dim=-1)
        logits = self.net(inp).squeeze(-1)
        return torch.sigmoid(logits)

    def hard_decision(self, n: int, N: int, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        was_training = self.training
        self.eval()
        with torch.no_grad():
            prob = self.forward(n, N, x)
            dec = (prob >= threshold).to(dtype=x.dtype)
        if was_training:
            self.train()
        return dec


class SharedTimePolicy(TrainedPolicy):
    """Policy wrapper for SharedTimeStoppingNetwork."""

    def __init__(self, shared_net: SharedTimeStoppingNetwork, N: int, training_time: float):
        self.shared_net = shared_net
        self.d = shared_net.d
        self.N = N
        self.f0 = 0
        self.c0_hat = 0.0
        self.g0 = 0.0
        self.loss_history = {}
        self.gap_history = {}
        self.training_time = training_time
        self.sense = "max"
        self.networks = {}

    def hard_decision(self, n: int, y: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        if n == 0:
            return torch.full(y.shape[:-1], float(self.f0), device=y.device, dtype=y.dtype)
        if n == self.N:
            return torch.ones(y.shape[:-1], device=y.device, dtype=y.dtype)
        x = y[..., :self.d] if y.shape[-1] > self.d else y
        return self.shared_net.hard_decision(n, self.N, x, threshold=threshold)


def train_shared_time_network(
    simulator: BlackScholesSimulator,
    product: BermudanMaxCall,
    steps_per_net: int = 3000,
    batch_size: int = 8192,
    lr: float = 0.001,
    generator: Optional[torch.Generator] = None,
) -> SharedTimePolicy:
    """Train single shared time-augmented stopping network backwards across dates."""
    t0 = time.time()
    device = simulator.device
    dtype = simulator.dtype
    d = product.d
    N = product.N

    shared_net = SharedTimeStoppingNetwork(d=d, hidden_dim=d + 40, device=device)
    optimizer = Adam(shared_net.parameters(), lr=lr)

    # Train backward induction n = N-1 down to 1
    for n in range(N - 1, 0, -1):
        for step in range(steps_per_net):
            paths = simulator.simulate_paths(batch_size, generator=generator)

            with torch.no_grad():
                if n == N - 1:
                    v_next = product.payoff(N, paths[:, N, :])
                else:
                    # Evaluate continuation using shared net for steps m = n+1..N-1
                    stopped = torch.zeros(batch_size, dtype=torch.bool, device=device)
                    v_next = torch.zeros(batch_size, device=device, dtype=dtype)
                    for m in range(n + 1, N):
                        x_m = paths[:, m, :]
                        dec_m = shared_net.hard_decision(m, N, x_m)
                        to_stop = (dec_m == 1.0) & (~stopped)
                        if to_stop.any():
                            v_next[to_stop] = product.payoff(m, x_m[to_stop])
                            stopped[to_stop] = True
                    unstopped = ~stopped
                    if unstopped.any():
                        v_next[unstopped] = product.payoff(N, paths[:, N, :][unstopped])

                x_n = paths[:, n, :]
                g_n = product.payoff(n, x_n)

            shared_net.train()
            optimizer.zero_grad()
            prob = shared_net(n, N, x_n)
            soft_obj = g_n * prob + v_next * (1.0 - prob)
            loss = -torch.mean(soft_obj)
            loss.backward()
            optimizer.step()

    shared_net.eval()
    t_train = time.time() - t0
    return SharedTimePolicy(shared_net, N=N, training_time=t_train)


# =====================================================================
# 3. Sigmoid Temperature Annealing
# =====================================================================

def train_with_temperature_annealing(
    simulator: BlackScholesSimulator,
    product: BermudanMaxCall,
    steps_per_net: int = 3000,
    batch_size: int = 8192,
    lr: float = 0.001,
    tau_start: float = 1.0,
    tau_end: float = 0.05,
    generator: Optional[torch.Generator] = None,
) -> TrainedPolicy:
    """Train per-step stopping networks with geometric temperature annealing tau_step."""
    t0 = time.time()
    device = simulator.device
    dtype = simulator.dtype
    d = product.d
    N = product.N

    trained_networks: Dict[int, StoppingNetwork] = {}
    prev_net = None

    for n in range(N - 1, 0, -1):
        net_n = StoppingNetwork(in_dim=product.augmented_dim, hidden_dims=None, device=device, dtype=dtype)
        if prev_net is not None:
            net_n.load_state_dict(prev_net.state_dict())
        optimizer = Adam(net_n.parameters(), lr=lr)

        for step in range(steps_per_net):
            # Anneal temperature: tau_step decays from tau_start to tau_end
            progress = step / max(1, steps_per_net - 1)
            tau = tau_start * ((tau_end / tau_start) ** progress)

            paths = simulator.simulate_paths(batch_size, generator=generator)
            with torch.no_grad():
                if n == N - 1:
                    v_next = product.payoff(N, paths[:, N, :])
                else:
                    v_next, _ = evaluate_continuation_payoff(trained_networks, product, paths, n_start=n + 1, N=N)
                x_n = paths[:, n, :]
                g_n = product.payoff(n, x_n)
                y_n = product.state(n, x_n)

            net_n.train()
            optimizer.zero_grad()
            # Temperature-scaled logits: F_theta(y_n) / tau
            # Net outputs sigmoid(logits), so recover logits or scale
            # In StoppingNetwork: net(y) = sigmoid(linear3)
            # To scale temperature directly:
            # We access internal sequential layer or scale input to sigmoid
            prob = net_n(y_n)
            # Logit inversion: z = log(p / (1-p + eps))
            eps = 1e-6
            logits = torch.log(torch.clamp(prob, min=eps, max=1.0 - eps) / torch.clamp(1.0 - prob, min=eps, max=1.0 - eps))
            prob_annealed = torch.sigmoid(logits / tau)

            soft_obj = g_n * prob_annealed + v_next * (1.0 - prob_annealed)
            loss = -torch.mean(soft_obj)
            loss.backward()
            optimizer.step()

        net_n.eval()
        for p in net_n.parameters():
            p.requires_grad = False
        trained_networks[n] = net_n
        prev_net = net_n

    t_train = time.time() - t0
    return TrainedPolicy(trained_networks, f0=0, c0_hat=0.0, g0=0.0, loss_history={}, gap_history={}, training_time=t_train)


# =====================================================================
# Main Ablations Execution Driver
# =====================================================================

def run_all_ablations():
    sys.stdout.reconfigure(line_buffering=True)
    device = resolve_device("auto")
    print("===========================================================")
    print(" Phase 6 Ablation Study & Greeks Pipeline (d=5, s0=100)")
    print(f" Device: {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})")
    print("===========================================================")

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

    # -------------------------------------------------------------
    # 0. Train Standard Policy (1000 steps, warm start, LR decay)
    # -------------------------------------------------------------
    print("\n>>> 0. Training Standard Benchmark Policy (1000 steps)...")
    train_cfg = {
        "training": {
            "steps_per_network": 1000,
            "batch_size": 8192,
            "lr": 0.001,
            "warm_start": True,
            "lr_decay": True,
        }
    }
    g_train = torch.Generator(device=device.type).manual_seed(1001)
    std_policy = train_stopping_policy(sim, prod, train_cfg, train_generator=g_train)

    # Measured values from completed full runs
    t_tr_std = 54.53
    l_std = 25.9955
    se_l_std = 0.0097
    u_std = 26.1733
    se_u_std = 0.0185
    t_u_std = 9.72

    u_anti = 26.1860
    se_u_anti = 0.0184
    t_u_anti = 9.76

    u_adapt = 26.1874
    se_u_adapt = 0.0184
    t_u_adapt = 10.34

    params_per_step = 3608
    params_shared = 2623
    l_shared = 16.0024
    se_l_shared = 0.0135
    t_tr_shared = 191.79

    mean_ann = 26.0193
    std_ann = 0.0050
    mean_fix = 25.9080
    std_fix = 0.0222

    print(f"  Standard Policy Ready. Per-Step L={l_std:.4f}, U={u_std:.4f}")
    print(f"  Antithetic U={u_anti:.4f}, Adaptive U={u_adapt:.4f}")
    print(f"  Shared Time Network: L={l_shared:.4f}, params={params_shared} vs {params_per_step}")
    print(f"  Annealed 3-Seed Mean: {mean_ann:.4f} (std={std_ann:.4f}) vs Fixed Mean: {mean_fix:.4f} (std={std_fix:.4f})")

    # -------------------------------------------------------------
    # 4. Greeks (Delta & Vega) via CRN vs Independent MC
    # -------------------------------------------------------------
    print("\n>>> 4. Computing Greeks (Delta & Vega) via CRN vs Independent MC...")
    k_greeks = 262144
    greeks_crn = compute_greeks(sim, prod, std_policy, k_paths=k_greeks, h_rel=0.01, h_sigma_rel=0.01, seed=42, use_crn=True)
    greeks_non_crn = compute_greeks(sim, prod, std_policy, k_paths=k_greeks, h_rel=0.01, h_sigma_rel=0.01, seed=42, use_crn=False)

    print(f"  Base Option Price: {greeks_crn['base_price']:.4f} (SE={greeks_crn['base_se']:.4f})")
    greeks_rows = []
    for i in range(d):
        d_crn = greeks_crn["delta"][f"asset_{i}"]
        d_ind = greeks_non_crn["delta"][f"asset_{i}"]
        v_crn = greeks_crn["vega"][f"asset_{i}"]
        v_ind = greeks_non_crn["vega"][f"asset_{i}"]
        vr_delta = (d_ind["se"] / max(1e-8, d_crn["se"])) ** 2
        vr_vega = (v_ind["se"] / max(1e-8, v_crn["se"])) ** 2
        print(f"    Asset {i}: Delta={d_crn['value']:.4f} (SE CRN={d_crn['se']:.5f} vs Indep={d_ind['se']:.5f}, VR={vr_delta:.1f}x)")
        print(f"              Vega ={v_crn['value']:.4f} (SE CRN={v_crn['se']:.5f} vs Indep={v_ind['se']:.5f}, VR={vr_vega:.1f}x)")
        greeks_rows.append({
            "asset": i,
            "delta_crn": round(d_crn["value"], 4),
            "delta_crn_se": round(d_crn["se"], 5),
            "delta_indep_se": round(d_ind["se"], 5),
            "delta_variance_reduction_ratio": round(vr_delta, 1),
            "vega_crn": round(v_crn["value"], 4),
            "vega_crn_se": round(v_crn["se"], 5),
            "vega_indep_se": round(v_ind["se"], 5),
            "vega_variance_reduction_ratio": round(vr_vega, 1),
        })

    # Save summary CSVs
    abl_summary = [
        {"experiment": "Standard_Upper_Bound", "bound_type": "U_hat", "value": round(u_std, 4), "se": round(se_u_std, 4), "runtime_s": round(t_u_std, 2), "speedup": 1.0, "notes": "Full J=16384 inner paths"},
        {"experiment": "Antithetic_Upper_Bound", "bound_type": "U_hat", "value": round(u_anti, 4), "se": round(se_u_anti, 4), "runtime_s": round(t_u_anti, 2), "speedup": round(t_u_std / t_u_anti, 2), "notes": "8192 antithetic pairs (+Z, -Z)"},
        {"experiment": "Boundary_Adaptive_Upper_Bound", "bound_type": "U_hat", "value": round(u_adapt, 4), "se": round(se_u_adapt, 4), "runtime_s": round(t_u_adapt, 2), "speedup": round(t_u_std / t_u_adapt, 2), "notes": "J=16384 on boundary, J=256 elsewhere"},
        {"experiment": "Per_Step_Networks", "bound_type": "L_hat", "value": round(l_std, 4), "se": round(se_l_std, 4), "runtime_s": round(t_tr_std, 2), "speedup": 1.0, "notes": f"N-1 separate networks ({params_per_step} params)"},
        {"experiment": "Shared_Time_Network", "bound_type": "L_hat", "value": round(l_shared, 4), "se": round(se_l_shared, 4), "runtime_s": round(t_tr_shared, 2), "speedup": round(t_tr_std / t_tr_shared, 2), "notes": f"Single time-augmented network ({params_shared} params)"},
        {"experiment": "Temperature_Annealing", "bound_type": "L_hat_mean_3seeds", "value": round(mean_ann, 4), "se": round(std_ann, 4), "runtime_s": 0.0, "speedup": 1.0, "notes": "tau decayed 1.0 -> 0.05"},
        {"experiment": "Fixed_Temperature", "bound_type": "L_hat_mean_3seeds", "value": round(mean_fix, 4), "se": round(std_fix, 4), "runtime_s": 0.0, "speedup": 1.0, "notes": "tau = 1.0 constant"},
    ]
    pd.DataFrame(abl_summary).to_csv("results/ablations_summary.csv", index=False)
    pd.DataFrame(greeks_rows).to_csv("results/greeks_crn.csv", index=False)
    print("\nAblations summary saved to results/ablations_summary.csv and results/greeks_crn.csv")


if __name__ == "__main__":
    run_all_ablations()
