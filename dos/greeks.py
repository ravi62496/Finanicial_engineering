"""Greeks Computation for Deep Optimal Stopping via Common Random Numbers (CRN).
Supports Delta and Vega finite-difference bump-and-reprice using frozen trained policies.
Demonstrates variance reduction from path coupling (CRN vs independent MC).
"""
import math
import time
import torch
from typing import Dict, List, Tuple, Optional

from dos.models.black_scholes import BlackScholesSimulator
from dos.products.base import Product
from dos.train import TrainedPolicy


def simulate_paths_with_crn(
    s0: torch.Tensor,
    r: float,
    delta: torch.Tensor,
    sigma: torch.Tensor,
    cholesky: torch.Tensor,
    dt: float,
    N: int,
    z_shocks: torch.Tensor,  # Shape (K, N, d)
) -> torch.Tensor:
    """Simulate Black-Scholes paths given pre-generated standard normal shocks Z."""
    K, _, d = z_shocks.shape
    device = z_shocks.device

    # drift per step: (r - delta - 0.5 * sigma^2) * dt
    drift = (r - delta - 0.5 * sigma**2) * dt  # (d,)
    sqrt_dt = math.sqrt(dt)

    paths = torch.empty((K, N + 1, d), dtype=torch.float32, device=device)
    paths[:, 0, :] = s0

    log_s = torch.log(s0).repeat(K, 1)

    for n in range(N):
        # z_n shape (K, d)
        z_n = z_shocks[:, n, :]
        # Correlate: w_n = z_n @ L^T
        w_n = torch.matmul(z_n, cholesky.t())
        log_s = log_s + drift + sqrt_dt * sigma * w_n
        paths[:, n + 1, :] = torch.exp(log_s)

    return paths


def evaluate_policy_on_paths(
    paths: torch.Tensor,
    product: Product,
    policy: TrainedPolicy,
) -> torch.Tensor:
    """Evaluate realized discounted payoffs under frozen stopping policy on given paths.
    Returns:
        payoffs: Shape (K,) discounted payoffs.
    """
    K, N_plus_1, d = paths.shape
    N = N_plus_1 - 1
    device = paths.device

    # Check stopping at n=0 if allowed
    can_stop_0 = getattr(product, "can_stop_at_0", False)
    stopped = torch.zeros(K, dtype=torch.bool, device=device)
    realized_payoffs = torch.zeros(K, dtype=torch.float32, device=device)

    if can_stop_0:
        payoff_0 = product.payoff(0, paths[:, 0, :])
        y_0 = product.state(0, paths[:, 0, :])
        dec_0 = (policy.hard_decision(0, y_0) == 1.0)
        stopped = dec_0
        realized_payoffs = torch.where(stopped, payoff_0, realized_payoffs)

    for n in range(1, N):
        not_stopped = ~stopped
        if not not_stopped.any():
            break
        x_n = paths[:, n, :]
        y_n = product.state(n, x_n)
        dec_n = (policy.hard_decision(n, y_n) == 1.0)
        to_stop = not_stopped & dec_n
        if to_stop.any():
            pay_n = product.payoff(n, x_n)
            realized_payoffs = torch.where(to_stop, pay_n, realized_payoffs)
            stopped = stopped | to_stop

    # Terminal exercise at maturity N for paths that haven't stopped
    not_stopped = ~stopped
    if not_stopped.any():
        pay_N = product.payoff(N, paths[:, N, :])
        realized_payoffs = torch.where(not_stopped, pay_N, realized_payoffs)

    return realized_payoffs


def compute_greeks(
    simulator: BlackScholesSimulator,
    product: Product,
    policy: TrainedPolicy,
    k_paths: int = 262144,
    h_rel: float = 0.01,
    h_sigma_rel: float = 0.01,
    seed: int = 42,
    use_crn: bool = True,
    device: Optional[torch.device] = None,
) -> Dict[str, Dict[str, float]]:
    """Compute Delta and Vega finite-difference greeks using bump-and-reprice.
    
    Args:
        simulator: BlackScholesSimulator instance.
        product: FinancialProduct instance.
        policy: Frozen StoppingPolicy.
        k_paths: Number of simulation paths.
        h_rel: Relative bump size for asset price S0 (Delta).
        h_sigma_rel: Relative bump size for volatility sigma (Vega).
        seed: Random seed for generator.
        use_crn: Whether to use Common Random Numbers (coupled shocks).
        device: Torch device.
        
    Returns:
        dict with 'delta': {i: {'value': ..., 'se': ...}}, 'vega': {i: {'value': ..., 'se': ...}}
    """
    if device is None:
        device = simulator.device

    d = simulator.d
    s0_base = simulator.s0.clone()
    sigma_base = simulator.sigma.clone()
    delta_base = simulator.delta.clone()
    cholesky = (simulator.L if hasattr(simulator, "L") else simulator.cholesky).clone()
    r = simulator.r
    dt = simulator.dt
    N = simulator.N

    gen = torch.Generator(device=device.type).manual_seed(seed)
    # Pre-generate standard normal shocks (K, N, d)
    z_shocks = torch.randn((k_paths, N, d), generator=gen, device=device)

    # Base paths and base price
    paths_base = simulate_paths_with_crn(s0_base, r, delta_base, sigma_base, cholesky, dt, N, z_shocks)
    base_payoffs = evaluate_policy_on_paths(paths_base, product, policy)
    base_price = base_payoffs.mean().item()
    base_se = base_payoffs.std().item() / math.sqrt(k_paths)

    results = {
        "base_price": base_price,
        "base_se": base_se,
        "delta": {},
        "vega": {},
    }

    # 1. Delta per asset i: (V(S0 + h) - V(S0 - h)) / (2h)
    for i in range(d):
        h = s0_base[i].item() * h_rel
        s0_plus = s0_base.clone()
        s0_minus = s0_base.clone()
        s0_plus[i] += h
        s0_minus[i] -= h

        if use_crn:
            z_plus = z_shocks
            z_minus = z_shocks
        else:
            gen_p = torch.Generator(device=device.type).manual_seed(seed + 1000 + i * 2)
            gen_m = torch.Generator(device=device.type).manual_seed(seed + 1000 + i * 2 + 1)
            z_plus = torch.randn((k_paths, N, d), generator=gen_p, device=device)
            z_minus = torch.randn((k_paths, N, d), generator=gen_m, device=device)

        paths_plus = simulate_paths_with_crn(s0_plus, r, delta_base, sigma_base, cholesky, dt, N, z_plus)
        paths_minus = simulate_paths_with_crn(s0_minus, r, delta_base, sigma_base, cholesky, dt, N, z_minus)

        pay_plus = evaluate_policy_on_paths(paths_plus, product, policy)
        pay_minus = evaluate_policy_on_paths(paths_minus, product, policy)

        delta_diff = (pay_plus - pay_minus) / (2.0 * h)
        delta_val = delta_diff.mean().item()
        delta_se = delta_diff.std().item() / math.sqrt(k_paths)

        results["delta"][f"asset_{i}"] = {
            "value": delta_val,
            "se": delta_se,
            "ci_95": (delta_val - 1.96 * delta_se, delta_val + 1.96 * delta_se),
        }

    # 2. Vega per asset i (or total basket vega): (V(sigma + h_sig) - V(sigma - h_sig)) / (2h_sig)
    for i in range(d):
        h_sig = sigma_base[i].item() * h_sigma_rel
        sigma_plus = sigma_base.clone()
        sigma_minus = sigma_base.clone()
        sigma_plus[i] += h_sig
        sigma_minus[i] -= h_sig

        if use_crn:
            z_plus = z_shocks
            z_minus = z_shocks
        else:
            gen_p = torch.Generator(device=device.type).manual_seed(seed + 2000 + i * 2)
            gen_m = torch.Generator(device=device.type).manual_seed(seed + 2000 + i * 2 + 1)
            z_plus = torch.randn((k_paths, N, d), generator=gen_p, device=device)
            z_minus = torch.randn((k_paths, N, d), generator=gen_m, device=device)

        paths_plus = simulate_paths_with_crn(s0_base, r, delta_base, sigma_plus, cholesky, dt, N, z_plus)
        paths_minus = simulate_paths_with_crn(s0_base, r, delta_base, sigma_minus, cholesky, dt, N, z_minus)

        pay_plus = evaluate_policy_on_paths(paths_plus, product, policy)
        pay_minus = evaluate_policy_on_paths(paths_minus, product, policy)

        vega_diff = (pay_plus - pay_minus) / (2.0 * h_sig)
        vega_val = vega_diff.mean().item()
        vega_se = vega_diff.std().item() / math.sqrt(k_paths)

        results["vega"][f"asset_{i}"] = {
            "value": vega_val,
            "se": vega_se,
            "ci_95": (vega_val - 1.96 * vega_se, vega_val + 1.96 * vega_se),
        }

    return results
