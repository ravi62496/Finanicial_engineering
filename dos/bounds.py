"""Lower bound, upper bound, confidence interval calculations.
Becker, Cheridito, Jentzen (JMLR 2019, Section 3).
"""
from typing import Any, Dict, Optional, Tuple
import time
import math
import torch

from dos.models.base import Simulator
from dos.products.base import Product
from dos.train import TrainedPolicy


def compute_lower_bound(
    simulator: Simulator,
    product: Product,
    policy: TrainedPolicy,
    k_l: int,
    batch_size: int = 100000,
    generator: Optional[torch.Generator] = None,
) -> Tuple[float, float, float]:
    """Compute unbiased lower bound L_hat using streaming step-by-step forward evaluation.
    
    Becker, Cheridito, Jentzen (JMLR 2019, Section 3.1):
        L_hat = (1 / K_L) * sum_{k=1}^{K_L} g(tau^k, y^k_{tau^k})
        sigma_L^2 = (1 / (K_L - 1)) * sum (g - L_hat)^2
        
    Streaming Simulation:
        Maintains only (state, stopped_mask, realized_payoff) per path chunk,
        minimizing memory footprint.
        
    Args:
        simulator: Asset price simulator.
        product: Option product payoff instance.
        policy: Trained stopping policy.
        k_l: Total number of test trial paths (e.g. 4,096,000 for paper, 20,000 for dev).
        batch_size: Chunk size for streaming paths.
        generator: Independent PyTorch RNG generator for lower bound test paths.
        
    Returns:
        Tuple of (L_hat, se_L, runtime_seconds).
    """
    t_start = time.time()
    device = simulator.device
    dtype = simulator.dtype
    N = product.N

    # If policy says stop at time 0 immediately
    if policy.f0 == 1:
        x0 = simulator.s0.unsqueeze(0)
        l_val = product.payoff(0, x0).item()
        return l_val, 0.0, time.time() - t_start

    sum_payoff = 0.0
    sum_sq_payoff = 0.0
    paths_processed = 0

    while paths_processed < k_l:
        current_chunk = min(batch_size, k_l - paths_processed)
        
        # Initialize paths at t_0
        x_curr = simulator.s0.repeat(current_chunk, 1)
        stopped = torch.zeros(current_chunk, dtype=torch.bool, device=device)
        realized_payoffs = torch.zeros(current_chunk, device=device, dtype=dtype)

        # Step-by-step streaming forward from n = 1 to N
        for n in range(1, N + 1):
            # Advance active paths from n - 1 to n
            x_curr, _ = simulator.simulate_step(x_curr, n - 1, generator=generator)

            if n < N:
                # Evaluate stopping network in eval mode
                y_n = product.state(n, x_curr)
                f_n = policy.hard_decision(n, y_n)
                stop_mask = (f_n == 1.0) & (~stopped)
            else:
                # At maturity N: all unstopped paths exercise
                stop_mask = ~stopped

            if stop_mask.any():
                payoff_n = product.payoff(n, x_curr[stop_mask])
                realized_payoffs[stop_mask] = payoff_n
                stopped[stop_mask] = True

            if stopped.all():
                break

        # Accumulate sums for mean and sample variance
        sum_payoff += torch.sum(realized_payoffs).item()
        sum_sq_payoff += torch.sum(realized_payoffs ** 2).item()
        paths_processed += current_chunk

    l_hat = sum_payoff / k_l
    variance = (sum_sq_payoff - (sum_payoff ** 2) / k_l) / (k_l - 1)
    sigma_l = math.sqrt(max(0.0, variance))
    se_l = sigma_l / math.sqrt(k_l)
    t_l = time.time() - t_start

    return l_hat, se_l, t_l


def _derive_chunk_sizes(
    device: torch.device,
    d: int,
    k_u: int,
    j: int,
    user_chunk_outer: Optional[int] = None,
    user_chunk_inner: Optional[int] = None,
) -> Tuple[int, int]:
    """Derive outer and inner chunk sizes dynamically from available GPU memory."""
    if user_chunk_outer is not None and user_chunk_inner is not None:
        return min(k_u, int(user_chunk_outer)), min(j, int(user_chunk_inner))

    if device.type == "cuda" and torch.cuda.is_available():
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        # Allocate at most 10% of free memory or 150MB, whichever is smaller
        target_bytes = min(free_bytes * 0.1, 150 * 1024 * 1024)
        bytes_per_state = d * 4  # float32
        max_states = max(4096, int(target_bytes / bytes_per_state))

        chunk_outer = min(k_u, 32)
        chunk_inner = min(j, max(256, max_states // chunk_outer))
        return chunk_outer, chunk_inner

    # Default CPU settings
    chunk_outer = min(k_u, 32)
    chunk_inner = min(j, 512)
    return chunk_outer, chunk_inner


def compute_continuation_value_chunked(
    simulator: Simulator,
    product: Product,
    policy: TrainedPolicy,
    z_n: torch.Tensor,
    n: int,
    J: int,
    chunk_inner: int,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Compute continuation values C_n^k for outer paths z_n by streaming J inner paths in chunks.
    
    Becker et al. (2019, Section 3.2):
        C_n^k = (1 / J) * sum_{j=1}^J g(tau_{n+1}^{k, j}, z~_{tau}^{k, j})
        
    Streaming Simulation:
        Paths departing from z_n advance step-by-step through dates m = n+1..N,
        retaining only (state, stopped_mask, realized_payoffs).
        
    Args:
        z_n: Outer paths at date n, shape (B_outer, d).
        n: Current exercise date index (0 <= n < N).
        J: Total number of inner continuation paths per outer path.
        chunk_inner: Sub-chunk size for inner simulation.
        generator: PyTorch RNG generator.
        
    Returns:
        Tensor of shape (B_outer,) containing C_n^k.
    """
    B_outer, d = z_n.shape
    device = z_n.device
    dtype = z_n.dtype
    N = product.N

    c_n_sums = torch.zeros(B_outer, device=device, dtype=dtype)
    j_processed = 0

    while j_processed < J:
        current_j = min(chunk_inner, J - j_processed)
        total_inner = B_outer * current_j

        # Expand z_n across inner paths: shape (B_outer * current_j, d)
        # Layout: [z_n[0] repeated current_j times, z_n[1] repeated current_j times, ...]
        x_inner = z_n.repeat_interleave(current_j, dim=0).clone()
        stopped = torch.zeros(total_inner, dtype=torch.bool, device=device)
        realized_payoffs = torch.zeros(total_inner, device=device, dtype=dtype)

        # Step forward from date n to N
        for m in range(n + 1, N + 1):
            x_inner, _ = simulator.simulate_step(x_inner, m - 1, generator=generator)

            if m < N:
                y_m = product.state(m, x_inner)
                f_m = policy.hard_decision(m, y_m)  # strictly in eval mode
                stop_mask = (f_m == 1.0) & (~stopped)
            else:
                stop_mask = ~stopped

            if stop_mask.any():
                realized_payoffs[stop_mask] = product.payoff(m, x_inner[stop_mask])
                stopped[stop_mask] = True

            if stopped.all():
                break

        # Reshape payoffs to (B_outer, current_j) and sum across inner paths
        payoffs_per_outer = realized_payoffs.view(B_outer, current_j).sum(dim=1)
        c_n_sums += payoffs_per_outer
        j_processed += current_j

    return c_n_sums / float(J)


def compute_upper_bound(
    simulator: Simulator,
    product: Product,
    policy: TrainedPolicy,
    k_u: int,
    j: int,
    chunk_outer: Optional[int] = None,
    chunk_inner: Optional[int] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[float, float, float, int]:
    """Compute nested dual upper bound U_hat using memory-chunked streaming continuation simulation.
    
    Becker, Cheridito, Jentzen (JMLR 2019, Section 3.2, Eq. 17-18):
        C_n^k = mean_j g(tau_{n+1}^{k, j}, z~_{tau}) for n = 0..N-1
        dM_n^k = f_n(z_n^k) g(n, z_n^k) + (1 - f_n(z_n^k)) C_n^k - C_{n-1}^k for n = 1..N
        (at n = N, (1 - f_N) C_N vanishes since f_N = 1)
        M_n^k = sum_{m<=n} dM_m^k, M_0^k = 0
        U_hat = mean_k max_{0<=n<=N} (g(n, z_n^k) - M_n^k)
        
    Minimization duality (Callable MBRC, sense="min"):
        L_dual = mean_k min_{0<=n<=N} (g(n, z_n^k) - M_n^k)
        
    Args:
        simulator: Asset price simulator.
        product: Option product payoff instance.
        policy: Trained stopping policy.
        k_u: Number of outer paths (e.g. 1024 for paper, 128 for dev).
        j: Number of inner continuation paths (e.g. 16384 for paper, 512 for dev).
        chunk_outer: Optional chunk size for outer paths.
        chunk_inner: Optional chunk size for inner continuation paths.
        generator: Independent PyTorch RNG generator for upper bound paths.
        
    Returns:
        Tuple of (dual_bound, se_dual, runtime_seconds, peak_memory_bytes).
    """
    t_start = time.time()
    device = simulator.device
    dtype = simulator.dtype
    N = product.N
    sense = product.sense

    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    b_outer_size, b_inner_size = _derive_chunk_sizes(
        device, product.d, k_u, j, chunk_outer, chunk_inner
    )

    # Simulate K_U outer paths (z_0, ..., z_N) using upper_bound generator
    # Outer paths are simulated independently of training and lower bound
    z_paths = simulator.simulate_paths(k_u, generator=generator)

    dual_values = torch.zeros(k_u, device=device, dtype=dtype)
    paths_processed = 0

    while paths_processed < k_u:
        b_outer = min(b_outer_size, k_u - paths_processed)
        chunk_indices = slice(paths_processed, paths_processed + b_outer)
        z_chunk = z_paths[chunk_indices]  # Shape (b_outer, N + 1, d)

        # Compute continuation values C_n^k for n = 0, ..., N - 1
        C = torch.zeros((b_outer, N), device=device, dtype=dtype)
        for n in range(N):
            z_n = z_chunk[:, n, :]  # Shape (b_outer, d)
            C[:, n] = compute_continuation_value_chunked(
                simulator, product, policy, z_n, n, j, b_inner_size, generator=generator
            )

        # Compute discounted payoffs g(n, z_n) for n = 0, ..., N
        g = torch.zeros((b_outer, N + 1), device=device, dtype=dtype)
        for n in range(N + 1):
            g[:, n] = product.payoff(n, z_chunk[:, n, :])

        # Compute hard decisions f_n(z_n) for n = 0, ..., N
        f = torch.zeros((b_outer, N + 1), device=device, dtype=dtype)
        f[:, 0] = float(policy.f0)
        for n in range(1, N):
            y_n = product.state(n, z_chunk[:, n, :])
            f[:, n] = policy.hard_decision(n, y_n)
        f[:, N] = 1.0  # Terminal decision is always 1

        # Form martingale increments dM_n for n = 1, ..., N (Paper Eq. 18)
        # dM_n = f_n * g_n + (1 - f_n) * C_n - C_{n-1}
        # At n = N, (1 - f_N) C_N vanishes
        dM = torch.zeros((b_outer, N + 1), device=device, dtype=dtype)
        for n in range(1, N):
            dM[:, n] = f[:, n] * g[:, n] + (1.0 - f[:, n]) * C[:, n] - C[:, n - 1]
        dM[:, N] = g[:, N] - C[:, N - 1]

        # Cumulative martingale M_n = sum_{m=1}^n dM_m, with M_0 = 0
        M = torch.cumsum(dM, dim=1)

        # Compute Snell envelope dual objective along paths:
        # For sense="max": max_{0<=n<=N} (g(n, z_n) - M_n)
        # For sense="min": min_{0<=n<=N} (g(n, z_n) - M_n)
        diff = g - M  # Shape (b_outer, N + 1)
        if sense == "max":
            chunk_dual, _ = torch.max(diff, dim=1)
        else:
            chunk_dual, _ = torch.min(diff, dim=1)

        dual_values[chunk_indices] = chunk_dual
        paths_processed += b_outer

    dual_hat = torch.mean(dual_values).item()
    variance = torch.var(dual_values, unbiased=True).item()
    se_dual = math.sqrt(max(0.0, variance)) / math.sqrt(k_u)
    t_u = time.time() - t_start

    peak_memory = 0
    if device.type == "cuda" and torch.cuda.is_available():
        peak_memory = torch.cuda.max_memory_allocated(device)

    return dual_hat, se_dual, t_u, peak_memory


def compute_confidence_interval(
    lower_result: Tuple[float, float, float],
    upper_result: Tuple[float, float, float, int],
    sense: str = "max",
) -> Dict[str, Any]:
    """Compute point estimate and 95% confidence interval with unified sense handling.
    
    Becker et al. (2019, Section 3.3, Eq. 19):
    For sense="max":
        Lower bound = policy L_hat
        Upper bound = dual U_hat
        Point estimate = (L_hat + U_hat) / 2
        95% CI = [L_hat - 1.96 * se_L, U_hat + 1.96 * se_U]
        
    For sense="min" (Callable MBRC):
        Dual bound = dual L_dual (provides LOWER bound)
        Upper bound = policy U_policy (provides UPPER bound)
        Point estimate = (L_dual + U_policy) / 2
        95% CI = [L_dual - 1.96 * se_dual, U_policy + 1.96 * se_policy]
    """
    val_1, se_1, t_1 = lower_result
    val_2, se_2, t_2, peak_mem = upper_result

    if sense == "max":
        l_hat, se_l, t_l = val_1, se_1, t_1
        u_hat, se_u, t_u = val_2, se_2, t_2
        ci_lower = l_hat - 1.96 * se_l
        ci_upper = u_hat + 1.96 * se_u
    else:
        # In minimization, policy gives upper bound, dual gives lower bound
        u_hat, se_u, t_u = val_1, se_1, t_1
        l_hat, se_l, t_l = val_2, se_2, t_2
        ci_lower = l_hat - 1.96 * se_l
        ci_upper = u_hat + 1.96 * se_u

    point_est = (l_hat + u_hat) / 2.0
    rel_gap = (u_hat - l_hat) / point_est if point_est > 0 else 0.0

    return {
        "sense": sense,
        "lower_bound": l_hat,
        "upper_bound": u_hat,
        "se_lower": se_l,
        "se_upper": se_u,
        "point_estimate": point_est,
        "ci_95": (ci_lower, ci_upper),
        "relative_gap": rel_gap,
        "t_lower": t_l,
        "t_upper": t_u,
        "peak_memory_bytes": peak_mem,
        "peak_memory_mb": peak_mem / (1024 * 1024),
    }
