"""Analytical and high-precision European Option Benchmarks.
Black-Scholes formula for 1D and control-variate Monte Carlo for d >= 2 European Max-Call.
"""
import math
from typing import Optional, Tuple
import torch
from scipy.stats import norm


def black_scholes_call_1d(s0: float, K: float, r: float, delta: float, sigma: float, T: float) -> float:
    """Closed-form Black-Scholes formula for 1D European Call."""
    if T <= 0.0:
        return max(s0 - K, 0.0)
    d1 = (math.log(s0 / K) + (r - delta + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    call = s0 * math.exp(-delta * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return float(call)


def black_scholes_put_1d(s0: float, K: float, r: float, delta: float, sigma: float, T: float) -> float:
    """Closed-form Black-Scholes formula for 1D European Put."""
    if T <= 0.0:
        return max(K - s0, 0.0)
    d1 = (math.log(s0 / K) + (r - delta + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    put = K * math.exp(-r * T) * norm.cdf(-d2) - s0 * math.exp(-delta * T) * norm.cdf(-d1)
    return float(put)


def european_max_call_price(
    d: int,
    s0: float,
    K: float,
    r: float,
    delta: float,
    sigma: float,
    rho: float,
    T: float,
    n_samples: int = 1000000,
    device: Optional[torch.device] = None,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute European max-call option price via high-precision Monte Carlo with single-asset control variate.
    
    Payoff: exp(-r * T) * (max_i S_T^i - K)^+
    Control variate: Single-asset European call on S_T^1 with closed-form Black-Scholes expectation.
    
    Returns:
        Tuple of (price, standard_error).
    """
    if d == 1:
        exact_price = black_scholes_call_1d(s0, K, r, delta, sigma, T)
        return exact_price, 0.0

    dev = device or torch.device("cpu")
    gen = torch.Generator(device=dev.type).manual_seed(seed)

    # Cholesky factor of correlation matrix
    corr = torch.full((d, d), float(rho), device=dev, dtype=torch.float32)
    corr.fill_diagonal_(1.0)
    L = torch.linalg.cholesky(corr)

    # Drift and diffusion at maturity T
    drift = (r - delta - 0.5 * sigma ** 2) * T
    vol = sigma * math.sqrt(T)

    # Generate in chunks to avoid memory bottlenecks
    chunk_size = 200000
    sum_payoff = 0.0
    sum_sq = 0.0
    total_processed = 0

    # Control variate exact expectation
    exact_cv = black_scholes_call_1d(s0, K, r, delta, sigma, T)
    discount = math.exp(-r * T)

    all_y = []
    all_x = []

    while total_processed < n_samples:
        current_n = min(chunk_size, n_samples - total_processed)
        z = torch.randn((current_n, d), generator=gen, device=dev, dtype=torch.float32)
        z_corr = z @ L.T
        s_T = s0 * torch.exp(drift + vol * z_corr)

        # Primary payoff Y
        max_s, _ = torch.max(s_T, dim=-1)
        y = discount * torch.clamp(max_s - K, min=0.0)

        # Control variate X: Call on asset 1
        x = discount * torch.clamp(s_T[:, 0] - K, min=0.0)

        all_y.append(y)
        all_x.append(x)
        total_processed += current_n

    all_y = torch.cat(all_y)
    all_x = torch.cat(all_x)

    # Optimal control variate coefficient beta = Cov(Y, X) / Var(X)
    cov_matrix = torch.cov(torch.stack([all_y, all_x]))
    cov_yx = cov_matrix[0, 1].item()
    var_x = cov_matrix[1, 1].item()
    beta = cov_yx / var_x if var_x > 0 else 0.0

    # Controlled estimator
    y_cv = all_y - beta * (all_x - exact_cv)
    price = torch.mean(y_cv).item()
    variance = torch.var(y_cv, unbiased=True).item()
    se = math.sqrt(max(0.0, variance)) / math.sqrt(n_samples)

    return price, se
