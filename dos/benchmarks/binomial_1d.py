"""High-precision 1D Binomial Tree for Bermudan Options.
Evaluates early exercise strictly on the N+1 exercise grid dates.
"""
import math
import numpy as np


def price_bermudan_put_binomial(
    s0: float,
    K: float,
    r: float,
    delta: float,
    sigma: float,
    T: float,
    N: int,
    M_total: int = 10000,
) -> float:
    """Price a 1D Bermudan put option using a binomial lattice.
    
    Early exercise is allowed strictly at the N+1 grid dates t_n = n * T / N.
    Uses large M_total tree steps (divisible by N) without Richardson extrapolation.
    
    Args:
        s0: Spot price.
        K: Strike price.
        r: Risk-free interest rate.
        delta: Dividend yield.
        sigma: Volatility.
        T: Maturity in years.
        N: Number of Bermudan exercise periods (dates 0, ..., N).
        M_total: Total binomial time steps (must be divisible by N).
        
    Returns:
        Bermudan option price at t=0.
    """
    # Ensure M_total is divisible by N
    steps_per_period = max(1, M_total // N)
    M = steps_per_period * N  # Exact total tree steps
    dt_tree = T / M

    # CRR parameters
    u = math.exp(sigma * math.sqrt(dt_tree))
    d = 1.0 / u
    p = (math.exp((r - delta) * dt_tree) - d) / (u - d)
    discount = math.exp(-r * dt_tree)

    # Asset prices at maturity step M
    # S(M, j) = s0 * u^j * d^(M - j) for j = 0, ..., M
    j_arr = np.arange(M + 1)
    st = s0 * (u ** j_arr) * (d ** (M - j_arr))

    # Payoffs at maturity
    values = np.maximum(K - st, 0.0)

    # Backward induction from step M-1 down to 0
    for step in range(M - 1, -1, -1):
        # Discounted continuation value from step + 1
        values = discount * (p * values[1:] + (1.0 - p) * values[:-1])

        # Check if step corresponds to an exercise date t_n = n * (T / N)
        if step % steps_per_period == 0:
            j_curr = np.arange(step + 1)
            s_curr = s0 * (u ** j_curr) * (d ** (step - j_curr))
            exercise_payoff = np.maximum(K - s_curr, 0.0)
            values = np.maximum(values, exercise_payoff)

    return float(values[0])
