"""Pure NumPy Monte Carlo simulation of Non-Callable MBRC.
Zero PyTorch dependencies. Uses pure NumPy and standard Cholesky decomposition.
Parameters per Becker et al. (JMLR 2019, Section 4.2).
Evaluates 1,000,000 paths per case with standard error.
"""
import numpy as np

def run_mbrc_numpy(d: int, rho: float, n_paths: int = 1000000, seed: int = 42):
    rng = np.random.default_rng(seed)
    
    F = 100.0
    K = 100.0
    B = 70.0
    T = 1.0
    r = 0.0
    sigma = 0.20
    coupon_total = 7.0  # 12 * (7/12)
    div_time = 0.5
    div_drop = 0.05     # 5% drop at T_i = 0.5
    
    n_days = 252
    dt = T / n_days
    sqrt_dt = np.sqrt(dt)
    drift = (r - 0.5 * sigma ** 2) * dt
    
    # Correlation matrix
    corr = np.full((d, d), rho)
    np.fill_diagonal(corr, 1.0)
    L = np.linalg.cholesky(corr)
    
    chunk_size = 100000
    n_chunks = n_paths // chunk_size
    
    breach_count = 0
    breach_and_below_K_count = 0
    payoff_breached_sum = 0.0
    payoff_total_sum = 0.0
    payoff_sq_sum = 0.0
    total_simulated = 0
    
    for _ in range(n_chunks):
        S = np.full((chunk_size, d), 100.0)
        breached = np.zeros(chunk_size, dtype=bool)
        
        for step in range(n_days):
            t_curr = step * dt
            t_next = (step + 1) * dt
            
            # Check discrete dividend drop at T_i = 0.5
            if t_curr < div_time <= t_next + 1e-7:
                S *= (1.0 - div_drop)
            
            Z = rng.standard_normal((chunk_size, d))
            W = Z @ L.T
            S *= np.exp(drift + sigma * sqrt_dt * W)
            
            min_s_step = np.min(S, axis=1)
            breached |= (min_s_step <= B)
        
        min_S_T = np.min(S, axis=1)
        br_and_below_K = breached & (min_S_T <= K)
        
        payoff_breached = coupon_total + F * (min_S_T[breached] / K)
        payoff_total = coupon_total + np.where(~breached, F, F * (min_S_T / K))
        
        breach_count += int(np.sum(breached))
        breach_and_below_K_count += int(np.sum(br_and_below_K))
        payoff_breached_sum += float(np.sum(payoff_breached))
        payoff_total_sum += float(np.sum(payoff_total))
        payoff_sq_sum += float(np.sum(payoff_total ** 2))
        total_simulated += chunk_size
        
    p_breach = breach_count / total_simulated
    p_breach_se = np.sqrt(p_breach * (1.0 - p_breach) / total_simulated)
    
    p_breach_and_below_K = breach_and_below_K_count / total_simulated
    p_breach_and_below_K_se = np.sqrt(p_breach_and_below_K * (1.0 - p_breach_and_below_K) / total_simulated)
    
    mean_payoff_given_breach = payoff_breached_sum / max(1, breach_count)
    
    mean_payoff = payoff_total_sum / total_simulated
    var_payoff = (payoff_sq_sum / total_simulated) - (mean_payoff ** 2)
    se_payoff = np.sqrt(max(0.0, var_payoff) / total_simulated)
    
    return {
        "d": d,
        "rho": rho,
        "n_paths": total_simulated,
        "p_breach": p_breach,
        "p_breach_se": p_breach_se,
        "p_breach_and_min_S_T_le_K": p_breach_and_below_K,
        "p_breach_and_min_S_T_le_K_se": p_breach_and_below_K_se,
        "mean_payoff_given_breach": mean_payoff_given_breach,
        "non_callable_val": mean_payoff,
        "non_callable_se": se_payoff,
    }

if __name__ == "__main__":
    print("=" * 80)
    print(" Pure NumPy Non-Callable MBRC Simulation (1,000,000 paths each)")
    print("=" * 80)
    
    for d, rho in [(2, 0.6), (10, 0.1)]:
        res = run_mbrc_numpy(d=d, rho=rho, n_paths=1000000, seed=12345)
        print(f"\nResults for d={res['d']}, rho={res['rho']}:")
        print(f"  P(breach)                          = {res['p_breach']:.4f} +/- {1.96*res['p_breach_se']:.4f} (SE={res['p_breach_se']:.5f})")
        print(f"  P(breach and min S_T <= K)          = {res['p_breach_and_min_S_T_le_K']:.4f} +/- {1.96*res['p_breach_and_min_S_T_le_K_se']:.4f} (SE={res['p_breach_and_min_S_T_le_K_se']:.5f})")
        print(f"  Mean payoff given breach            = {res['mean_payoff_given_breach']:.4f}")
        print(f"  Non-Callable Fair Value             = {res['non_callable_val']:.4f} +/- {1.96*res['non_callable_se']:.4f} (SE={res['non_callable_se']:.5f})")
