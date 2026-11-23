"""Equivalence and verification tests for Black-Scholes asset path simulator.
Validates:
1. Exact path-by-path equivalence between sequential multiplication and vectorized cumsum.
2. Risk-neutral martingale continuation law: E[exp(-(r-delta)*dt) * S_{n+1} | S_n] = S_n.
3. First and second analytical moments (mean price, log-variance, and cross-asset correlation).
"""
import unittest
import math
import torch
import numpy as np

from dos.models.black_scholes import BlackScholesSimulator


class TestSimulatorEquivalence(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.d = 5
        self.s0 = 100.0
        self.r = 0.05
        self.delta = 0.10
        self.sigma = 0.20
        self.rho = 0.30
        self.T = 3.0
        self.N = 9
        self.dt = self.T / self.N
        self.sim = BlackScholesSimulator(
            d=self.d,
            s0=self.s0,
            r=self.r,
            delta=self.delta,
            sigma=self.sigma,
            rho=self.rho,
            T=self.T,
            N=self.N,
            device=self.device,
        )

    def test_path_by_path_equivalence_with_shared_deviates(self):
        """Verifies sequential step multiplication vs vectorized cumulative log-returns.
        With identical Brownian deviates Z, the two forms differ only by float32 rounding.
        """
        n_paths = 10000
        g = torch.Generator(device=self.device.type).manual_seed(42)

        # Draw identical deviates
        z_ind = torch.randn((n_paths, self.N, self.d), generator=g, device=self.device, dtype=torch.float32)
        z_corr = z_ind @ self.sim.L.T

        # Sequential computation (old formulation)
        paths_seq = torch.empty((n_paths, self.N + 1, self.d), device=self.device, dtype=torch.float32)
        paths_seq[:, 0, :] = self.sim.s0
        curr_x = self.sim.s0.repeat(n_paths, 1)
        for n in range(self.N):
            log_ret_n = self.sim.drift_sub + self.sim.vol_sub * z_corr[:, n, :]
            curr_x = curr_x * torch.exp(log_ret_n)
            paths_seq[:, n + 1, :] = curr_x

        # Vectorized computation (new formulation)
        log_returns = self.sim.drift_sub + self.sim.vol_sub * z_corr
        cum_log_returns = torch.cumsum(log_returns, dim=1)
        paths_vec = torch.empty((n_paths, self.N + 1, self.d), device=self.device, dtype=torch.float32)
        paths_vec[:, 0, :] = self.sim.s0
        paths_vec[:, 1:, :] = self.sim.s0.unsqueeze(0).unsqueeze(0) * torch.exp(cum_log_returns)

        max_abs_diff = torch.max(torch.abs(paths_seq - paths_vec)).item()
        rel_diff = (torch.max(torch.abs(paths_seq - paths_vec) / paths_seq)).item()

        # Float32 precision bound after 9 exponentials: max abs diff < 1e-3, rel diff < 1e-5
        self.assertLess(max_abs_diff, 1e-3)
        self.assertLess(rel_diff, 5e-5)

    def test_continuation_law_martingale_property(self):
        """Verifies the continuation law:
        Under risk-neutral pricing, E[exp(-(r - delta) * dt) * S_{n+1} | S_n] = S_n.
        Equivalently, discounted asset prices are martingales.
        """
        n_paths = 200000
        g = torch.Generator(device=self.device.type).manual_seed(101)
        paths = self.sim.simulate_paths(n_paths, generator=g)

        discount_step = math.exp(-(self.r - self.delta) * self.dt)
        for n in range(self.N):
            s_curr = paths[:, n, :]      # (n_paths, d)
            s_next = paths[:, n + 1, :]  # (n_paths, d)
            discounted_diff = discount_step * s_next - s_curr  # (n_paths, d)

            sample_mean = torch.mean(discounted_diff, dim=0)  # (d,)
            sample_se = torch.std(discounted_diff, dim=0) / math.sqrt(n_paths)

            # Assert within 3.5 standard errors of zero for each asset
            t_stats = torch.abs(sample_mean / sample_se)
            for i in range(self.d):
                self.assertLess(
                    t_stats[i].item(),
                    3.5,
                    f"Martingale test failed at step {n}, asset {i}: t-stat={t_stats[i].item():.2f}",
                )

    def test_analytical_moments_mean_variance_correlation(self):
        """Verifies theoretical moments at maturity T:
        1. E[S_T] = S_0 * exp((r - delta) * T)
        2. Var[ln(S_T / S_0)] = sigma^2 * T
        3. Corr(ln S_T^i, ln S_T^j) = rho
        """
        n_paths = 200000
        g = torch.Generator(device=self.device.type).manual_seed(202)
        paths = self.sim.simulate_paths(n_paths, generator=g)

        s_T = paths[:, self.N, :]  # shape (n_paths, d)
        log_ratio = torch.log(s_T / self.sim.s0)  # shape (n_paths, d)

        # 1. Expected Price
        true_mean = self.s0 * math.exp((self.r - self.delta) * self.T)
        sample_mean = torch.mean(s_T, dim=0)
        sample_se = torch.std(s_T, dim=0) / math.sqrt(n_paths)
        for i in range(self.d):
            diff = abs(sample_mean[i].item() - true_mean)
            self.assertLess(diff, 3.5 * sample_se[i].item())

        # 2. Variance of log returns
        true_var = (self.sigma ** 2) * self.T
        sample_var = torch.var(log_ratio, dim=0)
        var_se = sample_var * math.sqrt(2.0 / n_paths)
        for i in range(self.d):
            diff = abs(sample_var[i].item() - true_var)
            self.assertLess(diff, 3.5 * var_se[i].item())

        # 3. Cross-asset correlation
        log_np = log_ratio.cpu().numpy()
        corr_matrix = np.corrcoef(log_np, rowvar=False)
        for i in range(self.d):
            for j in range(i + 1, self.d):
                sample_corr = corr_matrix[i, j]
                self.assertAlmostEqual(sample_corr, self.rho, delta=0.015)


if __name__ == "__main__":
    unittest.main()
