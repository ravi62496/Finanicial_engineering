"""Phase 1 Unit Tests: Black-Scholes simulator moments, correlations, continuation law, and martingale checks.
Becker, Cheridito, Jentzen (JMLR 2019, Section 4.1, Eq. 20 and Section 4.2, Eq. 21).
"""
import unittest
import math
import torch
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.config.loader import resolve_device


class TestBlackScholesSimulator(unittest.TestCase):
    """Rigorous statistical and mathematical tests for multi-dimensional Black-Scholes simulator."""

    def setUp(self):
        self.device = resolve_device("auto")
        self.d = 3
        self.s0 = 100.0
        self.r = 0.05
        self.delta = 0.10
        self.sigma = 0.20
        self.rho = 0.3
        self.T = 3.0
        self.N = 9
        self.n_samples = 200000

    def test_drift_and_variance_moments(self):
        """Test empirical mean and variance of log-returns vs exact theoretical formulas.
        
        Under Black-Scholes (Eq. 20):
            ln(S_T^i / s0^i) ~ N((r - delta - 0.5 * sigma^2) * T, sigma^2 * T)
            E[S_T^i] = s0^i * exp((r - delta) * T)
            
        Tolerances:
            Mean tolerance = 4.0 * SE_mean, where SE_mean = sample_std / sqrt(n)
            Variance tolerance = 4.0 * SE_var, where SE_var = theoretical_var * sqrt(2 / (n - 1))
        """
        sim = BlackScholesSimulator(
            d=self.d,
            s0=self.s0,
            r=self.r,
            delta=self.delta,
            sigma=self.sigma,
            rho=self.rho,
            T=self.T,
            N=self.N,
            device=self.device
        )
        gen = torch.Generator(device=self.device.type)
        gen.manual_seed(42)

        paths = sim.simulate_paths(self.n_samples, generator=gen)
        self.assertEqual(paths.shape, (self.n_samples, self.N + 1, self.d))

        s_T = paths[:, -1, :]  # Shape (n_samples, d)
        theoretical_mean_st = self.s0 * math.exp((self.r - self.delta) * self.T)
        
        sample_mean_st = torch.mean(s_T, dim=0)
        sample_std_st = torch.std(s_T, dim=0)
        std_error_mean = sample_std_st / math.sqrt(self.n_samples)

        for i in range(self.d):
            diff_mean = abs(sample_mean_st[i].item() - theoretical_mean_st)
            tol_mean = 4.0 * std_error_mean[i].item()
            self.assertLess(
                diff_mean, tol_mean,
                f"Asset {i} mean {sample_mean_st[i]} deviates from {theoretical_mean_st} by {diff_mean} (tol={tol_mean})"
            )

        # Test Var[ln(S_T / s0)] vs sigma^2 * T using exact SE under normality:
        # SE(s^2) = sigma_0^2 * sqrt(2 / (n - 1))
        log_returns = torch.log(s_T / self.s0)
        theoretical_var = (self.sigma ** 2) * self.T
        sample_var = torch.var(log_returns, dim=0)
        se_var = theoretical_var * math.sqrt(2.0 / (self.n_samples - 1))
        tol_var = 4.0 * se_var

        for i in range(self.d):
            diff_var = abs(sample_var[i].item() - theoretical_var)
            self.assertLess(
                diff_var, tol_var,
                f"Asset {i} variance {sample_var[i]} deviates from {theoretical_var} by {diff_var} (tol={tol_var})"
            )

    def test_asset_correlation_matrix(self):
        """Test empirical correlation between asset log-increments matches input rho.
        
        Tolerance:
            Under bivariate normality with sample size n, asymptotic SE of Pearson correlation:
            SE_corr = (1 - rho^2) / sqrt(n)
            Tolerance = 4.0 * SE_corr
        """
        sim = BlackScholesSimulator(
            d=self.d,
            s0=self.s0,
            r=self.r,
            delta=self.delta,
            sigma=self.sigma,
            rho=self.rho,
            T=self.T,
            N=self.N,
            device=self.device
        )
        gen = torch.Generator(device=self.device.type)
        gen.manual_seed(101)

        paths = sim.simulate_paths(self.n_samples, generator=gen)
        # Log-increment from t_0 to t_1
        log_inc = torch.log(paths[:, 1, :] / paths[:, 0, :])  # (n_samples, d)

        # Empirical correlation matrix
        log_inc_centered = log_inc - torch.mean(log_inc, dim=0, keepdim=True)
        cov = (log_inc_centered.T @ log_inc_centered) / (self.n_samples - 1)
        diag_std = torch.sqrt(torch.diag(cov))
        corr = cov / (diag_std.unsqueeze(1) @ diag_std.unsqueeze(0))

        se_corr = (1.0 - (self.rho ** 2)) / math.sqrt(self.n_samples)
        tol_corr = 4.0 * se_corr

        for i in range(self.d):
            for j in range(self.d):
                if i == j:
                    self.assertAlmostEqual(corr[i, j].item(), 1.0, places=4)
                else:
                    diff_corr = abs(corr[i, j].item() - self.rho)
                    self.assertLess(
                        diff_corr, tol_corr,
                        f"Corr({i}, {j})={corr[i, j]} deviates from rho={self.rho} by {diff_corr} (tol={tol_corr})"
                    )

    def test_continuation_law(self):
        """Test continuation law from fixed x_n at step n across all m > n.
        
        Simulate continuation paths with rho = 0.6.
        For each m > n:
            Delta tau = (m - n) * dt
            E[S_m^i | S_n^i = x_n^i] = x_n^i * exp((r - delta_i) * Delta tau)
            Var[ln(S_m^i / x_n^i)] = sigma_i^2 * Delta tau
            
        Tolerances:
            SE_mean = std_sample / sqrt(J) -> tol_mean = 4.0 * SE_mean
            SE_var = theoretical_var * sqrt(2 / (J - 1)) -> tol_var = 4.0 * SE_var
        """
        rho_test = 0.6
        sim = BlackScholesSimulator(
            d=self.d,
            s0=self.s0,
            r=self.r,
            delta=self.delta,
            sigma=self.sigma,
            rho=rho_test,
            T=self.T,
            N=self.N,
            device=self.device
        )
        n_start = 2  # Exercise step 2
        J = 200000
        x_n = torch.tensor([[100.0, 90.0, 110.0]], device=self.device, dtype=sim.dtype)  # (1, d)

        gen = torch.Generator(device=self.device.type).manual_seed(777)
        cont = sim.simulate_continuation(x_n, n=n_start, J=J, generator=gen)
        # Shape: (1, J, (N - n_start) + 1, d)
        cont_paths = cont[0]  # Shape: (J, (N - n_start) + 1, d)

        # For each future date m from n_start + 1 to N
        for offset in range(1, (self.N - n_start) + 1):
            m = n_start + offset
            delta_tau = offset * sim.dt
            s_m = cont_paths[:, offset, :]  # Shape: (J, d)

            # Check mean
            theoretical_mean = x_n[0] * math.exp((self.r - self.delta) * delta_tau)
            sample_mean = torch.mean(s_m, dim=0)
            sample_std = torch.std(s_m, dim=0)
            se_mean = sample_std / math.sqrt(J)

            for i in range(self.d):
                diff_mean = abs(sample_mean[i].item() - theoretical_mean[i].item())
                tol_mean = 4.0 * se_mean[i].item()
                self.assertLess(
                    diff_mean, tol_mean,
                    f"Continuation step {m}, asset {i}: mean diff {diff_mean} exceeds 4 SE {tol_mean}"
                )

            # Check log-variance
            log_returns = torch.log(s_m / x_n[0])
            theoretical_var = (self.sigma ** 2) * delta_tau
            sample_var = torch.var(log_returns, dim=0)
            se_var = theoretical_var * math.sqrt(2.0 / (J - 1))
            tol_var = 4.0 * se_var

            for i in range(self.d):
                diff_var = abs(sample_var[i].item() - theoretical_var)
                self.assertLess(
                    diff_var, tol_var,
                    f"Continuation step {m}, asset {i}: var diff {diff_var} exceeds 4 SE {tol_var}"
                )

    def test_reproducibility(self):
        """Test reproducibility: identical seeds produce identical paths; different seeds produce distinct paths."""
        sim = BlackScholesSimulator(
            d=self.d,
            s0=self.s0,
            r=self.r,
            delta=self.delta,
            sigma=self.sigma,
            rho=self.rho,
            T=self.T,
            N=self.N,
            device=self.device
        )
        gen1a = torch.Generator(device=self.device.type).manual_seed(999)
        gen1b = torch.Generator(device=self.device.type).manual_seed(999)
        gen2 = torch.Generator(device=self.device.type).manual_seed(1000)

        p1a = sim.simulate_paths(1000, generator=gen1a)
        p1b = sim.simulate_paths(1000, generator=gen1b)
        p2 = sim.simulate_paths(1000, generator=gen2)

        # Same seed must match exactly bit-for-bit
        self.assertTrue(torch.equal(p1a, p1b), "Paths from same seed are not identical")
        # Different seed must differ
        self.assertFalse(torch.equal(p1a, p2), "Paths from different seeds should not be identical")

        # Check continuation reproducibility
        x_n = torch.tensor([[100.0, 100.0, 100.0]], device=self.device, dtype=sim.dtype)
        c1a = sim.simulate_continuation(x_n, n=3, J=100, generator=torch.Generator(device=self.device.type).manual_seed(555))
        c1b = sim.simulate_continuation(x_n, n=3, J=100, generator=torch.Generator(device=self.device.type).manual_seed(555))
        c2 = sim.simulate_continuation(x_n, n=3, J=100, generator=torch.Generator(device=self.device.type).manual_seed(556))

        self.assertTrue(torch.equal(c1a, c1b), "Continuations from same seed are not identical")
        self.assertFalse(torch.equal(c1a, c2), "Continuations from different seeds should not be identical")

    def test_discounted_dividend_adjusted_martingale_property(self):
        """Test that discounted dividend-adjusted price M_n^i = exp(-(r - delta) * t_n) * S_{t_n}^i
        is a martingale with E[M_n^i | M_0^i] = s0^i at all exercise dates n = 0, ..., N.
        
        Tolerance:
            SE_martingale = std(M_n^i) / sqrt(n_samples)
            Tolerance = 4.0 * SE_martingale + 1e-5
        """
        sim = BlackScholesSimulator(
            d=self.d,
            s0=self.s0,
            r=self.r,
            delta=self.delta,
            sigma=self.sigma,
            rho=self.rho,
            T=self.T,
            N=self.N,
            device=self.device
        )
        gen = torch.Generator(device=self.device.type)
        gen.manual_seed(202)

        paths = sim.simulate_paths(self.n_samples, generator=gen)
        for n in range(self.N + 1):
            t_n = n * sim.dt
            discount_factor = math.exp(-(self.r - self.delta) * t_n)
            discounted_price = paths[:, n, :] * discount_factor
            sample_mean = torch.mean(discounted_price, dim=0)
            sample_se = torch.std(discounted_price, dim=0) / math.sqrt(self.n_samples)

            for i in range(self.d):
                diff = abs(sample_mean[i].item() - self.s0)
                tol = 4.0 * sample_se[i].item() + 1e-5
                self.assertLessEqual(
                    diff, tol,
                    f"Date step {n}, asset {i}: Martingale deviation {diff} exceeds 4 SE {tol}"
                )

    def test_step_by_step_streaming_equivalence(self):
        """Test that simulate_step streaming produces distribution matching simulate_paths."""
        sim = BlackScholesSimulator(
            d=self.d,
            s0=self.s0,
            r=self.r,
            delta=self.delta,
            sigma=self.sigma,
            rho=self.rho,
            T=self.T,
            N=self.N,
            device=self.device
        )
        gen1 = torch.Generator(device=self.device.type).manual_seed(303)
        gen2 = torch.Generator(device=self.device.type).manual_seed(303)

        paths_full = sim.simulate_paths(10000, generator=gen1)

        # Streaming simulation
        x_curr = torch.full((10000, self.d), self.s0, device=self.device, dtype=sim.dtype)
        for n in range(self.N):
            x_curr, _ = sim.simulate_step(x_curr, n, generator=gen2)
            # Must match exactly step by step under identical seed
            diff = torch.max(torch.abs(x_curr - paths_full[:, n + 1, :])).item()
            self.assertLess(diff, 1e-4, f"Mismatch at step {n+1} between full and streaming simulation")

    def test_substeps_and_discrete_dividend(self):
        """Test simulator with substeps (e.g. 21 per period) and discrete dividend at T_i = 0.5."""
        div_rate = 0.05
        sim = BlackScholesSimulator(
            d=2,
            s0=100.0,
            r=0.0,
            delta=0.0,
            sigma=0.20,
            rho=0.6,
            T=1.0,
            N=12,
            substeps=21,
            discrete_dividend={"time": 0.5, "rate": div_rate},
            device=self.device
        )
        gen = torch.Generator(device=self.device.type).manual_seed(404)
        n_samples = 50000
        paths = sim.simulate_paths(n_samples, generator=gen)

        s_step6 = paths[:, 6, :]
        mean_step6 = torch.mean(s_step6, dim=0)
        expected_price = 100.0 * (1.0 - div_rate)
        sample_se = torch.std(s_step6, dim=0) / math.sqrt(n_samples)
        for i in range(2):
            diff = abs(mean_step6[i].item() - expected_price)
            tol = 4.0 * sample_se[i].item()
            self.assertLess(diff, tol, f"Dividend jump mean diff {diff} exceeds 4 SE {tol}")

    def test_continuation_simulation_shape_and_initial_condition(self):
        """Test simulate_continuation starting from x_n."""
        sim = BlackScholesSimulator(
            d=self.d,
            s0=self.s0,
            r=self.r,
            delta=self.delta,
            sigma=self.sigma,
            rho=self.rho,
            T=self.T,
            N=self.N,
            device=self.device
        )
        batch_size = 16
        J = 64
        n_start = 4  # Start at exercise step 4 out of 9
        x_n = torch.full((batch_size, self.d), 105.0, device=self.device, dtype=sim.dtype)

        cont_paths = sim.simulate_continuation(x_n, n=n_start, J=J)
        expected_shape = (batch_size, J, (self.N - n_start) + 1, self.d)
        self.assertEqual(cont_paths.shape, expected_shape)

        for b in range(batch_size):
            for j in range(J):
                diff = torch.max(torch.abs(cont_paths[b, j, 0, :] - x_n[b, :])).item()
                self.assertEqual(diff, 0.0)

    def test_max_call_payoff_and_state(self):
        """Test BermudanMaxCall payoff and state augmentation."""
        prod = BermudanMaxCall(d=self.d, K=100.0, r=0.05, T=3.0, N=9)
        self.assertEqual(prod.sense, "max")
        self.assertEqual(prod.augmented_dim, self.d + 1)

        x0 = torch.tensor([[100.0, 95.0, 110.0], [90.0, 80.0, 70.0]], device=self.device)
        payoffs_0 = prod.payoff(0, x0)
        self.assertAlmostEqual(payoffs_0[0].item(), 10.0, places=4)
        self.assertAlmostEqual(payoffs_0[1].item(), 0.0, places=4)

        state_0 = prod.state(0, x0)
        self.assertEqual(state_0.shape, (2, self.d + 1))
        self.assertAlmostEqual(state_0[0, -1].item(), 10.0, places=4)
        self.assertAlmostEqual(state_0[1, -1].item(), 0.0, places=4)

        discount_expected = math.exp(-0.05 * 3.0)
        payoffs_N = prod.payoff(9, x0)
        self.assertAlmostEqual(payoffs_N[0].item(), 10.0 * discount_expected, places=4)

    def test_window_a_real_market_parameters_moments(self):
        """Test simulator with Window A real-market parameters (per-asset sigma, delta, full correlation).
        
        Asserts that:
        1. Simulated terminal prices E[S_T] match s0 * exp((r - delta) * T) within 4 SE.
        2. Simulated log return variances Var(ln(S_T/s0)) match sigma^2 * T within 4 SE.
        3. Simulated log return correlation matrix matches Ledoit-Wolf correlation within 4 SE.
        """
        import pandas as pd
        import numpy as np

        params_path = "results/phase7/window_a_parameters.csv"
        corr_path = "results/phase7/window_a_correlation_matrix.csv"
        df_params = pd.read_csv(params_path)
        vols = df_params["annualized_volatility"].values
        divs = df_params["div_yield_window_a_avg"].values
        r_val = float(df_params["risk_free_rate_r"].iloc[0])
        corr_mat = pd.read_csv(corr_path, index_col=0).values

        d = len(vols)
        s0 = 100.0
        T = 1.0
        N = 12
        n_paths = 200000

        sim = BlackScholesSimulator(
            d=d,
            s0=torch.full((d,), s0, device=self.device),
            r=r_val,
            delta=torch.tensor(divs, device=self.device, dtype=torch.float32),
            sigma=torch.tensor(vols, device=self.device, dtype=torch.float32),
            rho=torch.tensor(corr_mat, device=self.device, dtype=torch.float32),
            T=T,
            N=N,
            device=self.device,
        )

        gen = torch.Generator(device=self.device.type).manual_seed(101)
        paths = sim.simulate_paths(n_paths, generator=gen)
        s_T = paths[:, -1, :].cpu().numpy()

        # 1. Means of S_T
        exp_sT_theo = s0 * np.exp((r_val - divs) * T)
        mean_sT_emp = s_T.mean(axis=0)
        std_sT_emp = s_T.std(axis=0)
        se_mean = std_sT_emp / np.sqrt(n_paths)
        diff_mean_z = np.abs(mean_sT_emp - exp_sT_theo) / se_mean
        for i in range(d):
            self.assertLess(diff_mean_z[i], 4.0, f"Asset {i} mean z-score {diff_mean_z[i]:.2f} >= 4.0")

        # 2. Variances of log returns
        log_rets = np.log(s_T / s0)
        var_emp = log_rets.var(axis=0)
        var_theo = (vols ** 2) * T
        se_var = np.sqrt(2.0 * (var_theo ** 2) / n_paths)
        diff_var_z = np.abs(var_emp - var_theo) / se_var
        for i in range(d):
            self.assertLess(diff_var_z[i], 4.0, f"Asset {i} variance z-score {diff_var_z[i]:.2f} >= 4.0")

        # 3. Correlation matrix
        corr_emp = np.corrcoef(log_rets, rowvar=False)
        diff_corr = np.abs(corr_emp - corr_mat)
        se_corr = (1.0 - corr_mat ** 2) / np.sqrt(n_paths)
        for i in range(d):
            for j in range(i + 1, d):
                z_c = diff_corr[i, j] / se_corr[i, j]
                self.assertLess(z_c, 4.0, f"Correlation {i}-{j} z-score {z_c:.2f} >= 4.0")

    def test_log_drift_none_bitwise_identical_to_v1_2_simulated(self):
        """Assert that with log_drift=None, BlackScholesSimulator produces bitwise-identical paths
        to the v1.2-simulated tag version under the same RNG seed.
        """
        import subprocess
        import types
        from pathlib import Path

        repo_root = Path(__file__).resolve().parent.parent
        src = subprocess.check_output(
            ["git", "show", "v1.2-simulated:dos/models/black_scholes.py"],
            cwd=repo_root,
        ).decode("utf-8")

        # Load v1.2-simulated BlackScholesSimulator in an isolated module
        v12_mod = types.ModuleType("v12_bs")
        v12_mod.__package__ = "dos.models"
        exec(compile(src, "v1.2-simulated:dos/models/black_scholes.py", "exec"), v12_mod.__dict__)
        V12BlackScholes = v12_mod.BlackScholesSimulator

        sim_curr = BlackScholesSimulator(
            d=self.d,
            s0=self.s0,
            r=self.r,
            delta=self.delta,
            sigma=self.sigma,
            rho=self.rho,
            T=self.T,
            N=self.N,
            log_drift=None,
            device=self.device,
        )
        sim_v12 = V12BlackScholes(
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

        gen_curr = torch.Generator(device=self.device.type).manual_seed(98765)
        gen_v12 = torch.Generator(device=self.device.type).manual_seed(98765)

        paths_curr = sim_curr.simulate_paths(4096, generator=gen_curr)
        paths_v12 = sim_v12.simulate_paths(4096, generator=gen_v12)

        self.assertTrue(
            torch.equal(paths_curr, paths_v12),
            "Paths with log_drift=None are not bitwise-identical to v1.2-simulated!",
        )


if __name__ == "__main__":
    unittest.main()
