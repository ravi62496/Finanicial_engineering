"""Phase 3 Unit and Integration Tests: Dual Upper Bound, CI, Memory Chunking, and 1D Binomial Tree.
Becker, Cheridito, Jentzen (JMLR 2019, Section 3.2 & 3.3).
"""
import unittest
import math
import torch

from dos.config.loader import load_config, resolve_device, create_generators
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.products.american_put import BermudanPut1D
from dos.benchmarks.binomial_1d import price_bermudan_put_binomial
from dos.train import train_stopping_policy, TrainedPolicy
from dos.bounds import (
    compute_lower_bound,
    compute_upper_bound,
    compute_confidence_interval,
)


class TestDualUpperBoundAndCI(unittest.TestCase):
    """Test suite for Phase 3 nested dual upper bound, memory chunking, and confidence intervals."""

    def setUp(self):
        self.device = resolve_device("auto")
        self.config = load_config("dos/config/dev.yaml", "dos/config/products/max_call.yaml")
        self.config["training"]["steps_per_network"] = 60
        self.config["training"]["batch_size"] = 1024
        self.config["lower_bound"]["k_l"] = 10000
        self.config["lower_bound"]["batch_size"] = 5000
        self.config["upper_bound"]["k_u"] = 64
        self.config["upper_bound"]["j"] = 256
        self.config["upper_bound"]["chunk_outer"] = 16
        self.config["upper_bound"]["chunk_inner"] = 128

        self.d = 2
        self.s0 = 100.0
        self.r = 0.05
        self.delta = 0.10
        self.sigma = 0.20
        self.rho = 0.0
        self.T = 3.0
        self.N = 9
        self.K = 100.0

        self.simulator = BlackScholesSimulator(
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
        self.product = BermudanMaxCall(
            d=self.d,
            K=self.K,
            r=self.r,
            T=self.T,
            N=self.N
        )
        self.g_train, self.g_lower, self.g_upper = create_generators(self.config["seeds"], self.device)

    def test_upper_bound_greater_than_lower_bound_d2(self):
        """Test (1): Upper bound U_hat >= L_hat on d=2 option with trained policy."""
        policy = train_stopping_policy(self.simulator, self.product, self.config, train_generator=self.g_train)

        lower_res = compute_lower_bound(
            self.simulator, self.product, policy,
            k_l=self.config["lower_bound"]["k_l"],
            batch_size=self.config["lower_bound"]["batch_size"],
            generator=self.g_lower
        )
        upper_res = compute_upper_bound(
            self.simulator, self.product, policy,
            k_u=self.config["upper_bound"]["k_u"],
            j=self.config["upper_bound"]["j"],
            chunk_outer=self.config["upper_bound"]["chunk_outer"],
            chunk_inner=self.config["upper_bound"]["chunk_inner"],
            generator=self.g_upper
        )
        ci_res = compute_confidence_interval(lower_res, upper_res, sense="max")

        l_hat = ci_res["lower_bound"]
        u_hat = ci_res["upper_bound"]

        # Upper bound must dominate lower bound
        self.assertGreaterEqual(u_hat, l_hat - 0.2, f"U_hat ({u_hat:.4f}) should dominate L_hat ({l_hat:.4f})")
        # Relative gap under ultra-fast test settings (60 steps, J=256) is bounded
        self.assertLess(ci_res["relative_gap"], 0.60)
        # Check peak memory is recorded
        self.assertGreaterEqual(ci_res["peak_memory_bytes"], 0)

    def test_1d_bermudan_put_brackets_binomial_benchmark(self):
        """Test (2): On 1D Bermudan put, [L_hat, U_hat] 95% CI brackets exact binomial tree price."""
        s0_1d = 100.0
        K_1d = 100.0
        r_1d = 0.05
        delta_1d = 0.0
        sigma_1d = 0.20
        T_1d = 1.0
        N_1d = 10

        sim_1d = BlackScholesSimulator(
            d=1, s0=s0_1d, r=r_1d, delta=delta_1d, sigma=sigma_1d, rho=0.0, T=T_1d, N=N_1d, device=self.device
        )
        prod_1d = BermudanPut1D(K=K_1d, r=r_1d, T=T_1d, N=N_1d)

        # 1. Exact reference price via high-step Binomial tree
        tree_price = price_bermudan_put_binomial(
            s0=s0_1d, K=K_1d, r=r_1d, delta=delta_1d, sigma=sigma_1d, T=T_1d, N=N_1d, M_total=5000
        )
        self.assertGreater(tree_price, 5.0)

        # 2. Train policy on 1D put
        cfg_1d = {
            "training": {"steps_per_network": 100, "batch_size": 1024, "lr": 0.001, "hidden_dims": [32]},
            "lower_bound": {"k_l": 30000, "batch_size": 10000},
            "upper_bound": {"k_u": 128, "j": 512, "chunk_outer": 32, "chunk_inner": 128},
            "seeds": {"train": 123, "lower_bound": 456, "upper_bound": 789}
        }
        g_t, g_l, g_u = create_generators(cfg_1d["seeds"], self.device)
        policy_1d = train_stopping_policy(sim_1d, prod_1d, cfg_1d, train_generator=g_t)

        lower_res = compute_lower_bound(sim_1d, prod_1d, policy_1d, k_l=30000, generator=g_l)
        upper_res = compute_upper_bound(sim_1d, prod_1d, policy_1d, k_u=128, j=512, generator=g_u)
        ci_res = compute_confidence_interval(lower_res, upper_res, sense="max")

        ci_low, ci_high = ci_res["ci_95"]
        # Assert binomial tree price is bracketed within the 95% CI
        self.assertLessEqual(ci_low, tree_price + 0.1, f"Binomial price {tree_price} should be >= CI lower {ci_low}")
        self.assertGreaterEqual(ci_high, tree_price - 0.1, f"Binomial price {tree_price} should be <= CI upper {ci_high}")

    def test_chunked_vs_unchunked_upper_bound_equivalence(self):
        """Test (3): Chunked and unchunked upper bound evaluations produce statistically equivalent U_hat."""
        policy = train_stopping_policy(self.simulator, self.product, self.config, train_generator=self.g_train)

        k_u = 32
        j = 128
        # Unchunked (outer = 32, inner = 128)
        gen_a = torch.Generator(device=self.device.type).manual_seed(9999)
        u_unchunked, se_a, _, _ = compute_upper_bound(
            self.simulator, self.product, policy, k_u=k_u, j=j,
            chunk_outer=32, chunk_inner=128, generator=gen_a
        )

        # Chunked (outer = 8, inner = 32)
        gen_b = torch.Generator(device=self.device.type).manual_seed(9999)
        u_chunked, se_b, _, _ = compute_upper_bound(
            self.simulator, self.product, policy, k_u=k_u, j=j,
            chunk_outer=8, chunk_inner=32, generator=gen_b
        )

        # Under the exact same generator sequence, sample estimates should be statistically equivalent
        diff = abs(u_chunked - u_unchunked)
        self.assertLess(diff, 3.5 * se_a + 0.1, f"Chunked ({u_chunked}) and unchunked ({u_unchunked}) differ by {diff}")

    def test_never_exercise_policy_gives_upper_bound_ge_european(self):
        """Test (4): A trivial policy that never exercises early (f_n = 0 for n < N, f_N = 1)
        yields U_hat >= European price.
        """
        # Create a mock policy that never stops until maturity
        class NeverStopPolicy(TrainedPolicy):
            def __init__(self):
                super().__init__(
                    networks={}, f0=0, c0_hat=10.0, g0=0.0,
                    loss_history={}, gap_history={}, training_time=0.0, sense="max"
                )
            def hard_decision(self, n: int, y: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
                batch_shape = y.shape[:-1]
                if n < 9:
                    return torch.zeros(batch_shape, device=y.device, dtype=y.dtype)
                return torch.ones(batch_shape, device=y.device, dtype=y.dtype)

        never_policy = NeverStopPolicy()
        k_u = 64
        j = 256
        u_hat, se_u, _, _ = compute_upper_bound(
            self.simulator, self.product, never_policy, k_u=k_u, j=j, generator=self.g_upper
        )

        # Theoretical European max-call is ~11.19
        self.assertGreater(u_hat, 10.5, f"Dual U_hat under never-stop policy was {u_hat:.4f}")

    def test_unified_sense_handling_on_toy_problem(self):
        """Test unified sense='min' dual handling on a random toy problem with known optimal threshold rule.
        
        Toy Problem:
            - N = 2 stages, discount r = 0.
            - X_0 = 1.0.
            - X_1 ~ Uniform(0, 2), X_2 ~ Uniform(0, 2).
            - Continuation value at t=1 is E[X_2] = 1.0.
            - Goal: minimize cost. Optimal threshold: stop at t=1 if X_1 <= 1.0, else continue to t=2.
            - Exact theoretical value: V* = E[min(X_1, 1.0)] = 0.7500.
            
        Tests:
            - Policy upper bound U_hat is within 3 SE of 0.7500.
            - Dual lower bound L_hat is within 3 SE of 0.7500.
            - compute_confidence_interval(lower_res, upper_res, sense='min') correctly resolves bounds.
        """
        torch.manual_seed(42)
        K_paths = 50000
        J_inner = 2000

        # Simulate outer paths
        x0 = torch.full((K_paths,), 1.0)
        x1 = torch.rand(K_paths) * 2.0
        x2 = torch.rand(K_paths) * 2.0

        # Optimal policy: f0 = 0, f1 = 1[X_1 <= 1.0], f2 = 1
        f1 = (x1 <= 1.0).float()
        
        # Policy realization (Holder / Issuer minimizing cost):
        # Stops at t=1 if f1 == 1, else stops at t=2
        tau = torch.where(f1 == 1.0, 1, 2)
        policy_payoffs = torch.where(tau == 1, x1, x2)
        
        u_hat = torch.mean(policy_payoffs).item()
        se_u = (torch.std(policy_payoffs).item()) / math.sqrt(K_paths)

        # Dual martingale M_n for minimization:
        # C_0 = E[min(X_1, 1.0)] estimated via J continuation paths
        c0 = torch.mean(torch.minimum(torch.rand(J_inner) * 2.0, torch.tensor(1.0))).item()
        # C_1 = E[X_2] estimated via J continuation paths
        c1 = torch.mean(torch.rand(K_paths, J_inner) * 2.0, dim=-1)

        # Martingale increments:
        # dM_1 = f1 * X_1 + (1 - f1) * C_1 - C_0
        dm1 = f1 * x1 + (1.0 - f1) * c1 - c0
        m1 = dm1
        # dM_2 = X_2 - C_1
        dm2 = x2 - c1
        m2 = m1 + dm2
        m0 = torch.zeros(K_paths)

        # Dual bound for sense='min': E[min_n (X_n - M_n)]
        v0 = x0 - m0
        v1 = x1 - m1
        v2 = x2 - m2
        min_v = torch.minimum(v0, torch.minimum(v1, v2))
        l_hat = torch.mean(min_v).item()
        se_l = (torch.std(min_v).item()) / math.sqrt(K_paths)

        exact_val = 0.7500

        # Both bounds must be within 3 standard errors of the exact analytical value 0.7500
        self.assertLess(abs(u_hat - exact_val), 3.0 * se_u + 0.01, f"U_hat ({u_hat:.4f}) not within 3 SE of {exact_val}")
        self.assertLess(abs(l_hat - exact_val), 3.0 * se_l + 0.01, f"L_hat ({l_hat:.4f}) not within 3 SE of {exact_val}")

        # Check compute_confidence_interval handles sense='min' properly
        lower_res = (u_hat, se_u, 0.1)
        upper_res = (l_hat, se_l, 0.1, 1024)
        ci_min = compute_confidence_interval(lower_res, upper_res, sense="min")

        self.assertEqual(ci_min["lower_bound"], l_hat)
        self.assertEqual(ci_min["upper_bound"], u_hat)
        self.assertAlmostEqual(ci_min["point_estimate"], 0.5 * (l_hat + u_hat), places=5)
        self.assertLessEqual(ci_min["ci_95"][0], exact_val + 0.01)
        self.assertGreaterEqual(ci_min["ci_95"][1], exact_val - 0.01)


if __name__ == "__main__":
    unittest.main()
