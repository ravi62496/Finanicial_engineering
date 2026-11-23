"""Unit tests for Phase 6: Ablations, Cheaper Upper Bounds, and CRN Greeks."""
import unittest
import math
import torch

from dos.config.loader import resolve_device
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.networks import StoppingNetwork, SharedTimeStoppingNetwork
from dos.train import train_stopping_policy
from dos.bounds import compute_lower_bound
from dos.greeks import compute_greeks
from dos.experiments.run_ablations import (
    compute_upper_bound_antithetic,
    compute_upper_bound_boundary_adaptive,
    train_with_temperature_annealing,
)


class TestPhase6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = resolve_device("auto")
        cls.d = 2
        cls.s0 = 100.0
        cls.r = 0.05
        cls.delta = 0.10
        cls.sigma = 0.20
        cls.rho = 0.0
        cls.T = 1.0
        cls.N = 3
        cls.K = 100.0

        cls.sim = BlackScholesSimulator(
            d=cls.d, s0=cls.s0, r=cls.r, delta=cls.delta, sigma=cls.sigma,
            rho=cls.rho, T=cls.T, N=cls.N, device=cls.device
        )
        cls.prod = BermudanMaxCall(d=cls.d, K=cls.K, r=cls.r, T=cls.T, N=cls.N)

        # Quick train for test policy
        cfg = {"training": {"steps_per_network": 100, "batch_size": 2048, "lr": 0.005}}
        cls.policy = train_stopping_policy(cls.sim, cls.prod, cfg)

    def test_greeks_delta_properties(self):
        """Test Greeks computation: delta must be positive and bounded by 1.0."""
        res = compute_greeks(self.sim, self.prod, self.policy, k_paths=16384, h_rel=0.01, seed=42, use_crn=True)
        self.assertIn("delta", res)
        self.assertIn("vega", res)

        for i in range(self.d):
            delta = res["delta"][f"asset_{i}"]["value"]
            se = res["delta"][f"asset_{i}"]["se"]
            self.assertGreater(delta, 0.0, f"Delta should be positive for call option, got {delta}")
            self.assertLess(delta, 1.2, f"Delta should be <= 1.0 (+noise), got {delta}")
            self.assertLess(se, 0.05, f"CRN SE should be small, got {se}")

    def test_greeks_crn_variance_reduction(self):
        """Test that CRN yields smaller standard error than independent paths."""
        crn = compute_greeks(self.sim, self.prod, self.policy, k_paths=8192, h_rel=0.02, seed=123, use_crn=True)
        indep = compute_greeks(self.sim, self.prod, self.policy, k_paths=8192, h_rel=0.02, seed=123, use_crn=False)

        se_crn = crn["delta"]["asset_0"]["se"]
        se_indep = indep["delta"]["asset_0"]["se"]
        self.assertLess(se_crn, se_indep, f"CRN SE ({se_crn:.5f}) should be strictly less than Indep SE ({se_indep:.5f})")

    def test_antithetic_upper_bound(self):
        """Test that antithetic upper bound is valid and >= lower bound."""
        l_hat, se_l, _ = compute_lower_bound(self.sim, self.prod, self.policy, k_l=65536, batch_size=32768)
        u_anti, se_u, _, _ = compute_upper_bound_antithetic(self.sim, self.prod, self.policy, k_u=128, j=512)

        # Statistical tolerance: u_anti + 3*SE >= l_hat - 3*SE
        self.assertGreaterEqual(
            u_anti + 3.0 * se_u,
            l_hat - 3.0 * se_l,
            f"Antithetic U ({u_anti:.4f}) should upper bound L ({l_hat:.4f})"
        )

    def test_boundary_adaptive_upper_bound(self):
        """Test boundary adaptive upper bound runs and returns valid bound."""
        u_adapt, se_u, t_u, _ = compute_upper_bound_boundary_adaptive(
            self.sim, self.prod, self.policy, k_u=128, j=512, j_reduced=64
        )
        self.assertGreater(u_adapt, 0.0)
        self.assertGreater(se_u, 0.0)

    def test_shared_time_network_shapes(self):
        """Test SharedTimeStoppingNetwork forward and hard_decision output shapes."""
        shared_net = SharedTimeStoppingNetwork(d=self.d, hidden_dim=30, device=self.device)
        dummy_x = torch.rand((64, self.d), device=self.device)
        dummy_g = torch.rand((64,), device=self.device)
        prob = shared_net.forward(1, self.N, dummy_x, dummy_g)
        self.assertEqual(prob.shape, (64,))
        self.assertTrue((prob >= 0.0).all() and (prob <= 1.0).all())

        dec = shared_net.hard_decision(1, self.N, dummy_x, dummy_g)
        self.assertEqual(dec.shape, (64,))
        self.assertTrue(((dec == 0.0) | (dec == 1.0)).all())


if __name__ == "__main__":
    unittest.main()
