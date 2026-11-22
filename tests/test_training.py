"""Unit and integration tests for backward induction training and lower bound estimation.
Becker, Cheridito, Jentzen (JMLR 2019, Section 2.3 & 3.1).
"""
import unittest
import torch
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.train import train_stopping_policy
from dos.bounds import compute_lower_bound
from dos.config.loader import load_config, resolve_device, create_generators


class TestTrainingAndLowerBound(unittest.TestCase):
    """Test suite for backward induction policy training and lower bound computation."""

    def setUp(self):
        self.device = resolve_device("auto")
        self.config = load_config("dos/config/dev.yaml", "dos/config/products/max_call.yaml")
        # Ensure fast test run
        self.config["training"]["steps_per_network"] = 60
        self.config["training"]["batch_size"] = 1024
        self.config["lower_bound"]["k_l"] = 20000
        self.config["lower_bound"]["batch_size"] = 10000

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

    def test_fresh_batch_training_and_gap_logging(self):
        """Test backward induction training loop with fresh batches, eval-mode freezing, and soft/hard gap logging."""
        policy = train_stopping_policy(
            simulator=self.simulator,
            product=self.product,
            config=self.config,
            train_generator=self.g_train
        )

        # Check all N-1 networks are present
        self.assertEqual(len(policy.networks), self.N - 1)
        for n in range(1, self.N):
            net = policy.networks[n]
            # Must be frozen in eval mode
            self.assertFalse(net.training)
            for p in net.parameters():
                self.assertFalse(p.requires_grad)

            # Check loss and gap histories
            self.assertIn(n, policy.loss_history)
            self.assertEqual(len(policy.loss_history[n]), 60)
            self.assertIn(n, policy.gap_history)
            self.assertEqual(len(policy.gap_history[n]), 60)
            # Gap should be non-negative
            self.assertTrue(all(g >= 0.0 for g in policy.gap_history[n]))

        # Time 0 decision
        self.assertIn(policy.f0, [0, 1])
        # For Bermudan max-call, stopping at t=0 when s0=K=100 gives payoff 0,
        # continuation value C0_hat is positive (~13.9), so f0 must be 0!
        self.assertEqual(policy.f0, 0)
        self.assertGreater(policy.c0_hat, 5.0)

    def test_lower_bound_streaming_d2(self):
        """Test lower bound estimation on d=2, s0=100 with dev config."""
        policy = train_stopping_policy(
            simulator=self.simulator,
            product=self.product,
            config=self.config,
            train_generator=self.g_train
        )

        k_l = self.config["lower_bound"]["k_l"]
        l_hat, se_l, t_l = compute_lower_bound(
            simulator=self.simulator,
            product=self.product,
            policy=policy,
            k_l=k_l,
            batch_size=self.config["lower_bound"]["batch_size"],
            generator=self.g_lower
        )

        # Published reference for d=2, s0=100 is 13.902 (Table 1)
        # Even with 60 dev steps, l_hat should be in [11.5, 15.5]
        self.assertGreater(l_hat, 11.5)
        self.assertLess(l_hat, 15.5)
        self.assertGreater(se_l, 0.0)
        self.assertLess(se_l, 0.5)
        self.assertGreater(t_l, 0.0)


if __name__ == "__main__":
    unittest.main()
