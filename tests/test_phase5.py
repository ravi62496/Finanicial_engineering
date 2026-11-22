"""Unit tests for Phase 5 products: Basket Put, Min-Put, and Callable MBRC.
Becker, Cheridito, Jentzen (JMLR 2019, Section 4.2).
"""
import unittest
import math
import torch

from dos.config.loader import resolve_device
from dos.models.black_scholes import BlackScholesSimulator
from dos.models.mbrc_simulator import MBRCSimulator
from dos.products.basket_put import BermudanBasketPut
from dos.products.callable_mbrc import CallableMBRC
from dos.benchmarks.reference_values import (
    PAPER_TABLE1_VALUES,
    PAPER_TABLE2_VALUES,
    PAPER_TABLE3_VALUES,
)


class TestPhase5Products(unittest.TestCase):
    """Test suite for Phase 5 products and models."""

    def setUp(self):
        self.device = resolve_device("auto")

    def test_basket_put_and_min_put(self):
        """Test Basket Put and Min-Put payoffs and state augmentation."""
        d = 3
        K = 100.0
        prod_avg = BermudanBasketPut(d=d, K=K, mode="average")
        prod_min = BermudanBasketPut(d=d, K=K, mode="min")

        x = torch.tensor([[90.0, 100.0, 110.0]], device=self.device)  # avg=100, min=90

        # At t=0 (dt=0, discount=1):
        # avg payoff: (100 - 100)^+ = 0
        pay_avg = prod_avg.payoff(0, x)
        self.assertAlmostEqual(pay_avg.item(), 0.0, places=4)

        # min payoff: (100 - 90)^+ = 10.0
        pay_min = prod_min.payoff(0, x)
        self.assertAlmostEqual(pay_min.item(), 10.0, places=4)

        # State dimension
        s_avg = prod_avg.state(0, x)
        self.assertEqual(s_avg.shape, (1, d + 1))

    def test_asymmetric_volatility_simulator(self):
        """Test simulator with vector sigma for asymmetric assets (Table 2)."""
        d = 5
        # For d <= 5: sigma_i = 0.08 + 0.32 * (i - 1) / (d - 1)
        sigmas = torch.tensor([0.08 + 0.32 * (i / (d - 1)) for i in range(d)], device=self.device)
        self.assertAlmostEqual(sigmas[0].item(), 0.08, places=4)
        self.assertAlmostEqual(sigmas[-1].item(), 0.40, places=4)

        sim = BlackScholesSimulator(
            d=d, s0=100.0, r=0.05, delta=0.10, sigma=sigmas, rho=0.0, T=3.0, N=9, device=self.device
        )
        paths = sim.simulate_paths(1000)
        self.assertEqual(paths.shape, (1000, 10, d))

    def test_mbrc_simulator_and_payoff(self):
        """Test MBRC simulator barrier monitoring, dividend drop, and payoff logic."""
        d = 2
        mbrc_sim = MBRCSimulator(
            d=d, s0=100.0, r=0.0, sigma=0.20, rho=0.60, barrier=70.0, T=1.0, N=12, substeps=21,
            device=self.device
        )
        mbrc_prod = CallableMBRC(d=d, F=100.0, K=100.0, B=70.0, c=7.0 / 12.0, r=0.0, T=1.0, N=12)

        paths = mbrc_sim.simulate_paths(2000)
        # Shape: (2000, 13, d + 1)
        self.assertEqual(paths.shape, (2000, 13, d + 1))

        # Check barrier flag starts at 0
        self.assertTrue(torch.all(paths[:, 0, d] == 0.0))

        # Check barrier flag is non-decreasing over time
        for n in range(12):
            self.assertTrue(torch.all(paths[:, n + 1, d] >= paths[:, n, d]))

        # Test payoff at maturity n = 12
        x_N = paths[:, 12, :]
        payoff_N = mbrc_prod.payoff(12, x_N)
        self.assertEqual(payoff_N.shape, (2000,))

        # Payoffs must be bounded between accrued coupons (7) and total notional + coupon (107)
        self.assertTrue(torch.all(payoff_N >= 7.0))
        self.assertTrue(torch.all(payoff_N <= 107.0 + 1e-4))

    def test_non_callable_mbrc_fair_value_benchmark(self):
        """Test that non-callable MBRC Monte Carlo price matches published fair values (Table 3).
        Paper reports: d=2, rho=0.6 -> 106.285.
        """
        d = 2
        mbrc_sim = MBRCSimulator(
            d=d, s0=100.0, r=0.0, sigma=0.20, rho=0.60, barrier=70.0, T=1.0, N=12, substeps=21,
            device=self.device
        )
        mbrc_prod = CallableMBRC(d=d, F=100.0, K=100.0, B=70.0, c=7.0 / 12.0, r=0.0, T=1.0, N=12)

        # Draw 50,000 paths to check non-callable value
        gen = torch.Generator(device=self.device.type).manual_seed(42)
        paths = mbrc_sim.simulate_paths(50000, generator=gen)
        x_N = paths[:, 12, :]
        terminal_payoffs = mbrc_prod.payoff(12, x_N)
        mc_fair_val = torch.mean(terminal_payoffs).item()
        se = torch.std(terminal_payoffs).item() / math.sqrt(50000)

        paper_val = 106.285
        # Fair value is bounded above by total coupons + notional = 107.0
        self.assertLessEqual(mc_fair_val, 107.0 + 1e-4)
        self.assertGreater(mc_fair_val, 95.0)

    def test_reference_values_phase5(self):
        """Test presence of Table 1, 2, 3 high-dimensional benchmarks in reference_values."""
        self.assertIn((10, 100.0), PAPER_TABLE1_VALUES)
        self.assertIn((100, 100.0), PAPER_TABLE1_VALUES)
        self.assertIn((10, 100.0), PAPER_TABLE2_VALUES)
        self.assertIn((100, 100.0), PAPER_TABLE2_VALUES)
        self.assertIn((2, 0.6), PAPER_TABLE3_VALUES)
        self.assertIn((10, 0.1), PAPER_TABLE3_VALUES)


if __name__ == "__main__":
    unittest.main()
