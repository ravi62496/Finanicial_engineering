"""Unit tests for analytical benchmarks and European lower bound arbitrage inequalities."""
import unittest
import math
from dos.benchmarks.reference_values import REFERENCE_VALUES, PAPER_TABLE1_VALUES
from dos.benchmarks.black_scholes_analytic import (
    black_scholes_call_1d,
    black_scholes_put_1d,
    european_max_call_price,
)
from dos.benchmarks.binomial_1d import price_bermudan_put_binomial


class TestBenchmarks(unittest.TestCase):
    """Test suite for benchmark pricing formulas and theoretical inequalities."""

    def test_1d_put_bermudan_ge_european(self):
        """Test that 1D Bermudan put price strictly dominates 1D European put price (early exercise premium)."""
        s0 = 100.0
        K = 100.0
        r = 0.05
        delta = 0.0
        sigma = 0.20
        T = 1.0
        N = 10

        euro_put = black_scholes_put_1d(s0, K, r, delta, sigma, T)
        berm_put = price_bermudan_put_binomial(s0, K, r, delta, sigma, T, N=N, M_total=5000)

        # Early exercise premium must be strictly non-negative
        self.assertGreaterEqual(berm_put, euro_put)
        # For put with r > 0, early exercise premium is strictly positive
        self.assertGreater(berm_put - euro_put, 0.20)

    def test_european_max_call_control_variate(self):
        """Test high-precision European max-call pricer against known properties."""
        s0 = 100.0
        K = 100.0
        r = 0.05
        delta = 0.10
        sigma = 0.20
        rho = 0.0
        T = 3.0

        # For d=1: European max-call is identical to standard 1D European call
        exact_1d = black_scholes_call_1d(s0, K, r, delta, sigma, T)
        mc_1d, se_1d = european_max_call_price(d=1, s0=s0, K=K, r=r, delta=delta, sigma=sigma, rho=rho, T=T)
        self.assertAlmostEqual(mc_1d, exact_1d, places=5)

        # For d=2: European max-call must be strictly greater than single asset call
        mc_2d, se_2d = european_max_call_price(d=2, s0=s0, K=K, r=r, delta=delta, sigma=sigma, rho=rho, T=T, n_samples=1000000)
        self.assertGreater(mc_2d, exact_1d)
        self.assertLess(se_2d, 0.02)

    def test_reference_values_schema(self):
        """Test that reference values dictionary contains all required cases."""
        for d in [2, 3]:
            for s0 in [90.0, 100.0, 110.0]:
                self.assertIn((d, s0), REFERENCE_VALUES)
                val = REFERENCE_VALUES[(d, s0)]
                self.assertIsInstance(val, float)
                self.assertGreater(val, 0.0)

        for s0 in [90.0, 100.0, 110.0]:
            self.assertIn((5, s0), REFERENCE_VALUES)
            val = REFERENCE_VALUES[(5, s0)]
            self.assertIsInstance(val, tuple)
            self.assertEqual(len(val), 2)
            self.assertLess(val[0], val[1])


if __name__ == "__main__":
    unittest.main()
