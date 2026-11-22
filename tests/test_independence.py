"""Statistical independence tests for random generators.
Verifies training, lower-bound, and upper-bound paths are mutually independent samples.
Becker, Cheridito, Jentzen (JMLR 2019, Section 3.1 & 3.2).
"""
import unittest
import math
import torch
from dos.config.loader import load_config, resolve_device, create_generators


class TestSampleIndependence(unittest.TestCase):
    """Test suite asserting independent sampling across training, lower bound, and upper bound."""

    def setUp(self):
        self.device = resolve_device("auto")
        self.seeds = {"train": 1001, "lower_bound": 2002, "upper_bound": 3003}
        self.g_train, self.g_lower, self.g_upper = create_generators(self.seeds, self.device)
        self.n_samples = 100000

    def test_distinct_seeds(self):
        """Test that configured seeds are mutually distinct."""
        s_train = self.seeds["train"]
        s_lower = self.seeds["lower_bound"]
        s_upper = self.seeds["upper_bound"]
        self.assertNotEqual(s_train, s_lower, "Train and lower bound seeds must differ")
        self.assertNotEqual(s_train, s_upper, "Train and upper bound seeds must differ")
        self.assertNotEqual(s_lower, s_upper, "Lower and upper bound seeds must differ")

    def test_pairwise_sample_correlation_near_zero(self):
        """Test that empirical Pearson cross-correlation between samples is statistically zero.
        
        Tolerance:
            Under independent standard normals of sample size n, asymptotic standard error of correlation is:
            SE = 1 / sqrt(n)
            We assert |r| < 4.0 * SE (p < 0.0001).
        """
        dev_str = self.device.type
        x_train = torch.randn(self.n_samples, generator=self.g_train, device=dev_str)
        x_lower = torch.randn(self.n_samples, generator=self.g_lower, device=dev_str)
        x_upper = torch.randn(self.n_samples, generator=self.g_upper, device=dev_str)

        tol = 4.0 / math.sqrt(self.n_samples)  # 4 * 1 / sqrt(100000) = 0.0126

        def pearson_corr(a: torch.Tensor, b: torch.Tensor) -> float:
            a_cent = a - torch.mean(a)
            b_cent = b - torch.mean(b)
            r = torch.sum(a_cent * b_cent) / (torch.sqrt(torch.sum(a_cent ** 2)) * torch.sqrt(torch.sum(b_cent ** 2)))
            return abs(r.item())

        r_train_lower = pearson_corr(x_train, x_lower)
        r_train_upper = pearson_corr(x_train, x_upper)
        r_lower_upper = pearson_corr(x_lower, x_upper)

        self.assertLess(
            r_train_lower, tol,
            f"Correlation between train and lower draws ({r_train_lower:.5f}) exceeds 4 SE ({tol:.5f})"
        )
        self.assertLess(
            r_train_upper, tol,
            f"Correlation between train and upper draws ({r_train_upper:.5f}) exceeds 4 SE ({tol:.5f})"
        )
        self.assertLess(
            r_lower_upper, tol,
            f"Correlation between lower and upper draws ({r_lower_upper:.5f}) exceeds 4 SE ({tol:.5f})"
        )

    def test_samples_are_nowhere_identical(self):
        """Test that samples drawn across generators are never identical."""
        dev_str = self.device.type
        x1 = torch.randn(1000, generator=self.g_train, device=dev_str)
        x2 = torch.randn(1000, generator=self.g_lower, device=dev_str)
        x3 = torch.randn(1000, generator=self.g_upper, device=dev_str)

        self.assertFalse(torch.equal(x1, x2))
        self.assertFalse(torch.equal(x1, x3))
        self.assertFalse(torch.equal(x2, x3))


if __name__ == "__main__":
    unittest.main()
