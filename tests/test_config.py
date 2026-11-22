"""Unit tests for configuration loader and RNG generator factory."""
import unittest
import torch
from dos.config.loader import load_config, resolve_device, parse_training_steps, create_generators


class TestConfigLoader(unittest.TestCase):
    """Test configuration loading, validation, and generator initialization."""

    def test_parse_training_steps(self):
        self.assertEqual(parse_training_steps(100, d=2), 100)
        self.assertEqual(parse_training_steps("3000 + d", d=2), 3002)
        self.assertEqual(parse_training_steps("3000 + d", d=50), 3050)
        with self.assertRaises(ValueError):
            parse_training_steps("import os", d=2)

    def test_load_config_dev_and_product(self):
        cfg = load_config("dos/config/dev.yaml", "dos/config/products/max_call.yaml")
        self.assertIn("seeds", cfg)
        self.assertIn("training", cfg)
        self.assertIn("product", cfg)
        self.assertEqual(cfg["product"]["name"], "max_call")
        self.assertEqual(cfg["product"]["d"], 2)
        self.assertEqual(cfg["product"]["K"], 100.0)

    def test_create_generators(self):
        device = resolve_device("auto")
        seeds = {"train": 42, "lower_bound": 1337, "upper_bound": 2026}
        g_train, g_lower, g_upper = create_generators(seeds, device)
        
        # Test they produce different numbers (independent)
        dev_str = device.type
        r1 = torch.randn(5, generator=g_train, device=dev_str)
        r2 = torch.randn(5, generator=g_lower, device=dev_str)
        r3 = torch.randn(5, generator=g_upper, device=dev_str)
        
        self.assertFalse(torch.allclose(r1, r2))
        self.assertFalse(torch.allclose(r1, r3))
        self.assertFalse(torch.allclose(r2, r3))


if __name__ == "__main__":
    unittest.main()
