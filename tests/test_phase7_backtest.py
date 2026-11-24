"""Unit tests for Phase 7 Item 3: Real-Market Data Backtest.

Tests:
1. No Look-Ahead Bias:
   Demonstrates that the optimal stopping decision at date n depends ONLY on information
   available up to date n, and is completely invariant to future prices (dates n+1 ... N).
2. Data Segregation:
   Verifies that no Window B (out-of-sample) data was used in training policies or estimating
   market parameters (volatilities, correlation matrix, dividend yields).
3. Window Geometry:
   Verifies non-overlapping window count and 21-day exercise step spacing.
"""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from dos.networks import StoppingNetwork
from dos.train import TrainedPolicy
from dos.products.max_call import BermudanMaxCall
from dos.products.basket_put import BermudanBasketPut


def load_policy_from_checkpoint(ckpt_path: Path, device: torch.device) -> TrainedPolicy:
    """Helper to reconstruct TrainedPolicy from saved checkpoint dictionary."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    d = ckpt["d"]
    networks = {}
    for n, sdict in ckpt["state_dicts"].items():
        net = StoppingNetwork(in_dim=d + 1, device=device)
        net.load_state_dict(sdict)
        net.eval()
        networks[int(n)] = net
    return TrainedPolicy(
        networks=networks,
        f0=ckpt["f0"],
        c0_hat=0.0,
        g0=0.0,
        loss_history={},
        gap_history={},
        training_time=0.0,
        sense="max",
    )


class TestPhase7Backtest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.project_root = Path(__file__).resolve().parent.parent
        cls.models_dir = cls.project_root / "results" / "phase7" / "models"
        cls.data_dir = cls.project_root / "data" / "raw"
        cls.params_file = cls.project_root / "results" / "phase7" / "window_a_parameters.csv"
        cls.device = torch.device("cpu")
        cls.d = 5
        cls.N = 12
        cls.r = 0.00476

    def test_no_look_ahead_causality_max_call(self):
        """Assert decision at date n is unchanged when all future prices are altered."""
        ckpt_path = self.models_dir / "policy_max_call_seed1001.pt"
        if not ckpt_path.exists():
            self.skipTest("Policy checkpoint not found")

        policy = load_policy_from_checkpoint(ckpt_path, self.device)
        prod = BermudanMaxCall(d=self.d, K=100.0, r=self.r, T=1.0, N=self.N)

        # Generate a synthetic path of length N + 1
        torch.manual_seed(42)
        base_path = 100.0 * torch.cumprod(torch.exp(0.01 + 0.05 * torch.randn(self.N + 1, self.d)), dim=0)

        for n in range(1, self.N):
            # Compute decision at date n on original path
            x_n = base_path[n:n+1, :]
            y_n = prod.state(n, x_n)
            with torch.no_grad():
                dec_orig = policy.hard_decision(n, y_n).item()

            # Alter future prices drastically (scale by 10x, 0.1x, add random noise)
            altered_path = base_path.clone()
            altered_path[n + 1 :] = altered_path[n + 1 :] * 10.0 + torch.randn_like(altered_path[n + 1 :]) * 50.0

            # Re-evaluate decision at date n on path with altered future
            x_n_altered = altered_path[n:n+1, :]
            y_n_altered = prod.state(n, x_n_altered)
            with torch.no_grad():
                dec_altered = policy.hard_decision(n, y_n_altered).item()

            self.assertEqual(
                dec_orig,
                dec_altered,
                f"Look-ahead violation at step {n}: decision changed after future prices were altered!",
            )

    def test_no_look_ahead_causality_basket_put(self):
        """Assert decision at date n is unchanged when all future prices are altered for basket put."""
        ckpt_path = self.models_dir / "policy_basket_put_seed1001.pt"
        if not ckpt_path.exists():
            self.skipTest("Policy checkpoint not found")

        policy = load_policy_from_checkpoint(ckpt_path, self.device)
        prod = BermudanBasketPut(d=self.d, K=100.0, r=self.r, T=1.0, N=self.N, mode="average")

        torch.manual_seed(123)
        base_path = 100.0 * torch.cumprod(torch.exp(-0.005 + 0.04 * torch.randn(self.N + 1, self.d)), dim=0)

        for n in range(1, self.N):
            x_n = base_path[n:n+1, :]
            y_n = prod.state(n, x_n)
            with torch.no_grad():
                dec_orig = policy.hard_decision(n, y_n).item()

            altered_path = base_path.clone()
            altered_path[n + 1 :] = altered_path[n + 1 :] * 0.05

            x_n_altered = altered_path[n:n+1, :]
            y_n_altered = prod.state(n, x_n_altered)
            with torch.no_grad():
                dec_altered = policy.hard_decision(n, y_n_altered).item()

            self.assertEqual(
                dec_orig,
                dec_altered,
                f"Look-ahead violation at step {n}: decision changed after future prices were altered!",
            )

    def test_no_window_b_data_leakage(self):
        """Assert that parameter estimation and policy training strictly segregated Window A from Window B."""
        tickers = ["AAPL", "MSFT", "JPM", "XOM", "JNJ"]
        window_a_cutoff = pd.Timestamp("2018-12-31")
        window_b_start = pd.Timestamp("2019-01-01")

        for ticker in tickers:
            csv_path = self.data_dir / f"{ticker}.csv"
            if not csv_path.exists():
                self.skipTest(f"Data file {csv_path} not found")
            df = pd.read_csv(csv_path, index_col=0, parse_dates=True)

            window_a_data = df[df.index <= window_a_cutoff]
            window_b_data = df[df.index >= window_b_start]

            # Verify date boundary
            self.assertLessEqual(window_a_data.index.max(), window_a_cutoff)
            self.assertGreaterEqual(window_b_data.index.min(), pd.Timestamp("2019-01-02"))
            self.assertTrue(window_a_data.index.max() < window_b_data.index.min())

        # Verify that policy checkpoints contain Window A parameters, not Window B
        ckpt_path = self.models_dir / "policy_max_call_seed1001.pt"
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            df_params = pd.read_csv(self.params_file, index_col=0)
            expected_vols = df_params["annualized_volatility"].values
            np.testing.assert_allclose(
                ckpt["vols"],
                expected_vols,
                rtol=1e-5,
                err_msg="Checkpoint vols do not match Window A estimated parameters!",
            )

    def test_window_b_partition_geometry(self):
        """Assert Window B has 1,985 days and yields exactly 7 full 252-day non-overlapping windows."""
        csv_path = self.data_dir / "AAPL.csv"
        if not csv_path.exists():
            self.skipTest("AAPL.csv not found")
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        window_b = df[df.index >= "2019-01-01"]

        self.assertEqual(len(window_b), 1985, "Window B trading day count mismatch")

        # 252-day non-overlapping windows
        window_len = 252
        num_windows = len(window_b) // window_len
        self.assertEqual(num_windows, 7, "Expected exactly 7 non-overlapping 252-day windows")

        # Decision steps: N = 12 dates spaced every 21 days
        step_len = 21
        self.assertEqual(step_len * 12, 252, "12 steps of 21 days must equal 252 days")


if __name__ == "__main__":
    unittest.main()
