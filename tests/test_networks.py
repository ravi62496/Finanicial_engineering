"""Unit tests for StoppingNetwork architecture, initialization, and batch independence.
Becker, Cheridito, Jentzen (JMLR 2019, Section 2.2).
"""
import unittest
import torch
from dos.networks import StoppingNetwork
from dos.config.loader import resolve_device


class TestStoppingNetwork(unittest.TestCase):
    """Test suite for neural stopping network."""

    def setUp(self):
        self.device = resolve_device("auto")
        self.d = 3
        self.in_dim = self.d + 1  # 4
        self.net = StoppingNetwork(
            in_dim=self.in_dim,
            hidden_dims=[self.d + 40],
            device=self.device
        )

    def test_network_shapes_and_probability_bounds(self):
        """Test output shape and ensure probabilities lie strictly in (0, 1)."""
        batch_size = 64
        x = torch.randn(batch_size, self.in_dim, device=self.device)
        prob = self.net(x)
        self.assertEqual(prob.shape, (batch_size,))
        self.assertTrue(torch.all(prob > 0.0))
        self.assertTrue(torch.all(prob < 1.0))

    def test_xavier_initialization(self):
        """Test that linear layer weights follow Xavier uniform distribution."""
        for m in self.net.net:
            if isinstance(m, torch.nn.Linear):
                fan_in = m.in_features
                fan_out = m.out_features
                limit = (6.0 / (fan_in + fan_out)) ** 0.5
                self.assertTrue(torch.all(m.weight >= -limit - 1e-4))
                self.assertTrue(torch.all(m.weight <= limit + 1e-4))
                # Bias initialized to zero
                self.assertEqual(torch.max(torch.abs(m.bias)).item(), 0.0)

    def test_batch_independence_of_hard_decision(self):
        """CRITICAL TEST: Verify that a path's hard decision does NOT depend on other paths in the batch.
        
        Because net.eval() is used, BatchNorm uses frozen running statistics instead of batch statistics,
        guaranteeing that evaluating path A in isolation produces the EXACT same decision as evaluating
        path A embedded in arbitrary batches.
        """
        # Train network on dummy data to populate BatchNorm running mean and var
        self.net.train()
        optimizer = torch.optim.SGD(self.net.parameters(), lr=0.01)
        for _ in range(10):
            dummy_batch = torch.randn(128, self.in_dim, device=self.device)
            loss = torch.mean(self.net(dummy_batch))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Fix a single test path A
        path_a = torch.tensor([[110.0, 95.0, 102.0, 10.0]], device=self.device)  # Shape (1, in_dim)
        decision_alone = self.net.hard_decision(path_a)

        # Embed path A in Batch 1 of 50 completely different random paths
        batch_1 = torch.cat([path_a, torch.randn(50, self.in_dim, device=self.device) * 200.0], dim=0)
        decision_in_batch_1 = self.net.hard_decision(batch_1)[0:1]

        # Embed path A in Batch 2 of 500 different paths with negative values
        batch_2 = torch.cat([path_a, -torch.abs(torch.randn(500, self.in_dim, device=self.device))], dim=0)
        decision_in_batch_2 = self.net.hard_decision(batch_2)[0:1]

        # Assert strict equality
        self.assertEqual(
            decision_alone.item(), decision_in_batch_1.item(),
            "Hard decision on path A changed when embedded in Batch 1!"
        )
        self.assertEqual(
            decision_alone.item(), decision_in_batch_2.item(),
            "Hard decision on path A changed when embedded in Batch 2!"
        )

    def test_temperature_scaling(self):
        """Test temperature scaling on sigmoid output."""
        net_high_t = StoppingNetwork(in_dim=self.in_dim, temperature=10.0, device=self.device)
        net_low_t = StoppingNetwork(in_dim=self.in_dim, temperature=0.1, device=self.device)
        
        # Copy weights
        net_low_t.load_state_dict(net_high_t.state_dict())
        
        x = torch.randn(32, self.in_dim, device=self.device)
        prob_high = net_high_t(x)
        prob_low = net_low_t(x)
        
        # High temperature pushes probabilities closer to 0.5
        dist_high = torch.abs(prob_high - 0.5)
        dist_low = torch.abs(prob_low - 0.5)
        self.assertTrue(torch.all(dist_high <= dist_low + 1e-4))


if __name__ == "__main__":
    unittest.main()
