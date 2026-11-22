"""1D American / Bermudan Put Option payoff.
"""
from typing import Optional
import math
import torch
from .base import Product


class BermudanPut1D(Product):
    """1D Bermudan Put Option on a single asset.
    
    Payoff:
        g(n, x) = exp(-r * t_n) * max(K - x, 0)
        t_n = n * T / N
        Y_n = (x, g(n, x)) in R^2
    """

    def __init__(
        self,
        K: float = 100.0,
        r: float = 0.05,
        T: float = 1.0,
        N: int = 10,
    ):
        self._d = 1
        self.K = float(K)
        self.r = float(r)
        self.T = float(T)
        self._N = int(N)
        self.dt = self.T / self._N

    @property
    def sense(self) -> str:
        return "max"

    @property
    def d(self) -> int:
        return self._d

    @property
    def N(self) -> int:
        return self._N

    @property
    def augmented_dim(self) -> int:
        return self._d + 1  # 2

    def payoff(
        self,
        n: int,
        x_n: torch.Tensor,
        aux_state: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute discounted put payoff g(n, x_n) = exp(-r * t_n) * (K - x_n)^+."""
        t_n = n * self.dt
        discount = math.exp(-self.r * t_n)
        asset = x_n.squeeze(-1) if x_n.shape[-1] == 1 else x_n[..., 0]
        raw_payoff = torch.clamp(self.K - asset, min=0.0)
        return discount * raw_payoff

    def state(
        self,
        n: int,
        x_n: torch.Tensor,
        aux_state: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Construct augmented state Y_n = (X_n, g(n, X_n)) in R^2."""
        g_n = self.payoff(n, x_n, aux_state=aux_state).unsqueeze(-1)
        return torch.cat([x_n, g_n], dim=-1)
