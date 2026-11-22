"""Bermudan Basket Put and Min-Put Options.
High-dimensional American / Bermudan put options on multi-asset baskets.
"""
from typing import Optional, Literal
import math
import torch
from .base import Product


class BermudanBasketPut(Product):
    """Bermudan Basket Put Option on d assets.
    
    Payoff modes:
        - "average": Discounted payoff g(n, x) = exp(-r * t_n) * (K - (1/d) * sum_i x_i)^+
        - "min": Discounted payoff g(n, x) = exp(-r * t_n) * (K - min_i x_i)^+ (min-put)
        
    State representation:
        Y_n = (X_n, g(n, X_n)), shape (..., d + 1)
    """

    def __init__(
        self,
        d: int,
        K: float = 100.0,
        r: float = 0.05,
        T: float = 3.0,
        N: int = 9,
        mode: Literal["average", "min"] = "average",
    ):
        self._d = int(d)
        self.K = float(K)
        self.r = float(r)
        self.T = float(T)
        self._N = int(N)
        self.dt = self.T / self._N
        self.mode = mode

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
        return self.d + 1

    def payoff(self, n: int, x: torch.Tensor) -> torch.Tensor:
        """Discounted payoff g(n, x) = exp(-r * t_n) * (K - S_agg)^+."""
        t_n = n * self.dt
        discount = math.exp(-self.r * t_n)

        if self.mode == "average":
            agg_price = torch.mean(x, dim=-1)
        elif self.mode == "min":
            agg_price, _ = torch.min(x, dim=-1)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        intrinsic = torch.clamp(self.K - agg_price, min=0.0)
        return discount * intrinsic

    def state(self, n: int, x: torch.Tensor) -> torch.Tensor:
        """Augmented state vector Y_n = (X_n, g(n, X_n)) in R^{d+1}."""
        pay = self.payoff(n, x)
        return torch.cat([x, pay.unsqueeze(-1)], dim=-1)
