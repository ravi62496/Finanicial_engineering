"""Bermudan Max-Call Option payoff.
Becker, Cheridito, Jentzen (JMLR 2019, Section 4.1, Eq. 2 and Eq. 20).
"""
from typing import Optional
import math
import torch
from .base import Product


class BermudanMaxCall(Product):
    """Bermudan Max-Call Option on d assets.
    
    Cites paper Eq. (2) and Section 4.1:
        g(n, x) = exp(-r * t_n) * max(max_i x_i - K, 0)
        t_n = n * T / N
        Y_n = (X_n, g(n, X_n)) in R^{d+1}
    
    Attributes:
        d: Asset dimension.
        K: Strike price.
        r: Risk-free interest rate.
        T: Maturity in years.
        N: Number of exercise intervals.
    """

    def __init__(
        self,
        d: int,
        K: float,
        r: float,
        T: float,
        N: int,
    ):
        self._d = int(d)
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
        # State is X_n (d values) + g(n, X_n) (1 value) = d + 1
        return self._d + 1

    def payoff(
        self,
        n: int,
        x_n: torch.Tensor,
        aux_state: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute discounted payoff g(n, x_n) = exp(-r * t_n) * (max_i x_i - K)^+.
        
        Args:
            n: Exercise step index (0 <= n <= N).
            x_n: Asset prices, shape (..., d).
            
        Returns:
            Discounted payoff, shape (...).
        """
        t_n = n * self.dt
        discount = math.exp(-self.r * t_n)
        # Maximum over the asset dimension (last dimension)
        max_asset, _ = torch.max(x_n, dim=-1)
        raw_payoff = torch.clamp(max_asset - self.K, min=0.0)
        return discount * raw_payoff

    def state(
        self,
        n: int,
        x_n: torch.Tensor,
        aux_state: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Construct augmented state Y_n = (X_n, g(n, X_n)) in R^{d+1}.
        
        Args:
            n: Exercise step index (0 <= n <= N).
            x_n: Asset prices, shape (..., d).
            
        Returns:
            Augmented state tensor of shape (..., d + 1).
        """
        g_n = self.payoff(n, x_n, aux_state=aux_state).unsqueeze(-1)
        return torch.cat([x_n, g_n], dim=-1)
