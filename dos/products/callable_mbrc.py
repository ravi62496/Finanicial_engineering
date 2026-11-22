"""Callable Multi-Barrier Reverse Convertible (Callable MBRC).
Becker, Cheridito, Jentzen (JMLR 2019, Section 4.2).
"""
import math
from typing import Optional
import torch
from .base import Product


class CallableMBRC(Product):
    """Callable Multi-Barrier Reverse Convertible (MBRC) on d assets.
    
    Paper specifications (Section 4.2, Table 3):
        - Nominal amount: F = 100
        - Strike price: K = 100
        - Barrier: B = 70 (daily monitored, M = 252 days)
        - Maturity: T = 1.0 year
        - Coupon dates: N = 12 equally spaced exercise dates (t_n = n/12)
        - Coupon: c = 7/12 per period
        - Interest rate: r = 0.0
        - Discrete dividend: delta = 5% at T_i = 0.5 (month 6)
        - Sense: 'min' (Issuer minimizes redemption + coupon costs)
        
    State:
        X_n = (S_{t_n}^1, ..., S_{t_n}^d, X_n^{d+1})
        where X_n^{d+1} in {0, 1} is 1 if the barrier B was breached on or before t_n.
        
    Payoff g(n, X_n):
        For 1 <= n <= N - 1:
            g(n, X_n) = sum_{m=1}^n c + F = n * c + F
        At maturity n = N:
            If X_N^{d+1} == 0 (barrier never breached):
                g(N, X_N) = N * c + F
            If X_N^{d+1} == 1 (barrier was breached):
                g(N, X_N) = N * c + min(F, min_{1 <= i <= d} S_T^i)
                
    CRITICAL: Issuer CANNOT redeem at date n = 0, so tau in {1, ..., N}.
    """

    def __init__(
        self,
        d: int,
        F: float = 100.0,
        K: float = 100.0,
        B: float = 70.0,
        c: float = 7.0 / 12.0,
        r: float = 0.0,
        T: float = 1.0,
        N: int = 12,
    ):
        self._d = int(d)
        self.F = float(F)
        self.K = float(K)
        self.B = float(B)
        self.c = float(c)
        self.r = float(r)
        self.T = float(T)
        self._N = int(N)
        self.dt = self.T / self._N
        self.can_stop_at_0 = False  # Issuer cannot redeem at date 0 (Paper Section 4.2)

    @property
    def sense(self) -> str:
        return "min"

    @property
    def d(self) -> int:
        return self._d

    @property
    def N(self) -> int:
        return self._N

    @property
    def augmented_dim(self) -> int:
        # Input state is (S_{t_n}, barrier_flag, g(n, X_n)) -> dimension d + 2
        return self.d + 2

    def payoff(self, n: int, x: torch.Tensor) -> torch.Tensor:
        """Compute issuer redemption cost g(n, X_n).
        
        Args:
            n: Date index (0 <= n <= N).
            x: State tensor of shape (..., d + 1) where:
               - x[..., :d] are asset prices S_n
               - x[..., d] is the barrier breach flag (1.0 if breached, 0.0 if not)
               
        Returns:
            Discounted payoff tensor of shape (...).
        """
        # x shape: (..., d + 1)
        orig_shape = x.shape[:-1]
        x_flat = x.reshape(-1, self.d + 1)
        prices = x_flat[:, :self.d]
        barrier_flag = x_flat[:, self.d]

        t_n = n * self.dt
        discount = math.exp(-self.r * t_n)
        coupons = n * self.c

        if n == 0:
            # At t=0, nominal notional
            cost = torch.full((x_flat.shape[0],), self.F, device=x.device, dtype=x.dtype)
        elif n < self.N:
            # Early redemption at dates 1..N-1: Issuer pays accrued coupons + nominal F
            cost = torch.full((x_flat.shape[0],), coupons + self.F, device=x.device, dtype=x.dtype)
        else:
            # Maturity n = N
            # If barrier breached (barrier_flag == 1): min(F, min_asset)
            # If barrier NOT breached (barrier_flag == 0): F
            min_asset, _ = torch.min(prices, dim=-1)
            breached_payment = torch.minimum(torch.full_like(min_asset, self.F), min_asset)
            unbreached_payment = torch.full_like(min_asset, self.F)

            redemption = torch.where(barrier_flag > 0.5, breached_payment, unbreached_payment)
            cost = coupons + redemption

        return (discount * cost).reshape(orig_shape)

    def state(self, n: int, x: torch.Tensor) -> torch.Tensor:
        """Construct augmented state vector Y_n = (S_n, barrier_flag, g(n, X_n)).
        
        Shape: (..., d + 2).
        """
        pay = self.payoff(n, x)
        return torch.cat([x, pay.unsqueeze(-1)], dim=-1)
