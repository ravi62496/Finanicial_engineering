"""MBRC Black-Scholes Simulator with Daily Barrier Monitoring and Discrete Dividends.
Becker, Cheridito, Jentzen (JMLR 2019, Section 4.2).
"""
from typing import Dict, Optional, Tuple, Union
import math
import torch
from .base import Simulator
from .black_scholes import BlackScholesSimulator


class MBRCSimulator(Simulator):
    """Black-Scholes simulator tracking continuous barrier events for Callable MBRC.
    
    Augmented Markov state at each exercise date n:
        X_n = (S_{t_n}^1, ..., S_{t_n}^d, X_n^{d+1})
    where X_n^{d+1} in {0.0, 1.0} indicates whether min_{1<=i<=d} min_{u <= t_n} S_u^i <= B.
    
    Daily monitoring: M = 252 days across N = 12 exercise periods (21 substeps per period).
    Discrete dividend: 100 * (1 - delta) at T_i = 0.5 (month 6).
    """

    def __init__(
        self,
        d: int,
        s0: float = 100.0,
        r: float = 0.0,
        sigma: float = 0.20,
        rho: float = 0.60,
        barrier: float = 70.0,
        T: float = 1.0,
        N: int = 12,
        substeps: int = 21,
        dividend_rate: float = 0.05,
        dividend_time: float = 0.5,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        self._d = d
        self._T = float(T)
        self._N = int(N)
        self._dt = self._T / self._N
        self.barrier = float(barrier)
        self.device = device or torch.device("cpu")
        self.dtype = dtype

        discrete_div = {"time": dividend_time, "rate": dividend_rate}
        self.bs_sim = BlackScholesSimulator(
            d=d,
            s0=s0,
            r=r,
            delta=0.0,  # continuous dividend is 0; discrete dividend applied at T_i
            sigma=sigma,
            rho=rho,
            T=T,
            N=N,
            substeps=substeps,
            discrete_dividend=discrete_div,
            device=self.device,
            dtype=self.dtype,
        )

    @property
    def d(self) -> int:
        return self._d

    @property
    def N(self) -> int:
        return self._N

    @property
    def T(self) -> float:
        return self._T

    @property
    def dt(self) -> float:
        return self._dt

    @property
    def s0(self) -> torch.Tensor:
        """Initial augmented state (S_0, barrier_flag) at t = 0."""
        init_state = torch.empty(self._d + 1, device=self.device, dtype=self.dtype)
        init_state[:self._d] = self.bs_sim.s0
        init_state[self._d] = 0.0
        return init_state

    def simulate_paths(
        self,
        n_paths: int,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """Simulate (S_{t_n}, barrier_flag) for n = 0, ..., N.
        
        Returns:
            Tensor of shape (n_paths, N + 1, d + 1).
        """
        paths = torch.empty((n_paths, self._N + 1, self._d + 1), device=self.device, dtype=self.dtype)
        total_substeps = self._N * self.bs_sim.substeps
        dt_sub = self.bs_sim._dt_sub

        # Generate all substeps in one batched tensor
        z_ind = torch.randn(
            (n_paths, total_substeps, self._d),
            generator=generator,
            device=self.device,
            dtype=self.dtype
        )
        z_corr = z_ind @ self.bs_sim.L.T
        log_ret = self.bs_sim.drift_sub + self.bs_sim.vol_sub * z_corr

        # Check discrete dividend across substeps
        for s in range(total_substeps):
            t_start = s * dt_sub
            t_end = t_start + dt_sub
            div_factor = self.bs_sim._check_dividend_jump(t_start, t_end)
            if div_factor is not None:
                log_ret[:, s, :] += torch.log(div_factor)
                break

        # Cumulative asset prices
        all_s = self.bs_sim.s0 * torch.exp(torch.cumsum(log_ret, dim=1))

        # Barrier monitoring across all substeps
        min_assets = torch.amin(all_s, dim=-1)  # shape (n_paths, total_substeps)
        breached = (min_assets <= self.barrier).to(dtype=self.dtype)
        cum_breached = torch.cummax(breached, dim=1)[0]

        # Initial date n = 0
        paths[:, 0, :self._d] = self.bs_sim.s0
        paths[:, 0, self._d:] = 0.0

        # Exercise dates n = 1 .. N
        substeps = self.bs_sim.substeps
        for n in range(1, self._N + 1):
            sub_idx = n * substeps - 1
            paths[:, n, :self._d] = all_s[:, sub_idx, :]
            paths[:, n, self._d:] = cum_breached[:, sub_idx].unsqueeze(-1)

        return paths

    def simulate_step(
        self,
        x_curr: torch.Tensor,
        n: int,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Advance augmented state (S_n, barrier_flag) from date n to n + 1."""
        prices = x_curr[:, :self._d]
        curr_barrier = x_curr[:, self._d:]

        next_prices, min_in_period = self.bs_sim.simulate_step(prices, n, generator=generator)
        breached_now = (min_in_period <= self.barrier).to(dtype=self.dtype)
        next_barrier = torch.maximum(curr_barrier, breached_now)

        x_next = torch.cat([next_prices, next_barrier], dim=-1)
        return x_next, min_in_period

    def simulate_continuation(
        self,
        x_n: torch.Tensor,
        n: int,
        J: int,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """Simulate J continuation paths departing from x_n = (S_n, barrier_flag) at date n.
        
        Args:
            x_n: Starting states, shape (batch_size, d + 1).
            n: Starting date index (0 <= n < N).
            J: Number of continuation paths.
            generator: PyTorch RNG generator.
            
        Returns:
            Tensor of shape (batch_size, J, (N - n) + 1, d + 1).
        """
        batch_size = x_n.shape[0]
        n_steps_rem = self._N - n
        substeps = self.bs_sim.substeps
        total_substeps_rem = n_steps_rem * substeps
        dt_sub = self.bs_sim._dt_sub

        out = torch.empty((batch_size, J, n_steps_rem + 1, self._d + 1), device=self.device, dtype=self.dtype)
        x_n_expanded = x_n.unsqueeze(1).expand(batch_size, J, self._d + 1)
        out[:, :, 0, :] = x_n_expanded

        if n_steps_rem == 0:
            return out

        b_total = batch_size * J
        start_prices = x_n[:, :self._d].unsqueeze(1).expand(batch_size, J, self._d).reshape(b_total, self._d)
        start_barrier = x_n[:, self._d:].unsqueeze(1).expand(batch_size, J, 1).reshape(b_total, 1)

        z_ind = torch.randn(
            (b_total, total_substeps_rem, self._d),
            generator=generator,
            device=self.device,
            dtype=self.dtype
        )
        z_corr = z_ind @ self.bs_sim.L.T
        log_ret = self.bs_sim.drift_sub + self.bs_sim.vol_sub * z_corr

        t_base = n * self._dt
        for s in range(total_substeps_rem):
            t_start = t_base + s * dt_sub
            t_end = t_start + dt_sub
            div_factor = self.bs_sim._check_dividend_jump(t_start, t_end)
            if div_factor is not None:
                log_ret[:, s, :] += torch.log(div_factor)
                break

        all_s = start_prices.unsqueeze(1) * torch.exp(torch.cumsum(log_ret, dim=1))
        min_assets = torch.amin(all_s, dim=-1)
        breached = (min_assets <= self.barrier).to(dtype=self.dtype)
        cum_breached = torch.cummax(breached, dim=1)[0].unsqueeze(-1)
        effective_barrier = torch.maximum(start_barrier, cum_breached)

        for step_idx in range(1, n_steps_rem + 1):
            sub_idx = step_idx * substeps - 1
            step_prices = all_s[:, sub_idx, :].reshape(batch_size, J, self._d)
            step_barrier = effective_barrier[:, sub_idx, :].reshape(batch_size, J, 1)
            out[:, :, step_idx, :self._d] = step_prices
            out[:, :, step_idx, self._d:] = step_barrier

        return out
