"""Multi-dimensional Black-Scholes simulator.
Becker, Cheridito, Jentzen (JMLR 2019, Section 4.1, Eq. 20 and Section 4.2, Eq. 21).
"""
from typing import Dict, Generator, Optional, Tuple, Union
import math
import torch
from .base import Simulator


class BlackScholesSimulator(Simulator):
    """Multi-dimensional Black-Scholes model with correlated Brownian motions.
    
    Implements paper Eq. (20):
        S_t^i = s_0^i * exp((r - delta_i - sigma_i^2 / 2) * t + sigma_i * W_t^i)
    and paper Eq. (21) for discrete dividend jump at T_i = 0.5:
        S_t^i = s_0^i * (1 - delta_i * 1_{t >= T_i}) * exp((r - sigma_i^2 / 2) * t + sigma_i * W_t^i)
    
    Attributes:
        d: Asset dimension.
        s0: Spot prices, shape (d,).
        r: Risk-free interest rate.
        delta: Continuous dividend yield, shape (d,).
        sigma: Asset volatilities, shape (d,).
        rho: Constant correlation or full (d, d) correlation matrix.
        T: Maturity in years.
        N: Number of exercise intervals.
        substeps: Number of substeps per exercise period (default 1).
        discrete_dividend: Optional dict with {"time": T_i, "rate": delta_rate}.
        device: PyTorch device.
        dtype: PyTorch floating-point dtype.
    """

    def __init__(
        self,
        d: int,
        s0: Union[float, torch.Tensor],
        r: float,
        delta: Union[float, torch.Tensor],
        sigma: Union[float, torch.Tensor],
        rho: Union[float, torch.Tensor],
        T: float,
        N: int,
        substeps: int = 1,
        discrete_dividend: Optional[Dict[str, float]] = None,
        log_drift: Optional[Union[float, torch.Tensor]] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        self._d = d
        self._T = float(T)
        self._N = int(N)
        self._dt = self._T / self._N
        self._substeps = int(substeps)
        self._dt_sub = self._dt / self._substeps
        self.device = device or torch.device("cpu")
        self.dtype = dtype
        self.discrete_dividend = discrete_dividend

        # Parse s0
        if isinstance(s0, (int, float)):
            self.s0 = torch.full((d,), float(s0), device=self.device, dtype=self.dtype)
        else:
            self.s0 = torch.as_tensor(s0, device=self.device, dtype=self.dtype)

        self.r = float(r)

        # Parse continuous delta
        if isinstance(delta, (int, float)):
            self.delta = torch.full((d,), float(delta), device=self.device, dtype=self.dtype)
        else:
            self.delta = torch.as_tensor(delta, device=self.device, dtype=self.dtype)

        # Parse sigma
        if isinstance(sigma, (int, float)):
            self.sigma = torch.full((d,), float(sigma), device=self.device, dtype=self.dtype)
        else:
            self.sigma = torch.as_tensor(sigma, device=self.device, dtype=self.dtype)

        # Parse correlation and compute Cholesky factor L: Sigma = L @ L.T
        if isinstance(rho, (int, float)):
            corr_matrix = torch.full((d, d), float(rho), device=self.device, dtype=self.dtype)
            corr_matrix.fill_diagonal_(1.0)
        else:
            corr_matrix = torch.as_tensor(rho, device=self.device, dtype=self.dtype)
        
        self.corr_matrix = corr_matrix
        # Cholesky factor for correlated standard normals: Z_corr = Z @ L.T
        self.L = torch.linalg.cholesky(corr_matrix)
        self.cholesky = self.L

        # Precompute drift per substep:
        # Either explicit real-world log-drift or risk-neutral (r - delta_i - 0.5 * sigma_i^2) * dt_sub
        if log_drift is not None:
            if isinstance(log_drift, (int, float)):
                self.log_drift = torch.full((d,), float(log_drift), device=self.device, dtype=self.dtype)
            else:
                self.log_drift = torch.as_tensor(log_drift, device=self.device, dtype=self.dtype)
            self.drift_sub = self.log_drift * self._dt_sub
        else:
            self.log_drift = None
            self.drift_sub = (self.r - self.delta - 0.5 * self.sigma ** 2) * self._dt_sub
        self.vol_sub = self.sigma * math.sqrt(self._dt_sub)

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
    def substeps(self) -> int:
        return self._substeps

    def _check_dividend_jump(self, t_start: float, t_end: float) -> Optional[torch.Tensor]:
        """Check if a discrete dividend occurs in interval (t_start, t_end]."""
        if self.discrete_dividend is not None:
            t_div = self.discrete_dividend.get("time", 0.5)
            # If t_div lies strictly between t_start and t_end
            if t_start < t_div <= t_end + 1e-7:
                rate = self.discrete_dividend.get("rate", 0.05)
                # S drops by factor (1 - rate)
                return torch.full((self.d,), 1.0 - rate, device=self.device, dtype=self.dtype)
        return None

    def simulate_paths(
        self,
        n_paths: int,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """Simulate asset prices at exercise dates n = 0, ..., N.
        
        Cites paper Eq. (20):
            S_{t_{n+1}} = S_{t_n} * exp((r - delta - 0.5 * sigma^2) * dt + sigma * Delta W)
            
        Returns:
            Tensor of shape (n_paths, N + 1, d).
        """
        if self._substeps == 1 and self.discrete_dividend is None:
            # Batch standard normal deviates, Cholesky matrix multiplication, and exponentials
            # while preserving identical operations and bitwise numerical equivalence with simulate_step()
            z_list = [
                torch.randn(
                    (n_paths, self.d),
                    generator=generator,
                    device=self.device,
                    dtype=self.dtype,
                )
                for _ in range(self.N)
            ]
            z_ind = torch.stack(z_list, dim=1)
            z_corr = z_ind @ self.L.T
            log_returns = self.drift_sub + self.vol_sub * z_corr
            exp_returns = torch.exp(log_returns)
            paths = torch.empty((n_paths, self.N + 1, self.d), device=self.device, dtype=self.dtype)
            paths[:, 0, :] = self.s0
            curr_x = self.s0.repeat(n_paths, 1)
            for n in range(self.N):
                curr_x = curr_x * exp_returns[:, n, :]
                paths[:, n + 1, :] = curr_x
            return paths

        paths = torch.empty((n_paths, self.N + 1, self.d), device=self.device, dtype=self.dtype)
        paths[:, 0, :] = self.s0

        current_x = self.s0.repeat(n_paths, 1)

        for n in range(self.N):
            current_x, _ = self.simulate_step(current_x, n, generator=generator)
            paths[:, n + 1, :] = current_x

        return paths

    def simulate_step(
        self,
        x_curr: torch.Tensor,
        n: int,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Advance state from exercise date n to n + 1 through substeps.
        
        Args:
            x_curr: Asset prices at date n, shape (batch_size, d).
            n: Current date index (0 <= n < N).
            generator: PyTorch RNG generator.
            
        Returns:
            Tuple of (x_next, min_asset_in_period) where min_asset_in_period
            records the minimum asset price across substeps (for barrier checks).
        """
        batch_size = x_curr.shape[0]
        if self._substeps == 1:
            z_ind = torch.randn(
                (batch_size, self.d),
                generator=generator,
                device=self.device,
                dtype=self.dtype
            )
            z_corr = z_ind @ self.L.T
            log_return = self.drift_sub + self.vol_sub * z_corr
            x = x_curr * torch.exp(log_return)
            div_factor = self._check_dividend_jump(n * self._dt, (n + 1) * self._dt)
            if div_factor is not None:
                x = x * div_factor
            min_in_period = torch.minimum(
                torch.amin(x_curr, dim=-1, keepdim=True),
                torch.amin(x, dim=-1, keepdim=True)
            )
            return x, min_in_period

        # Vectorized substeps across period n -> n+1
        z_ind = torch.randn(
            (batch_size, self._substeps, self.d),
            generator=generator,
            device=self.device,
            dtype=self.dtype
        )
        z_corr = z_ind @ self.L.T
        log_ret = self.drift_sub + self.vol_sub * z_corr

        t_base = n * self._dt
        for s in range(self._substeps):
            t_start = t_base + s * self._dt_sub
            t_end = t_start + self._dt_sub
            div_factor = self._check_dividend_jump(t_start, t_end)
            if div_factor is not None:
                log_ret[:, s, :] += torch.log(div_factor)

        all_s = x_curr.unsqueeze(1) * torch.exp(torch.cumsum(log_ret, dim=1))
        x_next = all_s[:, -1, :]
        min_sub = torch.amin(all_s, dim=(1, 2), keepdim=True).squeeze(-1)
        min_start = torch.amin(x_curr, dim=-1, keepdim=True)
        min_in_period = torch.minimum(min_start, min_sub)
        return x_next, min_in_period

    def simulate_continuation(
        self,
        x_n: torch.Tensor,
        n: int,
        J: int,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """Simulate J continuation paths departing from x_n at time n up to maturity N.
        
        Cites paper Section 3.2 and Section 4.1 Eq. (20 continuation kernel):
            tilde{z}_m^{k, j} = z_n^k * exp(...)
            
        Args:
            x_n: Starting states at date n, shape (batch_size, d).
            n: Starting date index (0 <= n < N).
            J: Number of inner continuation paths per starting state.
            generator: PyTorch RNG generator.
            
        Returns:
            Tensor of shape (batch_size, J, (N - n) + 1, d) where index 0 is x_n.
        """
        batch_size, d = x_n.shape
        num_remaining_steps = self.N - n

        # Output continuation tensor
        out = torch.empty(
            (batch_size, J, num_remaining_steps + 1, d),
            device=self.device,
            dtype=self.dtype
        )
        # Set t = n initial state
        out[:, :, 0, :] = x_n.unsqueeze(1).expand(-1, J, -1)

        # Flatten batch and J into total inner paths: B_total = batch_size * J
        b_total = batch_size * J
        curr_state = x_n.unsqueeze(1).expand(-1, J, -1).reshape(b_total, d).clone()

        # Step forward from step n to N
        for step_idx in range(num_remaining_steps):
            date_idx = n + step_idx
            curr_state, _ = self.simulate_step(curr_state, date_idx, generator=generator)
            out[:, :, step_idx + 1, :] = curr_state.view(batch_size, J, d)

        return out
