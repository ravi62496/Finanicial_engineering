"""Longstaff-Schwartz (2001) Least Squares Monte Carlo (LSM) for Bermudan Options.
Longstaff and Schwartz (Review of Financial Studies 2001, 14(1):113-147).
Used as a high-dimensional classical benchmark against Deep Optimal Stopping.
"""
from typing import Dict, List, Optional, Tuple, Union
import math
import numpy as np
import torch

from dos.models.base import Simulator
from dos.products.base import Product


class LongstaffSchwartzPricer:
    """Least Squares Monte Carlo pricer for Bermudan multi-asset options.
    
    Uses polynomial basis functions over asset prices and basket aggregates.
    Trains on training paths, then evaluates on out-of-sample test paths to give
    an unbiased lower bound with standard error.
    """

    def __init__(
        self,
        simulator: Simulator,
        product: Product,
        degree: int = 2,
        use_basket_basis: bool = True,
        include_max: bool = False,
        include_payoff: bool = False,
        ols_dtype: torch.dtype = torch.float64,
    ):
        self.simulator = simulator
        self.product = product
        self.degree = int(degree)
        self.use_basket_basis = use_basket_basis
        self.include_max = include_max
        self.include_payoff = include_payoff
        self.ols_dtype = ols_dtype
        self.regression_weights: Dict[int, torch.Tensor] = {}

    def _build_basis(self, x: torch.Tensor, n: Optional[int] = None) -> torch.Tensor:
        """Construct well-conditioned polynomial basis for state x."""
        batch_size = x.shape[0]
        device = x.device
        dtype = x.dtype
        d = self.product.d
        K = getattr(self.product, "K", 100.0)

        # Normalize by strike for condition number stability
        s_norm = x[:, :d] / K

        features = [torch.ones((batch_size, 1), device=device, dtype=dtype), s_norm]

        if self.degree >= 2:
            features.append(s_norm ** 2)
        if self.degree >= 3:
            features.append(s_norm ** 3)

        if d > 1 and self.use_basket_basis:
            b_norm = torch.mean(s_norm, dim=-1, keepdim=True)
            # Add non-linear basket terms (linear b is already in span(S_i))
            features.append(b_norm ** 2)
            if self.degree >= 3:
                features.append(b_norm ** 3)

        if self.include_max:
            m_norm = torch.max(s_norm, dim=-1, keepdim=True).values
            features.append(m_norm)
            if self.degree >= 2:
                features.append(m_norm ** 2)
            if self.degree >= 3:
                features.append(m_norm ** 3)

        if self.include_payoff and n is not None:
            # Immediate payoff normalized by strike
            p_norm = (self.product.payoff(n, x[:, :d]) / K).unsqueeze(-1)
            features.append(p_norm)

        return torch.cat(features, dim=-1)

    def fit(
        self,
        n_train_paths: int = 100000,
        generator: Optional[torch.Generator] = None,
    ) -> "LongstaffSchwartzPricer":
        """Fit LSM backward regressions on simulated paths."""
        N = self.product.N
        dt = self.simulator.dt
        r = getattr(self.product, "r", 0.0)
        discount_dt = math.exp(-r * dt)

        # Simulate full paths: (n_train_paths, N + 1, d)
        paths = self.simulator.simulate_paths(n_train_paths, generator=generator)

        # Cash flows initialized at terminal date N
        cash_flows = self.product.payoff(N, paths[:, N, :]).clone()

        # Backward induction: n = N-1 down to 1
        # All payoffs returned by product.payoff(n, x) are already discounted back to t = 0
        for n in range(N - 1, 0, -1):
            x_n = paths[:, n, :]
            immediate_payoff = self.product.payoff(n, x_n)

            # In-the-money (ITM) paths: immediate payoff > 0
            itm_mask = immediate_payoff > 0.0

            if itm_mask.sum() > 50:  # Require sufficient ITM paths for stable OLS
                x_itm = x_n[itm_mask]
                y_continuation = cash_flows[itm_mask]

                # Build design matrix Phi(x) and solve OLS in self.ols_dtype (default float64)
                phi = self._build_basis(x_itm, n=n).to(dtype=self.ols_dtype)
                y_ols = y_continuation.to(dtype=self.ols_dtype).unsqueeze(-1)

                # Solve OLS: beta = (Phi^T Phi)^{-1} Phi^T Y
                lstsq_res = torch.linalg.lstsq(phi, y_ols)
                beta = lstsq_res.solution.squeeze(-1)
                self.regression_weights[n] = beta

                # Estimate continuation value for ITM paths
                continuation_hat = (phi @ beta).to(dtype=x_itm.dtype)
                exercise_mask = immediate_payoff[itm_mask] >= continuation_hat

                # Update cash flows
                full_exercise = torch.zeros_like(cash_flows, dtype=torch.bool)
                full_exercise[itm_mask] = exercise_mask

                cash_flows = torch.where(full_exercise, immediate_payoff, cash_flows)

        return self

    def price(
        self,
        n_test_paths: int = 1000000,
        generator: Optional[torch.Generator] = None,
        batch_size: int = 100000,
    ) -> Tuple[float, float, float]:
        """Evaluate out-of-sample lower bound using fitted LSM stopping rule.
        
        Returns:
            Tuple of (LSM_price, standard_error, runtime_seconds).
        """
        import time
        t_start = time.time()
        N = self.product.N
        device = self.simulator.device
        dtype = self.simulator.dtype

        sum_payoff = 0.0
        sum_sq_payoff = 0.0
        paths_processed = 0

        while paths_processed < n_test_paths:
            cur_chunk = min(batch_size, n_test_paths - paths_processed)
            paths = self.simulator.simulate_paths(cur_chunk, generator=generator)

            stopped = torch.zeros(cur_chunk, dtype=torch.bool, device=device)
            realized_payoffs = torch.zeros(cur_chunk, device=device, dtype=dtype)

            for n in range(1, N):
                x_n = paths[:, n, :]
                immediate = self.product.payoff(n, x_n)
                itm = (immediate > 0.0) & (~stopped)

                if itm.any() and n in self.regression_weights:
                    phi = self._build_basis(x_n[itm], n=n).to(dtype=self.ols_dtype)
                    continuation_val = (phi @ self.regression_weights[n]).to(dtype=dtype)
                    exercise = immediate[itm] >= continuation_val

                    new_stops = torch.zeros_like(stopped)
                    new_stops[itm] = exercise
                    realized_payoffs = torch.where(new_stops, immediate, realized_payoffs)
                    stopped = stopped | new_stops

                if stopped.all():
                    break

            # Maturity N
            unstopped = ~stopped
            if unstopped.any():
                realized_payoffs[unstopped] = self.product.payoff(N, paths[unstopped, N, :])

            sum_payoff += torch.sum(realized_payoffs).item()
            sum_sq_payoff += torch.sum(realized_payoffs ** 2).item()
            paths_processed += cur_chunk

        mean_price = sum_payoff / n_test_paths
        var_price = (sum_sq_payoff - (sum_payoff ** 2) / n_test_paths) / (n_test_paths - 1)
        se = math.sqrt(max(0.0, var_price)) / math.sqrt(n_test_paths)
        runtime = time.time() - t_start

        return mean_price, se, runtime
