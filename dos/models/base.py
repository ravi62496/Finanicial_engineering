"""Abstract Simulator Interface for optimal stopping market models.
Becker, Cheridito, Jentzen (JMLR 2019).
"""
from abc import ABC, abstractmethod
from typing import Generator, Optional, Tuple
import torch


class Simulator(ABC):
    """Abstract interface for continuous-time asset price simulators."""

    @property
    @abstractmethod
    def d(self) -> int:
        """Asset dimension d."""
        pass

    @property
    @abstractmethod
    def N(self) -> int:
        """Number of exercise intervals (dates n = 0, ..., N)."""
        pass

    @property
    @abstractmethod
    def T(self) -> float:
        """Option maturity in years."""
        pass

    @property
    @abstractmethod
    def dt(self) -> float:
        """Time step between exercise dates: dt = T / N."""
        pass

    @abstractmethod
    def simulate_paths(
        self,
        n_paths: int,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """Simulate complete asset trajectories on the exercise grid.
        
        Args:
            n_paths: Number of sample paths.
            generator: PyTorch RNG generator for reproducibility.
            
        Returns:
            Tensor of shape (n_paths, N + 1, d) containing asset prices S_{t_n}.
        """
        pass

    @abstractmethod
    def simulate_step(
        self,
        x_curr: torch.Tensor,
        n: int,
        generator: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Simulate single step transition from exercise date n to n + 1.
        
        Supports streaming simulation to maintain bounded memory.
        
        Args:
            x_curr: Current asset prices at date n, shape (batch_size, d).
            n: Current exercise time step index (0 <= n < N).
            generator: PyTorch RNG generator.
            
        Returns:
            Tuple of:
              - x_next: Asset prices at date n + 1, shape (batch_size, d).
              - aux_info: Optional auxiliary info (e.g. running barrier flag for MBRC).
        """
        pass

    @abstractmethod
    def simulate_continuation(
        self,
        x_n: torch.Tensor,
        n: int,
        J: int,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """Simulate J continuation paths departing from state x_n at time n up to maturity N.
        
        Becker et al. (2019, Section 3.2):
        Simulates continuation paths tilde{z}_{m}^{k, j} for m = n, ..., N.
        
        Args:
            x_n: Starting states at date n, shape (batch_size, d).
            n: Starting date index (0 <= n < N).
            J: Number of inner continuation paths per starting point.
            generator: PyTorch RNG generator.
            
        Returns:
            Tensor of shape (batch_size, J, (N - n) + 1, d) where index 0 along time is x_n.
        """
        pass
