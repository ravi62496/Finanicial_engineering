"""Abstract Product / Payoff Interface.
Becker, Cheridito, Jentzen (JMLR 2019).
"""
from abc import ABC, abstractmethod
from typing import Optional
import torch


class Product(ABC):
    """Abstract interface for early-exercise options and structured products."""

    @property
    @abstractmethod
    def sense(self) -> str:
        """Optimization sense: 'max' for holder maximization or 'min' for issuer minimization."""
        pass

    @property
    @abstractmethod
    def d(self) -> int:
        """Asset dimension d."""
        pass

    @property
    @abstractmethod
    def N(self) -> int:
        """Number of exercise intervals."""
        pass

    @property
    @abstractmethod
    def augmented_dim(self) -> int:
        """Dimension of augmented state input Y_n to the neural network."""
        pass

    @abstractmethod
    def payoff(
        self,
        n: int,
        x_n: torch.Tensor,
        aux_state: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Compute discounted payoff g(n, x_n) at exercise date n.
        
        Args:
            n: Date index (0 <= n <= N).
            x_n: Asset prices at date n, shape (..., d).
            aux_state: Optional auxiliary state (e.g. barrier breach indicator).
            
        Returns:
            Discounted payoff tensor, shape (...).
        """
        pass

    @abstractmethod
    def state(
        self,
        n: int,
        x_n: torch.Tensor,
        aux_state: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Construct augmented state input Y_n = (X_n, g(n, X_n), ...) for the neural network.
        
        Becker et al. (2019, Section 4.1):
        Y_n = (X_n, g(n, X_n)) in R^{d+1}.
        
        Args:
            n: Date index (0 <= n <= N).
            x_n: Asset prices at date n, shape (..., d).
            aux_state: Optional auxiliary state.
            
        Returns:
            Augmented state tensor, shape (..., augmented_dim).
        """
        pass
