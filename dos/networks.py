"""Neural Stopping Policy Network.
Becker, Cheridito, Jentzen (JMLR 2019, Section 2.2, Eq. 8 and Section 4.1).
"""
from typing import List, Optional, Union
import math
import torch
import torch.nn as nn


class StoppingNetwork(nn.Module):
    """Feedforward stopping network F_theta: R^{d+1} -> (0, 1).
    
    Implements paper Eq. (8):
        F_theta = psi o a_I o phi_{q_{I-1}} o ... o phi_{q_1} o a_1
    where phi is ReLU, psi is Sigmoid, with batch normalization applied after affine map.
    Default architecture has depth I = 2 with one hidden layer of q_1 = d + 40 nodes.
    
    Attributes:
        in_dim: Input state dimension (d + 1 for augmented state (X_n, g(n, X_n))).
        hidden_dims: List of hidden node counts (default [d + 40]).
        temperature: Temperature scaling for sigmoid annealing (default 1.0).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dims: Optional[List[int]] = None,
        temperature: float = 1.0,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        # Default paper architecture: I=2, q_1 = d + 40
        # in_dim is d + 1, so d = in_dim - 1
        d_asset = max(1, self.in_dim - 1)
        self.hidden_dims = hidden_dims if hidden_dims is not None else [d_asset + 40]
        self.temperature = float(temperature)
        self.device = device or torch.device("cpu")
        self.dtype = dtype

        layers: List[nn.Module] = []
        prev_dim = self.in_dim
        for h_dim in self.hidden_dims:
            linear = nn.Linear(prev_dim, h_dim, bias=True)
            # Xavier uniform initialization: Glorot & Bengio (2010), paper Section 2.3
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            # Batch Normalization: Ioffe & Szegedy (2015), paper Section 2.3
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim

        # Output linear layer to R
        out_linear = nn.Linear(prev_dim, 1, bias=True)
        nn.init.xavier_uniform_(out_linear.weight)
        nn.init.zeros_(out_linear.bias)
        layers.append(out_linear)

        self.net = nn.Sequential(*layers).to(device=self.device, dtype=self.dtype)

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        """Compute soft stopping probability F_theta(y) in (0, 1).
        
        Args:
            y: Augmented state tensor of shape (batch_size, in_dim) or (..., in_dim).
            
        Returns:
            Stopping probability tensor of shape (batch_size,) or (...).
        """
        orig_shape = y.shape[:-1]
        y_flat = y.reshape(-1, self.in_dim)
        logits = self.net(y_flat)
        # Sigmoid output psi(z / temperature)
        prob = torch.sigmoid(logits / self.temperature).reshape(orig_shape)
        return prob

    def hard_decision(self, y: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Compute hard stopping decision f_theta(y) in {0, 1} strictly in eval mode.
        
        Becker et al. (2019, Eq. 8):
            f_theta(y) = 1_{[0, inf)}(logits) = 1_{[0.5, 1]}(F_theta(y))
            
        CRITICAL DESIGN REQUIREMENT:
        All hard decisions use net.eval() so BatchNorm uses running statistics,
        ensuring a sample's decision NEVER depends on other samples in the batch.
        
        Args:
            y: State tensor of shape (..., in_dim).
            threshold: Decision threshold (default 0.5).
            
        Returns:
            Binary float tensor of shape (...) with values in {0.0, 1.0}.
        """
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                prob = self.forward(y)
                decision = (prob >= threshold).to(dtype=self.dtype)
        finally:
            if was_training:
                self.train()
        return decision
