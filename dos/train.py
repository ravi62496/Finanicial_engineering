"""Fresh-batch backward induction training for Deep Optimal Stopping.
Becker, Cheridito, Jentzen (JMLR 2019, Section 2.3, Eq. 15 and Remark 6).
"""
from typing import Any, Dict, List, Optional, Tuple
import time
import math
import torch
import torch.nn as nn
from torch.optim import Adam

from dos.models.base import Simulator
from dos.products.base import Product
from dos.networks import StoppingNetwork
from dos.config.loader import parse_training_steps


class TrainedPolicy:
    """Container for the full trained optimal stopping policy tau^Theta.
    
    Cites paper Eq. (7) & Remark 6:
        tau^Theta = 0 if f_0 = 1 else sum_{n=1}^N n * f_n(Y_n) * prod_{j=1}^{n-1} (1 - f_j(Y_j))
    """

    def __init__(
        self,
        networks: Dict[int, StoppingNetwork],
        f0: int,
        c0_hat: float,
        g0: float,
        loss_history: Dict[int, List[float]],
        gap_history: Dict[int, List[float]],
        training_time: float,
        sense: str = "max",
    ):
        self.networks = networks  # Dict mapping n in {1, ..., N-1} to StoppingNetwork
        self.f0 = int(f0)
        self.c0_hat = float(c0_hat)
        self.g0 = float(g0)
        self.loss_history = loss_history
        self.gap_history = gap_history
        self.training_time = float(training_time)
        self.sense = sense

    def hard_decision(self, n: int, y: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Evaluate hard stopping decision at date n."""
        if n == 0:
            batch_shape = y.shape[:-1]
            return torch.full(batch_shape, float(self.f0), device=y.device, dtype=y.dtype)
        if n in self.networks:
            return self.networks[n].hard_decision(y, threshold=threshold)
        # At maturity n = N: always stop if positive payoff
        batch_shape = y.shape[:-1]
        return torch.ones(batch_shape, device=y.device, dtype=y.dtype)


def evaluate_continuation_payoff(
    networks: Dict[int, StoppingNetwork],
    product: Product,
    x_paths: torch.Tensor,
    n_start: int,
    N: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Forward-evaluate frozen networks n_start..N-1 on paths to find tau and continuation payoff.
    
    All decisions are evaluated in net.eval() mode with zero gradients.
    Uses fully vectorized torch.where on GPU to avoid CPU-GPU synchronization bottlenecks.
    
    Args:
        networks: Dict of already trained StoppingNetworks.
        product: Option product payoff instance.
        x_paths: Batch of simulated paths, shape (batch_size, N + 1, d).
        n_start: Starting step index (continuation from n_start in {n+1, ..., N}).
        N: Maturity index.
        
    Returns:
        Tuple of:
          - continuation_payoff: Tensor of shape (batch_size,)
          - stopping_times: Tensor of shape (batch_size,) with values in {n_start, ..., N}
    """
    batch_size = x_paths.shape[0]
    device = x_paths.device
    dtype = x_paths.dtype

    stopped = torch.zeros(batch_size, dtype=torch.bool, device=device)
    payoffs = torch.zeros(batch_size, device=device, dtype=dtype)
    tau = torch.full((batch_size,), N, dtype=torch.long, device=device)

    for m in range(n_start, N):
        x_m = x_paths[:, m, :]
        y_m = product.state(m, x_m)
        f_m = networks[m].hard_decision(y_m)  # strictly in eval mode

        new_stop = (f_m == 1.0) & (~stopped)
        payoff_m = product.payoff(m, x_m)
        payoffs = torch.where(new_stop, payoff_m, payoffs)
        tau = torch.where(new_stop, m, tau)
        stopped = stopped | new_stop

    # At maturity N: all paths that have not yet stopped must stop
    unstopped = ~stopped
    x_N = x_paths[:, N, :]
    payoff_N = product.payoff(N, x_N)
    payoffs = torch.where(unstopped, payoff_N, payoffs)
    tau = torch.where(unstopped, N, tau)

    return payoffs, tau


def train_stopping_policy(
    simulator: Simulator,
    product: Product,
    config: Dict[str, Any],
    train_generator: Optional[torch.Generator] = None,
) -> TrainedPolicy:
    """Train optimal stopping policy by backward induction using fresh batches at every step.
    
    Becker, Cheridito, Jentzen (JMLR 2019, Section 2.3):
    For n = N-1, N-2, ..., 1:
        Train network F_theta_n to maximize Eq. (15):
        E[g(n, X_n) * F_theta(Y_n) + V_{n+1} * (1 - F_theta(Y_n))]
        where V_{n+1} is the continuation payoff from frozen networks n+1..N-1.
    At time 0:
        f_0 = 1[g(0, x0) >= E[g(tau_1, X_{tau_1})]] (paper Remark 6).
        
    Args:
        simulator: Black-Scholes or general asset simulator.
        product: Payoff definition.
        config: Training configuration dictionary.
        train_generator: Independent RNG generator for training paths.
        
    Returns:
        TrainedPolicy instance.
    """
    t_start = time.time()
    device = simulator.device
    dtype = simulator.dtype
    d = product.d
    N = product.N
    sense = product.sense

    train_cfg = config.get("training", {})
    batch_size = int(train_cfg.get("batch_size", 8192))
    lr = float(train_cfg.get("lr", 0.001))
    hidden_dims = train_cfg.get("hidden_dims", None)
    steps_cfg = train_cfg.get("steps_per_network", "3000 + d")
    steps_per_net = parse_training_steps(steps_cfg, d)
    warm_start = bool(train_cfg.get("warm_start", False))
    lr_decay = bool(train_cfg.get("lr_decay", False))

    trained_networks: Dict[int, StoppingNetwork] = {}
    loss_history: Dict[int, List[float]] = {}
    gap_history: Dict[int, List[float]] = {}
    prev_net: Optional[StoppingNetwork] = None

    # Backward induction: n = N-1 down to 1
    for n in range(N - 1, 0, -1):
        print(f"  Training network {n}/{N-1} ({steps_per_net} steps)...", flush=True)
        net_n = StoppingNetwork(
            in_dim=product.augmented_dim,
            hidden_dims=hidden_dims,
            device=device,
            dtype=dtype,
        )

        # Warm start from n+1 if enabled
        if warm_start and prev_net is not None:
            net_n.load_state_dict(prev_net.state_dict())

        optimizer = Adam(net_n.parameters(), lr=lr)

        # LR decay over final 30% of steps if enabled
        scheduler = None
        if lr_decay:
            decay_start = int(0.70 * steps_per_net)
            decay_steps = steps_per_net - decay_start
            min_lr_ratio = 1e-5 / lr

            def lr_lambda(step: int) -> float:
                if step < decay_start:
                    return 1.0
                progress = (step - decay_start) / max(1, decay_steps)
                return 1.0 - progress * (1.0 - min_lr_ratio)

            from torch.optim.lr_scheduler import LambdaLR
            scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

        n_losses: List[float] = []
        n_gaps: List[float] = []

        log_stride = 1 if steps_per_net <= 100 else 20
        for step in range(steps_per_net):
            # 1. DRAW A FRESH BATCH OF PATHS AT EVERY GRADIENT STEP
            # Shape: (batch_size, N + 1, d)
            paths = simulator.simulate_paths(batch_size, generator=train_generator)

            # 2. Compute continuation payoff V_{n+1} with frozen networks n+1..N-1
            with torch.no_grad():
                if n == N - 1:
                    # At n = N-1, continuation is always terminal payoff at N
                    x_N = paths[:, N, :]
                    v_next = product.payoff(N, x_N)
                else:
                    v_next, _ = evaluate_continuation_payoff(
                        trained_networks, product, paths, n_start=n + 1, N=N
                    )

                x_n = paths[:, n, :]
                g_n = product.payoff(n, x_n)
                y_n = product.state(n, x_n)

            # 3. Soft stopping objective (Paper Eq. 15)
            net_n.train()
            optimizer.zero_grad()
            prob = net_n(y_n)  # Soft probability F_theta(Y_n)

            # Objective: g_n * F + v_next * (1 - F)
            # Holder maximizes (sense='max'), so minimize negative objective
            # Issuer minimizes (sense='min'), so minimize objective directly
            if sense == "max":
                soft_objective = g_n * prob + v_next * (1.0 - prob)
                loss = -torch.mean(soft_objective)
            else:
                soft_objective = g_n * prob + v_next * (1.0 - prob)
                loss = torch.mean(soft_objective)

            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            if step % log_stride == 0 or step == steps_per_net - 1:
                n_losses.append(loss.item())
                # 4. Monitor Soft vs Hard decision gap
                with torch.no_grad():
                    net_n.eval()
                    hard_f = (prob >= 0.5).to(dtype=dtype)
                    hard_objective = g_n * hard_f + v_next * (1.0 - hard_f)
                    gap = torch.mean(torch.abs(soft_objective - hard_objective)).item()
                    n_gaps.append(gap)

        # Freeze network n in eval mode
        net_n.eval()
        for p in net_n.parameters():
            p.requires_grad = False
        trained_networks[n] = net_n
        prev_net = net_n
        loss_history[n] = n_losses
        gap_history[n] = n_gaps

    # Time 0 Decision (Paper Remark 6):
    # Deterministic x0. Compare g(0, x0) to continuation expectation C_0_hat = E[g(tau_1, X_{tau_1})]
    eval_batch_size = max(batch_size, 32768)
    eval_paths = simulator.simulate_paths(eval_batch_size, generator=train_generator)
    with torch.no_grad():
        c0_payoffs, _ = evaluate_continuation_payoff(
            trained_networks, product, eval_paths, n_start=1, N=N
        )
        c0_hat = torch.mean(c0_payoffs).item()
        x0 = eval_paths[:1, 0, :]
        g0 = product.payoff(0, x0).item()

    can_stop_at_0 = getattr(product, "can_stop_at_0", True)
    if not can_stop_at_0:
        f0 = 0
    elif sense == "max":
        f0 = 1 if g0 >= c0_hat else 0
    else:
        f0 = 1 if g0 <= c0_hat else 0

    total_time = time.time() - t_start

    return TrainedPolicy(
        networks=trained_networks,
        f0=f0,
        c0_hat=c0_hat,
        g0=g0,
        loss_history=loss_history,
        gap_history=gap_history,
        training_time=total_time,
        sense=sense,
    )
