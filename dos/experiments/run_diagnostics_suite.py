"""Diagnostic Suite for Phase 4 Lower Bound Optimization.
Tests:
(i) Steps per network: 3005 (already done), 9000, 15000
(ii) Adam with LR decay to 1e-5 over final 30% of steps
(iii) Warm-starting network n from network n+1
(iv) Combined best setting
All evaluated on d=5, s0=100, seed 1001 with K_L = 4,096,000.
"""
import sys
import time
from typing import Optional, Dict, Any, List
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR

from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.networks import StoppingNetwork
from dos.train import evaluate_continuation_payoff, TrainedPolicy
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval
from dos.config.loader import resolve_device


def train_policy_custom(
    simulator,
    product,
    steps_per_net: int = 3005,
    batch_size: int = 8192,
    lr: float = 0.001,
    lr_decay: bool = False,
    warm_start: bool = False,
    train_generator: Optional[torch.Generator] = None,
) -> TrainedPolicy:
    t_start = time.time()
    device = simulator.device
    dtype = simulator.dtype
    d = product.d
    N = product.N
    sense = product.sense

    trained_networks: Dict[int, StoppingNetwork] = {}
    loss_history: Dict[int, List[float]] = {}
    gap_history: Dict[int, List[float]] = {}

    prev_net = None

    for n in range(N - 1, 0, -1):
        net_n = StoppingNetwork(
            in_dim=product.augmented_dim,
            hidden_dims=None,
            device=device,
            dtype=dtype,
        )

        # Warm start from n+1 if enabled
        if warm_start and prev_net is not None:
            net_n.load_state_dict(prev_net.state_dict())

        optimizer = Adam(net_n.parameters(), lr=lr)

        # LR decay over final 30% of steps
        scheduler = None
        if lr_decay:
            decay_start = int(0.70 * steps_per_net)
            decay_steps = steps_per_net - decay_start
            min_lr_ratio = 1e-5 / lr  # 0.01

            def lr_lambda(step: int) -> float:
                if step < decay_start:
                    return 1.0
                progress = (step - decay_start) / max(1, decay_steps)
                return 1.0 - progress * (1.0 - min_lr_ratio)

            scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

        n_losses: List[float] = []
        n_gaps: List[float] = []

        for step in range(steps_per_net):
            paths = simulator.simulate_paths(batch_size, generator=train_generator)

            with torch.no_grad():
                if n == N - 1:
                    x_N = paths[:, N, :]
                    v_next = product.payoff(N, x_N)
                else:
                    v_next, _ = evaluate_continuation_payoff(
                        trained_networks, product, paths, n_start=n + 1, N=N
                    )

                x_n = paths[:, n, :]
                g_n = product.payoff(n, x_n)
                y_n = product.state(n, x_n)

            net_n.train()
            optimizer.zero_grad()
            prob = net_n(y_n)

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

            n_losses.append(loss.item())

            with torch.no_grad():
                net_n.eval()
                hard_f = (prob >= 0.5).to(dtype=dtype)
                hard_objective = g_n * hard_f + v_next * (1.0 - hard_f)
                gap = torch.mean(torch.abs(soft_objective - hard_objective)).item()
                n_gaps.append(gap)

        net_n.eval()
        for p in net_n.parameters():
            p.requires_grad = False
        trained_networks[n] = net_n
        prev_net = net_n
        loss_history[n] = n_losses
        gap_history[n] = n_gaps

    eval_batch_size = max(batch_size, 32768)
    eval_paths = simulator.simulate_paths(eval_batch_size, generator=train_generator)
    with torch.no_grad():
        c0_payoffs, _ = evaluate_continuation_payoff(
            trained_networks, product, eval_paths, n_start=1, N=N
        )
        c0_hat = torch.mean(c0_payoffs).item()
        x0 = eval_paths[:1, 0, :]
        g0 = product.payoff(0, x0).item()

    f0 = 1 if (g0 >= c0_hat if sense == "max" else g0 <= c0_hat) else 0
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


def evaluate_policy(simulator, product, policy, seed: int):
    g_lower = torch.Generator(device=simulator.device.type).manual_seed(seed + 10000)
    l_hat, se_l, t_l = compute_lower_bound(
        simulator, product, policy, k_l=4096000, batch_size=131072, generator=g_lower
    )
    return l_hat, se_l, t_l


def main():
    sys.stdout.reconfigure(line_buffering=True)
    device = resolve_device("auto")
    print(f"Running Diagnostic Suite on Device: {device}")
    
    d = 5
    s0 = 100.0
    r = 0.05
    delta = 0.10
    sigma = 0.20
    rho = 0.0
    K = 100.0
    T = 3.0
    N = 9
    seed = 1001

    simulator = BlackScholesSimulator(d=d, s0=s0, r=r, delta=delta, sigma=sigma, rho=rho, T=T, N=N, device=device)
    product = BermudanMaxCall(d=d, K=K, r=r, T=T, N=N)

    experiments = [
        # (name, steps, lr_decay, warm_start)
        ("3005 steps (baseline)", 3005, False, False),
        ("9000 steps", 9000, False, False),
        ("15000 steps", 15000, False, False),
        ("3005 steps + LR decay", 3005, True, False),
        ("3005 steps + Warm Start", 3005, False, True),
        ("9000 steps + LR decay + Warm Start", 9000, True, True),
    ]

    paper_target = 26.156
    print(f"Paper Target L_hat for d=5, s0=100 is: {paper_target:.3f}")
    print(f"{'Experiment':<35} | {'L_hat':<8} | {'SE':<7} | {'Diff vs Paper':<14} | {'Train Time':<10}")
    print("-" * 85)

    for name, steps, decay, warm in experiments:
        g_train = torch.Generator(device=device.type).manual_seed(seed)
        policy = train_policy_custom(
            simulator, product, steps_per_net=steps, lr_decay=decay, warm_start=warm, train_generator=g_train
        )
        l_hat, se_l, _ = evaluate_policy(simulator, product, policy, seed)
        diff = l_hat - paper_target
        print(f"{name:<35} | {l_hat:<8.4f} | {se_l:<7.4f} | {diff:<+14.4f} | {policy.training_time:<10.2f}s")


if __name__ == "__main__":
    main()
