"""Script to train policy on d=2 and plot training loss curves and soft-vs-hard decision gaps."""
from pathlib import Path
import matplotlib.pyplot as plt
import torch

from dos.config.loader import load_config, resolve_device, create_generators
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.train import train_stopping_policy


def main():
    device = resolve_device("auto")
    config = load_config("dos/config/dev.yaml", "dos/config/products/max_call.yaml")
    config["training"]["steps_per_network"] = 200
    config["training"]["batch_size"] = 2048

    d = 2
    s0 = 100.0
    r = 0.05
    delta = 0.10
    sigma = 0.20
    rho = 0.0
    T = 3.0
    N = 9
    K = 100.0

    simulator = BlackScholesSimulator(
        d=d, s0=s0, r=r, delta=delta, sigma=sigma, rho=rho, T=T, N=N, device=device
    )
    product = BermudanMaxCall(d=d, K=K, r=r, T=T, N=N)
    g_train, _, _ = create_generators(config["seeds"], device)

    print("Training stopping policy on d=2, s0=100...")
    policy = train_stopping_policy(simulator, product, config, train_generator=g_train)
    print(f"Training completed in {policy.training_time:.2f}s. Time 0 decision f0 = {policy.f0}, C0_hat = {policy.c0_hat:.4f}")

    # Plot loss curves and gaps
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Selected dates to display: e.g. n = 8 (just before maturity), n = 5 (mid-life), n = 1 (early)
    selected_steps = [8, 6, 4, 2, 1]
    
    # 1. Negative Soft Objective (Loss)
    for n in selected_steps:
        if n in policy.loss_history:
            losses = policy.loss_history[n]
            # Plot objective = -loss (expected payoff being maximized)
            payoff_obj = [-l for l in losses]
            axes[0].plot(payoff_obj, label=f"t_{n} (n={n})")

    axes[0].set_title("Expected Payoff Objective during Training (d=2)")
    axes[0].set_xlabel("Gradient Step")
    axes[0].set_ylabel("Batch Mean Objective")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2. Soft vs Hard Decision Gap
    for n in selected_steps:
        if n in policy.gap_history:
            gaps = policy.gap_history[n]
            axes[1].plot(gaps, label=f"t_{n} (n={n})")

    axes[1].set_title("Soft vs Hard Decision Gap |E[soft] - E[hard]|")
    axes[1].set_xlabel("Gradient Step")
    axes[1].set_ylabel("Absolute Gap")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = results_dir / "loss_curves_d2.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Loss curves saved to {out_path}")


if __name__ == "__main__":
    main()
