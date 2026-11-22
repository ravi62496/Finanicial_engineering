"""Script to plot 2D exercise boundaries for Bermudan Max-Call option."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch

from dos.config.loader import load_config, resolve_device, create_generators
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.train import train_stopping_policy


def main():
    device = resolve_device("auto")
    config = load_config("dos/config/dev.yaml", "dos/config/products/max_call.yaml")
    config["training"]["steps_per_network"] = 300
    config["training"]["batch_size"] = 4096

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

    print("Training stopping policy on d=2 for boundary visualization...")
    policy = train_stopping_policy(simulator, product, config, train_generator=g_train)

    # Create 2D grid of asset prices: S1, S2 in [50, 160]
    s_vals = np.linspace(50.0, 160.0, 200)
    s1_grid, s2_grid = np.meshgrid(s_vals, s_vals)
    pts = np.stack([s1_grid.ravel(), s2_grid.ravel()], axis=-1)
    pts_tensor = torch.as_tensor(pts, device=device, dtype=torch.float32)

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    steps_to_plot = [(1, axes[0]), (8, axes[1])]

    for n, ax in steps_to_plot:
        # Evaluate state and hard decision
        with torch.no_grad():
            state_n = product.state(n, pts_tensor)
            decisions = policy.hard_decision(n, state_n).cpu().numpy().reshape(s1_grid.shape)

        # Plot contour of exercise boundary (f_n = 0.5 contour)
        cf = ax.contourf(s1_grid, s2_grid, decisions, levels=[-0.5, 0.5, 1.5], colors=["#d0e1fd", "#fdbb84"], alpha=0.7)
        ax.contour(s1_grid, s2_grid, decisions, levels=[0.5], colors=["#b30000"], linewidths=2.5)

        # Reference lines
        ax.axhline(K, color="gray", linestyle="--", alpha=0.6, label="Strike K=100")
        ax.axvline(K, color="gray", linestyle="--", alpha=0.6)
        ax.plot([50, 160], [50, 160], color="black", linestyle=":", alpha=0.5, label="S_1 = S_2")

        t_val = n * (T / N)
        ax.set_title(f"Optimal Exercise Region at Date t_{n} = {t_val:.2f} (N={N})", fontsize=12)
        ax.set_xlabel("Asset 1 Price (S^1)", fontsize=11)
        ax.set_ylabel("Asset 2 Price (S^2)", fontsize=11)
        ax.set_xlim(50, 160)
        ax.set_ylim(50, 160)
        ax.grid(True, alpha=0.3)

        # Custom legend proxy artists
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        legend_elements = [
            Patch(facecolor="#d0e1fd", edgecolor="none", label="Continuation Region (f=0)"),
            Patch(facecolor="#fdbb84", edgecolor="none", label="Exercise Region (f=1)"),
            Line2D([0], [0], color="#b30000", lw=2.5, label="Stopping Boundary (f=0.5)"),
            Line2D([0], [0], color="gray", ls="--", label="Strike K=100"),
        ]
        ax.legend(handles=legend_elements, loc="upper left", fontsize=9)

    plt.tight_layout()
    out_path = results_dir / "exercise_boundary_d2.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"Exercise boundary plot saved to {out_path}")


if __name__ == "__main__":
    main()
