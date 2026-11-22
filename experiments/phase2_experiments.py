"""Phase 2 Deep Evaluation and Benchmark Validation Script.
Answers all User Review queries:
1. Exact dev-config values.
2. Re-evaluating dev-trained policy with K_L = 4,096,000.
3. Training with paper setting (3002 steps, batch 8192) for 3 different seeds.
4. Baseline comparison on same test paths (European and Myopic first-in-the-money).
5. Comprehensive loss curves, soft-vs-hard gap table, and exercise region scatter at n=4 and n=8.
"""
import os
import sys
import time
import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch

from dos.config.loader import load_config, resolve_device, create_generators
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.train import train_stopping_policy, evaluate_continuation_payoff
from dos.bounds import compute_lower_bound


def evaluate_baselines_streaming(
    simulator: BlackScholesSimulator,
    product: BermudanMaxCall,
    k_l: int,
    batch_size: int = 131072,
    generator: torch.Generator = None,
):
    """Evaluate European and Myopic baselines on fresh paths."""
    device = simulator.device
    dtype = simulator.dtype
    N = product.N

    sum_euro = 0.0
    sum_sq_euro = 0.0

    sum_myopic = 0.0
    sum_sq_myopic = 0.0

    paths_processed = 0

    while paths_processed < k_l:
        chunk = min(batch_size, k_l - paths_processed)
        x_curr = simulator.s0.repeat(chunk, 1)

        # For myopic: first date where payoff > 0
        myopic_stopped = torch.zeros(chunk, dtype=torch.bool, device=device)
        myopic_payoff = torch.zeros(chunk, device=device, dtype=dtype)

        for n in range(1, N + 1):
            x_curr, _ = simulator.simulate_step(x_curr, n - 1, generator=generator)
            payoff_n = product.payoff(n, x_curr)

            # Myopic rule: stop if payoff > 0
            if n < N:
                stop_mask = (payoff_n > 0.0) & (~myopic_stopped)
                if stop_mask.any():
                    myopic_payoff[stop_mask] = payoff_n[stop_mask]
                    myopic_stopped[stop_mask] = True
            else:
                # At N, all remaining stop
                unstopped = ~myopic_stopped
                if unstopped.any():
                    myopic_payoff[unstopped] = payoff_n[unstopped]
                    myopic_stopped[unstopped] = True

        # At maturity N: European payoff is payoff_N
        euro_payoff = payoff_n

        sum_euro += torch.sum(euro_payoff).item()
        sum_sq_euro += torch.sum(euro_payoff ** 2).item()

        sum_myopic += torch.sum(myopic_payoff).item()
        sum_sq_myopic += torch.sum(myopic_payoff ** 2).item()

        paths_processed += chunk

    mean_euro = sum_euro / k_l
    var_euro = (sum_sq_euro - (sum_euro ** 2) / k_l) / (k_l - 1)
    se_euro = math.sqrt(max(0.0, var_euro)) / math.sqrt(k_l)

    mean_myopic = sum_myopic / k_l
    var_myopic = (sum_sq_myopic - (sum_myopic ** 2) / k_l) / (k_l - 1)
    se_myopic = math.sqrt(max(0.0, var_myopic)) / math.sqrt(k_l)

    return (mean_euro, se_euro), (mean_myopic, se_myopic)


def main():
    device = resolve_device("auto")
    print(f"Executing Phase 2 Deep Evaluation on device: {device}")

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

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

    # ==========================================
    # ITEM 1 & 2: Dev-config trained policy evaluated with K_L = 4,096,000
    # ==========================================
    print("\n--- ITEM 1 & 2: Dev-config policy with K_L = 4,096,000 ---")
    dev_cfg = load_config("dos/config/dev.yaml", "dos/config/products/max_call.yaml")
    print(f"Dev config settings: steps_per_network={dev_cfg['training']['steps_per_network']}, batch_size={dev_cfg['training']['batch_size']}, dev_k_l={dev_cfg['lower_bound']['k_l']}")

    g_train_dev, g_lower_dev, _ = create_generators(dev_cfg["seeds"], device)
    t0 = time.time()
    policy_dev = train_stopping_policy(simulator, product, dev_cfg, train_generator=g_train_dev)
    t_train_dev = time.time() - t0
    print(f"Dev policy trained in {t_train_dev:.2f}s.")

    k_l_large = 4096000
    print(f"Evaluating dev policy on K_L = {k_l_large:,} paths (chunked 131,072)...")
    l_hat_dev, se_dev, t_l_dev = compute_lower_bound(
        simulator, product, policy_dev, k_l=k_l_large, batch_size=131072, generator=g_lower_dev
    )
    ci_dev = (l_hat_dev - 1.96 * se_dev, l_hat_dev + 1.96 * se_dev)
    inside_dev = ci_dev[0] <= 13.902 <= ci_dev[1]
    print(f"Dev Policy with K_L=4.096M: L_hat = {l_hat_dev:.4f}, SE = {se_dev:.4f}, 95% CI = [{ci_dev[0]:.4f}, {ci_dev[1]:.4f}], eval_time = {t_l_dev:.2f}s")
    print(f"Is 13.902 inside dev 95% CI? {inside_dev}")

    # ==========================================
    # ITEM 3: Retrain with Paper setting (3002 steps, batch 8192) across 3 seeds
    # ==========================================
    print("\n--- ITEM 3: Retrain with Paper settings (3000 + d = 3002 steps, batch 8192) across 3 seeds ---")
    paper_seeds = [1001, 2002, 3003]
    paper_results = []
    trained_policies = []

    for seed in paper_seeds:
        print(f"\nTraining on seed {seed}...")
        paper_cfg = load_config("dos/config/paper.yaml", "dos/config/products/max_call.yaml")
        # Ensure exact paper parameters
        paper_cfg["training"]["steps_per_network"] = 3002
        paper_cfg["training"]["batch_size"] = 8192

        g_train = torch.Generator(device=device.type).manual_seed(seed)
        g_lower = torch.Generator(device=device.type).manual_seed(seed + 10000)

        t_start = time.time()
        policy = train_stopping_policy(simulator, product, paper_cfg, train_generator=g_train)
        t_train = time.time() - t_start

        l_hat, se, t_eval = compute_lower_bound(
            simulator, product, policy, k_l=k_l_large, batch_size=131072, generator=g_lower
        )
        ci = (l_hat - 1.96 * se, l_hat + 1.96 * se)
        inside = ci[0] <= 13.902 <= ci[1]

        paper_results.append({
            "seed": seed,
            "t_train": t_train,
            "l_hat": l_hat,
            "se": se,
            "ci": ci,
            "inside": inside,
            "t_eval": t_eval,
        })
        trained_policies.append(policy)
        print(f"Seed {seed}: L_hat = {l_hat:.4f}, SE = {se:.4f}, 95% CI = [{ci[0]:.4f}, {ci[1]:.4f}], t_train = {t_train:.2f}s, Inside 13.902? {inside}")

    l_hats = [r["l_hat"] for r in paper_results]
    mean_l_hat = float(np.mean(l_hats))
    std_l_hat = float(np.std(l_hats, ddof=1))
    mean_train_time = float(np.mean([r["t_train"] for r in paper_results]))
    print(f"\nPaper Setting Summary over 3 seeds: Mean L_hat = {mean_l_hat:.4f}, Std L_hat = {std_l_hat:.4f}, Mean Train Time = {mean_train_time:.2f}s")

    # ==========================================
    # ITEM 4: Baselines on same test paths (K_L = 4,096,000)
    # ==========================================
    print("\n--- ITEM 4: Baselines (European and Myopic) on K_L = 4,096,000 paths ---")
    g_baseline = torch.Generator(device=device.type).manual_seed(paper_seeds[0] + 10000)
    (euro_mean, euro_se), (myopic_mean, myopic_se) = evaluate_baselines_streaming(
        simulator, product, k_l=k_l_large, batch_size=131072, generator=g_baseline
    )
    print(f"European Baseline (always hold to T=3): Mean = {euro_mean:.4f}, SE = {euro_se:.4f}, 95% CI = [{euro_mean - 1.96*euro_se:.4f}, {euro_mean + 1.96*euro_se:.4f}]")
    print(f"Myopic Baseline (exercise at first date payoff > 0): Mean = {myopic_mean:.4f}, SE = {myopic_se:.4f}, 95% CI = [{myopic_mean - 1.96*myopic_se:.4f}, {myopic_mean + 1.96*myopic_se:.4f}]")
    print(f"Paper Learned Policy (Seed {paper_seeds[0]}): L_hat = {paper_results[0]['l_hat']:.4f}")
    print(f"Gain over European: +{paper_results[0]['l_hat'] - euro_mean:.4f} (+{(paper_results[0]['l_hat'] - euro_mean) / euro_mean * 100:.2f}%)")
    print(f"Gain over Myopic:   +{paper_results[0]['l_hat'] - myopic_mean:.4f} (+{(paper_results[0]['l_hat'] - myopic_mean) / myopic_mean * 100:.2f}%)")

    # ==========================================
    # ITEM 5: Plots and Tables
    # ==========================================
    print("\n--- ITEM 5: Generating Per-Network Loss Curves, Soft/Hard Gap Table & Plots, and Exercise Boundary Scatter at n=4 and n=8 ---")
    best_policy = trained_policies[0]

    # 1. Plot per-network loss curves for all 8 networks n=1..8
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True)
    axes = axes.flatten()

    gap_summary = {}
    for n in range(1, N):
        ax = axes[n - 1]
        losses = best_policy.loss_history[n]
        # Invert loss to display expected payoff objective (higher is better)
        objs = [-l for l in losses]
        # Moving average
        window = 50
        ma = np.convolve(objs, np.ones(window)/window, mode='valid')
        ax.plot(objs, alpha=0.25, color="tab:blue", label="Raw step objective")
        ax.plot(range(window-1, len(objs)), ma, color="tab:blue", lw=1.8, label="50-step MA")
        ax.set_title(f"Time Step n={n} (t_{n} = {n * 3/9:.2f})")
        ax.set_ylabel("Expected Payoff E[g]")
        ax.grid(True, alpha=0.3)
        if n == 1:
            ax.legend(fontsize=8)
        if n >= 5:
            ax.set_xlabel("Gradient Step")

        # Record soft vs hard gap stats
        gaps = best_policy.gap_history[n]
        # Stats over the last 500 steps
        last_gaps = gaps[-500:]
        gap_summary[n] = {
            "mean_gap": float(np.mean(last_gaps)),
            "std_gap": float(np.std(last_gaps)),
            "max_gap": float(np.max(last_gaps)),
            "final_gap": float(last_gaps[-1])
        }

    plt.suptitle("Per-Network Training Objective Progression (3002 steps per network, batch 8192)", fontsize=14)
    plt.tight_layout()
    loss_curves_path = results_dir / "per_network_loss_curves_d2.png"
    plt.savefig(loss_curves_path, dpi=150)
    plt.close()
    print(f"Per-network loss curves saved to {loss_curves_path}")

    # 2. Plot Soft vs Hard Objective Gap per time step
    fig, ax = plt.subplots(figsize=(10, 5))
    step_indices = list(gap_summary.keys())
    mean_gaps = [gap_summary[n]["mean_gap"] for n in step_indices]
    std_gaps = [gap_summary[n]["std_gap"] for n in step_indices]

    ax.bar(step_indices, mean_gaps, yerr=std_gaps, capsize=5, color="#4575b4", alpha=0.8, edgecolor="black")
    ax.set_title("Soft vs Hard Decision Objective Gap |E[soft] - E[hard]| Across Exercise Dates", fontsize=12)
    ax.set_xlabel("Exercise Time Step Index (n)", fontsize=11)
    ax.set_ylabel("Mean Absolute Gap (over final 500 steps)", fontsize=11)
    ax.set_xticks(step_indices)
    ax.grid(True, alpha=0.3, axis="y")
    gap_plot_path = results_dir / "soft_vs_hard_gap_d2.png"
    plt.tight_layout()
    plt.savefig(gap_plot_path, dpi=150)
    plt.close()
    print(f"Soft vs Hard gap plot saved to {gap_plot_path}")

    # 3. Exercise Region SCATTER for d=2 at n=4 and n=8
    print("Generating exercise-region scatter for d=2 at n=4 and n=8...")
    n_scatter_paths = 10000
    g_scatter = torch.Generator(device=device.type).manual_seed(888)
    scatter_paths = simulator.simulate_paths(n_scatter_paths, generator=g_scatter)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for idx, n in enumerate([4, 8]):
        ax = axes[idx]
        x_n = scatter_paths[:, n, :]  # Shape (n_scatter_paths, 2)
        y_n = product.state(n, x_n)
        decisions = best_policy.hard_decision(n, y_n).cpu().numpy()

        s1 = x_n[:, 0].cpu().numpy()
        s2 = x_n[:, 1].cpu().numpy()

        # Scatter points: Exercise (f=1) vs Continuation (f=0)
        stop_mask = (decisions == 1.0)
        cont_mask = (decisions == 0.0)

        ax.scatter(s1[cont_mask], s2[cont_mask], c="#4575b4", s=10, alpha=0.4, label="Continue (f=0)")
        ax.scatter(s1[stop_mask], s2[stop_mask], c="#d73027", s=12, alpha=0.6, label="Exercise (f=1)")

        # Contour overlay of decision boundary
        grid_s = np.linspace(60.0, 160.0, 150)
        g_s1, g_s2 = np.meshgrid(grid_s, grid_s)
        g_pts = np.stack([g_s1.ravel(), g_s2.ravel()], axis=-1)
        with torch.no_grad():
            g_state = product.state(n, torch.as_tensor(g_pts, device=device, dtype=torch.float32))
            g_dec = best_policy.hard_decision(n, g_state).cpu().numpy().reshape(g_s1.shape)

        ax.contour(g_s1, g_s2, g_dec, levels=[0.5], colors=["black"], linewidths=2.5)

        # Strike lines and diagonal
        ax.axhline(K, color="gray", linestyle="--", alpha=0.7, label=f"Strike K={K:.0f}")
        ax.axvline(K, color="gray", linestyle="--", alpha=0.7)
        ax.plot([60, 160], [60, 160], color="black", linestyle=":", alpha=0.5, label="S_1 = S_2")

        t_val = n * (T / N)
        ax.set_title(f"Exercise Region Scatter at Date t_{n} = {t_val:.2f} (n={n}, N={N})", fontsize=13)
        ax.set_xlabel("Asset 1 Price (S^1)", fontsize=11)
        ax.set_ylabel("Asset 2 Price (S^2)", fontsize=11)
        ax.set_xlim(60, 160)
        ax.set_ylim(60, 160)
        ax.legend(loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    scatter_path = results_dir / "exercise_scatter_n4_n8.png"
    plt.savefig(scatter_path, dpi=150)
    plt.close()
    print(f"Exercise-region scatter plot saved to {scatter_path}")

    # Print summary table for soft vs hard gap
    print("\n--- Soft vs Hard Decision Objective Gap Summary Table ---")
    print(f"{'Time Step n':<12} | {'Date t_n':<10} | {'Mean Gap (last 500)':<22} | {'Std Gap':<12} | {'Max Gap':<12}")
    print("-" * 75)
    for n in sorted(gap_summary.keys()):
        tn = n * (T / N)
        g = gap_summary[n]
        print(f"n = {n:<8} | t_{n} = {tn:<6.2f} | {g['mean_gap']:<22.6f} | {g['std_gap']:<12.6f} | {g['max_gap']:<12.6f}")

    return {
        "dev": {"l_hat": l_hat_dev, "se": se_dev, "ci": ci_dev, "inside": inside_dev, "t_train": t_train_dev},
        "paper": paper_results,
        "paper_mean": mean_l_hat,
        "paper_std": std_l_hat,
        "euro": (euro_mean, euro_se),
        "myopic": (myopic_mean, myopic_se),
        "gaps": gap_summary,
    }


if __name__ == "__main__":
    main()
