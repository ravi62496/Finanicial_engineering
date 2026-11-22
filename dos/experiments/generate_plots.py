"""Generate Phase 6 benchmark and ablation visualization figures."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def generate_all_plots():
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    figures_dir = Path("figures")
    figures_dir.mkdir(exist_ok=True)

    # 1. Basket Put Benchmark Comparison Plot
    basket_csv = results_dir / "basket_put_lsm_comparison.csv"
    if basket_csv.exists():
        df_b = pd.read_csv(basket_csv).iloc[0]
        fig, ax = plt.subplots(figsize=(8, 5))
        methods = ["European Put", "LSM (Degree 2)", "DOS Lower Bound", "DOS Upper Bound"]
        prices = [df_b["euro_price"], df_b["lsm_price"], df_b["DOS_L"], df_b["DOS_U"]]
        errors = [1.96 * df_b["euro_se"], 1.96 * df_b["lsm_se"], 1.96 * df_b["DOS_L_se"], 1.96 * df_b["DOS_U_se"]]
        colors = ["#7f7f7f", "#1f77b4", "#2ca02c", "#d62728"]

        bars = ax.bar(methods, prices, yerr=errors, capsize=6, color=colors, alpha=0.85, edgecolor="black", linewidth=1.2)
        ax.set_ylabel("Option Price ($)", fontsize=12)
        ax.set_title("5D Bermudan Basket Put Benchmark (r=5%, K=100, T=3, N=9)", fontsize=13, fontweight="bold")
        ax.set_ylim(0, 3.0)
        ax.grid(axis="y", linestyle="--", alpha=0.5)

        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"${height:.4f}$",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 8), textcoords="offset points",
                        ha="center", va="bottom", fontsize=11, fontweight="bold")

        plt.tight_layout()
        plt.savefig(figures_dir / "basket_put_comparison.png", dpi=200)
        plt.close()
        print("Generated figures/basket_put_comparison.png")

    # 2. High-Dimensional Scaling Relative Gap Plot
    sym_csv = results_dir / "scaling_symmetric.csv"
    asym_csv = results_dir / "scaling_asymmetric.csv"
    if sym_csv.exists() and asym_csv.exists():
        df_sym = pd.read_csv(sym_csv)
        df_asym = pd.read_csv(asym_csv)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # (a) Symmetric
        ax1.plot(df_sym["d"], df_sym["rel_gap"] * 100, "o-", color="#1f77b4", label="DOS Measured Gap (%)", linewidth=2, markersize=7)
        ax1.plot(df_sym["d"], df_sym["paper_gap"] * 100, "s--", color="#ff7f0e", label="Paper Gap (%)", linewidth=1.8, markersize=6)
        ax1.plot(df_sym["d"], df_sym["paper_gap"] * 100 * 1.5, ":", color="#d62728", label="1.5x Paper Tolerance (%)", linewidth=1.5)
        ax1.set_xscale("log")
        ax1.set_xticks([2, 3, 5, 10, 20, 30, 50, 100])
        ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax1.set_xlabel("Dimension d", fontsize=12)
        ax1.set_ylabel("Relative Duality Gap (%)", fontsize=12)
        ax1.set_title("Symmetric Bermudan Max Call (s0=100)", fontsize=12, fontweight="bold")
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend(fontsize=10)

        # (b) Asymmetric
        ax2.plot(df_asym["d"], df_asym["rel_gap"] * 100, "o-", color="#2ca02c", label="DOS Measured Gap (%)", linewidth=2, markersize=7)
        ax2.plot(df_asym["d"], df_asym["paper_gap"] * 100, "s--", color="#ff7f0e", label="Paper Gap (%)", linewidth=1.8, markersize=6)
        ax2.plot(df_asym["d"], df_asym["paper_gap"] * 100 * 1.5, ":", color="#d62728", label="1.5x Paper Tolerance (%)", linewidth=1.5)
        ax2.set_xscale("log")
        ax2.set_xticks([2, 3, 5, 10, 20, 30, 50, 100])
        ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax2.set_xlabel("Dimension d", fontsize=12)
        ax2.set_ylabel("Relative Duality Gap (%)", fontsize=12)
        ax2.set_title("Asymmetric Bermudan Max Call (s0=100)", fontsize=12, fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend(fontsize=10)

        plt.tight_layout()
        plt.savefig(figures_dir / "scaling_gap_vs_d.png", dpi=200)
        plt.close()
        print("Generated figures/scaling_gap_vs_d.png")

    # 3. Greeks CRN Variance Reduction Plot
    greeks_csv = results_dir / "greeks_crn.csv"
    if greeks_csv.exists():
        df_g = pd.read_csv(greeks_csv)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

        assets = [f"Asset {i}" for i in df_g["asset"]]
        x = np.arange(len(assets))
        width = 0.35

        # Delta SE comparison
        ax1.bar(x - width/2, df_g["delta_crn_se"], width, label="CRN SE", color="#2ca02c", edgecolor="black")
        ax1.bar(x + width/2, df_g["delta_indep_se"], width, label="Independent MC SE", color="#d62728", edgecolor="black")
        ax1.set_ylabel("Standard Error (SE)", fontsize=11)
        ax1.set_title("Delta Standard Error: CRN vs Independent MC", fontsize=12, fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(assets)
        ax1.grid(axis="y", linestyle="--", alpha=0.5)
        ax1.legend()

        # Vega SE comparison
        ax2.bar(x - width/2, df_g["vega_crn_se"], width, label="CRN SE", color="#2ca02c", edgecolor="black")
        ax2.bar(x + width/2, df_g["vega_indep_se"], width, label="Independent MC SE", color="#d62728", edgecolor="black")
        ax2.set_ylabel("Standard Error (SE)", fontsize=11)
        ax2.set_title("Vega Standard Error: CRN vs Independent MC", fontsize=12, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(assets)
        ax2.grid(axis="y", linestyle="--", alpha=0.5)
        ax2.legend()

        plt.tight_layout()
        plt.savefig(figures_dir / "greeks_crn_variance_reduction.png", dpi=200)
        plt.close()
        print("Generated figures/greeks_crn_variance_reduction.png")


if __name__ == "__main__":
    generate_all_plots()
