"""Generate Phase 6 benchmark and ablation visualization figures.
Strictly loads from results/runs/scaling_runs.csv and manifest files.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import shutil
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dos.benchmarks.reference_values import PAPER_TABLE1_VALUES, PAPER_TABLE2_VALUES


def generate_all_plots():
    runs_dir = Path("results/runs")
    figures_dir = Path("figures")
    figures_dir.mkdir(exist_ok=True)
    results_dir = Path("results")

    # 1. Basket Put Benchmark Comparison Plot
    basket_csv = runs_dir / "basket_put_runs.csv"
    if basket_csv.exists():
        df_b = pd.read_csv(basket_csv).iloc[0]
        fig, ax = plt.subplots(figsize=(8, 5))
        methods = ["European Put", "LSM (Degree 2)", "DOS Lower Bound", "DOS Upper Bound"]
        prices = [df_b["euro_floor"], df_b["lsm_ref"], df_b["L"], df_b["U"]]
        errors = [0.0, 1.96 * df_b["lsm_se"], 1.96 * df_b["SE_L"], 1.96 * df_b["SE_U"]]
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
        fig_path = figures_dir / "basket_put_comparison.png"
        plt.savefig(fig_path, dpi=200)
        plt.close()
        print(f"Generated {fig_path}")

    # 2. High-Dimensional Scaling Relative Gap Plot from results/runs/scaling_runs.csv
    scaling_csv = runs_dir / "scaling_runs.csv"
    if scaling_csv.exists():
        df_all = pd.read_csv(scaling_csv)
        # Select benchmark runs: seed 1001
        df_sym = df_all[(df_all["case"] == "symmetric") & (df_all["seed"] == 1001)].sort_values("d")
        df_asym = df_all[(df_all["case"] == "asymmetric") & (df_all["seed"] == 1001)].sort_values("d")

        # Compute paper gaps and DOS rel gaps
        def get_gaps(df, table_dict):
            dos_gaps = []
            paper_gaps = []
            for _, row in df.iterrows():
                d = int(row["d"])
                point = (row["L"] + row["U"]) / 2.0
                rel_gap = (row["U"] - row["L"]) / point
                dos_gaps.append(rel_gap * 100)
                
                ref = table_dict.get((d, 100.0))
                p_L, p_U = ref["L"], ref["U"]
                p_point = (p_L + p_U) / 2.0
                p_gap = (p_U - p_L) / p_point
                paper_gaps.append(p_gap * 100)
            return np.array(dos_gaps), np.array(paper_gaps)

        sym_dos_gaps, sym_paper_gaps = get_gaps(df_sym, PAPER_TABLE1_VALUES)
        asym_dos_gaps, asym_paper_gaps = get_gaps(df_asym, PAPER_TABLE2_VALUES)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # (a) Symmetric
        ax1.plot(df_sym["d"], sym_dos_gaps, "o-", color="#1f77b4", label="DOS Measured Gap (%)", linewidth=2, markersize=7)
        ax1.plot(df_sym["d"], sym_paper_gaps, "s--", color="#ff7f0e", label="Paper Gap (%)", linewidth=1.8, markersize=6)
        ax1.plot(df_sym["d"], sym_paper_gaps * 1.5, ":", color="#d62728", label="1.5x Paper Tolerance (%)", linewidth=1.5)
        ax1.set_xscale("log")
        ax1.set_xticks([2, 3, 5, 10, 20, 30, 50, 100])
        ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax1.set_xlabel("Dimension d", fontsize=12)
        ax1.set_ylabel("Relative Duality Gap (%)", fontsize=12)
        ax1.set_title("Symmetric Bermudan Max Call (s0=100)", fontsize=12, fontweight="bold")
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend(fontsize=10)

        # (b) Asymmetric
        ax2.plot(df_asym["d"], asym_dos_gaps, "o-", color="#2ca02c", label="DOS Measured Gap (%)", linewidth=2, markersize=7)
        ax2.plot(df_asym["d"], asym_paper_gaps, "s--", color="#ff7f0e", label="Paper Gap (%)", linewidth=1.8, markersize=6)
        ax2.plot(df_asym["d"], asym_paper_gaps * 1.5, ":", color="#d62728", label="1.5x Paper Tolerance (%)", linewidth=1.5)
        ax2.set_xscale("log")
        ax2.set_xticks([2, 3, 5, 10, 20, 30, 50, 100])
        ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax2.set_xlabel("Dimension d", fontsize=12)
        ax2.set_ylabel("Relative Duality Gap (%)", fontsize=12)
        ax2.set_title("Asymmetric Bermudan Max Call (s0=100)", fontsize=12, fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend(fontsize=10)

        plt.tight_layout()
        gap_fig = figures_dir / "scaling_gap_vs_d.png"
        plt.savefig(gap_fig, dpi=200)
        plt.savefig(results_dir / "bound_gap_vs_d.png", dpi=200)
        plt.close()
        print(f"Generated {gap_fig} and results/bound_gap_vs_d.png")

        # 3. Evaluation Runtime vs Dimension Plot (t_L and t_U)
        # Note: t_train is excluded because GPU sustained thermal power throttling
        # distorted training times after 02:09 AM from ~390s to ~1000s.
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # (a) Symmetric Runtime
        ax1.plot(df_sym["d"], df_sym["t_U"], "s-", color="#d62728", label="Upper Bound Time t_U (s) [K_U=1024, J=16k]", linewidth=2, markersize=7)
        ax1.plot(df_sym["d"], df_sym["t_L"], "^-", color="#2ca02c", label="Lower Bound Time t_L (s) [K_L=4.1M]", linewidth=1.8, markersize=6)
        ax1.set_xscale("log")
        ax1.set_yscale("log")
        ax1.set_xticks([2, 3, 5, 10, 20, 30, 50, 100])
        ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax1.set_xlabel("Dimension d", fontsize=12)
        ax1.set_ylabel("Evaluation Wall-Clock Time (seconds, log scale)", fontsize=12)
        ax1.set_title("Symmetric Evaluation Time vs Dimension (t_L, t_U)", fontsize=12, fontweight="bold")
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend(fontsize=10)

        # (b) Asymmetric Runtime
        ax2.plot(df_asym["d"], df_asym["t_U"], "s-", color="#d62728", label="Upper Bound Time t_U (s) [K_U=1024, J=16k]", linewidth=2, markersize=7)
        ax2.plot(df_asym["d"], df_asym["t_L"], "^-", color="#2ca02c", label="Lower Bound Time t_L (s) [K_L=4.1M]", linewidth=1.8, markersize=6)
        ax2.set_xscale("log")
        ax2.set_yscale("log")
        ax2.set_xticks([2, 3, 5, 10, 20, 30, 50, 100])
        ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax2.set_xlabel("Dimension d", fontsize=12)
        ax2.set_ylabel("Evaluation Wall-Clock Time (seconds, log scale)", fontsize=12)
        ax2.set_title("Asymmetric Evaluation Time vs Dimension (t_L, t_U)", fontsize=12, fontweight="bold")
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend(fontsize=10)

        plt.tight_layout()
        rt_fig = figures_dir / "runtime_vs_d.png"
        plt.savefig(rt_fig, dpi=200)
        plt.savefig(results_dir / "runtime_vs_d.png", dpi=200)
        plt.close()
        print(f"Generated {rt_fig} and results/runtime_vs_d.png (evaluation times t_L, t_U only)")

    # 4. Greeks CRN Variance Reduction Plot
    greeks_csv = results_dir / "greeks_crn.csv"
    if greeks_csv.exists():
        df_g = pd.read_csv(greeks_csv)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

        assets = [f"Asset {i}" for i in df_g["asset"]]
        x = np.arange(len(assets))
        width = 0.35

        ax1.bar(x - width/2, df_g["delta_crn_se"], width, label="CRN SE", color="#2ca02c", edgecolor="black")
        ax1.bar(x + width/2, df_g["delta_indep_se"], width, label="Independent MC SE", color="#d62728", edgecolor="black")
        ax1.set_ylabel("Standard Error (SE)", fontsize=11)
        ax1.set_title("Delta Standard Error: CRN vs Independent MC", fontsize=12, fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(assets)
        ax1.grid(axis="y", linestyle="--", alpha=0.5)
        ax1.legend()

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
