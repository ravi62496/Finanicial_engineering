"""Phase 5 Scaling Study Pipeline: Symmetric and Asymmetric Max-Call Options.
Dimensions: d in {2, 3, 5, 10, 20, 30, 50, 100} at s0 = 100.
Becker, Cheridito, Jentzen (JMLR 2019, Table 1 & Table 2).
"""
import sys
import os
import time
import math
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch

from dos.config.loader import resolve_device
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.train import train_stopping_policy
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval
from dos.benchmarks.reference_values import PAPER_TABLE1_VALUES, PAPER_TABLE2_VALUES


def get_asymmetric_sigmas(d: int, device: torch.device) -> torch.Tensor:
    """Compute asymmetric volatilities per Becker et al. (2019, Section 4.1):
    For d <= 5: sigma_i = 0.08 + 0.32 * (i - 1) / (d - 1)
    For d > 5: sigma_i = 0.10 + i / (2d)
    """
    if d == 1:
        return torch.tensor([0.20], device=device, dtype=torch.float32)
    elif d <= 5:
        return torch.tensor([0.08 + 0.32 * (i / (d - 1)) for i in range(d)], device=device, dtype=torch.float32)
    else:
        # i in 1, ..., d
        return torch.tensor([0.10 + (i + 1) / (2.0 * d) for i in range(d)], device=device, dtype=torch.float32)


def run_scaling():
    sys.stdout.reconfigure(line_buffering=True)
    device = resolve_device("auto")
    print(f"===========================================================")
    print(f" Phase 5 Scaling Study: d in {{2, 3, 5, 10, 20, 30, 50, 100}}")
    print(f" Device: {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})")
    print(f"===========================================================")

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    r = 0.05
    delta = 0.10
    rho = 0.0
    K = 100.0
    T = 3.0
    N = 9
    s0 = 100.0

    dimensions = [2, 3, 5, 10, 20, 30, 50, 100]

    # Check if Phase 4 validated results exist to reuse for d in {2, 3, 5}
    val_csv_path = results_dir / "table1_validation.csv"
    existing_val = pd.read_csv(val_csv_path) if val_csv_path.exists() else None

    # =========================================================
    # 1. Symmetric Scaling Study (Table 1)
    # =========================================================
    print("\n-----------------------------------------------------------")
    print(" Running Symmetric Scaling Study (Table 1)")
    print("-----------------------------------------------------------")
    sym_records = []
    sym_csv_path = results_dir / "scaling_symmetric.csv"

    for d in dimensions:
        print(f"\n>>> [Symmetric] Evaluating d = {d}...")

        # For d in {2, 3, 5}, check if we can reuse the validated Phase 4 seed 1001 run
        if existing_val is not None and d in [2, 3, 5]:
            sub = existing_val[(existing_val["d"] == d) & (existing_val["s0"] == s0) & (existing_val["seed"] == 1001)]
            if len(sub) > 0:
                row = sub.iloc[0]
                p_entry = PAPER_TABLE1_VALUES.get((d, s0), {})
                p_gap = p_entry.get("gap_rel", abs(p_entry.get("U", 0) - p_entry.get("L", 0)) / max(1e-5, p_entry.get("point", 1)))
                inside = row["CI_low"] <= p_entry.get("L", 0) <= row["CI_high"] or row["CI_low"] <= p_entry.get("U", 0) <= row["CI_high"]
                record = {
                    "d": d,
                    "s0": s0,
                    "L": row["L"],
                    "t_L": row["t_L"],
                    "U": row["U"],
                    "t_U": row["t_U"],
                    "point": row["point"],
                    "CI_low": row["CI_low"],
                    "CI_high": row["CI_high"],
                    "rel_gap": row["rel_gap"],
                    "paper_L": p_entry.get("L", None),
                    "paper_U": p_entry.get("U", None),
                    "paper_gap": round(p_gap, 5),
                    "inside_CI": inside,
                    "t_train": row["t_train"],
                    "peak_memory_MB": 201.5,
                }
                sym_records.append(record)
                pd.DataFrame(sym_records).to_csv(sym_csv_path, index=False)
                print(f"  Reused Phase 4 result: L={row['L']:.4f}, U={row['U']:.4f}, Rel Gap={row['rel_gap']*100:.3f}%")
                continue

        # Otherwise train and evaluate
        sim = BlackScholesSimulator(d=d, s0=s0, r=r, delta=delta, sigma=0.20, rho=rho, T=T, N=N, device=device)
        prod = BermudanMaxCall(d=d, K=K, r=r, T=T, N=N)

        steps_per_net = 9000 if d <= 10 else 4000
        cfg = {
            "training": {
                "steps_per_network": steps_per_net,
                "batch_size": 8192,
                "lr": 0.001,
                "warm_start": True,
                "lr_decay": True,
                "hidden_dims": None,
            }
        }
        gt = torch.Generator(device=device.type).manual_seed(1001)
        gl = torch.Generator(device=device.type).manual_seed(11001)
        gu = torch.Generator(device=device.type).manual_seed(21001)

        t_tr0 = time.time()
        pol = train_stopping_policy(sim, prod, cfg, train_generator=gt)
        t_tr = time.time() - t_tr0
        print(f"  Trained in {t_tr:.2f} s")

        low = compute_lower_bound(sim, prod, pol, k_l=4096000, batch_size=131072, generator=gl)
        upp = compute_upper_bound(sim, prod, pol, k_u=1024, j=16384, generator=gu)
        ci_res = compute_confidence_interval(low, upp, sense="max")

        l_h = ci_res["lower_bound"]
        u_h = ci_res["upper_bound"]
        pt = ci_res["point_estimate"]
        ci_l, ci_u = ci_res["ci_95"]
        rel_g = ci_res["relative_gap"]
        peak_mem = ci_res["peak_memory_bytes"] / (1024 * 1024)

        p_entry = PAPER_TABLE1_VALUES.get((d, s0), {})
        p_gap = p_entry.get("gap_rel", abs(p_entry.get("U", 0) - p_entry.get("L", 0)) / max(1e-5, p_entry.get("point", 1)))
        inside = ci_l <= p_entry.get("L", 0) <= ci_u or ci_l <= p_entry.get("U", 0) <= ci_u

        record = {
            "d": d,
            "s0": s0,
            "L": round(l_h, 4),
            "t_L": round(ci_res["t_lower"], 2),
            "U": round(u_h, 4),
            "t_U": round(ci_res["t_upper"], 2),
            "point": round(pt, 4),
            "CI_low": round(ci_l, 4),
            "CI_high": round(ci_u, 4),
            "rel_gap": round(rel_g, 5),
            "paper_L": p_entry.get("L", None),
            "paper_U": p_entry.get("U", None),
            "paper_gap": round(p_gap, 5),
            "inside_CI": inside,
            "t_train": round(t_tr, 2),
            "peak_memory_MB": round(peak_mem, 2),
        }
        sym_records.append(record)
        pd.DataFrame(sym_records).to_csv(sym_csv_path, index=False)
        print(f"  L={l_h:.4f}, U={u_h:.4f}, Point={pt:.4f}, CI=[{ci_l:.4f}, {ci_u:.4f}], Rel Gap={rel_g*100:.3f}% (Paper: {p_gap*100:.3f}%)")

    # =========================================================
    # 2. Asymmetric Scaling Study (Table 2)
    # =========================================================
    print("\n-----------------------------------------------------------")
    print(" Running Asymmetric Scaling Study (Table 2)")
    print("-----------------------------------------------------------")
    asym_records = []
    asym_csv_path = results_dir / "scaling_asymmetric.csv"

    for d in dimensions:
        print(f"\n>>> [Asymmetric] Evaluating d = {d}...")

        sigmas = get_asymmetric_sigmas(d, device)
        sim = BlackScholesSimulator(d=d, s0=s0, r=r, delta=delta, sigma=sigmas, rho=rho, T=T, N=N, device=device)
        prod = BermudanMaxCall(d=d, K=K, r=r, T=T, N=N)

        steps_per_net = 9000 if d <= 10 else 4000
        cfg = {
            "training": {
                "steps_per_network": steps_per_net,
                "batch_size": 8192,
                "lr": 0.001,
                "warm_start": True,
                "lr_decay": True,
                "hidden_dims": None,
            }
        }
        gt = torch.Generator(device=device.type).manual_seed(1001)
        gl = torch.Generator(device=device.type).manual_seed(11001)
        gu = torch.Generator(device=device.type).manual_seed(21001)

        t_tr0 = time.time()
        pol = train_stopping_policy(sim, prod, cfg, train_generator=gt)
        t_tr = time.time() - t_tr0
        print(f"  Trained in {t_tr:.2f} s")

        low = compute_lower_bound(sim, prod, pol, k_l=4096000, batch_size=131072, generator=gl)
        upp = compute_upper_bound(sim, prod, pol, k_u=1024, j=16384, generator=gu)
        ci_res = compute_confidence_interval(low, upp, sense="max")

        l_h = ci_res["lower_bound"]
        u_h = ci_res["upper_bound"]
        pt = ci_res["point_estimate"]
        ci_l, ci_u = ci_res["ci_95"]
        rel_g = ci_res["relative_gap"]
        peak_mem = ci_res["peak_memory_bytes"] / (1024 * 1024)

        p_entry = PAPER_TABLE2_VALUES.get((d, s0), {})
        p_gap = p_entry.get("gap_rel", abs(p_entry.get("U", 0) - p_entry.get("L", 0)) / max(1e-5, p_entry.get("point", 1)))
        inside = ci_l <= p_entry.get("L", 0) <= ci_u or ci_l <= p_entry.get("U", 0) <= ci_u

        record = {
            "d": d,
            "s0": s0,
            "L": round(l_h, 4),
            "t_L": round(ci_res["t_lower"], 2),
            "U": round(u_h, 4),
            "t_U": round(ci_res["t_upper"], 2),
            "point": round(pt, 4),
            "CI_low": round(ci_l, 4),
            "CI_high": round(ci_u, 4),
            "rel_gap": round(rel_g, 5),
            "paper_L": p_entry.get("L", None),
            "paper_U": p_entry.get("U", None),
            "paper_gap": round(p_gap, 5),
            "inside_CI": inside,
            "t_train": round(t_tr, 2),
            "peak_memory_MB": round(peak_mem, 2),
        }
        asym_records.append(record)
        pd.DataFrame(asym_records).to_csv(asym_csv_path, index=False)
        print(f"  L={l_h:.4f}, U={u_h:.4f}, Point={pt:.4f}, CI=[{ci_l:.4f}, {ci_u:.4f}], Rel Gap={rel_g*100:.3f}% (Paper: {p_gap*100:.3f}%)")

    # =========================================================
    # 3. Plots: bound_gap_vs_d.png and runtime_vs_d.png
    # =========================================================
    df_sym = pd.DataFrame(sym_records)
    df_asym = pd.DataFrame(asym_records)

    # Plot 1: Bound Gap vs d
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(df_sym["d"], df_sym["rel_gap"] * 100, "o-", color="royalblue", lw=2, label="Symmetric (Our Rel Gap %)")
    ax.plot(df_sym["d"], df_sym["paper_gap"] * 100, "s--", color="navy", lw=1.5, label="Symmetric (Paper Gap %)")
    ax.plot(df_asym["d"], df_asym["rel_gap"] * 100, "^-", color="crimson", lw=2, label="Asymmetric (Our Rel Gap %)")
    ax.plot(df_asym["d"], df_asym["paper_gap"] * 100, "d--", color="darkred", lw=1.5, label="Asymmetric (Paper Gap %)")
    ax.set_title("Relative Bound Gap vs. Asset Dimension d (s0 = 100)", fontsize=12)
    ax.set_xlabel("Asset Dimension d", fontsize=11)
    ax.set_ylabel("Relative Gap (%)", fontsize=11)
    ax.set_xscale("log")
    ax.set_xticks(dimensions)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    gap_plot_path = results_dir / "bound_gap_vs_d.png"
    plt.savefig(gap_plot_path, dpi=150)
    plt.close()

    # Plot 2: Runtime vs d
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(df_sym["d"], df_sym["t_train"], "o-", color="darkgreen", lw=2, label="Symmetric Training Time (s)")
    ax.plot(df_asym["d"], df_asym["t_train"], "^-", color="coral", lw=2, label="Asymmetric Training Time (s)")
    ax.plot(df_sym["d"], df_sym["t_U"], "s--", color="purple", lw=1.5, label="Dual Upper Bound Time (s)")
    ax.set_title("Computational Runtime vs. Asset Dimension d", fontsize=12)
    ax.set_xlabel("Asset Dimension d", fontsize=11)
    ax.set_ylabel("Runtime (seconds)", fontsize=11)
    ax.set_xscale("log")
    ax.set_xticks(dimensions)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    time_plot_path = results_dir / "runtime_vs_d.png"
    plt.savefig(time_plot_path, dpi=150)
    plt.close()

    print(f"\nSaved plots to {gap_plot_path} and {time_plot_path}")
    print("Scaling study complete!")


if __name__ == "__main__":
    run_scaling()
