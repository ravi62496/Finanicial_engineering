"""Phase 4 Closure Script:
1. Ablate LR decay on d=5, s0=100, seed 1001: 9000 steps + warm start WITHOUT LR decay vs WITH LR decay.
2. Re-run d=3 (s0=90, 110) and d=2 (s0=90, 100, 110) with 9000 steps, warm start, LR decay for a 100% uniform Table 1.
3. Paper settings 1D Bermudan Put evaluation.
"""
import sys
import time
from pathlib import Path
import pandas as pd
import torch

from dos.config.loader import resolve_device
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.products.american_put import BermudanPut1D
from dos.benchmarks.binomial_1d import price_bermudan_put_binomial
from dos.train import train_stopping_policy
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval
from dos.benchmarks.reference_values import REFERENCE_VALUES, PAPER_TABLE1_VALUES
from dos.benchmarks.black_scholes_analytic import european_max_call_price


def run_closure():
    sys.stdout.reconfigure(line_buffering=True)
    device = resolve_device("auto")
    print(f"===========================================================")
    print(f" Phase 4 Closure Execution (Device: {device})")
    print(f"===========================================================")

    results_dir = Path("results")
    val_csv_path = results_dir / "table1_validation.csv"
    comp_csv_path = results_dir / "table1_paper_comparison.csv"
    df_val = pd.read_csv(val_csv_path)

    r = 0.05
    delta = 0.10
    sigma = 0.20
    rho = 0.0
    K = 100.0
    T = 3.0
    N = 9

    # -------------------------------------------------------------
    # 1. Ablate LR Decay on d=5, s0=100, seed 1001 (WITHOUT LR decay)
    # -------------------------------------------------------------
    print("\n>>> Closure Item 3: Ablating LR Decay on d=5, s0=100, seed=1001 (WITHOUT LR decay)...")
    sim_d5 = BlackScholesSimulator(d=5, s0=100.0, r=r, delta=delta, sigma=sigma, rho=rho, T=T, N=N, device=device)
    prod_d5 = BermudanMaxCall(d=5, K=K, r=r, T=T, N=N)
    g_train = torch.Generator(device=device.type).manual_seed(1001)
    g_lower = torch.Generator(device=device.type).manual_seed(11001)

    cfg_no_decay = {
        "training": {
            "steps_per_network": 9000,
            "batch_size": 8192,
            "lr": 0.001,
            "warm_start": True,
            "lr_decay": False,  # ABLATION
            "hidden_dims": None,
        }
    }
    t0 = time.time()
    policy_no_decay = train_stopping_policy(sim_d5, prod_d5, cfg_no_decay, train_generator=g_train)
    t_no_decay = time.time() - t0
    l_no_decay, se_no_decay, _ = compute_lower_bound(sim_d5, prod_d5, policy_no_decay, k_l=4096000, generator=g_lower)
    print(f"  WITHOUT LR decay: L_hat = {l_no_decay:.4f} (SE={se_no_decay:.4f}, time={t_no_decay:.1f}s)")
    print(f"  WITH LR decay (previous): L_hat = 26.1451 (SE=0.0096, time=547.6s)")
    diff_decay = 26.1451 - l_no_decay
    print(f"  Benefit of LR decay: {diff_decay:+.4f} (Kept if > 0: {diff_decay > 0})")

    # -------------------------------------------------------------
    # 2. Re-run d=3 (s0=90, 110) and d=2 (s0=90, 100, 110) for uniform table
    # -------------------------------------------------------------
    uniform_runs = [
        {"d": 2, "s0": 90.0, "seed": 1001},
        {"d": 2, "s0": 100.0, "seed": 1001},
        {"d": 2, "s0": 100.0, "seed": 2002},
        {"d": 2, "s0": 100.0, "seed": 3003},
        {"d": 2, "s0": 110.0, "seed": 1001},
        {"d": 3, "s0": 90.0, "seed": 1001},
        {"d": 3, "s0": 110.0, "seed": 1001},
    ]

    print("\n>>> Closure Item 2: Running uniform settings (9000 steps, warm start, LR decay)...")
    for item in uniform_runs:
        d = item["d"]
        s0 = item["s0"]
        seed = item["seed"]

        print(f"\n  Running d={d}, s0={s0:.0f}, seed={seed}...")
        sim = BlackScholesSimulator(d=d, s0=s0, r=r, delta=delta, sigma=sigma, rho=rho, T=T, N=N, device=device)
        prod = BermudanMaxCall(d=d, K=K, r=r, T=T, N=N)

        euro_p, _ = european_max_call_price(d=d, s0=s0, K=K, r=r, delta=delta, sigma=sigma, rho=rho, T=T, device=device)

        cfg = {
            "training": {
                "steps_per_network": 9000,
                "batch_size": 8192,
                "lr": 0.001,
                "warm_start": True,
                "lr_decay": True,
                "hidden_dims": None,
            }
        }
        gt = torch.Generator(device=device.type).manual_seed(seed)
        gl = torch.Generator(device=device.type).manual_seed(seed + 10000)
        gu = torch.Generator(device=device.type).manual_seed(seed + 20000)

        t_tr0 = time.time()
        pol = train_stopping_policy(sim, prod, cfg, train_generator=gt)
        t_tr = time.time() - t_tr0

        low = compute_lower_bound(sim, prod, pol, k_l=4096000, batch_size=131072, generator=gl)
        upp = compute_upper_bound(sim, prod, pol, k_u=1024, j=16384, generator=gu)
        ci_res = compute_confidence_interval(low, upp, sense="max")

        l_h = ci_res["lower_bound"]
        u_h = ci_res["upper_bound"]
        pt = ci_res["point_estimate"]
        ci_l, ci_u = ci_res["ci_95"]
        rel_g = ci_res["relative_gap"]

        ref = REFERENCE_VALUES[(d, s0)]
        inside_ci = ci_l <= ref <= ci_u

        print(f"    L={l_h:.4f}, U={u_h:.4f}, Point={pt:.4f}, CI=[{ci_l:.4f}, {ci_u:.4f}], Rel Gap={rel_g*100:.3f}%")

        idx_matches = df_val[(df_val["d"] == d) & (df_val["s0"] == s0) & (df_val["seed"] == seed)].index
        if len(idx_matches) > 0:
            idx = idx_matches[0]
            df_val.loc[idx, "L"] = round(l_h, 4)
            df_val.loc[idx, "t_L"] = round(ci_res["t_lower"], 2)
            df_val.loc[idx, "U"] = round(u_h, 4)
            df_val.loc[idx, "t_U"] = round(ci_res["t_upper"], 2)
            df_val.loc[idx, "point"] = round(pt, 4)
            df_val.loc[idx, "CI_low"] = round(ci_l, 4)
            df_val.loc[idx, "CI_high"] = round(ci_u, 4)
            df_val.loc[idx, "inside_CI"] = inside_ci
            df_val.loc[idx, "rel_gap"] = round(rel_g, 5)
            df_val.loc[idx, "t_train"] = round(t_tr, 2)
            df_val.loc[idx, "beats_euro"] = pt >= euro_p - 0.05

        df_val.to_csv(val_csv_path, index=False)

    # Regenerate comparison table
    comp_rows = []
    for (d, s0), p_data in PAPER_TABLE1_VALUES.items():
        row = df_val[(df_val["d"] == d) & (df_val["s0"] == s0) & (df_val["seed"] == 1001)].iloc[0]
        diff_L = abs(row["L"] - p_data["L"])
        diff_U = abs(row["U"] - p_data["U"])
        diff_point = abs(row["point"] - p_data["point"])
        max_diff = max(diff_L, diff_U, diff_point)
        comp_rows.append({
            "d": d,
            "s0": s0,
            "Our_L": row["L"],
            "Paper_L": p_data["L"],
            "Diff_L": round(row["L"] - p_data["L"], 4),
            "Our_U": row["U"],
            "Paper_U": p_data["U"],
            "Diff_U": round(row["U"] - p_data["U"], 4),
            "Our_Point": row["point"],
            "Paper_Point": p_data["point"],
            "Diff_Point": round(row["point"] - p_data["point"], 4),
            "Our_CI": f"[{row['CI_low']:.3f}, {row['CI_high']:.3f}]",
            "Paper_CI": f"[{p_data['CI'][0]:.3f}, {p_data['CI'][1]:.3f}]",
            "Max_Diff": round(max_diff, 4),
            "Diff_GT_0.05": max_diff > 0.05,
        })
    df_comp = pd.DataFrame(comp_rows)
    df_comp.to_csv(comp_csv_path, index=False)
    print(f"\nSaved updated tables to {val_csv_path} and {comp_csv_path}")

    # -------------------------------------------------------------
    # 3. Paper Settings 1D Bermudan Put Test
    # -------------------------------------------------------------
    print("\n>>> Closure Item 5: 1D Bermudan Put at Paper Settings...")
    s0_1d, K_1d, r_1d, delta_1d, sigma_1d, T_1d, N_1d = 100.0, 100.0, 0.05, 0.0, 0.20, 1.0, 10
    sim_1d = BlackScholesSimulator(d=1, s0=s0_1d, r=r_1d, delta=delta_1d, sigma=sigma_1d, rho=0.0, T=T_1d, N=N_1d, device=device)
    prod_1d = BermudanPut1D(K=K_1d, r=r_1d, T=T_1d, N=N_1d)

    tree_p = price_bermudan_put_binomial(s0=s0_1d, K=K_1d, r=r_1d, delta=delta_1d, sigma=sigma_1d, T=T_1d, N=N_1d, M_total=5000)
    cfg_put = {
        "training": {"steps_per_network": 3000, "batch_size": 8192, "lr": 0.001, "warm_start": True, "lr_decay": True, "hidden_dims": None}
    }
    g_t1d = torch.Generator(device=device.type).manual_seed(1001)
    g_l1d = torch.Generator(device=device.type).manual_seed(11001)
    g_u1d = torch.Generator(device=device.type).manual_seed(21001)

    t_put0 = time.time()
    pol_put = train_stopping_policy(sim_1d, prod_1d, cfg_put, train_generator=g_t1d)
    t_put = time.time() - t_put0

    low_put = compute_lower_bound(sim_1d, prod_1d, pol_put, k_l=4096000, generator=g_l1d)
    upp_put = compute_upper_bound(sim_1d, prod_1d, pol_put, k_u=1024, j=16384, generator=g_u1d)
    ci_put = compute_confidence_interval(low_put, upp_put, sense="max")

    print(f"  1D Put Tree Value (M=5000): {tree_p:.4f}")
    print(f"  1D Put L_hat: {ci_put['lower_bound']:.4f} (SE={ci_put['se_lower']:.4f})")
    print(f"  1D Put U_hat: {ci_put['upper_bound']:.4f} (SE={ci_put['se_upper']:.4f})")
    print(f"  1D Put Point: {ci_put['point_estimate']:.4f}")
    print(f"  1D Put 95% CI: [{ci_put['ci_95'][0]:.4f}, {ci_put['ci_95'][1]:.4f}]")
    print(f"  Brackets tree? {ci_put['ci_95'][0] <= tree_p <= ci_put['ci_95'][1]}")


if __name__ == "__main__":
    run_closure()
