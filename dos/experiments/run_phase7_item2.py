"""Phase 7 Item 2: Pricing Bermudan Max-Call and Basket Put at Window-A Parameters.

Evaluates:
1. Bermudan Max-Call (d=5, K=100, T=1.0, N=12):
   - DOS with 9000 steps, warm start, LR decay, across 3 seeds (1001, 2002, 3003).
   - Longstaff-Schwartz (LSM) benchmark on same model.
2. Bermudan Basket Put (d=5, K=100, T=1.0, N=12, mode='average'):
   - DOS with 9000 steps, warm start, LR decay, across 3 seeds (1001, 2002, 3003).
   - Longstaff-Schwartz (LSM) benchmark on same model.
3. Verification against pre-registered success criteria:
   - Relative gap < 0.5%.
   - DOS L_hat >= LSM - 2 * SE_LSM.
   - Seed standard deviation of L_hat < 0.1%.
4. Saves trained policy checkpoints for out-of-sample backtest (Item 3) and stress tests (Item 4).
"""
import sys
import time
import math
import subprocess
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dos.models.black_scholes import BlackScholesSimulator
from dos.products.max_call import BermudanMaxCall
from dos.products.basket_put import BermudanBasketPut
from dos.train import train_stopping_policy
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval
from dos.benchmarks.lsm import LongstaffSchwartzPricer


def get_git_info():
    """Extract runtime git commit hash and dirty status."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, cwd=PROJECT_ROOT
        ).decode("ascii").strip()
    except Exception:
        commit = "unknown"
    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, cwd=PROJECT_ROOT
        ).decode("ascii").strip()
        is_dirty = len(status) > 0
    except Exception:
        is_dirty = True
    return commit, is_dirty


def run_item2_pricing():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    git_commit, git_dirty = get_git_info()
    
    results_dir = PROJECT_ROOT / "results" / "phase7"
    models_dir = results_dir / "models"
    runs_dir = PROJECT_ROOT / "results" / "runs"
    
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = runs_dir / "phase7_item2_runs.csv"

    # Load Window A parameters
    df_params = pd.read_csv(results_dir / "window_a_parameters.csv")
    vols = df_params["annualized_volatility"].values
    divs = df_params["div_yield_window_a_avg"].values
    r_val = float(df_params["risk_free_rate_r"].iloc[0])
    corr_mat = pd.read_csv(results_dir / "window_a_correlation_matrix.csv", index_col=0).values

    d = len(vols)  # 5
    s0_val = 100.0
    K_val = 100.0
    T_val = 1.0
    N_val = 12

    # DOS Configuration
    steps_per_net = 9000
    batch_size = 8192
    lr = 0.001
    warm_start = True
    lr_decay = True
    K_L = 4096000
    K_U = 1024
    J = 16384

    train_cfg = {
        "training": {
            "steps_per_network": steps_per_net,
            "batch_size": batch_size,
            "lr": lr,
            "warm_start": warm_start,
            "lr_decay": lr_decay,
        }
    }

    seeds = [1001, 2002, 3003]
    cases = ["max_call", "basket_put"]

    print("=" * 75)
    print(f"Phase 7 - Item 2: Real-Market Parameter Benchmark Pricing (Device: {device})")
    print(f"Commit: {git_commit} (dirty: {git_dirty}) | N = {N_val}, T = {T_val}, r = {r_val:.5f}")
    print("=" * 75)

    # Initialize Simulator
    sim = BlackScholesSimulator(
        d=d,
        s0=torch.full((d,), s0_val, device=device),
        r=r_val,
        delta=torch.tensor(divs, device=device, dtype=torch.float32),
        sigma=torch.tensor(vols, device=device, dtype=torch.float32),
        rho=torch.tensor(corr_mat, device=device, dtype=torch.float32),
        T=T_val,
        N=N_val,
        device=device,
    )

    all_rows = []

    for case in cases:
        print(f"\n" + "-" * 75)
        print(f"EVALUATING CASE: {case.upper()} (d={d}, K={K_val}, N={N_val})")
        print("-" * 75)

        if case == "max_call":
            prod = BermudanMaxCall(d=d, K=K_val, r=r_val, T=T_val, N=N_val)
        else:
            prod = BermudanBasketPut(d=d, K=K_val, r=r_val, T=T_val, N=N_val, mode="average")

        # 1. Fit Longstaff-Schwartz (LSM) Benchmark on same simulator
        print(f"Fitting Longstaff-Schwartz (LSM degree 2) benchmark on {case}...")
        t0_lsm = time.time()
        g_lsm_train = torch.Generator(device=device.type).manual_seed(9999)
        lsm_pricer = LongstaffSchwartzPricer(sim, prod, degree=2, use_basket_basis=True).fit(
            n_train_paths=100000, generator=g_lsm_train
        )
        g_lsm_test = torch.Generator(device=device.type).manual_seed(8888)
        lsm_val, lsm_se, t_lsm_eval = lsm_pricer.price(
            n_test_paths=1000000, generator=g_lsm_test, batch_size=100000
        )
        t_lsm_total = time.time() - t0_lsm
        print(f"  LSM Benchmark: {lsm_val:.4f} +/- {lsm_se:.4f} (95% CI: [{lsm_val - 1.96 * lsm_se:.4f}, {lsm_val + 1.96 * lsm_se:.4f}]) in {t_lsm_total:.2f}s")

        # 2. Deep Optimal Stopping across 3 random seeds
        case_l_vals = []
        for seed_idx, seed in enumerate(seeds):
            run_id = f"phase7_item2_{case}_seed{seed}_{int(time.time())}"
            start_dt = datetime.now()
            print(f"\n--> Running DOS for {case} [Seed {seed} ({seed_idx + 1}/3)]...")

            g_train = torch.Generator(device=device.type).manual_seed(seed)
            g_lower = torch.Generator(device=device.type).manual_seed(seed + 1000)
            g_upper = torch.Generator(device=device.type).manual_seed(seed + 2000)

            t0_train = time.time()
            policy = train_stopping_policy(sim, prod, train_cfg, train_generator=g_train)
            t_train = time.time() - t0_train
            print(f"  Policy trained in {t_train:.2f} s")

            # Save policy checkpoint
            model_save_path = models_dir / f"policy_{case}_seed{seed}.pt"
            torch.save({
                "case": case,
                "seed": seed,
                "d": d,
                "r": r_val,
                "divs": divs,
                "vols": vols,
                "corr_mat": corr_mat,
                "f0": policy.f0,
                "state_dicts": {n: net.state_dict() for n, net in policy.networks.items()},
            }, model_save_path)
            print(f"  Saved policy checkpoint to {model_save_path.name}")

            # Lower bound evaluation
            print(f"  Evaluating Lower Bound (K_L = {K_L:,})...")
            t0_l = time.time()
            res_l = compute_lower_bound(sim, prod, policy, k_l=K_L, batch_size=131072, generator=g_lower)
            t_l = time.time() - t0_l

            # Upper bound evaluation
            print(f"  Evaluating Upper Bound (K_U = {K_U:,}, J = {J:,})...")
            t0_u = time.time()
            res_u = compute_upper_bound(sim, prod, policy, k_u=K_U, j=J, generator=g_upper)
            t_u = time.time() - t0_u

            ci_res = compute_confidence_interval(res_l, res_u, sense="max")
            end_dt = datetime.now()

            L = ci_res["lower_bound"]
            U = ci_res["upper_bound"]
            se_l = ci_res["se_lower"]
            se_u = ci_res["se_upper"]
            point = ci_res["point_estimate"]
            ci_low, ci_high = ci_res["ci_95"]
            rel_gap = ci_res["relative_gap"]

            case_l_vals.append(L)

            # Criteria evaluations: flag any run with inverted bounds or gap >= 0.5%
            inverted_bounds = (L > U) or (ci_low > ci_high)
            rel_gap_pass = (rel_gap < 0.005) and (not inverted_bounds)
            lsm_pass = (L >= (lsm_val - 2.0 * lsm_se))

            print(f"  Results for {case} Seed {seed}:")
            print(f"    Lower Bound L:  {L:.4f} (SE = {se_l:.4f}) in {t_l:.2f} s")
            print(f"    Upper Bound U:  {U:.4f} (SE = {se_u:.4f}) in {t_u:.2f} s")
            print(f"    Point Estimate: {point:.4f}")
            print(f"    95% CI:         [{ci_low:.4f}, {ci_high:.4f}]")
            print(f"    Relative Gap:   {rel_gap * 100:.3f}% (Pass <0.5%: {rel_gap_pass})")
            print(f"    LSM Reference:  {lsm_val:.4f} (DOS >= LSM - 2 SE: {lsm_pass})")

            row_data = {
                "run_id": run_id,
                "git_commit": git_commit,
                "git_dirty": str(git_dirty),
                "start_time": start_dt.isoformat(),
                "end_time": end_dt.isoformat(),
                "case": case,
                "d": d,
                "seed": seed,
                "steps": steps_per_net,
                "warm_start": "True",
                "lr_decay": "linear_30pct",
                "K_L": K_L,
                "K_U": K_U,
                "J": J,
                "L": round(L, 4),
                "U": round(U, 4),
                "SE_L": round(se_l, 5),
                "SE_U": round(se_u, 5),
                "point": round(point, 4),
                "ci_low": round(ci_low, 4),
                "ci_high": round(ci_high, 4),
                "rel_gap": round(rel_gap, 5),
                "rel_gap_pct": round(rel_gap * 100.0, 3),
                "lsm_ref": round(lsm_val, 4),
                "lsm_se": round(lsm_se, 4),
                "t_train": round(t_train, 2),
                "t_L": round(t_l, 2),
                "t_U": round(t_u, 2),
                "t_lsm": round(t_lsm_total, 2),
                "pass_gap": rel_gap_pass,
                "pass_lsm": lsm_pass,
                "provenance_type": "runner-written",
                "source_log_path": f"results/runs/{run_id}.csv",
                "notes": f"Phase 7 Item 2 benchmark pricing for {case} at Window A real parameters",
            }

            all_rows.append(row_data)

            # Write individual run file
            pd.DataFrame([row_data]).to_csv(runs_dir / f"{run_id}.csv", index=False)

            # Append to phase7_item2_runs.csv
            if manifest_path.exists():
                df_existing = pd.read_csv(manifest_path)
                df_new = pd.concat([df_existing, pd.DataFrame([row_data])], ignore_index=True)
            else:
                df_new = pd.DataFrame([row_data])
            df_new.to_csv(manifest_path, index=False)

        # Check multi-seed std for case
        l_arr = np.array(case_l_vals)
        seed_std = float(np.std(l_arr, ddof=1)) if len(l_arr) > 1 else 0.0
        seed_std_rel = seed_std / np.mean(l_arr)
        std_pass = (seed_std_rel < 0.001)
        print(f"\n{case.upper()} 3-Seed Lower Bound Summary:")
        print(f"  L values: {[round(x, 4) for x in l_arr]}")
        print(f"  Mean L:   {np.mean(l_arr):.4f}")
        print(f"  Seed std: {seed_std:.4f} ({seed_std_rel * 100:.3f}%) [Pass <0.1%: {std_pass}]")

    # Generate Summary CSV
    df_all_runs = pd.DataFrame(all_rows)
    summary_path = results_dir / "phase7_item2_summary.csv"
    df_all_runs.to_csv(summary_path, index=False)
    print(f"\nSaved Item 2 summary to {summary_path}")

    # Generate Markdown Report
    generate_item2_report(df_all_runs, results_dir / "phase7_item2_report.md")
    return df_all_runs


def generate_item2_report(df: pd.DataFrame, report_path: Path):
    """Generate verified markdown report for Item 2."""
    lines = [
        "# Phase 7 Item 2: Real-Market Parameter Benchmark Pricing",
        "\n**Date**: 2026-11-24  ",
        "**Source**: `results/runs/phase7_item2_runs.csv` and `results/phase7/phase7_item2_summary.csv`  ",
        "**Parameters**: Window A Real-Market Parameters ($d=5$ assets: AAPL, MSFT, JPM, XOM, JNJ; $S_0=100, K=100, T=1.0, N=12$ monthly exercise dates; $r=0.476\%$).\n",
        "---",
        "\n## 1. Benchmark Pricing Results: Deep Optimal Stopping vs Longstaff-Schwartz (LSM)\n",
        "| Product | Seed | Steps | Lower Bound $\\hat{L}$ | Upper Bound $\\hat{U}$ | Point Estimate | 95% CI | Relative Gap (%) | LSM Benchmark ($V_{\\text{LSM}} \\pm \\text{SE}$) | $t_{\\text{train}}$ (s) | Pass Criteria? |",
        "|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]

    for _, r in df.iterrows():
        case = r["case"].replace("_", " ").title()
        sd = int(r["seed"])
        st = int(r["steps"])
        L = float(r["L"])
        U = float(r["U"])
        pt = float(r["point"])
        ci_l = float(r["ci_low"])
        ci_u = float(r["ci_high"])
        rg_pct = float(r["rel_gap_pct"])
        lsm_v = float(r["lsm_ref"])
        lsm_s = float(r["lsm_se"])
        tt = float(r["t_train"])
        pass_status = "**PASS**" if (r["pass_gap"] and r["pass_lsm"]) else "**FAIL**"
        lines.append(f"| **{case}** | {sd} | {st} | {L:.4f} | {U:.4f} | {pt:.4f} | [{ci_l:.4f}, {ci_u:.4f}] | {rg_pct:.3f}% | {lsm_v:.4f} $\\pm$ {lsm_s:.4f} | {tt:.1f}s | {pass_status} |")

    lines.append("\n---\n")
    lines.append("## 2. Multi-Seed Stability & Success Criteria Evaluation\n")

    for case in df["case"].unique():
        sub = df[df["case"] == case]
        l_vals = sub["L"].values
        mean_l = float(np.mean(l_vals))
        std_l = float(np.std(l_vals, ddof=1)) if len(l_vals) > 1 else 0.0
        std_pct = (std_l / mean_l) * 100.0
        max_gap = float(sub["rel_gap_pct"].max())
        lsm_ref = float(sub["lsm_ref"].iloc[0])
        lsm_se = float(sub["lsm_se"].iloc[0])
        case_name = case.replace("_", " ").title()

        gap_ok = max_gap < 0.5
        std_ok = std_pct < 0.10
        lsm_ok = np.all(l_vals >= (lsm_ref - 2.0 * lsm_se))

        lines.append(f"### {case_name}")
        lines.append(f"- **Lower Bounds across 3 Seeds**: `{[round(x, 4) for x in l_vals]}`")
        lines.append(f"- **Mean Lower Bound**: `${mean_l:.4f}$`")
        lines.append(f"- **Seed Standard Deviation**: `${std_l:.4f}$` (`{std_pct:.3f}%` of price, criterion $< 0.10\%$): {'**PASSED**' if std_ok else '**FAILED**'}")
        lines.append(f"- **Maximum Relative Duality Gap**: `{max_gap:.3f}%` (criterion $< 0.50\%$): {'**PASSED**' if gap_ok else '**FAILED**'}")
        lines.append(f"- **Consistency vs LSM**: DOS $\\hat{{L}} \\ge V_{{\\text{{LSM}}}} - 2\\text{{SE}}$ (${mean_l:.4f} \\ge {lsm_ref - 2*lsm_se:.4f}$): {'**PASSED**' if lsm_ok else '**FAILED**'}\n")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Generated Item 2 report at {report_path}")


if __name__ == "__main__":
    run_item2_pricing()
