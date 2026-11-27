"""Committed runner for Phase 7 LSM device/precision diagnostic and Item 2 float64 LSM re-run.

Writes runner-generated CSVs with git_commit and git_dirty metadata:
1. results/phase7/lsm_device_precision_diagnostic.csv
2. results/phase7/item2_lsm_float64_rerun.csv
"""
import sys
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Tuple
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dos.models.black_scholes import BlackScholesSimulator
from dos.products.american_put import BermudanPut1D
from dos.products.max_call import BermudanMaxCall
from dos.products.basket_put import BermudanBasketPut
from dos.benchmarks.lsm import LongstaffSchwartzPricer
from dos.benchmarks.binomial_1d import price_bermudan_put_binomial


def get_git_info() -> Tuple[str, bool]:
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


def main():
    git_commit, git_dirty = get_git_info()
    run_ts = datetime.now().isoformat()
    results_dir = PROJECT_ROOT / "results" / "phase7"

    diag_rows = []

    # 1. 1D Bermudan Put Benchmark (from tests/test_benchmarks.py)
    s0, K, r, delta, sigma, T, N = 100.0, 100.0, 0.05, 0.0, 0.20, 1.0, 10
    tree_val = price_bermudan_put_binomial(s0, K, r, delta, sigma, T, N=N, M_total=5000)
    prod_1d = BermudanPut1D(K=K, r=r, T=T, N=N)

    for dev_str in ["cpu", "cuda"]:
        if dev_str == "cuda" and not torch.cuda.is_available():
            continue
        dev = torch.device(dev_str)
        for sim_dt_str, sim_dt in [("float32", torch.float32), ("float64", torch.float64)]:
            for ols_dt_str, ols_dt in [("float32", torch.float32), ("float64", torch.float64)]:
                if sim_dt == torch.float64 and ols_dt == torch.float32:
                    continue
                sim = BlackScholesSimulator(
                    d=1, s0=s0, r=r, delta=delta, sigma=sigma, rho=0.0, T=T, N=N,
                    device=dev, dtype=sim_dt
                )
                gen = torch.Generator(device=dev_str).manual_seed(42)
                pr = LongstaffSchwartzPricer(sim, prod_1d, degree=2, ols_dtype=ols_dt).fit(100000, generator=gen)
                val, se, t_eval = pr.price(200000, generator=gen)
                diag_rows.append({
                    "git_commit": git_commit,
                    "git_dirty": str(git_dirty),
                    "timestamp": run_ts,
                    "benchmark": "1d_bermudan_put",
                    "lsm_variant": "Deg2",
                    "device": dev_str,
                    "sim_dtype": sim_dt_str,
                    "ols_dtype": ols_dt_str,
                    "price": round(val, 4),
                    "se": round(se, 4),
                    "tree_ref": round(tree_val, 4),
                    "diff_vs_tree": round(val - tree_val, 4),
                })

    # 2. Item 2 5D Benchmarks (Window A params)
    df_params = pd.read_csv(results_dir / "window_a_parameters.csv")
    vols = df_params["annualized_volatility"].tolist()
    divs = df_params["div_yield_window_a_avg"].tolist()
    corr_mat = pd.read_csv(results_dir / "window_a_correlation_matrix.csv", index_col=0).values
    r_val = 0.00476

    rerun_rows = []
    for case in ["max_call", "basket_put"]:
        prod = (
            BermudanMaxCall(d=5, K=100.0, r=r_val, T=1.0, N=12)
            if case == "max_call"
            else BermudanBasketPut(d=5, K=100.0, r=r_val, T=1.0, N=12, mode="average")
        )
        for lsm_name, deg, inc_m, inc_p in [("Deg2", 2, False, False), ("Deg3+max+pay", 3, True, True)]:
            for dev_str in ["cpu", "cuda"]:
                if dev_str == "cuda" and not torch.cuda.is_available():
                    continue
                dev = torch.device(dev_str)
                for sim_dt_str, sim_dt in [("float32", torch.float32), ("float64", torch.float64)]:
                    for ols_dt_str, ols_dt in [("float32", torch.float32), ("float64", torch.float64)]:
                        if sim_dt == torch.float64 and ols_dt == torch.float32:
                            continue
                        sim = BlackScholesSimulator(
                            d=5,
                            s0=torch.full((5,), 100.0, device=dev, dtype=sim_dt),
                            r=r_val,
                            delta=torch.tensor(divs, device=dev, dtype=sim_dt),
                            sigma=torch.tensor(vols, device=dev, dtype=sim_dt),
                            rho=torch.tensor(corr_mat, device=dev, dtype=sim_dt),
                            T=1.0, N=12, device=dev, dtype=sim_dt
                        )
                        g_tr = torch.Generator(device=dev_str).manual_seed(9999)
                        g_te = torch.Generator(device=dev_str).manual_seed(8888)
                        pr = LongstaffSchwartzPricer(
                            sim, prod, degree=deg, use_basket_basis=True,
                            include_max=inc_m, include_payoff=inc_p, ols_dtype=ols_dt
                        ).fit(100000, generator=g_tr)
                        val, se, t_eval = pr.price(1000000, generator=g_te, batch_size=100000)

                        row = {
                            "git_commit": git_commit,
                            "git_dirty": str(git_dirty),
                            "timestamp": run_ts,
                            "benchmark": case,
                            "lsm_variant": lsm_name,
                            "device": dev_str,
                            "sim_dtype": sim_dt_str,
                            "ols_dtype": ols_dt_str,
                            "price": round(val, 4),
                            "se": round(se, 4),
                            "tree_ref": "",
                            "diff_vs_tree": "",
                        }
                        diag_rows.append(row)

                        if dev_str == "cuda" and sim_dt_str == "float32" and ols_dt_str == "float64":
                            rerun_rows.append({
                                "git_commit": git_commit,
                                "git_dirty": str(git_dirty),
                                "timestamp": run_ts,
                                "product": case,
                                "lsm_variant": lsm_name,
                                "device": dev_str,
                                "sim_dtype": sim_dt_str,
                                "ols_dtype": ols_dt_str,
                                "lsm_price": round(val, 4),
                                "lsm_se": round(se, 4),
                            })

    pd.DataFrame(diag_rows).to_csv(results_dir / "lsm_device_precision_diagnostic.csv", index=False)
    pd.DataFrame(rerun_rows).to_csv(results_dir / "item2_lsm_float64_rerun.csv", index=False)
    print("Wrote lsm_device_precision_diagnostic.csv and item2_lsm_float64_rerun.csv")


if __name__ == "__main__":
    main()
