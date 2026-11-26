"""Committed runner for Phase 7 Item 3 supplementary tables.

Writes runner-generated CSVs with git_commit and git_dirty metadata:
1. results/phase7/item3_win_tie_loss_counts.csv
2. results/phase7/item3_window_drivers.csv
3. results/phase7/item3_model_vs_realized_payoff.csv
"""
import sys
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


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
    data_dir = PROJECT_ROOT / "data" / "raw"
    tickers = ["AAPL", "MSFT", "JPM", "XOM", "JNJ"]

    # 1. Win / Tie / Loss counts vs Hold
    wtl_rows = []
    for prod in ["max_call", "basket_put"]:
        for wtype in ["nonoverlapping", "rolling"]:
            df_w = pd.read_csv(results_dir / f"window_b_{wtype}_{prod}.csv")
            for col, label in [
                ("payoff_dos_seed1001", "DOS_1001"),
                ("payoff_dos_seed2002", "DOS_2002"),
                ("payoff_dos_seed3003", "DOS_3003"),
                ("payoff_myopic", "Myopic"),
                ("payoff_hindsight", "Hindsight"),
            ]:
                diff = df_w[col] - df_w["payoff_hold"]
                wtl_rows.append({
                    "git_commit": git_commit,
                    "git_dirty": str(git_dirty),
                    "timestamp": run_ts,
                    "product": prod,
                    "window_type": wtype,
                    "strategy": label,
                    "num_windows": len(df_w),
                    "wins_vs_hold": int((diff > 1e-6).sum()),
                    "ties_vs_hold": int((np.abs(diff) <= 1e-6).sum()),
                    "losses_vs_hold": int((diff < -1e-6).sum()),
                })
    pd.DataFrame(wtl_rows).to_csv(results_dir / "item3_win_tie_loss_counts.csv", index=False)

    # 2. Per-window stock returns & Max-Call drivers (K=7 non-overlapping)
    dfs = {t: pd.read_csv(data_dir / f"{t}.csv", index_col=0, parse_dates=True) for t in tickers}
    b_dfs = {t: dfs[t][dfs[t].index >= "2019-01-01"] for t in tickers}
    prices_mat = np.column_stack([b_dfs[t]["Close"].values for t in tickers])

    df_mc = pd.read_csv(results_dir / "window_b_nonoverlapping_max_call.csv")
    driver_rows = []
    for _, r in df_mc.iterrows():
        s_idx = int(r["start_idx"])
        s0 = prices_mat[s_idx]
        rets = {t: float(r[f"{t}_ret"]) * 100.0 for t in tickers}
        end_driver = max(rets, key=rets.get)

        tau = int(r["tau_dos_seed1001"])
        s_tau = prices_mat[s_idx + tau * 21]
        rets_tau = {t: float((s_tau[i] / s0[i] - 1.0) * 100.0) for i, t in enumerate(tickers)}
        tau_driver = max(rets_tau, key=rets_tau.get)

        driver_rows.append({
            "git_commit": git_commit,
            "git_dirty": str(git_dirty),
            "timestamp": run_ts,
            "window_id": r["window_id"],
            "start_date": r["start_date"],
            "end_date": r["end_date"],
            "AAPL_ret_pct": round(rets["AAPL"], 2),
            "MSFT_ret_pct": round(rets["MSFT"], 2),
            "JPM_ret_pct": round(rets["JPM"], 2),
            "XOM_ret_pct": round(rets["XOM"], 2),
            "JNJ_ret_pct": round(rets["JNJ"], 2),
            "end_driver": end_driver,
            "end_driver_ret_pct": round(rets[end_driver], 2),
            "payoff_hold": round(float(r["payoff_hold"]), 2),
            "payoff_dos_seed1001": round(float(r["payoff_dos_seed1001"]), 2),
            "tau_dos_seed1001": tau,
            "tau_driver": tau_driver,
            "tau_driver_ret_pct": round(rets_tau[tau_driver], 2),
            "diff_dos_hold": round(float(r["payoff_dos_seed1001"] - r["payoff_hold"]), 2),
        })
    pd.DataFrame(driver_rows).to_csv(results_dir / "item3_window_drivers.csv", index=False)

    # 3. Model price vs realized payoff under 3 drift regimes
    win_a_drifts = []
    win_b_drifts = []
    for t in tickers:
        c_a = dfs[t].loc[dfs[t].index <= "2018-12-31", "Close"].values
        win_a_drifts.append(float(np.mean(np.diff(np.log(c_a))) * 252.0))
        c_b = dfs[t].loc[dfs[t].index >= "2019-01-01", "Close"].values
        win_b_drifts.append(float(np.mean(np.diff(np.log(c_b))) * 252.0))

    df_params = pd.read_csv(results_dir / "window_a_parameters.csv")
    vols = df_params["annualized_volatility"].values
    divs = df_params["div_yield_window_a_avg"].values
    corr_mat = pd.read_csv(results_dir / "window_a_correlation_matrix.csv", index_col=0).values
    r_val = 0.00476

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_paths = 2000000
    L_chol = torch.linalg.cholesky(torch.tensor(corr_mat, device=device, dtype=torch.float32))
    vols_t = torch.tensor(vols, device=device, dtype=torch.float32)
    divs_t = torch.tensor(divs, device=device, dtype=torch.float32)

    g = torch.Generator(device=device.type).manual_seed(12345)
    z_corr = torch.randn((n_paths, 5), generator=g, device=device, dtype=torch.float32) @ L_chol.T
    disc = float(np.exp(-r_val * 1.0))

    drifts = {
        "risk_neutral": r_val - divs_t - 0.5 * (vols_t ** 2),
        "window_a_real": torch.tensor(win_a_drifts, device=device, dtype=torch.float32),
        "window_b_real": torch.tensor(win_b_drifts, device=device, dtype=torch.float32),
    }

    mc_res = {}
    bp_res = {}
    for k, ld in drifts.items():
        S_T = 100.0 * torch.exp(ld + vols_t * z_corr)
        mc_pay = disc * torch.clamp(S_T.max(dim=1).values - 100.0, min=0.0)
        bp_pay = disc * torch.clamp(100.0 - S_T.mean(dim=1), min=0.0)
        mc_res[k] = (mc_pay.mean().item(), mc_pay.std().item() / np.sqrt(n_paths))
        bp_res[k] = (bp_pay.mean().item(), bp_pay.std().item() / np.sqrt(n_paths))

    df_item2 = pd.read_csv(results_dir / "phase7_item2_summary.csv")
    mc_model_price = float(df_item2[df_item2["case"] == "max_call"]["L"].mean())
    bp_model_price = float(df_item2[df_item2["case"] == "basket_put"]["L"].mean())

    df_item3 = pd.read_csv(results_dir / "phase7_item3_summary.csv")
    mc_realized_hold = float(df_item3[(df_item3["product"] == "max_call") & (df_item3["window_type"] == "non_overlapping")]["mean_hold"].iloc[0])
    bp_realized_hold = float(df_item3[(df_item3["product"] == "basket_put") & (df_item3["window_type"] == "non_overlapping")]["mean_hold"].iloc[0])

    mvr_rows = [
        {
            "git_commit": git_commit,
            "git_dirty": str(git_dirty),
            "timestamp": run_ts,
            "product": "max_call",
            "item2_model_price": round(mc_model_price, 4),
            "hold_rn_drift": round(mc_res["risk_neutral"][0], 4),
            "hold_rn_drift_se": round(mc_res["risk_neutral"][1], 4),
            "hold_win_a_drift": round(mc_res["window_a_real"][0], 4),
            "hold_win_a_drift_se": round(mc_res["window_a_real"][1], 4),
            "hold_win_b_drift": round(mc_res["window_b_real"][0], 4),
            "hold_win_b_drift_se": round(mc_res["window_b_real"][1], 4),
            "realized_mean_hold_win_b": round(mc_realized_hold, 4),
        },
        {
            "git_commit": git_commit,
            "git_dirty": str(git_dirty),
            "timestamp": run_ts,
            "product": "basket_put",
            "item2_model_price": round(bp_model_price, 4),
            "hold_rn_drift": round(bp_res["risk_neutral"][0], 4),
            "hold_rn_drift_se": round(bp_res["risk_neutral"][1], 4),
            "hold_win_a_drift": round(bp_res["window_a_real"][0], 4),
            "hold_win_a_drift_se": round(bp_res["window_a_real"][1], 4),
            "hold_win_b_drift": round(bp_res["window_b_real"][0], 4),
            "hold_win_b_drift_se": round(bp_res["window_b_real"][1], 4),
            "realized_mean_hold_win_b": round(bp_realized_hold, 4),
        },
    ]
    pd.DataFrame(mvr_rows).to_csv(results_dir / "item3_model_vs_realized_payoff.csv", index=False)
    print("Wrote Item 3 supplementary CSVs successfully.")


if __name__ == "__main__":
    main()
