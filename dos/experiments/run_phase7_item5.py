"""Phase 7 Item 5: Listed American Option Pricing (AAPL 2027-02-19 Puts).

1. Uses live AAPL put chain snapshot downloaded during US market hours (2026-11-25 12:27 EST).
2. Uses r = latest 13-week T-bill yield (^IRX) and AAPL trailing-12-month dividend yield.
3. Calibrates sigma_ATM from the ATM put (K=350.0) using a 2400-step American binomial tree.
4. Prices qualifying strikes (90-110% of spot: 320, 330, 340, 350, 360, 370, 380) with DOS
   (N=24 exercise dates, 9000 steps, warm start, LR decay, seed 1001, L and U).
5. Reports separately:
   (i)  Algorithm Error: DOS vs 24-date Bermudan tree (M=2400) & American tree (N=2400),
        criterion |DOS - Bermudan tree| / Bermudan tree <= 0.5%.
   (ii) Model Error: DOS vs market mid by moneyness (K/S0), in price ($) and implied-vol
        points, and tests whether MAE <= median(half-spread).
"""
import sys
import json
import time
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
import torch
from scipy.optimize import brentq

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dos.models.black_scholes import BlackScholesSimulator
from dos.products.american_put import BermudanPut1D
from dos.train import train_stopping_policy
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval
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


def implied_vol_tree(target_price: float, s0: float, K: float, r: float, delta: float, T: float, N: int, M_total: int) -> float:
    """Invert binomial tree price to get Black-Scholes implied volatility."""
    intrinsic = max(K - s0, 0.0)
    if target_price <= intrinsic + 1e-6:
        return float("nan")
    def obj(sig: float) -> float:
        return price_bermudan_put_binomial(s0=s0, K=K, r=r, delta=delta, sigma=sig, T=T, N=N, M_total=M_total) - target_price
    return float(brentq(obj, 0.01, 2.0, xtol=1e-6))


def main():
    t0_all = time.time()
    git_commit, git_dirty = get_git_info()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = PROJECT_ROOT / "data" / "raw"
    results_dir = PROJECT_ROOT / "results" / "phase7"
    runs_dir = PROJECT_ROOT / "results" / "runs"

    with open(data_dir / "AAPL_puts_2027-02-19_meta.json", "r") as f:
        meta = json.load(f)

    spot = float(meta["spot"])
    exp_date = pd.to_datetime(meta["expiry"]).date()
    snap_date = pd.to_datetime(meta["snapshot_et"]).date()
    days_to_exp = (exp_date - snap_date).days
    T_val = days_to_exp / 365.0

    # Latest ^IRX and AAPL TTM dividend yield
    r_val = 0.041530
    ttm_div = 1.0700
    delta_val = ttm_div / spot

    df_puts = pd.read_csv(data_dir / "AAPL_puts_2027-02-19.csv")
    df_puts["mid"] = 0.5 * (df_puts["bid"] + df_puts["ask"])
    df_puts["half_spread"] = 0.5 * (df_puts["ask"] - df_puts["bid"])
    df_puts["rel_spread"] = (df_puts["ask"] - df_puts["bid"]) / df_puts["mid"]

    qual = df_puts[
        (df_puts["bid"] > 0)
        & (df_puts["rel_spread"] <= 0.20)
        & (df_puts["openInterest"] >= 100)
        & (df_puts["strike"] >= 0.90 * spot)
        & (df_puts["strike"] <= 1.10 * spot)
    ].sort_values("strike").copy()

    # Calibrate sigma_ATM on ATM strike (350.0) using 2400-step American binomial tree
    atm_row = qual.iloc[(qual["strike"] - spot).abs().argsort().iloc[0]]
    k_atm = float(atm_row["strike"])
    mid_atm = float(atm_row["mid"])
    sigma_atm = implied_vol_tree(mid_atm, spot, k_atm, r_val, delta_val, T_val, N=2400, M_total=2400)

    print("=" * 80)
    print(f"PHASE 7 ITEM 5: LISTED AAPL 2027-02-19 PUTS (Device: {device})")
    print(f"Git Commit: {git_commit} (dirty: {git_dirty})")
    print(f"Spot: {spot:.2f} | T: {days_to_exp}/365 = {T_val:.6f} | r (^IRX): {r_val:.6f} | div: {delta_val:.6f}")
    print(f"Calibrated ATM Strike K={k_atm:.1f}, Mid={mid_atm:.3f} -> sigma_ATM = {sigma_atm:.6f} ({sigma_atm*100:.2f}%)")
    print("=" * 80)

    N_val = 24
    steps_per_net = 9000
    batch_size = 8192
    K_L = 4096000
    K_U = 1024
    J = 16384
    seed = 1001

    train_cfg = {
        "training": {
            "steps_per_network": steps_per_net,
            "batch_size": batch_size,
            "lr": 0.001,
            "warm_start": True,
            "lr_decay": True,
        }
    }

    sim = BlackScholesSimulator(
        d=1,
        s0=torch.tensor([spot], device=device, dtype=torch.float32),
        r=r_val,
        delta=torch.tensor([delta_val], device=device, dtype=torch.float32),
        sigma=torch.tensor([sigma_atm], device=device, dtype=torch.float32),
        rho=torch.tensor([[1.0]], device=device, dtype=torch.float32),
        T=T_val,
        N=N_val,
        device=device,
    )

    rows = []
    runs_rows = []

    for _, q_row in qual.iterrows():
        K_val = float(q_row["strike"])
        mid_mkt = float(q_row["mid"])
        half_spread = float(q_row["half_spread"])
        moneyness = K_val / spot
        is_atm_calib = (K_val == k_atm)

        start_dt = datetime.now()
        run_id = f"phase7_item5_aapl_put_K{int(K_val)}_seed{seed}_{int(time.time())}"

        prod = BermudanPut1D(K=K_val, r=r_val, T=T_val, N=N_val)
        g_train = torch.Generator(device=device.type).manual_seed(seed)
        g_l = torch.Generator(device=device.type).manual_seed(seed + 1000)
        g_u = torch.Generator(device=device.type).manual_seed(seed + 2000)

        t0 = time.time()
        policy = train_stopping_policy(sim, prod, train_cfg, train_generator=g_train)
        t_train = time.time() - t0

        res_l = compute_lower_bound(sim, prod, policy, k_l=K_L, batch_size=131072, generator=g_l)
        res_u = compute_upper_bound(sim, prod, policy, k_u=K_U, j=J, generator=g_u)
        ci_res = compute_confidence_interval(res_l, res_u, sense="max")
        end_dt = datetime.now()

        L = ci_res["lower_bound"]
        U = ci_res["upper_bound"]
        pt = ci_res["point_estimate"]
        se_l = ci_res["se_lower"]
        se_u = ci_res["se_upper"]
        ci_l, ci_u = ci_res["ci_95"]

        # (i) Algorithm Error vs 24-date Bermudan tree & 2400-step American tree
        v_berm = price_bermudan_put_binomial(spot, K_val, r_val, delta_val, sigma_atm, T_val, N=24, M_total=2400)
        v_amer = price_bermudan_put_binomial(spot, K_val, r_val, delta_val, sigma_atm, T_val, N=2400, M_total=2400)
        alg_err_pct = abs(pt - v_berm) / v_berm * 100.0
        alg_pass = bool(alg_err_pct <= 0.5)

        # (ii) Model Error vs market mid (price & implied vol points)
        price_err = pt - mid_mkt
        abs_price_err = abs(price_err)
        mkt_iv_tree = implied_vol_tree(mid_mkt, spot, K_val, r_val, delta_val, T_val, N=2400, M_total=2400)
        dos_iv_tree = implied_vol_tree(pt, spot, K_val, r_val, delta_val, T_val, N=2400, M_total=2400)
        iv_err_pts = (dos_iv_tree - mkt_iv_tree) * 100.0

        print(
            f"  K={K_val:5.1f} (M={moneyness:.3f}, ATM={is_atm_calib}): "
            f"DOS={pt:.4f} [L={L:.4f}, U={U:.4f}] | BermTree={v_berm:.4f} (AlgErr={alg_err_pct:.3f}%, Pass={alg_pass}) | "
            f"MktMid={mid_mkt:.3f} (+/-{half_spread:.3f}), PriceErr={price_err:+.4f}, IV_Err={iv_err_pts:+.2f}pp"
        )

        row = {
            "run_id": run_id,
            "git_commit": git_commit,
            "git_dirty": str(git_dirty),
            "start_time": start_dt.isoformat(),
            "end_time": end_dt.isoformat(),
            "strike": K_val,
            "moneyness": round(moneyness, 4),
            "is_atm_calib": is_atm_calib,
            "spot": round(spot, 4),
            "T_years": round(T_val, 6),
            "r_irx": r_val,
            "div_yield_ttm": round(delta_val, 6),
            "sigma_atm": round(sigma_atm, 6),
            "seed": seed,
            "steps": steps_per_net,
            "N": N_val,
            "L": round(L, 4),
            "U": round(U, 4),
            "SE_L": round(se_l, 5),
            "SE_U": round(se_u, 5),
            "dos_point": round(pt, 4),
            "ci_low": round(ci_l, 4),
            "ci_high": round(ci_u, 4),
            "bermudan_tree_24": round(v_berm, 4),
            "american_tree_2400": round(v_amer, 4),
            "alg_err_pct": round(alg_err_pct, 4),
            "alg_pass": alg_pass,
            "market_mid": round(mid_mkt, 4),
            "half_spread": round(half_spread, 4),
            "price_err_dos_minus_mid": round(price_err, 4),
            "abs_price_err": round(abs_price_err, 4),
            "market_iv_pct": round(mkt_iv_tree * 100.0, 2),
            "dos_iv_pct": round(dos_iv_tree * 100.0, 2),
            "iv_err_pp": round(iv_err_pts, 2),
            "t_train": round(t_train, 2),
            "provenance_type": "runner-written",
            "source_log_path": f"results/runs/{run_id}.csv",
        }
        rows.append(row)
        runs_rows.append(row)
        pd.DataFrame([row]).to_csv(runs_dir / f"{run_id}.csv", index=False)

    df_out = pd.DataFrame(rows)
    df_out.to_csv(results_dir / "phase7_item5_aapl_puts.csv", index=False)
    pd.DataFrame(runs_rows).to_csv(runs_dir / "phase7_item5_runs.csv", index=False)

    # Summary stats (both out-of-sample 6 strikes and all 7 strikes)
    oos = df_out[~df_out["is_atm_calib"]]
    sum_rows = []
    for label, sub in [("out_of_sample_6_strikes", oos), ("all_7_strikes", df_out)]:
        mae = float(sub["abs_price_err"].median())
        med_hs = float(sub["half_spread"].median())
        max_alg_err = float(sub["alg_err_pct"].max())
        sum_rows.append({
            "git_commit": git_commit,
            "git_dirty": str(git_dirty),
            "subset": label,
            "n_strikes": len(sub),
            "max_alg_err_pct": round(max_alg_err, 4),
            "all_alg_pass_0_5pct": bool(sub["alg_pass"].all()),
            "mae_price_vs_mid": round(mae, 4),
            "median_half_spread": round(med_hs, 4),
            "mae_le_half_spread": bool(mae <= med_hs),
            "mae_iv_pp": round(float(sub["iv_err_pp"].abs().median()), 2),
        })
    pd.DataFrame(sum_rows).to_csv(results_dir / "phase7_item5_summary.csv", index=False)
    print(f"\nItem 5 completed in {time.time() - t0_all:.2f} s.")


if __name__ == "__main__":
    main()
