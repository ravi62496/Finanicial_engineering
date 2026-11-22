"""Phase 5 Bermudan Basket Put Benchmark Validation.
Becker, Cheridito, Jentzen (JMLR 2019, Section 4.1) / Broadie & Cao (2008).
d = 5, s0 = 100, K = 100, r = 0, delta = 0, sigma = 0.20, rho = 0, T = 3, N = 9 dates.
Benchmark: L = 2.148, U = 2.157.
"""
import sys
import time
from pathlib import Path
import pandas as pd
import torch

from dos.config.loader import resolve_device
from dos.models.black_scholes import BlackScholesSimulator
from dos.products.basket_put import BermudanBasketPut
from dos.train import train_stopping_policy
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval
from dos.benchmarks.reference_values import PAPER_BASKET_PUT_VALUES


def run_basket_put():
    sys.stdout.reconfigure(line_buffering=True)
    device = resolve_device("auto")
    print("===========================================================")
    print(" Phase 5 Bermudan Basket Put Benchmark Validation")
    print(f" Device: {device} ({torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'})")
    print("===========================================================")

    d = 5
    s0 = 100.0
    K = 100.0
    r = 0.0
    delta = 0.0
    sigma = 0.20
    rho = 0.0
    T = 3.0
    N = 9

    simulator = BlackScholesSimulator(
        d=d, s0=s0, r=r, delta=delta, sigma=sigma, rho=rho, T=T, N=N, device=device
    )
    product = BermudanBasketPut(d=d, K=K, r=r, T=T, N=N, mode="average")

    train_cfg = {
        "training": {
            "steps_per_network": 3005,
            "batch_size": 8192,
            "lr": 0.001,
            "warm_start": True,
            "lr_decay": True,
            "hidden_dims": None,
        }
    }

    g_train = torch.Generator(device=device.type).manual_seed(1001)
    g_lower = torch.Generator(device=device.type).manual_seed(11001)
    g_upper = torch.Generator(device=device.type).manual_seed(21001)

    print(">>> Training Basket Put policy (8 networks, 3005 steps)...")
    t0 = time.time()
    policy = train_stopping_policy(simulator, product, train_cfg, train_generator=g_train)
    t_train = time.time() - t0
    print(f"  Training completed in {t_train:.2f} s")

    print(">>> Evaluating Lower Bound (K_L = 4,096,000)...")
    l_res = compute_lower_bound(simulator, product, policy, k_l=4096000, batch_size=131072, generator=g_lower)
    l_hat, se_l, t_l = l_res
    print(f"  L_hat = {l_hat:.4f} +/- {1.96*se_l:.4f} (SE={se_l:.4f}) in {t_l:.2f} s")

    print(">>> Evaluating Upper Bound (K_U = 1024, J = 16384)...")
    u_res = compute_upper_bound(simulator, product, policy, k_u=1024, j=16384, generator=g_upper)
    u_hat, se_u, t_u, peak_mem = u_res
    print(f"  U_hat = {u_hat:.4f} +/- {1.96*se_u:.4f} (SE={se_u:.4f}) in {t_u:.2f} s")

    ci_res = compute_confidence_interval(l_res, u_res, sense="max")
    point = ci_res["point_estimate"]
    ci_low, ci_high = ci_res["ci_95"]
    rel_gap = ci_res["relative_gap"]

    ref_L = PAPER_BASKET_PUT_VALUES["L"]
    ref_U = PAPER_BASKET_PUT_VALUES["U"]
    ref_point = PAPER_BASKET_PUT_VALUES["point"]

    inside_ci = (ci_low <= ref_point <= ci_high)

    print("\n-----------------------------------------------------------")
    print(f"Basket Put d=5 Results:")
    print(f"  L_hat:       {l_hat:.4f} (t_L={t_l:.1f} s)")
    print(f"  U_hat:       {u_hat:.4f} (t_U={t_u:.1f} s)")
    print(f"  Point Est:   {point:.4f}")
    print(f"  95% CI:      [{ci_low:.4f}, {ci_high:.4f}]")
    print(f"  Rel Gap:     {rel_gap*100:.3f}%")
    print(f"  Reference:   L={ref_L}, U={ref_U}, Point={ref_point}")
    print(f"  Inside CI:   {inside_ci}")
    print("-----------------------------------------------------------")

    res_df = pd.DataFrame([{
        "product": "BermudanBasketPut_Avg",
        "d": d,
        "s0": s0,
        "L": round(l_hat, 4),
        "t_L": round(t_l, 2),
        "U": round(u_hat, 4),
        "t_U": round(t_u, 2),
        "point": round(point, 4),
        "CI_low": round(ci_low, 4),
        "CI_high": round(ci_high, 4),
        "ref_L": ref_L,
        "ref_U": ref_U,
        "ref_point": ref_point,
        "inside_CI": inside_ci,
        "rel_gap": round(rel_gap, 5),
        "t_train": round(t_train, 2),
    }])
    csv_path = Path("results/basket_put_validation.csv")
    res_df.to_csv(csv_path, index=False)
    print(f"Saved results to {csv_path}")


if __name__ == "__main__":
    run_basket_put()
