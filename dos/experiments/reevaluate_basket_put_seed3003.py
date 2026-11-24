"""Re-evaluation of saved Basket Put Seed 3003 policy.

Protocol:
- Saved checkpoint: results/phase7/models/policy_basket_put_seed3003.pt
- Training seed: 3003
- 3 new test-path seeds for Lower Bound L (K_L = 4,096,000): seeds [7001, 7002, 7003]
- 3 new outer-path seeds for Upper Bound U: seeds [8001, 8002, 8003]
  Evaluated at K_U = 1,024 and K_U = 4,096 (J = 16,384).
- Confirm training, test, and upper-bound seeds are strictly distinct.
- Flag any run with L > U or CI_low > CI_high.
"""
import sys
import time
import math
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dos.models.black_scholes import BlackScholesSimulator
from dos.products.basket_put import BermudanBasketPut
from dos.networks import StoppingNetwork
from dos.train import TrainedPolicy
from dos.bounds import compute_lower_bound, compute_upper_bound, compute_confidence_interval


def reevaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Re-evaluating Basket Put Seed 3003 on {device}...")

    # Load saved checkpoint
    ckpt_path = PROJECT_ROOT / "results" / "phase7" / "models" / "policy_basket_put_seed3003.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    d = ckpt["d"]
    r_val = ckpt["r"]
    divs = ckpt["divs"]
    vols = ckpt["vols"]
    corr_mat = ckpt["corr_mat"]
    f0 = ckpt["f0"]
    training_seed = ckpt["seed"]
    assert training_seed == 3003

    T_val = 1.0
    N_val = 12
    s0_val = 100.0
    K_val = 100.0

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
    prod = BermudanBasketPut(d=d, K=K_val, r=r_val, T=T_val, N=N_val, mode="average")

    # Reconstruct TrainedPolicy
    networks = {}
    for n, sdict in ckpt["state_dicts"].items():
        net = StoppingNetwork(in_dim=prod.augmented_dim, hidden_dims=None, device=device)
        net.load_state_dict(sdict)
        net.eval()
        networks[n] = net

    policy = TrainedPolicy(
        networks=networks,
        f0=f0,
        c0_hat=0.0,
        g0=0.0,
        loss_history={},
        gap_history={},
        training_time=0.0,
        sense="max",
    )

    seeds_L = [7001, 7002, 7003]
    seeds_U = [8001, 8002, 8003]

    # Verify seed distinctness
    all_seeds = [training_seed] + seeds_L + seeds_U
    assert len(all_seeds) == len(set(all_seeds)), "Seeds must be strictly distinct!"
    print(f"Verified seed distinctness:")
    print(f"  Training Seed:   {training_seed}")
    print(f"  Test Seeds (L):  {seeds_L}")
    print(f"  Upper Seeds (U): {seeds_U}")

    # 1. Evaluate Lower Bound on 3 new seeds (K_L = 4,096,000)
    K_L = 4096000
    l_results = []
    print(f"\nEvaluating Lower Bounds (K_L = {K_L:,})...")
    for s_l in seeds_L:
        g_l = torch.Generator(device=device.type).manual_seed(s_l)
        t0 = time.time()
        val_l, se_l, _ = compute_lower_bound(sim, prod, policy, k_l=K_L, batch_size=131072, generator=g_l)
        dt_l = time.time() - t0
        print(f"  Seed {s_l}: L = {val_l:.4f} +/- {se_l:.4f} in {dt_l:.2f}s")
        l_results.append({"seed_L": s_l, "L": val_l, "se_L": se_l, "t_L": dt_l})

    # 2. Evaluate Upper Bound on 3 new seeds at K_U = 1024 and K_U = 4096 (J = 16,384)
    J = 16384
    records = []

    for ku in [1024, 4096]:
        print(f"\nEvaluating Upper Bounds (K_U = {ku:,}, J = {J:,})...")
        for idx, s_u in enumerate(seeds_U):
            g_u = torch.Generator(device=device.type).manual_seed(s_u)
            t0 = time.time()
            val_u, se_u, _, _ = compute_upper_bound(sim, prod, policy, k_u=ku, j=J, generator=g_u)
            dt_u = time.time() - t0
            print(f"  K_U = {ku}, Seed {s_u}: U = {val_u:.4f} +/- {se_u:.4f} in {dt_u:.2f}s")

            # Pair with corresponding Lower Bound seed
            l_info = l_results[idx]
            L = l_info["L"]
            se_l = l_info["se_L"]
            U = val_u

            ci_low = L - 1.96 * se_l
            ci_high = U + 1.96 * se_u
            point = (L + U) / 2.0
            rel_gap = (U - L) / point

            inverted = (L > U) or (ci_low > ci_high)
            flag_str = "INVERTED_BOUNDS_FLAG" if inverted else "NORMAL"

            records.append({
                "policy_training_seed": training_seed,
                "seed_L": l_info["seed_L"],
                "seed_U": s_u,
                "K_L": K_L,
                "K_U": ku,
                "J": J,
                "L": round(L, 4),
                "U": round(U, 4),
                "SE_L": round(se_l, 5),
                "SE_U": round(se_u, 5),
                "point": round(point, 4),
                "ci_low": round(ci_low, 4),
                "ci_high": round(ci_high, 4),
                "rel_gap_pct": round(rel_gap * 100.0, 3),
                "inverted_bounds": inverted,
                "status": flag_str,
                "t_L": round(l_info["t_L"], 2),
                "t_U": round(dt_u, 2),
            })

    df_out = pd.DataFrame(records)
    out_csv = PROJECT_ROOT / "results" / "phase7" / "basket_put_seed3003_reevaluation.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved re-evaluation table to {out_csv}:")
    print(df_out[["seed_L", "seed_U", "K_U", "L", "U", "ci_low", "ci_high", "rel_gap_pct", "status"]].to_string(index=False))


if __name__ == "__main__":
    reevaluate()
