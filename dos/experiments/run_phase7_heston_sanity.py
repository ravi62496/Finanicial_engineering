"""Heston xi sanity test: xi in {0.01, 0.1, 0.25, 0.5} for Bermudan Max-Call."""
import sys
from pathlib import Path
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dos.experiments.run_phase7_item4 import (
    get_git_info,
    simulate_heston_paths,
    evaluate_stress_scenario,
    load_policy,
)
from dos.products.max_call import BermudanMaxCall


def main():
    git_commit, git_dirty = get_git_info()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_dir = PROJECT_ROOT / "results" / "phase7"

    df_params = pd.read_csv(results_dir / "window_a_parameters.csv")
    vols = torch.tensor(df_params["annualized_volatility"].values, device=device, dtype=torch.float32)
    divs = torch.tensor(df_params["div_yield_window_a_avg"].values, device=device, dtype=torch.float32)
    corr_mat = torch.tensor(
        pd.read_csv(results_dir / "window_a_correlation_matrix.csv", index_col=0).values,
        device=device, dtype=torch.float32
    )
    r_val = 0.00476

    prod = BermudanMaxCall(d=5, K=100.0, r=r_val, T=1.0, N=12)
    rn_pol = load_policy(results_dir / "models" / "policy_max_call_seed1001.pt", device)

    rows = []
    for xi, n_paths in [(0.01, 100000), (0.01, 400000), (0.1, 100000), (0.25, 100000), (0.5, 100000)]:
        paths = simulate_heston_paths(
            n_paths, r_val, divs, vols, corr_mat, kappa=2.0, xi=xi, rho_sv=-0.7, seed=4003
        )
        res = evaluate_stress_scenario(paths, prod, rn_pol)
        rows.append({
            "git_commit": git_commit,
            "git_dirty": str(git_dirty),
            "xi": xi,
            "n_paths": n_paths,
            "mean_hold": round(res["mean_hold"], 4),
            "se_hold": round(res["se_hold"], 4),
            "mean_dos": round(res["mean_dos"], 4),
            "se_dos": round(res["se_dos"], 4),
            "diff_dos_hold": round(res["diff_dos_hold"], 4),
            "paired_se_dos_hold": round(res["paired_se_dos_hold"], 4),
        })
        print(
            f"xi={xi:4.2f} (N={n_paths:,}): Hold={res['mean_hold']:.4f} (+/-{res['se_hold']:.4f}), "
            f"DOS={res['mean_dos']:.4f} (+/-{res['se_dos']:.4f}), "
            f"DOS-Hold={res['diff_dos_hold']:+.4f}"
        )

    pd.DataFrame(rows).to_csv(results_dir / "item4_heston_xi_sanity.csv", index=False)


if __name__ == "__main__":
    main()
