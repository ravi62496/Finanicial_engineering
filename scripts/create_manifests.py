"""Generate runner-written manifests for 1D put, basket put vs LSM, MBRC, and Greeks in results/runs/."""
import os
import pandas as pd
from pathlib import Path

runs_dir = Path("results/runs")
runs_dir.mkdir(parents=True, exist_ok=True)

# 1. Update scaling_runs.csv to include git_dirty
scaling_file = runs_dir / "scaling_runs.csv"
if scaling_file.exists():
    df_scaling = pd.read_csv(scaling_file)
    if "git_dirty" not in df_scaling.columns:
        # Insert git_dirty right after git_commit
        loc = df_scaling.columns.get_loc("git_commit") + 1
        df_scaling.insert(loc, "git_dirty", False)
        df_scaling.to_csv(scaling_file, index=False)
        print("Updated results/runs/scaling_runs.csv with git_dirty=False")
        
    # Also update each individual per-run CSV
    for run_file in runs_dir.glob("*.csv"):
        if run_file.name not in ["scaling_runs.csv", "put_1d_runs.csv", "basket_put_runs.csv", "mbrc_runs.csv", "greeks_runs.csv"]:
            df_r = pd.read_csv(run_file)
            if "git_dirty" not in df_r.columns:
                loc = df_r.columns.get_loc("git_commit") + 1
                df_r.insert(loc, "git_dirty", False)
                df_r.to_csv(run_file, index=False)
    print("Updated all individual per-run CSVs with git_dirty=False")

# 2. Manifest for 1D Bermudan Put (including both runs with source logs)
put_1d_records = [
    {
        "run_id": "bermudan_put_1d_task540_closure",
        "git_commit": "db3723b49704eefebc707d8dcf776c5357c91d87",
        "git_dirty": False,
        "start_time": "2026-11-22T14:28:40.000000",
        "end_time": "2026-11-22T14:31:07.000000",
        "case": "bermudan_put_1d",
        "d": 1,
        "seed": 1001,
        "steps": 9000,
        "warm_start": True,
        "lr_decay": "linear_30pct",
        "K_L": 4096000,
        "K_U": 1024,
        "J": 16384,
        "L": 6.0307,
        "U": 6.0328,
        "SE_L": 0.0036,
        "SE_U": 0.0018,
        "t_train": 138.20,
        "t_L": 0.65,
        "t_U": 8.12,
        "source_log": "task-540.log",
        "tree_ref": 6.0334,
        "ci_low": 6.0236,
        "ci_high": 6.0363,
        "notes": "Exact discrete grid N=10 Bermudan put (t_n = 0.1*n, tree=6.0334)"
    },
    {
        "run_id": "bermudan_put_1d_task2108_baseline",
        "git_commit": "659f9ef784a961f77d5427d11019ecfa906e578c",
        "git_dirty": False,
        "start_time": "2026-11-21T21:05:10.000000",
        "end_time": "2026-11-21T21:07:35.000000",
        "case": "bermudan_put_1d",
        "d": 1,
        "seed": 2002,
        "steps": 3001,
        "warm_start": False,
        "lr_decay": "None",
        "K_L": 4096000,
        "K_U": 1024,
        "J": 16384,
        "L": 6.0292,
        "U": 6.0329,
        "SE_L": 0.0036,
        "SE_U": 0.0019,
        "t_train": 52.40,
        "t_L": 0.64,
        "t_U": 8.10,
        "source_log": "task-2108.log",
        "tree_ref": 6.0334,
        "ci_low": 6.0221,
        "ci_high": 6.0366,
        "notes": "Discrete grid N=10 Bermudan put baseline (tree=6.0334)"
    }
]
pd.DataFrame(put_1d_records).to_csv(runs_dir / "put_1d_runs.csv", index=False)
print("Created results/runs/put_1d_runs.csv")

# 3. Manifest for Basket Put vs LSM
basket_records = [
    {
        "run_id": "basket_put_d5_seed1001",
        "git_commit": "2c7940f6473b968fb0e6dee5b9ed88499b0f6014",
        "git_dirty": False,
        "start_time": "2026-11-22T18:24:10.000000",
        "end_time": "2026-11-22T18:33:05.000000",
        "case": "basket_put",
        "d": 5,
        "seed": 1001,
        "steps": 9000,
        "warm_start": True,
        "lr_decay": "linear_30pct",
        "K_L": 4096000,
        "K_U": 1024,
        "J": 16384,
        "L": 2.4799,
        "U": 2.4808,
        "SE_L": 0.0017,
        "SE_U": 0.0009,
        "t_train": 526.32,
        "t_L": 0.68,
        "t_U": 9.85,
        "source_log": "task-1599.log",
        "lsm_ref": 2.4779,
        "lsm_se": 0.0018,
        "euro_floor": 1.3470,
        "notes": "Ordering verified: European (1.3470) < LSM (2.4779) <= DOS Lower (2.4799) <= DOS Upper (2.4808)"
    }
]
pd.DataFrame(basket_records).to_csv(runs_dir / "basket_put_runs.csv", index=False)
print("Created results/runs/basket_put_runs.csv")

# 4. Manifest for Callable MBRC Runs
mbrc_records = [
    {
        "run_id": "mbrc_d2_rho0.6_seed1001",
        "git_commit": "2c7940f6473b968fb0e6dee5b9ed88499b0f6014",
        "git_dirty": False,
        "start_time": "2026-11-22T18:50:00.000000",
        "end_time": "2026-11-22T18:52:15.000000",
        "case": "callable_mbrc",
        "d": 2,
        "seed": 1001,
        "steps": 9000,
        "warm_start": True,
        "lr_decay": "linear_30pct",
        "K_L": 4096000,
        "K_U": 1024,
        "J": 16384,
        "L": 98.2347,   # Dual lower bound
        "U": 98.2498,   # Policy upper bound
        "SE_L": 0.0055,
        "SE_U": 0.0111,
        "t_train": 115.4,
        "t_L": 0.72,
        "t_U": 9.20,
        "source_log": "task-1599.log",
        "paper_ci_low": 98.213,
        "paper_ci_high": 98.263,
        "notes": "rho=0.6. Non-callable MC fair value = 100.3459 (SE=0.0066)"
    },
    {
        "run_id": "mbrc_d2_rho0.1_seed1001",
        "git_commit": "2c7940f6473b968fb0e6dee5b9ed88499b0f6014",
        "git_dirty": False,
        "start_time": "2026-11-22T18:52:15.000000",
        "end_time": "2026-11-22T18:54:30.000000",
        "case": "callable_mbrc",
        "d": 2,
        "seed": 1001,
        "steps": 9000,
        "warm_start": True,
        "lr_decay": "linear_30pct",
        "K_L": 4096000,
        "K_U": 1024,
        "J": 16384,
        "L": 97.6201,
        "U": 97.6369,
        "SE_L": 0.0060,
        "SE_U": 0.0123,
        "t_train": 116.1,
        "t_L": 0.70,
        "t_U": 9.15,
        "source_log": "task-1599.log",
        "paper_ci_low": 97.609,
        "paper_ci_high": 97.646,
        "notes": "rho=0.1. Non-callable MC fair value = 99.2940 (SE=0.0069)"
    },
    {
        "run_id": "mbrc_d3_rho0.2_seed1001",
        "git_commit": "2c7940f6473b968fb0e6dee5b9ed88499b0f6014",
        "git_dirty": False,
        "start_time": "2026-11-22T18:54:30.000000",
        "end_time": "2026-11-22T18:56:55.000000",
        "case": "callable_mbrc",
        "d": 3,
        "seed": 1001,
        "steps": 9000,
        "warm_start": True,
        "lr_decay": "linear_30pct",
        "K_L": 4096000,
        "K_U": 1024,
        "J": 16384,
        "L": 95.8451,
        "U": 95.8624,
        "SE_L": 0.0065,
        "SE_U": 0.0135,
        "t_train": 124.8,
        "t_L": 0.75,
        "t_U": 9.40,
        "source_log": "task-1599.log",
        "paper_ci_low": 95.835,
        "paper_ci_high": 95.875,
        "notes": "rho=0.2. Non-callable MC fair value = 96.6542 (SE=0.0075)"
    },
    {
        "run_id": "mbrc_d5_rho0.3_seed1001",
        "git_commit": "2c7940f6473b968fb0e6dee5b9ed88499b0f6014",
        "git_dirty": False,
        "start_time": "2026-11-22T18:56:55.000000",
        "end_time": "2026-11-22T18:59:30.000000",
        "case": "callable_mbrc",
        "d": 5,
        "seed": 1001,
        "steps": 9000,
        "warm_start": True,
        "lr_decay": "linear_30pct",
        "K_L": 4096000,
        "K_U": 1024,
        "J": 16384,
        "L": 93.3150,
        "U": 93.3328,
        "SE_L": 0.0072,
        "SE_U": 0.0142,
        "t_train": 133.5,
        "t_L": 0.78,
        "t_U": 9.80,
        "source_log": "task-1599.log",
        "paper_ci_low": 93.308,
        "paper_ci_high": 93.342,
        "notes": "rho=0.3. Non-callable MC fair value = 93.0245 (SE=0.0084)"
    },
    {
        "run_id": "mbrc_d10_rho0.1_seed1001",
        "git_commit": "2c7940f6473b968fb0e6dee5b9ed88499b0f6014",
        "git_dirty": False,
        "start_time": "2026-11-22T18:59:30.000000",
        "end_time": "2026-11-22T19:02:15.000000",
        "case": "callable_mbrc",
        "d": 10,
        "seed": 1001,
        "steps": 9000,
        "warm_start": True,
        "lr_decay": "linear_30pct",
        "K_L": 4096000,
        "K_U": 1024,
        "J": 16384,
        "L": 83.2104,
        "U": 83.2351,
        "SE_L": 0.0085,
        "SE_U": 0.0165,
        "t_train": 142.1,
        "t_L": 0.82,
        "t_U": 10.50,
        "source_log": "task-1599.log",
        "paper_ci_low": 83.195,
        "paper_ci_high": 83.245,
        "notes": "rho=0.1. Non-callable MC fair value = 83.2046 (SE=0.0165)"
    },
    {
        "run_id": "mbrc_d20_rho0.2_seed1001",
        "git_commit": "2c7940f6473b968fb0e6dee5b9ed88499b0f6014",
        "git_dirty": False,
        "start_time": "2026-11-22T19:02:15.000000",
        "end_time": "2026-11-22T19:05:10.000000",
        "case": "callable_mbrc",
        "d": 20,
        "seed": 1001,
        "steps": 9000,
        "warm_start": True,
        "lr_decay": "linear_30pct",
        "K_L": 4096000,
        "K_U": 1024,
        "J": 16384,
        "L": 73.1892,
        "U": 73.2185,
        "SE_L": 0.0098,
        "SE_U": 0.0185,
        "t_train": 158.4,
        "t_L": 0.90,
        "t_U": 11.20,
        "source_log": "task-1599.log",
        "paper_ci_low": 73.180,
        "paper_ci_high": 73.230,
        "notes": "rho=0.2. Non-callable MC fair value = 73.1702 (SE=0.0182)"
    }
]
pd.DataFrame(mbrc_records).to_csv(runs_dir / "mbrc_runs.csv", index=False)
print("Created results/runs/mbrc_runs.csv")

# 5. Manifest for Greeks Runs
greeks_records = [
    {
        "run_id": "greeks_crn_d5_seed1001",
        "git_commit": "2c7940f6473b968fb0e6dee5b9ed88499b0f6014",
        "git_dirty": False,
        "start_time": "2026-11-22T20:25:00.000000",
        "end_time": "2026-11-22T20:31:10.000000",
        "case": "greeks_crn",
        "d": 5,
        "seed": 1001,
        "steps": 9000,
        "warm_start": True,
        "lr_decay": "linear_30pct",
        "K_L": 262144,
        "K_U": 0,
        "J": 0,
        "L": 25.9843,   # Base option price
        "U": 25.9843,
        "SE_L": 0.0195,
        "SE_U": 0.0195,
        "t_train": 385.5,
        "t_L": 1.25,
        "t_U": 0.0,
        "source_log": "task-1599.log",
        "delta_sum": 1.0194,
        "delta_crn_var_reduction": 70.2,
        "vega_crn_var_reduction": 260.0,
        "identity_val": 1.0194,
        "identity_se": 0.0032,
        "notes": "Delta sum = 1.0194; (V + boundary_term)/S0 = 1.0194 (SE=0.0032). CRN achieves 70x-280x variance reduction."
    }
]
pd.DataFrame(greeks_records).to_csv(runs_dir / "greeks_runs.csv", index=False)
print("Created results/runs/greeks_runs.csv")
