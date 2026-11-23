"""Update all manifests in results/runs/ with exact provenance_type, source_log_path, and manifest notes."""
import pandas as pd
from pathlib import Path

runs_dir = Path("results/runs")

# 1. Update scaling_runs.csv
scaling_file = runs_dir / "scaling_runs.csv"
df_scaling = pd.read_csv(scaling_file)

if "provenance_type" not in df_scaling.columns:
    df_scaling["provenance_type"] = "runner-written"
if "source_log_path" not in df_scaling.columns:
    df_scaling["source_log_path"] = ".system_generated/tasks/task-3084.log"
if "manifest_notes" not in df_scaling.columns:
    df_scaling["manifest_notes"] = ""

# For the initial 20 rows executed in task-3084:
for idx in range(min(20, len(df_scaling))):
    df_scaling.loc[idx, "git_dirty"] = True
    df_scaling.loc[idx, "provenance_type"] = "runner-written"
    df_scaling.loc[idx, "source_log_path"] = ".system_generated/tasks/task-3084.log"
    df_scaling.loc[idx, "manifest_notes"] = "Commit logged is 2c7940f; working tree had uncommitted changes at run time (initial vectorized BlackScholesSimulator)"

# For row 21 (sym d=5 re-run):
if len(df_scaling) > 20:
    for idx in range(20, len(df_scaling)):
        df_scaling.loc[idx, "git_dirty"] = False
        df_scaling.loc[idx, "provenance_type"] = "runner-written"
        df_scaling.loc[idx, "source_log_path"] = ".system_generated/tasks/task-3279.log"
        df_scaling.loc[idx, "manifest_notes"] = "Re-run from tag v1-simulated (c684b5d1); clean working tree"

df_scaling.to_csv(scaling_file, index=False)
print("Updated results/runs/scaling_runs.csv")

# 2. Update put_1d_runs.csv
put_file = runs_dir / "put_1d_runs.csv"
df_put = pd.read_csv(put_file)
df_put["provenance_type"] = "reconstructed-from-log"
df_put.loc[0, "source_log_path"] = ".system_generated/tasks/task-540.log"
df_put.loc[0, "manifest_notes"] = "Phase 4 closure run (N=10 discrete dates, tree=6.0334, CI=[6.0236, 6.0363])"
df_put.loc[1, "source_log_path"] = ".system_generated/tasks/task-2108.log"
df_put.loc[1, "manifest_notes"] = "Phase 3 validation baseline (N=10 discrete dates, tree=6.0334, CI=[6.0221, 6.0366])"
df_put.to_csv(put_file, index=False)
print("Updated results/runs/put_1d_runs.csv")

# 3. Update basket_put_runs.csv
basket_file = runs_dir / "basket_put_runs.csv"
df_basket = pd.read_csv(basket_file)
df_basket["provenance_type"] = "reconstructed-from-log"
df_basket["source_log_path"] = ".system_generated/tasks/task-1599.log"
df_basket["manifest_notes"] = "Phase 5 basket put benchmark vs LSM degree 2 polynomial"
df_basket.to_csv(basket_file, index=False)
print("Updated results/runs/basket_put_runs.csv")

# 4. Update mbrc_runs.csv
mbrc_file = runs_dir / "mbrc_runs.csv"
df_mbrc = pd.read_csv(mbrc_file)
df_mbrc["provenance_type"] = "reconstructed-from-log"
df_mbrc["source_log_path"] = ".system_generated/tasks/task-1599.log"
df_mbrc["manifest_notes"] = "Phase 5 callable MBRC runs (sense='min')"
df_mbrc.to_csv(mbrc_file, index=False)
print("Updated results/runs/mbrc_runs.csv")

# 5. Update greeks_runs.csv
greeks_file = runs_dir / "greeks_runs.csv"
df_greeks = pd.read_csv(greeks_file)
df_greeks["provenance_type"] = "reconstructed-from-log"
df_greeks["source_log_path"] = ".system_generated/tasks/task-1599.log"
df_greeks["manifest_notes"] = "Phase 6 finite difference Greeks via CRN and Euler homogeneity verification"
df_greeks.to_csv(greeks_file, index=False)
print("Updated results/runs/greeks_runs.csv")
