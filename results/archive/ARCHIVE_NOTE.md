# Archive Notice: Exploratory Phase CSVs

The CSV files in this directory:
- `table1_validation.csv` (Phase 4 baseline)
- `scaling_symmetric.csv` (Phase 5/6 earlier runs)
- `scaling_asymmetric.csv` (Phase 5/6 earlier runs)

**Archival Reason**:
The metadata columns (`steps_per_network`, `batch_size`, `warm_start`, `lr_decay`, `K_L`, `K_U`, `J`, `timestamp`, `seed`) in these earlier CSVs were backfilled post-hoc by helper scripts during iterative development phases rather than emitted directly by the experiment runner at run time.

**Current Ground Truth**:
All current benchmark and scaling results are strictly logged directly by the experiment runner at run time into:
- `results/runs/scaling_runs.csv` (Full 20-run sequential suite with commit hash, ISO timestamps, SEs, and runtimes)
- `results/runs/put_1d_runs.csv` (1D Bermudan put runs)
- `results/runs/basket_put_runs.csv` (5D Bermudan basket put vs LSM)
- `results/runs/mbrc_runs.csv` (Multi-asset barrier reverse convertible runs)
- `results/runs/greeks_runs.csv` (CRN Greeks variance reduction and portfolio identity)
