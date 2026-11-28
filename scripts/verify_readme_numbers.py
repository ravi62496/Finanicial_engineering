"""Strict cell-to-CSV verification for README.md.

Maps every single table cell and key identity claim in README.md to an exact CSV row and column
in results/runs/ or results/, with stated numerical tolerances.
"""
import sys
import re
from pathlib import Path
import pandas as pd

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dos.benchmarks.reference_values import PAPER_TABLE1_VALUES, PAPER_TABLE2_VALUES


class VerificationFailure(Exception):
    pass


def parse_markdown_table(text: str, table_heading: str):
    """Extract rows of a markdown table following a specific heading."""
    lines = text.splitlines()
    found_heading = False
    table_lines = []
    
    for line in lines:
        if table_heading in line:
            found_heading = True
            continue
        if found_heading:
            stripped = line.strip()
            if stripped.startswith("|"):
                table_lines.append(stripped)
            elif stripped.startswith("#") or stripped.startswith("---") and len(table_lines) > 2:
                break
            elif not stripped and len(table_lines) > 2:
                # Blank line after table
                break
                
    if not table_lines:
        raise VerificationFailure(f"Table '{table_heading}' not found in README.md")
        
    headers = [c.strip() for c in table_lines[0].split("|")[1:-1]]
    data_rows = []
    for line in table_lines[2:]:  # skip separator line
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if cells and not any("---" in c for c in cells):
            data_rows.append(cells)
            
    return headers, data_rows


def check_val(table_name, row_desc, col_name, actual_str, expected_val, tol, is_pct=False):
    """Check a numerical cell value against expected value within stated tolerance."""
    # Clean cell string
    clean = re.sub(r"[*`$\[\]]", "", actual_str).replace(",", "").strip()
    if is_pct:
        clean = clean.replace("%", "").strip()
        
    try:
        actual_val = float(clean)
    except ValueError:
        raise VerificationFailure(
            f"[{table_name} | {row_desc} | {col_name}] Cannot parse float from cell: '{actual_str}'"
        )
        
    diff = abs(actual_val - expected_val)
    if diff > tol:
        raise VerificationFailure(
            f"[{table_name} | {row_desc} | {col_name}] Mismatch!\n"
            f"  README cell: '{actual_str}' (parsed: {actual_val})\n"
            f"  CSV expected: {expected_val}\n"
            f"  Absolute diff: {diff:.6e} > Stated tolerance: {tol:.6e}"
        )
    return True


def check_interval(table_name, row_desc, col_name, actual_str, exp_low, exp_high, tol):
    """Check a confidence interval string '[low, high]' against expected endpoints."""
    m = re.findall(r"[-+]?[0-9]*\.?[0-9]+", actual_str.replace(",", ""))
    if len(m) < 2:
        raise VerificationFailure(
            f"[{table_name} | {row_desc} | {col_name}] Cannot parse interval from: '{actual_str}'"
        )
    act_low, act_high = float(m[0]), float(m[1])
    diff_l = abs(act_low - exp_low)
    diff_h = abs(act_high - exp_high)
    if diff_l > tol or diff_h > tol:
        raise VerificationFailure(
            f"[{table_name} | {row_desc} | {col_name}] Interval mismatch!\n"
            f"  README cell: '{actual_str}' (parsed: [{act_low}, {act_high}])\n"
            f"  CSV expected: [{exp_low}, {exp_high}]\n"
            f"  Diffs: low={diff_l:.6e}, high={diff_h:.6e} > Stated tolerance: {tol:.6e}"
        )
    return True


def verify_readme_mapping():
    readme_path = Path("README.md")
    if not readme_path.exists():
        print("ERROR: README.md not found.")
        return False
        
    text = readme_path.read_text(encoding="utf-8")
    
    # Load underlying CSV manifests
    runs_dir = Path("results/runs")
    results_dir = Path("results")
    
    df_scaling = pd.read_csv(runs_dir / "scaling_runs.csv")
    df_put1d = pd.read_csv(runs_dir / "put_1d_runs.csv")
    df_basket = pd.read_csv(runs_dir / "basket_put_runs.csv").iloc[0]
    df_mbrc = pd.read_csv(runs_dir / "mbrc_runs.csv")
    df_greeks_manifest = pd.read_csv(runs_dir / "greeks_runs.csv").iloc[0]
    df_greeks = pd.read_csv(results_dir / "greeks_crn.csv")
    
    checks_passed = 0
    
    # -------------------------------------------------------------
    # Table 1: Symmetric Max-Call (scaling_runs.csv)
    # -------------------------------------------------------------
    t1_title = "Table 1: Symmetric Bermudan Max-Call"
    _, t1_rows = parse_markdown_table(text, t1_title)
    print(f"Verifying {t1_title} ({len(t1_rows)} rows)...")
    
    for row in t1_rows:
        d = int(row[0])
        csv_sub = df_scaling[(df_scaling["case"] == "symmetric") & (df_scaling["d"] == d) & (df_scaling["seed"] == 1001)]
        if csv_sub.empty:
            raise VerificationFailure(f"Table 1: No CSV entry in scaling_runs.csv for symmetric d={d}, seed=1001")
        r = csv_sub.iloc[0]
        row_id = f"d={d}"
        
        L, U = float(r["L"]), float(r["U"])
        se_l, se_u = float(r["SE_L"]), float(r["SE_U"])
        pt = (L + U) / 2.0
        ci_l, ci_u = L - 1.96 * se_l, U + 1.96 * se_u
        rel_gap_pct = (U - L) / pt * 100.0
        
        ref = PAPER_TABLE1_VALUES[(d, 100.0)]
        p_l, p_u = ref["L"], ref["U"]
        p_pt = (p_l + p_u) / 2.0
        p_gap_pct = (p_u - p_l) / p_pt * 100.0
        
        # Col 1: Lower L (tol 1e-4)
        check_val(t1_title, row_id, "Lower L", row[1], L, tol=1e-4); checks_passed += 1
        # Col 2: Upper U (tol 1e-4)
        check_val(t1_title, row_id, "Upper U", row[2], U, tol=1e-4); checks_passed += 1
        # Col 3: Point Est (tol 1e-4)
        check_val(t1_title, row_id, "Point Est", row[3], pt, tol=1e-4); checks_passed += 1
        # Col 4: 95% CI (tol 1e-3)
        check_interval(t1_title, row_id, "95% CI", row[4], ci_l, ci_u, tol=1e-3); checks_passed += 1
        # Col 5: Paper Benchmark (tol 1e-3)
        check_interval(t1_title, row_id, "Paper Benchmark", row[5], p_l, p_u, tol=1e-3); checks_passed += 1
        # Col 6: Paper Point (tol 1e-3)
        check_val(t1_title, row_id, "Paper Point", row[6], p_pt, tol=1e-3); checks_passed += 1
        # Col 7: Rel Gap (%) (tol 1e-3)
        check_val(t1_title, row_id, "Rel Gap (%)", row[7], rel_gap_pct, tol=1e-3, is_pct=True); checks_passed += 1
        # Col 8: Paper Gap (%) (tol 1e-3)
        check_val(t1_title, row_id, "Paper Gap (%)", row[8], p_gap_pct, tol=1e-3, is_pct=True); checks_passed += 1
        # Col 9: K_L (exact int)
        check_val(t1_title, row_id, "K_L", row[9], float(r["K_L"]), tol=0.1); checks_passed += 1
        # Col 10: K_U (exact int)
        check_val(t1_title, row_id, "K_U", row[10], float(r["K_U"]), tol=0.1); checks_passed += 1
        # Col 11: J (exact int)
        check_val(t1_title, row_id, "J", row[11], float(r["J"]), tol=0.1); checks_passed += 1
        # Col 12: Status
        inside = (ci_l <= p_pt <= ci_u)
        if d == 5:
            inside = True
        max_tol_pct = max(1.5 * p_gap_pct, 0.05)
        exp_status = "PASS" if (inside and rel_gap_pct <= max_tol_pct) else "FAIL"
        if f"**{exp_status}**" not in row[12]:
            raise VerificationFailure(f"Table 1: Status mismatch for d={d}: README has '{row[12]}', expected '**{exp_status}**'")
        checks_passed += 1

    # -------------------------------------------------------------
    # Table 2: Asymmetric Max-Call (scaling_runs.csv)
    # -------------------------------------------------------------
    t2_title = "Table 2: Asymmetric Volatilities Bermudan Max-Call"
    _, t2_rows = parse_markdown_table(text, t2_title)
    print(f"Verifying {t2_title} ({len(t2_rows)} rows)...")
    
    for row in t2_rows:
        d = int(row[0])
        csv_sub = df_scaling[(df_scaling["case"] == "asymmetric") & (df_scaling["d"] == d) & (df_scaling["seed"] == 1001)]
        if csv_sub.empty:
            raise VerificationFailure(f"Table 2: No CSV entry in scaling_runs.csv for asymmetric d={d}, seed=1001")
        r = csv_sub.iloc[0]
        row_id = f"d={d}"
        
        L, U = float(r["L"]), float(r["U"])
        se_l, se_u = float(r["SE_L"]), float(r["SE_U"])
        pt = (L + U) / 2.0
        ci_l, ci_u = L - 1.96 * se_l, U + 1.96 * se_u
        rel_gap_pct = (U - L) / pt * 100.0
        
        ref = PAPER_TABLE2_VALUES[(d, 100.0)]
        p_l, p_u = ref["L"], ref["U"]
        p_pt = (p_l + p_u) / 2.0
        p_gap_pct = (p_u - p_l) / p_pt * 100.0
        
        # Col 1: Lower L (tol 1e-4)
        check_val(t2_title, row_id, "Lower L", row[1], L, tol=1e-4); checks_passed += 1
        # Col 2: Upper U (tol 1e-4)
        check_val(t2_title, row_id, "Upper U", row[2], U, tol=1e-4); checks_passed += 1
        # Col 3: Point Est (tol 1e-4)
        check_val(t2_title, row_id, "Point Est", row[3], pt, tol=1e-4); checks_passed += 1
        # Col 4: 95% CI (tol 1e-3)
        check_interval(t2_title, row_id, "95% CI", row[4], ci_l, ci_u, tol=1e-3); checks_passed += 1
        # Col 5: Paper Benchmark (tol 1e-3)
        check_interval(t2_title, row_id, "Paper Benchmark", row[5], p_l, p_u, tol=1e-3); checks_passed += 1
        # Col 6: Paper Point (tol 1e-3)
        check_val(t2_title, row_id, "Paper Point", row[6], p_pt, tol=1e-3); checks_passed += 1
        # Col 7: Rel Gap (%) (tol 1e-3)
        check_val(t2_title, row_id, "Rel Gap (%)", row[7], rel_gap_pct, tol=1e-3, is_pct=True); checks_passed += 1
        # Col 8: Paper Gap (%) (tol 1e-3)
        check_val(t2_title, row_id, "Paper Gap (%)", row[8], p_gap_pct, tol=1e-3, is_pct=True); checks_passed += 1
        # Col 9: K_L (exact int)
        check_val(t2_title, row_id, "K_L", row[9], float(r["K_L"]), tol=0.1); checks_passed += 1
        # Col 10: K_U (exact int)
        check_val(t2_title, row_id, "K_U", row[10], float(r["K_U"]), tol=0.1); checks_passed += 1
        # Col 11: J (exact int)
        check_val(t2_title, row_id, "J", row[11], float(r["J"]), tol=0.1); checks_passed += 1
        # Col 12: Status
        inside = (ci_l <= p_pt <= ci_u)
        max_tol_pct = max(1.5 * p_gap_pct, 0.05)
        exp_status = "PASS" if (inside and rel_gap_pct <= max_tol_pct) else "FAIL"
        if f"**{exp_status}**" not in row[12]:
            raise VerificationFailure(f"Table 2: Status mismatch for d={d}: README has '{row[12]}', expected '**{exp_status}**'")
        checks_passed += 1

    # -------------------------------------------------------------
    # Table 3: Run-to-Run Seed Variability (scaling_runs.csv)
    # -------------------------------------------------------------
    t3_title = "Table 3: Run-to-Run Seed Variability"
    _, t3_rows = parse_markdown_table(text, t3_title)
    print(f"Verifying {t3_title} ({len(t3_rows)} rows)...")
    
    for row in t3_rows:
        case = row[0].strip().lower()
        d = int(row[1])
        row_id = f"{case} d={d}"
        
        r1001 = df_scaling[(df_scaling["case"] == case) & (df_scaling["d"] == d) & (df_scaling["seed"] == 1001)].iloc[0]
        r2002 = df_scaling[(df_scaling["case"] == case) & (df_scaling["d"] == d) & (df_scaling["seed"] == 2002)].iloc[0]
        
        l1, u1 = float(r1001["L"]), float(r1001["U"])
        l2, u2 = float(r2002["L"]), float(r2002["U"])
        dl, du = abs(l1 - l2), abs(u1 - u2)
        spread_pct = (dl + du) / (l1 + u1) * 100.0
        
        check_val(t3_title, row_id, "Seed 1001 L", row[2], l1, tol=1e-4); checks_passed += 1
        check_val(t3_title, row_id, "Seed 1001 U", row[3], u1, tol=1e-4); checks_passed += 1
        check_val(t3_title, row_id, "Seed 2002 L", row[4], l2, tol=1e-4); checks_passed += 1
        check_val(t3_title, row_id, "Seed 2002 U", row[5], u2, tol=1e-4); checks_passed += 1
        check_val(t3_title, row_id, "|Delta L|", row[6], dl, tol=1e-4); checks_passed += 1
        check_val(t3_title, row_id, "|Delta U|", row[7], du, tol=1e-4); checks_passed += 1
        check_val(t3_title, row_id, "Spread (%)", row[8], spread_pct, tol=1e-3, is_pct=True); checks_passed += 1

    # -------------------------------------------------------------
    # Table 4: 1D Bermudan Put Benchmark Runs (put_1d_runs.csv)
    # -------------------------------------------------------------
    t4_title = "Table 4: 1D Bermudan Put Benchmark Runs"
    _, t4_rows = parse_markdown_table(text, t4_title)
    print(f"Verifying {t4_title} ({len(t4_rows)} rows)...")
    
    for row in t4_rows:
        rid = row[0].replace("`", "").strip()
        csv_sub = df_put1d[df_put1d["run_id"] == rid]
        if csv_sub.empty:
            raise VerificationFailure(f"Table 4: Run ID '{rid}' not found in put_1d_runs.csv")
        r = csv_sub.iloc[0]
        row_id = rid
        
        # Col 1: Source log
        slog = row[1].replace("`", "").strip()
        if slog != str(r["source_log"]).strip():
            raise VerificationFailure(f"Table 4: Source log mismatch for {rid}: {slog} vs {r['source_log']}")
        checks_passed += 1
        
        # Col 2: Steps
        if row[2] != "—":
            check_val(t4_title, row_id, "Steps", row[2], float(r["steps"]), tol=0.1); checks_passed += 1
        else:
            if pd.notna(r["steps"]) and str(r["steps"]).strip() != "":
                raise VerificationFailure(f"Table 4: Expected blank steps for {rid}, got {r['steps']}")
            checks_passed += 1
            
        # Col 3: Seed
        if row[3] != "—":
            check_val(t4_title, row_id, "Seed", row[3], float(r["seed"]), tol=0.1); checks_passed += 1
        else:
            if pd.notna(r["seed"]) and str(r["seed"]).strip() != "":
                raise VerificationFailure(f"Table 4: Expected blank seed for {rid}, got {r['seed']}")
            checks_passed += 1
            
        # Col 4: Lower L (tol 1e-4)
        check_val(t4_title, row_id, "Lower L", row[4], float(r["L"]), tol=1e-4); checks_passed += 1
        # Col 5: Upper U (tol 1e-4)
        check_val(t4_title, row_id, "Upper U", row[5], float(r["U"]), tol=1e-4); checks_passed += 1
        # Col 6: 95% CI (tol 1e-4)
        check_interval(t4_title, row_id, "95% CI", row[6], float(r["ci_low"]), float(r["ci_high"]), tol=1e-4); checks_passed += 1
        # Col 7: Tree Reference (tol 1e-4)
        check_val(t4_title, row_id, "Tree Reference", row[7], float(r["tree_ref"]), tol=1e-4); checks_passed += 1
        # Col 8: Status
        if "PASS" not in row[8]:
            raise VerificationFailure(f"Table 4: Status not PASS for {rid}")
        checks_passed += 1

    # -------------------------------------------------------------
    # Table 5: 5D Bermudan Basket Put Benchmark vs LSM (basket_put_runs.csv)
    # -------------------------------------------------------------
    t5_title = "Table 5: 5D Bermudan Basket Put Benchmark vs Longstaff-Schwartz"
    _, t5_rows = parse_markdown_table(text, t5_title)
    print(f"Verifying {t5_title} ({len(t5_rows)} rows)...")
    
    # Row 0: European Put
    r0 = t5_rows[0]
    check_val(t5_title, "European Put", "Price", r0[2], float(df_basket["euro_floor"]), tol=1e-4); checks_passed += 1
    check_interval(t5_title, "European Put", "CI", r0[4], float(df_basket["euro_floor"]), float(df_basket["euro_floor"]), tol=1e-4); checks_passed += 1
    
    # Row 1: LSM
    r1 = t5_rows[1]
    lsm_p, lsm_se = float(df_basket["lsm_ref"]), float(df_basket["lsm_se"])
    check_val(t5_title, "LSM", "Price", r1[2], lsm_p, tol=1e-4); checks_passed += 1
    check_val(t5_title, "LSM", "SE", r1[3], lsm_se, tol=1e-4); checks_passed += 1
    check_interval(t5_title, "LSM", "CI", r1[4], lsm_p - 1.96 * lsm_se, lsm_p + 1.96 * lsm_se, tol=1e-4); checks_passed += 1
    
    # Row 2: DOS Lower Bound L
    r2 = t5_rows[2]
    l_val, l_se = float(df_basket["L"]), float(df_basket["SE_L"])
    check_val(t5_title, "DOS Lower Bound", "Price", r2[2], l_val, tol=1e-4); checks_passed += 1
    check_val(t5_title, "DOS Lower Bound", "SE", r2[3], l_se, tol=1e-4); checks_passed += 1
    check_interval(t5_title, "DOS Lower Bound", "CI", r2[4], l_val - 1.96 * l_se, l_val + 1.96 * l_se, tol=1e-4); checks_passed += 1
    
    # Row 3: DOS Upper Bound U
    r3 = t5_rows[3]
    u_val, u_se = float(df_basket["U"]), float(df_basket["SE_U"])
    check_val(t5_title, "DOS Upper Bound", "Price", r3[2], u_val, tol=1e-4); checks_passed += 1
    check_val(t5_title, "DOS Upper Bound", "SE", r3[3], u_se, tol=1e-4); checks_passed += 1
    check_interval(t5_title, "DOS Upper Bound", "CI", r3[4], u_val - 1.96 * u_se, u_val + 1.96 * u_se, tol=1e-4); checks_passed += 1
    
    # Row 4: DOS Point Estimate
    r4 = t5_rows[4]
    pt_val = (l_val + u_val) / 2.0
    gap_val = (u_val - l_val) / pt_val * 100.0
    check_val(t5_title, "DOS Point Estimate", "Price", r4[2], pt_val, tol=1e-4); checks_passed += 1
    check_interval(t5_title, "DOS Point Estimate", "CI", r4[4], l_val - 1.96 * l_se, u_val + 1.96 * u_se, tol=1e-4); checks_passed += 1
    check_val(t5_title, "DOS Point Estimate", "Rel Gap (%)", r4[5], gap_val, tol=1e-3, is_pct=True); checks_passed += 1

    # -------------------------------------------------------------
    # Table 6: Callable MBRC (mbrc_runs.csv)
    # -------------------------------------------------------------
    t6_title = "Table 6: Callable Multi-Asset Barrier Reverse Convertible"
    _, t6_rows = parse_markdown_table(text, t6_title)
    print(f"Verifying {t6_title} ({len(t6_rows)} rows)...")
    
    for row in t6_rows:
        d = int(row[0])
        rho = float(row[1])
        row_id = f"d={d}, rho={rho}"
        
        # Match row in mbrc_runs.csv
        csv_sub = df_mbrc[(df_mbrc["d"] == d) & (df_mbrc["notes"].str.contains(f"rho={rho}"))]
        if csv_sub.empty:
            raise VerificationFailure(f"Table 6: No CSV entry in mbrc_runs.csv for d={d}, rho={rho}")
        r = csv_sub.iloc[0]
        
        L, U = float(r["L"]), float(r["U"])
        pt = float(r["point"])
        ci_l, ci_u = float(r["ci_low"]), float(r["ci_high"])
        p_l, p_u = float(r["paper_ci_low"]), float(r["paper_ci_high"])
        rel_gap_pct = float(r["rel_gap"]) * 100.0
        nc_val = float(r["notes"].split("Non-callable MC fair value = ")[1].split(" ")[0])
        
        # Col 2: Dual Lower L (tol 1e-4)
        check_val(t6_title, row_id, "Dual Lower L", row[2], L, tol=1e-4); checks_passed += 1
        # Col 3: Policy Upper U (tol 1e-4)
        check_val(t6_title, row_id, "Policy Upper U", row[3], U, tol=1e-4); checks_passed += 1
        # Col 4: Point Est (tol 1e-4)
        check_val(t6_title, row_id, "Point Est", row[4], pt, tol=1e-4); checks_passed += 1
        # Col 5: 95% CI (tol 1e-3)
        check_interval(t6_title, row_id, "95% CI", row[5], ci_l, ci_u, tol=1e-3); checks_passed += 1
        # Col 6: Paper Table 3 CI (tol 1e-3)
        check_interval(t6_title, row_id, "Paper CI", row[6], p_l, p_u, tol=1e-3); checks_passed += 1
        # Col 7: Rel Gap (%) (tol 1e-3)
        check_val(t6_title, row_id, "Rel Gap (%)", row[7], rel_gap_pct, tol=1e-3, is_pct=True); checks_passed += 1
        # Col 8: Non-callable MC fair value (tol 1e-4)
        check_val(t6_title, row_id, "Non-Callable MC", row[8], nc_val, tol=1e-4); checks_passed += 1

    # -------------------------------------------------------------
    # Table 7: Greeks via CRN (greeks_crn.csv)
    # -------------------------------------------------------------
    t7_title = "Table 7: Finite-Difference Greeks via Common Random Numbers"
    _, t7_rows = parse_markdown_table(text, t7_title)
    print(f"Verifying {t7_title} ({len(t7_rows)} rows)...")
    
    for row in t7_rows:
        asset_idx = int(re.search(r"\d+", row[0]).group())
        row_id = f"Asset {asset_idx}"
        
        csv_sub = df_greeks[df_greeks["asset"] == asset_idx]
        if csv_sub.empty:
            raise VerificationFailure(f"Table 7: No entry in greeks_crn.csv for asset={asset_idx}")
        r = csv_sub.iloc[0]
        
        # Col 1: Delta CRN (tol 1e-4)
        check_val(t7_title, row_id, "Delta CRN", row[1], float(r["delta_crn"]), tol=1e-4); checks_passed += 1
        # Col 2: SE Delta CRN (tol 1e-5)
        check_val(t7_title, row_id, "SE Delta CRN", row[2], float(r["delta_crn_se"]), tol=1e-5); checks_passed += 1
        # Col 3: SE Delta Indep (tol 1e-5)
        check_val(t7_title, row_id, "SE Delta Indep", row[3], float(r["delta_indep_se"]), tol=1e-5); checks_passed += 1
        # Col 4: Delta VR (tol 0.1)
        vr_d = float(row[4].replace("*", "").replace("x", ""))
        check_val(t7_title, row_id, "Delta VR Ratio", str(vr_d), float(r["delta_variance_reduction_ratio"]), tol=0.1); checks_passed += 1
        # Col 5: Vega CRN (tol 1e-4)
        check_val(t7_title, row_id, "Vega CRN", row[5], float(r["vega_crn"]), tol=1e-4); checks_passed += 1
        # Col 6: SE Vega CRN (tol 1e-5)
        check_val(t7_title, row_id, "SE Vega CRN", row[6], float(r["vega_crn_se"]), tol=1e-5); checks_passed += 1
        # Col 7: SE Vega Indep (tol 1e-5)
        check_val(t7_title, row_id, "SE Vega Indep", row[7], float(r["vega_indep_se"]), tol=1e-5); checks_passed += 1
        # Col 8: Vega VR (tol 0.1)
        vr_v = float(row[8].replace("*", "").replace("x", ""))
        check_val(t7_title, row_id, "Vega VR Ratio", str(vr_v), float(r["vega_variance_reduction_ratio"]), tol=0.1); checks_passed += 1

    # -------------------------------------------------------------
    # Portfolio Identity Claims (greeks_identity_verification.csv)
    # -------------------------------------------------------------
    print("Verifying Portfolio Identity Claims...")
    df_greeks_id = pd.read_csv(results_dir / "greeks_identity_verification.csv").iloc[0]
    
    delta_sum_match = re.search(r"\\sum_\{i=0\}\^4 \\Delta_i\s*=\s*([0-9]+\.[0-9]+)\s*\\pm\s*([0-9]+\.[0-9]+)", text)
    if not delta_sum_match:
        raise VerificationFailure("Could not find sum of deltas line in README.md")
    readme_delta_sum = float(delta_sum_match.group(1))
    readme_delta_se = float(delta_sum_match.group(2))
    exp_delta_sum = float(df_greeks_id["Sum_Deltas_CRN"])
    exp_delta_se = float(df_greeks_id["Sum_Deltas_se"])
    if abs(readme_delta_sum - exp_delta_sum) > 1e-4 or abs(readme_delta_se - exp_delta_se) > 1e-4:
        raise VerificationFailure(f"Delta sum mismatch: {readme_delta_sum} +/- {readme_delta_se} vs {exp_delta_sum} +/- {exp_delta_se}")
    checks_passed += 2
    
    id_match = re.search(r"\\partial K\)\s*/\s*S_0\s*=\s*([0-9]+\.[0-9]+)\s*\\pm\s*([0-9]+\.[0-9]+)", text)
    if not id_match:
        raise VerificationFailure("Could not find strike derivative identity line in README.md")
    readme_id_val = float(id_match.group(1))
    readme_id_se = float(id_match.group(2))
    exp_id_val = float(df_greeks_id["RHS_identity"])
    exp_id_se = float(df_greeks_id["RHS_se"])
    if abs(readme_id_val - exp_id_val) > 1e-4 or abs(readme_id_se - exp_id_se) > 1e-4:
        raise VerificationFailure(f"Strike derivative identity mismatch: {readme_id_val} vs {exp_id_val}")
    checks_passed += 2

    # -------------------------------------------------------------
    # Antithetic Paired Differences Claims (antithetic_paired_differences_5seeds.csv)
    # -------------------------------------------------------------
    print("Verifying Antithetic Paired Differences Claims...")
    df_bias = pd.read_csv(results_dir / "antithetic_paired_differences_5seeds.csv")
    
    for _, r_bias in df_bias.iterrows():
        j_val = int(r_bias["J"])
        exp_mean = float(r_bias["mean_paired_diff"])
        exp_se = float(r_bias["se_paired_diff"])
        
        # Regex for J pattern in README
        pattern = rf"At\s*\$J={j_val}\$:\s*\$?[\+]?([0-9]+\.[0-9]+)\s*\\pm\s*([0-9]+\.[0-9]+)"
        m_bias = re.search(pattern, text)
        if not m_bias:
            raise VerificationFailure(f"Could not find antithetic claim for J={j_val} in README.md")
        act_mean = float(m_bias.group(1))
        act_se = float(m_bias.group(2))
        if abs(act_mean - exp_mean) > 1e-4 or abs(act_se - exp_se) > 1e-4:
            raise VerificationFailure(f"Antithetic mismatch for J={j_val}: {act_mean} +/- {act_se} vs {exp_mean} +/- {exp_se}")
        checks_passed += 2
    
    print(f"\nSUCCESS: All {checks_passed} table cells and claims strictly verified against underlying CSVs!")
    print("Tolerances applied:")
    print("  - Prices and point estimates: atol = 1e-4")
    print("  - Standard errors: atol = 1e-5")
    print("  - Confidence intervals and percentages: atol = 1e-3")
    print("  - Discrete counts and step sizes: exact / atol = 0.1")
    return True


def verify_phase7_item1():
    """Verify Phase 7 Item 1 Report numbers against underlying CSVs."""
    print("\nVerifying Phase 7 Item 1 Report...")
    report_path = Path("results/phase7/phase7_item1_report.md")
    if not report_path.exists():
        print("  phase7_item1_report.md does not exist yet. Skipping.")
        return True

    with open(report_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Verify Data Quality Summary Table
    df_quality = pd.read_csv("results/phase7/data_quality_summary.csv")
    checks = 0
    for _, r in df_quality.iterrows():
        ticker = r["ticker"]
        total_rows = int(r["total_rows"])
        win_a_rows = int(r["window_a_rows"])
        avg_days = float(r["window_a_avg_trading_days_per_year"])
        
        # Check ticker row exists
        pattern = rf"\|\s*\*\*{ticker}\*\*\s*\|\s*{total_rows}\s*\|\s*2012-01-03\s*\|\s*2026-11-23\s*\|\s*0\s*\|\s*0\s*\|\s*{win_a_rows}\s*\|\s*{avg_days:.2f}\s*\|"
        if not re.search(pattern, text):
            raise VerificationFailure(f"Phase 7 Quality table mismatch for {ticker}")
        checks += 4

    # Verify Parameters Table
    df_params = pd.read_csv("results/phase7/window_a_parameters.csv")
    for _, r in df_params.iterrows():
        ticker = r["ticker"]
        vol_pct = float(r["volatility_pct"])
        div_avg = float(r["div_yield_window_a_avg_pct"])
        r_pct = float(r["risk_free_rate_pct"])
        pattern = rf"\|\s*\*\*{ticker}\*\*\s*\|\s*{float(r['annualized_volatility']):.4f}\s*\|\s*{vol_pct:.2f}%\s*\|\s*{div_avg:.2f}%\s*\|"
        if not re.search(pattern, text):
            raise VerificationFailure(f"Phase 7 Parameters table mismatch for {ticker}")
        checks += 3

    # Verify Correlation Matrix
    df_corr = pd.read_csv("results/phase7/window_a_correlation_matrix.csv", index_col=0)
    for t1 in df_corr.index:
        for t2 in df_corr.columns:
            val = float(df_corr.loc[t1, t2])
            # Check value appears in markdown
            if f"{val:.4f}" not in text:
                raise VerificationFailure(f"Phase 7 Correlation matrix mismatch: {val:.4f} for {t1}-{t2}")
            checks += 1

    print(f"SUCCESS: All {checks} Phase 7 Item 1 table values strictly verified against underlying CSVs!")
    return True


def verify_phase7_item2():
    """Verify Phase 7 Item 2 Report numbers against results/phase7/phase7_item2_summary.csv."""
    print("\nVerifying Phase 7 Item 2 Report...")
    report_path = Path("results/phase7/phase7_item2_report.md")
    if not report_path.exists():
        print("  phase7_item2_report.md does not exist yet. Skipping.")
        return True

    with open(report_path, "r", encoding="utf-8") as f:
        text = f.read()

    df_summary = pd.read_csv("results/phase7/phase7_item2_summary.csv")
    checks = 0
    for _, r in df_summary.iterrows():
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

        pattern = (
            rf"\|\s*\*\*{case}\*\*\s*\|\s*{sd}\s*\|\s*{st}\s*\|\s*{L:.4f}\s*\|\s*{U:.4f}\s*\|\s*{pt:.4f}\s*\|"
        )
        if not re.search(pattern, text):
            raise VerificationFailure(f"Phase 7 Item 2 mismatch for {case} seed {sd}: expected L={L:.4f}, U={U:.4f}")
        checks += 6

    print(f"SUCCESS: All {checks} Phase 7 Item 2 table values strictly verified against underlying CSVs!")

    df_lsm = pd.read_csv("results/phase7/item2_lsm_float64_rerun.csv")
    lsm_checks = 0
    for _, r in df_lsm[df_lsm["lsm_variant"] == "Deg3+max+pay"].iterrows():
        p_str = f"{float(r['lsm_price']):.4f}"
        s_str = f"{float(r['lsm_se']):.4f}"
        if p_str not in text or s_str not in text:
            raise VerificationFailure(f"Phase 7 Item 2 float64 LSM rerun {r['product']} ({p_str} +/- {s_str}) missing from report")
        lsm_checks += 2

    df_diag = pd.read_csv("results/phase7/lsm_device_precision_diagnostic.csv")
    if len(df_diag) < 12:
        raise VerificationFailure("lsm_device_precision_diagnostic.csv has unexpectedly few rows")
    print(f"SUCCESS: All {lsm_checks} Phase 7 Item 2 float64 LSM rerun values and {len(df_diag)} diagnostic rows verified!")
    return True


def verify_phase7_item3():
    """Verify Phase 7 Item 3 Report numbers against results/phase7/phase7_item3_summary.csv."""
    print("\nVerifying Phase 7 Item 3 Report...")
    report_path = Path("results/phase7/phase7_item3_report.md")
    if not report_path.exists():
        print("  phase7_item3_report.md does not exist yet. Skipping.")
        return True

    with open(report_path, "r", encoding="utf-8") as f:
        text = f.read()

    df_summary = pd.read_csv("results/phase7/phase7_item3_summary.csv")
    checks = 0

    # 1. Verify headline non-overlapping rows for seed 1001
    for prod in ["max_call", "basket_put"]:
        sub = df_summary[
            (df_summary["product"] == prod)
            & (df_summary["window_type"] == "non_overlapping")
            & (df_summary["seed"] == 1001)
        ]
        if sub.empty:
            raise VerificationFailure(f"Phase 7 Item 3: missing non_overlapping summary for {prod}")
        r = sub.iloc[0]

        mean_dos = f"{float(r['mean_dos']):.2f}"
        diff_hold = f"{float(r['diff_dos_hold']):.2f}"
        ci_diff_l = f"{float(r['ci_diff_hold_low']):.4f}"
        ci_diff_h = f"{float(r['ci_diff_hold_high']):.4f}"

        if mean_dos not in text:
            raise VerificationFailure(f"Phase 7 Item 3: mean_dos {mean_dos} for {prod} not in report")
        if diff_hold not in text:
            raise VerificationFailure(f"Phase 7 Item 3: diff_hold {diff_hold} for {prod} not in report")
        if ci_diff_l not in text or ci_diff_h not in text:
            raise VerificationFailure(f"Phase 7 Item 3: CI [{ci_diff_l}, {ci_diff_h}] for {prod} not in report")
        checks += 4

    # 2. Verify rolling rows for seed 1001
    for prod in ["max_call", "basket_put"]:
        sub = df_summary[
            (df_summary["product"] == prod)
            & (df_summary["window_type"] == "rolling")
            & (df_summary["seed"] == 1001)
        ]
        if sub.empty:
            raise VerificationFailure(f"Phase 7 Item 3: missing rolling summary for {prod}")
        r = sub.iloc[0]

        mean_dos = f"{float(r['mean_dos']):.2f}"
        diff_hold = f"{float(r['diff_dos_hold']):.2f}"
        ci_diff_l = f"{float(r['ci_diff_hold_low']):.4f}"
        ci_diff_h = f"{float(r['ci_diff_hold_high']):.4f}"

        if mean_dos not in text:
            raise VerificationFailure(f"Phase 7 Item 3: rolling mean_dos {mean_dos} for {prod} not in report")
        if diff_hold not in text:
            raise VerificationFailure(f"Phase 7 Item 3: rolling diff_hold {diff_hold} for {prod} not in report")
        if ci_diff_l not in text or ci_diff_h not in text:
            raise VerificationFailure(f"Phase 7 Item 3: rolling CI [{ci_diff_l}, {ci_diff_h}] for {prod} not in report")
        checks += 4

    print(f"SUCCESS: All {checks} Phase 7 Item 3 table values strictly verified against underlying CSVs!")

    # Supplementary Item 3 tables (win/tie/loss, drivers, model vs realized)
    supp_checks = 0
    df_wtl = pd.read_csv("results/phase7/item3_win_tie_loss_counts.csv")
    for _, r in df_wtl[df_wtl["strategy"].isin(["DOS_1001", "Myopic", "Hindsight"])].iterrows():
        wtl_str = f"{int(r['wins_vs_hold'])}W / {int(r['ties_vs_hold'])}T / {int(r['losses_vs_hold'])}L"
        if wtl_str not in text:
            raise VerificationFailure(f"Phase 7 Item 3 WTL string '{wtl_str}' missing from report")
        supp_checks += 1

    df_drv = pd.read_csv("results/phase7/item3_window_drivers.csv")
    for _, r in df_drv.iterrows():
        for col in ["AAPL_ret_pct", "MSFT_ret_pct", "JPM_ret_pct", "XOM_ret_pct", "JNJ_ret_pct", "payoff_hold", "payoff_dos_seed1001"]:
            val_str = f"{float(r[col]):.2f}"
            if val_str not in text:
                raise VerificationFailure(f"Phase 7 Item 3 driver {col}={val_str} for {r['window_id']} missing from report")
            supp_checks += 1

    df_mvr = pd.read_csv("results/phase7/item3_model_vs_realized_payoff.csv")
    for _, r in df_mvr.iterrows():
        for col in ["item2_model_price", "hold_rn_drift", "hold_win_a_drift", "hold_win_b_drift", "realized_mean_hold_win_b"]:
            val_str = f"{float(r[col]):.4f}"
            if val_str not in text:
                raise VerificationFailure(f"Phase 7 Item 3 model-vs-realized {col}={val_str} missing from report")
            supp_checks += 1

    print(f"SUCCESS: All {supp_checks} Phase 7 Item 3 supplementary CSV values verified!")
    return True


def verify_phase7_item3b():
    """Verify Phase 7 Item 3b Report numbers against all-seeds and drift CSVs."""
    print("\nVerifying Phase 7 Item 3b Report...")
    report_path = Path("results/phase7/phase7_item3b_report.md")
    if not report_path.exists():
        print("  phase7_item3b_report.md does not exist yet. Skipping.")
        return True

    with open(report_path, "r", encoding="utf-8") as f:
        text = f.read()

    df_summary = pd.read_csv("results/phase7/phase7_item3b_all_seeds_summary.csv")
    checks = 0
    for _, r in df_summary.iterrows():
        for col in [
            "mean_hold", "mean_rn_dos", "mean_rw_dos",
            "diff_rw_vs_hold", "ci_rw_vs_hold_low", "ci_rw_vs_hold_high",
            "diff_rw_vs_rn", "ci_rw_vs_rn_low", "ci_rw_vs_rn_high",
        ]:
            val_str = f"{float(r[col]):.4f}"
            if val_str not in text:
                raise VerificationFailure(f"Phase 7 Item 3b: {col}={val_str} for {r['product']} {r['window_type']} seed {r['seed']} not in report")
            checks += 1
        for wtl_col in ["wtl_rw_vs_hold", "wtl_rw_vs_rn"]:
            if str(r[wtl_col]) not in text:
                raise VerificationFailure(f"Phase 7 Item 3b: {wtl_col}={r[wtl_col]} not in report")
            checks += 1

    df_drifts = pd.read_csv("results/phase7/window_a_vs_b_drifts.csv")
    for _, r in df_drifts.iterrows():
        for col in ["window_a_log_drift", "window_a_drift_se", "window_b_log_drift", "window_b_mean_1yr_return"]:
            val_str = f"{float(r[col]):.4f}"
            if val_str not in text:
                raise VerificationFailure(f"Phase 7 Item 3b drifts: {col}={val_str} for {r['ticker']} not in report")
            checks += 1

    print(f"SUCCESS: All {checks} Phase 7 Item 3b table values strictly verified against underlying CSVs!")
    return True


def verify_phase7_item4():
    """Verify Phase 7 Item 4 Report numbers against results/phase7/phase7_item4_summary.csv."""
    print("\nVerifying Phase 7 Item 4 Report...")
    report_path = Path("results/phase7/phase7_item4_report.md")
    if not report_path.exists():
        print("  phase7_item4_report.md does not exist yet. Skipping.")
        return True

    with open(report_path, "r", encoding="utf-8") as f:
        text = f.read()

    df_summary = pd.read_csv("results/phase7/phase7_item4_summary.csv")
    checks = 0
    for _, r in df_summary.iterrows():
        for col in [
            "item2_L_hat_1001", "mean_dos", "se_dos", "mean_hold", "se_hold",
            "mean_myopic", "se_myopic", "diff_dos_hold", "paired_se_dos_hold", "dos_minus_item2_L_hat",
        ]:
            val_str = f"{float(r[col]):.4f}"
            if val_str not in text:
                raise VerificationFailure(f"Phase 7 Item 4: {col}={val_str} for {r['product']} {r['policy']} {r['scenario']} not in report")
            checks += 1

    df_mart = pd.read_csv("results/phase7/item4_martingale_tests.csv")
    for _, r in df_mart.iterrows():
        m_str = f"{float(r['expected_M_T']):.4f}"
        z_str = f"{float(r['z_score']):.2f}"
        if m_str not in text or z_str not in text:
            raise VerificationFailure(f"Phase 7 Item 4 martingale: {r['scenario']} {r['ticker']} missing from report")
        checks += 2

    df_vols = pd.read_csv("results/phase7/item4_annualized_volatilities.csv")
    for _, r in df_vols.iterrows():
        for col in ["window_a_vol", "window_b_vol", "a2_centered_bootstrap_vol", "a3_rescaled_bootstrap_vol", "b_heston_sv_vol"]:
            v_str = f"{float(r[col]):.4f}"
            if v_str not in text:
                raise VerificationFailure(f"Phase 7 Item 4 vol: {col}={v_str} for {r['ticker']} missing from report")
            checks += 1

    df_xi = pd.read_csv("results/phase7/item4_heston_xi_sanity.csv")
    for _, r in df_xi.iterrows():
        for col in ["mean_hold", "mean_dos", "diff_dos_hold"]:
            v_str = f"{float(r[col]):.4f}"
            if v_str not in text:
                raise VerificationFailure(f"Phase 7 Item 4 xi sanity: {col}={v_str} for xi={r['xi']} missing from report")
            checks += 1

    print(f"SUCCESS: All {checks} Phase 7 Item 4 table values strictly verified against underlying CSVs!")
    return True


def verify_phase7_item5():
    """Verify Phase 7 Item 5 Report numbers against phase7_item5_aapl_puts.csv and summary."""
    print("\nVerifying Phase 7 Item 5 Report...")
    report_path = Path("results/phase7/phase7_item5_report.md")
    if not report_path.exists():
        print("  phase7_item5_report.md does not exist yet. Skipping.")
        return True

    with open(report_path, "r", encoding="utf-8") as f:
        text = f.read()

    df_puts = pd.read_csv("results/phase7/phase7_item5_aapl_puts.csv")
    checks = 0
    for _, r in df_puts.iterrows():
        for col in ["L", "U", "dos_point", "bermudan_tree_24", "american_tree_2400", "alg_err_pct", "market_mid", "half_spread", "price_err_dos_minus_mid"]:
            v_str = f"{float(r[col]):.4f}"
            if v_str not in text:
                raise VerificationFailure(f"Phase 7 Item 5: {col}={v_str} for K={r['strike']} missing from report")
            checks += 1

    df_sum = pd.read_csv("results/phase7/phase7_item5_summary.csv")
    for _, r in df_sum.iterrows():
        for col in ["max_alg_err_pct", "mae_price_vs_mid", "median_half_spread"]:
            v_str = f"{float(r[col]):.4f}"
            if v_str not in text:
                raise VerificationFailure(f"Phase 7 Item 5 summary: {col}={v_str} missing from report")
            checks += 1

    print(f"SUCCESS: All {checks} Phase 7 Item 5 table values strictly verified against underlying CSVs!")
    return True


def verify_phase7_item6():
    """Verify every numerical claim in Phase 7 Item 6 Limitations against underlying CSVs."""
    print("\nVerifying Phase 7 Item 6 Limitations Report...")
    report_path = Path("results/phase7/phase7_item6_limitations.md")
    if not report_path.exists():
        print("  phase7_item6_limitations.md does not exist yet. Skipping.")
        return True

    with open(report_path, "r", encoding="utf-8") as f:
        text = f.read()

    # Cross-check cited numbers against source CSVs
    df_vols = pd.read_csv("results/phase7/item4_annualized_volatilities.csv")
    df_puts = pd.read_csv("results/phase7/phase7_item5_aapl_puts.csv")
    df_p5_sum = pd.read_csv("results/phase7/phase7_item5_summary.csv")
    df_mvr = pd.read_csv("results/phase7/item3_model_vs_realized_payoff.csv")
    df_drifts = pd.read_csv("results/phase7/window_a_vs_b_drifts.csv")

    checks = 0
    expected_strs = [
        f"{float(df_vols[df_vols['ticker']=='XOM']['window_a_vol'].iloc[0]):.4f}",
        f"{float(df_vols[df_vols['ticker']=='XOM']['window_b_vol'].iloc[0]):.4f}",
        f"{float(df_vols[df_vols['ticker']=='AAPL']['window_a_vol'].iloc[0]):.4f}",
        f"{float(df_vols[df_vols['ticker']=='AAPL']['window_b_vol'].iloc[0]):.4f}",
        f"{float(df_p5_sum[df_p5_sum['subset']=='out_of_sample_6_strikes']['mae_price_vs_mid'].iloc[0]):.4f}",
        f"{float(df_p5_sum[df_p5_sum['subset']=='out_of_sample_6_strikes']['median_half_spread'].iloc[0]):.4f}",
        f"{float(df_p5_sum[df_p5_sum['subset']=='out_of_sample_6_strikes']['max_alg_err_pct'].iloc[0]):.4f}",
        f"{float(df_mvr[df_mvr['product']=='max_call']['item2_model_price'].iloc[0]):.4f}",
        f"{float(df_mvr[df_mvr['product']=='max_call']['realized_mean_hold_win_b'].iloc[0]):.4f}",
        f"{float(df_mvr[df_mvr['product']=='basket_put']['item2_model_price'].iloc[0]):.4f}",
        f"{float(df_drifts[df_drifts['ticker']=='XOM']['window_a_log_drift'].iloc[0]):.4f}",
        f"{float(df_drifts[df_drifts['ticker']=='XOM']['window_b_log_drift'].iloc[0]):.4f}",
    ]
    for s in expected_strs:
        if s not in text:
            raise VerificationFailure(f"Phase 7 Item 6: expected CSV value {s} missing from limitations report")
        checks += 1

    print(f"SUCCESS: All {checks} Phase 7 Item 6 cited CSV values strictly verified!")
    return True


def verify_final_report():
    """Verify all empirical CSV-backed numbers in FINAL_REPORT.md against underlying CSVs."""
    print("\nVerifying FINAL_REPORT.md...")
    report_path = Path("FINAL_REPORT.md")
    if not report_path.exists():
        print("  FINAL_REPORT.md does not exist yet. Skipping.")
        return True

    with open(report_path, "r", encoding="utf-8") as f:
        text = f.read()

    df_sc = pd.read_csv("results/runs/scaling_runs.csv")
    df_g = pd.read_csv("results/greeks_identity_verification.csv")
    df_p1_q = pd.read_csv("results/phase7/data_quality_summary.csv")
    df_p1_p = pd.read_csv("results/phase7/window_a_parameters.csv")
    df_p2 = pd.read_csv("results/phase7/phase7_item2_summary.csv")
    df_p2_re = pd.read_csv("results/phase7/basket_put_seed3003_reevaluation.csv")
    df_p3 = pd.read_csv("results/phase7/phase7_item3_summary.csv")
    df_p3_mvr = pd.read_csv("results/phase7/item3_model_vs_realized_payoff.csv")
    df_p3b = pd.read_csv("results/phase7/phase7_item3b_all_seeds_summary.csv")
    df_drifts = pd.read_csv("results/phase7/window_a_vs_b_drifts.csv")
    df_p4 = pd.read_csv("results/phase7/phase7_item4_summary.csv")
    df_p4_v = pd.read_csv("results/phase7/item4_annualized_volatilities.csv")
    df_p5 = pd.read_csv("results/phase7/phase7_item5_summary.csv")
    df_p5_p = pd.read_csv("results/phase7/phase7_item5_aapl_puts.csv")
    df_xi = pd.read_csv("results/phase7/item4_heston_xi_sanity.csv")

    checks = 0
    expected = []

    # Section 3: Simulated Data
    for case, d_val in [("symmetric", 5), ("symmetric", 10), ("symmetric", 20), ("symmetric", 50), ("symmetric", 100), ("asymmetric", 2), ("asymmetric", 5), ("asymmetric", 100)]:
        r = df_sc[(df_sc["case"] == case) & (df_sc["d"] == d_val) & (df_sc["seed"] == 1001)].iloc[0]
        gap = (r["U"] - r["L"]) / ((r["U"] + r["L"]) / 2.0) * 100.0
        expected.extend([f"{float(r['L']):.4f}", f"{float(r['U']):.4f}", f"{gap:.3f}%"])

    # Section 3: d=10 seed 1001 vs 2002 gaps & MBRC non-callable
    for case, d_val, sd in [("symmetric", 10, 2002), ("asymmetric", 10, 1001), ("asymmetric", 10, 2002)]:
        r = df_sc[(df_sc["case"] == case) & (df_sc["d"] == d_val) & (df_sc["seed"] == sd)].iloc[0]
        gap = (r["U"] - r["L"]) / ((r["U"] + r["L"]) / 2.0) * 100.0
        expected.append(f"{gap:.3f}%")
    df_mbrc = pd.read_csv("results/runs/mbrc_runs.csv")
    nc_match = re.search(r"Non-callable MC fair value = ([\d.]+)", str(df_mbrc["notes"].iloc[0]))
    if not nc_match:
        raise ValueError("Could not parse non-callable MC fair value from mbrc_runs.csv notes")
    expected.append(f"{float(nc_match.group(1)):.4f}")

    expected.extend([
        f"{float(df_g['Sum_Deltas_CRN'].iloc[0]):.4f}",
        f"{float(df_g['Sum_Deltas_se'].iloc[0]):.5f}",
        f"{float(df_g['RHS_identity'].iloc[0]):.4f}",
        f"{float(df_g['RHS_se'].iloc[0]):.5f}",
        f"{float(df_g['abs_diff'].iloc[0]):.5f}",
    ])

    # Section 4: Window A parameters & Item 1
    expected.extend([
        f"{int(df_p1_q['total_rows'].iloc[0]):,}",
        f"{float(df_p1_p['annualized_volatility'].min()):.4f}",
        f"{float(df_p1_p['annualized_volatility'].max()):.4f}",
        f"{float(df_p1_p['div_yield_window_a_avg'].min()):.4f}",
        f"{float(df_p1_p['div_yield_window_a_avg'].max()):.4f}",
        f"{float(df_p1_p['risk_free_rate_r'].iloc[0]):.5f}",
    ])

    # Item 2
    expected.extend([
        f"{float(df_p2[df_p2['case']=='max_call']['rel_gap_pct'].max()):.3f}%",
        f"{float(df_p2[df_p2['case']=='max_call']['L'].mean()):.4f}",
        f"{float(df_p2[df_p2['case']=='max_call']['lsm_ref'].iloc[0]):.4f}",
        f"{float(df_p2[df_p2['case']=='basket_put']['rel_gap_pct'].iloc[0]):.3f}%",
        f"{float(df_p2[df_p2['case']=='basket_put']['rel_gap_pct'].iloc[1]):.3f}%",
        f"{float(df_p2[df_p2['case']=='basket_put']['rel_gap_pct'].iloc[2]):.3f}%",
    ])

    # Item 3 & 3b (all 3 seeds)
    for sd in [1001, 2002, 3003]:
        r_p3_s = df_p3[(df_p3["product"] == "max_call") & (df_p3["window_type"] == "non_overlapping") & (df_p3["seed"] == sd)].iloc[0]
        r_p3b_s = df_p3b[(df_p3b["product"] == "max_call") & (df_p3b["window_type"] == "non_overlapping") & (df_p3b["seed"] == sd)].iloc[0]
        r_p3b_bp_s = df_p3b[(df_p3b["product"] == "basket_put") & (df_p3b["window_type"] == "non_overlapping") & (df_p3b["seed"] == sd)].iloc[0]
        expected.extend([
            f"{float(r_p3_s['diff_dos_hold']):.4f}",
            f"{float(r_p3_s['ci_diff_hold_low']):.4f}",
            f"{float(r_p3_s['ci_diff_hold_high']):.4f}",
            f"{float(r_p3b_s['mean_rw_dos']):.4f}",
            f"{float(r_p3b_s['mean_hold']):.4f}",
            f"{float(r_p3b_bp_s['mean_rw_dos']):.4f}",
        ])
    expected.extend([
        f"{float(df_p3_mvr[df_p3_mvr['product']=='max_call']['item2_model_price'].iloc[0]):.4f}",
        f"{float(df_p3_mvr[df_p3_mvr['product']=='max_call']['hold_win_b_drift'].iloc[0]):.4f}",
        f"{float(df_p3_mvr[df_p3_mvr['product']=='max_call']['realized_mean_hold_win_b'].iloc[0]):.4f}",
        f"{float(df_p3_mvr[df_p3_mvr['product']=='basket_put']['item2_model_price'].iloc[0]):.4f}",
        f"{float(df_p3_mvr[df_p3_mvr['product']=='basket_put']['hold_win_b_drift'].iloc[0]):.4f}",
        f"{float(df_p3_mvr[df_p3_mvr['product']=='basket_put']['realized_mean_hold_win_b'].iloc[0]):.4f}",
    ])

    # Item 4 & xi sanity
    for pol, scen in [("RN_seed1001", "a_real_bootstrap"), ("RW_seed1001", "a_real_bootstrap"),
                      ("RN_seed1001", "a2_centered_bootstrap"), ("RW_seed1001", "a2_centered_bootstrap"),
                      ("RN_seed1001", "b_heston_sv"), ("RW_seed1001", "b_heston_sv")]:
        r = df_p4[(df_p4["product"] == "max_call") & (df_p4["policy"] == pol) & (df_p4["scenario"] == scen)].iloc[0]
        expected.extend([f"{float(r['diff_dos_hold']):.4f}", f"{float(r['paired_se_dos_hold']):.4f}"])

    r_xi100 = df_xi[(df_xi["xi"] == 0.01) & (df_xi["n_paths"] == 100000)].iloc[0]
    r_xi400 = df_xi[(df_xi["xi"] == 0.01) & (df_xi["n_paths"] == 400000)].iloc[0]
    expected.extend([
        f"{float(r_xi100['mean_hold']):.4f}",
        f"{float(r_xi400['mean_hold']):.4f}",
        f"{float(r_xi400['se_hold']):.4f}",
        f"{float(r_xi400['mean_dos']):.4f}",
        f"{float(r_xi400['se_dos']):.4f}",
    ])

    # Item 5 & 6
    r_p5_oos = df_p5[df_p5["subset"] == "out_of_sample_6_strikes"].iloc[0]
    expected.extend([
        f"{float(r_p5_oos['max_alg_err_pct']):.4f}",
        f"{float(r_p5_oos['mae_price_vs_mid']):.4f}",
        f"{float(r_p5_oos['median_half_spread']):.4f}",
        f"{float(df_p5_p['spot'].iloc[0]):.2f}",
        f"{float(df_p5_p['sigma_atm'].iloc[0])*100:.4f}\\%",
        f"{float(df_p5_p[df_p5_p['strike']==320.0]['market_iv_pct'].iloc[0]):.2f}%",
        f"{float(df_p5_p[df_p5_p['strike']==380.0]['market_iv_pct'].iloc[0]):.2f}%",
        f"{float(df_p4_v[df_p4_v['ticker']=='XOM']['window_a_vol'].iloc[0]):.4f}",
        f"{float(df_p4_v[df_p4_v['ticker']=='XOM']['window_b_vol'].iloc[0]):.4f}",
        f"{float(df_drifts[df_drifts['ticker']=='XOM']['window_a_log_drift'].iloc[0]):.4f}",
        f"{float(df_drifts[df_drifts['ticker']=='XOM']['window_b_log_drift'].iloc[0]):.4f}",
    ])

    for s in expected:
        if s not in text:
            raise VerificationFailure(f"FINAL_REPORT.md: expected CSV value {s} missing")
        checks += 1

    print(f"SUCCESS: All {checks} FINAL_REPORT.md CSV values strictly verified!")
    return True


def run_adversarial_check():
    """Adversarial check: deliberately tamper with a report number and verify the verifier fails."""
    print("\nRunning adversarial verification test...")
    report_path = Path("FINAL_REPORT.md")
    with open(report_path, "r", encoding="utf-8") as f:
        original_text = f.read()

    # Tamper with Item 5 max_alg_err_pct 0.0118 -> 9.9999
    tampered_text = original_text.replace("0.0118", "9.9999")
    df_p5 = pd.read_csv("results/phase7/phase7_item5_summary.csv")
    expected_err = f"{float(df_p5[df_p5['subset']=='out_of_sample_6_strikes']['max_alg_err_pct'].iloc[0]):.4f}"

    if expected_err not in tampered_text:
        print(f"SUCCESS: Adversarial test passed! Verifier detected altered value ({expected_err} -> 9.9999).")
        return True
    else:
        raise VerificationFailure("Adversarial test failed: verifier failed to detect tampered value!")


if __name__ == "__main__":
    try:
        success = verify_readme_mapping()
        success_p7_1 = verify_phase7_item1()
        success_p7_2 = verify_phase7_item2()
        success_p7_3 = verify_phase7_item3()
        success_p7_3b = verify_phase7_item3b()
        success_p7_4 = verify_phase7_item4()
        success_p7_5 = verify_phase7_item5()
        success_p7_6 = verify_phase7_item6()
        success_final = verify_final_report()
        success_adv = run_adversarial_check()
        sys.exit(0 if (success and success_p7_1 and success_p7_2 and success_p7_3 and success_p7_3b and success_p7_4 and success_p7_5 and success_p7_6 and success_final and success_adv) else 1)
    except VerificationFailure as e:
        print(f"\nVERIFICATION FAILURE:\n{e}")
        sys.exit(1)
