"""Generate results/FINAL_REPORT_unverified_tokens.csv auditing non-verified numeric tokens in FINAL_REPORT.md."""
import re
from pathlib import Path
import pandas as pd


def main():
    text = Path("FINAL_REPORT.md").read_text(encoding="utf-8")

    df_sc = pd.read_csv("results/runs/scaling_runs.csv")
    df_g = pd.read_csv("results/greeks_identity_verification.csv")
    df_p1_q = pd.read_csv("results/phase7/data_quality_summary.csv")
    df_p1_p = pd.read_csv("results/phase7/window_a_parameters.csv")
    df_p2 = pd.read_csv("results/phase7/phase7_item2_summary.csv")
    df_p3 = pd.read_csv("results/phase7/phase7_item3_summary.csv")
    df_p3_mvr = pd.read_csv("results/phase7/item3_model_vs_realized_payoff.csv")
    df_p3b = pd.read_csv("results/phase7/phase7_item3b_all_seeds_summary.csv")
    df_drifts = pd.read_csv("results/phase7/window_a_vs_b_drifts.csv")
    df_p4 = pd.read_csv("results/phase7/phase7_item4_summary.csv")
    df_p4_v = pd.read_csv("results/phase7/item4_annualized_volatilities.csv")
    df_p5 = pd.read_csv("results/phase7/phase7_item5_summary.csv")
    df_p5_p = pd.read_csv("results/phase7/phase7_item5_aapl_puts.csv")
    df_xi = pd.read_csv("results/phase7/item4_heston_xi_sanity.csv")

    verified_set = set()
    for case, d_val in [("symmetric", 5), ("symmetric", 10), ("symmetric", 20), ("symmetric", 50), ("symmetric", 100), ("asymmetric", 2), ("asymmetric", 5), ("asymmetric", 100)]:
        r = df_sc[(df_sc["case"] == case) & (df_sc["d"] == d_val) & (df_sc["seed"] == 1001)].iloc[0]
        gap = (r["U"] - r["L"]) / ((r["U"] + r["L"]) / 2.0) * 100.0
        verified_set.update([f"{float(r['L']):.4f}", f"{float(r['U']):.4f}", f"{gap:.3f}%"])

    for case, d_val, sd in [("symmetric", 10, 2002), ("asymmetric", 10, 1001), ("asymmetric", 10, 2002)]:
        r = df_sc[(df_sc["case"] == case) & (df_sc["d"] == d_val) & (df_sc["seed"] == sd)].iloc[0]
        gap = (r["U"] - r["L"]) / ((r["U"] + r["L"]) / 2.0) * 100.0
        verified_set.add(f"{gap:.3f}%")

    df_mbrc = pd.read_csv("results/runs/mbrc_runs.csv")
    nc_match = re.search(r"Non-callable MC fair value = ([\d.]+)", str(df_mbrc["notes"].iloc[0]))
    if nc_match:
        verified_set.add(f"{float(nc_match.group(1)):.4f}")

    verified_set.update([
        f"{float(df_g['Sum_Deltas_CRN'].iloc[0]):.4f}", f"{float(df_g['Sum_Deltas_se'].iloc[0]):.5f}",
        f"{float(df_g['RHS_identity'].iloc[0]):.4f}", f"{float(df_g['RHS_se'].iloc[0]):.5f}", f"{float(df_g['abs_diff'].iloc[0]):.5f}",
        f"{int(df_p1_q['total_rows'].iloc[0]):,}", f"{float(df_p1_p['annualized_volatility'].min()):.4f}", f"{float(df_p1_p['annualized_volatility'].max()):.4f}",
        f"{float(df_p1_p['div_yield_window_a_avg'].min()):.4f}", f"{float(df_p1_p['div_yield_window_a_avg'].max()):.4f}", f"{float(df_p1_p['risk_free_rate_r'].iloc[0]):.5f}",
        f"{float(df_p2[df_p2['case']=='max_call']['rel_gap_pct'].max()):.3f}%", f"{float(df_p2[df_p2['case']=='max_call']['L'].mean()):.4f}",
        f"{float(df_p2[df_p2['case']=='max_call']['lsm_ref'].iloc[0]):.4f}",
        f"{float(df_p2[df_p2['case']=='basket_put']['rel_gap_pct'].iloc[0]):.3f}%", f"{float(df_p2[df_p2['case']=='basket_put']['rel_gap_pct'].iloc[1]):.3f}%",
        f"{float(df_p2[df_p2['case']=='basket_put']['rel_gap_pct'].iloc[2]):.3f}%",
    ])

    for sd in [1001, 2002, 3003]:
        r_p3_mc = df_p3[(df_p3["product"] == "max_call") & (df_p3["window_type"] == "non_overlapping") & (df_p3["seed"] == sd)].iloc[0]
        r_p3b_mc = df_p3b[(df_p3b["product"] == "max_call") & (df_p3b["window_type"] == "non_overlapping") & (df_p3b["seed"] == sd)].iloc[0]
        r_p3b_bp = df_p3b[(df_p3b["product"] == "basket_put") & (df_p3b["window_type"] == "non_overlapping") & (df_p3b["seed"] == sd)].iloc[0]
        verified_set.update([
            f"{float(r_p3_mc['diff_dos_hold']):.4f}", f"{float(r_p3_mc['ci_diff_hold_low']):.4f}", f"{float(r_p3_mc['ci_diff_hold_high']):.4f}",
            f"{float(r_p3b_mc['mean_rw_dos']):.4f}", f"{float(r_p3b_mc['mean_hold']):.4f}", f"{float(r_p3b_bp['mean_rw_dos']):.4f}",
        ])
    verified_set.update([
        f"{float(df_p3_mvr[df_p3_mvr['product']=='max_call']['item2_model_price'].iloc[0]):.4f}",
        f"{float(df_p3_mvr[df_p3_mvr['product']=='max_call']['hold_win_b_drift'].iloc[0]):.4f}",
        f"{float(df_p3_mvr[df_p3_mvr['product']=='max_call']['realized_mean_hold_win_b'].iloc[0]):.4f}",
        f"{float(df_p3_mvr[df_p3_mvr['product']=='basket_put']['item2_model_price'].iloc[0]):.4f}",
        f"{float(df_p3_mvr[df_p3_mvr['product']=='basket_put']['hold_win_b_drift'].iloc[0]):.4f}",
        f"{float(df_p3_mvr[df_p3_mvr['product']=='basket_put']['realized_mean_hold_win_b'].iloc[0]):.4f}",
    ])

    for pol, scen in [("RN_seed1001", "a_real_bootstrap"), ("RW_seed1001", "a_real_bootstrap"), ("RN_seed1001", "a2_centered_bootstrap"), ("RW_seed1001", "a2_centered_bootstrap"), ("RN_seed1001", "b_heston_sv"), ("RW_seed1001", "b_heston_sv")]:
        r = df_p4[(df_p4["product"] == "max_call") & (df_p4["policy"] == pol) & (df_p4["scenario"] == scen)].iloc[0]
        verified_set.update([f"{float(r['diff_dos_hold']):.4f}", f"{float(r['paired_se_dos_hold']):.4f}"])

    r_xi100 = df_xi[(df_xi["xi"] == 0.01) & (df_xi["n_paths"] == 100000)].iloc[0]
    r_xi400 = df_xi[(df_xi["xi"] == 0.01) & (df_xi["n_paths"] == 400000)].iloc[0]
    verified_set.update([f"{float(r_xi100['mean_hold']):.4f}", f"{float(r_xi400['mean_hold']):.4f}", f"{float(r_xi400['se_hold']):.4f}", f"{float(r_xi400['mean_dos']):.4f}", f"{float(r_xi400['se_dos']):.4f}"])

    r_p5_oos = df_p5[df_p5["subset"] == "out_of_sample_6_strikes"].iloc[0]
    verified_set.update([
        f"{float(r_p5_oos['max_alg_err_pct']):.4f}", f"{float(r_p5_oos['mae_price_vs_mid']):.4f}", f"{float(r_p5_oos['median_half_spread']):.4f}",
        f"{float(df_p5_p['spot'].iloc[0]):.2f}", f"{float(df_p5_p['sigma_atm'].iloc[0])*100:.4f}%",
        f"{float(df_p5_p[df_p5_p['strike']==320.0]['market_iv_pct'].iloc[0]):.2f}%", f"{float(df_p5_p[df_p5_p['strike']==380.0]['market_iv_pct'].iloc[0]):.2f}%",
        f"{float(df_p4_v[df_p4_v['ticker']=='XOM']['window_a_vol'].iloc[0]):.4f}", f"{float(df_p4_v[df_p4_v['ticker']=='XOM']['window_b_vol'].iloc[0]):.4f}",
        f"{float(df_drifts[df_drifts['ticker']=='XOM']['window_a_log_drift'].iloc[0]):.4f}", f"{float(df_drifts[df_drifts['ticker']=='XOM']['window_b_log_drift'].iloc[0]):.4f}",
    ])

    derived_map = {
        "0.28": ("results/greeks_identity_verification.csv", "abs_diff / Sum_Deltas_se = 0.00199 / 0.00716"),
        "0.9%": ("results/phase7/item4_heston_xi_sanity.csv; item3_model_vs_realized_payoff.csv", "(19.3977 - 19.5719) / 19.5719"),
        "2.9": ("results/phase7/item4_heston_xi_sanity.csv; item3_model_vs_realized_payoff.csv", "abs(19.3977 - 19.5719) / 0.0600"),
        "0.075%": ("results/phase7/phase7_item5_aapl_puts.csv", "(american_tree_2400 - bermudan_tree_24) / american_tree_2400 * 100 at K=380"),
        "0.116%": ("results/phase7/phase7_item5_aapl_puts.csv", "(american_tree_2400 - bermudan_tree_24) / american_tree_2400 * 100 at K=320"),
        "0.08%": ("results/phase7/phase7_item5_aapl_puts.csv", "rounded lower bound of discretization gap range"),
        "0.12%": ("results/phase7/phase7_item5_aapl_puts.csv", "rounded upper bound of discretization gap range"),
        "19.3563": ("results/phase7/phase7_item2_summary.csv", "lsm_ref - 2 * lsm_se = 19.3889 - 2 * 0.0163"),
        "19.6620": ("dos/benchmarks/lsm.py (CUDA float64 OLS)", "Stronger LSM degree 3 + max + payoff on Window A params"),
        "0.104%": ("results/phase7/phase7_item2_summary.csv", "std(L) / mean(L) across max_call seeds 1001, 2002, 3003"),
        "0.0204": ("results/phase7/phase7_item2_summary.csv", "std(L) across max_call seeds 1001, 2002, 3003"),
        "0.123%": ("results/phase7/phase7_item2_summary.csv", "std(L) / mean(L) across basket_put seeds 1001, 2002, 3003"),
        "0.0083": ("results/phase7/phase7_item2_summary.csv", "std(L) across basket_put seeds 1001, 2002, 3003"),
        "0.2362": ("results/phase7/window_a_correlation_matrix.csv", "min off-diagonal Ledoit-Wolf correlation"),
        "0.4849": ("results/phase7/window_a_correlation_matrix.csv", "max off-diagonal Ledoit-Wolf correlation"),
        "1,985": ("results/phase7/phase7_item3_summary.csv", "total Window B trading days"),
        "7": ("results/phase7/phase7_item3_summary.csv", "floor(1985 / 252) non-overlapping 1-yr windows"),
        "83": ("results/phase7/phase7_item3_summary.csv", "number of 21-day rolling starts in Window B"),
        "+1.2829": ("results/phase7/phase7_item4_summary.csv", "diff_dos_hold for basket_put RW_seed1001 scenario (a)"),
        "-1.5623": ("results/phase7/phase7_item4_summary.csv", "diff_dos_hold for basket_put RW_seed1001 scenario (a2)"),
        "-1.3629": ("results/phase7/phase7_item4_summary.csv", "diff_dos_hold for basket_put RW_seed1001 scenario (b)"),
        "0.006%": ("results/phase7/phase7_item2_summary.csv", "min rel_gap_pct for max_call"),
        "0.229%": ("results/phase7/phase7_item2_summary.csv", "max rel_gap_pct for max_call"),
        "0.0562": ("results/phase7/window_a_vs_b_drifts.csv", "min window_a_drift_se (JNJ)"),
        "0.0966": ("results/phase7/window_a_vs_b_drifts.csv", "max window_a_drift_se (AAPL)"),
        "4.153%": ("results/phase7/phase7_item5_aapl_puts.csv", "r_irx * 100"),
    }

    rows = []
    for ln_no, line in enumerate(text.splitlines(), 1):
        clean = re.sub(r"\(file://[^)]+\)", "", line)
        clean = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "", clean)
        clean = re.sub(r"\b[0-9a-f]{7,40}\b", "", clean)
        clean = re.sub(r"\bv\d+\.\d+(-[a-zA-Z0-9]+)?\b", "", clean)
        for m in re.finditer(r"(?<![A-Za-z_])[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?", clean):
            tok = m.group(0)
            if tok in verified_set or (tok + "%") in verified_set or tok.rstrip("%") in verified_set:
                continue
            cat = "constant"
            src_csv = ""
            formula = ""
            if tok in ("0.5%", "0.10%", "4", "0", "0.0000") and (
                "Criterion" in line or "SE" in line or "excludes" in line or "Gap" in line or "Hold" in line or "CI" in line
            ):
                cat = "threshold"
            elif tok in derived_map:
                cat = "derived"
                src_csv, formula = derived_map[tok]
            rows.append({
                "line": ln_no,
                "token": tok,
                "category": cat,
                "source_csv": src_csv,
                "formula": formula,
                "context": line.strip()[:80],
            })

    df_out = pd.DataFrame(rows)
    df_out.to_csv("results/FINAL_REPORT_unverified_tokens.csv", index=False)
    print(f"Wrote results/FINAL_REPORT_unverified_tokens.csv ({len(df_out)} rows)")
    print(df_out["category"].value_counts().to_string())


if __name__ == "__main__":
    main()
