#!/usr/bin/env python3
"""
07_exploratory_diagnostics_and_excel.py
Post-preregistration exploratory diagnostics (clearly tagged as EXPLORATORY in manuscript
to preserve 100% distinction from OSF b3m56 pre-registered primary H1-H5 tests):
  1) E-scaling of Check-Anchored Makarov coverage across trial sizes (E=5-9 vs 10-14 vs >=15),
     yielding a practical minimum-environment design rule for non-parametric certification.
  2) Joint determinants of Condorcet 3-cycle rate: GxE dimensionality (1 - PC1 share) AND
     genetic-to-GxE signal-to-noise ratio (sigma_g / sigma_ge), explaining why univariate PC1
     alone was non-significant in H5.
  3) Crop-by-crop summary table across all 16 crops (53 studies).
  4) Single Source of Truth publication Excel workbook:
     results/Supplementary_Data_S1_MET_WinRate_Audit.xlsx (strict typed cells, zero NaN strings).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_ENV_ROOT = Path(sys.executable).resolve().parent
for _sub in (_ENV_ROOT / "Library" / "bin", _ENV_ROOT / "Library" / "mingw-w64" / "bin", _ENV_ROOT / "DLLs"):
    if _sub.exists():
        os.environ["PATH"] = str(_sub) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(_sub))

import json
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METS_DIR = PROJECT_ROOT / "data" / "processed" / "mets"
DOCS_DIR = PROJECT_ROOT / "docs"
RESULTS_DIR = PROJECT_ROOT / "results"


def compute_snr_for_complete_studies(df_h125: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sub = df_h125[df_h125["has_complete_submatrix_ge5"]].copy()
    for _, r in sub.iterrows():
        sid = str(r["study_id"])
        df = pd.read_csv(METS_DIR / f"{sid}.csv")
        piv = df.pivot_table(index="gen", columns="env", values="yield", aggfunc="mean").dropna(axis=0, how="any")
        mat = piv.to_numpy(dtype=float)
        G, E = mat.shape
        g_m = np.mean(mat, axis=1, keepdims=True)
        e_m = np.mean(mat, axis=0, keepdims=True)
        grand = float(np.mean(mat))
        gxe = mat - g_m - e_m + grand

        ms_g = float(E * np.var(g_m.ravel(), ddof=1)) if G >= 2 else 0.0
        ms_ge = float(np.sum(gxe**2) / max(1, (G - 1) * (E - 1)))
        var_g = max(0.0, (ms_g - ms_ge) / E)
        snr = float(np.sqrt(var_g / ms_ge)) if ms_ge > 1e-12 else np.nan
        # Effective GxE rank (participation ratio of singular values^2)
        gram = gxe @ gxe.T if G <= E else gxe.T @ gxe
        ev = np.maximum(0.0, np.linalg.eigvalsh(gram))
        s = float(np.sum(ev))
        eff_rank = float((s * s) / np.sum(ev**2)) if s > 1e-12 else 1.0
        rows.append({
            "study_id": sid,
            "split_role": r["split_role"],
            "crop": r["crop"],
            "G_complete": int(G),
            "E_complete": int(E),
            "snr_sigma_g_over_ge": snr,
            "gxe_eff_rank": eff_rank,
            "gxe_pc1_var_share": float(r["gxe_pc1_var_share"]),
            "condorcet_triple_frac": float(r["condorcet_triple_frac"]),
            "has_condorcet_cycle": bool(r["has_condorcet_cycle"]),
            "reversal_rate": float(r["reversal_rate"]),
            "mean_best_loses_strictly": bool(r["mean_best_loses_strictly"]),
        })
    return pd.DataFrame(rows)


def write_sheet_from_df(wb: Workbook, title: str, df: pd.DataFrame) -> None:
    ws = wb.create_sheet(title=title)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10)

    cols = list(df.columns)
    for c_idx, col_name in enumerate(cols, start=1):
        cell = ws.cell(row=1, column=c_idx, value=str(col_name))
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for r_idx, (_, row) in enumerate(df.iterrows(), start=2):
        for c_idx, col_name in enumerate(cols, start=1):
            val = row[col_name]
            if pd.isna(val):
                out_val = None
            elif isinstance(val, (bool, np.bool_)):
                out_val = bool(val)
            elif isinstance(val, (int, np.integer)):
                out_val = int(val)
            elif isinstance(val, (float, np.floating)):
                out_val = float(val)
            else:
                out_val = str(val)
            cell = ws.cell(row=r_idx, column=c_idx, value=out_val)
            cell.font = body_font

    ws.freeze_panes = "A2"
    for c_idx, col_name in enumerate(cols, start=1):
        max_len = max([len(str(col_name))] + [len(str(v)) for v in df[col_name].dropna().head(50)])
        ws.column_dimensions[get_column_letter(c_idx)].width = min(max(10, max_len + 3), 38)


def main() -> None:
    df_h125 = pd.read_csv(RESULTS_DIR / "ssot_study_level_h1_h2_h5.csv")
    df_h3 = pd.read_csv(RESULTS_DIR / "ssot_masking_h3_balanced.csv")
    df_h4 = pd.read_csv(RESULTS_DIR / "ssot_unbalanced_h4.csv")
    df_rep = pd.read_csv(RESULTS_DIR / "ssot_replicate_sensitivity.csv")
    df_not = pd.read_csv(RESULTS_DIR / "ssot_notable_reversals.csv")
    df_cat = pd.read_csv(DOCS_DIR / "MASTER_MET_CATALOG.csv")
    df_exc = pd.read_csv(DOCS_DIR / "EXCLUDED_STUDIES_LOG.csv")

    # 1) Exploratory E-scaling of H3 coverage on held-out balanced studies (N=28)
    ext_h3 = df_h3[df_h3["split_role"] == "HELD_OUT_EXTERNAL"].copy()
    ext_h3["E_bin"] = pd.cut(ext_h3["E"], bins=[0, 9, 14, 1000], labels=["E=5-9 (n_half=2-4)", "E=10-14 (n_half=5-7)", "E>=15 (n_half>=7)"])
    e_scaling = (
        ext_h3.groupby("E_bin", observed=False)
        .agg(
            n_studies=("study_id", "size"),
            mean_cov_raw=("cov_raw", "mean"),
            mean_cov_check=("cov_check", "mean"),
            median_cov_check=("cov_check", "median"),
            mean_width_raw=("mean_raw_width", "mean"),
            mean_width_check=("mean_check_width", "mean"),
            mean_chk_acc=("chk_certified_acc", "mean"),
            mean_lmm_acc=("lmm_acc", "mean"),
        )
        .reset_index()
    )
    rho_e_cov, p_e_cov = stats.spearmanr(ext_h3["E"], ext_h3["cov_check"])

    # 2) Exploratory SNR + GxE effective rank analysis for H5 (40 complete held-out studies)
    df_snr = compute_snr_for_complete_studies(df_h125)
    df_snr.to_csv(RESULTS_DIR / "ssot_exploratory_snr_and_rank.csv", index=False, float_format="%.6f")
    ext_snr = df_snr[df_snr["split_role"] == "HELD_OUT_EXTERNAL"].copy()

    rho_snr_cyc, p_snr_cyc = stats.spearmanr(ext_snr["snr_sigma_g_over_ge"], ext_snr["condorcet_triple_frac"])
    rho_snr_rev, p_snr_rev = stats.spearmanr(ext_snr["snr_sigma_g_over_ge"], ext_snr["reversal_rate"])
    rho_rk_cyc, p_rk_cyc = stats.spearmanr(ext_snr["gxe_eff_rank"], ext_snr["condorcet_triple_frac"])
    # Mann-Whitney U on SNR between studies WITH vs WITHOUT Condorcet cycles
    cyc_yes = ext_snr.loc[ext_snr["has_condorcet_cycle"], "snr_sigma_g_over_ge"].dropna()
    cyc_no = ext_snr.loc[~ext_snr["has_condorcet_cycle"], "snr_sigma_g_over_ge"].dropna()
    mw_snr_cyc = stats.mannwhitneyu(cyc_yes, cyc_no, alternative="less")
    # Also Mann-Whitney on G_complete and E_complete
    g_yes = ext_snr.loc[ext_snr["has_condorcet_cycle"], "G_complete"]
    g_no = ext_snr.loc[~ext_snr["has_condorcet_cycle"], "G_complete"]
    mw_g_cyc = stats.mannwhitneyu(g_yes, g_no, alternative="greater")

    # 3) Crop-level summary across all 53 studies
    crop_sum = (
        df_h125.groupby("crop")
        .agg(
            n_studies=("study_id", "size"),
            n_held_out=("split_role", lambda s: int((s == "HELD_OUT_EXTERNAL").sum())),
            total_obs=("n_obs", "sum"),
            total_pairs=("n_distinct_mean_pairs", "sum"),
            total_reversals=("n_reversals", "sum"),
            studies_with_reversals=("n_reversals", lambda s: int((s > 0).sum())),
            median_rev_rate=("reversal_rate", "median"),
            studies_mean1_loses=("mean_best_loses_strictly", lambda s: int(s.fillna(False).astype(bool).sum())),
            studies_with_cycles=("has_condorcet_cycle", lambda s: int(s.fillna(False).astype(bool).sum())),
        )
        .reset_index()
        .sort_values("n_studies", ascending=False)
    )
    crop_sum.to_csv(RESULTS_DIR / "ssot_crop_summary.csv", index=False, float_format="%.6f")

    diag = {
        "e_scaling_held_out_h3": {
            "spearman_E_vs_cov_check_rho": float(rho_e_cov),
            "spearman_E_vs_cov_check_p": float(p_e_cov),
            "bins": json.loads(e_scaling.to_json(orient="records")),
        },
        "h5_exploratory_snr_and_rank_held_out": {
            "n_complete_held_out": int(len(ext_snr)),
            "spearman_snr_vs_cycle_frac_rho": float(rho_snr_cyc),
            "spearman_snr_vs_cycle_frac_p": float(p_snr_cyc),
            "spearman_snr_vs_reversal_rate_rho": float(rho_snr_rev),
            "spearman_snr_vs_reversal_rate_p": float(p_snr_rev),
            "spearman_eff_rank_vs_cycle_frac_rho": float(rho_rk_cyc),
            "spearman_eff_rank_vs_cycle_frac_p": float(p_rk_cyc),
            "median_snr_with_cycles": float(cyc_yes.median()),
            "median_snr_without_cycles": float(cyc_no.median()),
            "mannwhitney_snr_less_p": float(mw_snr_cyc.pvalue),
            "median_G_with_cycles": float(g_yes.median()),
            "median_G_without_cycles": float(g_no.median()),
            "mannwhitney_G_greater_p": float(mw_g_cyc.pvalue),
        },
    }
    (RESULTS_DIR / "ssot_exploratory_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print("=== EXPLORATORY DIAGNOSTICS ===")
    print(json.dumps(diag, indent=2))

    # 4) Build strict-typed Publication Supplementary Excel Workbook
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "README"
    readme_rows = [
        ["Supplementary Data S1: Multi-Environment Crop Trial Win-Rate Reversal, Condorcet Intransitivity, and Check-Anchored Makarov Bounds"],
        ["OSF Pre-Registration", "https://osf.io/b3m56 (Registered 2026-11-26; Protocol LF SHA-256: ebcc28827fba436c9863a4889af0f96db71218add8fc33f3e5e6cef1a48119b7)"],
        ["Corpus Scope", "53 archived crop METs (3 Pilot + 50 Registered Held-Out; 15 named crop categories plus 1 unspecified cereal; 105,459 observations; 307,243 distinct-mean pairs)"],
        ["Sheet", "Description"],
        ["Catalog_53_METs", "Full structural inventory, licenses, repositories, DOIs, and SHA-256 hashes of all 53 standardized METs"],
        ["Excluded_5_Studies", "Pre-analysis transparent exclusion log (simulated, genotype-centered, duplicate, yield-components-only)"],
        ["H1_H2_H5_Study_Results", "Per-study Theorem 1 (Cantelli, reversals, Gaussian overstatement), Theorem 3 (Condorcet 3-cycles, Rank-1 FW acyclicity)"],
        ["H3_Masking_Balanced", "Per-study 50/50 disjoint masking validation on balanced METs (Check-Anchored Makarov vs Raw Makarov vs Two-Way Gaussian LMM/BLUP)"],
        ["H4_Unbalanced_Hybrid", "Per-study Hybrid Check-Anchored Makarov vs Manski Level-0 bounds on natively unbalanced METs"],
        ["Replicate_Sensitivity", "Per-study split-replicate half-sample concordance across studies with explicit field replicates (r >= 2)"],
        ["Notable_Reversals", "Worst pairwise reversal and Mean #1 head-to-head outcomes for each study exhibiting reversals"],
        ["Exploratory_SNR_Rank", "Post-registration exploratory genetic-to-interaction ratio and effective GxE rank diagnostics"],
        ["Crop_Summary", "Aggregated summary across all 15 named crop categories plus 1 unspecified cereal"],
        ["PostReg_Null_Bootstrap", "Post-registration Empirical-Bayes variance-shrunk RCBD plot-error null bootstrap (16 core trials + 2 split immer sensitivity trials)"],
        ["PostReg_H3_Matched_and_DKW", "Post-registration matched-denominator, matched-quota (exact code/06 LMM parity), Brier, tied-truth, and DKW-Massart H3 audit (28 trials)"],
        ["PostReg_H3_Prospective_Env", "Post-registration random environment 50/50 hold-out audit on exact matched non-tied pairs (12 balanced trials with E >= 10)"],
        ["PostReg_Partial_Overlap", "Post-registration partial-overlap MCAR vs additive-, reciprocal-GxE-, and asymmetric-GxE-selective stress test across 1/3/all checks (26 trials)"],
        ["PostReg_H4_Bidir_Parity", "Post-registration per-study H4 unbalanced network audit applying identical symmetric bidirectional strict-majority rules to Hybrid and Manski (16 trials)"],
        ["PostReg_Joint_Block_Splits", "Post-registration joint physical-block split-replicate audit (win-rate r, directional, full reversal, & same-triangle replication; 20 trials)"],
        ["PostReg_Corpus_Sensitivity", "Post-registration cohort sensitivity comparing OSF-registered 50 trials vs source-deduplicated crop-split (49) and excl. GreenSelect cuts (48)"],
    ]
    for r_i, row in enumerate(readme_rows, start=1):
        for c_i, val in enumerate(row, start=1):
            cell = ws0.cell(row=r_i, column=c_i, value=val)
            cell.font = Font(name="Calibri", size=11 if r_i == 1 else 10, bold=(r_i in (1, 4)))
    ws0.column_dimensions["A"].width = 28
    ws0.column_dimensions["B"].width = 122

    write_sheet_from_df(wb, "Catalog_53_METs", df_cat)
    write_sheet_from_df(wb, "Excluded_5_Studies", df_exc)
    write_sheet_from_df(wb, "H1_H2_H5_Study_Results", df_h125)
    write_sheet_from_df(wb, "H3_Masking_Balanced", df_h3)
    write_sheet_from_df(wb, "H4_Unbalanced_Hybrid", df_h4)
    write_sheet_from_df(wb, "Replicate_Sensitivity", df_rep)
    write_sheet_from_df(wb, "Notable_Reversals", df_not)
    write_sheet_from_df(wb, "Exploratory_SNR_Rank", df_snr)
    write_sheet_from_df(wb, "Crop_Summary", crop_sum)

    # Append post-registration sensitivity audit sheets when available
    postreg_sheets = [
        ("PostReg_Null_Bootstrap", RESULTS_DIR / "r1_null_bootstrap_replicated.csv"),
        ("PostReg_H3_Matched_and_DKW", RESULTS_DIR / "r1_h3_fair_matched_and_dkw.csv"),
        ("PostReg_H3_Prospective_Env", RESULTS_DIR / "r1_h3_prospective_env_holdout.csv"),
        ("PostReg_Partial_Overlap", RESULTS_DIR / "r1_partial_overlap_stress_test.csv"),
        ("PostReg_H4_Bidir_Parity", RESULTS_DIR / "r1_h4_unbalanced_bidir_by_study.csv"),
        ("PostReg_Joint_Block_Splits", RESULTS_DIR / "r1_joint_block_split_replicate.csv"),
        ("PostReg_Corpus_Sensitivity", RESULTS_DIR / "r1_corpus_dedup_comparison.csv"),
    ]
    for sh_name, csv_p in postreg_sheets:
        if csv_p.exists():
            write_sheet_from_df(wb, sh_name, pd.read_csv(csv_p))

    xlsx_path = RESULTS_DIR / "Supplementary_Data_S1_MET_WinRate_Audit.xlsx"
    wb.save(xlsx_path)
    print(f"\nSaved Excel workbook: {xlsx_path} ({xlsx_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
