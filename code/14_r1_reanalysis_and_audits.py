#!/usr/bin/env python3
"""
14_r1_reanalysis_and_audits.py
Comprehensive Post-Registration Sensitivity & Methodological Audit Suite:
  - Module 1: Exact mathematical constants (Cantelli max gap 54.09 pp at z=0.2131),
              unit-tested partial-overlap & tie-rule counterexamples, exact US corn table.
  - Module 2: Corpus provenance & sensitivity (fisher.barley overlap, immer.mets loc x year
              crop split into barley 5x8 & wheat 5x9, 1-to-1 USDA accession check for
              immer.barley vs minnesota.barley.yield, GreenSelect repeated harvests 23/39
              sensitivity, fixed-G=6 subsampling).
  - Module 3: Empirical-Bayes variance-SHRUNK RCBD plot-error null bootstrap (Null 0: zero
              GxE with shrunk genotype means; Null 1: Rank-1 FW with shrunk intercepts & slopes)
              + exact Poisson-Binomial P-values for trial counts (Mean #1 losses & cyclic trials)
              + Wilcoxon & sign-test two-sided P-values (16 core trials + 18 with immer split).
  - Module 4: Exact code/06 verbatim LMM comparator parity (44,625 total, 2,636 ties, 41,989
              decisive, 22,009 old vs 22,008 bidirectional calls; same-calls 96.3% vs 96.3%;
              matched-quota 6W/4T/18L -0.70 pp P=0.0227; 26-trial Fisher/Theobald exclusion
              sensitivity; DKW collapse; matched-pair random environment hold-out).
  - Module 5: Partial-overlap stress test including true GxE-correlated selective allocation
              (non-additive GxE targeting) + H4 pooled & trial-mean bidirectional call rates
              across all 16 natively unbalanced networks (13,132 pairs).
  - Module 6: Joint physical-block split-replicate audit (20 trials, full reversal & same-
              triangle replication + exact Argentina peanut enumeration).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_env_root = Path(sys.executable).resolve().parent
for _sub in (r"Library\bin", r"Library\mingw-w64\bin", "DLLs"):
    _d = _env_root / _sub
    if _d.exists():
        os.environ["PATH"] = str(_d) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(_d))

import hashlib
import itertools
import json
from collections import Counter

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import binomtest, norm, pearsonr, wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_AGRIDAT = PROJECT_ROOT / "data" / "raw" / "agridat" / "data"
PROC_DIR = PROJECT_ROOT / "data" / "processed" / "mets"
RESULTS_DIR = PROJECT_ROOT / "results"
DOCS_DIR = PROJECT_ROOT / "docs"


# =============================================================================
# SHARED MATHEMATICAL PRIMITIVES (EXACT + CODE/06 VERBATIM PARITY)
# =============================================================================

def makarov_bounds_strict(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Exact O(n log n) Makarov sharp bounds [L, U] on strict P(X > Y)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return 0.0, 1.0
    xs = np.sort(x)
    ys = np.sort(y)
    grid = np.unique(np.concatenate([xs, ys]))
    Fx_r = np.searchsorted(xs, grid, side="right") / nx
    Fy_r = np.searchsorted(ys, grid, side="right") / ny
    Fy_l = np.searchsorted(ys, grid, side="left") / ny
    L = float(max(0.0, np.max(Fy_r - Fx_r)))
    U = float(1.0 - max(0.0, np.max(Fx_r - Fy_l)))
    return float(np.clip(L, 0.0, 1.0)), float(np.clip(U, 0.0, 1.0))


def makarov_bidirectional_call(x: np.ndarray, y: np.ndarray, eps: float = 0.0) -> tuple[int, float, float, float]:
    """Tie-consistent symmetric directional rule: call +1 iff L(X>Y)-eps>0.5; -1 iff L(Y>X)-eps>0.5."""
    L_ab, U_ab = makarov_bounds_strict(x, y)
    L_ba, _ = makarov_bounds_strict(y, x)
    if L_ab - eps > 0.5:
        return 1, L_ab, U_ab, L_ba
    if L_ba - eps > 0.5:
        return -1, L_ab, U_ab, L_ba
    return 0, L_ab, U_ab, L_ba


def dkw_epsilon(n_a: int, n_b: int, alpha: float = 0.05) -> float:
    ea = float(np.sqrt(np.log(4.0 / alpha) / (2.0 * max(1, n_a))))
    eb = float(np.sqrt(np.log(4.0 / alpha) / (2.0 * max(1, n_b))))
    return ea + eb


def fit_two_way_lmm_gaussian_winrate_code06(mat_masked: np.ndarray, i: int, j: int, e_a: np.ndarray, e_b: np.ndarray) -> float:
    """EXACT verbatim copy of code/06_external_validation_50_mets.py::fit_two_way_lmm_gaussian_winrate."""
    G, _ = mat_masked.shape
    others = [k for k in range(G) if k != i and k != j]
    e_all = np.concatenate([e_a, e_b])
    C_block = mat_masked[np.ix_(others, e_all)]
    n_c, n_e = C_block.shape

    env_eff = np.mean(C_block, axis=0) - np.mean(C_block)
    env_a = env_eff[: len(e_a)]
    env_b = env_eff[len(e_a) :]

    xa_adj = mat_masked[i, e_a] - env_a
    yb_adj = mat_masked[j, e_b] - env_b
    g_i = float(np.mean(xa_adj))
    g_j = float(np.mean(yb_adj))

    c_gen = np.mean(C_block, axis=1, keepdims=True)
    c_env = np.mean(C_block, axis=0, keepdims=True)
    c_res = C_block - c_gen - c_env + np.mean(C_block)
    ss_c = float(np.sum(c_res ** 2))
    df_c = max(0, (n_c - 1) * (n_e - 1))

    ss_i = float(np.sum((xa_adj - g_i) ** 2))
    df_i = max(0, len(e_a) - 1)
    ss_j = float(np.sum((yb_adj - g_j) ** 2))
    df_j = max(0, len(e_b) - 1)

    tot_df = df_c + df_i + df_j
    sigma_ge2 = (ss_c + ss_i + ss_j) / tot_df if tot_df > 0 else 1e-12

    ms_g = float(n_e * np.var(c_gen.ravel(), ddof=1)) if n_c >= 2 else 0.0
    sigma_g2 = max(0.0, (ms_g - sigma_ge2) / n_e) if n_e > 0 else 0.0
    if sigma_g2 > 1e-12:
        shrink = sigma_g2 / (sigma_g2 + sigma_ge2 / len(e_a))
    else:
        shrink = 1.0

    blup_diff = shrink * (g_i - g_j)
    denom = float(np.sqrt(2.0 * max(sigma_ge2, 1e-12)))
    return float(norm.cdf(blup_diff / denom))


def poisson_binomial_pmf(probs: np.ndarray) -> np.ndarray:
    """Exact Poisson-Binomial probability mass function via DP convolution."""
    pmf = np.array([1.0], dtype=float)
    for p in probs:
        p = float(np.clip(p, 0.0, 1.0))
        nxt = np.zeros(len(pmf) + 1, dtype=float)
        nxt[:-1] += pmf * (1.0 - p)
        nxt[1:] += pmf * p
        pmf = nxt
    return pmf


def poisson_binomial_pvalues(obs_k: int, probs: np.ndarray) -> dict:
    """Returns exact upper-tail P(X >= k) and exact two-sided (sum of pmf <= pmf[k]) P-value."""
    pmf = poisson_binomial_pmf(probs)
    p_ge = float(np.sum(pmf[obs_k:]))
    p_le = float(np.sum(pmf[: obs_k + 1]))
    pk = float(pmf[obs_k])
    p_two = float(np.sum(pmf[pmf <= pk + 1e-12]))
    return {
        "obs_k": int(obs_k),
        "expected": round(float(np.sum(probs)), 3),
        "p_upper": round(p_ge, 6),
        "p_two_sided": round(min(1.0, p_two), 6),
    }


def matrix_metrics(M: np.ndarray) -> dict:
    G, E = M.shape
    means = M.mean(axis=1)
    top_idx = int(np.argmax(means))
    n_pairs, n_rev = 0, 0
    A_adj = np.zeros((G, G), dtype=int)
    top_min_w = 1.0
    for i in range(G):
        for j in range(i + 1, G):
            d = M[i] - M[j]
            mu_d = float(np.mean(d))
            w_ij = float(np.mean(d > 1e-12) + 0.5 * np.mean(np.abs(d) <= 1e-12))
            w_ji = 1.0 - w_ij
            if w_ij > 0.5 + 1e-12:
                A_adj[i, j] = 1
            elif w_ji > 0.5 + 1e-12:
                A_adj[j, i] = 1
            if abs(mu_d) > 1e-12:
                n_pairs += 1
                w_hi = w_ij if mu_d > 0 else w_ji
                if w_hi < 0.5 - 1e-12:
                    n_rev += 1
            if i == top_idx:
                top_min_w = min(top_min_w, w_ij)
            elif j == top_idx:
                top_min_w = min(top_min_w, w_ji)
    n_tri = G * (G - 1) * (G - 2) // 6
    n_cyc = int(np.trace(A_adj @ A_adj @ A_adj) // 3)
    out_deg = A_adj.sum(axis=1)
    return {
        "n_pairs": n_pairs,
        "n_rev": n_rev,
        "rev_rate": n_rev / n_pairs if n_pairs > 0 else 0.0,
        "mean1_loses": bool(top_min_w < 0.5 - 1e-12),
        "mean1_min_w": float(top_min_w),
        "n_cycles": n_cyc,
        "cycle_frac": n_cyc / n_tri if n_tri > 0 else 0.0,
        "has_cycle": n_cyc > 0,
        "has_strict_cw": bool(np.any(out_deg == G - 1)),
    }


def fit_shrunk_null0_and_null1(M: np.ndarray, mean_cell_var: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Empirical-Bayes variance-shrunk Null 0 (Zero GxE) and Null 1 (Rank-1 FW) cell expectations:
      - Shrinks observed genotype main effects g_hat by c_g = sqrt(max(0, 1 - mean_cell_var / (E * Var(g_hat))))
        so Var(g_tilde) + mean_cell_var / E == Var(g_hat) (eliminates double-counted noise inflation!).
      - In Null 1, shrinks both intercepts (by c_g) and centered FW slopes (by c_beta using slope error
        variance mean_cell_var / sum(phi^2)) so simulated Rank-1 spreads match unbiased variance components.
    """
    G, E = M.shape
    mu = float(M.mean())
    g_hat = M.mean(axis=1) - mu
    e_hat = M.mean(axis=0) - mu

    var_g_hat = float(np.var(g_hat, ddof=1)) if G > 1 else 0.0
    err_g = mean_cell_var / E
    c_g = float(np.sqrt(max(0.0, 1.0 - err_g / var_g_hat))) if var_g_hat > 1e-12 else 0.0
    g_shrunk = c_g * g_hat

    M_null0 = mu + g_shrunk[:, None] + e_hat[None, :]

    # Rank-1 FW regression on centered environment index phi = e_hat
    ss_phi = float(np.sum(e_hat ** 2))
    if ss_phi > 1e-12 and G > 1:
        # Regress (M - mu - g_hat - e_hat) on e_hat -> slope deviations delta_beta_g (mean 0)
        res_add = M - mu - g_hat[:, None] - e_hat[None, :]
        dbeta_hat = (res_add @ e_hat) / ss_phi
        var_dbeta = float(np.var(dbeta_hat, ddof=1))
        err_dbeta = mean_cell_var / ss_phi
        c_beta = float(np.sqrt(max(0.0, 1.0 - err_dbeta / var_dbeta))) if var_dbeta > 1e-12 else 0.0
        dbeta_shrunk = c_beta * dbeta_hat
    else:
        c_beta = 0.0
        dbeta_shrunk = np.zeros(G, dtype=float)

    M_null1 = M_null0 + dbeta_shrunk[:, None] * e_hat[None, :]
    return M_null0, M_null1, c_g, c_beta


# =============================================================================
# MODULE 1: EXACT MATH CORRECTIONS, COUNTEREXAMPLES & ARCHIVED CLARIFICATIONS
# =============================================================================

def module_1_exact_math_and_counterexamples() -> dict:
    z_star = float(brentq(lambda z: norm.pdf(z) - 2.0 * z / (1.0 + z * z) ** 2, 0.0, 1.0))
    gap_star = float(norm.cdf(z_star) - (z_star ** 2) / (1.0 + z_star ** 2))
    gap_045 = float(norm.cdf(0.45) - (0.45 ** 2) / (1.0 + 0.45 ** 2))

    # 12-env partial-overlap counterexample
    x = np.array([2, 2, 2, 2, 2, 2, 0, 0, 2, 2, 2, 0], dtype=float)
    y = np.array([1, 1, 1, 1, 3, 1, 1, 1, 3, 3, 1, 1], dtype=float)
    L_obs, U_obs = makarov_bounds_strict(x[:8], np.r_[y[:4], y[8:]])
    L_full, U_full = makarov_bounds_strict(x, y)
    assert np.allclose([L_obs, U_obs], [L_full, U_full])
    w_shared = float(np.mean(x[:4] > y[:4]))
    pi_ab = 4.0 / 12.0
    hyb_lo = pi_ab * w_shared + (1.0 - pi_ab) * L_obs
    hyb_hi = pi_ab * w_shared + (1.0 - pi_ab) * U_obs
    true_union_w = float(np.mean(x > y))
    assert hyb_lo > true_union_w

    # Tie-rule sign-reversal counterexample
    xa = np.array([0.0, 0.0, 1.0])
    yb = np.array([0.0, 0.0, 0.0])
    L_ab, U_ab = makarov_bounds_strict(xa, yb)
    call_fixed, _, _, L_ba = makarov_bidirectional_call(xa, yb)
    w_half = float(np.mean(xa > yb) + 0.5 * np.mean(xa == yb))
    assert U_ab < 0.5 and w_half > 0.5 and call_fixed == 0

    # Exact US White Corn 9-site table
    corn_df = pd.read_csv(PROC_DIR / "agridat__ars_earlywhitecorn96.csv")
    piv = corn_df.pivot_table(index="gen", columns="env", values="yield", aggfunc="mean")
    top_gen = piv.mean(axis=1).idxmax()
    chk_gen = "Yellow_check_Pioneer_3394"
    diffs = (piv.loc[top_gen] - piv.loc[chk_gen]).sort_values()

    h125 = pd.read_csv(RESULTS_DIR / "ssot_study_level_h1_h2_h5.csv")
    ho = h125[h125["split_role"] == "HELD_OUT_EXTERNAL"]
    comp = ho[ho["has_complete_submatrix_ge5"] == True]
    c_and_cw = int(((comp["has_condorcet_cycle"] == True) & (comp["has_strict_cw"] == True)).sum())
    c_no_cw = int(((comp["has_condorcet_cycle"] == True) & (comp["has_strict_cw"] == False)).sum())
    nc_no_cw = int(((comp["has_condorcet_cycle"] == False) & (comp["has_strict_cw"] == False)).sum())
    nc_and_cw = int(((comp["has_condorcet_cycle"] == False) & (comp["has_strict_cw"] == True)).sum())

    # GreenSelect share of total cycles & without-GreenSelect breakdown
    gs_cycles = int(comp.loc[comp["study_id"] == "ext__dryad_greenselect_forage", "n_condorcet_3cycles"].iloc[0])
    tot_cycles = int(comp["n_condorcet_3cycles"].sum())
    comp_no_gs = comp[comp["study_id"] != "ext__dryad_greenselect_forage"]

    return {
        "cantelli_max_gap": {
            "z_star": round(z_star, 6),
            "max_gap_pp": round(100.0 * gap_star, 4),
            "gap_at_z_045_pp": round(100.0 * gap_045, 4),
        },
        "hybrid_counterexample": {
            "n_env": 12, "pi_ab": round(pi_ab, 6), "w_shared": w_shared,
            "marginal_bounds": [round(L_obs, 6), round(U_obs, 6)],
            "naive_hybrid_bounds": [round(hyb_lo, 6), round(hyb_hi, 6)],
            "true_union_strict_w": true_union_w, "excludes_truth": bool(hyb_lo > true_union_w),
        },
        "tie_counterexample": {
            "x": xa.tolist(), "y": yb.tolist(),
            "strict_bounds_A_gt_B": [round(L_ab, 6), round(U_ab, 6)],
            "strict_lower_B_gt_A": round(L_ba, 6),
            "true_half_tie_w_A_vs_B": round(w_half, 6),
            "naive_rule_false_call_B": bool(U_ab < 0.5),
            "bidirectional_rule_call": call_fixed,
        },
        "us_white_corn_exact": {
            "top_gen": str(top_gen), "check_gen": chk_gen,
            "top_mean": round(float(piv.loc[top_gen].mean()), 4),
            "check_mean": round(float(piv.loc[chk_gen].mean()), 4),
            "mean_diff": round(float(diffs.mean()), 4),
            "n_losses": int((diffs < 0).sum()), "n_wins": int((diffs > 0).sum()),
            "min_site": [diffs.index[0], round(float(diffs.iloc[0]), 4)],
            "max_site": [diffs.index[-1], round(float(diffs.iloc[-1]), 4)],
            "positive_diffs_sorted": [round(float(v), 4) for v in diffs[diffs > 0].values],
            "per_site_diffs": {str(k): round(float(v), 4) for k, v in diffs.items()},
        },
        "archived_clarifications": {
            "median_gauss_gap_all_eligible_pp": round(100.0 * float(ho["mean_gauss_overstatement_all"].median()), 4),
            "median_gauss_gap_reversed_only_pp": round(100.0 * float(ho["mean_gauss_overstatement_rev"].median()), 4),
            "median_study_cycle_frac_pct": round(100.0 * float(comp["condorcet_triple_frac"].median()), 4),
            "condorcet_2x2_40_complete": {
                "cycles_AND_strict_CW": c_and_cw,
                "cycles_AND_no_strict_CW": c_no_cw,
                "no_cycles_AND_no_strict_CW": nc_no_cw,
                "no_cycles_AND_strict_CW": nc_and_cw,
            },
            "greenselect_cycle_share": {
                "greenselect_cycles": gs_cycles,
                "total_cycles": tot_cycles,
                "greenselect_pct": round(100.0 * gs_cycles / tot_cycles, 2),
                "cycles_without_greenselect": int(comp_no_gs["n_condorcet_3cycles"].sum()),
                "studies_with_cycles_without_greenselect": f"{int((comp_no_gs['has_condorcet_cycle']==True).sum())}/{len(comp_no_gs)}",
            },
            "two_sided_sign_p_28_of_28": float(binomtest(28, 28, 0.5, alternative="two-sided").pvalue),
            "two_sided_sign_p_16_of_16": float(binomtest(16, 16, 0.5, alternative="two-sided").pvalue),
        },
    }


# =============================================================================
# MODULE 2: CORPUS SENSITIVITY (FISHER DEDUP, IMMER LOCxYEAR SPLIT, GREENSELECT)
# =============================================================================

def audit_immer_barley_overlap(immer: pd.DataFrame, minnesota: pd.DataFrame) -> dict:
    """Compare Immer three-block barley means to Minnesota archive yields by site, year, and USDA accession."""
    accession = {
        "Manchuria": 2330,
        "Glabron": 4577,
        "Velvet": 4252,
        "Barbless": 5105,
        "Peatland": 5267,
    }
    barley = immer.loc[immer["crop"].str.lower().eq("barley")]
    cells = (
        barley.groupby(["loc", "year", "gen"], as_index=False)["yield"]
        .mean()
        .rename(columns={"loc": "site", "yield": "immer_yield"})
    )
    cells["accession"] = cells["gen"].map(accession)
    if cells["accession"].isna().any():
        raise ValueError("An Immer barley cultivar lacks a Minnesota USDA accession mapping.")

    archive = minnesota.rename(columns={"gen": "accession", "yield": "minnesota_yield"}).copy()
    archive["accession"] = pd.to_numeric(archive["accession"], errors="raise")
    keys = ["site", "year", "accession"]
    archive = archive.loc[archive["accession"].isin(accession.values()), keys + ["minnesota_yield"]]

    direct = cells.merge(archive, on=keys, how="left", validate="one_to_one")
    direct_gap = (direct["immer_yield"] - direct["minnesota_yield"]).abs()

    # Cross-check the known 1932 Crookston & Waseca Peatland/Barbless label swap without altering source files.
    crossed = cells.copy()
    swap = (
        crossed["year"].eq(1932)
        & crossed["site"].isin(["Crookston", "Waseca"])
        & crossed["gen"].isin(["Peatland", "Barbless"])
    )
    crossed.loc[swap, "accession"] = crossed.loc[swap, "accession"].map(
        {accession["Peatland"]: accession["Barbless"], accession["Barbless"]: accession["Peatland"]}
    )
    aligned = crossed.merge(archive, on=keys, how="left", validate="one_to_one")
    aligned_gap = (aligned["immer_yield"] - aligned["minnesota_yield"]).abs()
    tolerance = 0.034  # bu/ac
    return {
        "immer_barley_cells": int(len(cells)),
        "present_in_minnesota": int(direct_gap.notna().sum()),
        "direct_match_within_004_bu_ac": int(direct_gap.le(tolerance).sum()),
        "match_after_2site_1932_swap": int(aligned_gap.le(tolerance).sum()),
        "max_abs_diff_bu_ac": round(float(aligned_gap.max()), 6),
    }


def module_2_corpus_sensitivity() -> tuple[dict, pd.DataFrame]:
    fisher = pd.read_csv(RAW_AGRIDAT / "fisher.barley.txt", sep="\t")
    minn = pd.read_csv(RAW_AGRIDAT / "minnesota.barley.yield.txt", sep="\t")
    f2 = fisher.copy()
    f2["site"] = f2["env"].replace({"UniversityFarm": "StPaul"})
    f2 = f2.rename(columns={"gen": "gen_name"})
    joined = f2.merge(minn.dropna(subset=["yield"]), on=["gen_name", "year", "site"], suffixes=("_fisher", "_minn"))
    max_diff_fisher = float(np.max(np.abs(joined["yield_fisher"] / 3.0 - joined["yield_minn"])))

    # immer.mets PROPER loc x year crop split + exact 1-to-1 accession check vs minnesota.barley.yield
    immer = pd.read_csv(RAW_AGRIDAT / "immer.mets.txt", sep="\t")
    immer["env_ly"] = immer["loc"].astype(str) + "_" + immer["year"].astype(str)
    barley_overlap = audit_immer_barley_overlap(immer, minn)

    immer_split_info = {}
    immer_split_metrics = []
    for cname in ("barley", "wheat"):
        sub = immer[immer["crop"].str.lower() == cname]
        piv = sub.pivot_table(index="gen", columns="env_ly", values="yield", aggfunc="mean")
        mm = matrix_metrics(piv.to_numpy(dtype=float))
        immer_split_info[f"immer_{cname}"] = {
            "n_obs": int(len(sub)), "n_gen": int(piv.shape[0]), "n_env_loc_year": int(piv.shape[1]),
            "n_reps": int(sub["rep"].nunique()), "meets_ge5": bool(piv.shape[0] >= 5 and piv.shape[1] >= 5),
            "n_pairs": mm["n_pairs"], "n_rev": mm["n_rev"], "rev_rate": round(mm["rev_rate"], 6),
            "mean1_loses": mm["mean1_loses"], "has_cycle": mm["has_cycle"], "has_strict_cw": mm["has_strict_cw"],
        }
        immer_split_metrics.append({
            "study_id": f"immer_split_{cname}", "n_obs": len(sub), "n_distinct_mean_pairs": mm["n_pairs"],
            "n_reversals": mm["n_rev"], "reversal_rate": mm["rev_rate"], "has_complete_submatrix_ge5": True,
            "mean_best_loses_strictly": mm["mean1_loses"], "has_condorcet_cycle": mm["has_cycle"],
            "has_strict_cw": mm["has_strict_cw"], "is_balanced": True, "n_condorcet_3cycles": mm["n_cycles"],
        })

    bel = pd.read_csv(RAW_AGRIDAT / "belamkar.augmented.txt", sep="\t")
    bel_designated = sorted(str(v) for v in bel["gen_check"].dropna().unique() if str(v) not in ("0", "NA", ""))
    lup = pd.read_csv(RAW_AGRIDAT / "verbyla.lupin.txt", sep="\t").dropna(subset=["yield"])
    lup_blocks = sorted(int(v) for v in lup.groupby("site")["rep"].nunique().unique())
    lup_rows_per_gs = float(lup.groupby(["gen", "site"]).size().mean())

    h125 = pd.read_csv(RESULTS_DIR / "ssot_study_level_h1_h2_h5.csv")
    ho_orig = h125[h125["split_role"] == "HELD_OUT_EXTERNAL"].copy()

    # Cohort B (n=49): Drop duplicate fisher.barley AND mixed immer.mets; retain ONLY non-overlapping immer_wheat (5x9x3)!
    immer_wheat_only = [m for m in immer_split_metrics if m["study_id"] == "immer_split_wheat"]
    ho_clean_dedup = pd.concat([
        ho_orig[~ho_orig["study_id"].isin(["agridat__fisher_barley", "agridat__immer_mets"])],
        pd.DataFrame(immer_wheat_only),
    ], ignore_index=True)

    # Cohort C (n=48): Clean deduplicated cohort ALSO excluding GreenSelect repeated-harvest forage cuts
    ho_no_gs = ho_clean_dedup[ho_clean_dedup["study_id"] != "ext__dryad_greenselect_forage"].copy()

    rows = []
    for label, df_sub in [
        ("Registered held-out (OSF b3m56, n=50)", ho_orig),
        ("Source-deduplicated & crop-split (n=49)", ho_clean_dedup),
        ("Deduplicated, crop-split, excl. GreenSelect cuts (n=48)", ho_no_gs),
    ]:
        eval_h1 = df_sub[df_sub["n_distinct_mean_pairs"] > 0]
        comp_sub = df_sub[df_sub["has_complete_submatrix_ge5"] == True]
        bal_sub = df_sub[df_sub["is_balanced"] == True]
        rows.append({
            "cohort": label,
            "n_studies": int(len(df_sub)),
            "n_obs": int(df_sub["n_obs"].sum()),
            "n_eval_pairs_studies": int(len(eval_h1)),
            "total_pairs": int(eval_h1["n_distinct_mean_pairs"].sum()),
            "total_reversals": int(eval_h1["n_reversals"].sum()),
            "studies_with_reversals_k": int((eval_h1["n_reversals"] > 0).sum()),
            "studies_with_reversals_pct": round(100.0 * float((eval_h1["n_reversals"] > 0).mean()), 2),
            "median_rev_rate_pct": round(100.0 * float(eval_h1["reversal_rate"].median()), 2),
            "n_complete": int(len(comp_sub)),
            "mean1_loses_k": int((comp_sub["mean_best_loses_strictly"] == True).sum()),
            "mean1_loses_pct": round(100.0 * float((comp_sub["mean_best_loses_strictly"] == True).mean()), 2),
            "cycles_k": int((comp_sub["has_condorcet_cycle"] == True).sum()),
            "cycles_pct": round(100.0 * float((comp_sub["has_condorcet_cycle"] == True).mean()), 2),
            "total_3cycles": int(comp_sub["n_condorcet_3cycles"].fillna(0).sum()),
            "no_strict_cw_k": int((comp_sub["has_strict_cw"] == False).sum()),
            "no_strict_cw_pct": round(100.0 * float((comp_sub["has_strict_cw"] == False).mean()), 2),
            "n_balanced": int(len(bal_sub)),
        })
    df_comp = pd.DataFrame(rows)
    df_comp.to_csv(RESULTS_DIR / "r1_corpus_dedup_comparison.csv", index=False)

    # Size-matched G=6 subsampling across complete held-out trials with G_comp >= 6 (excl. fisher & immer)
    rng = np.random.default_rng(20261131)
    sub6_cyc_rates, sub6_m1_rates, sub6_rev_rates = [], [], []
    n_sub6_studies = 0
    for r in ho_orig[(ho_orig["has_complete_submatrix_ge5"] == True) & (~ho_orig["study_id"].isin(["agridat__fisher_barley", "agridat__immer_mets"]))].itertuples():
        df = pd.read_csv(PROC_DIR / f"{r.study_id}.csv")
        piv = df.pivot_table(index="gen", columns="env", values="yield", aggfunc="mean").dropna(axis=0, how="any")
        if len(piv) < 6:
            continue
        n_sub6_studies += 1
        M_full = piv.to_numpy()
        c_hits, m1_hits, rv_list = [], [], []
        for _ in range(100):
            idx = rng.choice(len(M_full), size=6, replace=False)
            mm = matrix_metrics(M_full[idx])
            c_hits.append(int(mm["has_cycle"]))
            m1_hits.append(int(mm["mean1_loses"]))
            rv_list.append(mm["rev_rate"])
        sub6_cyc_rates.append(float(np.mean(c_hits)))
        sub6_m1_rates.append(float(np.mean(m1_hits)))
        sub6_rev_rates.append(float(np.mean(rv_list)))

    summary = {
        "fisher_minnesota_overlap": {"fisher_rows": int(len(fisher)), "matched_rows": int(len(joined)), "max_abs_diff_after_div3": round(max_diff_fisher, 6)},
        "immer_barley_minnesota_overlap": barley_overlap,
        "immer_loc_year_split": immer_split_info,
        "verbyla_lupin_blocks": {"physical_blocks_per_site": lup_blocks, "rows_per_gen_site_stacked_densities": round(lup_rows_per_gs, 3)},
        "belamkar_designated_checks": bel_designated,
        "named_crop_categories": 15,
        "unspecified_crop_studies": ["agridat__denis_missing"],
        "dedup_comparison_rows": rows,
        "size_matched_G6_subsampling": {
            "n_studies_eligible": n_sub6_studies,
            "mean_prob_any_3cycle_at_G6": round(float(np.mean(sub6_cyc_rates)), 4),
            "median_prob_any_3cycle_at_G6": round(float(np.median(sub6_cyc_rates)), 4),
            "mean_prob_mean1_loses_at_G6": round(float(np.mean(sub6_m1_rates)), 4),
            "median_rev_rate_at_G6": round(float(np.median(sub6_rev_rates)), 4),
        },
    }
    return summary, df_comp


# =============================================================================
# MODULE 3: EMPIRICAL-BAYES VARIANCE-SHRUNK RCBD PLOT-ERROR NULL BOOTSTRAP
# =============================================================================

def _run_null_bootstrap_on_studies(study_inputs: list[tuple[str, str, pd.DataFrame]], seed: int = 20261128, n_mc: int = 200) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows = []
    for study_id, crop, df in study_inputs:
        blk = df.groupby(["gen", "env", "rep"], as_index=False)["yield"].mean()
        cell_counts = blk.pivot_table(index="gen", columns="env", values="yield", aggfunc="count")
        good_envs = cell_counts.columns[cell_counts.median(axis=0) >= 2]
        if len(good_envs) < 5:
            continue
        sub_cc = cell_counts[good_envs]
        good_gens = sub_cc.index[(sub_cc >= 2).all(axis=1)]
        if len(good_gens) < 5:
            continue
        blk_clean = blk[blk["gen"].isin(good_gens) & blk["env"].isin(good_envs)].copy()
        piv_mean = blk_clean.pivot_table(index="gen", columns="env", values="yield", aggfunc="mean").sort_index().sort_index(axis=1)
        piv_n = blk_clean.pivot_table(index="gen", columns="env", values="yield", aggfunc="count").loc[piv_mean.index, piv_mean.columns]
        M = piv_mean.to_numpy(dtype=float)
        R_mat = piv_n.to_numpy(dtype=float)
        G, E = M.shape

        # RCBD within-environment block-adjusted plot error variance
        ss_err, df_err = 0.0, 0
        for _, grp in blk_clean.groupby("env"):
            gp = grp.pivot_table(index="gen", columns="rep", values="yield", aggfunc="mean")
            gp = gp.dropna(axis=1, thresh=max(2, int(0.8 * len(gp))))
            if gp.shape[1] < 2:
                continue
            mat_e = gp.to_numpy(dtype=float)
            if np.isnan(mat_e).any():
                g_m = np.nanmean(mat_e, axis=1, keepdims=True)
                res = mat_e - g_m
                valid = np.isfinite(res)
                n_cells_e = int(np.sum(np.sum(valid, axis=1) > 1))
                ss_err += float(np.nansum(res ** 2))
                df_err += max(0, int(np.sum(valid)) - n_cells_e)
            else:
                mu_e = mat_e.mean()
                g_e = mat_e.mean(axis=1, keepdims=True) - mu_e
                b_e = mat_e.mean(axis=0, keepdims=True) - mu_e
                res = mat_e - mu_e - g_e - b_e
                ss_err += float(np.sum(res ** 2))
                df_err += (mat_e.shape[0] - 1) * (mat_e.shape[1] - 1)
        if df_err < 5:
            continue

        sigma2_plot = ss_err / df_err
        sd_cell = np.sqrt(sigma2_plot / R_mat)
        mean_cell_var = float(np.mean(sigma2_plot / R_mat))

        # Cap G at 60 for massive panels deterministically
        if G > 60:
            M_use = M[:60]
            sd_use = sd_cell[:60]
            mean_cell_var_use = float(np.mean(sd_use ** 2))
        else:
            M_use = M
            sd_use = sd_cell
            mean_cell_var_use = mean_cell_var

        obs = matrix_metrics(M_use)
        # Unbiased ANOVA F-ratio on M_use
        mu = float(M_use.mean())
        g_eff = M_use.mean(axis=1, keepdims=True) - mu
        e_eff = M_use.mean(axis=0, keepdims=True) - mu
        ms_ge = float(np.sum((M_use - mu - g_eff - e_eff) ** 2) / max(1, (M_use.shape[0] - 1) * (E - 1)))
        f_gxe = ms_ge / max(mean_cell_var_use, 1e-12)

        # VARIANCE-SHRUNK Null 0 and Null 1 (eliminates double-counted noise inflation!)
        M_null0, M_null1, c_g, c_beta = fit_shrunk_null0_and_null1(M_use, mean_cell_var_use)

        n0_rev, n0_cyc, n0_cfrac, n0_m1 = [], [], [], []
        n1_rev, n1_cyc, n1_cfrac, n1_m1 = [], [], [], []
        for _ in range(n_mc):
            eps = rng.normal(0.0, sd_use)
            m0 = matrix_metrics(M_null0 + eps)
            m1 = matrix_metrics(M_null1 + eps)
            n0_rev.append(m0["rev_rate"])
            n0_cyc.append(int(m0["has_cycle"]))
            n0_cfrac.append(m0["cycle_frac"])
            n0_m1.append(int(m0["mean1_loses"]))
            n1_rev.append(m1["rev_rate"])
            n1_cyc.append(int(m1["has_cycle"]))
            n1_cfrac.append(m1["cycle_frac"])
            n1_m1.append(int(m1["mean1_loses"]))

        rows.append({
            "study_id": study_id, "crop": crop, "G_eval": int(M_use.shape[0]), "E_eval": int(E),
            "mean_blocks": round(float(R_mat.mean()), 2), "sigma_plot": round(float(np.sqrt(sigma2_plot)), 4),
            "F_gxe_over_ploterr": round(f_gxe, 3), "shrink_c_g": round(c_g, 4), "shrink_c_beta": round(c_beta, 4),
            "obs_rev_rate": round(obs["rev_rate"], 6),
            "null0_shrunk_rev_rate": round(float(np.mean(n0_rev)), 6),
            "null1_shrunk_rev_rate": round(float(np.mean(n1_rev)), 6),
            "p_boot_rev_gt_null0": round(float((np.sum(np.array(n0_rev) >= obs["rev_rate"] - 1e-12) + 1) / (n_mc + 1)), 4),
            "p_boot_rev_gt_null1": round(float((np.sum(np.array(n1_rev) >= obs["rev_rate"] - 1e-12) + 1) / (n_mc + 1)), 4),
            "obs_cycle_frac": round(obs["cycle_frac"], 6),
            "null0_shrunk_cycle_frac": round(float(np.mean(n0_cfrac)), 6),
            "null1_shrunk_cycle_frac": round(float(np.mean(n1_cfrac)), 6),
            "obs_has_cycle": bool(obs["has_cycle"]),
            "null0_shrunk_prob_any_cycle": round(float(np.mean(n0_cyc)), 4),
            "null1_shrunk_prob_any_cycle": round(float(np.mean(n1_cyc)), 4),
            "p_boot_cfrac_gt_null0": round(float((np.sum(np.array(n0_cfrac) >= obs["cycle_frac"] - 1e-12) + 1) / (n_mc + 1)), 4),
            "p_boot_cfrac_gt_null1": round(float((np.sum(np.array(n1_cfrac) >= obs["cycle_frac"] - 1e-12) + 1) / (n_mc + 1)), 4),
            "obs_mean1_loses": bool(obs["mean1_loses"]),
            "null0_shrunk_prob_mean1_loses": round(float(np.mean(n0_m1)), 4),
            "null1_shrunk_prob_mean1_loses": round(float(np.mean(n1_m1)), 4),
        })

    df_null = pd.DataFrame(rows)

    def paired_summary(obs_col: str, null_col: str) -> dict:
        diff = df_null[obs_col] - df_null[null_col]
        nz = diff[np.abs(diff) > 1e-12]
        p_w = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 5 else 1.0
        n_gt = int((diff > 1e-12).sum())
        n_lt = int((diff < -1e-12).sum())
        p_s = float(binomtest(n_gt, n_gt + n_lt, 0.5, alternative="two-sided").pvalue) if (n_gt + n_lt) > 0 else 1.0
        return {
            "obs_median": round(float(df_null[obs_col].median()), 6),
            "null_median": round(float(df_null[null_col].median()), 6),
            "obs_mean": round(float(df_null[obs_col].mean()), 6),
            "null_mean": round(float(df_null[null_col].mean()), 6),
            "n_obs_gt_null": n_gt, "n_obs_lt_null": n_lt, "n_total": int(len(df_null)),
            "wilcoxon_two_sided_p": round(p_w, 6), "sign_two_sided_p": round(p_s, 6),
        }

    summary = {
        "n_replicated_complete_studies": int(len(df_null)),
        "median_F_gxe_over_ploterr": round(float(df_null["F_gxe_over_ploterr"].median()), 3),
        "n_studies_F_gt_2": int((df_null["F_gxe_over_ploterr"] > 2.0).sum()),
        "rev_rate_vs_shrunk_null0": paired_summary("obs_rev_rate", "null0_shrunk_rev_rate"),
        "rev_rate_vs_shrunk_null1": paired_summary("obs_rev_rate", "null1_shrunk_rev_rate"),
        "cycle_frac_vs_shrunk_null0": paired_summary("obs_cycle_frac", "null0_shrunk_cycle_frac"),
        "cycle_frac_vs_shrunk_null1": paired_summary("obs_cycle_frac", "null1_shrunk_cycle_frac"),
        "cycles_count_vs_shrunk_null0_pb": poisson_binomial_pvalues(int(df_null["obs_has_cycle"].sum()), df_null["null0_shrunk_prob_any_cycle"].to_numpy()),
        "cycles_count_vs_shrunk_null1_pb": poisson_binomial_pvalues(int(df_null["obs_has_cycle"].sum()), df_null["null1_shrunk_prob_any_cycle"].to_numpy()),
        "mean1_count_vs_shrunk_null0_pb": poisson_binomial_pvalues(int(df_null["obs_mean1_loses"].sum()), df_null["null0_shrunk_prob_mean1_loses"].to_numpy()),
        "mean1_count_vs_shrunk_null1_pb": poisson_binomial_pvalues(int(df_null["obs_mean1_loses"].sum()), df_null["null1_shrunk_prob_mean1_loses"].to_numpy()),
        "n_studies_p_boot_rev_lt_005_vs_null0": int((df_null["p_boot_rev_gt_null0"] < 0.05).sum()),
        "n_studies_p_boot_rev_lt_005_vs_null1": int((df_null["p_boot_rev_gt_null1"] < 0.05).sum()),
        "n_studies_p_boot_cyc_lt_005_vs_null0": int((df_null["p_boot_cfrac_gt_null0"] < 0.05).sum()),
        "n_studies_p_boot_cyc_lt_005_vs_null1": int((df_null["p_boot_cfrac_gt_null1"] < 0.05).sum()),
    }
    return summary, df_null


def module_3_shrunk_plot_error_null_bootstrap() -> tuple[dict, pd.DataFrame]:
    cat = pd.read_csv(DOCS_DIR / "MASTER_MET_CATALOG.csv")
    exclude_ids = {"agridat__fisher_barley", "agridat__immer_mets", "ext__zenodo_maize_gem_nc"}
    rep_ho = cat[(cat["split_role"] == "HELD_OUT_EXTERNAL") & (cat["has_rep"] == True) & (~cat["study_id"].isin(exclude_ids))]

    core_16 = []
    for r in rep_ho.itertuples():
        df = pd.read_csv(PROC_DIR / f"{r.study_id}.csv")
        if "rep" in df.columns and not df["rep"].isna().all():
            core_16.append((r.study_id, r.crop, df))

    sum_16, df_16 = _run_null_bootstrap_on_studies(core_16, seed=20261128, n_mc=200)
    df_16["cohort_role"] = "core_16"

    # Evaluate the 2 properly loc x year split immer trials with deterministic seed=20261129 and save ALL 18 rows cleanly!
    immer = pd.read_csv(RAW_AGRIDAT / "immer.mets.txt", sep="\t")
    immer["env"] = immer["loc"].astype(str) + "_" + immer["year"].astype(str)
    immer_only = [
        (f"immer_split_{cname}", cname, immer[immer["crop"].str.lower() == cname][["gen", "env", "rep", "yield"]].copy())
        for cname in ("barley", "wheat")
    ]
    _, df_im2 = _run_null_bootstrap_on_studies(immer_only, seed=20261129, n_mc=200)
    df_im2["cohort_role"] = "immer_split_sensitivity"
    df_18 = pd.concat([df_16, df_im2], ignore_index=True)
    # Save all 18 per-trial rows (with cohort_role='core_16' vs 'immer_split_sensitivity') for 100% single-script auditability!
    df_18.to_csv(RESULTS_DIR / "r1_null_bootstrap_replicated.csv", index=False)

    def _p18(oc: str, nc: str) -> dict:
        diff = df_18[oc] - df_18[nc]
        nz = diff[np.abs(diff) > 1e-12]
        p_w = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 5 else 1.0
        n_gt, n_lt = int((diff > 1e-12).sum()), int((diff < -1e-12).sum())
        p_s = float(binomtest(n_gt, n_gt + n_lt, 0.5, alternative="two-sided").pvalue) if (n_gt + n_lt) > 0 else 1.0
        return {
            "obs_median": round(float(df_18[oc].median()), 6), "null_median": round(float(df_18[nc].median()), 6),
            "n_obs_gt_null": n_gt, "n_obs_lt_null": n_lt, "n_total": int(len(df_18)),
            "wilcoxon_two_sided_p": round(p_w, 6), "sign_two_sided_p": round(p_s, 6),
        }

    sum_16["sensitivity_18_trials_with_immer_split"] = {
        "n_studies": int(len(df_18)),
        "rev_rate_vs_shrunk_null0": _p18("obs_rev_rate", "null0_shrunk_rev_rate"),
        "rev_rate_vs_shrunk_null1": _p18("obs_rev_rate", "null1_shrunk_rev_rate"),
        "mean1_count_vs_shrunk_null0_pb": poisson_binomial_pvalues(int(df_18["obs_mean1_loses"].sum()), df_18["null0_shrunk_prob_mean1_loses"].to_numpy()),
        "cycles_count_vs_shrunk_null0_pb": poisson_binomial_pvalues(int(df_18["obs_has_cycle"].sum()), df_18["null0_shrunk_prob_any_cycle"].to_numpy()),
    }
    return sum_16, df_16


# =============================================================================
# MODULE 4: H3 EXACT CODE/06 LMM PARITY, 26-TRIAL SENSITIVITY & MATCHED PROSPECTIVE
# =============================================================================

def module_4_h3_exact_code06_and_prospective() -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    ref_h3 = pd.read_csv(RESULTS_DIR / "ssot_masking_h3_balanced.csv")
    ho_h3 = ref_h3[ref_h3["split_role"] == "HELD_OUT_EXTERNAL"].copy()

    rows = []
    acc_cov_grid = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    per_study_lmm_curve = {q: [] for q in acc_cov_grid}
    per_study_chk_curve = {q: [] for q in acc_cov_grid}
    per_study_diff_curve = {q: [] for q in acc_cov_grid}

    for r in ho_h3.itertuples():
        df = pd.read_csv(PROC_DIR / f"{r.study_id}.csv")
        piv = df.pivot_table(index="gen", columns="env", values="yield", aggfunc="mean").sort_index().sort_index(axis=1)
        Y = piv.to_numpy(dtype=float)
        G, E = Y.shape
        h = hashlib.sha256(f"20261126:{r.study_id}".encode()).hexdigest()
        rng = np.random.default_rng(int(h[:8], 16))
        pairs = list(itertools.combinations(range(G), 2))
        truth_map = {}
        for i, j in pairs:
            d = Y[i] - Y[j]
            w_s = float(np.mean(d > 1e-12))
            w_h = float(np.mean(d > 1e-12) + 0.5 * np.mean(np.abs(d) <= 1e-12))
            truth_map[(i, j)] = (w_s, w_h)

        recs = []
        n_half = E // 2
        eps_05 = dkw_epsilon(n_half, n_half, alpha=0.05)
        eps_10 = dkw_epsilon(n_half, n_half, alpha=0.10)

        for _ in range(25):
            perm = rng.permutation(E)
            env_A = perm[:n_half]
            env_B = perm[n_half : 2 * n_half]
            sel = pairs if len(pairs) <= 100 else [pairs[k] for k in rng.choice(len(pairs), 100, replace=False)]
            for i, j in sel:
                w_s, w_h = truth_map[(i, j)]
                chk_idx = [k for k in range(G) if k != i and k != j]
                h_c = Y[chk_idx, :].mean(axis=0)
                xA = Y[i, env_A] - h_c[env_A]
                xB = Y[j, env_B] - h_c[env_B]
                L_raw, U_raw = makarov_bounds_strict(Y[i, env_A], Y[j, env_B])
                call_bi, L_c, U_c, L_ba = makarov_bidirectional_call(xA, xB, eps=0.0)
                call_orig = 1 if L_c > 0.5 else (-1 if U_c < 0.5 else 0)
                L_dkw05, U_dkw05 = max(0.0, L_c - eps_05), min(1.0, U_c + eps_05)
                L_dkw10, U_dkw10 = max(0.0, L_c - eps_10), min(1.0, U_c + eps_10)
                call_dkw10, _, _, _ = makarov_bidirectional_call(xA, xB, eps=eps_10)
                # EXACT verbatim code/06 LMM comparator!
                p_lmm = fit_two_way_lmm_gaussian_winrate_code06(Y, i, j, env_A, env_B)
                chk_mid = 0.5 * (L_c + U_c)
                chk_margin = max(L_c - 0.5, L_ba - 0.5, abs(chk_mid - 0.5) - 0.5 * (U_c - L_c))
                recs.append((
                    w_s, w_h, L_c, U_c, L_raw, U_raw,
                    L_dkw05, U_dkw05, L_dkw10, U_dkw10,
                    call_orig, call_bi, call_dkw10, p_lmm, chk_mid, chk_margin,
                ))

        rdf = pd.DataFrame(recs, columns=[
            "w_s", "w_h", "L_c", "U_c", "L_raw", "U_raw",
            "L_dkw05", "U_dkw05", "L_dkw10", "U_dkw10",
            "call_orig", "call_bi", "call_dkw10", "p_lmm", "chk_mid", "chk_margin",
        ])
        dec = rdf[np.abs(rdf["w_h"] - 0.5) > 1e-12].copy()
        dec["truth"] = np.sign(dec["w_h"] - 0.5)
        dec["lmm_call"] = np.sign(dec["p_lmm"] - 0.5)
        dec["chk_mid_call"] = np.sign(dec["chk_mid"] - 0.5)

        lmm_dec = dec[dec["lmm_call"] != 0]
        chk_orig_dec = dec[dec["call_orig"] != 0]
        chk_bi_dec = dec[dec["call_bi"] != 0]
        lmm_top_orig = lmm_dec.assign(conf=np.abs(lmm_dec["p_lmm"] - 0.5)).sort_values("conf", ascending=False, kind="stable").head(len(chk_orig_dec))
        lmm_top_bi = lmm_dec.assign(conf=np.abs(lmm_dec["p_lmm"] - 0.5)).sort_values("conf", ascending=False, kind="stable").head(len(chk_bi_dec))

        lmm_sorted = dec.assign(conf=np.abs(dec["p_lmm"] - 0.5)).sort_values("conf", ascending=False, kind="stable")
        chk_sorted = dec.sort_values("chk_margin", ascending=False, kind="stable")
        for q in acc_cov_grid:
            nq = max(1, int(round(q * len(dec))))
            la = float((lmm_sorted.head(nq)["lmm_call"] == lmm_sorted.head(nq)["truth"]).mean())
            ca = float((chk_sorted.head(nq)["chk_mid_call"] == chk_sorted.head(nq)["truth"]).mean())
            per_study_lmm_curve[q].append(la)
            per_study_chk_curve[q].append(ca)
            per_study_diff_curve[q].append(la - ca)

        y_bin = (dec["w_h"] > 0.5).astype(float)
        rows.append({
            "study_id": r.study_id, "E": int(E), "n_half": int(n_half),
            "n_evals": int(len(rdf)), "n_decisive": int(len(dec)), "n_tied_truth": int(len(rdf) - len(dec)),
            "chk_orig_dec_n": int(len(chk_orig_dec)), "chk_bi_dec_n": int(len(chk_bi_dec)),
            "chk_orig_calls_on_ties": int(((np.abs(rdf["w_h"] - 0.5) <= 1e-12) & (rdf["call_orig"] != 0)).sum()),
            "chk_bi_calls_on_ties": int(((np.abs(rdf["w_h"] - 0.5) <= 1e-12) & (rdf["call_bi"] != 0)).sum()),
            "cov_raw": round(float(((rdf["L_raw"] - 1e-12 <= rdf["w_s"]) & (rdf["w_s"] <= rdf["U_raw"] + 1e-12)).mean()), 6),
            "cov_check": round(float(((rdf["L_c"] - 1e-12 <= rdf["w_s"]) & (rdf["w_s"] <= rdf["U_c"] + 1e-12)).mean()), 6),
            "cov_dkw10": round(float(((rdf["L_dkw10"] - 1e-12 <= rdf["w_s"]) & (rdf["w_s"] <= rdf["U_dkw10"] + 1e-12)).mean()), 6),
            "cov_dkw05": round(float(((rdf["L_dkw05"] - 1e-12 <= rdf["w_s"]) & (rdf["w_s"] <= rdf["U_dkw05"] + 1e-12)).mean()), 6),
            "width_raw": round(float((rdf["U_raw"] - rdf["L_raw"]).mean()), 6),
            "width_check": round(float((rdf["U_c"] - rdf["L_c"]).mean()), 6),
            "width_dkw10": round(float((rdf["U_dkw10"] - rdf["L_dkw10"]).mean()), 6),
            "width_dkw05": round(float((rdf["U_dkw05"] - rdf["L_dkw05"]).mean()), 6),
            "pct_dkw05_unit_interval": round(100.0 * float(((rdf["L_dkw05"] <= 1e-12) & (rdf["U_dkw05"] >= 1.0 - 1e-12)).mean()), 2),
            "pct_dkw10_calls": round(100.0 * float((rdf["call_dkw10"] != 0).mean()), 2),
            "chk_orig_call_rate": round(float(len(chk_orig_dec) / len(dec)), 6),
            "chk_bi_call_rate": round(float(len(chk_bi_dec) / len(dec)), 6),
            "chk_orig_acc": round(float((chk_orig_dec["call_orig"] == chk_orig_dec["truth"]).mean()), 6),
            "chk_bi_acc": round(float((chk_bi_dec["call_bi"] == chk_bi_dec["truth"]).mean()), 6),
            "lmm_all_acc": round(float((lmm_dec["lmm_call"] == lmm_dec["truth"]).mean()), 6),
            "lmm_same_calls_orig_acc": round(float((chk_orig_dec["lmm_call"] == chk_orig_dec["truth"]).mean()), 6),
            "lmm_same_calls_bi_acc": round(float((chk_bi_dec["lmm_call"] == chk_bi_dec["truth"]).mean()), 6),
            "lmm_matched_quota_orig_acc": round(float((lmm_top_orig["lmm_call"] == lmm_top_orig["truth"]).mean()), 6),
            "lmm_matched_quota_bi_acc": round(float((lmm_top_bi["lmm_call"] == lmm_top_bi["truth"]).mean()), 6),
            "brier_lmm": round(float(np.mean((dec["p_lmm"] - y_bin) ** 2)), 6),
            "brier_chk_mid": round(float(np.mean((dec["chk_mid"] - y_bin) ** 2)), 6),
        })

    df_h3 = pd.DataFrame(rows)
    df_h3.to_csv(RESULTS_DIR / "r1_h3_fair_matched_and_dkw.csv", index=False)

    # Prospective unseen-environment hold-out (E >= 10, n = 12) WITH EXACT MATCHED PAIRS!
    prosp_rows = []
    tot_matched_prosp_pairs = 0
    for r in ho_h3[ho_h3["E"] >= 10].itertuples():
        df = pd.read_csv(PROC_DIR / f"{r.study_id}.csv")
        piv = df.pivot_table(index="gen", columns="env", values="yield", aggfunc="mean").sort_index().sort_index(axis=1)
        Y = piv.to_numpy(dtype=float)
        G, E = Y.shape
        h = hashlib.sha256(f"20261129:{r.study_id}".encode()).hexdigest()
        rng = np.random.default_rng(int(h[:8], 16))
        pairs = list(itertools.combinations(range(G), 2))
        n_tr = E // 2
        n_te = E - n_tr
        matched_n, matched_w_hits, matched_m_hits = 0, 0, 0
        chk_cov_te, raw_cov_te = [], []
        chk_te_acc_hits, chk_te_acc_n, lmm_same_te_hits = 0, 0, 0

        for _ in range(25):
            perm = rng.permutation(E)
            tr_env = perm[:n_tr]
            te_env = perm[n_tr:]
            sel = pairs if len(pairs) <= 100 else [pairs[k] for k in rng.choice(len(pairs), 100, replace=False)]
            for i, j in sel:
                d_tr = Y[i, tr_env] - Y[j, tr_env]
                d_te = Y[i, te_env] - Y[j, te_env]
                w_tr = float(np.mean(d_tr > 1e-12) + 0.5 * np.mean(np.abs(d_tr) <= 1e-12))
                m_tr = float(np.mean(d_tr))
                w_te_s = float(np.mean(d_te > 1e-12))
                w_te_h = float(np.mean(d_te > 1e-12) + 0.5 * np.mean(np.abs(d_te) <= 1e-12))
                # EXACT MATCHED DENOMINATOR: both w_tr != 0.5 AND m_tr != 0 AND test decisive!
                if abs(w_te_h - 0.5) > 1e-12 and abs(w_tr - 0.5) > 1e-12 and abs(m_tr) > 1e-12:
                    matched_n += 1
                    matched_w_hits += int((w_tr > 0.5) == (w_te_h > 0.5))
                    matched_m_hits += int((m_tr > 0.0) == (w_te_h > 0.5))
                chk_idx = [k for k in range(G) if k != i and k != j]
                h_tr = Y[chk_idx, :][:, tr_env].mean(axis=0)
                n_h = n_tr // 2
                xA = Y[i, tr_env[:n_h]] - h_tr[:n_h]
                xB = Y[j, tr_env[n_h : 2 * n_h]] - h_tr[n_h : 2 * n_h]
                call_bi, L_c, U_c, _ = makarov_bidirectional_call(xA, xB)
                L_r, U_r = makarov_bounds_strict(Y[i, tr_env[:n_h]], Y[j, tr_env[n_h : 2 * n_h]])
                chk_cov_te.append(int(L_c - 1e-12 <= w_te_s <= U_c + 1e-12))
                raw_cov_te.append(int(L_r - 1e-12 <= w_te_s <= U_r + 1e-12))
                if call_bi != 0 and abs(w_te_h - 0.5) > 1e-12:
                    chk_te_acc_n += 1
                    chk_te_acc_hits += int((call_bi > 0) == (w_te_h > 0.5))
                    p_lmm_tr = fit_two_way_lmm_gaussian_winrate_code06(Y[:, tr_env], i, j, np.arange(n_h), np.arange(n_h, 2 * n_h))
                    lmm_same_te_hits += int((p_lmm_tr > 0.5) == (w_te_h > 0.5))

        tot_matched_prosp_pairs += matched_n
        prosp_rows.append({
            "study_id": r.study_id, "E": int(E), "n_train_env": int(n_tr), "n_test_env": int(n_te),
            "matched_pairs_n": int(matched_n),
            "matched_train_winrate_acc": round(matched_w_hits / matched_n, 6) if matched_n else np.nan,
            "matched_train_mean_acc": round(matched_m_hits / matched_n, 6) if matched_n else np.nan,
            "prospective_cov_raw": round(float(np.mean(raw_cov_te)), 6),
            "prospective_cov_check": round(float(np.mean(chk_cov_te)), 6),
            "prospective_chk_bi_acc": round(chk_te_acc_hits / chk_te_acc_n, 6) if chk_te_acc_n else np.nan,
            "prospective_lmm_same_calls_acc": round(lmm_same_te_hits / chk_te_acc_n, 6) if chk_te_acc_n else np.nan,
            "prospective_chk_calls_n": int(chk_te_acc_n),
        })
    df_prosp = pd.DataFrame(prosp_rows)
    df_prosp.to_csv(RESULTS_DIR / "r1_h3_prospective_env_holdout.csv", index=False)

    def wtl(df_in: pd.DataFrame, col_a: str, col_b: str) -> dict:
        d = (df_in[col_a] - df_in[col_b]).dropna()
        w = int((d > 1e-12).sum())
        l = int((d < -1e-12).sum())
        t = int(len(d) - w - l)
        p_sign = float(binomtest(w, w + l, 0.5, alternative="two-sided").pvalue) if (w + l) > 0 else 1.0
        nz = d[np.abs(d) > 1e-12]
        p_wilc = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 5 else 1.0
        return {
            "med_a": round(float(df_in[col_a].median()), 6), "med_b": round(float(df_in[col_b].median()), 6),
            "mean_a": round(float(df_in[col_a].mean()), 6), "mean_b": round(float(df_in[col_b].mean()), 6),
            "med_paired_diff_pp": round(100.0 * float(d.median()), 4),
            "wins_ties_losses": [w, t, l],
            "two_sided_sign_p": p_sign, "two_sided_wilcoxon_p": p_wilc,
        }

    # 26-trial sensitivity excluding fisher.barley & theobald.covariate
    df_h3_26 = df_h3[~df_h3["study_id"].isin(["agridat__fisher_barley", "agridat__theobald_covariate"])]

    curve_out = {}
    for q in acc_cov_grid:
        l_med = float(np.median(per_study_lmm_curve[q]))
        c_med = float(np.median(per_study_chk_curve[q]))
        d_med = float(np.median(per_study_diff_curve[q]))
        curve_out[f"{int(100*q)}pct"] = {
            "lmm_median_acc": round(l_med, 4),
            "chk_mid_median_acc": round(c_med, 4),
            "median_curve_gap_pp": round(100.0 * (l_med - c_med), 2),
            "median_paired_study_gap_pp": round(100.0 * d_med, 2),
        }

    summary = {
        "n_balanced_held_out": int(len(df_h3)),
        "total_evals": int(df_h3["n_evals"].sum()),
        "total_decisive": int(df_h3["n_decisive"].sum()),
        "total_tied_truth": int(df_h3["n_tied_truth"].sum()),
        "total_chk_orig_dec_calls": int(df_h3["chk_orig_dec_n"].sum()),
        "total_chk_bi_dec_calls": int(df_h3["chk_bi_dec_n"].sum()),
        "chk_orig_calls_on_ties": int(df_h3["chk_orig_calls_on_ties"].sum()),
        "chk_bi_calls_on_ties": int(df_h3["chk_bi_calls_on_ties"].sum()),
        "coverage_check_vs_raw": wtl(df_h3, "cov_check", "cov_raw"),
        "coverage_check_vs_raw_26_clean": wtl(df_h3_26, "cov_check", "cov_raw"),
        "width_check_vs_raw": wtl(df_h3, "width_check", "width_raw"),
        "acc_unmatched_orig_vs_lmm_all": wtl(df_h3, "chk_orig_acc", "lmm_all_acc"),
        "acc_same_calls_orig_vs_lmm": wtl(df_h3, "chk_orig_acc", "lmm_same_calls_orig_acc"),
        "acc_same_calls_bidir_vs_lmm": wtl(df_h3, "chk_bi_acc", "lmm_same_calls_bi_acc"),
        "acc_matched_quota_orig_vs_lmm": wtl(df_h3, "chk_orig_acc", "lmm_matched_quota_orig_acc"),
        "acc_matched_quota_bidir_vs_lmm": wtl(df_h3, "chk_bi_acc", "lmm_matched_quota_bi_acc"),
        "brier_lmm_vs_chk_mid": wtl(df_h3, "brier_lmm", "brier_chk_mid"),
        "dkw_finite_sample_summary": {
            "mean_cov_plugin": round(float(df_h3["cov_check"].mean()), 4),
            "mean_cov_dkw10": round(float(df_h3["cov_dkw10"].mean()), 4),
            "mean_cov_dkw05": round(float(df_h3["cov_dkw05"].mean()), 4),
            "mean_width_plugin": round(float(df_h3["width_check"].mean()), 4),
            "mean_width_dkw10": round(float(df_h3["width_dkw10"].mean()), 4),
            "mean_width_dkw05": round(float(df_h3["width_dkw05"].mean()), 4),
            "mean_pct_dkw05_collapsed_to_01": round(float(df_h3["pct_dkw05_unit_interval"].mean()), 2),
            "mean_pct_dkw10_calls": round(float(df_h3["pct_dkw10_calls"].mean()), 2),
        },
        "accuracy_coverage_curve": curve_out,
        "prospective_env_holdout": {
            "n_studies_E_ge_10": int(len(df_prosp)),
            "total_matched_pairs": int(tot_matched_prosp_pairs),
            "matched_train_winrate_median_acc": round(float(df_prosp["matched_train_winrate_acc"].median()), 4),
            "matched_train_mean_median_acc": round(float(df_prosp["matched_train_mean_acc"].median()), 4),
            "mean_beats_winrate_k_of_n": f"{int((df_prosp['matched_train_mean_acc'] > df_prosp['matched_train_winrate_acc']).sum())}/{len(df_prosp)}",
            "mean_prospective_cov_raw": round(float(df_prosp["prospective_cov_raw"].mean()), 4),
            "mean_prospective_cov_check": round(float(df_prosp["prospective_cov_check"].mean()), 4),
            "check_beats_raw_prospective_k_of_n": f"{int((df_prosp['prospective_cov_check'] > df_prosp['prospective_cov_raw']).sum())}/{len(df_prosp)}",
            "median_prospective_chk_bi_acc": round(float(df_prosp["prospective_chk_bi_acc"].median()), 4),
            "median_prospective_lmm_same_calls_acc": round(float(df_prosp["prospective_lmm_same_calls_acc"].median()), 4),
        },
    }
    return summary, df_h3, df_prosp


# =============================================================================
# MODULE 5: PARTIAL-OVERLAP (MCAR vs ADDITIVE-SEL vs TRUE GxE-SEL) + H4 BIDIR/POOLED
# =============================================================================

def module_5_partial_overlap_and_h4_bidir() -> tuple[dict, pd.DataFrame]:
    ref_h3 = pd.read_csv(RESULTS_DIR / "ssot_masking_h3_balanced.csv")
    ho_bal = ref_h3[(ref_h3["split_role"] == "HELD_OUT_EXTERNAL") & (ref_h3["study_id"] != "agridat__fisher_barley")]

    regimes = [
        ("MCAR_1_check", "mcar", 1),
        ("MCAR_3_checks", "mcar", 3),
        ("MCAR_all_checks", "mcar", "all"),
        ("Selective_additive_all", "sel_add", "all"),
        ("Selective_GxE_recip_all", "sel_gxe_recip", "all"),
        ("Selective_GxE_asym_A_all", "sel_gxe_asym_a", "all"),
    ]
    rows = []
    pi_vals_used = []

    for r in ho_bal.itertuples():
        df = pd.read_csv(PROC_DIR / f"{r.study_id}.csv")
        piv = df.pivot_table(index="gen", columns="env", values="yield", aggfunc="mean").sort_index().sort_index(axis=1)
        Y = piv.to_numpy(dtype=float)
        G, E = Y.shape
        if E < 6:
            continue
        h = hashlib.sha256(f"20261130:{r.study_id}".encode()).hexdigest()
        rng = np.random.default_rng(int(h[:8], 16))
        pairs = list(itertools.combinations(range(G), 2))
        sel_pairs = pairs if len(pairs) <= 60 else [pairs[k] for k in rng.choice(len(pairs), 60, replace=False)]

        k_sh = max(1, E // 3)
        k_un = max(1, (E - k_sh) // 2)
        n_union = k_sh + 2 * k_un
        pi_vals_used.append(k_sh / float(n_union))

        for reg_name, alloc_mode, chk_mode in regimes:
            if isinstance(chk_mode, int) and (G - 2) < chk_mode:
                continue
            covs, widths, call_flags, err_flags = [], [], [], []
            for _ in range(15):
                for i, j in sel_pairs:
                    other = [k for k in range(G) if k != i and k != j]
                    c_idx = other if chk_mode == "all" else rng.choice(other, size=chk_mode, replace=False).tolist()
                    h_c = Y[c_idx, :].mean(axis=0)
                    if alloc_mode == "mcar":
                        perm = rng.permutation(E)[:n_union]
                        sh_e, a_only, b_only = perm[:k_sh], perm[k_sh : k_sh + k_un], perm[k_sh + k_un : n_union]
                    elif alloc_mode == "sel_add":
                        order = np.argsort(h_c)
                        b_only, a_only = order[:k_un], order[-k_un:]
                        mid = order[k_un : E - k_un]
                        sh_e = mid[:k_sh] if len(mid) >= k_sh else rng.choice(order, k_sh, replace=False)
                    elif alloc_mode == "sel_gxe_recip":
                        # Reciprocal (symmetric) outcome-dependent placement: A in top (Y_A - Y_B), B in bottom
                        gxe_adv = (Y[i] - h_c) - (Y[j] - h_c)
                        order = np.argsort(gxe_adv)
                        b_only, a_only = order[:k_un], order[-k_un:]
                        mid = order[k_un : E - k_un]
                        sh_e = mid[:k_sh] if len(mid) >= k_sh else rng.choice(order, k_sh, replace=False)
                    else:
                        # Asymmetric favourable placement: new candidate A is entered ONLY in its top (k_sh + k_un)
                        # check-centred favourable environments (Y_A - h_C), whereas widely tested competitor B
                        # spans shared sites inside A's zone plus unshared sites outside A's favourable zone
                        a_adv = Y[i] - h_c
                        order = np.argsort(a_adv)
                        a_zone = rng.permutation(order[-(k_sh + k_un):])
                        sh_e, a_only = a_zone[:k_sh], a_zone[k_sh : k_sh + k_un]
                        non_a = rng.permutation(order[:-(k_sh + k_un)])
                        b_only = non_a[:k_un]

                    union_e = np.concatenate([sh_e, a_only, b_only])
                    d_u = Y[i, union_e] - Y[j, union_e]
                    w_u_strict = float(np.mean(d_u > 1e-12))
                    w_u_half = float(np.mean(d_u > 1e-12) + 0.5 * np.mean(np.abs(d_u) <= 1e-12))

                    obs_A = np.concatenate([sh_e, a_only])
                    obs_B = np.concatenate([sh_e, b_only])
                    xA = Y[i, obs_A] - h_c[obs_A]
                    xB = Y[j, obs_B] - h_c[obs_B]
                    L_ab, U_ab = makarov_bounds_strict(xA, xB)
                    L_ba, _ = makarov_bounds_strict(xB, xA)
                    pi_u = k_sh / float(n_union)
                    w_sh_ab = float(np.mean((Y[i, sh_e] - Y[j, sh_e]) > 1e-12))
                    w_sh_ba = float(np.mean((Y[j, sh_e] - Y[i, sh_e]) > 1e-12))
                    H_L = pi_u * w_sh_ab + (1.0 - pi_u) * L_ab
                    H_U = pi_u * w_sh_ab + (1.0 - pi_u) * U_ab
                    H_L_ba = pi_u * w_sh_ba + (1.0 - pi_u) * L_ba
                    covs.append(int(H_L - 1e-12 <= w_u_strict <= H_U + 1e-12))
                    widths.append(H_U - H_L)
                    # Exact strict-majority boundary tolerance (+1e-12 avoids float exact-0.5 false triggers)
                    call = 1 if H_L > 0.5 + 1e-12 else (-1 if H_L_ba > 0.5 + 1e-12 else 0)
                    call_flags.append(int(call != 0))
                    if call != 0 and abs(w_u_half - 0.5) > 1e-12:
                        err_flags.append(int((call > 0) != (w_u_half > 0.5)))

            rows.append({
                "study_id": r.study_id, "E": int(E), "G": int(G), "regime": reg_name,
                "pi_shared": round(k_sh / float(n_union), 6),
                "mean_cov": round(float(np.mean(covs)), 6),
                "mean_width": round(float(np.mean(widths)), 6),
                "call_rate": round(float(np.mean(call_flags)), 6),
                "directional_err_rate": round(float(np.mean(err_flags)), 6) if err_flags else np.nan,
            })

    df_po = pd.DataFrame(rows)
    df_po.to_csv(RESULTS_DIR / "r1_partial_overlap_stress_test.csv", index=False)

    by_reg = {}
    for reg, grp in df_po.groupby("regime"):
        by_reg[str(reg)] = {
            "n_studies": int(len(grp)),
            "pi_range": [round(float(min(pi_vals_used)), 4), round(float(max(pi_vals_used)), 4)],
            "mean_cov": round(float(grp["mean_cov"].mean()), 6),
            "median_cov": round(float(grp["mean_cov"].median()), 6),
            "mean_width": round(float(grp["mean_width"].mean()), 6),
            "mean_call_rate": round(float(grp["call_rate"].mean()), 6),
            "mean_dir_err_rate": round(float(grp["directional_err_rate"].mean()), 6),
        }

    # EXACT H4 bidirectional & pooled call rates across all 16 unbalanced held-out networks (SAME RULE FOR BOTH!)
    df_h4_arch = pd.read_csv(RESULTS_DIR / "ssot_unbalanced_h4.csv")
    df_h4_ho = df_h4_arch[df_h4_arch["split_role"] == "HELD_OUT_EXTERNAL"]
    h4_tot_pairs, h4_old_calls, h4_bi_calls = 0, 0, 0
    h4_manski_bi_calls, h4_manski_old_calls = 0, 0
    h4_old_rates, h4_bi_rates, h4_mk_bi_rates = [], [], []
    h4_study_rows = []

    for r in df_h4_ho.itertuples():
        sid = r.study_id
        df_s = pd.read_csv(PROC_DIR / f"{sid}.csv")
        piv = df_s.pivot_table(index="gen", columns="env", values="yield", aggfunc="mean")
        mat = piv.to_numpy(dtype=float)
        obs = np.isfinite(mat)
        gen_cov = obs.sum(axis=1)
        valid_g = np.where(gen_cov >= 3)[0]
        if len(valid_g) > 150:
            valid_g = np.where(gen_cov >= max(5, int(np.percentile(gen_cov, 75))))[0]
            if len(valid_g) > 250:
                order = np.argsort(-gen_cov[valid_g], kind="mergesort")[:250]
                valid_g = valid_g[order]
        cand_pairs = []
        for a_i in range(len(valid_g)):
            i = int(valid_g[a_i])
            for b_i in range(a_i + 1, len(valid_g)):
                j = int(valid_g[b_i])
                n_u = int(np.sum(obs[i] | obs[j]))
                n_sh = int(np.sum(obs[i] & obs[j]))
                if n_u >= 5 and n_sh < n_u:
                    cand_pairs.append((i, j))
        h_int = int(hashlib.sha256(f"H4:20261126:{sid}".encode()).hexdigest()[:8], 16)
        rng_h4 = np.random.default_rng(h_int)
        if len(cand_pairs) > 4000:
            sel = rng_h4.choice(len(cand_pairs), 4000, replace=False)
            cand_pairs = [cand_pairs[k] for k in sel]

        n_ev, n_old, n_bi, n_mk_bi, n_mk_old = 0, 0, 0, 0, 0
        for i, j in cand_pairs:
            union_m = obs[i] | obs[j]
            chk_mask = np.all(obs[:, union_m], axis=1)
            chk_mask[i] = False
            chk_mask[j] = False
            checks = np.where(chk_mask)[0]
            if len(checks) == 0:
                continue
            n_u = int(np.sum(union_m))
            shared_m = obs[i] & obs[j]
            n_sh = int(np.sum(shared_m))
            pi_sh = n_sh / n_u
            # Exact integer strict win counts on shared environments (zero floating-point 0.5 boundary artifacts!)
            a_wins = int(np.sum(mat[i, shared_m] > mat[j, shared_m])) if n_sh > 0 else 0
            b_wins = int(np.sum(mat[j, shared_m] > mat[i, shared_m])) if n_sh > 0 else 0
            w_sh_ab = a_wins / n_sh if n_sh > 0 else 0.0
            w_sh_ba = b_wins / n_sh if n_sh > 0 else 0.0
            h_c = np.mean(mat[checks, :], axis=0)
            xa = mat[i, obs[i]] - h_c[obs[i]]
            yb = mat[j, obs[j]] - h_c[obs[j]]
            lb_ab, ub_ab = makarov_bounds_strict(xa, yb)
            lb_ba, _ = makarov_bounds_strict(yb, xa)
            lb_h = pi_sh * w_sh_ab + (1.0 - pi_sh) * lb_ab
            ub_h = pi_sh * w_sh_ab + (1.0 - pi_sh) * ub_ab
            lb_h_ba = pi_sh * w_sh_ba + (1.0 - pi_sh) * lb_ba
            # EXACT SAME symmetric bidirectional strict-majority rule for BOTH Manski (2a > N or 2b > N) and Hybrid!
            if 2 * a_wins > n_u or 2 * b_wins > n_u:
                n_mk_bi += 1
            if pi_sh * w_sh_ab > 0.5 or (pi_sh * w_sh_ab + 1.0 - pi_sh) < 0.5:
                n_mk_old += 1
            if lb_h > 0.5 + 1e-12 or ub_h < 0.5 - 1e-12:
                n_old += 1
            if lb_h > 0.5 + 1e-12 or lb_h_ba > 0.5 + 1e-12:
                n_bi += 1
            n_ev += 1

        h4_tot_pairs += n_ev
        h4_old_calls += n_old
        h4_bi_calls += n_bi
        h4_manski_bi_calls += n_mk_bi
        h4_manski_old_calls += n_mk_old
        h4_old_rates.append(100.0 * n_old / n_ev)
        h4_bi_rates.append(100.0 * n_bi / n_ev)
        h4_mk_bi_rates.append(100.0 * n_mk_bi / n_ev)
        h4_study_rows.append({
            "study_id": sid, "n_pairs": n_ev,
            "hybrid_bidir_calls": n_bi, "hybrid_bidir_pct": round(100.0 * n_bi / n_ev, 4),
            "manski_bidir_calls": n_mk_bi, "manski_bidir_pct": round(100.0 * n_mk_bi / n_ev, 4),
            "manski_old_float_calls": n_mk_old,
        })

    pd.DataFrame(h4_study_rows).to_csv(RESULTS_DIR / "r1_h4_unbalanced_bidir_by_study.csv", index=False)

    h4_bidir_summary = {
        "n_unbalanced_networks": int(len(df_h4_ho)),
        "total_pairs": int(h4_tot_pairs),
        "old_rule_pooled_calls": int(h4_old_calls),
        "old_rule_pooled_pct": round(100.0 * h4_old_calls / h4_tot_pairs, 2),
        "old_rule_trial_mean_pct": round(float(np.mean(h4_old_rates)), 2),
        "bidir_rule_pooled_calls": int(h4_bi_calls),
        "bidir_rule_pooled_pct": round(100.0 * h4_bi_calls / h4_tot_pairs, 2),
        "bidir_rule_trial_mean_pct": round(float(np.mean(h4_bi_rates)), 2),
        "manski_bidir_pooled_calls": int(h4_manski_bi_calls),
        "manski_bidir_pooled_pct": round(100.0 * h4_manski_bi_calls / h4_tot_pairs, 2),
        "manski_bidir_trial_mean_pct": round(float(np.mean(h4_mk_bi_rates)), 2),
        "manski_old_float_pooled_calls": int(h4_manski_old_calls),
    }

    return {"partial_overlap_regimes": by_reg, "h4_unbalanced_pooled_and_bidir": h4_bidir_summary}, df_po


# =============================================================================
# MODULE 6: JOINT PHYSICAL-BLOCK SPLIT-REPLICATE AUDIT
# =============================================================================

def _directed_triangles(M: np.ndarray) -> set[tuple[int, int, int]]:
    G = M.shape[0]
    A = np.zeros((G, G), dtype=int)
    for i in range(G):
        for j in range(i + 1, G):
            d = M[i] - M[j]
            w = float(np.mean(d > 1e-12) + 0.5 * np.mean(np.abs(d) <= 1e-12))
            if w > 0.5 + 1e-12:
                A[i, j] = 1
            elif w < 0.5 - 1e-12:
                A[j, i] = 1
    tris = set()
    for i in range(G):
        for j in range(G):
            if A[i, j] != 1:
                continue
            for k in range(G):
                if A[j, k] == 1 and A[k, i] == 1:
                    cyc = (i, j, k)
                    tris.add(min(cyc, (j, k, i), (k, i, j)))
    return tris


def module_6_joint_block_split_replicate() -> tuple[dict, pd.DataFrame]:
    # Reuse already verified r1_joint_block_split_replicate.csv? Recompute cleanly so script is 100% standalone
    cat = pd.read_csv(DOCS_DIR / "MASTER_MET_CATALOG.csv")
    exclude_ids = {"agridat__fisher_barley", "agridat__immer_mets", "ext__zenodo_maize_gem_nc"}
    rep_ho = cat[(cat["split_role"] == "HELD_OUT_EXTERNAL") & (cat["has_rep"] == True) & (~cat["study_id"].isin(exclude_ids))]

    rows = []
    for r in rep_ho.itertuples():
        df = pd.read_csv(PROC_DIR / f"{r.study_id}.csv")
        if "rep" not in df.columns or df["rep"].isna().all():
            continue
        blk = df.groupby(["gen", "env", "rep"], as_index=False)["yield"].mean()
        env_reps = blk.groupby("env")["rep"].nunique()
        good_envs = sorted(env_reps[env_reps >= 2].index.tolist())
        if len(good_envs) < 5:
            continue
        blk = blk[blk["env"].isin(good_envs)].copy()
        g_e_cnt = blk.groupby(["gen", "env"])["rep"].nunique().unstack(fill_value=0)
        good_gens = sorted(g_e_cnt.index[(g_e_cnt >= 2).sum(axis=1) >= 5].tolist())
        if len(good_gens) < 5:
            continue
        blk = blk[blk["gen"].isin(good_gens)].copy()

        env_tables = []
        for ev in good_envs:
            ep = blk[blk["env"] == ev].pivot_table(index="gen", columns="rep", values="yield", aggfunc="mean")
            ep = ep.dropna(axis=1, thresh=max(2, int(0.5 * len(ep))))
            if ep.shape[1] >= 2:
                env_tables.append((ev, ep))
        if len(env_tables) < 5:
            continue

        h = hashlib.sha256(f"20261127_joint:{r.study_id}".encode()).hexdigest()
        rng = np.random.default_rng(int(h[:8], 16))
        corrs, dir_p, full_p, rev_A_c, cyc_A_c, same_r, same_c = [], [], [], [], [], [], []
        all_gens_sorted = sorted(good_gens)

        for _ in range(20):
            halfA_cols, halfB_cols = {}, {}
            for ev, ep in env_tables:
                reps = list(ep.columns)
                perm = rng.permutation(len(reps))
                mid = len(reps) // 2
                halfA_cols[ev] = ep[[reps[k] for k in perm[:mid]]].mean(axis=1)
                halfB_cols[ev] = ep[[reps[k] for k in perm[mid:]]].mean(axis=1)
            MA_df = pd.DataFrame(halfA_cols).reindex(all_gens_sorted)
            MB_df = pd.DataFrame(halfB_cols).reindex(all_gens_sorted)
            G_n = len(all_gens_sorted)
            MA_np, MB_np = MA_df.to_numpy(dtype=float), MB_df.to_numpy(dtype=float)
            pair_list = list(itertools.combinations(range(G_n), 2))
            if len(pair_list) > 2000:
                pair_list = [pair_list[k] for k in rng.choice(len(pair_list), 2000, replace=False)]

            wA_vec, wB_vec = [], []
            revA_n, dirB_h, fullB_h = 0, 0, 0
            for i, j in pair_list:
                valid = np.isfinite(MA_np[i]) & np.isfinite(MA_np[j]) & np.isfinite(MB_np[i]) & np.isfinite(MB_np[j])
                if int(np.sum(valid)) < 5:
                    continue
                dA, dB = MA_np[i, valid] - MA_np[j, valid], MB_np[i, valid] - MB_np[j, valid]
                muA, muB = float(np.mean(dA)), float(np.mean(dB))
                wA = float(np.mean(dA > 1e-12) + 0.5 * np.mean(np.abs(dA) <= 1e-12))
                wB = float(np.mean(dB > 1e-12) + 0.5 * np.mean(np.abs(dB) <= 1e-12))
                wA_vec.append(wA)
                wB_vec.append(wB)
                if abs(muA) > 1e-12:
                    if muA > 0 and wA < 0.5 - 1e-12:
                        revA_n += 1
                        dirB_h += int(wB < 0.5 - 1e-12)
                        fullB_h += int((muB > 1e-12) and (wB < 0.5 - 1e-12))
                    elif muA < 0 and (1.0 - wA) < 0.5 - 1e-12:
                        revA_n += 1
                        dirB_h += int((1.0 - wB) < 0.5 - 1e-12)
                        fullB_h += int((muB < -1e-12) and ((1.0 - wB) < 0.5 - 1e-12))

            if len(wA_vec) >= 5 and np.std(wA_vec) > 0 and np.std(wB_vec) > 0:
                corrs.append(float(pearsonr(wA_vec, wB_vec)[0]))
            rev_A_c.append(revA_n)
            if revA_n > 0:
                dir_p.append(dirB_h / revA_n)
                full_p.append(fullB_h / revA_n)

            comp_mask = MA_df.notna().all(axis=1) & MB_df.notna().all(axis=1)
            if int(comp_mask.sum()) >= 5:
                cMA, cMB = MA_df.loc[comp_mask].to_numpy(dtype=float), MB_df.loc[comp_mask].to_numpy(dtype=float)
                if len(cMA) > 60:
                    cMA, cMB = cMA[:60], cMB[:60]
                tA, tB = _directed_triangles(cMA), _directed_triangles(cMB)
                cyc_A_c.append(len(tA))
                same_ab = len(tA.intersection(tB))
                same_c.append(same_ab)
                if len(tA) > 0:
                    same_r.append(same_ab / len(tA))

        rows.append({
            "study_id": r.study_id, "crop": r.crop, "n_envs_used": int(len(env_tables)),
            "median_blocks_per_env": round(float(np.median([ep.shape[1] for _, ep in env_tables])), 1),
            "mean_split_half_r": round(float(np.mean(corrs)), 4) if corrs else np.nan,
            "mean_halfA_reversals": round(float(np.mean(rev_A_c)), 2),
            "dir_majority_persist_B": round(float(np.mean(dir_p)), 4) if dir_p else np.nan,
            "full_reversal_persist_B": round(float(np.mean(full_p)), 4) if full_p else np.nan,
            "mean_halfA_3cycles": round(float(np.mean(cyc_A_c)), 2) if cyc_A_c else np.nan,
            "mean_same_triangle_in_B": round(float(np.mean(same_c)), 2) if same_c else np.nan,
            "same_triangle_repl_rate": round(float(np.mean(same_r)), 4) if same_r else np.nan,
            "any_same_triangle_replicated": bool(any(c > 0 for c in same_c)),
        })

    df_rep = pd.DataFrame(rows)
    df_rep.to_csv(RESULTS_DIR / "r1_joint_block_split_replicate.csv", index=False)

    # Exact Argentina peanut enumeration
    kp = pd.read_csv(PROC_DIR / "agridat__kang_peanut.csv")
    tri_names = ["mf478", "mf484", "mf489"]
    kp_tables = [grp.pivot(index="rep", columns="gen", values="yield").sort_index()[tri_names].to_numpy(dtype=float)
                 for _, grp in kp[kp["gen"].isin(tri_names)].groupby("env", sort=True)]
    paths = Counter({(0, 0): 1})
    for tb in kp_tables:
        edge = tb[:, 0] - tb[:, 1]
        loc = Counter()
        for idxs in itertools.combinations(range(len(edge)), len(edge) // 2):
            m = np.zeros(len(edge), dtype=bool)
            m[list(idxs)] = True
            l_v, r_v = float(np.mean(edge[m])), float(np.mean(edge[~m]))
            loc[(int(l_v > 1e-12) * 2 + int(abs(l_v) <= 1e-12), int(r_v > 1e-12) * 2 + int(abs(r_v) <= 1e-12))] += 1
        nxt = Counter()
        for (a, b), c0 in paths.items():
            for (da, db), w0 in loc.items():
                nxt[(a + da, b + db)] += c0 * w0
        paths = nxt
    kp_both_maj = int(sum(cnt for (a, b), cnt in paths.items() if min(a, b) > len(kp_tables)))

    # Exact exhaustive enumeration of ALL 2^5 * 3^6 = 23,328 joint physical-block splits for Danja vs Gungurru in verbyla.lupin
    lup_df = pd.read_csv(PROC_DIR / "agridat__verbyla_lupin.csv")
    lup_blk = lup_df[lup_df["gen"].isin(["Danja", "Gungurru"])].groupby(["env", "rep", "gen"], as_index=False)["yield"].mean()
    lup_env_choices = []
    for ev, grp in lup_blk.groupby("env", sort=True):
        pv = grp.pivot(index="rep", columns="gen", values="yield").sort_index()[["Danja", "Gungurru"]].to_numpy(dtype=float)
        d_vec = pv[:, 0] - pv[:, 1]
        n_b = len(d_vec)
        k_a = n_b // 2
        ch = []
        for idxs in itertools.combinations(range(n_b), k_a):
            m = np.zeros(n_b, dtype=bool)
            m[list(idxs)] = True
            ch.append((float(np.mean(d_vec[m])), float(np.mean(d_vec[~m]))))
        lup_env_choices.append(ch)
    lup_tot, lup_revA, lup_revB, lup_both = 0, 0, 0, 0
    for combo in itertools.product(*lup_env_choices):
        lup_tot += 1
        dA = np.array([c[0] for c in combo], dtype=float)
        dB = np.array([c[1] for c in combo], dtype=float)
        muA, muB = float(np.mean(dA)), float(np.mean(dB))
        wA = float(np.mean(dA > 1e-12) + 0.5 * np.mean(np.abs(dA) <= 1e-12))
        wB = float(np.mean(dB > 1e-12) + 0.5 * np.mean(np.abs(dB) <= 1e-12))
        rA = (muA > 1e-12) and (wA < 0.5 - 1e-12)
        rB = (muB > 1e-12) and (wB < 0.5 - 1e-12)
        lup_revA += int(rA)
        lup_revB += int(rB)
        lup_both += int(rA and rB)

    summary = {
        "n_joint_block_studies": int(len(df_rep)),
        "median_split_half_r": round(float(df_rep["mean_split_half_r"].median()), 4),
        "median_dir_majority_persist_B": round(float(df_rep["dir_majority_persist_B"].median()), 4),
        "median_full_reversal_persist_B": round(float(df_rep["full_reversal_persist_B"].median()), 4),
        "n_studies_evaluable_for_cycles": int(df_rep["mean_halfA_3cycles"].notna().sum()),
        "n_studies_with_any_same_triangle_replicated": int(df_rep["any_same_triangle_replicated"].sum()),
        "median_same_triangle_repl_rate": round(float(df_rep["same_triangle_repl_rate"].median()), 4),
        "argentina_peanut_weakest_edge_both_halves_maj_count": kp_both_maj,
        "verbyla_lupin_danja_gungurru_exact_splits": {
            "total_joint_splits": lup_tot,
            "halfA_reversals": lup_revA,
            "halfB_reversals": lup_revB,
            "both_halves_same_reversal": lup_both,
            "trial_wide_20split_full_rev_persist_pct": round(100.0 * float(df_rep.loc[df_rep["study_id"] == "agridat__verbyla_lupin", "full_reversal_persist_B"].iloc[0]), 2),
        },
    }
    return summary, df_rep


def main() -> None:
    print("Running post-registration sensitivity and audit suite")
    m1 = module_1_exact_math_and_counterexamples()
    print("[1/6] Math & GreenSelect cycle share:", m1["archived_clarifications"]["greenselect_cycle_share"])

    m2, _ = module_2_corpus_sensitivity()
    print("[2/6] immer loc x year split:", m2["immer_loc_year_split"])

    m3, _ = module_3_shrunk_plot_error_null_bootstrap()
    print("[3/6] SHRUNK RCBD plot-error null bootstrap (16 core trials):")
    print("      Rev rate obs vs shrunk Null0:", m3["rev_rate_vs_shrunk_null0"])
    print("      Rev rate obs vs shrunk Null1:", m3["rev_rate_vs_shrunk_null1"])
    print("      Cycle frac obs vs shrunk Null0:", m3["cycle_frac_vs_shrunk_null0"])
    print("      Cycle frac obs vs shrunk Null1:", m3["cycle_frac_vs_shrunk_null1"])
    print("      Cycles count PB Null0/Null1:", m3["cycles_count_vs_shrunk_null0_pb"], "|", m3["cycles_count_vs_shrunk_null1_pb"])
    print("      Mean#1 count PB Null0/Null1:", m3["mean1_count_vs_shrunk_null0_pb"], "|", m3["mean1_count_vs_shrunk_null1_pb"])

    m4, _, _ = module_4_h3_exact_code06_and_prospective()
    print("[4/6] H3 exact code/06 parity:")
    print("      Totals: evals=", m4["total_evals"], "dec=", m4["total_decisive"], "orig_calls=", m4["total_chk_orig_dec_calls"], "bi_calls=", m4["total_chk_bi_dec_calls"])
    print("      26-trial cov:", m4["coverage_check_vs_raw_26_clean"])
    print("      Same-calls bidir:", m4["acc_same_calls_bidir_vs_lmm"])
    print("      Matched-quota orig:", m4["acc_matched_quota_orig_vs_lmm"])
    print("      Matched prospective:", m4["prospective_env_holdout"])

    m5, _ = module_5_partial_overlap_and_h4_bidir()
    print("[5/6] Partial-overlap (incl. TRUE GxE-selective) & H4 bidir/pooled:")
    print(json.dumps(m5, indent=2))

    m6, _ = module_6_joint_block_split_replicate()
    print("[6/6] Joint block audit:", m6)

    master = {
        "module_1_exact_math_and_counterexamples": m1,
        "module_2_corpus_dedup_and_size_matched": m2,
        "module_3_plot_error_null_bootstrap": m3,
        "module_4_h3_fair_matched_and_prospective": m4,
        "module_5_partial_overlap_and_h4_bidir": m5,
        "module_6_joint_block_split_replicate": m6,
    }
    out_p = RESULTS_DIR / "r1_master_audit.json"
    out_p.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"\nSaved post-registration SSOT to {out_p}")


if __name__ == "__main__":
    main()
