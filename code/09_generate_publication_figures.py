#!/usr/bin/env python3
"""
09_generate_publication_figures.py (Field Crops Research Publication Edition)
Generates 4 clean, neutral, publication-grade multi-panel figures (TrueType CID vector PDF
[fonttype=42] + 300 DPI PNG, 6.25-6.50 in width, colorblind-safe Okabe-Ito palette):
  - Figure 1: US White Corn 9-site case (Panel A), Cantelli-Gaussian geometry with exact
              54.09 pp max gap at z=0.213 (Panel B), and Empirical-Bayes variance-shrunk
              RCBD plot-error null bootstrap across 16 replicated trials (Panel C).
  - Figure 2: Argentina peanut cell-mean 3-cycle (Panel A), 2x2 Condorcet & exact
              Poisson-Binomial null-bootstrap comparison (Panel B), and exploratory
              genetic-to-interaction ratio vs. reversal association with clean outlier
              annotation (Panel C).
  - Figure 3: Within-trial Check-Anchored vs. Unanchored Makarov coverage across 28
              balanced trials (Panel A), E-bin finite-sample coverage with DKW note
              (Panel B), and fair Accuracy-Coverage curve + exact code/06 LMM parity
              same-calls/matched-quota benchmark (Panel C, y-axis capped at 100%).
  - Figure 4: Partial-overlap MCAR vs. additive- and GxE-selective allocation stress test
              (Panel A), 16 natively unbalanced networks with pair counts (Panel B), and
              joint physical-block split-replicate audit separating r, directional, &
              full-reversal persistence (Panel C).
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

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy.stats import norm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
PROC_DIR = PROJECT_ROOT / "data" / "processed" / "mets"
FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Global typography (TrueType CID PDF embedding + clean sans-serif >= 6.5 pt)
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})

# Colorblind-safe Okabe-Ito palette
C_NAVY = "#004488"
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_ORANGE = "#E69F00"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_GREY = "#666666"
C_LGREY = "#CCCCCC"
C_BEIGE = "#DDCC77"


def add_panel_label(ax, letter: str, x: float = -0.15, y: float = 1.12) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.5, fontweight="bold", va="top", ha="left", color="#000000")


def save_fig(fig, stem: str) -> None:
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved: {pdf_p.name} ({pdf_p.stat().st_size/1024:.1f} KB) & {png_p.name} ({png_p.stat().st_size/1024:.1f} KB)")


# =============================================================================
# FIGURE 1: US WHITE CORN (A), THEOREM 1 GEOMETRY (B), NULL BOOTSTRAP (C)
# =============================================================================

def make_figure_1(r1: dict, df_null: pd.DataFrame) -> None:
    corn = r1["module_1_exact_math_and_counterexamples"]["us_white_corn_exact"]
    c_gap = r1["module_1_exact_math_and_counterexamples"]["cantelli_max_gap"]

    # Collect display sample of held-out pairs (z_delta <= 2.5) from processed trials
    h125 = pd.read_csv(RESULTS_DIR / "ssot_study_level_h1_h2_h5.csv")
    ho = h125[(h125["split_role"] == "HELD_OUT_EXTERNAL") & (h125["n_distinct_mean_pairs"] > 0)]
    rng = np.random.default_rng(20261126)
    z_non, w_non, z_rev, w_rev = [], [], [], []
    for r in ho.itertuples():
        df = pd.read_csv(PROC_DIR / f"{r.study_id}.csv")
        piv = df.pivot_table(index="gen", columns="env", values="yield", aggfunc="mean")
        M = piv.to_numpy(dtype=float)
        G = M.shape[0]
        all_p = [(i, j) for i in range(G) for j in range(i + 1, G)]
        if len(all_p) > 250:
            idx = rng.choice(len(all_p), 250, replace=False)
            all_p = [all_p[k] for k in idx]
        for i, j in all_p:
            ok = np.isfinite(M[i]) & np.isfinite(M[j])
            if int(np.sum(ok)) < 5:
                continue
            d = M[i, ok] - M[j, ok]
            mu = float(np.mean(d))
            sd = float(np.std(d, ddof=0))
            if abs(mu) <= 1e-12 or sd <= 1e-12:
                continue
            if mu < 0:
                d = -d
                mu = -mu
            zd = mu / sd
            if zd > 2.5:
                continue
            wh = float(np.mean(d > 1e-12) + 0.5 * np.mean(np.abs(d) <= 1e-12))
            if wh < 0.5 - 1e-12:
                z_rev.append(zd)
                w_rev.append(wh)
            else:
                z_non.append(zd)
                w_non.append(wh)

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.35))
    fig.subplots_adjust(wspace=0.35, top=0.84, bottom=0.18, left=0.07, right=0.98)

    # --- Panel A: US White Corn 9-site differences ---
    ax = axes[0]
    add_panel_label(ax, "A", x=-0.20, y=1.14)
    site_items = list(corn["per_site_diffs"].items())  # sorted ascending
    labels = [s.replace(",", ", ") for s, _ in site_items]
    vals = [v for _, v in site_items]
    colors = [C_VERM if v < 0 else C_BLUE for v in vals]
    y_pos = np.arange(len(vals))
    ax.barh(y_pos, vals, color=colors, height=0.68, edgecolor="#222222", linewidth=0.5)
    ax.axvline(0.0, color="#222222", lw=0.8)
    ax.axvline(corn["mean_diff"], color=C_GREEN, ls="--", lw=1.3, label=f"Mean = +{corn['mean_diff']:.2f}")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=6.6)
    ax.set_xlabel("Yield diff.: Pioneer X1155FW − Pioneer 3394 (bu/ac)")
    ax.set_title("US white corn: Mean #1 loses 6/9 sites (cell means)", pad=8, fontsize=8.0)
    ax.set_xlim(-34, 41)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, edgecolor=C_LGREY, fontsize=6.5)

    # --- Panel B: Cantelli floor vs Gaussian curve ---
    ax = axes[1]
    add_panel_label(ax, "B", x=-0.16, y=1.14)
    ax.axhspan(0.0, 0.5, xmin=0.0, xmax=1.0 / 2.5, color="#FDEBD0", alpha=0.55, zorder=0)
    ax.scatter(z_non[:1800], w_non[:1800], s=6, alpha=0.22, color=C_BLUE, edgecolors="none", label="Non-reversed pairs", zorder=2)
    ax.scatter(z_rev[:1200], w_rev[:1200], s=9, alpha=0.45, marker="^", color=C_VERM, edgecolors="none", label="Reversed (W < 0.5)", zorder=3)
    zg = np.linspace(0.0, 2.5, 400)
    cant = (zg ** 2) / (1.0 + zg ** 2)
    gaus = norm.cdf(zg)
    ax.plot(zg, cant, color="#111111", lw=1.6, label=r"Cantelli $z_\Delta^2/(1+z_\Delta^2)$", zorder=5)
    ax.plot(zg, gaus, color=C_NAVY, lw=1.4, ls="--", label=r"Gaussian $\Phi(z_\Delta)$", zorder=5)
    ax.axvline(1.0, color=C_GREY, ls=":", lw=0.9)
    ax.axhline(0.5, color=C_GREY, ls=":", lw=0.9)
    # Mark exact max gap at z*=0.2131 with callout cleanly placed in open white space (zero overlap!)
    zs = c_gap["z_star"]
    y_bot = (zs ** 2) / (1.0 + zs ** 2)
    y_top = float(norm.cdf(zs))
    ax.annotate(
        "", xy=(zs, y_top), xytext=(zs, y_bot),
        arrowprops=dict(arrowstyle="<->", color="#111111", lw=1.1),
        zorder=6,
    )
    ax.annotate(
        f"Max gap: {c_gap['max_gap_pp']:.1f} pp\n(at z = {zs:.2f})",
        xy=(zs + 0.02, 0.14), xytext=(1.02, 0.10),
        ha="center", va="center", fontsize=6.0, color="#111111",
        arrowprops=dict(arrowstyle="->", color="#222222", lw=0.85, connectionstyle="arc3,rad=-0.06"),
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=C_LGREY, alpha=0.96),
        zorder=7,
    )
    ax.set_xlim(0.0, 2.5)
    ax.set_ylim(0.0, 1.03)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(r"Standardized mean advantage ($z_\Delta = \mu_\Delta / \sigma_\Delta$)")
    ax.set_ylabel("Pairwise half-tie win-rate W(A, B)")
    ax.set_title("Cantelli lower bound vs. Gaussian curve", pad=8)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor=C_LGREY, fontsize=6.2)

    # --- Panel C: Variance-shrunk RCBD plot-error null bootstrap across 16 core replicated trials ---
    ax = axes[2]
    add_panel_label(ax, "C", x=-0.16, y=1.14)
    df_core = df_null[df_null["cohort_role"] == "core_16"] if "cohort_role" in df_null.columns else df_null
    n0 = 100.0 * df_core["null0_shrunk_rev_rate"].to_numpy()
    n1 = 100.0 * df_core["null1_shrunk_rev_rate"].to_numpy()
    obs = 100.0 * df_core["obs_rev_rate"].to_numpy()
    xs = [0, 1, 2]
    data_list = [n0, n1, obs]
    cols_c = [C_GREY, C_ORANGE, C_BLUE]
    for i in range(len(obs)):
        ax.plot(xs, [n0[i], n1[i], obs[i]], color=C_LGREY, lw=0.7, alpha=0.75, zorder=1)
    for k, (vals_k, col_k) in enumerate(zip(data_list, cols_c)):
        jitter = rng.uniform(-0.07, 0.07, size=len(vals_k))
        ax.scatter(np.full(len(vals_k), k) + jitter, vals_k, s=22, color=col_k, edgecolor="#222222", linewidth=0.4, zorder=3)
        med = float(np.median(vals_k))
        ax.hlines(med, k - 0.22, k + 0.22, color="#111111", lw=1.8, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels(["Shrunk Null 0\n(no G×E)", "Shrunk Null 1\n(Rank-1 FW)", "Observed\nfield data"], fontsize=6.8)
    ax.set_ylabel("Pairwise reversal rate (%)")
    ax.set_ylim(-0.8, 29.0)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_title("Observed reversals vs. shrunk nulls (n = 16)", pad=8)
    m3 = r1["module_3_plot_error_null_bootstrap"]
    r0 = m3["rev_rate_vs_shrunk_null0"]
    r1n = m3["rev_rate_vs_shrunk_null1"]
    ax.text(
        0.03, 0.97,
        f"Obs. med. {100*r0['obs_median']:.1f}% ({r0['n_obs_gt_null']}/16 > null)\n"
        f"Null 0: {100*r0['null_median']:.1f}% (Wilc. P={r0['wilcoxon_two_sided_p']:.3f}; sign P={r0['sign_two_sided_p']:.2f})\n"
        f"Null 1: {100*r1n['null_median']:.1f}% (Wilc. P={r1n['wilcoxon_two_sided_p']:.3f}; sign P={r1n['sign_two_sided_p']:.2f})",
        transform=ax.transAxes, va="top", ha="left", fontsize=5.9,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=C_LGREY, alpha=0.93),
    )

    save_fig(fig, "Figure_1_Theorem1_Reversals")


# =============================================================================
# FIGURE 2: ARGENTINA PEANUT (A), 2x2 & NULL CYCLES (B), EXPLORATORY SNR (C)
# =============================================================================

def make_figure_2(r1: dict, df_null: pd.DataFrame) -> None:
    c22 = r1["module_1_exact_math_and_counterexamples"]["archived_clarifications"]["condorcet_2x2_40_complete"]
    m3 = r1["module_3_plot_error_null_bootstrap"]
    df_snr = pd.read_csv(RESULTS_DIR / "ssot_exploratory_snr_and_rank.csv")
    df_snr = df_snr[df_snr["split_role"] == "HELD_OUT_EXTERNAL"].copy()
    fig_ex = json.loads((RESULTS_DIR / "figure_panel_examples.json").read_text(encoding="utf-8"))
    cyc = fig_ex["figure_2a_peanut_cycle"]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.35))
    fig.subplots_adjust(wspace=0.35, top=0.84, bottom=0.18, left=0.06, right=0.98)

    # --- Panel A: Argentina peanut cell-mean 3-cycle ---
    ax = axes[0]
    add_panel_label(ax, "A", x=-0.10, y=1.14)
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(-0.05, 1.08)
    ax.axis("off")
    ax.set_title("Argentina peanut cell-mean 3-cycle (E = 15)", pad=8)

    nodes = {
        "top": (0.50, 0.87, f"{cyc['A']}\n(Mean: {cyc['mean_A']:.2f})", "#EBF5FB", C_BLUE),
        "br": (0.83, 0.22, f"{cyc['B']}\n(Mean #1: {cyc['mean_B']:.2f})", "#FDEDEC", C_VERM),
        "bl": (0.17, 0.22, f"{cyc['C']}\n(Mean: {cyc['mean_C']:.2f})", "#E8F8F5", C_GREEN),
    }
    for _, (nx, ny, lbl, fc, ec) in nodes.items():
        ax.text(
            nx, ny, lbl, ha="center", va="center", fontsize=7.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.36", facecolor=fc, edgecolor=ec, lw=1.2),
        )
    # Arrows: A->B (8/15), B->C (11/15), C->A (9/15)
    ax.annotate("", xy=(0.76, 0.35), xytext=(0.56, 0.74), arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.5", color="#222222", lw=1.3))
    ax.text(0.75, 0.58, "8/15\n(53%)", fontsize=6.7, fontweight="bold", ha="left", color=C_VERM)

    ax.annotate("", xy=(0.35, 0.22), xytext=(0.64, 0.22), arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.5", color="#222222", lw=1.3))
    ax.text(0.50, 0.12, "11/15 (73%)", fontsize=6.7, fontweight="bold", ha="center", color="#222222")

    ax.annotate("", xy=(0.43, 0.74), xytext=(0.23, 0.35), arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.5", color="#222222", lw=1.3))
    ax.text(0.24, 0.58, "9/15\n(60%)", fontsize=6.7, fontweight="bold", ha="right", color="#222222")

    ax.text(0.50, -0.02, "Cell-mean cycle only: 0 joint block splits\nkeep majority on both halves of 8/15 edge", ha="center", va="bottom", fontsize=6.2, style="italic", color=C_GREY)

    # --- Panel B: 2x2 Condorcet breakdown (40 panels) + Null comparison (16 rep trials) ---
    ax = axes[1]
    add_panel_label(ax, "B", x=-0.18, y=1.14)
    cats = [
        "Cycles &\nstrict CW",
        "Cycles &\nno CW",
        "No cycle &\nno CW",
        "Acyclic &\nstrict CW",
    ]
    cnts = [
        c22["cycles_AND_strict_CW"],
        c22["cycles_AND_no_strict_CW"],
        c22["no_cycles_AND_no_strict_CW"],
        c22["no_cycles_AND_strict_CW"],
    ]
    bar_cols = [C_ORANGE, C_VERM, C_BEIGE, C_BLUE]
    xp = np.arange(4)
    bars = ax.bar(xp, cnts, color=bar_cols, width=0.60, edgecolor="#222222", lw=0.6)
    for b, c in zip(bars, cnts):
        ax.text(b.get_x() + b.get_width() / 2.0, c + 0.4, f"{c}/40\n({100*c/40:.0f}%)", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(cats, fontsize=6.6)
    ax.set_ylabel("Number of complete panels (n = 40)")
    ax.set_ylim(0, 21.5)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_title("Cycle vs. Condorcet winner (CW) structure", pad=8)
    cpb = m3["cycles_count_vs_shrunk_null0_pb"]
    cfr = m3["cycle_frac_vs_shrunk_null0"]
    ax.text(
        0.50, 0.97,
        f"Shrunk plot-error null (n = 16 rep. trials):\n"
        f"Trials w/ cycles: {cpb['obs_k']}/16 vs. {cpb['expected']:.1f}/16 (PB P = {cpb['p_two_sided']:.2f})\n"
        f"Triangle frac.: {100*cfr['obs_median']:.2f}% vs. {100*cfr['null_median']:.2f}% (Wilc. P = {cfr['wilcoxon_two_sided_p']:.2f})",
        transform=ax.transAxes, ha="center", va="top", fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#F8F9F9", edgecolor=C_LGREY),
    )

    # --- Panel C: Exploratory genetic-to-interaction ratio vs reversal frequency ---
    ax = axes[2]
    add_panel_label(ax, "C", x=-0.16, y=1.14)
    has_c = df_snr["has_condorcet_cycle"].astype(bool)
    in_range = df_snr["snr_sigma_g_over_ge"] <= 1.35
    ax.scatter(
        df_snr.loc[(~has_c) & in_range, "snr_sigma_g_over_ge"],
        100.0 * df_snr.loc[(~has_c) & in_range, "reversal_rate"],
        s=28, color=C_BLUE, edgecolor="#222222", lw=0.5, label="Acyclic (n = 16)", zorder=3,
    )
    ax.scatter(
        df_snr.loc[has_c & in_range, "snr_sigma_g_over_ge"],
        100.0 * df_snr.loc[has_c & in_range, "reversal_rate"],
        s=32, marker="^", color=C_VERM, edgecolor="#222222", lw=0.5, label="With 3-cycles (n = 24)", zorder=3,
    )
    # Show single high-ratio outlier cleanly at right axis edge without squashing the other 39 trials
    out_df = df_snr.loc[~in_range]
    if len(out_df) > 0:
        out_x = float(out_df["snr_sigma_g_over_ge"].iloc[0])
        out_y = 100.0 * float(out_df["reversal_rate"].iloc[0])
        ax.scatter([1.31], [out_y], s=32, marker=">", color=C_BLUE, edgecolor="#222222", lw=0.6, zorder=4)
        ax.annotate(
            f"1 trial at {out_x:.2f}\n(0% rev., acyclic)",
            xy=(1.30, out_y + 0.3), xytext=(1.12, 3.0),
            ha="center", va="bottom", fontsize=5.6, color=C_GREY,
            arrowprops=dict(arrowstyle="->", color=C_GREY, lw=0.8),
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=C_LGREY, alpha=0.92),
        )
    ax.set_xlim(-0.05, 1.36)
    ax.set_ylim(-1.2, 24.5)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0, 1.25])
    ax.set_xlabel(r"Genetic-to-interaction ratio ($\hat{\sigma}_g / \hat{\sigma}_{ge}$, exploratory)")
    ax.set_ylabel("Pairwise reversal rate (%)")
    ax.set_title("Genetic-to-interaction ratio vs. reversals", pad=8)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=C_LGREY, fontsize=6.2)
    ax.text(
        0.96, 0.72,
        "Exploratory Spearman\n(all n = 40)\n" + r"$\rho = -0.61$" + "\n" + r"$P = 2.9 \times 10^{-5}$",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.1,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=C_LGREY),
    )

    save_fig(fig, "Figure_2_Theorem3_Condorcet")


# =============================================================================
# FIGURE 3: CHECK-ANCHORED COVERAGE (A), E-BIN SCALING (B), FAIR ACC-COV CURVE (C)
# =============================================================================

def make_figure_3(r1: dict, df_h3: pd.DataFrame) -> None:
    m4 = r1["module_4_h3_fair_matched_and_prospective"]
    escl = json.loads((RESULTS_DIR / "ssot_exploratory_diagnostics.json").read_text(encoding="utf-8"))["e_scaling_held_out_h3"]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.45))
    fig.subplots_adjust(wspace=0.35, top=0.80, bottom=0.18, left=0.07, right=0.98)

    # --- Panel A: Raw vs Check-Anchored empirical coverage ---
    ax = axes[0]
    add_panel_label(ax, "A", x=-0.18, y=1.18)
    sc = ax.scatter(
        100.0 * df_h3["cov_raw"], 100.0 * df_h3["cov_check"],
        c=df_h3["E"], cmap="viridis", vmin=5, vmax=55, s=34, edgecolor="#222222", lw=0.45, zorder=3,
    )
    ax.plot([20, 100], [20, 100], ls="--", color=C_GREY, lw=0.9, zorder=1)
    ax.set_xlim(22, 102)
    ax.set_ylim(22, 102)
    ax.set_xticks([20, 40, 60, 80, 100])
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_xlabel("Unanchored Makarov coverage (%)")
    ax.set_ylabel("Check-anchored coverage (%)")
    ax.set_title("Within-trial coverage of strict win-rate", pad=22)
    cax = ax.inset_axes([0.08, 1.04, 0.84, 0.055])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_ticks([5, 15, 30, 55])
    cb.ax.tick_params(labelsize=6.2, pad=1)
    cb.set_label("Environments (E)", fontsize=6.4, labelpad=1)
    ax.text(
        0.96, 0.06,
        "Coverage: 58.3% → 70.0% (28/28)\n" + r"2-sided $P = 7.45 \times 10^{-9}$" + "\nWidth: 0.353 → 0.304 (25/28)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=5.9,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=C_LGREY, alpha=0.93),
    )

    # --- Panel B: Finite-sample coverage by E bin + DKW note ---
    ax = axes[1]
    add_panel_label(ax, "B", x=-0.16, y=1.18)
    ax.scatter(df_h3["E"], 100.0 * df_h3["cov_raw"], s=20, marker="s", color=C_GREY, alpha=0.55, label="Unanchored plug-in")
    ax.scatter(df_h3["E"], 100.0 * df_h3["cov_check"], s=26, color=C_BLUE, edgecolor="#222222", lw=0.35, label="Check-anchored plug-in")
    bin_x = [7.0, 12.0, 26.0]
    raw_means = [100.0 * b["mean_cov_raw"] for b in escl["bins"]]
    chk_means = [100.0 * b["mean_cov_check"] for b in escl["bins"]]
    ax.plot(bin_x, raw_means, ls="--", color=C_GREY, lw=1.3)
    ax.plot(bin_x, chk_means, ls="-", color=C_NAVY, lw=1.6)
    ax.axvline(15.0, color=C_GREEN, ls=":", lw=1.0)
    lbl_pos = [(7.0, 84.5), (11.2, 92.5), (27.0, 99.5)]
    for (bx, ly), cm, ns in zip(lbl_pos, chk_means, [16, 5, 7]):
        ax.text(
            bx, ly, f"{cm:.1f}% (n={ns})", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_NAVY,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85),
        )
    ax.set_xscale("log")
    ax.set_xticks([5, 7, 10, 15, 25, 55])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_ylim(22, 111)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_xlabel("Trial environments E (log scale)")
    ax.set_ylabel("Plug-in empirical coverage (%)")
    ax.set_title("Sample-size scaling (exploratory bins)", pad=22)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C_LGREY, fontsize=6.0)
    ax.text(
        0.03, 0.97,
        "DKW (α=0.05): 100% cov.\n98.8% collapse to [0,1]",
        transform=ax.transAxes, ha="left", va="top", fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FEF9E7", edgecolor=C_ORANGE, alpha=0.92),
    )

    # --- Panel C: FAIR Accuracy-Coverage curve + exact code/06 LMM Same-calls & Matched-quota ---
    ax = axes[2]
    add_panel_label(ax, "C", x=-0.16, y=1.18)
    curve = m4["accuracy_coverage_curve"]
    qs = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    lmm_y = [100.0 * curve[f"{q}pct"]["lmm_median_acc"] for q in qs]
    chk_y = [100.0 * curve[f"{q}pct"]["chk_mid_median_acc"] for q in qs]
    ax.plot(qs, lmm_y, "-o", ms=3.8, color=C_NAVY, lw=1.5, label="Additive Gaussian MoM")
    ax.plot(qs, chk_y, "--s", ms=3.5, color=C_ORANGE, lw=1.3, label="Check-Makarov margin")
    call_pct_med = 100.0 * float(df_h3["chk_bi_call_rate"].median())
    same_bi = m4["acc_same_calls_bidir_vs_lmm"]
    quota_bi = m4["acc_matched_quota_bidir_vs_lmm"]
    chk_acc_med = 100.0 * same_bi["med_a"]
    ax.scatter(
        [call_pct_med], [chk_acc_med], s=65, marker="*", color=C_VERM,
        edgecolor="#111111", lw=0.5, zorder=6, label="Bidir. calls (L > 0.5)",
    )
    ax.set_xlim(5, 105)
    ax.set_ylim(75, 101.8)
    ax.set_yticks([75, 80, 85, 90, 95, 100])
    ax.set_xlabel("Proportion of decisive pairs called (%)")
    ax.set_ylabel("Median directional accuracy (%)")
    ax.set_title("Matched-coverage directional accuracy", pad=22)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=C_LGREY, fontsize=5.8)
    ax.text(
        0.98, 0.97,
        f"Exact same {m4['total_chk_bi_dec_calls']:,} calls:\n"
        f"Check {100*same_bi['med_a']:.1f}% vs LMM {100*same_bi['med_b']:.1f}%\n"
        f"({same_bi['wins_ties_losses'][0]}W/{same_bi['wins_ties_losses'][1]}T/{same_bi['wins_ties_losses'][2]}L, P={same_bi['two_sided_sign_p']:.2f})\n"
        f"Matched quota (top-k):\n"
        f"{100*quota_bi['med_a']:.1f}% vs {100*quota_bi['med_b']:.1f}% (P={quota_bi['two_sided_sign_p']:.3f})",
        transform=ax.transAxes, ha="right", va="top", fontsize=5.4,
        bbox=dict(boxstyle="round,pad=0.21", facecolor="white", edgecolor=C_LGREY, alpha=0.95),
    )

    save_fig(fig, "Figure_3_Theorem2_Masking_H3")


# =============================================================================
# FIGURE 4: PARTIAL OVERLAP STRESS TEST (A), 16 UNBALANCED NETWORKS (B), BLOCK AUDIT (C)
# =============================================================================

def make_figure_4(r1: dict, df_po: pd.DataFrame, df_rep: pd.DataFrame) -> None:
    df_h4 = pd.read_csv(RESULTS_DIR / "ssot_unbalanced_h4.csv")
    df_h4 = df_h4[df_h4["split_role"] == "HELD_OUT_EXTERNAL"].sort_values("mean_manski_width", ascending=True).copy()

    # Exact clean geographical / study labels (fixing Australia -> California wheat!)
    name_map = {
        "agridat__buntaran_wheat": "Sweden wheat",
        "agridat__ortiz_tomato_yield": "Latin Am. tomato",
        "agridat__perry_springwheat": "Australia wheat",
        "agridat__verbyla_lupin": "Australia lupin",
        "ext__dryad_greenselect_forage": "GreenSelect forage",
        "ext__zenodo_fababean_profaba": "ProFaba faba bean",
        "ext__zenodo_sweetpotato_stab": "Sweet potato",
        "agridat__belamkar_augmented": "Nebraska wheat",
        "agridat__digby_jointregression": "UK wheat (Digby)",
        "agridat__lin_unbalanced": "Canada barley",
        "agridat__edwards_oats": "US oats",
        "ext__dryad_soybean_inbred": "Brazil soybean",
        "agridat__tesfaye_millet": "Ethiopia millet",
        "agridat__denis_missing": "Unspecified cereal",
        "agridat__george_wheat": "California wheat",
        "agridat__barrero_maize": "Texas maize",
        "ext__zenodo_wheat_lowinput": "Swiss low-input wheat",
        "agridat__minnesota_barley_yield": "Minnesota barley",
        "ext__zenodo_maize_gem_ia": "GEM Iowa maize",
        "ext__zenodo_maize_gem_nc": "GEM NC maize",
    }

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.85), gridspec_kw={"width_ratios": [1.0, 1.35, 0.95]})
    fig.subplots_adjust(wspace=0.44, top=0.84, bottom=0.19, left=0.06, right=0.98)

    # --- Panel A: Full 0-100% honest dot plot of Coverage AND Directional Error across 6 regimes ---
    ax = axes[0]
    add_panel_label(ax, "A", x=-0.22, y=1.13)
    m5 = r1["module_5_partial_overlap_and_h4_bidir"]["partial_overlap_regimes"]
    reg_order = [
        ("MCAR_1_check", "MCAR\n1 chk"),
        ("MCAR_3_checks", "MCAR\n3 chks"),
        ("MCAR_all_checks", "MCAR\nall"),
        ("Selective_additive_all", "Sel.\nadd."),
        ("Selective_GxE_recip_all", "Sel. G×E\nrecip."),
        ("Selective_GxE_asym_A_all", "Sel. G×E\nasym. A"),
    ]
    xp = np.arange(len(reg_order))
    cov_vals = [100.0 * m5[k]["mean_cov"] for k, _ in reg_order]
    err_vals = [100.0 * m5[k]["mean_dir_err_rate"] for k, _ in reg_order]
    ax.vlines(xp, err_vals, cov_vals, color=C_LGREY, lw=1.0, zorder=1)
    ax.scatter(xp, cov_vals, s=44, color=C_NAVY, edgecolor="#111111", lw=0.5, label="Union coverage (%)", zorder=4)
    ax.scatter(xp, err_vals, s=38, marker="D", color=C_VERM, edgecolor="#111111", lw=0.5, label="Dir. error (%)", zorder=4)
    for x0, cv, ev in zip(xp, cov_vals, err_vals):
        ax.text(x0, cv + 3.8, f"{cv:.1f}%", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=C_NAVY)
        ax.text(x0, ev + 3.4, f"{ev:.1f}%", ha="center", va="bottom", fontsize=5.3, color=C_VERM)
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in reg_order], fontsize=5.8)
    ax.set_xlim(-0.55, len(reg_order) - 0.45)
    ax.set_ylim(-2, 112)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Partial-overlap stress test (π ≈ 1/3, n = 26)", pad=10)
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.50, 1.005), ncol=2,
        frameon=True, facecolor="white", edgecolor=C_LGREY,
        fontsize=5.5, handletextpad=0.25, columnspacing=0.65, borderpad=0.28,
    )

    # --- Panel B: 16 natively unbalanced networks with exact pair counts ---
    ax = axes[1]
    add_panel_label(ax, "B", x=-0.26, y=1.13)
    y_idx = np.arange(len(df_h4))
    ax.hlines(y_idx, df_h4["mean_hybrid_width"], df_h4["mean_manski_width"], color=C_LGREY, lw=1.4, zorder=1)
    ax.scatter(df_h4["mean_manski_width"], y_idx, s=22, marker="s", color=C_GREY, label="Manski worst-case", zorder=3)
    ax.scatter(df_h4["mean_hybrid_width"], y_idx, s=26, color=C_BLUE, edgecolor="#222222", lw=0.4, label="Hybrid check-anchored", zorder=4)
    y_lbls = [
        f"{name_map.get(r.study_id, r.study_id)} (n={int(r.n_unbalanced_pairs_evaluated):,})"
        for r in df_h4.itertuples()
    ]
    ax.set_yticks(y_idx)
    ax.set_yticklabels(y_lbls, fontsize=6.1)
    ax.set_xlim(-0.02, 1.05)
    ax.set_xlabel("Mean win-rate interval width (conditional on exchangeability)")
    ax.set_title("63.4% median width reduction across 16 trials", pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=C_LGREY, fontsize=6.0)

    # --- Panel C: Joint physical-block split-replicate audit (20 trials) ---
    ax = axes[2]
    add_panel_label(ax, "C", x=-0.20, y=1.13)
    rng = np.random.default_rng(20261127)
    s_r = df_rep["mean_split_half_r"].dropna().to_numpy()
    s_dir = df_rep["dir_majority_persist_B"].dropna().to_numpy()
    s_full = df_rep["full_reversal_persist_B"].dropna().to_numpy()
    meds = []
    for k, (arr, col, lbl) in enumerate([
        (s_r, C_BLUE, "Win-rate r"),
        (s_dir, C_ORANGE, "W_B < 0.5"),
        (s_full, C_VERM, "Full reversal"),
    ]):
        jit = rng.uniform(-0.11, 0.11, size=len(arr))
        ax.scatter(np.full(len(arr), k) + jit, arr, s=22, color=col, edgecolor="#222222", lw=0.4, zorder=3)
        med = float(np.median(arr))
        meds.append(med)
        ax.hlines(med, k - 0.25, k + 0.25, color="#111111", lw=1.8, zorder=4)
    ax.axhline(0.5, color=C_GREY, ls=":", lw=0.9)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([
        f"Win-rate\ncorr. (r)\n(med. {meds[0]:.2f})",
        f"Half-B\nW < 0.5\n(med. {meds[1]:.2f})",
        f"Full rev.\nreplicated\n(med. {meds[2]:.2f})",
    ], fontsize=6.4)
    ax.set_ylim(-0.05, 1.06)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Joint block split-half metric")
    ax.set_title("Joint physical-block replication (n = 20)", pad=10)

    save_fig(fig, "Figure_4_Unbalanced_H4_and_Replicates")


def main() -> None:
    r1 = json.loads((RESULTS_DIR / "r1_master_audit.json").read_text(encoding="utf-8"))
    df_null = pd.read_csv(RESULTS_DIR / "r1_null_bootstrap_replicated.csv")
    df_h3 = pd.read_csv(RESULTS_DIR / "r1_h3_fair_matched_and_dkw.csv")
    df_po = pd.read_csv(RESULTS_DIR / "r1_partial_overlap_stress_test.csv")
    df_rep = pd.read_csv(RESULTS_DIR / "r1_joint_block_split_replicate.csv")

    make_figure_1(r1, df_null)
    make_figure_2(r1, df_null)
    make_figure_3(r1, df_h3)
    make_figure_4(r1, df_po, df_rep)
    print("All 4 publication figures generated cleanly.")


if __name__ == "__main__":
    main()
