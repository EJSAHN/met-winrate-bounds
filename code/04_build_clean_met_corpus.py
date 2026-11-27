#!/usr/bin/env python3
"""
04_build_clean_met_corpus.py
Builds the clean, deduplicated, standardized Multi-Environment Trial (MET) corpus in
data/processed/mets/<safe_id>.csv with unified columns: [env, gen, rep, yield].

Strict pre-analysis hygiene:
  - Reads every agridat .Rd file to flag and exclude simulated, fictitious, synthetic,
    or genotype-centered (zero-mean) datasets.
  - Deduplicates identical datasets across repositories (e.g., george.wheat vs George_et_al_2019.csv).
  - Standardizes verified modern Zenodo CC-BY & Dryad-on-Zenodo CC0 crop METs.
  - Assigns exactly 3 structurally diverse PILOT studies; all remaining studies are marked
    HELD_OUT_EXTERNAL.
  - Computes ZERO outcome statistics (no win-rates, no reversals, no Condorcet cycles, no bounds).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AGRIDAT_DATA = PROJECT_ROOT / "data" / "raw" / "agridat" / "data"
AGRIDAT_MAN = PROJECT_ROOT / "data" / "raw" / "agridat" / "man"
EXT_DIR = PROJECT_ROOT / "data" / "raw" / "external_mets"
OUT_METS_DIR = PROJECT_ROOT / "data" / "processed" / "mets"
DOCS_DIR = PROJECT_ROOT / "docs"
OUT_METS_DIR.mkdir(parents=True, exist_ok=True)

PILOT_IDS = {
    "agridat__shafii_rapeseed",   # Pilot 1: Balanced, replicated (G=6, E=27, 4 reps)
    "agridat__crossa_wheat",      # Pilot 2: Balanced, large GxE (G=18, E=25)
    "agridat__adugna_sorghum",    # Pilot 3: Unbalanced, check-anchored sorghum (G=28, E=13, 79.4%)
}

RED_FLAG_PATTERNS = [
    r"\bsimulated\b",
    r"\bfictitious\b",
    r"\bsynthetic\b",
    r"\bgenotype-centered\b",
    r"\bmean zero\b",
    r"\bdouble[- ]centered\b",
    r"\bhypothetical\b",
]


def safe_id(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", raw).strip("_")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_agridat_table(txt_path: Path) -> pd.DataFrame | None:
    for kwargs in (
        {"sep": "\t", "quotechar": '"'},
        {"sep": r"\s+", "engine": "python", "quotechar": '"'},
        {"sep": ",", "quotechar": '"'},
    ):
        try:
            df = pd.read_csv(txt_path, **kwargs)
            if df.shape[1] >= 3 and len(df) >= 10:
                df.columns = [str(c).strip().strip('"').strip("'") for c in df.columns]
                return df
        except Exception:
            continue
    return None


def parse_rd_full(stem: str) -> dict:
    p = AGRIDAT_MAN / f"{stem}.Rd"
    if not p.exists():
        prefix = ".".join(stem.split(".")[:2])
        cands = sorted(AGRIDAT_MAN.glob(f"{prefix}*.Rd"))
        if not cands:
            cands = sorted(AGRIDAT_MAN.glob(f"{stem.split('.')[0]}*.Rd"))
        p = cands[0] if cands else p
    title, source, txt = "", "", ""
    flags = []
    if p.exists():
        txt = p.read_text(encoding="utf-8", errors="ignore")
        mt = re.search(r"\\title\{([^}]+)\}", txt, re.DOTALL)
        if mt:
            title = " ".join(mt.group(1).split())
        ms = re.search(r"\\source\{(.*?)\n\}", txt, re.DOTALL)
        if ms:
            source = " ".join(ms.group(1).split())[:300]
        # Scan only title/description/details/source (not examples comments)
        pre_ex = txt.split(r"\examples")[0]
        for pat in RED_FLAG_PATTERNS:
            if re.search(pat, pre_ex, re.IGNORECASE):
                flags.append(pat.strip(r"\b"))
    return {"title": title, "source": source, "rd_file": p.name if p.exists() else "", "flags": flags}


def infer_crop(stem: str, title: str) -> str:
    text = f"{stem} {title}".lower()
    mapping = [
        ("winterwheat", "wheat"), ("springwheat", "wheat"), ("wheat", "wheat"),
        ("maize", "maize"), ("corn", "maize"),
        ("barley", "barley"), ("rice", "rice"),
        ("soybean", "soybean"), ("soy", "soybean"),
        ("sorghum", "sorghum"), ("oats", "oats"), ("oat", "oats"),
        ("potato", "potato"), ("rapeseed", "rapeseed"), ("rape", "rapeseed"),
        ("lupin", "lupin"), ("cotton", "cotton"), ("sugarcane", "sugarcane"),
        ("millet", "millet"), ("groundnut", "groundnut"), ("peanut", "groundnut"),
        ("triticale", "triticale"), ("cucumber", "cucumber"), ("tomato", "tomato"),
        ("faba", "fababean"), ("bean", "bean"), ("cowpea", "cowpea"),
        ("ryegrass", "forage_grass"), ("cocksfoot", "forage_grass"), ("alfalfa", "alfalfa"),
        ("forage", "forage_grass"), ("sweetpotato", "sweetpotato"),
    ]
    for kw, lab in mapping:
        if kw in text:
            return lab
    return "other"


def structural_record(
    study_id: str,
    original_name: str,
    cohort: str,
    repository: str,
    doi_or_ref: str,
    license_str: str,
    crop: str,
    df_std: pd.DataFrame,
    title: str,
    source_citation: str,
) -> dict | None:
    df_std = df_std.copy()
    df_std["env"] = df_std["env"].astype(str).str.strip()
    df_std["gen"] = df_std["gen"].astype(str).str.strip()
    df_std["yield"] = pd.to_numeric(df_std["yield"], errors="coerce")
    df_std = df_std.dropna(subset=["env", "gen", "yield"])
    df_std = df_std[(df_std["env"] != "") & (df_std["gen"] != "") & np.isfinite(df_std["yield"])]

    n_gen = int(df_std["gen"].nunique())
    n_env = int(df_std["env"].nunique())
    if n_gen < 5 or n_env < 5:
        return None

    # Check if centered / non-positive scale (e.g., negative yields from double-centering)
    min_y = float(df_std["yield"].min())
    if min_y < 0.0:
        return None

    # Cell-level structural stats (ZERO yield outcome stats!)
    cell_counts = df_std.groupby(["gen", "env"]).size()
    n_cells = int(len(cell_counts))
    completeness = n_cells / float(n_gen * n_env)
    mean_obs = float(cell_counts.mean())
    has_rep = bool((df_std["rep"].astype(str).str.strip() != "").any() and mean_obs > 1.05)

    # Connectivity & check coverage (pure incidence matrix structure!)
    ge_cov = df_std.groupby("gen")["env"].nunique()
    n_full_checks = int((ge_cov == n_env).sum())
    n_80_checks = int((ge_cov >= 0.80 * n_env).sum())
    n_50_checks = int((ge_cov >= 0.50 * n_env).sum())

    # Save standardized CSV
    out_csv = OUT_METS_DIR / f"{study_id}.csv"
    df_std[["env", "gen", "rep", "yield"]].to_csv(out_csv, index=False, encoding="utf-8")

    return {
        "study_id": study_id,
        "original_name": original_name,
        "split_role": "PILOT" if study_id in PILOT_IDS else "HELD_OUT_EXTERNAL",
        "cohort": cohort,
        "repository": repository,
        "doi_or_ref": doi_or_ref,
        "license": license_str,
        "crop": crop,
        "n_obs": int(len(df_std)),
        "n_gen": n_gen,
        "n_env": n_env,
        "n_cells": n_cells,
        "completeness": round(completeness, 4),
        "design_class": "balanced" if completeness >= 0.999 else "unbalanced",
        "has_rep": has_rep,
        "mean_obs_per_cell": round(mean_obs, 2),
        "n_full_checks": n_full_checks,
        "n_80pct_checks": n_80_checks,
        "n_50pct_checks": n_50_checks,
        "max_gen_env_cov": round(float(ge_cov.max() / n_env), 4),
        "processed_sha256": sha256_file(out_csv),
        "title": title,
        "source_citation": source_citation,
    }


def process_agridat() -> tuple[list[dict], list[dict]]:
    kept, excluded = [], []
    for txt_path in sorted(AGRIDAT_DATA.glob("*.txt")):
        stem = txt_path.stem
        if "uniformity" in stem:
            continue
        df = read_agridat_table(txt_path)
        if df is None:
            continue
        low_map = {c.lower(): c for c in df.columns}
        meta = parse_rd_full(stem)
        low_title = meta["title"].lower()

        if any(bad in low_title for bad in ("pig", "lamb", "sheep", "cattle", "cow", "chicken", "broiler", "milk", "feedlot", "egg", "arthropod", "worm", "insect", "nematode")):
            continue

        gen_col = next((low_map[c] for c in ("gen", "genotype", "variety", "var", "cultivar", "hybrid", "entry", "line", "clone") if c in low_map), None)
        yield_col = next((low_map[c] for c in ("yield", "grain", "yld", "drymatter", "weight", "biomass", "tuber") if c in low_map), None)
        if not gen_col or not yield_col:
            continue

        env_cols = []
        if "env" in low_map:
            env_cols = [low_map["env"]]
        elif "eid" in low_map:
            env_cols = [low_map["eid"]]
        else:
            for cand in ("loc", "location", "site", "county", "place", "state", "region", "center", "station", "trial", "farm"):
                if cand in low_map:
                    env_cols.append(low_map[cand])
                    break
            for cand in ("year", "yr", "season"):
                if cand in low_map:
                    env_cols.append(low_map[cand])
                    break
        if not env_cols:
            continue

        rep_col = next((low_map[c] for c in ("rep", "block", "blk", "replicate", "iblock") if c in low_map), None)

        if meta["flags"]:
            excluded.append({"study": f"agridat::{stem}", "reason": f"Rd red-flag: {meta['flags']}", "title": meta["title"]})
            continue

        env_s = df[env_cols[0]].astype(str).str.strip().str.strip('"') if len(env_cols) == 1 else df[env_cols].astype(str).agg("_".join, axis=1)
        rep_s = df[rep_col].astype(str).str.strip() if rep_col else pd.Series([""] * len(df))
        df_std = pd.DataFrame({
            "env": env_s,
            "gen": df[gen_col].astype(str).str.strip().str.strip('"'),
            "rep": rep_s,
            "yield": pd.to_numeric(df[yield_col], errors="coerce"),
        })

        sid = safe_id(f"agridat__{stem}")
        rec = structural_record(
            study_id=sid,
            original_name=f"agridat::{stem}",
            cohort="agridat_v1.27",
            repository="CRAN/GitHub kwstat/agridat",
            doi_or_ref="https://github.com/kwstat/agridat (v1.27)",
            license_str="MIT",
            crop=infer_crop(stem, meta["title"]),
            df_std=df_std,
            title=meta["title"],
            source_citation=meta["source"],
        )
        if rec is None:
            # Check if excluded because negative yields or small dims
            if df_std["yield"].notna().sum() >= 25 and df_std["gen"].nunique() >= 5 and df_std["env"].nunique() >= 5:
                excluded.append({"study": f"agridat::{stem}", "reason": "Negative/centered yield scale", "title": meta["title"]})
        else:
            kept.append(rec)
    return kept, excluded


def process_modern_external() -> tuple[list[dict], list[dict]]:
    kept, excluded = [], []

    # 0) Explicitly record deduplication of George_et_al_2019.csv (= agridat::george.wheat)
    excluded.append({
        "study": "dryad::bf8rt6b (George_et_al_2019.csv)",
        "reason": "Exact duplicate of agridat::george.wheat (retained once under agridat__george_wheat)",
        "title": "Quantifying genotype x environment effects in long-term common wheat yield trials",
    })

    # 1) Dryad 10.5061/dryad.51s498d — Early soybean inbred lines
    p = EXT_DIR / "dryad_soybean_inbred" / "field_data.txt"
    if p.exists():
        df = pd.read_csv(p, sep=r"\s+", engine="python")
        if df.shape[1] == 1:
            df = pd.read_csv(p, sep="\t")
        df_std = pd.DataFrame({
            "env": df["ENV"],
            "gen": df["LINE"],
            "rep": df["BLOCK"],
            "yield": pd.to_numeric(df["YIELD"], errors="coerce"),
        })
        rec = structural_record(
            study_id="ext__dryad_soybean_inbred",
            original_name="dryad:10.5061/dryad.51s498d",
            cohort="modern_open_repo",
            repository="Dryad (Zenodo mirror)",
            doi_or_ref="10.5061/dryad.51s498d",
            license_str="CC0-1.0",
            crop="soybean",
            df_std=df_std,
            title="Selection of early soybean inbred lines using multiple indices",
            source_citation="Dryad 10.5061/dryad.51s498d",
        )
        if rec:
            kept.append(rec)

    # 2) Zenodo 10.5281/zenodo.22106438 — Winter wheat low-input MET
    p = EXT_DIR / "zenodo_wheat_lowinput" / "yield_v1.0.0.csv"
    if p.exists():
        df = pd.read_csv(p, sep=";")
        df_std = pd.DataFrame({
            "env": df["location_code"].astype(str) + "_" + df["year"].astype(str),
            "gen": df["variety_code"],
            "rep": df["repetition"],
            "yield": pd.to_numeric(df["yield_dtPerHa"], errors="coerce"),
        })
        rec = structural_record(
            study_id="ext__zenodo_wheat_lowinput",
            original_name="zenodo:10.5281/zenodo.22106438",
            cohort="modern_open_repo",
            repository="Zenodo",
            doi_or_ref="10.5281/zenodo.22106438",
            license_str="CC-BY-4.0",
            crop="wheat",
            df_std=df_std,
            title="Winter wheat performance data for varieties grown under low input",
            source_citation="Zenodo 10.5281/zenodo.22106438",
        )
        if rec:
            kept.append(rec)

    # 3) Zenodo 10.5281/zenodo.13908861 — ProFaba diverse faba bean panel (Seed yield)
    p = EXT_DIR / "zenodo_fababean_profaba" / "final_profaba_db.txt"
    if p.exists():
        df = pd.read_csv(p, sep="\t", low_memory=False)
        sub = df[df["Trait"] == "Seed yield"].copy()
        df_std = pd.DataFrame({
            "env": sub["TRID"],
            "gen": sub["GPID"],
            "rep": sub["Block"],
            "yield": pd.to_numeric(sub["Score"], errors="coerce"),
        })
        rec = structural_record(
            study_id="ext__zenodo_fababean_profaba",
            original_name="zenodo:10.5281/zenodo.13908861 (Seed yield)",
            cohort="modern_open_repo",
            repository="Zenodo",
            doi_or_ref="10.5281/zenodo.13908861",
            license_str="CC-BY-4.0",
            crop="fababean",
            df_std=df_std,
            title="ProFaba diverse panel of faba bean multi-environment seed yield",
            source_citation="Zenodo 10.5281/zenodo.13908861",
        )
        if rec:
            kept.append(rec)

    # 4) Zenodo 10.5281/zenodo.7150254 — USDA-ARS GEM Maize Iowa (IA) & North Carolina (NC)
    p_ia = EXT_DIR / "zenodo_maize_gem" / "File_S1_IA_GEM_data.csv"
    if p_ia.exists():
        df = pd.read_csv(p_ia, low_memory=False)
        # Environment = Experiment + Loc (since Experiment encodes trial/year)
        df_std = pd.DataFrame({
            "env": df["Experiment"].astype(str) + "_" + df["Loc"].astype(str),
            "gen": df["Converted Pedigree"].fillna(df["Pedigree"]).astype(str),
            "rep": df["User Rep"].astype(str),
            "yield": pd.to_numeric(df["Yield (bu/ac)"], errors="coerce"),
        })
        rec = structural_record(
            study_id="ext__zenodo_maize_gem_ia",
            original_name="zenodo:10.5281/zenodo.7150254 (IA)",
            cohort="modern_open_repo",
            repository="Zenodo",
            doi_or_ref="10.5281/zenodo.7150254",
            license_str="CC-BY-4.0",
            crop="maize",
            df_std=df_std,
            title="Germplasm Enhancement of Maize (GEM) Iowa multi-environment yield trials",
            source_citation="Zenodo 10.5281/zenodo.7150254",
        )
        if rec:
            kept.append(rec)

    p_nc = EXT_DIR / "zenodo_maize_gem" / "File_S2_NC_GEM_data.csv"
    if p_nc.exists():
        df = pd.read_csv(p_nc, low_memory=False)
        df_std = pd.DataFrame({
            "env": df["Location"].astype(str) + "_" + df["Year"].astype(str),
            "gen": df["Corrected Pedigree"].fillna(df["Pedigree"]).astype(str),
            "rep": df["Experiment"].astype(str),
            "yield": pd.to_numeric(df["Yield (bu/ac)"], errors="coerce"),
        })
        rec = structural_record(
            study_id="ext__zenodo_maize_gem_nc",
            original_name="zenodo:10.5281/zenodo.7150254 (NC)",
            cohort="modern_open_repo",
            repository="Zenodo",
            doi_or_ref="10.5281/zenodo.7150254",
            license_str="CC-BY-4.0",
            crop="maize",
            df_std=df_std,
            title="Germplasm Enhancement of Maize (GEM) North Carolina multi-environment yield trials",
            source_citation="Zenodo 10.5281/zenodo.7150254",
        )
        if rec:
            kept.append(rec)

    # 5) Zenodo 10.5281/zenodo.18671265 — Sweet potato stability MET
    p_sp = EXT_DIR / "zenodo_sweetpotato_stab" / "data.csv"
    if p_sp.exists():
        df = pd.read_csv(p_sp, sep=";")
        df_std = pd.DataFrame({
            "env": df["Env"],
            "gen": df["Genotype"],
            "rep": df["Rep"],
            "yield": pd.to_numeric(df["TY"], errors="coerce"),
        })
        rec = structural_record(
            study_id="ext__zenodo_sweetpotato_stab",
            original_name="zenodo:10.5281/zenodo.18671265",
            cohort="modern_open_repo",
            repository="Zenodo",
            doi_or_ref="10.5281/zenodo.18671265",
            license_str="CC-BY-4.0",
            crop="sweetpotato",
            df_std=df_std,
            title="Multicriteria evaluation of yield, precocity, and stability in sweet potato",
            source_citation="Zenodo 10.5281/zenodo.18671265",
        )
        if rec:
            kept.append(rec)
        else:
            excluded.append({"study": "zenodo:18671265 (sweetpotato)", "reason": f"E={df['Env'].nunique()} or G={df['Genotype'].nunique()} < 5", "title": "Sweet potato stability"})

    # 6) Dryad 10.5061/dryad.q83bk3jm7 — GreenSelect forage grass multi-environment dry matter yield
    p_gs = EXT_DIR / "dryad_spatiotemp_gbv" / "data_GreenSelect.xlsx"
    if p_gs.exists():
        df = pd.read_excel(p_gs, sheet_name="data")
        # Melt harvest dry-matter yields across location x management x harvest
        dmy_cols = [c for c in df.columns if c.startswith("DMY") and c.endswith("_M")]
        sub = df[["entry", "location", "management", "rep"] + dmy_cols].melt(
            id_vars=["entry", "location", "management", "rep"],
            value_vars=dmy_cols,
            var_name="harvest",
            value_name="yield",
        )
        df_std = pd.DataFrame({
            "env": sub["location"].astype(str) + "_" + sub["management"].astype(str) + "_" + sub["harvest"].astype(str),
            "gen": sub["entry"].astype(str),
            "rep": sub["rep"],
            "yield": pd.to_numeric(sub["yield"], errors="coerce"),
        })
        rec = structural_record(
            study_id="ext__dryad_greenselect_forage",
            original_name="dryad:10.5061/dryad.q83bk3jm7",
            cohort="modern_open_repo",
            repository="Dryad (Zenodo mirror)",
            doi_or_ref="10.5061/dryad.q83bk3jm7",
            license_str="CC0-1.0",
            crop="forage_grass",
            df_std=df_std,
            title="GreenSelect perennial forage grass spatio-temporal dry matter yield MET",
            source_citation="Dryad 10.5061/dryad.q83bk3jm7",
        )
        if rec:
            kept.append(rec)

    # 7) Note zenodo_wheat_stage_gxe (8248543): yield components only (TKW, spikes/m2, kernels/spike), no direct harvested grain yield column -> exclude cleanly
    excluded.append({
        "study": "zenodo:10.5281/zenodo.8248543",
        "reason": "Yield components only (TKW, Spike_number, Kernels_per_Spike) rather than direct harvested grain yield",
        "title": "Stage-specific genotype-by-environment interactions determine yield components in wheat",
    })

    return kept, excluded


def main() -> None:
    ag_kept, ag_excl = process_agridat()
    ext_kept, ext_excl = process_modern_external()
    all_kept = ag_kept + ext_kept
    all_excl = ag_excl + ext_excl

    df_cat = pd.DataFrame(all_kept).sort_values(["split_role", "cohort", "n_env", "n_gen"], ascending=[False, True, False, False])
    out_csv = DOCS_DIR / "MASTER_MET_CATALOG.csv"
    df_cat.to_csv(out_csv, index=False, encoding="utf-8")

    out_excl = DOCS_DIR / "EXCLUDED_STUDIES_LOG.csv"
    pd.DataFrame(all_excl).to_csv(out_excl, index=False, encoding="utf-8")

    n_tot = len(df_cat)
    n_pilot = int((df_cat["split_role"] == "PILOT").sum())
    n_ext = int((df_cat["split_role"] == "HELD_OUT_EXTERNAL").sum())
    n_unbal = int((df_cat["design_class"] == "unbalanced").sum())
    n_bal = int((df_cat["design_class"] == "balanced").sum())
    n_rep = int(df_cat["has_rep"].sum())
    tot_obs = int(df_cat["n_obs"].sum())

    print("=== MASTER MET CORPUS SUMMARY (ZERO OUTCOME PEEKING) ===")
    print(f"Total clean independent crop METs: {n_tot}  (PILOT={n_pilot}, HELD_OUT_EXTERNAL={n_ext})")
    print(f"  Balanced METs:   {n_bal}  |  Unbalanced METs: {n_unbal}")
    print(f"  With replicates: {n_rep}  |  Total observations: {tot_obs:,}")
    print(f"  Cohorts:         {df_cat['cohort'].value_counts().to_dict()}")
    print(f"  Crops ({df_cat['crop'].nunique()}): {df_cat['crop'].value_counts().to_dict()}")
    print(f"\nExcluded ({len(all_excl)}):")
    for e in all_excl:
        print(f"  - {e['study']}: {e['reason']}")

    print("\nPILOT studies (3):")
    show = ["study_id", "crop", "n_gen", "n_env", "n_obs", "completeness", "has_rep", "n_full_checks"]
    print(df_cat[df_cat["split_role"] == "PILOT"][show].to_string(index=False))

    print("\nModern External Repo studies:")
    print(df_cat[df_cat["cohort"] == "modern_open_repo"][show].to_string(index=False))

    tot_mb = sum(p.stat().st_size for p in PROJECT_ROOT.rglob("*") if p.is_file()) / (1024**2)
    print(f"\nTotal project disk footprint: {tot_mb:.2f} MB")
    print(f"Saved: {out_csv}")
    print(f"Saved: {out_excl}")


if __name__ == "__main__":
    main()
