#!/usr/bin/env python3
"""
03_standardize_met_catalog.py
1) Downloads the 3 tiny verified Dryad CC0 phenotype files (with polite delay) + checks Zenodo
   mirrors of dryad.bf8rt6b (long-term wheat) and dryad.51s498d (soybean inbreds).
2) Re-audits ALL 423 agridat .txt files with proper quoted-header & tab-first parsing, capturing
   barrero.maize, george.wheat, gauch.soy, belamkar.augmented, edwards.oats, linder.wheat,
   lin.unbalanced, besag.met, etc., while strictly excluding non-genotype management/livestock data.
3) Inspects headers and structural dimensions of all downloaded modern Zenodo & Dryad files.
ZERO outcome statistics (no win-rates, reversals, or bounds) are computed here — pure schema audit!
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import zipfile
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AGRIDAT_DATA = PROJECT_ROOT / "data" / "raw" / "agridat" / "data"
AGRIDAT_MAN = PROJECT_ROOT / "data" / "raw" / "agridat" / "man"
EXT_DIR = PROJECT_ROOT / "data" / "raw" / "external_mets"
DOCS_DIR = PROJECT_ROOT / "docs"

HEADERS = {"User-Agent": "MET-WinRate-Bounds-Catalog/1.0 (mailto:ezekiel.ahn@usda.gov)"}

DIRECT_DRYAD_FILES = [
    ("dryad_rice_irri", "MET_2011_2012_pheno_data_all.zip", "https://datadryad.org/api/v2/files/37802/download"),
    ("dryad_wheat_8yr", "Phenotypic_data.txt", "https://datadryad.org/api/v2/files/3358395/download"),
    ("dryad_soybean_52env", "SupplementaryData2.csv", "https://datadryad.org/api/v2/files/1220105/download"),
]

ZENODO_DOI_MIRRORS = [
    ("dryad_longterm_wheat", "10.5061/dryad.bf8rt6b"),
    ("dryad_soybean_inbred", "10.5061/dryad.51s498d"),
    ("dryad_spatiotemp_gbv", "10.5061/dryad.q83bk3jm7"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_direct_dryad_and_mirrors() -> list[dict]:
    fetched = []
    for folder, fname, url in DIRECT_DRYAD_FILES:
        sub = EXT_DIR / folder
        sub.mkdir(parents=True, exist_ok=True)
        dest = sub / fname
        if not dest.exists():
            try:
                r = requests.get(url, headers=HEADERS, timeout=60, allow_redirects=True)
                if r.status_code == 200 and len(r.content) > 100:
                    dest.write_bytes(r.content)
                    print(f"[Direct Dryad] Downloaded {folder}/{fname} ({dest.stat().st_size/1024:.1f} KB)")
                else:
                    print(f"[Direct Dryad] Failed {folder}/{fname}: HTTP {r.status_code}")
            except Exception as exc:
                print(f"[Direct Dryad] Error {folder}/{fname}: {exc}")
            time.sleep(1.5)
        if dest.exists():
            fetched.append({"folder": folder, "file": fname, "mb": round(dest.stat().st_size / (1024**2), 4), "sha256": sha256_file(dest)})
            if dest.suffix.lower() == ".zip":
                with zipfile.ZipFile(dest, "r") as zf:
                    zf.extractall(sub / "unzipped")

    # Zenodo mirrors of Dryad DOIs
    for folder, doi in ZENODO_DOI_MIRRORS:
        sub = EXT_DIR / folder
        sub.mkdir(parents=True, exist_ok=True)
        q = quote(f'doi:"{doi}"')
        try:
            r = requests.get(f"https://zenodo.org/api/records?q={q}&size=3", headers=HEADERS, timeout=30)
            if r.status_code == 200:
                hits = r.json().get("hits", {}).get("hits", [])
                if hits:
                    for f in hits[0].get("files", []):
                        key = f.get("key", "")
                        sz = int(f.get("size", 0) or 0)
                        dl = f.get("links", {}).get("self", "")
                        if 0 < sz <= 8 * 1024 * 1024 and key.lower().endswith((".csv", ".tsv", ".txt", ".xlsx", ".zip")):
                            dest = sub / Path(key).name
                            if not dest.exists() and dl:
                                rr = requests.get(dl, headers=HEADERS, timeout=60)
                                if rr.status_code == 200:
                                    dest.write_bytes(rr.content)
                                    print(f"[Zenodo Mirror] Downloaded {folder}/{dest.name} ({sz/1024:.1f} KB)")
                            if dest.exists():
                                fetched.append({"folder": folder, "file": dest.name, "mb": round(dest.stat().st_size / (1024**2), 4), "sha256": sha256_file(dest)})
                                if dest.suffix.lower() == ".zip":
                                    with zipfile.ZipFile(dest, "r") as zf:
                                        zf.extractall(sub / "unzipped")
        except Exception as exc:
            print(f"[Zenodo Mirror] Error {folder}: {exc}")
        time.sleep(0.5)
    return fetched


def read_agridat_table(txt_path: Path) -> pd.DataFrame | None:
    # Try tab-separated first (standard CRAN agridat format), then comma, then whitespace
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


def parse_rd_meta(stem: str) -> dict:
    p = AGRIDAT_MAN / f"{stem}.Rd"
    if not p.exists():
        cands = sorted(AGRIDAT_MAN.glob(f"{stem.split('.')[0]}*.Rd"))
        p = cands[0] if cands else p
    title, source = "", ""
    if p.exists():
        txt = p.read_text(encoding="utf-8", errors="ignore")
        mt = re.search(r"\\title\{([^}]+)\}", txt, re.DOTALL)
        if mt:
            title = " ".join(mt.group(1).split())
        ms = re.search(r"\\source\{(.*?)\n\}", txt, re.DOTALL)
        if ms:
            source = " ".join(ms.group(1).split())[:220]
    return {"title": title, "source": source}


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
        ("tobacco", "tobacco"), ("beets", "sugarbeet"), ("turnip", "turnip"),
        ("sweetpotato", "sweetpotato"), ("sweet potato", "sweetpotato"),
    ]
    for kw, lab in mapping:
        if kw in text:
            return lab
    return "other"


def audit_all_agridat() -> pd.DataFrame:
    rows = []
    # Strictly genotype columns (exclude management-only 'trt' unless title explicitly mentions genotype/variety/cultivar/hybrid)
    for txt_path in sorted(AGRIDAT_DATA.glob("*.txt")):
        stem = txt_path.stem
        if "uniformity" in stem:
            continue
        df = read_agridat_table(txt_path)
        if df is None:
            continue
        cols = list(df.columns)
        low_map = {c.lower(): c for c in cols}
        meta = parse_rd_meta(stem)
        low_title = meta["title"].lower()

        if any(bad in low_title for bad in ("pig", "lamb", "sheep", "cattle", "cow", "chicken", "broiler", "milk", "feedlot", "egg", "arthropod", "worm", "insect", "nematode")):
            continue

        gen_col = None
        for cand in ("gen", "genotype", "variety", "var", "cultivar", "hybrid", "entry", "line", "clone"):
            if cand in low_map:
                gen_col = low_map[cand]
                break
        if not gen_col:
            continue

        yield_col = None
        for cand in ("yield", "grain", "yld", "drymatter", "weight", "biomass", "tuber"):
            if cand in low_map:
                yield_col = low_map[cand]
                break
        if not yield_col:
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

        rep_col = None
        for cand in ("rep", "block", "blk", "replicate", "iblock"):
            if cand in low_map:
                rep_col = low_map[cand]
                break

        y = pd.to_numeric(df[yield_col], errors="coerce")
        sub = df.loc[y.notna()].copy()
        sub["_y"] = y.loc[y.notna()].astype(float)
        if len(sub) < 25:
            continue
        sub["_g"] = sub[gen_col].astype(str).str.strip().str.strip('"')
        sub["_e"] = sub[env_cols[0]].astype(str).str.strip().str.strip('"') if len(env_cols) == 1 else sub[env_cols].astype(str).agg("_".join, axis=1)

        n_gen = int(sub["_g"].nunique())
        n_env = int(sub["_e"].nunique())
        if n_gen < 5 or n_env < 5:
            continue

        cell_counts = sub.groupby(["_g", "_e"])["_y"].size()
        n_cells = int(len(cell_counts))
        completeness = n_cells / float(n_gen * n_env)
        mean_obs = float(cell_counts.mean())
        has_rep = rep_col is not None or mean_obs > 1.05
        ge_cov = sub.groupby("_g")["_e"].nunique()

        # Check pair-overlap stats (structural only, zero yield outcomes!)
        rows.append({
            "study_id": f"agridat::{stem}",
            "cohort": "agridat_MIT",
            "crop": infer_crop(stem, meta["title"]),
            "n_obs": int(len(sub)),
            "n_gen": n_gen,
            "n_env": n_env,
            "n_cells": n_cells,
            "completeness": round(completeness, 4),
            "is_unbalanced": completeness < 0.999,
            "has_rep": has_rep,
            "mean_obs_per_cell": round(mean_obs, 2),
            "n_full_checks": int((ge_cov == n_env).sum()),
            "n_80pct_checks": int((ge_cov >= 0.8 * n_env).sum()),
            "max_gen_env_cov": round(float(ge_cov.max() / n_env), 4),
            "gen_col": gen_col,
            "env_cols": "+".join(env_cols),
            "rep_col": rep_col or "",
            "yield_col": yield_col,
            "title": meta["title"],
        })
    return pd.DataFrame(rows).sort_values(["n_env", "n_gen"], ascending=[False, False])


def inspect_external_schemas() -> list[dict]:
    schemas = []
    for p in sorted(EXT_DIR.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".csv", ".tsv", ".txt", ".xlsx"):
            continue
        if any(skip in p.name.lower() for skip in ("readme", "read_me", "meta", "climate", "prediction_ability", "releases")):
            continue
        info = {"rel_path": str(p.relative_to(EXT_DIR)), "kb": round(p.stat().st_size / 1024.0, 1)}
        try:
            if p.suffix.lower() == ".xlsx":
                xl = pd.ExcelFile(p)
                info["sheets"] = xl.sheet_names
                df = xl.parse(xl.sheet_names[0], nrows=5)
            else:
                # Detect delimiter cleanly
                head_txt = p.read_text(encoding="utf-8", errors="ignore")[:2000]
                first_line = head_txt.splitlines()[0] if head_txt else ""
                sep = "\t" if first_line.count("\t") >= max(first_line.count(","), first_line.count(";")) and first_line.count("\t") > 0 else (";" if first_line.count(";") > first_line.count(",") else ",")
                df = pd.read_csv(p, sep=sep, nrows=5, low_memory=False)
                if df.shape[1] == 1:
                    df = pd.read_csv(p, sep=r"\s+", engine="python", nrows=5)
                # Count total rows quickly
                with p.open("rb") as fh:
                    info["n_rows_approx"] = sum(1 for _ in fh) - 1
            info["n_cols"] = int(df.shape[1])
            info["cols"] = list(df.columns)[:20]
        except Exception as exc:
            info["error"] = repr(exc)
        schemas.append(info)
    return schemas


def main() -> None:
    print("=== 1. FETCHING DIRECT DRYAD + ZENODO MIRRORS ===")
    fetched = fetch_direct_dryad_and_mirrors()

    print("\n=== 2. FULL AGRIDAT MET AUDIT (G>=5, E>=5, GENOTYPE TRIALS ONLY) ===")
    df_ag = audit_all_agridat()
    df_ag.to_csv(DOCS_DIR / "agridat_met_full_audit.csv", index=False, encoding="utf-8")
    print(f"Total qualifying agridat crop METs (G>=5, E>=5): {len(df_ag)}")
    print(f"  High-power (G>=6, E>=6):       {int(((df_ag['n_gen']>=6)&(df_ag['n_env']>=6)).sum())}")
    print(f"  Unbalanced (completeness < 1): {int(df_ag['is_unbalanced'].sum())}")
    print(f"  With replicates/multi-obs:     {int(df_ag['has_rep'].sum())}")
    print(f"  Crops ({df_ag['crop'].nunique()}): {df_ag['crop'].value_counts().to_dict()}")
    print("\nAll qualifying agridat METs:")
    show = ["study_id", "crop", "n_gen", "n_env", "n_obs", "completeness", "has_rep", "n_full_checks"]
    print(df_ag[show].to_string(index=False))

    print("\n=== 3. MODERN EXTERNAL REPO PHENOTYPE SCHEMAS ===")
    ext_schemas = inspect_external_schemas()
    for s in ext_schemas:
        print(f"  {s['rel_path']:55s} | {s['kb']:7.1f} KB | rows~{str(s.get('n_rows_approx','?')):7s} | cols={s.get('cols', s.get('error'))}")

    tot_mb = sum(p.stat().st_size for p in PROJECT_ROOT.rglob("*") if p.is_file()) / (1024**2)
    print(f"\n=== TOTAL PROJECT FOOTPRINT: {tot_mb:.2f} MB ===")
    (DOCS_DIR / "external_schemas_audit.json").write_text(
        json.dumps({"fetched": fetched, "schemas": ext_schemas, "total_project_mb": round(tot_mb, 3)}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
