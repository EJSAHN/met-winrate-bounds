# met-winrate-bounds

Reproducible analytical pipeline for **"Mean yield versus site-level win frequency in multi-environment crop trials: plot-error null benchmarks and check-anchored partial-identification bounds"**.

## Overview

This repository contains the theoretical verification suite, OSF-registered external evaluation pipeline (`code/06`), post-registration methodological sensitivity audits (`code/14` — RCBD plot-error null bootstraps, matched-denominator and matched-quota H3 benchmarks, DKW–Massart bands, random environment hold-outs, partial-overlap MCAR vs. selective-allocation stress tests, joint physical-block split-replicate audits, and source-deduplicated corpus comparisons), and figure-generation code.

## Pre-Registration & Transparency Note

- **OSF Registration:** https://osf.io/b3m56 (Registered 2026-11-26)
- **Locked Protocol File:** `protocol/osf_preregistration_protocol.json` (LF line endings via `.gitattributes`)
- **Protocol LF SHA-256:** `ebcc28827fba436c9863a4889af0f96db71218add8fc33f3e5e6cef1a48119b7`
- **Post-registration audits:** The frozen protocol JSON is preserved unmodified. Source deduplication (`fisher.barley` and `immer.barley` overlap with `minnesota.barley.yield`; retaining non-overlapping `immer.wheat` 5×9×3 -> 49 trials; `GreenSelect` repeated-harvest sensitivity -> 48 trials), Empirical-Bayes variance-shrunk RCBD plot-error null bootstraps (16 core + 18 sensitivity), exact-parity matched-denominator and matched-quota benchmarks, matched random environment hold-outs, additive-, reciprocal-G×E-, and asymmetric-G×E-selective partial-overlap stress tests, same-rule bidirectional Hybrid vs. Manski parity across 16 unbalanced networks, and joint physical-block splits (including exhaustive 23,328-split enumeration for `verbyla.lupin` `Danja` vs. `Gungurru`) are executed separately in `code/14_r1_reanalysis_and_audits.py` and reported transparently alongside the original registered outputs.

## Data Provenance & License Separation

Third-party datasets are not redistributed in this MIT code repository; they are fetched directly from their authoritative open repositories via scripts `01`–`04`:

| Source | Canonical DOI | Distribution | License |
|---|---|---|---|
| `kwstat/agridat` v1.27 | `10.32614/CRAN.package.agridat` | Fetched on demand (`01`–`04`) | MIT |
| Early soybean inbred MET | `10.5061/dryad.51s498d` | Fetched via Dryad/Zenodo mirror (`02`) | CC0 1.0 |
| GreenSelect forage grass MET | `10.5061/dryad.q83bk3jm7` | Fetched via Dryad/Zenodo mirror (`02`) | CC0 1.0 |
| Swiss low-input winter wheat MET | `10.5281/zenodo.22106438` | Fetched on demand (`02`) | CC BY 4.0 |
| ProFaba faba bean MET | `10.5281/zenodo.13908861` | Fetched on demand (`02`) | CC BY 4.0 |
| USDA-ARS GEM Iowa & NC maize METs | `10.5281/zenodo.7150254` | Fetched on demand (`02`) | CC BY 4.0 |
| Sweet potato stability MET | `10.5281/zenodo.18671265` | Fetched on demand (`02`) | CC BY 4.0 |

## Execution Order

```bash
pip install -r requirements.txt
python code/01_fetch_and_audit_met_inventory.py
python code/02_fetch_modern_mets_and_finalize_catalog.py
python code/03_standardize_met_catalog.py
python code/04_build_clean_met_corpus.py
python code/05_theory_unit_tests_and_pilot.py
python code/06_external_validation_50_mets.py
python code/14_r1_reanalysis_and_audits.py
python code/07_exploratory_diagnostics_and_excel.py
python code/09_generate_publication_figures.py
```
