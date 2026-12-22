# NOTICE — Attribution, Provenance & Licences

This repository is a **refactored derivative** of an existing public project.
It is not an original work by the current maintainer. Attribution to the
original author is retained here, in `README.md`, and in the unmodified
archive under `archive/`.

## Upstream project

| Field | Value |
|---|---|
| Project | Road Accident Analysis Germany 2024 |
| Original author | **Farah Javed** (GitHub: [`Farahjaved`](https://github.com/Farahjaved)) |
| Upstream repository | <https://github.com/Farahjaved/Road_Accident_Analysis_Germany_2024> |
| Upstream baseline commit | `0e6dad0` — *Update README.md* (2025-11-18 23:52:31 +0100) |
| Upstream licence | **No `LICENSE` file is present in the upstream repository at the baseline commit.** No licence is asserted by this refactor over upstream material; the original author's rights are reserved. Contact the original author for reuse permission. |
| Upstream README (verbatim) | [`archive/upstream_README.md`](archive/upstream_README.md) |
| Original notebooks (verbatim) | [`archive/original_notebooks/`](archive/original_notebooks/) — 11 Jupyter notebooks, moved from `02 Scripts/` without edits |

The upstream repository contains eleven notebooks in `02 Scripts/`, three
project PDFs in `01 Project Management/`, an upstream README, and old analysis
outputs under `data/csv_cleaned/` and `04 Analysis/`. Those original materials
were **not deleted** by this refactor. They are kept for provenance and
comparison, and the original notebooks are now archived in
`archive/original_notebooks/`.

## Local history before this refactor

The local branch `local` contains one commit on top of upstream before this
refactor:

- `6529078` — *temp* (2026-01-21, Cheng Yang): renamed/ran notebooks, added
  `VRU_exploring.ipynb`, and added locally sourced data files. That commit is
  part of the local repository history and is not part of upstream.

## Refactor scope and authorship

The Python package, CLI, tests, documentation, bug fixes, the expanded
clustering analysis, and the alternative-method / anomaly-detection additions
were written for this local refactor (2026-12-22, Cheng Yang). The refactor:

- reimplements the upstream notebook workflow as a documented Python package
  (`src/road_accident_analysis/`);
- fixes data-handling and notebook defects identified during an audit of the
  upstream workflow (listed in `README.md`);
- extends the clustering from `k = 4` to an evaluated 8-cluster solution;
- adds an alternative-clustering comparison (Ward, GMM, DBSCAN, HDBSCAN),
  bootstrap bagging and random-subspace consensus clustering for stability
  diagnostics, and consensus anomaly detection with
  driver/cluster-fit/context attribution;
- adds `analysis.md`, a Chinese learning note explaining the clustering
  metrics, stability methods and anomaly-detection approach with this
  project's results;
- preserves the upstream notebooks verbatim under `archive/original_notebooks/`
  and the upstream README under `archive/upstream_README.md`.

The refactor does **not** add a licence for the upstream repository's
materials. Treat upstream notebooks, README text, PDFs, and any data files
provided with them as the original author's material.

## Data sources and licences

1. **Unfallatlas 2024** — accident data, DESTATIS / Statistische Ämter des
   Bundes und der Länder, distributed via OpenGEOdata.NRW
   (`data/csv/Unfallorte2024_LinRef.csv`).
   - Licence: Datenlizenz Deutschland – Namensnennung – Version 2.0
     (DL-DE-BY-2.0), <https://www.govdata.de/dl-de/by-2-0>
   - Required citation: *Datenquelle: Unfallatlas 2024 (DESTATIS) — Dieses Werk
     ist lizensiert unter der Datenlizenz Deutschland – Namensnennung –
     Version 2.0.*
2. **VG250 administrative boundaries** — Bundesamt für Kartographie und
   Geodäsie (BKG), `data/geo/vg250_12-31.utm32s.gpkg.ebenen/`.
   - Licence: DL-DE-BY-2.0; attribution: *© BKG (2025), dl-de/by-2-0*.
3. **Municipal reference table** — `data/raw/df_muncipality.csv` (names, area,
   population). The upstream repository does not state its source or licence.
   It is retained as supplied with the upstream project; verify provenance
   before redistributing.
4. **`data/raw/germany_municipalities_jun_2025.csv`** — a locally sourced
   alternative reference table. It is not used by the refactored pipeline and
   its licence/provenance has not been documented; verify before
   redistribution.
5. **Project brief PDFs in `01 Project Management/`** — upstream course/project
   material, retained unmodified; not authored by this refactor.

## Upstream citation (as given by the original author)

> Datenquelle: Unfallatlas 2024 (DESTATIS) Dieses Werk ist lizensiert unter der
> Datenlizenz Deutschland - Namensnennung - Version 2.0
> (www.govdata.de/dl-de/by-2-0)

Original interactive dashboard by Farah Javed:
<https://public.tableau.com/app/profile/farah.j2084/viz/AccidentPatternAcrossGermany2024/Story1>