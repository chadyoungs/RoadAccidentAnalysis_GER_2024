# Road Accident Analysis — Germany 2024 (refactored Python pipeline)

> **Original work and attribution
>
> This repository is a **refactored derivative** of
> **[Road_Accident_Analysis_Germany_2024](https://github.com/Farahjaved/Road_Accident_Analysis_Germany_2024)**
> by **Farah Javed** (GitHub [`Farahjaved`](https://github.com/Farahjaved)).
> The upstream baseline is commit **`0e6dad0`** (*Update README.md*,
> 2025-11-18). The original eleven Jupyter notebooks are archived **unmodified**
> in [`archive/original_notebooks/`](archive/original_notebooks/), and the
> original README is kept verbatim in
> [`archive/upstream_README.md`](archive/upstream_README.md). The upstream
> repository has **no `LICENSE` file**; no ownership is claimed over the
> original work. See [`NOTICE.md`](NOTICE.md) for full provenance and data
> licences.
>

This refactor turns the upstream notebook analysis into a reproducible,
tested Python package with a command-line interface (CLI), fixes several
data-handling bugs found in the upstream workflow, makes missing-data cases
fail gracefully instead of breaking, replaces the coarse 4-cluster
segmentation with an evaluated 8-cluster solution, adds alternative
clustering methods (Ward, GMM, DBSCAN, HDBSCAN), adds bootstrap bagging and
random-subspace consensus clustering to test cluster stability, and adds
consensus anomaly detection with root-cause diagnostics. A companion learning
note, [`analysis.md`](analysis.md), explains the clustering metrics and methods
using this project's numbers.

---

## 1. At a glance

| | Upstream (`0e6dad0`, Farah Javed) | This refactor |
|---|---|---|
| Entry point | 11 Jupyter notebooks in `02 Scripts/` | `python -m road_accident_analysis all` (or `raa all`) |
| Dependencies | `!pip install` cells inside notebooks | `pyproject.toml` + `.venv` |
| Configuration | Hard-coded `/Users/...` and `C:\Users\muham\...` paths | Auto-detected project root + `--root` override |
| Severity coding | Reversed in the notebook mapping (`1`→Minor, `3`→Fatal) | Correct DESTATIS coding: `1`=Fatal, `2`=Severe, `3`=Minor |
| Municipality table | `df_gemeinde_level.csv` has 1,804 rows with shifted severity columns | 9,508 municipalities built directly from all 268,519 accidents |
| Clustering | 15 features, `k = 4` by elbow | 20 features, `k` evaluated from 2 to 12, default `k = 8`; Ward/GMM/DBSCAN/HDBSCAN comparison added |
| Cluster stability | None | Bootstrap bagging (200 bags, membership confidence/entropy/margin) + random-subspace consensus clustering (co-association matrix, average linkage, PAC/CDF, k sweep) |
| Anomalies | None | 4-method consensus outlier detection + driver/cluster-fit attribution + context notes |
| Missing years (2022/2023) | Notebooks crash on missing files and Windows paths | Timeseries handles 12 months; forecast skips with a written explanation |
| Broken cells | `VRU_exploring.ipynb` stops at `raw_data[]`; notebook 7 references missing files/undefined variables | Rebuilt as `vru` and `eda` Python modules |
| Tests | None | `pytest` suite (43 tests, synthetic fixtures) |
| Outputs | Scattered notebook outputs and CSV files | `data/processed/`, `outputs/{tables,figures,reports}/` + pipeline report |
| Documentation | Upstream README (kept verbatim in `archive/`) | This README + [`analysis.md`](analysis.md) (Chinese clustering tutorial) + `NOTICE.md` |

The upstream README states its own findings and a 4-cluster interpretation
("Teal / Blue / Gold / Purple"). Those original claims remain preserved in
`archive/upstream_README.md`; the numbers and cluster names in this document
come from the refactored pipeline and supersede them where they differ.

---

## 2. Audit findings and what was fixed

The audit compared the upstream notebooks and their saved CSV outputs against
the DESTATIS documentation supplied with the project
(`01 Project Management/DSB_Unfallatlas_EN.pdf`).

| # | Upstream issue | Fix in this refactor |
|---|---|---|
| 1 | **Severity encoding reversed.** Upstream mapped `1`→Minor and `3`→Fatal. DESTATIS documents define `UKATEGORIE` `1` = Fatal, `2` = Severe, `3` = Minor. | `SEVERITY_LABELS` in `config.py` uses the documented coding; covered by unit tests. |
| 2 | **Municipality table severely truncated and columns misaligned.** `data/csv_cleaned/df_gemeinde_level.csv` has only 1,804 rows (covering 199,775 of 268,519 accidents) and its severity columns are shifted (first row Fatal=325, Minor=2, Severe=22), caused by fragile merges and `dropna` in notebooks 4, 6.4 and 6.5. | `build_municipality_table` aggregates directly from all 268,519 accident rows, producing 9,508 municipalities with correctly derived counts/rates. The old file is left untouched in `data/csv_cleaned/` and is **not** used. |
| 3 | **Missing 2022/2023 files break notebook 6.7.** It references non-existent 2022/2023 files and a Windows user path. | `timeseries.load_nrw_monthly` discovers available files, reports `missing_expected_years=[2022, 2023]`, and runs the 2024 cycle analysis. `forecast` skips gracefully and writes `outputs/reports/forecast_skipped.md`; placing the 2022/2023 CSVs in `data/raw/` or `data/csv/` enables SARIMA automatically. |
| 4 | **Notebook 7 references missing `state_severity.csv`, undefined `sub`, and undefined `df_state_level_final`.** | State-level tables and plots are rebuilt in `municipality.py` and `eda.py` from the cleaned accident data. |
| 5 | **`VRU_exploring.ipynb` stops at the syntax error `raw_data[]`** and is untracked in upstream. | Rebuilt as `vru.py`; produces severity-risk comparisons, light/road condition profiles, and state-level VRU rates. |
| 6 | **Hard-coded paths** (`/Users/...`, `C:\Users\muham\...`) and laptop-specific assumptions. | `Paths` + `find_project_root()`; CLI accepts `--root`. |
| 7 | **`!pip install` inside notebooks.** | Dependencies declared in `pyproject.toml`; project runs from a `.venv`. |
| 8 | **Geo join gaps for city-states.** VG250 (`vg250_gem`) represents Hamburg and Berlin as single polygons (`02000000`, `11000000`), while accident AGS codes contain Hamburg/Berlin sub-units. Also the state layer is `vg250_lan` (2-digit AGS), not `vg250_sta`. | `geo.py` matches municipalities directly, rolls un-matched city-state sub-units up into the city-state polygon using the modal cluster, labels `aggregation_level`, and uses `vg250_lan` for state maps. Coverage is logged (2,306 direct polygons + 2 city-state polygons; 141 sub-units rolled up). |
| 9 | **Clustering too coarse (`k = 4`) and method under-documented.** | 20 standardized features → PCA (8 components) → KMeans; `k = 2..12` evaluated on silhouette, Calinski-Harabasz and Davies-Bouldin; default `k = 8` (see §7). |
| 10 | **No reproducibility, no tests, silent results.** | Stage CLI, logging, JSON/Markdown pipeline report, `pytest` suite, documented results below. |
| 11 | **Only one coarse clustering method (`k = 4` KMeans), no outlier analysis.** | 8-cluster KMeans kept as the primary partition; Ward, GMM, DBSCAN and HDBSCAN are benchmarked in `alternatives` (§7.3). Consensus anomaly detection with driver/cluster-fit/context attribution is added in `anomalies` (§9). |

Items 1–5 are the reason some upstream cells could not run or produced
inconsistent numbers; the refactor never modifies the original notebooks or
legacy outputs, so old and new results can be compared.

---

## 3. Data inputs

| File | Role | Notes |
|---|---|---|
| `data/csv/Unfallorte2024_LinRef.csv` | Accident microdata (Unfallatlas 2024, DESTATIS / OpenGEOdata.NRW) | 268,519 rows × 26 columns; 9,508 municipalities; 2024 only; no missing values in the cleaned columns |
| `data/raw/df_muncipality.csv` | Municipality names, area (km²), population | 9,508 rows — 1:1 AGS match with accident data; one row (`07 2 32 096`) has missing name/population and only 1 accident in 2024 |
| `data/raw/germany_municipalities_jun_2025.csv` | Alternative municipal reference | Present in the repo but **not used** by the pipeline; provenance undocumented |
| `data/geo/vg250_12-31.utm32s.gpkg.ebenen/vg250_ebenen_1231/DE_VG250.gpkg` | BKG VG250 administrative boundaries | Layers used: `vg250_gem` (municipalities) and `vg250_lan` (federal states) |
| `data/csv_cleaned/`, `04 Analysis/` | Legacy upstream outputs | Left untouched for provenance; do **not** feed them into the new pipeline |

**Data coverage / quality facts**

- 268,519 accidents in 2024 across 16 states and 9,508 municipalities.
- 2,447 municipalities have ≥ 20 accidents and complete population data;
  they cover 84.3% of all accidents and are used for clustering.
- 23 municipalities have no usable population; their population-normalised
  rates stay `NaN` and they are excluded from clustering/regression.
- Geo coverage: 2,306 of 2,447 clustered municipalities match a VG250
  polygon directly; the remaining 141 are Hamburg/Berlin sub-units rolled up
  into 2 city-state polygons. Across all 9,508 accident municipalities,
  9,316 match directly and 192 city-state sub-units are unmatched (180
  Hamburg, 12 Berlin).

---

## 4. Setup

Requirements: Python ≥ 3.11 (tested with Python 3.13), macOS/Linux/Windows.

```bash
# from the repository root
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
```

Notes:

- `geopandas` reads the GeoPackage through `pyogrio` (a default dependency in
  GeoPandas 1.x); no `fiona` installation is required.
- All commands below use the virtual environment explicitly
  (`.venv/bin/python`); in an activated shell `python` and `raa` are enough.
- Generated data and outputs (`data/processed/`, `outputs/`) are ignored by
  `.gitignore` and can be rebuilt from the raw inputs at any time.

---

## 5. Usage — the pipeline CLI

The package exposes both `python -m road_accident_analysis` and the `raa`
console script.

```bash
# full pipeline (about 1-2 min on a laptop)
.venv/bin/python -m road_accident_analysis all

# individual stages
.venv/bin/python -m road_accident_analysis clean
.venv/bin/python -m road_accident_analysis prepare
.venv/bin/python -m road_accident_analysis eda
.venv/bin/python -m road_accident_analysis regression
.venv/bin/python -m road_accident_analysis cluster --k 8 --min-accidents 20
.venv/bin/python -m road_accident_analysis alternatives
.venv/bin/python -m road_accident_analysis anomalies --contamination 0.05
.venv/bin/python -m road_accident_analysis bagging --bagging-iterations 200
.venv/bin/python -m road_accident_analysis geo
.venv/bin/python -m road_accident_analysis timeseries
.venv/bin/python -m road_accident_analysis forecast
.venv/bin/python -m road_accident_analysis vru

# options
.venv/bin/python -m road_accident_analysis --root /path/to/repo --log-level DEBUG all
.venv/bin/python -m road_accident_analysis cluster --k 7 --min-accidents 30 --n-components 8 --k-max 12 --random-state 42
.venv/bin/python -m road_accident_analysis bagging --bagging-iterations 50   # quick smoke run
.venv/bin/python -m road_accident_analysis all --strict   # non-zero exit if any stage fails
```

`alternatives` reuses the KMeans labels from `cluster` when present and
otherwise fits the same KMeans baseline itself. `anomalies` loads the KMeans
clustering file (running `cluster` first if it is missing) and merges
DBSCAN/HDBSCAN noise flags from `alternatives` when available; if
`alternatives` has not been run, density-noise fields are set to `False` with
a warning. Run `alternatives` before `anomalies` for the full picture.
`bagging` loads the KMeans clustering file (running `cluster` first if it is
missing) and writes per-municipality stability fields, the co-association
matrix, tables, figures and `outputs/reports/bagging_report.md`; the default
is 200 bags (about 50 s).

Stage summary:

| Stage | What it does | Main outputs |
|---|---|---|
| `clean` | Reads Unfallatlas CSV, standardises columns/codes, adds English labels and 8-digit AGS, validates ranges | `data/processed/accidents_2024_clean.csv` (268,519 × 33) |
| `prepare` | Aggregates accidents to municipality and state level, joins population/area, computes rates | `data/processed/municipality_level.csv` (9,508 × 61), `state_level.csv` (16 × 75) |
| `eda` | National distributions, severity by light/road, state ranking, correlations, scatter/pair/box plots, collision-type top 3 | national/severity/state tables + PNG/HTML figures |
| `regression` | Simple OLS for H1 (`wet_rate` → accidents/100k) and H2 (`twilight_rate` → accidents/100k), on all municipalities and the ≥ 20-accident subset | `regression_results.csv`, prediction CSVs, two scatter plots |
| `cluster` | Filters municipalities, scales/PCA/KMeans, evaluates `k`, auto-labels clusters, profiles, PCA scatter, heatmap, state composition | `cluster_*.csv`, `cluster_pca_scatter.png`, `cluster_profile_heatmap.png`, `cluster_k_evaluation.png`, `state_cluster_composition.png` |
| `alternatives` | Benchmarks Ward, GMM, DBSCAN and HDBSCAN against KMeans; sweeps density parameters; assigns alternative labels and density-noise flags | `municipality_alternative_clusters.csv`, `clustering_method_{comparison,sweep}.csv`, `alternative_cluster_summary.csv`, two comparison figures |
| `anomalies` | Scores each municipality with Isolation Forest, LOF, robust Mahalanobis and PCA reconstruction error; votes consensus anomalies; attributes drivers, cluster fit and context | `municipality_anomalies.csv`, `anomaly_*.csv`, five anomaly figures, `outputs/reports/anomaly_report.md` |
| `bagging` | Bootstrap bagged KMeans (confidence/entropy/margin, Hungarian label alignment) and random-subspace consensus clustering (co-association matrix, average linkage on `1 - P`, PAC/CDF, k sweep) | `municipality_bagging.csv`, `bagging_coassociation.npz`, `bagging_*.csv`, five bagging figures, `outputs/reports/bagging_report.md` |
| `geo` | Joins clusters to VG250 polygons (with city-state roll-up), draws cluster and state choropleths | `data/processed/cluster_map.geojson`, `cluster_map.png/.html`, three state maps (`.png/.html`) |
| `timeseries` | NRW 2024 monthly/hourly/weekday counts, ADF test, seasonal decomposition when ≥ 24 months | `nrw_*.csv`, four NRW plots, `outputs/reports/timeseries_notes.json` |
| `forecast` | SARIMA(1,0,1)(1,1,1,12) when ≥ 24 monthly observations exist; otherwise writes a skip note | `nrw_accident_forecast.csv` + `sarima_summary.txt` **or** `forecast_skipped.md` |
| `vru` | Vulnerable-road-user severity risk, light/road profiles, state rates | `vru_*.csv`, three VRU figures |
| `all` | Runs all stages above, logs timings/status | `outputs/reports/pipeline_report.{json,md}` |

Current `all` result (2026-12-22): 11 stages `ok`, `forecast` `skipped` with an
explicit explanation (only 2024 data available). The 12 stages include
`bagging` (200 iterations, ~48 s).

### Enabling the forecast later

Place `Unfallorte2022_LinRef.csv` and `Unfallorte2023_LinRef.csv` under
`data/raw/` or `data/csv/` (same Unfallatlas column schema), then rerun:

```bash
.venv/bin/python -m road_accident_analysis timeseries
.venv/bin/python -m road_accident_analysis forecast
```

No code changes are needed; the loader discovers files by filename pattern.

---

## 6. Project structure

```text
RoadAccidentAnalysis_GER_2024/
├── README.md                     # this file
├── analysis.md                   # Chinese learning note: clustering metrics, bagging, consensus, anomalies
├── NOTICE.md                     # attribution, upstream commit, data licences
├── pyproject.toml                # package metadata, dependencies, `raa` entry point
├── .gitignore
├── archive/
│   ├── original_notebooks/       # 11 upstream notebooks, unmodified
│   └── upstream_README.md        # upstream README, verbatim
├── src/road_accident_analysis/
│   ├── __init__.py  __main__.py
│   ├── config.py                 # paths, column mappings, label maps, cluster features
│   ├── reporting.py              # logging + pipeline report writer
│   ├── data.py                   # load / validate / clean accidents, AGS + labels
│   ├── municipality.py           # municipality and state aggregate tables
│   ├── eda.py                    # exploratory tables and figures
│   ├── regression.py             # simple regression hypotheses
│   ├── clustering.py             # feature prep, k evaluation, KMeans, auto-labels
│   ├── alternatives.py           # Ward/GMM/DBSCAN/HDBSCAN comparison and density sweeps
│   ├── anomalies.py              # consensus outlier scoring, driver attribution, report
│   ├── bagging.py                # bootstrap bagging + random-subspace consensus clustering
│   ├── geo.py                    # VG250 join, city-state roll-up, choropleths
│   ├── timeseries.py             # NRW monthly series, ADF, decomposition
│   ├── forecast.py               # SARIMA or graceful skip
│   ├── vru.py                    # vulnerable road user analysis
│   ├── plotting.py               # matplotlib style/save helpers
│   └── cli.py                    # subcommands: clean … all
├── tests/                        # pytest suite (43 tests, synthetic fixtures)
├── data/
│   ├── csv/                      # raw Unfallatlas 2024 CSV
│   ├── raw/                      # municipality reference tables
│   ├── geo/                      # VG250 GeoPackage
│   ├── processed/                # generated by the pipeline (git-ignored)
│   └── csv_cleaned/              # legacy upstream outputs (untouched)
├── outputs/                      # generated tables/figures/reports (git-ignored)
├── 01 Project Management/        # upstream briefs + DESTATIS data documentation
├── 04 Analysis/                  # legacy upstream visualizations (untouched)
└── 02 Scripts/                   # now empty (notebooks moved to archive/)
```

---

## 7. Clustering methodology (expanded from `k = 4` to `k = 8`)

### Inputs and preprocessing

- **Unit:** municipality (8-digit AGS).
- **Filter:** `accident_count >= 20` and usable population and complete
  features → **2,447 municipalities** covering **84.3%** of all 2024 accidents.
  The threshold avoids unstable rates from tiny municipalities; it can be
  changed with `--min-accidents`.
- **Features (20):**
  - exposure: `log_accidents_per_100k`, `log_accidents_per_km2`
  - severity: `fatal_rate`, `severe_rate`
  - light: `twilight_rate`, `darkness_rate` (daylight is the reference class)
  - road: `wet_rate`, `winter_slippery_rate` (dry is the reference class)
  - behaviour shares (7): driving error, turn-off, turn/cross, pedestrian
    crossing, stationary, same-direction, other
  - vehicle involvement shares (5): bicycle, pedestrian, motorcycle, heavy
    goods, other
- **Pipeline:** `StandardScaler` → `PCA(n_components=8)` → `KMeans(n_init=50,
  random_state=42)`.

### Why `k = 8`?

`k = 2..12` was evaluated with `min_cluster_size` (want ≥ 50), silhouette,
Calinski-Harabasz and Davies-Bouldin. `k = 8` minimises Davies-Bouldin
(1.781) and keeps every cluster at ≥ 161 municipalities. The upstream `k = 4`
is in the same range but produces very broad groups; `k = 8` separates
motorcycle/rural-night/pedestrian/bicycle/urban-stationary profiles that the
4-cluster solution merged. **Caveat:** silhouette is low for all `k`
(max 0.158 at `k = 4`; 0.114 at `k = 8`), so these are descriptive
accident-environment profiles rather than strongly separated natural
clusters. `k = 8` is a documented default, and `--k` lets you reproduce or
explore other choices.

| k | Silhouette | Calinski-Harabasz | Davies-Bouldin | Min cluster size | Selected |
|---:|---:|---:|---:|---:|:---:|
| 2 | 0.151 | 479.1 | 2.098 | 1,194 | |
| 3 | 0.153 | 400.7 | 1.900 | 392 | |
| 4 | 0.158 | 382.7 | 1.808 | 241 | (upstream) |
| 5 | 0.129 | 351.0 | 1.871 | 187 | |
| 6 | 0.124 | 323.7 | 1.844 | 182 | |
| 7 | 0.118 | 302.7 | 1.793 | 168 | |
| **8** | **0.114** | **279.1** | **1.781** | **161** | **yes** |
| 9 | 0.102 | 260.4 | 1.838 | 132 | |
| 10 | 0.103 | 245.0 | 1.840 | 114 | |
| 11 | 0.097 | 230.8 | 1.862 | 100 | |
| 12 | 0.097 | 220.6 | 1.894 | 88 | |

### The 8 clusters

Labels are generated deterministically from each cluster's top positive
z-score features (`auto_label_cluster`); `Rural` is prefixed when population
density z ≤ −0.4.

| ID | Label | Municipalities | Accidents | Share | Top states | Mean fatal / severe rate |
|---|---|---:|---:|---:|---|---|
| C0 | dense urban / stationary-vehicle crashes / other-vehicle involvement | 161 | 47,618 | 21.0% | Hamburg 72%, Schleswig-Holstein 9%, Berlin 6% | 0.36% / 8.9% |
| C1 | other behaviour | 214 | 11,773 | 5.2% | Bayern 27%, Baden-Württemberg 21%, Schleswig-Holstein 16% | 0.69% / 18.6% |
| C2 | bicycle involvement / driving errors | 319 | 16,153 | 7.1% | Bayern 52%, Baden-Württemberg 18%, NRW 5% | 0.72% / 18.0% |
| C3 | turning/crossing crashes / turn-off crashes / bicycle involvement | 473 | 63,666 | 28.1% | Niedersachsen 22%, NRW 18%, Baden-Württemberg 12% | 0.74% / 13.6% |
| C4 | Rural motorcycle involvement / driving errors / high severity | 251 | 7,939 | 3.5% | NRW 24%, Bayern 24%, Baden-Württemberg 16% | **2.37%** / **27.2%** |
| C5 | pedestrian crossings / pedestrian involvement | 408 | 50,760 | 22.4% | NRW 24%, Baden-Württemberg 16%, Hessen 12% | 0.84% / 16.9% |
| C6 | same-direction crashes / heavy-vehicle involvement / high accident rate | 263 | 12,363 | 5.5% | Bayern 26%, Hessen 20%, Baden-Württemberg 17% | 1.70% / 15.6% |
| C7 | Rural wet roads / darkness crashes / twilight crashes | 358 | 16,006 | 7.1% | NRW 22%, Niedersachsen 22%, Hessen 12% | 1.94% / 19.3% |

“Share” is the share of the 226,278 accidents in the 2,447 clustered
municipalities. Full z-score profiles and PCA loadings are in
`outputs/tables/cluster_profiles.csv`, `cluster_profile_zscores.csv`, and
`cluster_pca_loadings.csv`.

### 7.3 Alternative clustering methods (Ward, GMM, DBSCAN, HDBSCAN)

`alternatives` stress-tests whether the 8-cluster KMeans solution is an
artefact of one algorithm. It uses the same 2,447-municipality, 20-feature
frame and PCA embedding (8 components, 66.2% explained variance; the first
two components for density plots).

| Method | Space / configuration | Clusters | Noise | Silhouette | Calinski-Harabasz | Davies-Bouldin | ARI vs KMeans |
|---|---|---:|---:|---:|---:|---:|---:|
| KMeans (baseline) | PCA8, `k=8`, `n_init=50` | 8 | 0 | 0.114 | 279.1 | 1.781 | 1.000 |
| Ward | PCA8, `k=8`, `linkage=ward` | 8 | 0 | 0.060 | 209.4 | 2.187 | 0.277 |
| GMM | PCA8, `k=8`, `covariance=full` | 8 | 0 | 0.056 | 193.3 | 2.436 | 0.282 |
| DBSCAN | PCA2, `eps=0.525`, `min_samples=15` | 2 | 201 (8.2%) | 0.437 | 138.6 | 0.466 | 0.006 |
| HDBSCAN | PCA2, `min_cluster_size=25`, `min_samples=2` | 2 | 194 (7.9%) | 0.446 | 197.8 | 0.488 | 0.008 |

- **Parameter search:** 123 DBSCAN configurations (`eps` × `min_samples`,
  PCA2 and PCA8) and 68 HDBSCAN configurations (`min_cluster_size` ×
  `min_samples`, PCA2 and PCA8) were swept; 13 were viable. A configuration is
  viable with ≥ 2 clusters, every cluster ≥ 20 municipalities and ≤ 25% noise;
  the winner maximises `silhouette − 0.5 × noise_share` (full sweep in
  `outputs/tables/clustering_method_sweep.csv`).
- **Partition agreement:** Ward and GMM produce 8 clusters but agree only
  moderately with KMeans (ARI ≈ 0.28), have lower silhouette (≈ 0.06) and
  merge/split different profiles. The 8-way boundaries are therefore
  algorithm-dependent; KMeans remains the documented primary partition, while
  Ward/GMM serve as sensitivity checks.
- **Density methods:** in the 8D PCA space DBSCAN collapses to one cluster for
  almost every `eps` and HDBSCAN labels nearly everything as noise. In 2D they
  recover a small dense urban core (DBSCAN: 25 municipalities, 92% Hamburg /
  8% Berlin; HDBSCAN: 35, 91% Hamburg / 9% Berlin) plus a large mainstream
  cluster (2,221 / 2,218), and flag 8% of municipalities as density noise.
  That is useful as an outlier second opinion, but as a 2-cluster split adds
  little beyond “dense urban core vs rest”.
- **Role in the pipeline:** KMeans stays the main behavioural segmentation;
  DBSCAN/HDBSCAN noise flags are merged into the anomaly output as supporting
  evidence (not as a vote in the consensus anomaly score).

Outputs: `data/processed/municipality_alternative_clusters.csv` (all label
columns), `outputs/tables/clustering_method_comparison.csv`,
`clustering_method_sweep.csv`, `alternative_cluster_summary.csv`,
`outputs/figures/clustering_method_comparison.png`, and
`density_clustering_scatter.png`.

### 7.4 Cluster stability: bootstrap bagging and consensus clustering

The `bagging` stage tests whether the 8-cluster KMeans partition survives
resampling and feature perturbations. It runs 200 bags by default on the same
2,447-municipality frame.

- **Bootstrap bagged KMeans (PCA8, `k=8`, `n_init=10`):** each bag draws a
  bootstrap sample, fits KMeans, predicts all municipalities, and aligns the
  bag's labels to the reference KMeans labels with the Hungarian algorithm.
  Per municipality it outputs soft membership shares, top-1 confidence,
  second cluster, margin, normalised entropy and `bagging_cluster`.
- **Random-subspace consensus clustering:** each bag draws a bootstrap sample
  **and** a random 60% of the 20 features (12/20), fits KMeans, and predicts
  all points. Across bags it builds the co-association matrix
  `P(i, j)` (share of bags where two municipalities are in the same cluster),
  runs average-linkage clustering on `1 - P` for `k = 2..12`, and reports PAC,
  the consensus CDF, consensus silhouette, within/between co-association and
  the per-point consensus cohesion/margin.
- **Anomaly cross-check:** bagging confidence, entropy, margin and consensus
  cohesion are compared across normal, consensus-anomaly and strong-anomaly
  groups from stage `anomalies`.

Key results (2026-12-22, `B=200`, seed 42):

| Diagnostic | Result |
|---|---|
| Bootstrap bagging | mean ARI vs KMeans **0.619**; mean pairwise ARI **0.547**; mean confidence **0.787**; 20.8% of municipalities have confidence < 0.6 |
| Least stable KMeans cluster | **C1 "other behaviour"**: mean confidence **0.560**, 65.9% low-confidence |
| Most stable KMeans clusters | C6 (0.912), C0 (0.904) |
| Consensus co-association | PAC **0.460** (moderately fuzzy); k=8 partition vs KMeans ARI **0.400**, NMI **0.482** |
| Consensus k sweep | consensus silhouette peaks at **k=12** (0.279, min cluster 57) — a boundary peak, not a clear optimum; k=8 is 0.265; k=2 on PCA8 reaches 0.294 with a 94.2% shared cluster |
| Anomaly cross-check | anomalies have **higher** bagging confidence than normal municipalities (0.910 vs 0.780) and lower entropy (0.109 vs 0.266) |

Interpretation: bagging confidence measures **membership certainty**, not
outlyingness. Extreme municipalities are assigned confidently to the same
cluster in every bag, so low confidence is a boundary/heterogeneity flag (C1
is the clearest mixed cluster), not an anomaly score. The consensus k=8
partition agrees only moderately with KMeans (ARI 0.40), confirming that the
8-way boundaries are partly sample- and feature-dependent. The consensus
cohesion uses a different (diluted) scale — 92% of points fall below 0.6 —
so compare group contrasts rather than that absolute threshold.

Outputs: `data/processed/municipality_bagging.csv`,
`data/processed/bagging_coassociation.npz`,
`outputs/tables/bagging_{method_summary,cluster_stability,consensus_k_evaluation,consensus_cluster_summary,consensus_vs_kmeans,anomaly_crosscheck}.csv`,
five figures `outputs/figures/bagging_{coassociation_heatmap,confidence,consensus_k_evaluation,pca_comparison,consensus_cdf}.png`,
and `outputs/reports/bagging_report.md`. For the full explanation of
silhouette / CH / DB / ARI / NMI / PAC / bagging / consensus / anomaly metrics
with formulas and project numbers, see [`analysis.md`](analysis.md).

---

## 8. Key results (2024 data)

### National distributions (n = 268,519)

- **Severity:** Fatal **2,458 (0.9%)**, Severe **41,740 (15.5%)**, Minor
  **224,321 (83.5%)**.
- **Light:** Daylight 75.3%, Twilight 5.4%, Darkness 19.3%.
- **Road surface:** Dry 74.5%, Wet/damp/slippery 23.8%, Slippery (winter) 1.8%.
- **Behaviour:** Same-direction collision 24.0%, Turn/cross collision 21.2%,
  Driving error 20.2%, Other 14.1%, Turn-off 12.9%, Pedestrian/road crossing
  4.2%, Stationary collision 3.4%.

### Vulnerable road users (VRU)

| Group | Accidents involved | Share of all | Fatal rate if involved | Fatality risk ratio vs. not involved |
|---|---:|---:|---:|---:|
| Pedestrian | 24,408 | 9.1% | 1.43% | 1.66 |
| Bicycle | 86,543 | 32.2% | 0.49% | 0.44 |
| Motorcycle | 35,994 | 13.4% | 1.49% | 1.81 |

Bicycles appear in nearly one third of injury accidents, but fatality risk
is much lower per accident than for pedestrians and motorcycles; the risk
ratios are descriptive associations, not causal estimates.

### State-level pattern (rates per 100,000 residents)

Highest accident rates: Schleswig-Holstein 406.5, Bremen 370.1, Hamburg 359.0,
Bayern 352.0, Niedersachsen 333.0. Lowest: Thüringen 268.3, Baden-Württemberg
280.0, Hessen 286.1.

Highest fatality share: Mecklenburg-Vorpommern 1.79%, Thüringen 1.46%,
Sachsen-Anhalt 1.37%; lowest Bremen 0.38%. The strongest state-level linear
correlation with the accident rate is `veh_bicycle_rate` (Pearson r = 0.715),
followed by `veh_motorcycle_rate` (r = −0.639); these are ecological
correlations across 16 states and should not be read as individual-level risk.

### Regression hypotheses

| Hypothesis | Feature | Sample | Slope | Pearson r | Train R² | Test R² |
|---|---|---|---:|---:|---:|---:|
| H1 | `wet_rate` | all municipalities with population (n = 9,485) | 25.35 | 0.0226 | 0.0002 | 0.0005 |
| H1 | `wet_rate` | ≥ 20 accidents (n = 2,447) | 7.01 | −0.0031 | 0.0000 | −0.0012 |
| H2 | `twilight_rate` | all municipalities with population (n = 9,485) | −30.38 | −0.0127 | 0.0001 | −0.0001 |
| H2 | `twilight_rate` | ≥ 20 accidents (n = 2,447) | −249.23 | −0.0161 | 0.0009 | −0.0059 |

At municipality level there is no meaningful linear relationship between wet
or twilight share and the population-normalised accident rate — consistent
with the upstream qualitative conclusion. The near-zero R² values are the
result, not a failed run.

### Time series and forecast status

- Only 2024 is available, so the NRW series has **12 monthly observations**
  (2024 NRW accidents: 59,035). The loader records
  `missing_expected_years = [2022, 2023]`.
- ADF test: statistic −1.485, p = 0.541, lags 3, n_obs 8 → cannot reject a
  unit root; with 12 months the test has very low power and is reported for
  completeness only.
- Seasonal decomposition is skipped (needs ≥ 24 months); the reason is written
  to `outputs/reports/timeseries_notes.json`.
- SARIMA forecast is skipped (needs ≥ 24 months); the reason and instructions
  are written to `outputs/reports/forecast_skipped.md`.

---

## 9. Anomaly detection and root-cause starting points

`anomalies` identifies municipalities whose 20-feature accident profile does
not fit the mainstream clusters, then attaches evidence for independent
root-cause work.

### Method

- **Four independent scores**, all on the standardized 20 clustering features
  (higher = more anomalous):
  1. `IsolationForest(n_estimators=500, contamination=0.05, random_state=42)`
  2. `LocalOutlierFactor(n_neighbors=25)`
  3. robust Mahalanobis distance (`MinCovDet`, `support_fraction=0.75`)
  4. 8-component PCA reconstruction error
- **Voting:** each method flags its top 5% (123 municipalities).
  `anomaly_votes` counts how many methods flag a row: **≥ 2 votes = anomaly**
  (141 municipalities, 5.8%), **≥ 3 votes = strong anomaly** (74, 3.0%).
  `anomaly_score` is the mean percentile rank across the four scores.
- **Attribution:** for every row the module records the top three national
  z-score drivers (`top_driver_*`, `primary_driver`, `secondary_driver`,
  `signature`), the top three deviations from the assigned KMeans centroid
  (`cluster_dev_*`, `cluster_deviation_summary`), distance to its cluster
  centroid (and within-cluster percentile), a `reason_summary`, a
  `hypothesis_hint`, and context flags.

### Results (2024 data)

- **Consensus anomalies:** 141 of 2,447 (5.8%); 74 strong (3.0%).
  Method overlap with the final anomaly set: robust Mahalanobis 119,
  Isolation Forest 96, PCA reconstruction 85, LOF 77.
- **Density-noise agreement:** 78 of the 141 anomalies are also DBSCAN or
  HDBSCAN noise (DBSCAN 75, HDBSCAN 70), roughly half in both directions;
  density noise is supporting evidence, not a voting method.
- **Triage signatures (primary driver):**

| Primary driver | Municipalities | Share | Mean accidents | Top states |
|---|---:|---:|---:|---|
| High fatality share | 23 | 16.3% | 23.6 | Bayern 30%, Baden-Württemberg 22%, Hessen 17% |
| High urban density | 23 | 16.3% | 37.4 | Hamburg 100% |
| High accident rate | 15 | 10.6% | 39.7 | Hamburg 60%, Schleswig-Holstein 20%, Sachsen-Anhalt 13% |
| High winter-slippery share | 11 | 7.8% | 25.5 | Baden-Württemberg 55% |
| High heavy-goods involvement | 11 | 7.8% | 30.4 | Baden-Württemberg 27%, Hamburg 18%, Bayern 18% |
| High pedestrian-crossing share | 9 | 6.4% | 31.3 | Hamburg 44%, Rheinland-Pfalz 22% |
| High motorcycle involvement | 9 | 6.4% | 25.3 | NRW 22%, Hessen 22%, Baden-Württemberg 22% |
| High stationary-vehicle share | 7 | 5.0% | 27.4 | Hamburg 57% |

Examples: `Lorch, Stadt` (Hessen, 23 accidents, fatality share), `Erxleben`
(Sachsen-Anhalt, 31 accidents, heavy goods), `Hamburg-Altstadt` and `Billbrook`
(Hamburg, accident rate), `Meßstetten, Stadt` and `Trochtelfingen, Stadt`
(Baden-Württemberg, winter-slippery share), `Borkum, Stadt` (Niedersachsen,
bicycle involvement).

### Why these points do not join another behavioural cluster

An anomaly here is **not a separate behavioural cluster**; it is a
municipality whose rate profile is far from the national distribution and
from its assigned KMeans centroid. Three structural mechanisms explain most
of the flags — check them before looking for local causes:

1. **Small accident denominators:** 123 of 141 anomalies have fewer than 40
   accidents (the clustering threshold is ≥ 20). One fatal or severe case
   moves the fatal/severe rate by several percentage points. This is why
   “High fatality share” is the largest signature group (mean 23.6 accidents)
   and why these points sit near the edge of the cluster frame rather than in
   a distinct cluster.
2. **Hamburg/Berlin city-state sub-units:** all 50 city-state anomalies are in
   Hamburg — 38.8% of Hamburg's 129 clustered sub-units. Their resident
   population may underestimate daytime/commuter exposure; 35 of the 141
   anomalies also carry `shared_name_subunit` (several AGS share a name and
   repeated population/area in `df_muncipality.csv`, e.g. `Hamburg-Altstadt`,
   `Altona-Altstadt`, `Neustadt`). Per-capita and per-km² rates for these
   units are therefore sensitive to the denominator, not only to behaviour.
3. **Genuine composition leads:** 18 anomalies have ≥ 40 accidents (denominator
   less fragile); 14 of them are Hamburg/Berlin units. Only **four** anomalies
   are both ≥ 40 accidents and outside Hamburg/Berlin: `Harpstedt, Flecken`
   (Niedersachsen, 41, heavy goods), `Gruibingen` (Baden-Württemberg, 57,
   same-direction), `Ingersleben` (Sachsen-Anhalt, 42, accident rate), and
   `Apolda, Stadt` (Thüringen, 42, pedestrian involvement). All four have only
   2 votes and should be treated as hypotheses rather than confirmed outliers.

So “cannot be clustered into other behaviours” mainly reflects: rates at the
extreme tail of a continuous feature space, small/uncertain exposure
denominators, and (in density terms) points in low-density boundary regions
that DBSCAN/HDBSCAN label as noise. Real behavioural interpretation requires
drilling into the raw accident rows and local context.

### Root-cause workflow and outputs

1. Filter `outputs/tables/anomaly_driver_details.csv` by AGS/name; it lists
   the top 3 national drivers and top 3 within-cluster deviations.
2. Pull raw rows from `data/processed/accidents_2024_clean.csv` and compare
   severity, time of day/month, road surface, behaviour and vehicle mix with
   `outputs/tables/cluster_profiles.csv` and `outputs/tables/national_*.csv`.
3. Check `context_notes` first (`small_denominator`, `city_state_subunit`,
   `shared_name_subunit`, `small_population`) and `anomaly_votes` /
   `dbscan_noise` / `hdbscan_noise` before hypothesising local causes.
4. Use `hypothesis_hint` as a checklist (exposure denominator, road
   surface/maintenance, vehicle mix, junction layout) and verify with official
   local statistics or domain knowledge.

Key files:

- `data/processed/municipality_anomalies.csv` — 2,447 rows with all scores,
  flags, drivers, cluster-fit and context fields
- `outputs/reports/anomaly_report.md` — method, counts, agreement, signature
  groups, state table, Top 20 and investigation steps
- `outputs/tables/anomaly_method_summary.csv`,
  `anomaly_signature_summary.csv`, `anomaly_feature_summary.csv`,
  `anomaly_driver_details.csv`, `anomaly_state_summary.csv`
- `outputs/figures/anomaly_{scores_pca,score_distribution,feature_heatmap,state_counts,map}.png`

---

## 10. Tests

```bash
.venv/bin/python -m pytest
```

43 tests use small synthetic DataFrames so they run in seconds without the
268k-row dataset. Covered modules: CSV parsing and validation, AGS padding,
severity mapping, municipality/state aggregation and missing-population
handling, clustering frame filtering, k evaluation, k selection, deterministic
cluster labels, alternative-cluster metrics and density candidate selection,
anomaly scoring/votes, driver tags, context notes and density-flag merging,
bootstrap bagging (Hungarian alignment, entropy, co-association accumulation,
PAC, pairwise ARI, ensemble confidence, consensus cohesion and k selection),
regression recovery, national EDA summary, VRU tables, Geo join/city-state
roll-up, ADF/decomposition minimum-cycle guards, and forecast skip behaviour.

---

## 11. Known limitations

- **One year of data (2024):** seasonality/forecasting cannot be estimated
  until 2022 and 2023 files are supplied; state/monthly comparisons are
  cross-sectional.
- **Cluster separation is modest** (silhouette ≈ 0.11–0.16); clusters are
  interpretable descriptive profiles, not statistically well-separated
  classes. Ward/GMM agree only moderately with KMeans (ARI ≈ 0.28), and
  density methods in 8D collapse, so the 8-cluster partition is a documented
  default rather than a unique natural structure.
- **Stability is limited and cluster-dependent:** 20.8% of municipalities
  have bootstrap confidence < 0.6; C1 ("other behaviour") is the least stable
  cluster (mean 0.560) while C0/C6 are > 0.90. Random-subspace consensus gives
  PAC 0.460 and only ARI 0.400 with the KMeans k=8 partition; the consensus
  silhouette peaks at the k=12 sweep boundary, so no clear consensus optimum
  exists. Bagging confidence is **not** an anomaly score: anomalies have
  higher confidence (0.910 vs 0.780) because they are stable extremes.
- **Anomalies are dominated by denominator effects:** 123/141 have < 40
  accidents and 50/141 are Hamburg sub-units; 18 anomalies have ≥ 40
  accidents, only 4 of them outside Hamburg/Berlin. Read `context_notes`
  before causal interpretation.
- **Hamburg sub-unit reference data:** `df_muncipality.csv` contains 129
  clustered Hamburg sub-units under 79 unique names with repeated
  population/area values; per-capita/per-km² rates for those units are
  uncertain and drive many “urban density/accident rate” flags.
- **City-state geometry:** 141 clustered Hamburg/Berlin sub-units are
  aggregated into two state polygons; municipal maps therefore show one
  polygon per city-state, and `aggregation_level` records this.
- **Population reference:** one reference row lacks a name/population and 23
  municipalities have no usable population; they are excluded from
  population-rate analyses.
- **Provenance of `df_muncipality.csv`:** upstream does not state its source
  or licence; see `NOTICE.md`.
- **Legacy outputs** in `data/csv_cleaned/` and `04 Analysis/` are known to
  contain the upstream severity/merge defects; they are kept only for
  comparison and are not read by this pipeline.

---

## 12. Licence, citation, and attribution

- **Upstream code/notebooks:** no `LICENSE` file exists in the upstream
  repository; all rights remain with the original author, **Farah Javed**.
  The original notebooks and README are archived unmodified for attribution.
- **Accident data:** Unfallatlas 2024 (DESTATIS / OpenGEOdata.NRW), licensed
  under **DL-DE-BY-2.0**.
  Citation: *Datenquelle: Unfallatlas 2024 (DESTATIS) — Dieses Werk ist
  lizensiert unter der Datenlizenz Deutschland – Namensnennung – Version 2.0
  (www.govdata.de/dl-de/by-2-0).*
- **VG250 boundaries:** © BKG (2025), DL-DE-BY-2.0.
- **Original dashboard:** [Tableau Story — Accident Pattern Across Germany
  2024](https://public.tableau.com/app/profile/farah.j2084/viz/AccidentPatternAcrossGermany2024/Story1)
  by Farah Javed.

See [`NOTICE.md`](NOTICE.md) for the complete attribution statement.